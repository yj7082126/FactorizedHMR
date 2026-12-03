from copy import deepcopy

import torch
import torch.nn as nn
from hydra.utils import instantiate

from factorized_hmr.diffusion_utils.model_util import create_gaussian_diffusion
from factorized_hmr.diffusion_utils.resample import create_named_schedule_sampler
from factorized_hmr.utils.net_utils import length_to_mask

from .genmo_cfg_sampler import ClassifierFreeSampleModel


class GENMODiffusion(nn.Module):
    def __init__(
        self,
        model_cfg,
        max_len=120,
        # condition
        cliffcam_dim=3,
        cam_angvel_dim=6,
        cam_t_vel_dim=3,
        imgseq_dim=1024,
        observed_motion_3d_dim=151,
        encoded_music_dim=438,
        encoded_audio_dim=128,
        latent_dim=512,
        dropout=0.1,
        args=None,
        cond_merge_strategy="add",
        cond_exists_dim=512,
        music_mask_prob=0.1,
        img_process_modules=None,
        img_process_modules_enable_grad={},
        multi_text_module_cfg={},
        **kwargs,
    ):
        super().__init__()
        self.model_cfg = model_cfg
        self.args = args
        self.max_len = max_len

        self.regression_input_type = self.args.get("regression_input_type", "zero")

        self.denoiser = instantiate(self.model_cfg.denoiser)
        self.structured_q_sampler = None
        self.init_diffusion()
        self.text_encoder, self.tokenizer = None, None

    def _get_noise_scale_cfg(self):
        diffusion_cfg = self.model_cfg.diffusion
        base_scale = diffusion_cfg.get("noise_scale", 1.0)
        rot_noise_scale = diffusion_cfg.get("rot_noise_scale", base_scale)
        pos_noise_scale = diffusion_cfg.get("pos_noise_scale", rot_noise_scale)
        cam_noise_scale = diffusion_cfg.get("cam_noise_scale", rot_noise_scale)
        return rot_noise_scale, pos_noise_scale, cam_noise_scale

    def _apply_representation_noise_scales(self, noise, total_dim=None):
        body_pose_dim = getattr(self.denoiser, "body_pose_dim", None)
        joint_pos_dim = getattr(self.denoiser, "joint_pos_dim", 0) or 0
        if body_pose_dim is None:
            return noise

        total_dim = noise.shape[-1] if total_dim is None else total_dim
        rot_noise_scale, pos_noise_scale, cam_noise_scale = self._get_noise_scale_cfg()
        scaled_noise = noise.clone()

        rot_end = min(body_pose_dim, total_dim)
        if rot_end > 0:
            scaled_noise[..., :rot_end] *= rot_noise_scale

        pos_start = rot_end
        pos_end = min(body_pose_dim + joint_pos_dim, total_dim)
        if pos_end > pos_start:
            scaled_noise[..., pos_start:pos_end] *= pos_noise_scale

        cam_start = pos_end
        if cam_start < total_dim:
            scaled_noise[..., cam_start:total_dim] *= cam_noise_scale

        return scaled_noise

    def init_diffusion(self):
        self.train_diffusion = create_gaussian_diffusion(
            self.model_cfg.diffusion, training=True
        )
        self.test_diffusion = create_gaussian_diffusion(
            self.model_cfg.diffusion, training=False
        )
        gen_only_diffusion = deepcopy(self.model_cfg.diffusion)
        gen_only_diffusion.test_timestep_respacing = self.model_cfg.diffusion.get(
            "gen_only_test_timestep_respacing", "50"
        )
        print(
            f"Gen only test timestep respacing: {gen_only_diffusion.test_timestep_respacing}"
        )
        self.test_gen_only_diffusion = create_gaussian_diffusion(
            gen_only_diffusion, training=False
        )
        self.schedule_sampler = create_named_schedule_sampler(
            self.model_cfg.diffusion.schedule_sampler_type, self.train_diffusion
        )
        return

    def forward_train(self, inputs, mode):
        assert self.training, "forward_train should only be called during training"
        diffusion = self.train_diffusion if self.training else self.test_diffusion
        length = inputs["length"]
        # target_x = inputs["target_x"]
        motion = inputs["motion"]
        f_cond = inputs["f_cond"]
        B, L, _ = motion.shape

        vis_mask = length_to_mask(length, L)  # (B, L)
        valid_mask = inputs["mask"]["valid"]
        assert (vis_mask == valid_mask).all()

        denoiser_kwargs = {
            "y": {
                "text": inputs.get("caption", [""] * B),
                "f_cond": f_cond,
                "mask": vis_mask,
                "length": length,
            },
            "inputs": inputs,
        }
        if "encoded_text" in inputs:
            denoiser_kwargs["y"]["encoded_text"] = inputs["encoded_text"]
        if "observed_motion_3d" in inputs:
            denoiser_kwargs["observed_motion_3d"] = inputs["observed_motion_3d"]
            denoiser_kwargs["motion_mask_3d"] = inputs["motion_mask_3d"]
            denoiser_kwargs["rm_text_flag"] = inputs["rm_text_flag"]

        if mode == "regression":
            t = (
                (torch.ones(B) * (diffusion.original_num_steps - 1))
                .long()
                .to(motion.device)
            )
            t_weights = torch.ones(B).to(motion.device)
            x_start = motion
            if self.regression_input_type == "zero":
                x_t = torch.zeros_like(motion)
            elif self.regression_input_type == "normal":
                x_t = torch.randn_like(motion)
            else:
                raise ValueError(
                    f"Unsupported regression_input_type: {self.regression_input_type}"
                )
        elif mode == "diffusion":
            t, t_weights = self.schedule_sampler.sample(motion.shape[0], motion.device)
            if "regression_outputs" in inputs:
                pred_x_start_regression = inputs["regression_outputs"]["model_output"][
                    "pred_x_start"
                ].detach()
            else:
                raise ValueError("No regression outputs found")
                # pred_x_start_regression = torch.zeros_like(motion)
            x_start_reg = pred_x_start_regression.clone()
            x_start = motion.clone()
            x_start[inputs["mask"]["2d_only"]] = x_start_reg[inputs["mask"]["2d_only"]]
            noise = torch.randn_like(x_start)
            x_t = self.train_diffusion.q_sample(x_start.clone(), t, noise=noise)

        denoise_out = self.denoiser(
            x_t, diffusion._scale_timesteps(t), return_aux=False, **denoiser_kwargs
        )

        output = {
            "target_x_start": x_start,
            "t_weights": t_weights,
        }
        output.update(denoise_out)
        for x in self.args.out_attr:
            assert x in output, f"Output {x} not found in denoise_out"

        return output

    def forward_test(
        self,
        inputs,
        progress=False,
        return_mid=False,
        ratio=1.0,
        test_mode=None,
        use_cond=False,
        inference_steps=None,
    ):
        del test_mode, use_cond
        assert not self.training, "forward_test should only be called during inference"
        diffusion = self.test_gen_only_diffusion
        if inference_steps is not None:
            gen_only_diffusion = deepcopy(self.model_cfg.diffusion)
            gen_only_diffusion.test_timestep_respacing = str(inference_steps)
            diffusion = create_gaussian_diffusion(gen_only_diffusion, training=False)
        denoiser = self.denoiser
        length = inputs["length"]
        B, L = inputs["B"], inputs["L"]

        motion = inputs["motion"]
        f_cond, f_uncond = inputs["f_cond"], inputs["f_uncond"]
        vis_mask = length_to_mask(length, L)  # (B, L)
        kwargs = {'init_image' : None}
        
        denoiser_kwargs = {
            "y": {
                "text": inputs.get("caption", [""] * B),
                "f_cond": f_cond,
                "f_uncond": f_uncond,
                "mask": vis_mask,
                "length": length,
            },
            "inputs": inputs,
        }
        if "encoded_text" in inputs:
            denoiser_kwargs["y"]["encoded_text"] = inputs["encoded_text"]
        if "meta" in inputs and "multi_text_data" in inputs["meta"][0]:
            denoiser_kwargs["y"]["multi_text_data"] = inputs["meta"][0][
                "multi_text_data"
            ]
        if "observed_motion_3d" in inputs:
            denoiser_kwargs["observed_motion_3d"] = inputs["observed_motion_3d"]
            denoiser_kwargs["motion_mask_3d"] = inputs["motion_mask_3d"]
            denoiser_kwargs["rm_text_flag"] = inputs.get("rm_text_flag", None)

        if self.args.get("use_cfg_sampler_for_gen", False):
            denoiser = ClassifierFreeSampleModel(denoiser)
            denoiser_kwargs["y"]["scale"] = self.model_cfg.diffusion.guidance_param
            
        diff_sampler = self.model_cfg.diffusion.get("sampler", "ddim")
        if diff_sampler == "ddim":
            sample_fn = diffusion.ddim_sample_loop_with_aux
            kwargs["eta"] = self.model_cfg.diffusion.ddim_eta
            kwargs['skip_timesteps'] = 0
            kwargs["guide_start_frac"] = self.model_cfg.diffusion.get(
                "guide_start_frac", 0.7
            )
            # Use Img2Img style denoising
            if ratio != 1.0: 
                sample_fn = diffusion.ddim_img2img_sample_loop
                kwargs['init_image'] = inputs['target_x']
                kwargs['inpaint_mask'] = inputs.get('target_x_mask', None)
                kwargs["ratio"] = ratio
                del kwargs['skip_timesteps']
        else:
            raise NotImplementedError(f"Sampler {diff_sampler} not implemented")

        if self.args.get("force_zero_noise", False):
            noise = torch.zeros_like(motion)
        elif self.args.get("force_rand_noise", False):
            noise = torch.randn_like(motion)
        else:
            noise = torch.randn_like(motion)

        if self.args.get("return_mid", False) or return_mid:
            kwargs["return_mid"] = True

        denoise_out = sample_fn(
            denoiser,
            motion.shape,
            noise=noise,
            clip_denoised=False,
            model_kwargs=denoiser_kwargs,
            progress=progress,
            **kwargs,
        )
        output = denoise_out.copy()

        for x in self.args.out_attr:
            assert x in output, f"Output {x} not found in denoise_out"
        return output

    def forward(
        self,
        inputs,
        train=False,
        postproc=False,
        static_cam=False,
        mode=None,
        test_mode=None,
        progress=False,
        return_mid=False,
        ratio=1.0,
        use_cond=False,
        inference_steps=None,
    ):
        if train:
            return self.forward_train(inputs, mode=mode)
        return self.forward_test(
            inputs,
            progress=progress,
            return_mid=return_mid,
            ratio=ratio,
            test_mode=test_mode,
            use_cond=use_cond,
            inference_steps=inference_steps,
        )

class InpaintGENMODiffusion(GENMODiffusion):
    """GENMODiffusion variant for body-pose inpainting.

    Uses InpaintDenoiserRoPE as self.denoiser (set via model_cfg.denoiser).
    Inherits __init__ and init_diffusion unchanged.
    """

    def forward_train(self, inputs, mode):
        assert self.training
        motion = inputs["motion"]   # (B, L, 126)  full GT body pose in 6D
        length = inputs["length"]
        B, L, _ = motion.shape
        vis_mask = length_to_mask(length, L)

        if mode == "regression":
            t = (
                torch.ones(B, device=motion.device, dtype=torch.long)
                * (self.train_diffusion.original_num_steps - 1)
            )
            t_weights = torch.ones(B, device=motion.device)
            x_start = motion
            if self.regression_input_type == "zero":
                x_t = torch.zeros_like(motion)
            elif self.regression_input_type == "normal":
                x_t = torch.randn_like(motion)
            else:
                raise ValueError(
                    f"Unsupported regression_input_type: {self.regression_input_type}"
                )
        elif mode in {"inpainting", "inpainting_full"}:
            t, t_weights = self.schedule_sampler.sample(B, motion.device)
            x_start = motion.clone()
            if "regression_outputs" in inputs and "2d_only" in inputs["mask"]:
                pred_x_start_regression = inputs["regression_outputs"]["model_output"][
                    "pred_x_start"
                ].detach().to(x_start)
                x_start_reg = pred_x_start_regression.clone()
                x_start[inputs["mask"]["2d_only"]] = x_start_reg[inputs["mask"]["2d_only"]]
            if self.structured_q_sampler is not None:
                x_t = self.structured_q_sampler(
                    x_start=x_start,
                    t=t,
                    inputs=inputs,
                    diffusion=self.train_diffusion,
                )
            else:
                noise = self._apply_representation_noise_scales(torch.randn_like(x_start))
                x_t = self.train_diffusion.q_sample(
                    x_start,
                    t,
                    noise=noise,
                    known_mask=inputs["motion_mask"],
                )
        else:
            raise ValueError(f"Unsupported mode for InpaintGENMODiffusion: {mode}")

        denoise_out = self.denoiser(
            x_t,
            self.train_diffusion._scale_timesteps(t),
            y={"f_cond": inputs["f_cond"], "mask": vis_mask, "length": length},
        )
        denoise_out["target_x_start"] = motion
        denoise_out["t_weights"] = t_weights
        return denoise_out

    def forward_test(
        self,
        inputs,
        progress=False,
        return_mid=False,
        ratio=1.0,
        use_cond=False,
        cfg_scale=None,
        mode=None,
        test_mode=None,
        guide_start_frac=0.7,
        inference_steps=None,
    ):
        assert not self.training, "forward_test should only be called during inference"
        diffusion = self.test_gen_only_diffusion
        if inference_steps is not None:
            gen_only_diffusion = deepcopy(self.model_cfg.diffusion)
            gen_only_diffusion.test_timestep_respacing = str(inference_steps)
            diffusion = create_gaussian_diffusion(gen_only_diffusion, training=False)
        denoiser = self.denoiser
        B, L = inputs["B"], inputs["L"]
        length = inputs["length"]
        vis_mask = length_to_mask(length, L)
        kwargs = {}
        
        motion_shape = (B, L, self.denoiser.output_dim)
        denoiser_kwargs = {
            "y": {
                "f_cond": inputs["f_cond"],
                "f_uncond": inputs["f_uncond"],
                "mask": vis_mask,
                "length": length,
            },
        }
        regression_only = (
            mode == "regression"
            or test_mode == "regression"
            or self.args.get("regression_only", False)
        )
        if regression_only:
            t = torch.full(
                (B,),
                diffusion.num_timesteps - 1,
                device=inputs["f_cond"].device,
                dtype=torch.long,
            )
            x_t = torch.zeros(motion_shape, device=inputs["f_cond"].device)
            output = self.denoiser(
                x_t,
                diffusion._scale_timesteps(t),
                **denoiser_kwargs,
            )
            if "pred_x" in output:
                output.setdefault("sample", output["pred_x"])
                output.setdefault("pred_x_start", output["pred_x"])
                output.setdefault("pred_xstart", output["pred_x"])
            return output
        noise = torch.randn(motion_shape, device=inputs["f_cond"].device)

        sample_fn = diffusion.ddim_img2img_sample_loop
        kwargs['eta'] = self.model_cfg.diffusion.ddim_eta
        kwargs["ratio"] = ratio
        kwargs['init_image'] = inputs.get('init_image', inputs['target_x'])
        kwargs['inpaint_mask'] = inputs.get('inpaint_mask', None)

        cfg_scale = 1.0 if cfg_scale is None else cfg_scale
        if cfg_scale > 1.0:
            denoiser = ClassifierFreeSampleModel(denoiser)
            denoiser_kwargs["y"]["scale"] = cfg_scale
        if use_cond:
            if "cond_fn" not in inputs:
                raise KeyError("use_cond=True requires `cond_fn` in inputs.")
            kwargs["cond_fn"] = inputs["cond_fn"]
            kwargs["cond_fn_with_grad"] = True

        return sample_fn(
            denoiser,
            motion_shape,
            clip_denoised=False,
            model_kwargs=denoiser_kwargs,
            progress=progress,
            noise=noise,
            exact_masking=self.model_cfg.diffusion.get("exact_masking", True),
            known_mask=inputs['target_x_mask'],
            known_x=inputs['target_x'],
            return_mid=return_mid,
            guide_start_frac=guide_start_frac,
            **kwargs
        )

    def forward(
        self,
        inputs,
        train=False,
        postproc=False,
        static_cam=False,
        mode=None,
        test_mode=None,
        progress=False,
        return_mid=False,
        ratio=1.0,
        use_cond=False,
        cfg_scale=None,
        guide_start_frac=0.7,
        inference_steps=None,
    ):
        if train:
            return self.forward_train(inputs, mode=mode)
        return self.forward_test(
            inputs,
            progress=progress,
            return_mid=return_mid,
            ratio=ratio,
            use_cond=use_cond,
            cfg_scale=cfg_scale,
            mode=mode,
            test_mode=test_mode,
            guide_start_frac=guide_start_frac,
            inference_steps=inference_steps,
        )
