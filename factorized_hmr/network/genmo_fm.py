from copy import deepcopy

import torch
import torch.nn as nn
from hydra.utils import instantiate

from factorized_hmr.fm_utils.model_util import create_flow_matching
from factorized_hmr.fm_utils.resample import create_named_schedule_sampler
from factorized_hmr.utils.net_utils import length_to_mask

from .genmo_cfg_sampler import ClassifierFreeSampleModel


class GENMOFM(nn.Module):
    """Flow-matching variant of GENMODiffusion.

    The interface intentionally mirrors genmo_diffusion.py so it can be wired in
    later with minimal downstream changes.
    """

    def __init__(
        self,
        model_cfg,
        max_len=120,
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
        del (
            cliffcam_dim,
            cam_angvel_dim,
            cam_t_vel_dim,
            imgseq_dim,
            observed_motion_3d_dim,
            encoded_music_dim,
            encoded_audio_dim,
            latent_dim,
            dropout,
            cond_merge_strategy,
            cond_exists_dim,
            music_mask_prob,
            img_process_modules,
            img_process_modules_enable_grad,
            multi_text_module_cfg,
            kwargs,
        )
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

    def _sample_source_noise(self, reference):
        endecoder = getattr(self, "endecoder", None)
        encode_type = getattr(endecoder, "encode_type", None)
        vertex_counts = {
            "inpainting_v437": 437,
            "inpainting_v569": 569,
        }
        vertex_count = vertex_counts.get(encode_type)
        is_vertex_cloud = (
            vertex_count is not None
            and reference.shape[-1] == vertex_count * 3
        )
        if not is_vertex_cloud:
            return self._apply_representation_noise_scales(torch.randn_like(reference))

        diffusion_cfg = self.model_cfg.diffusion
        source_std = float(
            diffusion_cfg.get(
                f"{encode_type.replace('inpainting_', '')}_source_noise_std",
                diffusion_cfg.get("v437_source_noise_std", 0.45),
            )
        )
        raw_noise = torch.randn(
            *reference.shape[:-1],
            vertex_count,
            3,
            device=reference.device,
            dtype=reference.dtype,
        )
        raw_noise = raw_noise * source_std
        center_source_noise = diffusion_cfg.get(
            f"{encode_type.replace('inpainting_', '')}_center_source_noise",
            diffusion_cfg.get("v437_center_source_noise", True),
        )
        if center_source_noise:
            raw_noise = raw_noise - raw_noise.mean(dim=-2, keepdim=True)
        return endecoder.normalize(raw_noise.reshape_as(reference), encode_type)

    def init_diffusion(self):
        self.train_diffusion = create_flow_matching(
            self.model_cfg.diffusion, training=True
        )
        self.test_diffusion = create_flow_matching(
            self.model_cfg.diffusion, training=False
        )
        gen_only_diffusion = deepcopy(self.model_cfg.diffusion)
        gen_only_diffusion.test_timestep_respacing = self.model_cfg.diffusion.get(
            "gen_only_test_timestep_respacing", "50"
        )
        print(
            f"Gen only test timestep respacing: {gen_only_diffusion.test_timestep_respacing}"
        )
        self.test_gen_only_diffusion = create_flow_matching(
            gen_only_diffusion, training=False
        )
        self.schedule_sampler = create_named_schedule_sampler(
            self.model_cfg.diffusion.schedule_sampler_type, self.train_diffusion
        )

    def forward_train(self, inputs, mode):
        assert self.training, "forward_train should only be called during training"
        diffusion = self.train_diffusion if self.training else self.test_diffusion
        length = inputs["length"]
        motion = inputs["motion"]
        f_cond = inputs["f_cond"]
        B, L, _ = motion.shape

        vis_mask = length_to_mask(length, L)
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
            x_start_reg = pred_x_start_regression.clone()
            x_start = motion.clone()
            x_start[inputs["mask"]["2d_only"]] = x_start_reg[inputs["mask"]["2d_only"]]
            noise = self._apply_representation_noise_scales(torch.randn_like(x_start))
            x_t = self.train_diffusion.q_sample(x_start.clone(), t, noise=noise)
        else:
            raise ValueError(f"Unsupported mode for GENMOFM: {mode}")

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
            diffusion = create_flow_matching(gen_only_diffusion, training=False)

        denoiser = self.denoiser
        length = inputs["length"]
        B, L = inputs["B"], inputs["L"]

        motion = inputs["motion"]
        f_cond, f_uncond = inputs["f_cond"], inputs["f_uncond"]

        vis_mask = length_to_mask(length, L)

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

        kwargs = {"init_image": None}
        sample_fn = diffusion.ddim_sample_loop_with_aux
        if ratio != 1.0:
            sample_fn = diffusion.ddim_img2img_sample_loop
            kwargs["init_image"] = inputs["target_x"]
            kwargs["inpaint_mask"] = inputs.get("target_x_mask", None)
            kwargs["ratio"] = ratio

        if self.args.get("force_zero_noise", False):
            noise = torch.zeros_like(motion)
        elif self.args.get("force_rand_noise", False):
            noise = torch.randn_like(motion)
        else:
            noise = torch.randn_like(motion)

        if return_mid or self.args.get("return_mid", False):
            kwargs["return_mid"] = True

        denoise_out = sample_fn(
            denoiser,
            motion.shape,
            clip_denoised=False,
            model_kwargs=denoiser_kwargs,
            progress=progress,
            noise=noise,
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
        del postproc, static_cam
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


class InpaintGENMOFM(GENMOFM):
    """Flow-matching version of InpaintGENMODiffusion."""

    def forward_train(self, inputs, mode):
        assert self.training
        motion = inputs["motion"]
        length = inputs["length"]
        B, L, _ = motion.shape
        vis_mask = length_to_mask(length, L)

        if mode == "regression":
            t = torch.ones(B, device=motion.device)
            t_weights = torch.ones(B, device=motion.device)
            x_start = motion
            if self.regression_input_type == "zero":
                x_t = torch.zeros_like(motion)
                noise = torch.zeros_like(motion)
            elif self.regression_input_type == "normal":
                noise = torch.randn_like(motion)
                x_t = noise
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
                noise = x_start - x_t
            else:
                noise = self._sample_source_noise(x_start)
                if "motion_mask" in inputs:
                    motion_mask = inputs["motion_mask"].to(device=x_start.device, dtype=x_start.dtype)
                    noise = noise * motion_mask + x_start * (1.0 - motion_mask)
                x_t = self.train_diffusion.q_sample(
                    x_start, t, noise=noise, known_mask=inputs["motion_mask"]
                )
        else:
            raise ValueError(f"Unsupported mode for InpaintGENMOFM: {mode}")

        denoise_out = self.denoiser(
            x_t,
            self.train_diffusion._scale_timesteps(t),
            y={"f_cond": inputs["f_cond"], "mask": vis_mask, "length": length},
        )
        denoise_out["target_x_start"] = motion
        denoise_out["t_weights"] = t_weights
        target_velocity = x_start - noise
        if mode in {"inpainting", "inpainting_full"} and "motion_mask" in inputs:
            target_velocity = target_velocity * inputs["motion_mask"].to(target_velocity)
        denoise_out["target_velocity"] = target_velocity
        denoise_out["x_t"] = x_t
        denoise_out["flow_t"] = t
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
        assert not self.training
        diffusion = self.test_gen_only_diffusion
        if inference_steps is not None:
            gen_only_diffusion = deepcopy(self.model_cfg.diffusion)
            gen_only_diffusion.test_timestep_respacing = str(inference_steps)
            diffusion = create_flow_matching(gen_only_diffusion, training=False)
        B, L = inputs["B"], inputs["L"]
        length = inputs["length"]
        vis_mask = length_to_mask(length, L)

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
                if "target_x" in inputs and "target_x_mask" in inputs:
                    target_x_mask = inputs["target_x_mask"].to(output["pred_x"])
                    output["pred_x"] = output["pred_x"] * target_x_mask + inputs["target_x"].to(output["pred_x"]) * (1.0 - target_x_mask)
                output.setdefault("sample", output["pred_x"])
                output.setdefault("pred_x_start", output["pred_x"])
                output.setdefault("pred_xstart", output["pred_x"])
            return output
        target_x = inputs.get("target_x", None)
        if target_x is not None and tuple(target_x.shape) == motion_shape:
            noise = self._sample_source_noise(target_x)
        else:
            noise = self._apply_representation_noise_scales(
                torch.randn(motion_shape, device=inputs["f_cond"].device)
            )

        denoiser = self.denoiser
        cfg_scale = 1.0 if cfg_scale is None else cfg_scale
        if cfg_scale > 1.0:
            denoiser = ClassifierFreeSampleModel(denoiser)
            denoiser_kwargs["y"]["scale"] = cfg_scale

        if use_cond and "cond_fn" not in inputs:
            raise KeyError("use_cond=True requires `cond_fn` in inputs.")

        output = diffusion.ddim_img2img_sample_loop(
            denoiser,
            motion_shape,
            ratio=ratio,
            clip_denoised=False,
            model_kwargs=denoiser_kwargs,
            init_image=inputs.get("init_image", inputs["target_x"]),
            progress=progress,
            noise=noise,
            cond_fn=inputs["cond_fn"] if use_cond else None,
            cond_fn_with_grad=use_cond,
            inpaint_mask=inputs.get("inpaint_mask", None),
            exact_masking=self.model_cfg.diffusion.get("exact_masking", True),
            known_mask=inputs["target_x_mask"],
            known_x=inputs["target_x"],
            return_mid=return_mid,
            guide_start_frac=guide_start_frac,
        )
        if "pred_xstart" in output:
            output["pred_x"] = output["pred_xstart"]
            output["pred_x_start"] = output["pred_xstart"]
        elif "sample" in output:
            output["pred_x"] = output["sample"]
            output["pred_x_start"] = output["sample"]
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
        cfg_scale=None,
        guide_start_frac=0.7,
        inference_steps=None,
    ):
        del postproc, static_cam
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
