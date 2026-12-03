


from hydra.utils import instantiate
import numpy as np
import pytorch_lightning as pl
import torch

from factorized_hmr.utils.pylogger import Log
from factorized_hmr.network.postprocess import (
    pp_static_joint,
    process_ik,
)
from factorized_hmr.utils.geo.augment_noisy_pose import (
    get_wham_aug_kp3d,
    get_visible_mask,
    get_invisible_legs_mask,
    randomly_modify_hands_legs,
)
from factorized_hmr.utils.geo.flip_utils import avg_smplx_aa, flip_smplx_params
from factorized_hmr.utils.geo.hmr_cam import (
    perspective_projection, safely_render_x3d_K,
)
from factorized_hmr.utils.geo_transform import (
    get_bbx_xys, normalize_kp2d, 
    compute_cam_angvel, compute_cam_tvel, kp2d_to_cam_rays
)
from factorized_hmr.utils.smplx_utils import make_smplx


class TorsoAnchorRegressor(pl.LightningModule):
    def __init__(
        self,
        pipeline,
        optimizer=None,
        scheduler_cfg=None,
        ignored_weights_prefix=["smplx", "pipeline.endecoder"],
    ):
        super().__init__()
        self.pipeline = instantiate(pipeline, _recursive_=False)
        self.optimizer = instantiate(optimizer, _partial_=True)
        self.scheduler_cfg = scheduler_cfg

        # Options
        self.ignored_weights_prefix = ignored_weights_prefix

        # The test step is the same as validation
        self.test_step = self.predict_step = self.validation_step

        # SMPLX
        self.smplx = make_smplx("supermotion_v437coco17")

    def _check_finite(self, name, x, batch=None, outputs=None):
        # if x is None:
        #     raise RuntimeError(f"{name} is None: {x}")
        if not torch.isfinite(x).all():
            # print(outputs)
            # print(outputs['model_output']['pred_context'].size())
            nan_mask = torch.isnan(outputs['model_output']['pred_context'][:,:,0])
            nan_inds = np.unique(nan_mask.nonzero().cpu().numpy()[:,0])
            # print(f"nan_ind: {nan_inds}")
            # for nan_ind in nan_inds:
            #     weird_batch = batch['meta'][nan_ind]
            #     print(f"weird_batch meta: {weird_batch}")
            # raise RuntimeError(f"{name} is not finite: {x}")


    def training_step(self, batch, batch_idx):
        B, F = batch["smpl_params_c"]["body_pose"].shape[:2]

        # Create augmented noisy-obs : gt_j3d(coco17)
        with torch.no_grad():
            gt_verts437, gt_j3d = self.smplx(**batch["smpl_params_c"])
            root_ = gt_j3d[:, :, [11, 12], :].mean(-2, keepdim=True)
            batch["gt_j3d"] = gt_j3d
            batch["gt_cr_coco17"] = gt_j3d - root_
            batch["gt_c_verts437"] = gt_verts437
            batch["gt_cr_verts437"] = gt_verts437 - root_

        # bbx_xys
        i_x2d = safely_render_x3d_K(gt_verts437, batch["K_fullimg"], thr=0.3)
        bbx_xys = get_bbx_xys(i_x2d, do_augment=True)
        mask_bbx_xys = batch["mask"]["bbx_xys"]
        batch["bbx_xys"][~mask_bbx_xys] = bbx_xys[~mask_bbx_xys]

        # noisy_j3d -> project to i_j2d -> compute a bbx -> normalized kp2d [-1, 1]
        noisy_j3d = gt_j3d + get_wham_aug_kp3d(gt_j3d.shape[:3])
        if True:
            noisy_j3d = randomly_modify_hands_legs(noisy_j3d)
        obs_i_j2d = perspective_projection(noisy_j3d, batch["K_fullimg"])  # (B, L, J, 2)
        j2d_visible_mask = get_visible_mask(gt_j3d.shape[:3]).cuda()  # (B, L, J)
        j2d_visible_mask[noisy_j3d[..., 2] < 0.3] = False  # Set close-to-image-plane points as invisible
        if True:  # Set both legs as invisible for a period
            legs_invisible_mask = get_invisible_legs_mask(gt_j3d.shape[:3]).cuda()  # (B, L, J)
            j2d_visible_mask[legs_invisible_mask] = False
        obs_kp2d = torch.cat([obs_i_j2d, j2d_visible_mask[:, :, :, None].float()], dim=-1)  # (B, L, J, 3)
        obs_kp2d_for_rays = obs_kp2d.clone()
        obs = normalize_kp2d(obs_kp2d, batch["bbx_xys"])  # (B, L, J, 3)
        obs[~j2d_visible_mask] = 0  # if not visible, set to (0,0,0)
        batch["obs"] = obs

        if True:  # Use some detected vitpose (presave data)
            prob = 0.5
            mask_real_vitpose = (torch.rand(B).to(obs_kp2d) < prob) * batch["mask"]["vitpose"]
            batch["obs"][mask_real_vitpose] = normalize_kp2d(batch["kp2d"], batch["bbx_xys"])[mask_real_vitpose]
            if "obs_rays" in self.pipeline.in_attr:
                obs_kp2d_for_rays[mask_real_vitpose] = batch["kp2d"][mask_real_vitpose]

        # Set untrusted frames to False
        batch["obs"][~batch["mask"]["valid"]] = 0
        if "obs_rays" in self.pipeline.in_attr:
            obs_kp2d_for_rays[~batch["mask"]["valid"]] = 0
            obs_rays = torch.cat(
                [
                    kp2d_to_cam_rays(obs_kp2d_for_rays[..., :2], batch["K_fullimg"]),
                    obs_kp2d_for_rays[..., [2]],
                ],
                dim=-1,
            )
            batch["obs_rays"] = obs_rays

        # Forward and get loss
        outputs = self.pipeline.forward(batch, train=True)
        # for k, v in outputs.items():
        #     if "_loss" in k:
        #         self._check_finite(f"loss_terms[{k}]", v, batch, outputs)
        # Log
        log_kwargs = {
            "on_epoch": True,
            "prog_bar": True,
            "logger": True,
            "batch_size": B,
            "sync_dist": True,
        }
        self.log("train/loss", outputs["loss"], **log_kwargs)
        for k, v in outputs.items():
            if "_loss" in k:
                self.log(f"train/{k}", v, **log_kwargs)

        return outputs

    def validation_step(self, batch, batch_idx, dataloader_idx=0, postproc=True):
        try:
            stage = self.trainer.state.stage
            global_step = self.trainer.global_step
        except Exception:
            stage = "test"
            global_step = 0
        do_postproc = stage == "test" and postproc  # Only apply postproc in test
        # do_flip_test = "flip_test" in batch
        do_flip_test = False
        do_postproc_not_flip_test = (
            do_postproc and not do_flip_test
        )  # later pp when flip_test
        # print(do_postproc, do_flip_test, do_postproc_not_flip_test)
        # assert batch["B"] == 1, "Only support batch size 1 in evalution."

        # ROPE inference
        obs = normalize_kp2d(batch["kp2d"], batch["bbx_xys"])
        B, L = obs.shape[:2]
        if "mask" in batch:
            mask = batch["mask"]
            if isinstance(mask, dict):
                mask = mask["valid"]
            obs[0, ~mask[0]] = 0

        batch_ = {
            "length": batch["length"],
            "obs": obs,
            "bbx_xys": batch["bbx_xys"],
            "K_fullimg": batch["K_fullimg"],
            "cam_angvel": batch["cam_angvel"],
            "f_imgseq": batch["f_imgseq"],
        }
        if "obs_rays" in self.pipeline.in_attr:
            batch_["obs_rays"] = torch.cat(
                [
                    kp2d_to_cam_rays(batch["kp2d"][..., :2], batch["K_fullimg"]),
                    batch["kp2d"][..., [2]],
                ],
                dim=-1,
            )
        if "f_cam_t_vel" in self.pipeline.in_attr:
            batch_["cam_tvel"] = batch["cam_tvel"]
        outputs = self.pipeline.forward(batch_, train=False, postproc=do_postproc_not_flip_test)
        outputs["pred_smpl_params_global"] = {k: v[0] for k, v in outputs["pred_smpl_params_global"].items()}
        outputs["pred_smpl_params_incam"] = {k: v[0] for k, v in outputs["pred_smpl_params_incam"].items()}

        if do_flip_test:
            flip_test = batch["flip_test"]
            obs = normalize_kp2d(flip_test["kp2d"], flip_test["bbx_xys"])
            if "mask" in batch:
                obs[0, ~batch["mask"][0]] = 0

            batch_ = {
                "length": batch["length"],
                "obs": obs,
                "bbx_xys": flip_test["bbx_xys"],
                "K_fullimg": batch["K_fullimg"],
                "cam_angvel": flip_test["cam_angvel"],
                "f_imgseq": flip_test["f_imgseq"],
            }
            if "obs_rays" in self.pipeline.in_attr:
                batch_["obs_rays"] = torch.cat(
                    [
                        kp2d_to_cam_rays(flip_test["kp2d"][..., :2], batch_["K_fullimg"]),
                        flip_test["kp2d"][..., [2]],
                    ],
                    dim=-1,
                )
            if "f_cam_t_vel" in self.pipeline.in_attr and "cam_tvel" in flip_test:
                batch_["cam_tvel"] = flip_test["cam_tvel"]
            flipped_outputs = self.pipeline.forward(batch_, train=False)

            # First update incam results
            flipped_outputs["pred_smpl_params_incam"] = {
                k: v[0] for k, v in flipped_outputs["pred_smpl_params_incam"].items()
            }
            smpl_params1 = outputs["pred_smpl_params_incam"]
            smpl_params2 = flip_smplx_params(flipped_outputs["pred_smpl_params_incam"])

            smpl_params_avg = smpl_params1.copy()
            smpl_params_avg["betas"] = (smpl_params1["betas"] + smpl_params2["betas"]) / 2
            smpl_params_avg["body_pose"] = avg_smplx_aa(smpl_params1["body_pose"], smpl_params2["body_pose"])
            smpl_params_avg["global_orient"] = avg_smplx_aa(
                smpl_params1["global_orient"], smpl_params2["global_orient"]
            )
            outputs["pred_smpl_params_incam"] = smpl_params_avg

            # Then update global results
            outputs["pred_smpl_params_global"]["betas"] = smpl_params_avg["betas"]
            outputs["pred_smpl_params_global"]["body_pose"] = smpl_params_avg["body_pose"]

        # Finally, apply postprocess
        # if do_postproc:
        #     # temporarily recover the original batch-dim
        #     outputs["pred_smpl_params_global"] = {k: v[None] for k, v in outputs["pred_smpl_params_global"].items()}
        #     outputs["pred_smpl_params_global"]["transl"] = pp_static_joint(outputs, self.pipeline.endecoder)
        #     body_pose = process_ik(outputs, self.pipeline.endecoder)
        #     outputs["pred_smpl_params_global"] = {k: v[0] for k, v in outputs["pred_smpl_params_global"].items()}

        #     outputs["pred_smpl_params_global"]["body_pose"] = body_pose[0]
        #     # outputs["pred_smpl_params_incam"]["body_pose"] = body_pose[0]

        return outputs

    def configure_optimizers(self):
        params = []
        for k, v in self.pipeline.named_parameters():
            if v.requires_grad:
                params.append(v)
        optimizer = self.optimizer(params=params)

        if self.scheduler_cfg["scheduler"] is None:
            return optimizer

        scheduler_cfg = dict(self.scheduler_cfg)
        scheduler_cfg["scheduler"] = instantiate(scheduler_cfg["scheduler"], optimizer=optimizer)
        return [optimizer], [scheduler_cfg]

    # ============== Utils ================= #
    def on_save_checkpoint(self, checkpoint) -> None:
        for ig_keys in self.ignored_weights_prefix:
            for k in list(checkpoint["state_dict"].keys()):
                if k.startswith(ig_keys):
                    # Log.info(f"Remove key `{ig_keys}' from checkpoint.")
                    checkpoint["state_dict"].pop(k)

    @torch.no_grad()
    def get_data_for_predict(self, length, height, width, K_fullimg,
                             bbx_xys, vitpose, 
                             vit_features, R_w2c, t_w2c, video_path=None):
        data_gvhmr = {
            'meta': [{"mode": "default"}],
            'length': torch.tensor(length),
            'bbx_xys': bbx_xys,
            'K_fullimg': K_fullimg,
            'f_imgseq': vit_features,
            'kp2d': vitpose,
            'cam_angvel': compute_cam_angvel(R_w2c),
            'cam_tvel': compute_cam_tvel(t_w2c),
            'R_w2c': R_w2c,
            'T_w2c': t_w2c,
            'gender': 'neutral',
            'has_text': torch.tensor([False]),
            'mask': {
                'valid': torch.ones(length),
                'has_img_mask':   torch.ones(length).bool(),
                'has_2d_mask':    torch.zeros(length).bool(),
                'has_cam_mask':   torch.ones(length).bool(),
                'has_audio_mask': torch.zeros(length).bool(),
                'has_music_mask': torch.zeros(length).bool(),
            },
            'meta_render' : {
                'name' : 'test',
                'width_height' : torch.tensor([width, height]),
                'kp2d' : vitpose, 
                'bbx_xys': bbx_xys,
                'K' : K_fullimg,
                'frame_id' : np.arange(length),
                "video_path": video_path
            }
        }
        return data_gvhmr
    
    @torch.no_grad()
    def predict(self, data, static_cam=False, postproc=True):
        """auto add batch dim
        data: {
            "length": int, or Torch.Tensor,
            "kp2d": (F, 3)
            "bbx_xys": (F, 3)
            "K_fullimg": (F, 3, 3)
            "cam_angvel": (F, 3)
            "cam_tvel": (F, 3), required when f_cam_t_vel is in pipeline.args.in_attr
            "f_imgseq": (F, 3, 256, 256)
        }

        """
        # ROPE inference
        batch = {
            "length": data["length"][None],
            "obs": normalize_kp2d(data["kp2d"], data["bbx_xys"])[None],
            "bbx_xys": data["bbx_xys"][None],
            "K_fullimg": data["K_fullimg"][None],
            "cam_angvel": data["cam_angvel"][None],
            "f_imgseq": data["f_imgseq"][None],
        }
        if "obs_rays" in self.pipeline.in_attr:
            batch["obs_rays"] = torch.cat(
                [
                    kp2d_to_cam_rays(data["kp2d"][None, ..., :2], data["K_fullimg"][None]),
                    data["kp2d"][None, ..., [2]],
                ],
                dim=-1,
            )
        if "f_cam_t_vel" in self.pipeline.in_attr:
            batch["cam_tvel"] = data["cam_tvel"][None]
        batch = {k: v.cuda() for k, v in batch.items()}
        outputs = self.pipeline.forward(batch, train=False, postproc=postproc, static_cam=static_cam)

        pred = {
            "pred_smpl_params_global": {k: v[0] for k, v in outputs["pred_smpl_params_global"].items()},
            "pred_smpl_params_incam": {k: v[0] for k, v in outputs["pred_smpl_params_incam"].items()},
            "K_fullimg": data["K_fullimg"],
            "net_outputs": outputs,  # intermediate outputs
        }
        return pred

    def load_pretrained_model(self, ckpt_path):
        """Load pretrained checkpoint, and assign each weight to the corresponding part."""
        Log.info(f"[PL-Trainer] Loading ckpt: {ckpt_path}")

        state_dict = torch.load(ckpt_path, "cpu")["state_dict"]
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        real_missing = []
        for k in missing:
            ignored_when_saving = any(k.startswith(ig_keys) for ig_keys in self.ignored_weights_prefix)
            if not ignored_when_saving:
                real_missing.append(k)

        if len(real_missing) > 0:
            Log.warn(f"Missing keys: {real_missing}")
        if len(unexpected) > 0:
            Log.warn(f"Unexpected keys: {unexpected}")
