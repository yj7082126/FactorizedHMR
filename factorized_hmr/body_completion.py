import os
import time
from hydra.utils import instantiate
import numpy as np
import pytorch_lightning as pl
from timm.models.vision_transformer import Mlp
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5EncoderModel, T5Tokenizer
import imageio.v3 as iio
from pytorch_lightning.utilities import move_data_to_device

from factorized_hmr.network.base_arch.transformer.layer import BasicBlock, zero_module
from factorized_hmr.utils.geo_transform import (
    get_bbx_xys, normalize_kp2d, 
    compute_cam_angvel, compute_cam_tvel, kp2d_to_cam_rays, normalize_T_w2c
)
from factorized_hmr.utils.net_utils import length_to_mask
from factorized_hmr.utils.pylogger import Log
from factorized_hmr.utils.tools import Timer
from factorized_hmr.utils import stats_compose
from factorized_hmr.network.postprocess import (
    pp_static_joint,
    process_ik,
)
from factorized_hmr.utils.geo.augment_noisy_pose import (
    get_invisible_legs_mask,
    get_visible_mask,
    get_wham_aug_kp3d,
    randomly_modify_hands_legs,
    COCO17_TREE, SMPLX21_TREE
)
from factorized_hmr.utils.geo.training_augmentation import (
    apply_bbox_jitter,
    apply_confidence_flicker,
    apply_grouped_jitter,
    apply_ray_noise,
    apply_temporal_joint_dropout,
    default_joint_groups,
)
from factorized_hmr.utils.geo.flip_utils import avg_smplx_aa, flip_smplx_params
from factorized_hmr.utils.geo.hmr_cam import (
    compute_bbox_info_bedlam,
    perspective_projection,
    safely_render_x3d_K,
)

from factorized_hmr.utils.vis.cv2_utils import coco17_to_smplx21_batch

reproj_z_thr = 0.3


class MotionModel(pl.LightningModule):
    def _init_common(self, pipeline, optimizer, scheduler, model_cfg, ignored_weights_prefix, default_train_modes=[]):
        """Shared init between MotionModel and FlowBodyCompleter."""
        self.pipeline = instantiate(pipeline, _recursive_=False)
        self.endecoder = self.pipeline.endecoder
        self.enable_test_time_opt = model_cfg.get("enable_test_time_opt", False)
        
        self.optimizer = instantiate(optimizer, _partial_=True)
        self.model_cfg = model_cfg
        self.scheduler = scheduler
        self.ignored_weights_prefix = ignored_weights_prefix
        self.timing = os.environ.get("DEBUG_TIMING", "FALSE") == "TRUE"

        self.train_modes = model_cfg.get("train_modes", default_train_modes)
        if isinstance(self.train_modes, str):
            self.train_modes = [self.train_modes]

        # The test step is the same as validation
        self.test_step = self.predict_step = self.validation_step

        if self.model_cfg.get("use_smplx21_keypoints", False):
            self.J_dim = 21
        else:
            self.J_dim = 17
            

    def __init__(
        self,
        pipeline,
        optimizer=None,
        scheduler=None,
        model_cfg=None,
        ignored_weights_prefix=["smplx", "pipeline.endecoder"],
    ):
        super().__init__()

        self._init_common(pipeline, optimizer, scheduler, model_cfg, ignored_weights_prefix, default_train_modes=[])

        if "text_encoder" in model_cfg:
            self.max_text_len = model_cfg.text_encoder.max_text_len

            self.use_text_encoder = True
            if model_cfg.text_encoder.get("load_llm", False):
                llm_version = model_cfg.text_encoder.llm_version
                self.max_text_len = model_cfg.text_encoder.max_text_len
                text_encoder, self.tokenizer = self.load_and_freeze_llm(llm_version)
                self.text_encoder = [text_encoder.cuda()]
            else:
                self.text_encoder = self.tokenizer = None
        else:
            self.use_text_encoder = False
            
        self.f_condition_dim = {
            "obs": (self.J_dim, 3),
            "obs_rays": (self.J_dim, 4),
            "f_cliffcam": (3,),
            "f_cam_angvel": (6,),
            "f_cam_t_vel": (3,),
            "f_imgseq": (1024,),
            "observed_motion_3d": (151,),
        }

        self.not_add_features = [
            "obs",
            "obs_rays",
            "f_cliffcam",
            "f_cam_angvel",
            "f_cam_t_vel",
            "f_imgseq",
            "observed_motion_3d",
            "multi_text_embed",
        ]

        dropout = self.pipeline.args_denoiser3d.get("dropout", 0.1)
        latent_dim = self.pipeline.args_denoiser3d.get("latent_dim", 512)
        self.latent_dim = latent_dim
        if "obs" in self.pipeline.args.in_attr:
            self.learned_pos_linear = nn.Linear(2, 32)
            self.learned_pos_params = nn.Parameter(
                torch.randn(self.J_dim, 32), requires_grad=True
            )
            self.embed_noisyobs = Mlp(
                self.J_dim * 32,
                hidden_features=latent_dim * 2,
                out_features=latent_dim,
                drop=dropout,
            )
        if "obs_rays" in self.pipeline.args.in_attr:
            self.learned_ray_linear = nn.Linear(3, 32)
            self.learned_ray_params = nn.Parameter(
                torch.randn(self.J_dim, 32), requires_grad=True
            )
            self.embed_obsrays = Mlp(
                self.J_dim * 32,
                hidden_features=latent_dim * 2,
                out_features=latent_dim,
                drop=dropout,
            )

        if "f_cliffcam" in self.pipeline.args.in_attr:
            self.cliffcam_embedder = nn.Sequential(
                nn.Linear(self.f_condition_dim["f_cliffcam"][0], latent_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                zero_module(nn.Linear(latent_dim, latent_dim)),
            )

        if "f_imgseq" in self.pipeline.args.in_attr:
            self.imgseq_embedder = nn.Sequential(
                nn.LayerNorm(self.f_condition_dim["f_imgseq"][0]),
                zero_module(nn.Linear(self.f_condition_dim["f_imgseq"][0], latent_dim)),
            )

        if "f_cam_angvel" in self.pipeline.args.in_attr:
            self.cam_angvel_embedder = nn.Sequential(
                nn.Linear(self.f_condition_dim["f_cam_angvel"][0], latent_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                zero_module(nn.Linear(latent_dim, latent_dim)),
            )

        if "f_cam_t_vel" in self.pipeline.args.in_attr:
            self.cam_t_vel_embedder = nn.Sequential(
                nn.Linear(self.f_condition_dim["f_cam_t_vel"][0], latent_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                zero_module(nn.Linear(latent_dim, latent_dim)),
            )

        if "multi_text_embed" in self.pipeline.args.in_attr:
            multi_text_module_cfg = model_cfg.get("multi_text_module_cfg", {})
            text_embed_dim = multi_text_module_cfg.get("text_embed_dim", 1024)
            self.multi_text_embedder = nn.Linear(text_embed_dim, latent_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=latent_dim,  # Input dimension
                nhead=multi_text_module_cfg.get(
                    "nhead", 8
                ),  # Number of attention heads
                dim_feedforward=multi_text_module_cfg.get("dim_feedforward", 2048),
                dropout=dropout,
                batch_first=True,
            )
            self.multi_text_transformer = nn.TransformerEncoder(
                encoder_layer, num_layers=multi_text_module_cfg.get("num_layers", 3)
            )
            
        self.condition_source = {
            "image": ["f_imgseq"],
            "2d": ["obs", "obs_rays", "f_cliffcam"],
            "camera": ["f_cam_angvel", "f_cam_tvel"],
        }

        if self.model_cfg.normalize_cam_angvel:
            cam_angvel_stats = stats_compose.cam_angvel["manual"]
            self.register_buffer(
                "cam_angvel_mean",
                torch.tensor(cam_angvel_stats["mean"]),
                persistent=False,
            )
            self.register_buffer(
                "cam_angvel_std",
                torch.tensor(cam_angvel_stats["std"]),
                persistent=False,
            )

        self.no_exist_keys = ["obs", "obs_rays", "observed_motion_3d", "multi_text_embed"]
        if self.model_cfg.use_cond_exists_as_input:
            if self.model_cfg.cond_merge_strategy == "add":
                self.cond_exists_embedder = nn.ModuleDict()
                for k in self.pipeline.args.in_attr:
                    if k not in self.no_exist_keys:
                        self.cond_exists_embedder[k] = nn.Sequential(
                            nn.Linear(latent_dim + 1, latent_dim),
                            nn.SiLU(),
                            zero_module(nn.Linear(latent_dim, latent_dim)),
                        )
            elif self.model_cfg.cond_merge_strategy == "concat":
                raise NotImplementedError("Concat is not implemented")

    def load_and_freeze_llm(self, llm_version):
        tokenizer = T5Tokenizer.from_pretrained(llm_version)
        model = T5EncoderModel.from_pretrained(llm_version)
        # Freeze llm weights
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        return model, tokenizer

    def encode_text(self, raw_text, has_text=None):
        # raw_text - list (batch_size length) of strings with input text prompts
        device = next(self.parameters()).device
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=False):
                max_text_len = self.max_text_len

                encoded = self.tokenizer.batch_encode_plus(
                    raw_text,
                    return_tensors="pt",
                    padding="max_length",
                    max_length=max_text_len,
                    truncation=True,
                )
                # We expect all the processing is done in GPU.
                input_ids = encoded.input_ids.to(device)
                attn_mask = encoded.attention_mask.to(device)

                with torch.no_grad():
                    output = self.text_encoder[0](
                        input_ids=input_ids, attention_mask=attn_mask
                    )
                    encoded_text = output.last_hidden_state.detach()

                encoded_text = encoded_text[:, :max_text_len]
                attn_mask = attn_mask[:, :max_text_len]
                encoded_text *= attn_mask.unsqueeze(-1)
                # for bnum in range(encoded_text.shape[0]):
                #     nvalid_elem = attn_mask[bnum].sum().item()
                #     encoded_text[bnum][nvalid_elem:] = 0
        if has_text is not None:
            no_text = ~has_text
            encoded_text[no_text] = 0
        return encoded_text

    def generate_mask(self, mask_cfg, orig_mask, length):
        _cfg = mask_cfg
        mask = torch.ones_like(orig_mask)
        drop_prob = _cfg.get("drop_prob", 0.0)
        if drop_prob <= 0:
            return mask
        max_num_drops = _cfg.get("max_num_drops", 1)
        min_drop_nframes = _cfg.get("min_drop_nframes", 1)
        max_drop_nframes = _cfg.get("max_drop_nframes", 30)
        joint_drop_prob = _cfg.get("joint_drop_prob", 0.0)
        for i in range(orig_mask.shape[0]):
            mlen = length[i].item()
            if np.random.rand() < drop_prob:
                num_drops = np.random.randint(1, max_num_drops + 1)
                for _ in range(num_drops):
                    drop_len = np.random.randint(
                        min_drop_nframes, min(max_drop_nframes, mlen) + 1
                    )
                    drop_start = np.random.randint(0, max(mlen - drop_len, 1))
                    if joint_drop_prob > 0:
                        drop_joints = np.random.rand(self.J_dim) < joint_drop_prob
                        mask[i, drop_start : drop_start + drop_len, drop_joints] = False
                    else:
                        mask[i, drop_start : drop_start + drop_len] = False
                    # print(f"Drop {i} {drop_start} {drop_len}")
        if joint_drop_prob > 0:
            for child in range(self.J_dim):
                parent = COCO17_TREE[child] if self.J_dim == 17 else SMPLX21_TREE[child]
                if parent == -1:
                    continue
                if isinstance(parent, list):
                    mask[..., child] *= mask[..., parent[0]] * mask[..., parent[1]]
                else:
                    mask[..., child] *= mask[..., parent]
        return mask

    def training_step(self, batch, batch_idx):
        def append_mode_to_loss(outputs, mode, suffix=""):
            if suffix != "":
                suffix = f"_{suffix}"
            for k in list(outputs.keys()):
                if "_loss" in k or k in {"loss"}:
                    outputs[f"Loss_{mode}{suffix}/{k}"] = outputs.pop(k)
            return outputs

        outputs = {"loss": 0}

        with Timer("train_step", enabled=self.timing):
            for mode in self.train_modes:
                batch["current_epoch"] = self.current_epoch
                self.prepare_batch(batch, mode)  # set "obs" (2d keypoints)
                outputs_mode = self.train_step(batch, batch_idx, mode=mode)
                outputs["loss"] += outputs_mode["loss"]
                append_mode_to_loss(outputs_mode, mode)
                outputs.update(outputs_mode)
                if mode == "regression" and "diffusion" in self.train_modes:
                    batch["regression_outputs"] = outputs_mode.copy()
                # batch[f"{mode}_condition"] = outputs_mode[f"{mode}_condition"]

        # Log
        log_kwargs = {
            "on_epoch": True,
            "prog_bar": True,
            "logger": True,
            "sync_dist": True,
            "batch_size": outputs["batch_size"],
        }
        self.log("train/loss", outputs["loss"], **log_kwargs)
        for k, v in outputs.items():
            if "_loss" in k:
                self.log(f"{k}", v, **log_kwargs)

        return outputs

    def obs_info(self, batch, B, L):
        """Compute obs training fields from GT SMPL + detected kp2d.

        Shared by MotionModel.prepare_batch and FlowBodyCompleter.prepare_batch — call as
        ``self.obs_info(batch, B, L)`` from MotionModel or ``MotionModel.obs_info(self, batch, B, L)``
        from FlowBodyCompleter.

        Mutates batch in-place:
            batch["obs"]              — bbox-normalized noisy keypoints (B, L, J, 3)
            batch["obs_unnormalized"] — focal-length normalized keypoints (B, L, J, 3)
                                        only when "obs_unnormalized" in pipeline.args.in_attr
            batch["f_cliffcam"]       — cliff camera features (B, L, 3)
            batch["condition_mask"]   — has_img/2d/cam_mask + j2d_visible_mask
            batch["bbx_xys"]          — updated where dataset has no GT bbox
            batch["det_kp2d_conf"]    — raw vitpose confidence (B, L, J)

        Returns:
            gt_j3d     : (B, L, J, 3) GT 3D joints in camera space
            gt_verts437: (B, L, 437, 3) GT SMPL vertices (for GENMO's extra GT fields)
        """
        with torch.cuda.amp.autocast(enabled=False):
            with torch.no_grad():
                if self.J_dim == 17:
                    gt_verts437, gt_j3d = self.endecoder.smplx_model(**batch["smpl_params_c"])
                else:
                    gt_verts437, _ = self.endecoder.smplx_model(**batch["smpl_params_c"])
                    gt_j3d = self.endecoder.fk_v2(**batch["smpl_params_c"])[:, :, 1:22, :]
            i_x2d = safely_render_x3d_K(gt_verts437, batch["K_fullimg"], thr=0.3)
        # det_kp2d = batch["kp2d"]
        # TEMPORARY FIX:
        det_kp2d = torch.zeros_like(gt_j3d)
        assert det_kp2d.ndim == 4 and det_kp2d.shape[-1] == 3
        det_kp2d_conf = det_kp2d[..., 2]
        batch["det_kp2d_conf"] = det_kp2d_conf
        det_kp2d = det_kp2d[..., :2]
        det_kp2d_mask = det_kp2d_conf > 0.5
        aug_cfg = self.model_cfg.get("obs_augmentation", {})
        aug_enabled = aug_cfg.get("enabled", True)
        joint_groups = default_joint_groups(self.J_dim)
        bbx_xys = get_bbx_xys(i_x2d, do_augment=True)
        bbx_xys_detected = get_bbx_xys(det_kp2d, det_kp2d_mask, do_augment=True)
        bbx_xys[batch["mask"]["2d_only"]] = bbx_xys_detected[batch["mask"]["2d_only"]]
        mask_bbx_xys = batch["mask"]["bbx_xys"]
        batch["bbx_xys"][~mask_bbx_xys] = bbx_xys[~mask_bbx_xys].to(batch["bbx_xys"])
        if aug_enabled:
            batch["bbx_xys"] = apply_bbox_jitter(
                batch["bbx_xys"],
                p_apply=aug_cfg.get("bbox_jitter_prob", 0.5),
                center_std=aug_cfg.get("bbox_center_std", 0.03),
                scale_std=aug_cfg.get("bbox_scale_std", 0.08),
                smooth=aug_cfg.get("bbox_jitter_smooth", True),
            )

        with torch.cuda.amp.autocast(enabled=False):
            noisy_j3d = gt_j3d + get_wham_aug_kp3d(gt_j3d.shape[:3])
            obs_i_j2d = perspective_projection(noisy_j3d, batch["K_fullimg"])
            noisy_det_j2d = det_kp2d.clone()
            aug = get_wham_aug_kp3d(noisy_det_j2d.shape[:3])[..., :2]
            f = torch.tensor([1024.0, 1024.0]).to(aug) / 4.0
            aug *= f * self.model_cfg.get("kp2d_noise_scale", 1.0)
            noisy_det_j2d = noisy_det_j2d + aug

        prob = 0.5
        mask_real_vitpose = (torch.rand(B).to(obs_i_j2d) < prob) * batch["mask"]["vitpose"]
        mask_real_vitpose = mask_real_vitpose | batch["mask"]["2d_only"]
        assert batch["mask"]["2d_only"].sum() == 0, batch["mask"]["2d_only"].sum()
        obs_i_j2d[mask_real_vitpose] = noisy_det_j2d[mask_real_vitpose]
        if aug_enabled:
            obs_i_j2d = apply_grouped_jitter(
                obs_i_j2d,
                joint_groups,
                p_group=aug_cfg.get("grouped_jitter_prob", 0.4),
                base_std=aug_cfg.get("grouped_jitter_std_px", 4.0),
                distal_scale=aug_cfg.get("grouped_jitter_distal_scale", 1.5),
            )

        obs_i_j2d = randomly_modify_hands_legs(obs_i_j2d)
        j2d_visible_mask = get_visible_mask(gt_j3d.shape[:3]).cuda()
        j2d_visible_mask = j2d_visible_mask & batch["mask"]["has_2d_mask"][:, :, None]
        j2d_visible_mask[mask_real_vitpose] *= det_kp2d_mask[mask_real_vitpose]
        close_mask = (noisy_j3d[..., 2] < 0.3) & (~mask_real_vitpose)[:, None, None]
        j2d_visible_mask[close_mask] = False
        legs_invisible_mask = get_invisible_legs_mask(gt_j3d.shape[:3]).cuda()
        j2d_visible_mask[legs_invisible_mask] = False
        if "mask_cfg" in self.model_cfg:
            _mask = self.generate_mask(self.model_cfg.mask_cfg, j2d_visible_mask, batch["length"])
            j2d_visible_mask = j2d_visible_mask & _mask
        if "body_mask_cfg" in self.model_cfg:
            _mask = self.generate_mask(self.model_cfg.body_mask_cfg, j2d_visible_mask, batch["length"])
            j2d_visible_mask = j2d_visible_mask & _mask

        conf = j2d_visible_mask.float()
        if aug_enabled:
            conf = apply_confidence_flicker(
                conf,
                joint_groups=joint_groups,
                p_apply=aug_cfg.get("confidence_flicker_prob", 0.4),
                low=aug_cfg.get("confidence_flicker_low", 0.05),
                high=aug_cfg.get("confidence_flicker_high", 0.6),
                min_window=aug_cfg.get("confidence_flicker_min_window", 4),
                max_window=aug_cfg.get("confidence_flicker_max_window", 16),
            )
            conf = apply_temporal_joint_dropout(
                conf,
                joint_groups,
                p_window=aug_cfg.get("temporal_joint_dropout_prob", 0.3),
                min_window=aug_cfg.get("temporal_joint_dropout_min_window", 8),
                max_window=aug_cfg.get("temporal_joint_dropout_max_window", 24),
                p_full_body=aug_cfg.get("temporal_joint_dropout_full_prob", 0.05),
            )
        kp2d_conf_thr = self.model_cfg.get("kp2d_conf_thr", 0.5)
        j2d_visible_mask = conf > kp2d_conf_thr

        occluded_img_mask = j2d_visible_mask.sum(dim=-1) <= 3
        f_cliffcam = compute_bbox_info_bedlam(batch["bbx_xys"], batch["K_fullimg"])
        f_cliffcam[occluded_img_mask] = 0
        batch["f_cliffcam"] = f_cliffcam

        condition_mask = dict()
        condition_mask["has_img_mask"] = batch["mask"]["has_img_mask"] & (~occluded_img_mask)
        condition_mask["has_2d_mask"]  = batch["mask"]["has_2d_mask"]  & (~occluded_img_mask)
        condition_mask["has_cam_mask"] = batch["mask"]["has_cam_mask"].clone()
        batch["condition_mask"] = condition_mask

        obs_kp2d = torch.cat([obs_i_j2d, conf[:, :, :, None]], dim=-1)
        obs = normalize_kp2d(obs_kp2d, batch["bbx_xys"])
        obs[~j2d_visible_mask] = 0
        j2d_visible_mask[~batch["mask"]["valid"]] = False
        batch["obs"] = obs
        condition_mask["j2d_visible_mask"] = j2d_visible_mask
        batch["obs"][~batch["mask"]["valid"]] = 0

        # obs_unnormalized: same noisy pixel coords + same visibility, focal-length normalized
        # (kp2d_xy - principal_point) / fl — camera angular space, no bbox dependency.
        if "obs_unnormalized" in self.pipeline.args.in_attr:
            fl = batch["K_fullimg"][..., 0, 0][..., None]
            cx = batch["K_fullimg"][..., 0, 2][..., None]
            cy = batch["K_fullimg"][..., 1, 2][..., None]
            obs_unnorm_xy = torch.stack([
                (obs_i_j2d[..., 0] - cx) / fl,
                (obs_i_j2d[..., 1] - cy) / fl,
            ], dim=-1)
            obs_unnorm = torch.cat([obs_unnorm_xy, conf[:, :, :, None]], dim=-1)
            obs_unnorm[~j2d_visible_mask] = 0
            batch["obs_unnormalized"] = obs_unnorm
            batch["obs_unnormalized"][~batch["mask"]["valid"]] = 0

        if "obs_rays" in self.pipeline.args.in_attr:
            obs_rays_xyz = kp2d_to_cam_rays(obs_i_j2d, batch["K_fullimg"])
            if aug_enabled:
                obs_rays_xyz = apply_ray_noise(
                    obs_rays_xyz,
                    conf=conf,
                    p_apply=aug_cfg.get("ray_noise_prob", 0.5),
                    angle_std=aug_cfg.get("ray_angle_std", 0.01),
                    outlier_std=aug_cfg.get("ray_outlier_std", 0.05),
                    p_outlier=aug_cfg.get("ray_outlier_prob", 0.05),
                )
            obs_rays = torch.cat([obs_rays_xyz, conf[:, :, :, None]], dim=-1)
            obs_rays[~j2d_visible_mask] = 0
            batch["obs_rays"] = obs_rays
            batch["obs_rays"][~batch["mask"]["valid"]] = 0

        return gt_j3d, gt_verts437

    def prepare_batch(self, batch, mode):
        encoded_batch = self.endecoder.encode(batch, mode=mode)  # (B, L, C)
        batch.update(encoded_batch)
        
        if "text_embed" in batch:
            batch["encoded_text"] = batch["text_embed"].cuda()
        elif self.use_text_encoder:
            batch["encoded_text"] = self.encode_text(batch["caption"], batch["has_text"])
            
        # Create augmented noisy-obs fields — shared with FlowBodyCompleter via obs_info
        gt_j3d, gt_verts437 = self.obs_info(batch, batch["B"], batch["L"])

        # GENMO-specific: store extra GT fields used by downstream losses
        root_ = gt_j3d[:, :, [11, 12], :].mean(-2, keepdim=True)
        batch["gt_j3d"] = gt_j3d
        batch["gt_cr_coco17"] = gt_j3d - root_
        batch["gt_c_verts437"] = gt_verts437
        batch["gt_cr_verts437"] = gt_verts437 - root_

        # GT kp2d reprojection fields (GENMO-specific — used by reprojection loss)
        with torch.cuda.amp.autocast(enabled=False):
            gt_kp2d = perspective_projection(gt_j3d, batch["K_fullimg"])  # (B, L, J, 2)
            gt_kp2d[batch["mask"]["2d_only"]] = batch["kp2d"][batch["mask"]["2d_only"]][..., :2]
            gt_kp2d_normed = normalize_kp2d(gt_kp2d, batch["bbx_xys"])  # (B, L, J, 3)
            valid_mask_j17 = (
                (gt_j3d[..., 2] > reproj_z_thr)
                * (gt_kp2d_normed[..., 0] > 0.0)
                * (gt_kp2d_normed[..., 0] < 1.0)
                * (gt_kp2d_normed[..., 1] > 0.0)
                * (gt_kp2d_normed[..., 1] < 1.0)
            )[..., None]
            batch["gt_kp2d_normed"] = gt_kp2d_normed
            batch["valid_mask_j17"] = valid_mask_j17

        batch["static_gt"] = self.endecoder.get_static_gt(
            batch, self.pipeline.args.static_conf.vel_thr
        )  # (B, L, 6)
        batch["static_gt_mask"] = ~batch["mask"]["invalid_contact"]

        f_cam_angvel = batch["cam_angvel"]
        if self.model_cfg.normalize_cam_angvel:
            f_cam_angvel = (f_cam_angvel - self.cam_angvel_mean) / self.cam_angvel_std
        batch["f_cam_angvel"] = f_cam_angvel

    def create_condition_mask(
        self, batch, cond_mask_cfg, mode, train, first_k_frames=None
    ):
        B, L = batch["B"], batch["L"]
        device = batch["device"]

        has_text = batch["has_text"]
        condition_mask = batch["condition_mask"]
        has_img_mask = condition_mask["has_img_mask"].clone()
        has_2d_mask = condition_mask["has_2d_mask"].clone()
        has_cam_mask = condition_mask["has_cam_mask"].clone()
        j2d_visible_mask = condition_mask["j2d_visible_mask"].clone()

        if train:
            regression_no_img_mask = cond_mask_cfg.get("regression_no_img_mask", False)
            mask_text_prob = cond_mask_cfg.get("mask_text_prob", {}).get(mode, 0.0)
            mask_img_prob = cond_mask_cfg.get("mask_img_prob", 0.0)
            mask_cam_prob = cond_mask_cfg.get("mask_cam_prob", 0.0)
            mask_f_imgseq_prob = cond_mask_cfg.get("mask_f_imgseq_prob", 0.0)

            if mask_text_prob > 0:
                mask_text = (torch.rand(batch["B"]) < mask_text_prob).to(device)
                batch["text_mask"] = mask_text
            else:
                batch["text_mask"] = None
            if batch.get("text_mask", None) is not None:
                batch["has_text"][batch["text_mask"]] = False
                
            if regression_no_img_mask and mode == "regression":
                mask_img_prob = 0
                mask_f_imgseq_prob = 0
                has_2d_mask[~batch["mask"]["2d_only"]] = True

            if mask_img_prob > 0:
                mask_img = has_text[:, None] & (torch.rand(batch["B"]) < mask_img_prob).to(device)[:, None]
                # mask_img = (torch.rand(batch["B"]) < mask_img_prob).to(device)[:, None]
                has_img_mask = has_img_mask & ~mask_img
                has_2d_mask = has_2d_mask & ~mask_img
                j2d_visible_mask = j2d_visible_mask & ~mask_img[..., None]

            if mask_cam_prob > 0:
                # mask_cam = (torch.rand(batch["B"]) < mask_cam_prob).to(device)[:, None]
                mask_cam = has_text[:, None] & (torch.rand(batch["B"]) < mask_cam_prob).to(device)[:, None]
                has_cam_mask = has_cam_mask & ~mask_cam

        j2d_visible_mask = j2d_visible_mask & has_2d_mask[:, :, None]
        has_2d_mask = j2d_visible_mask.sum(dim=-1) > 3

        f_condition_exists = dict()
        # f_condition = dict()
        for k in self.condition_source["image"]:
            f_condition_exists[k] = has_img_mask.clone()
        for k in self.condition_source["2d"]:
            if k == "obs":
                f_condition_exists[k] = j2d_visible_mask.clone()
            else:
                f_condition_exists[k] = has_2d_mask.clone()
        for k in self.condition_source["camera"]:
            f_condition_exists[k] = has_cam_mask.clone()

        if train and mask_f_imgseq_prob > 0:
            mask_f_imgseq = (torch.rand(batch["B"]) < mask_f_imgseq_prob).to(device)
            f_condition_exists["f_imgseq"] = f_condition_exists["f_imgseq"] & (
                ~mask_f_imgseq
            )

        # randomly set null condition
        skip_keys = self.pipeline.args.get("skip_keys_for_null_condition", [])
        uncond_prob = self.pipeline.args.get("uncond_prob", 0.1)
        if train and not self.pipeline.args.get("disable_random_null_condition", False):
            for k in self.pipeline.args.in_attr:
                if k in skip_keys:
                    continue
                mask = torch.rand(f_condition_exists[k].shape[:2]) < uncond_prob
                f_condition_exists[k][mask] = False

        f_cond_dict = {}
        f_uncond_dict = {}
        f_uncond_exists = {k: f_condition_exists[k].clone() for k in f_condition_exists}

        length = batch["length"]
        end_fr = first_k_frames if first_k_frames is not None else None
        if first_k_frames is not None:
            length = length.clamp(max=first_k_frames)
        for k in self.pipeline.args.in_attr:
            if k == "obs":
                obs = batch["obs"][:, :end_fr]
                B, L, J, C = obs.shape
                assert J == self.J_dim and C == 3
                obs = obs.clone()
                obs = obs * j2d_visible_mask[:, :, :, None]
                visible_mask = obs[..., [2]] > 0.5  # (B, L, J, 1)
                obs[~visible_mask[..., 0]] = 0  # set low-conf to all zeros
                f_obs = self.learned_pos_linear(obs[..., :2])  # (B, L, J, 32)
                f_obs = (
                    f_obs * visible_mask
                    + self.learned_pos_params.repeat(B, L, 1, 1) * ~visible_mask
                )  # (B, L, J, 32)
                f_obs = self.embed_noisyobs(
                    f_obs.view(B, L, -1)
                )  # (B, L, J*32) -> (B, L, C)
                f_cond_dict["obs"] = f_obs
                f_uncond_dict["obs"] = f_obs
            elif k == "obs_rays":
                obs_rays = batch["obs_rays"][:, :end_fr]
                B, L, J, C = obs_rays.shape
                assert J == self.J_dim and C == 4
                obs_rays = obs_rays.clone()
                obs_rays = obs_rays * j2d_visible_mask[:, :, :, None]
                visible_mask = obs_rays[..., [3]] > 0.5
                obs_rays[~visible_mask[..., 0]] = 0
                f_obs_rays = self.learned_ray_linear(obs_rays[..., :3])
                f_obs_rays = (
                    f_obs_rays * visible_mask
                    + self.learned_ray_params.repeat(B, L, 1, 1) * ~visible_mask
                )
                f_obs_rays = self.embed_obsrays(f_obs_rays.view(B, L, -1))
                f_cond_dict["obs_rays"] = f_obs_rays
                f_uncond_dict["obs_rays"] = f_obs_rays
            elif k == "f_cliffcam":
                f_cliffcam = batch["f_cliffcam"][:, :end_fr]  # (B, L, 3)
                f_cliffcam = self.cliffcam_embedder(f_cliffcam)
                mask = f_condition_exists[k][:, :, None]
                f_cond_dict["f_cliffcam"] = f_cliffcam * mask.float()
                f_uncond_dict["f_cliffcam"] = f_cliffcam * mask.float()
            elif k == "f_cam_angvel":
                f_cam_angvel = batch["f_cam_angvel"][:, :end_fr]  # (B, L, 6)
                f_cam_angvel = self.cam_angvel_embedder(f_cam_angvel)
                mask = f_condition_exists[k][:, :, None]
                f_cond_dict["f_cam_angvel"] = f_cam_angvel * mask.float()
                f_uncond_dict["f_cam_angvel"] = f_cam_angvel * mask.float()
            elif k == "f_cam_t_vel":
                f_cam_t_vel = batch["cam_tvel"][:, :end_fr]  # (B, L, 3)
                f_cam_t_vel = self.cam_t_vel_embedder(f_cam_t_vel)
                mask = f_condition_exists[k][:, :, None]
                f_cond_dict["f_cam_t_vel"] = f_cam_t_vel * mask.float()
                f_uncond_dict["f_cam_t_vel"] = f_cam_t_vel * mask.float()
            elif k == "f_imgseq":
                f_imgseq = batch["f_imgseq"][:, :end_fr]  # (B, L, C)
                f_imgseq = self.imgseq_embedder(f_imgseq)
                mask = f_condition_exists[k][:, :, None]
                f_cond_dict["f_imgseq"] = f_imgseq * mask.float()
                f_uncond_dict["f_imgseq"] = f_imgseq * mask.float()
            elif k == "observed_motion_3d":
                motion_mask_3d = batch.get(
                    "motion_mask_3d",
                    torch.zeros_like(batch["observed_motion_3d"]),
                )[:, :end_fr]
                f_observed_motion_3d = torch.cat(
                    [batch["observed_motion_3d"][:, :end_fr], motion_mask_3d],
                    dim=-1,
                )
                f_observed_motion_3d = self.observed_motion_3d_embedder(
                    f_observed_motion_3d
                )
                f_cond_dict["observed_motion_3d"] = f_observed_motion_3d
                f_uncond_dict["observed_motion_3d"] = torch.zeros_like(
                    f_observed_motion_3d
                )
            else:
                assert False, f"Unknown condition key: {k}"

            if k not in self.not_add_features:
                f_cond_dict[k] = self.add_feature_embedders[k](batch[k][:, :end_fr])

            if self.model_cfg.use_cond_exists_as_input:
                if k not in self.no_exist_keys:
                    if k == "obs":
                        exist_mask = f_condition_exists[k][:, :end_fr]
                        exist_mask = exist_mask.sum(dim=-1, keepdim=True) > 0
                        uncond_exist_mask = f_uncond_exists[k][:, :end_fr]
                        uncond_exist_mask = (
                            uncond_exist_mask.sum(dim=-1, keepdim=True) > 0
                        )
                    else:
                        exist_mask = f_condition_exists[k][:, :end_fr, None]
                        uncond_exist_mask = f_uncond_exists[k][:, :end_fr, None]
                    f_cond_dict[k] = torch.cat(
                        [
                            f_cond_dict[k],
                            exist_mask.float(),
                        ],
                        dim=-1,
                    )
                    f_cond_dict[k] = self.cond_exists_embedder[k](f_cond_dict[k])
                    f_uncond_dict[k] = torch.cat(
                        [f_uncond_dict[k], uncond_exist_mask.float()],
                        dim=-1,
                    )
                    f_uncond_dict[k] = self.cond_exists_embedder[k](f_uncond_dict[k])

        f_cond = sum(f_cond_dict.values())
        f_uncond = sum(f_uncond_dict.values())
        batch["f_cond"] = f_cond
        batch["f_uncond"] = f_uncond
        
        if batch.get("text_mask", None) is not None:
            batch["encoded_text"] = batch["encoded_text"] * (
                1 - batch["text_mask"][:, None, None].float()
            )
        vis_mask = length_to_mask(length, f_cond.shape[1])[:, :end_fr]  # (B, L)
        motion = batch["target_x"] * vis_mask[..., None]
        batch["motion"] = motion[:, :end_fr]

        return batch

    def train_step(self, batch, batch_idx, mode):
        batch = batch.copy()
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.detach().clone()

        cond_mask_cfg = self.model_cfg.get("condition_mask", {})
        batch = self.create_condition_mask(batch, cond_mask_cfg, mode, train=True)

        # Forward and get loss
        outputs = self.pipeline.forward(
            batch,
            train=True,
            global_step=self.trainer.global_step,
            mode=mode,
        )
        outputs["batch_size"] = batch["B"]
        return outputs

    def validation_step(self, batch, batch_idx, dataloader_idx=0, 
                        progress=False, postproc=True, return_mid=False, ratio=1.0, *args, **kwargs):
        test_mode = batch["meta"][0].get("mode", "default")
        return self.validation(batch, test_mode, batch_idx, dataloader_idx, 
                               progress=progress, postproc=postproc, return_mid=return_mid, ratio=ratio)

    def validation(self, batch, test_mode, batch_idx, dataloader_idx=0, 
                   progress=False, postproc=True, return_mid=False, ratio=1.0):
        # Options & Check
        try:
            stage = self.trainer.state.stage
            global_step = self.trainer.global_step
        except Exception:
            stage = "test"
            global_step = 0
        do_postproc = stage == "test" or postproc # Only apply postproc in test
        do_flip_test = "flip_test" in batch
        do_postproc_not_flip_test = (
            do_postproc and not do_flip_test
        )  # later pp when flip_test

        # ROPE inference
        obs = normalize_kp2d(batch["kp2d"], batch["bbx_xys"])
        B, L = obs.shape[:2]

        if "mask" in batch:
            mask = batch["mask"]
            if isinstance(mask, dict):
                mask = mask["valid"]
            obs[0, ~mask[0]] = 0

        test_mode = batch["meta"][0].get("mode", "default")
        batch_ = {
            "length": batch["length"],
            "obs": obs,
            "bbx_xys": batch["bbx_xys"],
            "K_fullimg": batch["K_fullimg"],
            "cam_angvel": batch["cam_angvel"].clone(),
            "f_cam_angvel": batch["cam_angvel"].clone(),
            "f_imgseq": batch["f_imgseq"],
            "caption": batch.get("caption", [""] * B),
            "has_text": batch.get("has_text", torch.zeros(B).to(obs.device).bool()),
            # "eval_gen_only": eval_gen_only,
            "mode": test_mode,
            "meta": batch["meta"],
            "B": batch["B"],
            "L": obs.shape[1],
            "device": obs.device,
            "target_x": batch.get('target_x', torch.zeros(B, L, self.endecoder.get_motion_dim()).to(obs.device)),
            "mask": batch["mask"],
        }
        if "obs_rays" in self.pipeline.args.in_attr:
            batch_["obs_rays"] = torch.cat(
                [kp2d_to_cam_rays(batch["kp2d"][..., :2], batch["K_fullimg"]), batch["kp2d"][..., [2]]],
                dim=-1,
            )
        det_kp2d = batch["kp2d"]
        det_kp2d_conf = det_kp2d[..., 2]
        j2d_visible_mask = det_kp2d_conf > 0.5
        f_cliffcam = compute_bbox_info_bedlam(
            batch_["bbx_xys"], batch_["K_fullimg"]
        )  # (B, L, 3)
        batch_["f_cliffcam"] = f_cliffcam

        condition_mask = dict()
        condition_mask["has_img_mask"] = batch["mask"].get("has_img_mask", torch.ones((B, L), dtype=torch.bool).to(obs.device))
        condition_mask["has_2d_mask"] = batch["mask"].get("has_2d_mask", torch.zeros((B, L), dtype=torch.bool).to(obs.device))
        condition_mask["has_cam_mask"] = batch["mask"].get("has_cam_mask", torch.ones((B, L), dtype=torch.bool).to(obs.device)).clone()
        condition_mask["j2d_visible_mask"] = j2d_visible_mask
        batch_["condition_mask"] = condition_mask

        if self.model_cfg.normalize_cam_angvel:
            batch_["f_cam_angvel"] = (
                batch_["f_cam_angvel"] - self.cam_angvel_mean
            ) / self.cam_angvel_std
            
        if "text_embed" in batch:
            batch_["encoded_text"] = batch["text_embed"].cuda()
        elif self.use_text_encoder:
            batch_["encoded_text"] = self.encode_text(
                batch["caption"], batch["has_text"]
            )
            
        if test_mode == "infilling":
            batch["target_x"] = self.endecoder.encode(batch)['target_x']  # (B, L, C)
            rng = np.random.RandomState(
                batch["meta"][0].get("eval_seed", 7) + batch_idx
            )
            assert "motion_3d_mask_cfg" in self.model_cfg
            all_mask_types = [
                x
                for x in self.model_cfg.motion_3d_mask_cfg.mask_types
                if x != "no_mask"
            ]
            use_mask_type = all_mask_types[batch_idx % len(all_mask_types)]
            mask_res = self.generate_motion_3d_mask(
                self.model_cfg.motion_3d_mask_cfg,
                batch["target_x"],
                batch["length"],
                rng=rng,
                use_mask_type=use_mask_type,
            )
            batch_.update(mask_res)

        if "inpainting_3d" in self.model_cfg:
            batch_["observed_motion_3d"] = self.endecoder.encode(batch)['target_x']
            motion_mask_3d = torch.zeros_like(batch_["observed_motion_3d"]).cuda()
            L = batch["length"][0]
            keyframes = [i for i in range(L)]
            if self.model_cfg["inpainting_3d"]["mode"] == "body_pose_dense":
                motion_mask_3d[:, :, : self.body_pose_dim] = 1
            elif self.model_cfg["inpainting_3d"]["mode"] == "body_pose_root_rot_dense":
                motion_mask_3d[:, :, : self.body_pose_dim + 12] = 1
            elif (
                self.model_cfg["inpainting_3d"]["mode"]
                == "body_pose_root_rot_keyframe2"
            ):
                # keyframes = [0, L-1] # start and fix end
                keyframes = [
                    0,
                    np.random.choice(keyframes[L // 2 :], 1)[0],
                ]  # start and random end
                motion_mask_3d[:, keyframes, : self.body_pose_dim + 10 + 12] = 1
            elif (
                self.model_cfg["inpainting_3d"]["mode"]
                == "body_pose_root_rot_keyframe5"
            ):
                keyframes = [int((L - 1) * i / 4) for i in range(5)]
                motion_mask_3d[:, keyframes, : self.body_pose_dim + 10 + 12] = 1
            elif self.model_cfg["inpainting_3d"]["mode"] == "root_rot_vel_dense":
                motion_mask_3d[:, :, self.body_pose_dim + 10 + 12:] = 1
            else:
                raise ValueError(
                    f"Unknown inpainting mode [{self.model_cfg['inpainting_3d']['mode']}]"
                )
            batch_["motion_mask_3d"] = motion_mask_3d
            batch["keyframes"] = keyframes

        batch_ = self.create_condition_mask(
            batch_, cond_mask_cfg=None, mode=None, train=False
        )

        outputs = self.pipeline.forward(
            batch_,
            train=False,
            postproc=do_postproc_not_flip_test,
            global_step=global_step,
            test_mode=test_mode,
            progress=progress,
            return_mid=return_mid,
            ratio=ratio
        )
        if "pred_smpl_params_global" in outputs:
            outputs["pred_smpl_params_global"] = {
                k: v[0] for k, v in outputs["pred_smpl_params_global"].items()
            }
        if "pred_smpl_params_incam" in outputs:
            outputs["pred_smpl_params_incam"] = {
                k: v[0] for k, v in outputs["pred_smpl_params_incam"].items()
            }

        if test_mode == "infilling":
            outputs.update(mask_res)

        if do_flip_test:
            flip_test = batch["flip_test"]
            obs = normalize_kp2d(flip_test["kp2d"], flip_test["bbx_xys"])
            if "mask" in batch:
                mask = batch["mask"]
                if isinstance(mask, dict):
                    mask = mask["valid"]
                obs[0, ~mask[0]] = 0

            batch_ = {
                "length": batch["length"],
                "obs": obs,
                "bbx_xys": flip_test["bbx_xys"],
                "K_fullimg": batch["K_fullimg"],
                "cam_angvel": flip_test["cam_angvel"].clone(),
                "f_cam_angvel": flip_test["cam_angvel"].clone(),
                "f_imgseq": flip_test["f_imgseq"],
                "caption": flip_test.get("caption", [""] * B),
                "has_text": flip_test.get(
                    "has_text", torch.zeros(B).to(obs.device).bool()
                ),
                "meta": batch["meta"],
                "B": batch["B"],
                "L": obs.shape[1],
                "device": obs.device,
                "target_x": torch.zeros(B, L, self.endecoder.get_motion_dim()).to(
                    obs.device
                ),
                "mask": batch["mask"],
            }
            if "obs_rays" in self.pipeline.args.in_attr:
                batch_["obs_rays"] = torch.cat(
                    [kp2d_to_cam_rays(flip_test["kp2d"][..., :2], batch_["K_fullimg"]), flip_test["kp2d"][..., [2]]],
                    dim=-1,
                )

            det_kp2d = flip_test["kp2d"]
            det_kp2d_conf = det_kp2d[..., 2]
            j2d_visible_mask = det_kp2d_conf > 0.5

            f_cliffcam = compute_bbox_info_bedlam(
                batch_["bbx_xys"], batch_["K_fullimg"]
            )  # (B, L, 3)
            batch_["f_cliffcam"] = f_cliffcam

            condition_mask = dict()
            condition_mask["has_img_mask"] = batch["mask"]["has_img_mask"]
            condition_mask["has_2d_mask"] = batch["mask"]["has_2d_mask"]
            condition_mask["has_cam_mask"] = batch["mask"]["has_cam_mask"].clone()
            condition_mask["j2d_visible_mask"] = j2d_visible_mask
            batch_["condition_mask"] = condition_mask

            if self.model_cfg.normalize_cam_angvel:
                batch_["f_cam_angvel"] = (
                    batch_["f_cam_angvel"] - self.cam_angvel_mean
                ) / self.cam_angvel_std

            if "text_embed" in batch:
                batch_["encoded_text"] = batch["text_embed"].cuda()
            elif self.use_text_encoder:
                batch_["encoded_text"] = self.encode_text(
                    batch["caption"], batch["has_text"]
                )
                
            batch_ = self.create_condition_mask(
                batch_, cond_mask_cfg=None, mode=None, train=False
            )

            flipped_outputs = self.pipeline.forward(
                batch_, train=False, global_step=global_step, test_mode=test_mode, progress=progress
            )
            # First update incam results
            flipped_outputs["pred_smpl_params_incam"] = {
                k: v[0] for k, v in flipped_outputs["pred_smpl_params_incam"].items()
            }
            smpl_params1 = outputs["pred_smpl_params_incam"]
            smpl_params2 = flip_smplx_params(flipped_outputs["pred_smpl_params_incam"])

            smpl_params_avg = smpl_params1.copy()
            smpl_params_avg["betas"] = (
                smpl_params1["betas"] + smpl_params2["betas"]
            ) / 2
            smpl_params_avg["body_pose"] = avg_smplx_aa(
                smpl_params1["body_pose"], smpl_params2["body_pose"]
            )
            smpl_params_avg["global_orient"] = avg_smplx_aa(
                smpl_params1["global_orient"], smpl_params2["global_orient"]
            )
            outputs["pred_smpl_params_incam"] = smpl_params_avg

            # Then update global results
            outputs["pred_smpl_params_global"]["betas"] = smpl_params_avg["betas"]
            outputs["pred_smpl_params_global"]["body_pose"] = smpl_params_avg[
                "body_pose"
            ]

            # Finally, apply postprocess
            if do_postproc:
                # temporarily recover the original batch-dim
                outputs["pred_smpl_params_global"] = {
                    k: v[None] for k, v in outputs["pred_smpl_params_global"].items()
                }
                outputs["pred_smpl_params_global"]["transl"] = pp_static_joint(
                    outputs, self.pipeline.endecoder
                )
                body_pose = process_ik(outputs, self.pipeline.endecoder)
                outputs["pred_smpl_params_global"] = {
                    k: v[0] for k, v in outputs["pred_smpl_params_global"].items()
                }

                outputs["pred_smpl_params_global"]["body_pose"] = body_pose[0]
                # outputs["pred_smpl_params_incam"]["body_pose"] = body_pose[0]

        return outputs

    @torch.no_grad()
    def get_data_for_predict(self, length, height, width, K_fullimg,
                             bbx_xys, vitpose, 
                             vit_features, R_w2c, t_w2c):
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
                'frame_id' : np.arange(length)
            }
        }
        return data_gvhmr
    
    @torch.no_grad()
    def predict(self, data, static_cam=False, postproc=True, progress=False):
        now = time.time()
        # ROPE inference
        test_mode = data["meta"][0].get("mode", "default")
        batch = {
            "length": data["length"][None].cuda(),
            "obs": normalize_kp2d(data["kp2d"], data["bbx_xys"])[None].cuda(),
            "bbx_xys": data["bbx_xys"][None].cuda(),
            "K_fullimg": data["K_fullimg"][None].cuda(),
            "cam_angvel": data["cam_angvel"][None].cuda(),
            "f_cam_angvel": data["cam_angvel"][None].cuda(),
            "cam_tvel": data["cam_tvel"][None].cuda(),
            "R_w2c": data["R_w2c"][None].cuda(),
            "f_imgseq": data["f_imgseq"][None].cuda(),
            "has_text": data["has_text"].cuda(),
            "B": 1,
            "L": data["f_imgseq"].shape[0],
            "mode": test_mode,
            "target_x": torch.zeros(
                1, data["f_imgseq"].shape[0], self.endecoder.get_motion_dim()
            ).cuda(),
        }
        if "obs_rays" in self.pipeline.args.in_attr:
            batch["obs_rays"] = torch.cat(
                [
                    kp2d_to_cam_rays(data["kp2d"][None, ..., :2].cuda(), data["K_fullimg"][None].cuda()),
                    data["kp2d"][None, ..., [2]].cuda(),
                ],
                dim=-1,
            )
        if "fast_rollout" in data:
            batch["fast_rollout"] = data["fast_rollout"]
        batch["device"] = batch["f_imgseq"].device

        if "meta" in data:
            batch["meta"] = data["meta"]
        else:
            batch["meta"] = None

        if "text_embed" in batch:
            batch["encoded_text"] = batch["text_embed"].cuda()
        else:
            if "caption" in data:
                batch["caption"] = [data["caption"]]
            else:
                batch["caption"] = [""]
            batch["has_text"] = torch.tensor([True])
            batch["encoded_text"] = self.encode_text(
                batch["caption"], batch["has_text"]
            )
            
        batch["f_cliffcam"] = compute_bbox_info_bedlam(
            batch["bbx_xys"], batch["K_fullimg"]
        ).cuda()

        condition_mask = dict()
        condition_mask["has_img_mask"] = data["mask"]["has_img_mask"][None].cuda()
        condition_mask["has_2d_mask"] = data["mask"]["has_2d_mask"][None].cuda()
        condition_mask["has_cam_mask"] = (
            data["mask"]["has_cam_mask"][None].cuda().clone()
        )
        kp2d_conf = data["kp2d"][..., 2][None].cuda()
        condition_mask["j2d_visible_mask"] = kp2d_conf > 0.7
        batch["condition_mask"] = condition_mask

        if self.model_cfg.normalize_cam_angvel:
            batch["f_cam_angvel"] = (
                batch["f_cam_angvel"] - self.cam_angvel_mean
            ) / self.cam_angvel_std

        if "multi_text_data" in batch["meta"][0]:
            if "text_embed" not in batch["meta"][0]["multi_text_data"]:
                multi_text_data = batch["meta"][0]["multi_text_data"]
                num_text = len(multi_text_data["caption"])
                text_embed = self.encode_text(
                    multi_text_data["caption"], torch.tensor([True] * num_text)
                )
                batch["meta"][0]["multi_text_data"]["text_embed"] = text_embed

        batch = self.create_condition_mask(
            batch, cond_mask_cfg=None, mode=None, train=False
        )

        if self.pipeline.args.infer_version == 3:
            postproc = False
        else:
            postproc = postproc
        print(f"Preproc taken: {time.time() - now}")
        now = time.time()
        outputs = self.pipeline.forward(
            batch,
            train=False,
            postproc=postproc,
            static_cam=static_cam,
            test_mode=test_mode,
            progress=progress
        )

        pred = {
            "smpl_params_global": {
                k: v[0] for k, v in outputs["pred_smpl_params_global"].items()
            },
            "smpl_params_incam": {
                k: v[0] for k, v in outputs["pred_smpl_params_incam"].items()
            },
            "K_fullimg": data["K_fullimg"],
            "net_outputs": outputs,  # intermediate outputs
        }
        print(f"Demo taken: {time.time() - now}")
        return pred

    def configure_optimizers(self):
        params = []
        for k, v in self.named_parameters():
            if v.requires_grad:
                params.append(v)
        optimizer = self.optimizer(params=params)

        if self.scheduler is None or self.scheduler["scheduler"] is None:
            return optimizer

        scheduler = dict(self.scheduler)
        scheduler["scheduler"] = instantiate(
            scheduler["scheduler"], optimizer=optimizer
        )
        return [optimizer], [scheduler]

    # ============== Utils ================= #
    def on_save_checkpoint(self, checkpoint) -> None:
        for ig_keys in self.ignored_weights_prefix:
            for k in list(checkpoint["state_dict"].keys()):
                if k.startswith(ig_keys):
                    # Log.info(f"Remove key `{ig_keys}' from checkpoint.")
                    checkpoint["state_dict"].pop(k)

    def load_pretrained_model(self, ckpt_path):
        """Load pretrained checkpoint, and assign each weight to the corresponding part."""
        Log.info(f"[PL-Trainer] Loading ckpt: {ckpt_path}")

        ckpt = torch.load(ckpt_path, "cpu")
        state_dict = ckpt["state_dict"]
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        real_missing = []
        for k in missing:
            ignored_when_saving = any(
                k.startswith(ig_keys) for ig_keys in self.ignored_weights_prefix
            )
            if not ignored_when_saving:
                real_missing.append(k)

        if len(real_missing) > 0:
            Log.warn(f"Missing keys: {real_missing}")
        if len(unexpected) > 0:
            Log.warn(f"Unexpected keys: {unexpected}")


# ============================================================================ #
# SparseToSmplxRefinerModel
# ============================================================================ #


class SparseToSmplxRefinerModel(MotionModel):
    """LightningModule for sparse-vertex to SMPL-X refiner training."""

    def __init__(
        self,
        pipeline,
        optimizer=None,
        scheduler=None,
        model_cfg=None,
        ignored_weights_prefix=None,
    ):
        pl.LightningModule.__init__(self)
        if ignored_weights_prefix is None:
            ignored_weights_prefix = [
                "pipeline.endecoder",
                "pipeline.refiner.sparse_model",
            ]
        self._init_common(
            pipeline,
            optimizer,
            scheduler,
            model_cfg,
            ignored_weights_prefix,
            default_train_modes=["sparse_to_smplx"],
        )
        self.weights = self.pipeline.weights

    def prepare_batch(self, batch, mode=None):
        del mode
        if "device" not in batch:
            batch["device"] = batch["smpl_params_c"]["body_pose"].device
        if "B" not in batch:
            batch["B"] = batch["smpl_params_c"]["body_pose"].shape[0]
        if "L" not in batch:
            batch["L"] = batch["smpl_params_c"]["body_pose"].shape[1]
        return batch

    def training_step(self, batch, batch_idx):
        del batch_idx
        batch["current_epoch"] = self.current_epoch
        batch = self.prepare_batch(batch)
        outputs = self.pipeline.forward(batch, train=True)
        batch_size = batch.get("B", 1)
        log_kwargs = {
            "on_epoch": True,
            "prog_bar": True,
            "logger": True,
            "sync_dist": True,
            "batch_size": batch_size,
        }
        self.log("train/loss", outputs["loss"], **log_kwargs)
        for k, v in outputs.items():
            if "_loss" in k:
                self.log(f"train/{k}", v, **log_kwargs)
        return outputs

    def squeeze_validation_outputs(self, outputs):
        param_keys = [
            "pred_smpl_params",
            "pred_smpl_params_incam",
            "stage1_smpl_params_incam",
        ]
        for key in param_keys:
            if key in outputs:
                outputs[key] = {
                    k: v[0] if isinstance(v, torch.Tensor) and v.dim() >= 3 else v
                    for k, v in outputs[key].items()
                }

        sequence_keys = [
            "target_vertices",
            "target_vertices_input",
            "target_verts437",
            "target_support132",
            "target_c_joints17",
            "pred_vertices",
            "pred_verts437",
            "pred_support132",
            "pred_c_joints17",
        ]
        for key in sequence_keys:
            if key in outputs and isinstance(outputs[key], torch.Tensor):
                value = outputs[key]
                if value.dim() >= 3 and value.shape[0] == 1:
                    outputs[key] = value[0]
        return outputs

    def validation_step(self, batch, batch_idx=0, dataloader_idx=0):
        del batch_idx, dataloader_idx
        batch = self.prepare_batch(batch)
        outputs = self.pipeline.forward(batch, train=False, compute_loss=True)
        if batch.get("B", 1) == 1:
            outputs = self.squeeze_validation_outputs(outputs)
        batch_size = batch.get("B", 1)
        log_kwargs = {
            "on_epoch": True,
            "prog_bar": False,
            "logger": True,
            "sync_dist": True,
            "batch_size": batch_size,
        }
        self.log("val/loss", outputs["loss"], **log_kwargs)
        for k, v in outputs.items():
            if "_loss" in k:
                self.log(f"val/{k}", v, **log_kwargs)
        outputs["length"] = batch["length"]
        outputs["meta"] = batch.get("meta")
        return outputs


# FlowBodyCompleter


class FlowBodyCompleter(MotionModel):
    """LightningModule for training InpaintDenoiserRoPE.

    Subclasses MotionModel to reuse:
        configure_optimizers, on_save_checkpoint, load_pretrained_model,
        normalize_attr, test_step/predict_step aliasing.

    Skips MotionModel.__init__ (pipeline/endecoder structure is incompatible).

    Condition flow (mirrors GENMO):
        prepare_batch  →  sets batch["target_x"], batch["motion"], batch["obs"]
        _embed_f_cond  →  kp2d + given_params → batch["f_cond"]
        train_step     →  diffusion forward + MSE + static_conf losses

    Inpainting enforcement for the current inpainting-full path is handled by the
    fixed `target_x_mask` / `motion_mask` convention:
        q_sample(..., known_mask=motion_mask) during training
        ddim_img2img_sample_loop(..., known_x=target_x, known_mask=target_x_mask)
        during inference
    """

    def __init__(
        self,
        pipeline,                               # cfg for inpainting Pipeline
        optimizer=None,
        scheduler=None,
        model_cfg=None,
        ignored_weights_prefix=["smplx"],
    ):
        # Call shared init (smplx, timing, train_modes, normalizer_stats, etc.)
        pl.LightningModule.__init__(self)
        self._init_common(pipeline, optimizer, scheduler, model_cfg, ignored_weights_prefix, default_train_modes=["inpainting"])

        # ------------------------------------------------------------------ #
        # Condition embedders — driven by pipeline.args.in_attr (mirrors GENMO)
        # ------------------------------------------------------------------ #
        latent_dim = self.pipeline.args_denoiser3d.get("latent_dim", 512)
        self.latent_dim = latent_dim
        dropout = model_cfg.get("dropout", 0.1)

        # Dimension spec for each supported condition key
        self.f_condition_dim = {
            "obs":          (self.J_dim, 3),   # kp2d with confidence
            "obs_rays":     (self.J_dim, 4),   # unit camera ray + confidence
            "given_params": (19,),     # global_orient_r6d(6) + transl(3) + betas(10)
            "given_poses":  (3 * (1 + len(self.endecoder.torso_joint_idx)),),  # global_orient_c(3) + torso body_pose aa
            "f_cliffcam":   (3,),      # bbox focal-length camera info
            "f_imgseq":     (1024,),   # ViT image features
            "f_cam_angvel": (6,),      # camera angular velocity (6D rotation)
            "f_cam_t_vel":  (3,),      # camera translation velocity
        }

        # Keys whose embedding is always included in f_uncond (spatial anchor, not zeroed for CFG).
        # All others go to f_cond only — CFG scale applies to them.
        self.uncond_passthrough = {"given_params", "given_poses"}

        # Instantiate one embedder per key declared in pipeline.args.in_attr
        for k in self.pipeline.args.in_attr:
            if k in ("obs", "obs_unnormalized"):
                # Identical to GENMO: learned positional encoding over 17 joints.
                # obs and obs_unnormalized share the same weights (never used simultaneously).
                self.learned_pos_linear = nn.Linear(2, 32)
                self.learned_pos_params = nn.Parameter(
                    torch.randn(self.J_dim, 32), requires_grad=True
                )
                self.embed_noisyobs = Mlp(
                    self.J_dim * 32,
                    hidden_features=latent_dim * 2,
                    out_features=latent_dim,
                    drop=dropout,
                )
            elif k == "obs_rays":
                self.learned_ray_linear = nn.Linear(3, 32)
                self.learned_ray_params = nn.Parameter(
                    torch.randn(self.J_dim, 32), requires_grad=True
                )
                self.embed_obsrays = Mlp(
                    self.J_dim * 32,
                    hidden_features=latent_dim * 2,
                    out_features=latent_dim,
                    drop=dropout,
                )
            elif k == "given_params":
                given_params_dim = model_cfg.get(
                    "given_params_dim", self.f_condition_dim["given_params"][0]
                )
                self.given_params_embedder = nn.Sequential(
                    nn.Linear(given_params_dim, latent_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    zero_module(nn.Linear(latent_dim, latent_dim)),
                )
            elif k == "given_poses":
                given_poses_dim = self.f_condition_dim["given_poses"][0]
                self.given_poses_embedder = nn.Sequential(
                    nn.Linear(given_poses_dim, latent_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    zero_module(nn.Linear(latent_dim, latent_dim)),
                )
            elif k == "f_cliffcam":
                self.cliffcam_embedder = nn.Sequential(
                    nn.Linear(self.f_condition_dim["f_cliffcam"][0], latent_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    zero_module(nn.Linear(latent_dim, latent_dim)),
                )
            elif k == "f_imgseq":
                self.imgseq_embedder = nn.Sequential(
                    nn.LayerNorm(self.f_condition_dim["f_imgseq"][0]),
                    zero_module(nn.Linear(self.f_condition_dim["f_imgseq"][0], latent_dim)),
                )
            elif k == "f_cam_angvel":
                self.cam_angvel_embedder = nn.Sequential(
                    nn.Linear(self.f_condition_dim["f_cam_angvel"][0], latent_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    zero_module(nn.Linear(latent_dim, latent_dim)),
                )
            elif k == "f_cam_t_vel":
                self.cam_t_vel_embedder = nn.Sequential(
                    nn.Linear(self.f_condition_dim["f_cam_t_vel"][0], latent_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    zero_module(nn.Linear(latent_dim, latent_dim)),
                )
            else:
                raise ValueError(
                    f"FlowBodyCompleter: unsupported condition key '{k}' in "
                    f"pipeline.args.in_attr. Supported: {list(self.f_condition_dim)}"
                )

        if self.model_cfg.normalize_cam_angvel:
            cam_angvel_stats = stats_compose.cam_angvel["manual"]
            self.register_buffer(
                "cam_angvel_mean",
                torch.tensor(cam_angvel_stats["mean"]),
                persistent=False,
            )
            self.register_buffer(
                "cam_angvel_std",
                torch.tensor(cam_angvel_stats["std"]),
                persistent=False,
            )
            
        # to the rotation target. Derived from denoiser config so pipeline and LM agree.
        self.body_pose_dim = self.pipeline.denoiser3d.denoiser.body_pose_dim
        self.joint_pos_dim = getattr(self.endecoder, "joint_pos_dim", 0) or 0
        
        # Loss weights — same structure as Pipeline.weights
        self.weights = self.pipeline.weights

    def load_pretrained_model(self, ckpt_path):
        """Load pretrained checkpoint with backward compatibility for inpainting joint_id_emb."""
        Log.info(f"[PL-Trainer] Loading ckpt: {ckpt_path}")

        ckpt = torch.load(ckpt_path, "cpu")
        state_dict = ckpt["state_dict"]
        model_state = self.state_dict()
        state_dict_new = {}
        for k, v in state_dict.items():
            new_key = f"{k}.joint_id_emb"
            if (
                k.endswith(".joint_id_emb")
                and k not in model_state
                and new_key in model_state
            ):
                state_dict_new[new_key] = v
            else:
                state_dict_new[k] = v

        missing, unexpected = self.load_state_dict(state_dict_new, strict=False)
        real_missing = []
        for k in missing:
            ignored_when_saving = any(
                k.startswith(ig_keys) for ig_keys in self.ignored_weights_prefix
            )
            if not ignored_when_saving:
                real_missing.append(k)

        if len(real_missing) > 0:
            Log.warn(f"Missing keys: {real_missing}")
        if len(unexpected) > 0:
            Log.warn(f"Unexpected keys: {unexpected}")
        return ckpt

    # ---------------------------------------------------------------------- #
    # Batch preparation — mirrors GENMO.prepare_batch
    # ---------------------------------------------------------------------- #

    def prepare_batch(self, batch, mode=None):
        """Prepares inpaint-specific batch fields. Mirrors GENMO.prepare_batch.

        Calls endecoder.encode(batch) to set batch["target_x"] (151-dim normalized latent),
        mirroring original GENMO. The actual diffusion target batch["motion"] is set later
        in create_condition_mask to batch["target_body_pose"] (126-dim raw body_pose_r6d).

        Only called during training — validation_step builds its own batch dict directly
        (same pattern as GENMO.validation which never calls prepare_batch).
        """     

        encoded_batch = self.endecoder.encode(batch)
        batch.update(encoded_batch)

        if "given_poses" in self.pipeline.args.in_attr and "smpl_params_c" in batch:
            torso_joint_idx = self.endecoder.torso_joint_idx
            global_orient_c = batch["smpl_params_c"]["global_orient"]
            body_pose = batch["smpl_params_c"]["body_pose"].reshape(batch["B"], batch["L"], 21, 3)
            torso_pose = body_pose[:, :, torso_joint_idx].reshape(batch["B"], batch["L"], -1)
            batch["given_poses"] = torch.cat([global_orient_c, torso_pose], dim=-1)

        # Create augmented noisy-obs fields — shared with FlowBodyCompleter via obs_info
        gt_j3d, gt_verts437 = self.obs_info(batch, batch["B"], batch["L"])

        # GENMO-specific: store extra GT fields used by downstream losses
        root_ = gt_j3d[:, :, [11, 12], :].mean(-2, keepdim=True)
        batch["gt_j3d"] = gt_j3d
        batch["gt_cr_coco17"] = gt_j3d - root_
        batch["gt_c_verts437"] = gt_verts437
        batch["gt_cr_verts437"] = gt_verts437 - root_

        if self.weights.get("static_conf_bce", 0) > 0:
            vel_thr = self.pipeline.static_conf.get("vel_thr", 0.15)
            batch["static_gt"] = self.endecoder.get_static_gt(batch, vel_thr)

    def _ensure_frame_mask_shape(self, mask, B, L, device, name):
        """Normalize per-frame masks to shape (B, L)."""
        if mask is None:
            return None
        if not isinstance(mask, torch.Tensor):
            mask = torch.as_tensor(mask, device=device)
        else:
            mask = mask.to(device=device)
        mask = mask.to(dtype=torch.bool)

        if mask.ndim == 0:
            return mask.expand(B, L).clone()
        if mask.ndim == 1:
            if mask.shape[0] == L:
                return mask[None].expand(B, -1).clone()
            if mask.shape[0] == B:
                return mask[:, None].expand(-1, L).clone()
        elif mask.ndim == 2:
            if mask.shape == (B, L):
                return mask.clone()
            if mask.shape == (1, L):
                return mask.expand(B, -1).clone()
            if mask.shape == (B, 1):
                return mask.expand(-1, L).clone()
            if mask.shape == (L, 1) and B == 1:
                return mask.transpose(0, 1).clone()
            if mask.shape == (1, 1):
                return mask.expand(B, L).clone()

        raise ValueError(
            f"{name} must broadcast to shape {(B, L)}, got {tuple(mask.shape)}"
        )

    def _ensure_joint_mask_shape(self, mask, B, L, J, device, name):
        """Normalize per-joint visibility masks to shape (B, L, J)."""
        if mask is None:
            return None
        if not isinstance(mask, torch.Tensor):
            mask = torch.as_tensor(mask, device=device)
        else:
            mask = mask.to(device=device)
        mask = mask.to(dtype=torch.bool)

        if mask.ndim == 2:
            if mask.shape == (L, J):
                return mask[None].expand(B, -1, -1).clone()
            if mask.shape == (B, J) and L == 1:
                return mask[:, None, :].clone()
        elif mask.ndim == 3:
            if mask.shape == (B, L, J):
                return mask.clone()
            if mask.shape == (1, L, J):
                return mask.expand(B, -1, -1).clone()
            if mask.shape == (B, 1, J):
                return mask.expand(-1, L, -1).clone()

        raise ValueError(
            f"{name} must broadcast to shape {(B, L, J)}, got {tuple(mask.shape)}"
        )
            
    def create_condition_mask(self, batch, cond_mask_cfg=None, mode=None, train=False):
        """Embeds kp2d + given_params → batch["f_cond"] + batch["f_uncond"].

        Mirrors GENMO.create_condition_mask.
        f_uncond = given_params only (kp2d zeroed out), for CFG compatibility.
        kp2d_conf_thr controls the keypoint confidence threshold (model_cfg, default 0.5).
        """
        B, L, device = batch["B"], batch["L"], batch["device"]
        kp2d_conf_thr = self.model_cfg.get("kp2d_conf_thr", 0.5)

        # Condition availability masks — set by prepare_batch / validation_step
        _ones = torch.ones(B, L, dtype=torch.bool, device=device)
        _cm = batch.get("condition_mask", {})
        has_img_mask = self._ensure_frame_mask_shape(
            _cm.get("has_img_mask", _ones), B, L, device, "has_img_mask"
        )[:, :, None]
        has_cam_mask = self._ensure_frame_mask_shape(
            _cm.get("has_cam_mask", _ones), B, L, device, "has_cam_mask"
        )[:, :, None]
        has_2d_mask_base = self._ensure_frame_mask_shape(
            _cm.get("has_2d_mask", _ones), B, L, device, "has_2d_mask"
        )

        # j2d_visible_mask: per-joint visibility (B, L, J) — set by prepare_batch (train)
        # and validation_step (val). Mirrors GENMO.create_condition_mask.
        _j2d_vm = _cm.get("j2d_visible_mask", None)
        if _j2d_vm is not None:
            j2d_visible_mask = self._ensure_joint_mask_shape(
                _j2d_vm,
                B,
                L,
                batch["kp2d"].shape[-2],
                device,
                "j2d_visible_mask",
            )
            j2d_visible_mask = j2d_visible_mask & has_2d_mask_base[:, :, None]
        else:
            # fallback: derive from whichever obs variant is present
            _obs_ref = batch.get("obs", batch.get("obs_unnormalized", batch.get("obs_rays")))
            vis_idx = 3 if _obs_ref.shape[-1] == 4 else 2
            j2d_visible_mask = _obs_ref[..., vis_idx] > kp2d_conf_thr
        # Dynamically gate has_2d_mask by joint count (mirrors GENMO)
        has_2d_mask = (j2d_visible_mask.sum(dim=-1) > 3)[:, :, None]  # (B, L, 1)

        f_cond = torch.zeros(B, L, self.latent_dim, device=device)
        f_uncond = torch.zeros(B, L, self.latent_dim, device=device)

        cfg_match_train_uncond = self.model_cfg.get("cfg_match_train_uncond", False)
        cond_only_drop_prob = self.model_cfg.get("condition_dropout", {}).get("cond_only_drop_prob", 0.0)
        if train and cond_only_drop_prob > 0:
            cond_only_keep_base = (
                torch.rand(B, device=device) >= cond_only_drop_prob
            ).float()
        else:
            cond_only_keep_base = None

        def _shared_cond_only_keep(x):
            if cond_only_keep_base is None:
                return 1.0
            return cond_only_keep_base.view((B,) + (1,) * (x.ndim - 1))

        # Embed each condition declared in pipeline.args.in_attr (mirrors GENMO loop)
        for k in self.pipeline.args.in_attr:
            if k in ("obs", "obs_unnormalized"):
                # obs: bbox-relative normalized coords.
                # obs_unnormalized: focal-length normalized (camera angular space).
                # Both share the same embedder weights (never used simultaneously).
                obs_in = batch["obs" if k == "obs" else "obs_unnormalized"].clone()
                obs_in = obs_in * j2d_visible_mask[:, :, :, None]  # gate by joint visibility
                obs_in = obs_in * _shared_cond_only_keep(obs_in)
                visible_mask = obs_in[..., [2]] > kp2d_conf_thr    # (B, L, J, 1)
                obs_in[~visible_mask[..., 0]] = 0
                f_obs = self.learned_pos_linear(obs_in[..., :2])   # (B, L, J, 32)
                f_obs = (
                    f_obs * visible_mask
                    + self.learned_pos_params[None, None] * ~visible_mask
                )
                f_obs = self.embed_noisyobs(f_obs.view(B, L, -1))  # (B, L, D)
                f_cond = f_cond + f_obs
                if cfg_match_train_uncond:
                    f_obs_uncond = self.learned_pos_params[None, None].expand(B, L, -1, -1)
                    f_obs_uncond = self.embed_noisyobs(f_obs_uncond.reshape(B, L, -1))
                    f_uncond = f_uncond + f_obs_uncond
            elif k == "obs_rays":
                obs_rays = batch["obs_rays"].clone()
                obs_rays = obs_rays * j2d_visible_mask[:, :, :, None]
                obs_rays = obs_rays * _shared_cond_only_keep(obs_rays)
                visible_mask = obs_rays[..., [3]] > kp2d_conf_thr
                obs_rays[~visible_mask[..., 0]] = 0
                f_obs_rays = self.learned_ray_linear(obs_rays[..., :3])
                f_obs_rays = (
                    f_obs_rays * visible_mask
                    + self.learned_ray_params[None, None] * ~visible_mask
                )
                f_obs_rays = self.embed_obsrays(f_obs_rays.view(B, L, -1))
                f_cond = f_cond + f_obs_rays
                if cfg_match_train_uncond:
                    f_obs_rays_uncond = self.learned_ray_params[None, None].expand(B, L, -1, -1)
                    f_obs_rays_uncond = self.embed_obsrays(f_obs_rays_uncond.reshape(B, L, -1))
                    f_uncond = f_uncond + f_obs_rays_uncond
            elif k == "given_params":
                f_given = self.given_params_embedder(batch["given_params"])
                f_cond = f_cond + f_given
                f_uncond = f_uncond + f_given  # spatial anchor — always in uncond
            elif k == "given_poses":
                f_given_poses = self.given_poses_embedder(batch["given_poses"])
                f_cond = f_cond + f_given_poses
                f_uncond = f_uncond + f_given_poses
            elif k == "f_cliffcam":
                # Masked by has_2d_mask; added to both cond and uncond (mirrors GENMO)
                f = self.cliffcam_embedder(batch["f_cliffcam"]) * has_2d_mask.float()
                f_cond = f_cond + f
                f_uncond = f_uncond + f
            elif k == "f_imgseq":
                # Masked by has_img_mask; image evidence is cond-only for CFG.
                imgseq_in = batch["f_imgseq"]
                if cfg_match_train_uncond:
                    imgseq_in = imgseq_in * _shared_cond_only_keep(imgseq_in)
                    f = self.imgseq_embedder(imgseq_in) * has_img_mask.float()
                else:
                    f = self.imgseq_embedder(imgseq_in) * has_img_mask.float()
                    f = f * _shared_cond_only_keep(f)
                f_cond = f_cond + f
                if cfg_match_train_uncond:
                    f_uncond = f_uncond + (
                        self.imgseq_embedder(torch.zeros_like(batch["f_imgseq"]))
                        * has_img_mask.float()
                    )
            elif k == "f_cam_angvel":
                if "f_cam_angvel" not in batch:
                    f_cam_angvel = batch["cam_angvel"]
                    if self.model_cfg.normalize_cam_angvel:
                        f_cam_angvel = (f_cam_angvel - self.cam_angvel_mean) / self.cam_angvel_std
                    batch["f_cam_angvel"] = f_cam_angvel
                # Masked by has_cam_mask; added to both cond and uncond (mirrors GENMO)
                f = self.cam_angvel_embedder(batch["f_cam_angvel"]) * has_cam_mask.float()
                f_cond = f_cond + f
                f_uncond = f_uncond + f
            elif k == "f_cam_t_vel":
                # Masked by has_cam_mask; added to both cond and uncond (mirrors GENMO)
                cam_tvel = batch.get(
                    "f_cam_t_vel",
                    batch.get(
                        "cam_tvel",
                        torch.zeros(B, L, 3, dtype=f_cond.dtype, device=device),
                    ),
                )
                f = self.cam_t_vel_embedder(cam_tvel) * has_cam_mask.float()
                f_cond = f_cond + f
                f_uncond = f_uncond + f
            else:
                raise ValueError(f"FlowBodyCompleter: unknown in_attr key '{k}'")

        # Zero out padding frames
        batch["f_cond"] = f_cond
        batch["f_uncond"] = f_uncond

        # motion: diffusion target — see EnDecoder.build_inpaint_target for details.
        vis_mask = length_to_mask(batch["length"], L)
        batch["motion"] = batch["target_x"] * vis_mask[..., None].float()
        batch["motion_mask"] = batch["target_x_mask"] * vis_mask[..., None].float()

        # Pass normalizer stats so InpaintPipeline can denormalize pred_x before FK loss
        return batch

    def condition_processing(self, batch):
        """Prepare shared inpainting condition fields for validation, predict.

        This consolidates the common auxiliary-condition path:
        - condition availability masks
        - obs / obs_unnormalized / obs_rays
        - f_cliffcam / f_cam_angvel / f_imgseq
        """

        if "T_w2c" not in batch and "gt_T_w2c" in batch:
            batch["T_w2c"] = batch["gt_T_w2c"]

        if "offset" not in batch and "smpl_params_w" in batch:
            betas = batch["smpl_params_w"]["betas"]
            skeleton = self.endecoder.smplx_model.get_skeleton(betas)[:, :, 0]
            batch["offset"] = skeleton

        if "kp2d" in batch and batch["kp2d"].shape[-2] == 17 and self.J_dim == 21:
            batch["kp2d"] = coco17_to_smplx21_batch(batch["kp2d"])

        mask_dict = batch.get("mask", {})
        if isinstance(mask_dict, dict):
            ones = torch.ones(batch["B"], batch["L"], dtype=torch.bool, device=batch["device"])
            batch["mask"] = mask_dict.copy()
            for key, default in {
                "valid": ones,
                "has_img_mask": ones,
                "has_2d_mask": ones,
                "has_cam_mask": ones,
            }.items():
                batch["mask"][key] = self._ensure_frame_mask_shape(
                    mask_dict.get(key, default),
                    batch["B"],
                    batch["L"],
                    batch["device"],
                    key,
                )
            j2d_visible_mask = batch["kp2d"][..., 2] > 0.5
            batch["condition_mask"] = {
                "has_img_mask": batch["mask"]["has_img_mask"],
                "has_2d_mask": batch["mask"]["has_2d_mask"],
                "has_cam_mask": batch["mask"]["has_cam_mask"],
                "j2d_visible_mask": j2d_visible_mask,
            }

        if "obs" in self.pipeline.args.in_attr and "kp2d" in batch:
            if "bbx_xys" in batch:
                batch["obs"] = normalize_kp2d(batch["kp2d"], batch["bbx_xys"])
            else:
                batch["obs"] = batch["kp2d"]

        if "f_cam_angvel" in self.pipeline.args.in_attr and "cam_angvel" in batch:
            f_cam_angvel = batch["cam_angvel"]
            if self.model_cfg.normalize_cam_angvel:
                f_cam_angvel = (f_cam_angvel - self.cam_angvel_mean) / self.cam_angvel_std
            batch["f_cam_angvel"] = f_cam_angvel

        if "f_cam_t_vel" in self.pipeline.args.in_attr and "cam_tvel" in batch:
            f_cam_t_vel = batch["cam_tvel"]
            # if self.model_cfg.normalize_cam_t_vel:
            #     f_cam_t_vel = (f_cam_t_vel - self.cam_t_vel_mean) / self.cam_t_vel_std
            batch["f_cam_t_vel"] = f_cam_t_vel
        # if "f_cam_t_vel" in self.pipeline.args.in_attr and "cam_tvel" not in batch:
        #     T_w2c = batch.get("T_w2c", batch.get("gt_T_w2c", None))
        #     if T_w2c is not None:
        #         batch["cam_tvel"] = compute_cam_tvel(normalize_T_w2c(T_w2c)[..., :3, 3])

        if "f_cliffcam" in self.pipeline.args.in_attr and "bbx_xys" in batch and "K_fullimg" in batch:
            batch["f_cliffcam"] = compute_bbox_info_bedlam(batch["bbx_xys"], batch["K_fullimg"])

        if "f_imgseq" in self.pipeline.args.in_attr and "f_imgseq" in batch:
            batch["f_imgseq"] = batch["f_imgseq"]

        if "given_poses" in self.pipeline.args.in_attr and "smpl_params_c" in batch:
            torso_joint_idx = self.endecoder.torso_joint_idx
            global_orient_c = batch["smpl_params_c"]["global_orient"]
            body_pose = batch["smpl_params_c"]["body_pose"].reshape(batch["B"], batch["L"], 21, 3)
            torso_pose = body_pose[:, :, torso_joint_idx].reshape(batch["B"], batch["L"], -1)
            batch["given_poses"] = torch.cat([global_orient_c, torso_pose], dim=-1)

        if "obs_unnormalized" in self.pipeline.args.in_attr and "K_fullimg" in batch:
            fl = batch["K_fullimg"][..., 0, 0][..., None]
            cx = batch["K_fullimg"][..., 0, 2][..., None]
            cy = batch["K_fullimg"][..., 1, 2][..., None]
            kp2d_xy = batch["kp2d"][..., :2]
            obs_unnorm_xy = torch.stack([
                (kp2d_xy[..., 0] - cx) / fl,
                (kp2d_xy[..., 1] - cy) / fl,
            ], dim=-1)
            batch["obs_unnormalized"] = torch.cat(
                [obs_unnorm_xy, batch["kp2d"][..., [2]]], dim=-1
            )

        if "obs_rays" in self.pipeline.args.in_attr and "K_fullimg" in batch:
            obs_rays = kp2d_to_cam_rays(batch["kp2d"][..., :2], batch["K_fullimg"])
            batch["obs_rays"] = torch.cat([obs_rays, batch["kp2d"][..., [2]]], dim=-1)

        return batch

    def training_step(self, batch, batch_idx):
        """Mirrors GENMO.training_step for inpainting modes, including optional regression."""
        def append_mode_to_loss(outputs, mode):
            for k in list(outputs.keys()):
                if "_loss" in k or k == "loss":
                    outputs[f"Loss_{mode}/{k}"] = outputs.pop(k)
            return outputs

        outputs = {"loss": 0}
        with Timer("train_step", enabled=self.timing):
            for mode in self.train_modes:
                batch["current_epoch"] = self.current_epoch
                self.prepare_batch(batch, mode)
                outputs_mode = self.train_step(batch, batch_idx, mode=mode)
                outputs["loss"] += outputs_mode["loss"]
                append_mode_to_loss(outputs_mode, mode)
                outputs.update(outputs_mode)
                if mode == "regression" and any(m in {"inpainting", "inpainting_full"} for m in self.train_modes):
                    batch["regression_outputs"] = outputs_mode.copy()

        batch_size = batch.get("B", 1)
        log_kwargs = {
            "on_epoch": True,
            "prog_bar": True,
            "logger": True,
            "sync_dist": True,
            "batch_size": batch_size,
        }
        self.log("train/loss", outputs["loss"], **log_kwargs)
        for k, v in outputs.items():
            if "_loss" in k:
                self.log(k, v, **log_kwargs)
        return outputs

    def train_step(self, batch, batch_idx, mode="inpainting"):
        """Inpaint diffusion training step.  Mirrors GENMO.train_step.
        mode="inpainting" is the canonical mode; behaves like "diffusion" in InpaintGENMODiffusion.
        """
        assert mode in ["regression", "inpainting", "inpainting_full"], (
            f"FlowBodyCompleter only supports mode='regression', 'inpainting', or "
            f"'inpainting_full', got {mode!r}"
        )
        batch = batch.copy()
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.detach().clone()
        cond_mask_cfg = self.model_cfg.get("condition_mask", {})
        batch = self.create_condition_mask(batch, cond_mask_cfg, mode, train=True)
        outputs = self.pipeline.forward(batch, train=True, mode=mode)
        outputs["batch_size"] = batch["B"]
        return outputs

    # ---------------------------------------------------------------------- #
    # Validation — DDIM inpainting inference
    # ---------------------------------------------------------------------- #

    def validation_step(self, batch, batch_idx=0, dataloader_idx=0, 
                        progress=False, postproc=True, return_mid=False,
                        ratio=1.0, use_cond=False, cfg_scale=None, inference_steps=50):
        """Mirrors GENMO.validation — does NOT call prepare_batch (same as GENMO pattern).

        Builds batch_ manually with zero target_body_pose placeholder.
        DDIM inference (forward_test) never reads motion/target — starts from pure noise.
        """
        eval_mode = "regression" if self.train_modes == ["regression"] else None
        
        encoded_batch = self.endecoder.encode(batch, for_eval=True)
        batch.update(encoded_batch)
        batch = self.condition_processing(batch)
        batch = self.create_condition_mask(batch, cond_mask_cfg=None, mode=eval_mode, train=False)

        outputs = self.pipeline.forward(batch, train=False,
            mode=eval_mode, 
            progress=progress, postproc=postproc, return_mid=return_mid,
            ratio=ratio, use_cond=use_cond, cfg_scale=cfg_scale, inference_steps=inference_steps)

        # Squeeze batch dim (B=1 at validation) for smpl_params dicts
        if "pred_smpl_params_global" in outputs:
            outputs["pred_smpl_params_global"] = {
                k: v[0] for k, v in outputs["pred_smpl_params_global"].items()
            }
        if "pred_smpl_params_incam" in outputs:
            outputs["pred_smpl_params_incam"] = {
                k: v[0] for k, v in outputs["pred_smpl_params_incam"].items()
            }
        outputs["length"] = batch["length"]
        outputs["meta"] = batch.get("meta")

        if "pred_joint_pos" in outputs:
            if self.endecoder.joint_pos_space == "camera":
                outputs["pred_joints_cam"] = outputs['pred_joint_pos'][0]
            else:
                outputs["pred_joints_global"] = outputs['pred_joint_pos'][0]

        return outputs

    # ---------------------------------------------------------------------- #
    # Predict — single-sample inpainting inference
    # ---------------------------------------------------------------------- #
    @torch.no_grad()
    def get_data_for_predict(self, length, height, width, 
                             smpl_params_c, smpl_params_w, K_fullimg,
                             bbx_xys, vitpose, 
                             vit_features, R_w2c, video_path=None, 
                             mode="inpainting"):
        data_genmo = {
            'meta': [{"mode": mode}],
            'length': torch.tensor(length)[None],
            'smpl_params_c': {k: v[None] for k, v in smpl_params_c.items()},
            'smpl_params_w': {k: v[None] for k, v in smpl_params_w.items()},
            'bbx_xys': bbx_xys[None],
            'K_fullimg': K_fullimg[None],
            'f_imgseq': vit_features[None],
            'kp2d': vitpose[None],
            'cam_angvel': compute_cam_angvel(R_w2c)[None],
            'R_w2c': R_w2c[None],
            'gender': ['neutral'],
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
        betas = data_genmo["smpl_params_w"]["betas"]
        skeleton = self.endecoder.smplx_model.get_skeleton(betas)[:, :, 0]  # (B, L, 3)
        data_genmo['offset'] = skeleton
        return data_genmo

    @torch.no_grad()
    def predict(self, batch, progress=False, postproc=True, cfg_scale=None):
        """Stage-2 inpainting inference on a single (unbatched) data sample.

        Two-stage pipeline:
          Stage 1 (torso anchor): coarse full-body estimate — global_orient, transl,
                           betas, ALL body_pose joints.
          Stage 2 (this):  re-generates the model-predicted subset of the fixed
                           inpainting-full target under the configured mask.

        Args:
            data: dict with keys:
                smpl_params_w  : dict  world-space SMPL params from stage 1
                                 (body_pose(L,63), global_orient(L,3),
                                  transl(L,3), betas(10 or L,10))
                kp2d           : (L, J, 3)  2D keypoints with confidence
                length         : int or scalar tensor — actual sequence length
                bbx_xys (opt.) : (L, 3)  bounding box; if provided kp2d is
                                          normalised, otherwise used raw

        Returns:
            dict: SMPL axis-angle params (body_pose, global_orient, transl, betas)
            plus pred_body_pose_r6d and given_params for downstream use.
        """
        # batch = {
        #     "length": torch.tensor([data["K_fullimg"].shape[0]]).cuda(),
        #     "K_fullimg": data["K_fullimg"][None],
        #     "mode": data['meta'][0].get("mode", "inpainting"),
        #     "smpl_params_w": {k: v[None].cuda() for k, v in data["smpl_params_w"].items()},
        #     "smpl_params_c": {k: v[None].cuda() for k, v in data["smpl_params_c"].items()},
        # }
        eval_mode = "regression" if self.train_modes == ["regression"] else None

        batch = move_data_to_device(batch, self.device)
        encoded_batch = self.endecoder.encode(batch, for_eval=True)
        batch.update(encoded_batch)
        batch = self.condition_processing(batch)
        batch = self.create_condition_mask(
            batch, cond_mask_cfg=None, mode=eval_mode, train=False
        )

        outputs = self.pipeline.forward(
            batch,
            train=False,
            mode=eval_mode,
            progress=progress,
            postproc=postproc,
            cfg_scale=cfg_scale,
        )

        pred = {
            "K_fullimg": batch["K_fullimg"][0],
            "net_outputs": outputs,  # intermediate outputs
        }
        if "pred_smpl_params_global" in outputs:
            pred["pred_smpl_params_global"] = {
                k: v[0] for k, v in outputs["pred_smpl_params_global"].items()
            }
        if "pred_smpl_params_incam" in outputs:
            pred["pred_smpl_params_incam"] = {
                k: v[0] for k, v in outputs["pred_smpl_params_incam"].items()
            }
        for key in [
            "pred_cr_verts437",
            "pred_c_verts437",
            "pred_cr_verts569",
            "pred_c_verts569",
            "pred_cr_support132",
            "pred_c_support132",
            "pred_cr_joints17",
            "pred_c_joints17",
        ]:
            if key in outputs:
                pred[key] = outputs[key][0]
        if "pred_joint_pos" in outputs:
            if self.endecoder.joint_pos_space == "camera":
                pred["pred_joints_cam"] = outputs['pred_joint_pos'][0]
            else:
                pred["pred_joints_global"] = outputs['pred_joint_pos'][0]
        return pred
