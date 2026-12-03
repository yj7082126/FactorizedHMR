import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra.utils import instantiate
from torch.cuda.amp import autocast

from factorized_hmr.diffusion_utils.custom_qsample import StructuredQSamplerInpaint
from factorized_hmr.utils.net_utils import get_scheduled_loss_weight, length_to_mask
from factorized_hmr.utils.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)
from factorized_hmr.network.endecoder import EnDecoder
from factorized_hmr.network.postprocess import (
    pp_static_joint,
    pp_static_joint_cam,
    process_ik,
)
from factorized_hmr.utils.geo.hmr_cam import (
    compute_transl_full_cam,
    get_a_pred_cam,
    perspective_projection,
    project_to_bi01,
)
from factorized_hmr.utils.geo.hmr_global import (
    get_c_rootparam,
    get_smpl_params_w_Rt_v2,
    get_static_joint_mask,
    rollout_local_transl_vel,
)
from factorized_hmr.utils.geo.augment_noisy_pose import SMPLX21_TREE
from factorized_hmr.diffusion_utils.optimization_functions import ProjectedDirectGuidance
from factorized_hmr.network.sparse_to_smplx import Stage1AnchoredSparseToSmplxRefiner
from factorized_hmr.utils.smplx_utils import build_bodypart_idx_437
from factorized_hmr.utils.vis.cv2_utils import coco17_to_smplx21_batch

_SINGLE_PARENT_BONE_JOINTS = [
    joint_idx for joint_idx in range(1, len(SMPLX21_TREE))
    if isinstance(SMPLX21_TREE[joint_idx], int) and SMPLX21_TREE[joint_idx] >= 0
]
_SINGLE_PARENT_BONE_PARENTS = [
    SMPLX21_TREE[joint_idx] for joint_idx in _SINGLE_PARENT_BONE_JOINTS
]

class InpaintFullPipeline(nn.Module):
    """Pipeline for FlowBodyCompleter.  Pairs with InpaintGENMODiffusion.

    Mirrors Pipeline but with inpainting-specific losses:
        simple    : MSE restricted to predicted joints/features (`observed_mask == 1`)
        static_conf_bce : optional, same as Pipeline
    """

    def __init__(
        self,
        args,
        args_denoiser3d,
        **kwargs,
    ):
        super().__init__()
        self.args = args
        self.args_denoiser3d = args_denoiser3d
        self.weights = args.get("weights", {})
        self.static_conf = args.get("static_conf", {})
        self.use_structured_q_sampler = args.get("use_structured_q_sampler", False)

        self.denoiser3d = instantiate(args_denoiser3d, _recursive_=False)
        self.endecoder = instantiate(args.endecoder_opt, _recursive_=False)
        self.body_pose_dim = self.denoiser3d.denoiser.body_pose_dim
        self.joint_pos_dim = self.denoiser3d.denoiser.joint_pos_dim
        self.denoiser3d.endecoder = self.endecoder
        if self.use_structured_q_sampler:
            diffusion_cfg = self.denoiser3d.model_cfg.diffusion
            self.structured_q_sampler = StructuredQSamplerInpaint(
                endecoder=self.endecoder,
                body_pose_dim=self.body_pose_dim,
                joint_pos_dim=self.joint_pos_dim,
                rot_noise_scale=diffusion_cfg.get("rot_noise_scale", 1.0),
                pos_noise_scale=diffusion_cfg.get("pos_noise_scale", None),
                cam_noise_scale=diffusion_cfg.get("cam_noise_scale", None),
            )
            self.denoiser3d.structured_q_sampler = self.structured_q_sampler
        else:
            self.structured_q_sampler = None
        self.register_buffer("torso_idx_437", build_bodypart_idx_437(self.endecoder.torso_joint_idx), persistent=False)
        
    def postproc(self, outputs, static_cam=False):
        unbatched = outputs["pred_smpl_params_global"]["transl"].dim() == 2
        if unbatched:
            outputs["pred_smpl_params_global"] = {k: v.unsqueeze(0) for k, v in outputs["pred_smpl_params_global"].items()}
            if "pred_smpl_params_incam" in outputs:
                outputs["pred_smpl_params_incam"] = {k: v.unsqueeze(0) for k, v in outputs["pred_smpl_params_incam"].items()}
            if "static_conf_logits" in outputs:
                outputs["static_conf_logits"] = outputs["static_conf_logits"].unsqueeze(0)
                      
        if static_cam:  # extra post-processing to utilize static camera prior
            outputs["pred_smpl_params_global"]["transl"] = pp_static_joint_cam(
                outputs, self.endecoder
            )
        else:
            outputs["pred_smpl_params_global"]["transl"] = pp_static_joint(
                outputs, self.endecoder
            )
            
        body_pose = process_ik(outputs, self.endecoder)
        outputs["pred_smpl_params_global"]["body_pose"] = body_pose
        if "pred_smpl_params_incam" in outputs:
            outputs["pred_smpl_params_incam"]["body_pose"] = body_pose
            
        if unbatched:
            outputs["pred_smpl_params_global"] = {k: v.squeeze(0) for k, v in outputs["pred_smpl_params_global"].items()}
            if "pred_smpl_params_incam" in outputs:
                outputs["pred_smpl_params_incam"] = {k: v.squeeze(0) for k, v in outputs["pred_smpl_params_incam"].items()}
            if "static_conf_logits" in outputs:
                outputs["static_conf_logits"] = outputs["static_conf_logits"].squeeze(0)
        return outputs
        
    def process_outputs(self, batch, model_output, train=False, postproc=True, static_cam=False):
        decode_input = model_output["pred_x"] if train else model_output.get("sample", model_output["pred_x"])
        decode_dict = self.endecoder.decode(decode_input, batch)
        outputs = {"model_output": model_output, "decode_dict": decode_dict}
        pred_cam = decode_dict.get("pred_cam", model_output["pred_cam"])
        
        outputs["pred_smpl_params_incam"] = {
            "body_pose": decode_dict["body_pose"],  # (B, L, 63)
            "betas": decode_dict["betas"],  # (B, L, 10)
            "global_orient": decode_dict["global_orient"],  # (B, L, 3)
            "transl": compute_transl_full_cam(
                pred_cam, batch["bbx_xys"], batch["K_fullimg"]
            ),
        }
        if not train:
            pred_smpl_params_global = get_smpl_params_w_Rt_v2(  
                global_orient_gv=decode_dict["global_orient_gv"],
                local_transl_vel=decode_dict["local_transl_vel"],
                global_orient_c=decode_dict["global_orient"],
                cam_angvel=batch["cam_angvel"],
            )
            outputs["pred_smpl_params_global"] = {
                "body_pose": decode_dict["body_pose"],
                "betas": decode_dict["betas"],
                **pred_smpl_params_global,
            }
            if "joint_pos" in decode_dict:
                outputs["pred_joint_pos"] = decode_dict["joint_pos"]
                # del outputs["pred_smpl_params_global"]["joint_pos"]
            if "static_conf_logits" in model_output:
                outputs["static_conf_logits"] = model_output["static_conf_logits"]
                
            if postproc:  # apply post-processing
                # print("Applying post-processing for static camera prior...")
                outputs = self.postproc(outputs, static_cam=static_cam)
        
        return outputs
    
    def forward(
        self,
        inputs,
        train=False,
        postproc=False,
        static_cam=False,
        global_step=0,
        mode=None,
        test_mode=None,
        progress=False,
        return_mid=False,
        ratio=1.0,
        use_cond=False,
        cfg_scale=None,
        inference_steps=50
    ):
        outputs = dict()

        if not train and use_cond:
            # gt_kp2d = coco17_to_smplx21_batch(inputs['kp2d'])
            gt_kp2d = inputs['kp2d']
            if gt_kp2d.shape[-2] != 21:
                gt_kp2d = coco17_to_smplx21_batch(inputs['kp2d'])
            vis_mask = length_to_mask(inputs["length"], gt_kp2d.shape[1])
            guidance_space = (
                "pred_xstart"
                if self.denoiser3d.__class__.__module__.endswith("genmo_fm")
                else "x"
            )
            inputs["cond_fn"] = ProjectedDirectGuidance(
                ppl=self,
                gt_j2d_px=gt_kp2d,
                decode_inputs=inputs,
                vis_mask=vis_mask,
                guidance_space=guidance_space,
            )

        model_output = self.denoiser3d(
            inputs, train=train, mode=mode,
            test_mode=test_mode,
            progress=progress, return_mid=return_mid,
            ratio=ratio, use_cond=use_cond, cfg_scale=cfg_scale, 
            inference_steps=inference_steps
        )

        outputs = self.process_outputs(inputs, model_output, train=train, postproc=postproc, static_cam=static_cam)
        if not train:
            return outputs
        
        # ------------------------------------------------------------------ #
        # Loss — restricted to predicted joints/features (`observed_mask == 1`)
        # ------------------------------------------------------------------ #
        # ========== Compute Loss ========== #
        total_loss = 0

        extra_funcs = [
            compute_main_loss,
            compute_extra_incam_loss,
            compute_extra_global_loss,
        ]
        for extra_func in extra_funcs:
            extra_loss, extra_loss_dict = extra_func(inputs, outputs, self, mode)
            total_loss += extra_loss
            outputs.update(extra_loss_dict)

        outputs["loss"] = total_loss
        return outputs


class InpaintV437Pipeline(nn.Module):
    """Pipeline for root-relative sparse-vertex inpainting.

    V437 predicts normalized flattened V437 vertices. V569 predicts
    [COCO17 support 132, V437]. Known torso vertices are hard anchors
    (`target_x_mask == 0`), while non-torso/support vertices are
    generated/supervised (`target_x_mask == 1`).
    """

    def __init__(
        self,
        args,
        args_denoiser3d,
        **kwargs,
    ):
        super().__init__()
        self.args = args
        self.args_denoiser3d = args_denoiser3d
        self.weights = args.get("weights", {})
        self.static_conf = args.get("static_conf", {})

        self.denoiser3d = instantiate(args_denoiser3d, _recursive_=False)
        self.endecoder = instantiate(args.endecoder_opt, _recursive_=False)
        self.body_pose_dim = self.denoiser3d.denoiser.body_pose_dim
        self.joint_pos_dim = getattr(self.denoiser3d.denoiser, "joint_pos_dim", 0) or 0
        self.denoiser3d.endecoder = self.endecoder
        self.register_buffer(
            "torso_idx_437",
            build_bodypart_idx_437(self.endecoder.torso_joint_idx),
            persistent=False,
        )
        self.eval_sparse_to_smplx = None
        self.eval_sparse_to_smplx_cfg = args.get("eval_sparse_to_smplx", None)
        if self._eval_sparse_to_smplx_enabled():
            self.eval_sparse_to_smplx = self._build_eval_sparse_to_smplx_refiner()
            self.eval_sparse_to_smplx.eval()
            for param in self.eval_sparse_to_smplx.parameters():
                param.requires_grad_(False)

    def support132_to_coco17(self, support132):
        smplx2coco17 = self.endecoder.smplx_model.smplx2coco17_interestd.to(support132)
        return torch.einsum("vj,...vc->...jc", smplx2coco17, support132)

    def _eval_sparse_to_smplx_enabled(self):
        cfg = self.eval_sparse_to_smplx_cfg
        if cfg is None:
            return False
        return bool(cfg.get("enabled", True))

    def _build_eval_sparse_to_smplx_refiner(self):
        cfg = self.eval_sparse_to_smplx_cfg
        refiner_cfg = cfg.get("refiner", None)
        if refiner_cfg is not None:
            refiner = instantiate(refiner_cfg, _recursive_=False)
        else:
            refiner_kwargs = {
                key: cfg[key]
                for key in [
                    "target_mode",
                    "fixed_body_joint_idx",
                    "fix_stage1",
                    "num_stages",
                    "hidden_dim",
                    "num_layers",
                    "dropout",
                    "update_scale",
                    "align",
                    "align_body_joint_idx",
                ]
                if key in cfg
            }
            refiner_kwargs.setdefault("target_mode", "v569")
            refiner_kwargs.setdefault(
                "fixed_body_joint_idx",
                getattr(self.endecoder, "torso_joint_idx", (0, 1, 2, 5, 8, 11, 12, 13)),
            )
            refiner = Stage1AnchoredSparseToSmplxRefiner(**refiner_kwargs)

        ckpt_path = cfg.get("checkpoint", cfg.get("ckpt_path", None))
        if ckpt_path:
            checkpoint = torch.load(ckpt_path, map_location="cpu")
            state_dict = checkpoint.get("state_dict", checkpoint)
            model_state = refiner.state_dict()
            selected_state = None
            for prefix in ["pipeline.refiner.", "refiner.", "pipeline."]:
                candidate = {
                    key[len(prefix):]: value
                    for key, value in state_dict.items()
                    if key.startswith(prefix) and key[len(prefix):] in model_state
                }
                if candidate:
                    selected_state = candidate
                    break
            if selected_state is None:
                selected_state = {
                    key: value for key, value in state_dict.items() if key in model_state
                }
            if not selected_state:
                raise RuntimeError(
                    "No sparse-to-SMPLX refiner weights matched the configured "
                    f"refiner from checkpoint: {ckpt_path}"
                )
            refiner.load_state_dict(selected_state, strict=False)
        return refiner

    def _make_eval_stage1_smpl_params(self, batch):
        cfg = self.eval_sparse_to_smplx_cfg
        source_key = cfg.get("stage1_param_key", "smpl_params_c")
        if source_key not in batch:
            raise KeyError(
                f"eval_sparse_to_smplx requires batch[{source_key!r}] to build "
                "Stage-1 SMPL-X anchors."
            )
        stage1_params = {key: value.detach().clone() for key, value in batch[source_key].items()}
        if cfg.get("zero_unknown_body_pose", True):
            body_pose = stage1_params["body_pose"]
            body_pose = body_pose.reshape(*body_pose.shape[:2], 21, 3)
            unknown_idx = self.eval_sparse_to_smplx.unknown_body_joint_idx.to(body_pose.device)
            body_pose = body_pose.clone()
            body_pose[:, :, unknown_idx] = 0.0
            stage1_params["body_pose"] = body_pose.reshape(*body_pose.shape[:2], 63)
        return stage1_params

    def _add_eval_sparse_to_smplx_outputs(self, batch, outputs):
        if self.eval_sparse_to_smplx is None:
            return outputs
        vertex_key = "pred_c_verts569" if self.eval_sparse_to_smplx.target_mode == "v569" else "pred_c_verts437"
        if vertex_key not in outputs:
            raise KeyError(
                f"eval_sparse_to_smplx expected {vertex_key!r} in decoded outputs."
            )
        self.eval_sparse_to_smplx.eval()
        target_vertices = outputs[vertex_key].detach()
        stage1_params = self._make_eval_stage1_smpl_params(batch)
        with torch.no_grad():
            refiner_outputs = self.eval_sparse_to_smplx(
                target_vertices,
                stage1_params,
                return_intermediate=False,
            )
        pred_params = {
            key: value.float()
            for key, value in refiner_outputs["pred_smpl_params"].items()
        }
        outputs["eval_sparse_to_smplx_outputs"] = refiner_outputs
        outputs["pred_smpl_params_incam"] = pred_params
        outputs["pred_smpl_params_global"] = {
            key: value.clone() for key, value in pred_params.items()
        }
        return outputs

    def process_outputs(self, batch, model_output, train=False):
        decode_input = model_output["pred_x"] if train else model_output.get("sample", model_output["pred_x"])
        decode_dict = self.endecoder.decode(decode_input, batch)
        outputs = {
            "model_output": model_output,
            "decode_dict": decode_dict,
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
            if key in decode_dict:
                outputs[key] = decode_dict[key]
        if "pred_cr_support132" in outputs:
            outputs["pred_cr_joints17"] = self.support132_to_coco17(
                outputs["pred_cr_support132"]
            )
        if "pred_c_support132" in outputs:
            outputs["pred_c_joints17"] = self.support132_to_coco17(
                outputs["pred_c_support132"]
            )
        if not train and self._eval_sparse_to_smplx_enabled():
            outputs = self._add_eval_sparse_to_smplx_outputs(batch, outputs)
        return outputs

    def forward(
        self,
        inputs,
        train=False,
        postproc=False,
        static_cam=False,
        global_step=0,
        mode=None,
        test_mode=None,
        progress=False,
        return_mid=False,
        ratio=1.0,
        use_cond=False,
        cfg_scale=None,
    ):
        del postproc, static_cam, global_step, use_cond
        model_output = self.denoiser3d(
            inputs, train=train, mode=mode,
            test_mode=test_mode,
            progress=progress, return_mid=return_mid,
            ratio=ratio, cfg_scale=cfg_scale,
        )
        outputs = self.process_outputs(inputs, model_output, train=train)
        if not train:
            return outputs

        total_loss = 0.0
        motion = inputs["motion"]
        motion_mask = inputs["motion_mask"].to(motion)
        pred_x = model_output["pred_x"]

        if self.weights.get("simple", 1.0) > 0.0:
            simple_loss = F.mse_loss(pred_x, motion, reduction="none")
            simple_loss = (simple_loss * motion_mask).sum() / motion_mask.sum().clamp_min(1.0)
            total_loss = total_loss + simple_loss * self.weights.get("simple", 1.0)
            outputs["simple_loss"] = simple_loss
            outputs["t_weights"] = model_output["t_weights"]

        if self.weights.get("v437_cr", 0.0) > 0.0:
            pred_cr = outputs["pred_cr_verts437"]
            target_cr = inputs["target_verts437"].reshape_as(pred_cr)
            vert_mask = inputs["motion_mask"].reshape(*pred_cr.shape).to(pred_cr)
            v437_loss = F.l1_loss(pred_cr, target_cr, reduction="none")
            v437_loss = (v437_loss * vert_mask).sum() / vert_mask.sum().clamp_min(1.0)
            total_loss = total_loss + v437_loss * self.weights.get("v437_cr", 1.0)
            outputs["v437_cr_loss"] = v437_loss

        if self.weights.get("v569_cr", 0.0) > 0.0:
            pred_cr = outputs["pred_cr_verts569"]
            target_cr = inputs["target_verts569"].reshape_as(pred_cr)
            vert_mask = inputs["motion_mask"].reshape(*pred_cr.shape).to(pred_cr)
            v569_loss = F.l1_loss(pred_cr, target_cr, reduction="none")
            v569_loss = (v569_loss * vert_mask).sum() / vert_mask.sum().clamp_min(1.0)
            total_loss = total_loss + v569_loss * self.weights.get("v569_cr", 1.0)
            outputs["v569_cr_loss"] = v569_loss

        if self.weights.get("v132_cr", 0.0) > 0.0:
            pred_cr_joints17 = self.support132_to_coco17(outputs["pred_cr_support132"])
            target_cr_joints17 = self.support132_to_coco17(inputs["target_cr_support132"])
            B, L = pred_cr_joints17.shape[:2]
            frame_mask = length_to_mask(inputs["length"], L).to(pred_cr_joints17)
            v132_loss = F.mse_loss(pred_cr_joints17, target_cr_joints17, reduction="none")
            v132_loss = (
                v132_loss * frame_mask[:, :, None, None]
            ).sum() / frame_mask[:, :, None, None].sum().clamp_min(1.0)
            total_loss = total_loss + v132_loss * self.weights.get("v132_cr", 1.0)
            outputs["v132_cr_loss"] = v132_loss
            outputs["pred_cr_joints17"] = pred_cr_joints17

        proj_direct_weight = get_scheduled_loss_weight(
            self.weights.get("proj_direct", 0.0),
            int(inputs.get("current_epoch", 0)),
            self.args.get("loss_schedule", {}).get("proj_direct", None),
        )
        if proj_direct_weight > 0.0 and "K_fullimg" in inputs:
            pred_c_support132 = outputs.get("pred_c_support132", None)
            if pred_c_support132 is None and "v569_root" in inputs:
                pred_c_support132 = outputs["pred_cr_support132"] + inputs["v569_root"][:, :, None, :]
            if pred_c_support132 is not None:
                pred_c_joints17 = self.support132_to_coco17(pred_c_support132)
                target_c_joints17 = self.support132_to_coco17(
                    inputs["target_cr_support132"] + inputs["v569_root"][:, :, None, :]
                )
                outputs["pred_c_joints17"] = pred_c_joints17

                reproj_z_thr = 0.3
                pred_c_joints17_proj = torch.cat(
                    [
                        pred_c_joints17[..., :2],
                        pred_c_joints17[..., 2:3].clamp_min(reproj_z_thr),
                    ],
                    dim=-1,
                )
                target_c_joints17_proj = torch.cat(
                    [
                        target_c_joints17[..., :2],
                        target_c_joints17[..., 2:3].clamp_min(reproj_z_thr),
                    ],
                    dim=-1,
                )

                pred_j2d_px = perspective_projection(pred_c_joints17_proj, inputs["K_fullimg"])
                target_j2d_px = perspective_projection(target_c_joints17_proj, inputs["K_fullimg"])

                B, L, J = target_c_joints17.shape[:3]
                frame_mask = length_to_mask(inputs["length"], L).to(dtype=torch.bool, device=target_c_joints17.device)
                valid_proj_mask = (
                    (target_c_joints17_proj[..., 2] > reproj_z_thr)
                    & (pred_c_joints17_proj[..., 2] > reproj_z_thr)
                    & frame_mask[:, :, None]
                )
                if "mask" in inputs and "spv_incam_only" in inputs["mask"]:
                    spv_incam_only = inputs["mask"]["spv_incam_only"].to(
                        dtype=torch.bool,
                        device=valid_proj_mask.device,
                    )
                    if spv_incam_only.dim() == 1:
                        spv_incam_only = spv_incam_only[:, None].expand(B, L)
                    valid_proj_mask = valid_proj_mask & (~spv_incam_only)[:, :, None]
                if "condition_mask" in inputs and "j2d_visible_mask" in inputs["condition_mask"]:
                    visible_mask = inputs["condition_mask"]["j2d_visible_mask"]
                    if visible_mask.shape[-1] == J:
                        valid_proj_mask = valid_proj_mask & visible_mask.to(dtype=torch.bool, device=valid_proj_mask.device)

                direct_joint_idx = self.args.get("proj_direct_joint_idx", None)
                if direct_joint_idx is not None:
                    direct_joint_idx = [int(idx) for idx in direct_joint_idx]
                    direct_mask = torch.zeros(
                        (B, L, J), dtype=torch.bool, device=target_c_joints17.device
                    )
                    direct_mask[:, :, direct_joint_idx] = True
                    valid_proj_mask = valid_proj_mask & direct_mask

                proj_mask = valid_proj_mask[:, :, :, None].to(pred_j2d_px)
                proj_direct_loss = F.smooth_l1_loss(
                    pred_j2d_px,
                    target_j2d_px,
                    reduction="none",
                    beta=4.0,
                )
                proj_direct_loss = (
                    proj_direct_loss * proj_mask
                ).sum() / proj_mask.sum().clamp_min(1.0)
                total_loss = total_loss + proj_direct_loss * proj_direct_weight
                outputs["proj_direct_loss"] = proj_direct_loss

        outputs["loss"] = total_loss
        return outputs

def compute_main_loss(inputs, outputs, ppl, mode):
    model_output = outputs["model_output"]
    pred_x = model_output["pred_x"]
    motion = inputs["motion"]
    motion_mask = inputs["motion_mask"]

    extra_loss_dict = {}
    extra_loss = 0

    if ppl.weights.get("simple", 1.0) > 0.0:
        pred_rot = pred_x[:, :, :ppl.body_pose_dim]
        gt_rot = motion[:, :, :ppl.body_pose_dim]
        loss_mask = motion_mask[:, :, :ppl.body_pose_dim]
        simple_loss = F.mse_loss(pred_rot, gt_rot, reduction="none")
        simple_loss = (simple_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
        extra_loss += simple_loss * ppl.weights.get("simple", 1.0)
        extra_loss_dict["simple_loss"] = simple_loss
        extra_loss_dict["t_weights"] = model_output["t_weights"]


    if pred_x.shape[-1] > ppl.body_pose_dim and ppl.weights.get("pos_j3d", 0.0) > 0:
        pred_pos = pred_x[:, :, ppl.body_pose_dim:ppl.body_pose_dim + ppl.joint_pos_dim]
        gt_pos = motion[:, :, ppl.body_pose_dim:ppl.body_pose_dim + ppl.joint_pos_dim]
        loss_mask = motion_mask[:, :, ppl.body_pose_dim:ppl.body_pose_dim + ppl.joint_pos_dim]
        pos_loss = F.mse_loss(pred_pos, gt_pos, reduction="none")
        pos_loss = (pos_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
        extra_loss += pos_loss * ppl.weights.get("pos_j3d", 1.0)
        extra_loss_dict["pos_j3d_loss"] = pos_loss

    # Camera Param/Beta loss
    if ppl.weights.get("cam_beta", 0.0) > 0.0:
        pred_x = pred_x[:, :, ppl.body_pose_dim + ppl.joint_pos_dim:]
        target_x = motion[:, :, ppl.body_pose_dim + ppl.joint_pos_dim:]
        loss_mask = motion_mask[:, :, ppl.body_pose_dim + ppl.joint_pos_dim:]           # (B, L, 25)
        cam_loss = F.mse_loss(pred_x, target_x, reduction="none")
        cam_loss = (cam_loss * loss_mask).mean()
        extra_loss += cam_loss * ppl.weights['cam_beta']
        extra_loss_dict["cam_beta_loss"] = cam_loss
        
    if pred_x.shape[-1] > ppl.body_pose_dim and ppl.weights.get("bone_j3d", 0.0) > 0:
        pred_pos = pred_x[:, :, ppl.body_pose_dim:ppl.body_pose_dim + ppl.joint_pos_dim]
        gt_pos = motion[:, :, ppl.body_pose_dim:ppl.body_pose_dim + ppl.joint_pos_dim]
        loss_mask = motion_mask[:, :, ppl.body_pose_dim:ppl.body_pose_dim + ppl.joint_pos_dim]

        B, L = pred_pos.shape[:2]
        J = ppl.joint_pos_dim // 3
        assert J == 21, f"bone_j3d expects 21 joints, got joint_pos_dim={ppl.joint_pos_dim}"

        pred_pos = pred_pos.view(B, L, J, 3)
        gt_pos = gt_pos.view(B, L, J, 3)
        joint_mask = loss_mask.view(B, L, J, 3)[..., :1]

        joint_ids = torch.tensor(
            _SINGLE_PARENT_BONE_JOINTS, device=pred_pos.device, dtype=torch.long
        )
        parent_ids = torch.tensor(
            _SINGLE_PARENT_BONE_PARENTS, device=pred_pos.device, dtype=torch.long
        )
        pred_bone = pred_pos[:, :, joint_ids, :] - pred_pos[:, :, parent_ids, :]
        gt_bone = gt_pos[:, :, joint_ids, :] - gt_pos[:, :, parent_ids, :]
        bone_mask = (
            joint_mask[:, :, joint_ids, :] * joint_mask[:, :, parent_ids, :]
        ).expand_as(pred_bone)

        bone_loss = F.smooth_l1_loss(pred_bone, gt_bone, reduction="none", beta=0.02)
        bone_loss = (bone_loss * bone_mask).sum() / bone_mask.sum().clamp_min(1.0)
        extra_loss += bone_loss * ppl.weights.get("bone_j3d", 1.0)
        extra_loss_dict["bone_j3d_loss"] = bone_loss

    return extra_loss, extra_loss_dict


def compute_extra_incam_loss(inputs, outputs, ppl, mode):
    model_output = outputs["model_output"]
    length = inputs["length"]
    B, L = model_output["pred_x"].shape[:2]
    vis_mask = length_to_mask(length, L)
    
    extra_loss_dict = {}
    extra_loss = 0
    mask = inputs["mask"]["valid"]
    mask_reproj = ~inputs["mask"]["spv_incam_only"]
    
    pred_c_j3d = ppl.endecoder.fk_v2(**outputs["pred_smpl_params_incam"])[:, :, 1:22, :]
    pred_cr_j3d = pred_c_j3d - pred_c_j3d[:, :, :1]  # (B, L, J, 3)

    gt_c_j3d = ppl.endecoder.fk_v2(**inputs["smpl_params_c"])[:, :, 1:22, :]  # (B, L, J, 3)
    gt_cr_j3d = gt_c_j3d - gt_c_j3d[:, :, :1]  # (B, L, J, 3)
    
    pred_joint_pos = outputs["decode_dict"].get("joint_pos", None)
    pred_jointr_pos = None
    if pred_joint_pos is not None:
        pred_jointr_pos = pred_joint_pos - pred_joint_pos[:, :, :1, :]
    
    cr_j3d_weight = ppl.weights.get("cr_j3d", 0.0)
    if cr_j3d_weight > 0.0:
        cr_j3d_loss = F.mse_loss(pred_cr_j3d, gt_cr_j3d, reduction="none")
        cr_j3d_loss = (cr_j3d_loss * vis_mask[..., None, None].float()).sum() / vis_mask[..., None, None].float().sum().clamp_min(1.0)
        extra_loss += cr_j3d_loss * cr_j3d_weight
        extra_loss_dict["cr_j3d_loss"] = cr_j3d_loss
    
    jointr_j3d_weight = ppl.weights.get("jointr_j3d", 0.0)
    if jointr_j3d_weight > 0.0 and pred_jointr_pos is not None:
        jointr_j3d_loss = F.mse_loss(pred_jointr_pos, gt_cr_j3d, reduction="none")
        jointr_j3d_loss = (jointr_j3d_loss * vis_mask[..., None, None].float()).sum() / vis_mask[..., None, None].float().sum().clamp_min(1.0)
        extra_loss += jointr_j3d_loss * jointr_j3d_weight
        extra_loss_dict["jointr_j3d_loss"] = jointr_j3d_loss
        
    transl_c_weight = ppl.weights.get("transl_c", 0.0)
    pred_cam_for_loss = outputs["decode_dict"].get("pred_cam", model_output.get("pred_cam", None))
    if transl_c_weight > 0.0 and pred_cam_for_loss is not None:
        pred_cam = pred_cam_for_loss  # (B, L, 3)
        gt_transl = inputs["smpl_params_c"]["transl"]  # (B, L, 3)
        gt_pred_cam = get_a_pred_cam(gt_transl, inputs["bbx_xys"], inputs["K_fullimg"])  # (B, L, 3)
        gt_pred_cam[gt_pred_cam.isinf()] = -1  # this will be handled by valid_mask
        # (compute_transl_full_cam(gt_pred_cam, inputs["bbx_xys"], inputs["K_fullimg"]) - gt_transl).abs().max()

        # Skip gts that are not good during random construction
        gt_j3d_z_min = inputs["gt_j3d"][..., 2].min(dim=-1)[0]
        valid_mask = (
            (gt_j3d_z_min > 0.3)
            * (gt_pred_cam[..., 0] > 0.3)
            * (gt_pred_cam[..., 0] < 5.0)
            * (gt_pred_cam[..., 1] > -3.0)
            * (gt_pred_cam[..., 1] < 3.0)
            * (gt_pred_cam[..., 2] > -3.0)
            * (gt_pred_cam[..., 2] < 3.0)
            * (inputs["bbx_xys"][..., 2] > 0)
        )[..., None]
        transl_c_loss = F.mse_loss(pred_cam, gt_pred_cam, reduction="none")
        transl_c_loss = (transl_c_loss * mask[..., None] * valid_mask).mean()

        extra_loss += transl_c_loss * transl_c_weight
        extra_loss_dict["transl_c_loss"] = transl_c_loss
    
    fk_weight = ppl.weights.get("fk_j3d", 0.0)
    if fk_weight > 0 and ppl.endecoder is not None and "target_body_pose" in inputs:
        reproj_z_thr = 0.3
        pred_c_j3d = torch.cat([pred_c_j3d[..., :2], pred_c_j3d[..., 2:3].clamp_min(reproj_z_thr)], dim=-1,)
        gt_c_j3d = torch.cat([gt_c_j3d[..., :2], gt_c_j3d[..., 2:3].clamp_min(reproj_z_thr)], dim=-1,)

        pred_j2d_01 = project_to_bi01(pred_c_j3d, inputs["bbx_xys"], inputs["K_fullimg"])
        gt_j2d_01 = project_to_bi01(gt_c_j3d, inputs["bbx_xys"], inputs["K_fullimg"])

        valid_mask = (
            (gt_c_j3d[..., 2] > reproj_z_thr)
            * (pred_c_j3d[..., 2] > reproj_z_thr)
            * (gt_j2d_01[..., 0] > 0.0)
            * (gt_j2d_01[..., 0] < 1.0)
            * (gt_j2d_01[..., 1] > 0.0)
            * (gt_j2d_01[..., 1] < 1.0)
        )[..., None]
        valid_mask[~mask_reproj] = False

        loss_mask = (
            inputs["observed_mask"][..., None].float()
            * vis_mask[..., None, None].float()
            * valid_mask
        )
        fk_loss = F.mse_loss(pred_j2d_01, gt_j2d_01, reduction="none")
        fk_loss = (fk_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
        extra_loss += fk_loss * fk_weight
        extra_loss_dict["fk_j3d_loss"] = fk_loss
        
    cr_verts_weight = ppl.weights.get("cr_verts", 0.0)
    if cr_verts_weight > 0.0:
        pred_c_verts437, pred_c_j17 = ppl.endecoder.smplx_model(
            **outputs["pred_smpl_params_incam"]
        )
        root_ = pred_c_j17[:, :, [11, 12], :].mean(-2, keepdim=True)
        pred_cr_verts437 = pred_c_verts437 - root_

        gt_cr_verts437 = inputs["gt_cr_verts437"]  # (B, L, 437, 3)
        cr_vert_loss = F.mse_loss(pred_cr_verts437, gt_cr_verts437, reduction="none")

        cr_vert_loss = (cr_vert_loss * mask[:, :, None, None]).mean()
        extra_loss += cr_vert_loss * cr_verts_weight
        extra_loss_dict["cr_vert_loss"] = cr_vert_loss
        
    verts_2d_weight = ppl.weights.get("verts2d", 0.0)
    if verts_2d_weight > 0.0:
        gt_c_verts437 = inputs["gt_c_verts437"]  # (B, L, 437, 3)

        # prevent divide 0 or small value to overflow(fp16)
        reproj_z_thr = 0.3
        pred_c_verts437_z0_mask = pred_c_verts437[..., 2].abs() <= reproj_z_thr
        pred_c_verts437[pred_c_verts437_z0_mask] = reproj_z_thr
        gt_c_verts437_z0_mask = gt_c_verts437[..., 2].abs() <= reproj_z_thr
        gt_c_verts437[gt_c_verts437_z0_mask] = reproj_z_thr

        pred_verts2d_01 = project_to_bi01(
            pred_c_verts437, inputs["bbx_xys"], inputs["K_fullimg"]
        )
        gt_verts2d_01 = project_to_bi01(
            gt_c_verts437, inputs["bbx_xys"], inputs["K_fullimg"]
        )  # (B, L, 437, 2)

        valid_mask = (
            (gt_c_verts437[..., 2] > reproj_z_thr)
            * (pred_c_verts437[..., 2] > reproj_z_thr)  # Be safe
            * (gt_verts2d_01[..., 0] > 0.0)
            * (gt_verts2d_01[..., 0] < 1.0)
            * (gt_verts2d_01[..., 1] > 0.0)
            * (gt_verts2d_01[..., 1] < 1.0)
        )[..., None]
        valid_mask[~mask_reproj] = False  # Do not supervise on 3dpw
        verts2d_loss = F.mse_loss(pred_verts2d_01, gt_verts2d_01, reduction="none")
        verts2d_loss = (verts2d_loss * mask[..., None, None] * valid_mask).mean()

        extra_loss += verts2d_loss * verts_2d_weight
        extra_loss_dict["verts2d_loss"] = verts2d_loss
        
    consistency_weight = ppl.weights.get("joint_bone_consistency", 0.0)
    if consistency_weight > 0.0 and pred_joint_pos is not None:
        fk_joint_target = pred_cr_j3d if getattr(ppl.endecoder, "relative_pos", False) else pred_c_j3d
        joint_consistency_mask = vis_mask[..., None, None].float().expand_as(pred_joint_pos)
        joint_consistency_loss = F.smooth_l1_loss(
            pred_joint_pos,
            fk_joint_target,
            reduction="none",
            beta=0.02,
        )
        joint_consistency_loss = (joint_consistency_loss * joint_consistency_mask).sum() / joint_consistency_mask.sum().clamp_min(1.0)

        joint_ids = torch.tensor(
            _SINGLE_PARENT_BONE_JOINTS, device=pred_joint_pos.device, dtype=torch.long
        )
        parent_ids = torch.tensor(
            _SINGLE_PARENT_BONE_PARENTS, device=pred_joint_pos.device, dtype=torch.long
        )
        pred_joint_bone = pred_joint_pos[:, :, joint_ids, :] - pred_joint_pos[:, :, parent_ids, :]
        pred_fk_bone = pred_c_j3d[:, :, joint_ids, :] - pred_c_j3d[:, :, parent_ids, :]
        
        bone_consistency_mask = vis_mask[..., None, None].float().expand_as(pred_joint_bone)
        bone_consistency_loss = F.smooth_l1_loss(
            pred_joint_bone,
            pred_fk_bone,
            reduction="none",
            beta=0.02,
        )
        bone_consistency_loss = (bone_consistency_loss * bone_consistency_mask).sum() / bone_consistency_mask.sum().clamp_min(1.0)

        joint_bone_consistency_loss = joint_consistency_loss + bone_consistency_loss
        extra_loss += joint_bone_consistency_loss * consistency_weight
        extra_loss_dict["joint_bone_consistency_loss"] = joint_bone_consistency_loss
        extra_loss_dict["joint_consistency_loss"] = joint_consistency_loss
        extra_loss_dict["bone_consistency_loss"] = bone_consistency_loss

    epoch = int(inputs.get("current_epoch", 0))
    proj_direct_weight = get_scheduled_loss_weight(
        ppl.weights.get("proj_direct", 0.0),
        epoch,
        ppl.args.get("loss_schedule", {}).get("proj_direct", None),
    )
    if proj_direct_weight > 0.0:
        # pred_c_j3d = ppl.endecoder.fk_v2(**outputs["pred_smpl_params_incam"])[:, :, 1:, :]
        # gt_c_j3d = inputs["gt_j3d"]

        pred_j2d_px = perspective_projection(pred_c_j3d, inputs["K_fullimg"])
        gt_j2d_px = perspective_projection(gt_c_j3d, inputs["K_fullimg"])

        direct_joint_idx = [3, 4, 6, 7, 15, 16, 17, 18, 19, 20]
        direct_mask = torch.zeros(
            gt_c_j3d.shape[:3], device=gt_c_j3d.device, dtype=torch.bool
        )
        direct_mask[..., direct_joint_idx] = True

        # visible_mask = inputs["condition_mask"]["j2d_visible_mask"]
        # if visible_mask.shape[-1] != 21:
        #     visible_mask = coco17_to_smplx21_batch(visible_mask[..., None])[..., 0]
        valid_proj_mask = (
            (gt_c_j3d[..., 2] > reproj_z_thr)
            & (pred_c_j3d[..., 2] > reproj_z_thr)
            & vis_mask[..., None]
        )
        # proj_mask = (direct_mask & visible_mask & valid_proj_mask)[..., None].float()
        proj_mask = (direct_mask & valid_proj_mask)[..., None].float()

        proj_direct_loss = F.smooth_l1_loss(
            pred_j2d_px,
            gt_j2d_px,
            reduction="none",
            beta=4.0,
        )
        proj_direct_loss = (proj_direct_loss * proj_mask).sum() / proj_mask.sum().clamp_min(1.0)
        extra_loss += proj_direct_loss * proj_direct_weight
        extra_loss_dict["proj_direct_loss"] = proj_direct_loss
 
    return extra_loss, extra_loss_dict

def compute_extra_global_loss(inputs, outputs, ppl, mode):
    endecoder = ppl.endecoder
    weights = ppl.weights
    args = ppl.args

    mask = inputs["mask"]["valid"].clone()  # (B, L)
    mask[inputs["mask"]["spv_incam_only"]] = False
    mask[inputs["mask"]["2d_only"]] = False
    # mask_contact = mask.clone()
    # mask_contact[inputs["mask"]["invalid_contact"]] = False
    
    extra_loss_dict = {}
    extra_loss = 0    
    
    if weights.get("transl_w", 0.0) > 0.0:
        gt_transl_w = inputs["smpl_params_w"]["transl"]
        gt_global_orient_w = inputs["smpl_params_w"]["global_orient"]
        local_transl_vel = outputs["decode_dict"]["local_transl_vel"]
        pred_transl_w = rollout_local_transl_vel(
            local_transl_vel, gt_global_orient_w, gt_transl_w[:, [0]]
        )
        trans_w_loss = F.l1_loss(pred_transl_w, gt_transl_w, reduction="none")
        trans_w_loss = (trans_w_loss * mask[..., None]).mean()
        extra_loss += trans_w_loss * weights.transl_w
        extra_loss_dict["transl_w_loss"] = trans_w_loss
        
    if weights.get("static_conf_bce", 0) > 0:
        vel_thr = args.static_conf.vel_thr
        assert vel_thr > 0
        # [L_Ankle, L_foot, R_Ankle, R_foot, L_wrist, R_wrist]
        joint_ids = [7, 10, 8, 11, 20, 21]  
        gt_w_j3d = endecoder.fk_v2(**inputs["smpl_params_w"])  # (B, L, J=22, 3)
        static_gt = get_static_joint_mask(gt_w_j3d, vel_thr=vel_thr, repeat_last=True)  # (B, L, J)
        static_gt = static_gt[:, :, joint_ids].float()  # (B, L, J')
        pred_static_conf_logits = outputs["model_output"]["static_conf_logits"]

        static_conf_loss = F.binary_cross_entropy_with_logits(
            pred_static_conf_logits, static_gt, reduction="none"
        )
        static_conf_loss = (static_conf_loss * mask[..., None]).mean()
        extra_loss += static_conf_loss * weights["static_conf_bce"]
        extra_loss_dict["static_conf_loss"] = static_conf_loss

        
    return extra_loss, extra_loss_dict


class InpaintTorsoPipeline(nn.Module):
    def __init__(
        self,
        args,
        args_denoiser3d,
        use_structured_q_sampler=False,
        **kwargs,
    ):
        super().__init__()
        self.args = args
        self.args_denoiser3d = args_denoiser3d
        self.weights = args.get("weights", {})
        self.use_structured_q_sampler = use_structured_q_sampler

        self.denoiser3d = instantiate(args_denoiser3d, _recursive_=False)
        self.endecoder = instantiate(args.endecoder_opt, _recursive_=False)
        self.body_pose_dim = self.denoiser3d.denoiser.body_pose_dim
        self.joint_pos_dim = self.denoiser3d.denoiser.joint_pos_dim
        self.denoiser3d.endecoder = self.endecoder
        if self.use_structured_q_sampler:
            diffusion_cfg = self.denoiser3d.model_cfg.diffusion
            self.structured_q_sampler = StructuredQSamplerInpaint(
                endecoder=self.endecoder,
                body_pose_dim=self.body_pose_dim,
                joint_pos_dim=self.joint_pos_dim,
                rot_noise_scale=diffusion_cfg.get("rot_noise_scale", 1.0),
                pos_noise_scale=diffusion_cfg.get("pos_noise_scale", None),
                cam_noise_scale=diffusion_cfg.get("cam_noise_scale", None),
            )
            self.denoiser3d.structured_q_sampler = self.structured_q_sampler
        else:
            self.structured_q_sampler = None

    def forward(
        self,
        inputs,
        train=False,
        postproc=False,
        static_cam=False,
        global_step=0,
        mode=None,
        test_mode=None,
        progress=False,
        return_mid=False,
        ratio=1.0,
        use_cond=False,
        cfg_scale=None,
    ):
        if not train and use_cond:
            gt_kp2d = inputs["kp2d"]
            if gt_kp2d.shape[-2] != 21:
                gt_kp2d = coco17_to_smplx21_batch(inputs["kp2d"])
            vis_mask = length_to_mask(inputs["length"], gt_kp2d.shape[1])
            guidance_space = (
                "pred_xstart"
                if self.denoiser3d.__class__.__module__.endswith("genmo_fm")
                else "x"
            )
            inputs["cond_fn"] = ProjectedDirectGuidance(
                ppl=self,
                gt_j2d_px=gt_kp2d,
                decode_inputs=inputs,
                vis_mask=vis_mask,
                guidance_space=guidance_space,
            )

        model_output = self.denoiser3d(
            inputs, train=train, mode=mode,
            test_mode=test_mode,
            progress=progress, return_mid=return_mid,
            ratio=ratio, use_cond=use_cond, cfg_scale=cfg_scale,
        )

        decode_input = model_output["pred_x"] if train else model_output.get("sample", model_output["pred_x"])
        decode_dict = self.endecoder.decode(decode_input, inputs)
        outputs = {"model_output": model_output, "decode_dict": decode_dict}
        pred_cam = decode_dict.get("pred_cam", model_output["pred_cam"])

        outputs["pred_smpl_params_incam"] = {
            "body_pose": decode_dict["body_pose"],
            "betas": decode_dict["betas"],
            "global_orient": decode_dict["global_orient"],
            "transl": compute_transl_full_cam(
                pred_cam, inputs["bbx_xys"], inputs["K_fullimg"]
            ),
        }

        if not train:
            pred_smpl_params_global = get_smpl_params_w_Rt_v2(
                global_orient_gv=decode_dict["global_orient_gv"],
                local_transl_vel=decode_dict["local_transl_vel"],
                global_orient_c=decode_dict["global_orient"],
                cam_angvel=inputs["cam_angvel"],
            )
            outputs["pred_smpl_params_global"] = {
                "body_pose": decode_dict["body_pose"],
                "betas": decode_dict["betas"],
                **pred_smpl_params_global,
            }
            if "joint_pos" in decode_dict:
                outputs["pred_joint_pos"] = decode_dict["joint_pos"]
                
            outputs["pred_smpl_params_incam"] = {k: v.float() for k, v in outputs["pred_smpl_params_incam"].items()}
            outputs["pred_smpl_params_global"] = {k: v.float() for k, v in outputs["pred_smpl_params_global"].items()}
            return outputs

        total_loss = 0
        extra_funcs = [
            compute_main_torso_loss,
            compute_extra_incam_torso_loss,
            compute_extra_global_torso_loss,
        ]
        for extra_func in extra_funcs:
            extra_loss, extra_loss_dict = extra_func(inputs, outputs, self, mode)
            total_loss += extra_loss
            outputs.update(extra_loss_dict)

        outputs["loss"] = total_loss
        return outputs



def compute_main_torso_loss(inputs, outputs, ppl, mode):
    model_output = outputs["model_output"]
    pred_x = model_output["pred_x"]
    motion = inputs["motion"]
    motion_mask = inputs["motion_mask"]

    extra_loss_dict = {}
    extra_loss = 0

    if ppl.weights.get("simple", 1.0) > 0.0:
        simple_loss = F.mse_loss(pred_x, motion, reduction="none")
        simple_loss = (simple_loss * motion_mask).sum() / motion_mask.sum().clamp_min(1.0)
        extra_loss += simple_loss * ppl.weights.get("simple", 1.0)
        extra_loss_dict["simple_loss"] = simple_loss
        extra_loss_dict["t_weights"] = model_output["t_weights"]

    if ppl.weights.get("cam_beta", 0.0) > 0.0:
        pred_tail = pred_x[:, :, ppl.body_pose_dim + ppl.joint_pos_dim:]
        target_tail = motion[:, :, ppl.body_pose_dim + ppl.joint_pos_dim:]
        tail_mask = motion_mask[:, :, ppl.body_pose_dim + ppl.joint_pos_dim:]
        cam_loss = F.mse_loss(pred_tail, target_tail, reduction="none")
        cam_loss = (cam_loss * tail_mask).sum() / tail_mask.sum().clamp_min(1.0)
        extra_loss += cam_loss * ppl.weights["cam_beta"]
        extra_loss_dict["cam_beta_loss"] = cam_loss

    smooth_weight = ppl.weights.get("temporal_smoothness", 0.0)
    if smooth_weight > 0.0 and pred_x.shape[1] > 1:
        pred_tail15 = pred_x[:, :, -15:]
        valid_pairs = (
            inputs["mask"]["valid"][:, 1:] & inputs["mask"]["valid"][:, :-1]
        )[..., None].float()
        smooth_loss = F.smooth_l1_loss(
            pred_tail15[:, 1:], pred_tail15[:, :-1], reduction="none", beta=0.02
        )
        smooth_mask = valid_pairs.expand_as(smooth_loss)
        smooth_loss = (smooth_loss * smooth_mask).sum() / smooth_mask.sum().clamp_min(1.0)
        extra_loss += smooth_loss * smooth_weight
        extra_loss_dict["temporal_smoothness_loss"] = smooth_loss

    return extra_loss, extra_loss_dict


def compute_extra_incam_torso_loss(inputs, outputs, ppl, mode):
    model_output = outputs["model_output"]
    extra_loss_dict = {}
    extra_loss = 0

    transl_c_weight = ppl.weights.get("transl_c", 0.0)
    pred_cam_for_loss = outputs["decode_dict"].get("pred_cam", model_output.get("pred_cam", None))
    if transl_c_weight > 0.0 and pred_cam_for_loss is not None:
        pred_cam = pred_cam_for_loss
        gt_transl = inputs["smpl_params_c"]["transl"]
        gt_pred_cam = get_a_pred_cam(gt_transl, inputs["bbx_xys"], inputs["K_fullimg"])
        gt_pred_cam[gt_pred_cam.isinf()] = -1

        gt_j3d_z_min = inputs["gt_j3d"][..., 2].min(dim=-1)[0]
        valid_mask = (
            (gt_j3d_z_min > 0.3)
            * (gt_pred_cam[..., 0] > 0.3)
            * (gt_pred_cam[..., 0] < 5.0)
            * (gt_pred_cam[..., 1] > -3.0)
            * (gt_pred_cam[..., 1] < 3.0)
            * (gt_pred_cam[..., 2] > -3.0)
            * (gt_pred_cam[..., 2] < 3.0)
            * (inputs["bbx_xys"][..., 2] > 0)
        )[..., None]
        mask = inputs["mask"]["valid"][..., None].float()
        transl_c_loss = F.mse_loss(pred_cam, gt_pred_cam, reduction="none")
        transl_c_mask = (mask * valid_mask).expand_as(transl_c_loss)
        transl_c_loss = (transl_c_loss * transl_c_mask).sum() / transl_c_mask.sum().clamp_min(1.0)

        extra_loss += transl_c_loss * transl_c_weight
        extra_loss_dict["transl_c_loss"] = transl_c_loss

    consistency_weight = ppl.weights.get("consistency", 0.0)
    if consistency_weight > 0.0:
        pred_global_orient_c = outputs["decode_dict"]["global_orient"]
        pred_global_orient_gv = outputs["decode_dict"]["global_orient_gv"]

        gt_x = ppl.endecoder.denormalize(inputs["motion"], "inpainting_torso")
        gt_tail = gt_x[:, :, ppl.body_pose_dim + ppl.joint_pos_dim:]
        gt_global_orient_r6d = gt_tail[:, :, 10:16]
        gt_global_orient_gv_r6d = gt_tail[:, :, 16:22]
        gt_R_c = rotation_6d_to_matrix(gt_global_orient_r6d)
        gt_R_gv = rotation_6d_to_matrix(gt_global_orient_gv_r6d)
        gt_R_c2gv = gt_R_gv @ gt_R_c.mT

        pred_R_c = axis_angle_to_matrix(pred_global_orient_c)
        expected_pred_gv_r6d = matrix_to_rotation_6d(gt_R_c2gv @ pred_R_c)
        pred_global_orient_gv_r6d = matrix_to_rotation_6d(
            axis_angle_to_matrix(pred_global_orient_gv)
        )

        valid_mask = inputs["mask"]["valid"][..., None].float()
        consistency_loss = F.smooth_l1_loss(
            pred_global_orient_gv_r6d,
            expected_pred_gv_r6d,
            reduction="none",
            beta=0.02,
        )
        consistency_mask = valid_mask.expand_as(consistency_loss)
        consistency_loss = (consistency_loss * consistency_mask).sum() / consistency_mask.sum().clamp_min(1.0)
        extra_loss += consistency_loss * consistency_weight
        extra_loss_dict["consistency_loss"] = consistency_loss

    cr_verts_weight = ppl.weights.get("cr_verts", 0.0)
    verts_2d_weight = ppl.weights.get("verts2d", 0.0)
    if cr_verts_weight > 0.0 or verts_2d_weight > 0.0:
        pred_c_verts437, pred_c_j17 = ppl.endecoder.smplx_model(**outputs["pred_smpl_params_incam"])
        root_ = pred_c_j17[:, :, [11, 12], :].mean(-2, keepdim=True)
        pred_cr_verts437 = pred_c_verts437 - root_

        torso_idx_437 = ppl.torso_idx_437
        pred_c_verts_torso = pred_c_verts437[:, :, torso_idx_437]
        pred_cr_verts_torso = pred_cr_verts437[:, :, torso_idx_437]
        gt_c_verts_torso = inputs["gt_c_verts437"][:, :, torso_idx_437]
        gt_cr_verts_torso = inputs["gt_cr_verts437"][:, :, torso_idx_437]

        if cr_verts_weight > 0.0:
            cr_vert_loss = F.mse_loss(pred_cr_verts_torso, gt_cr_verts_torso, reduction="none")
            cr_vert_mask = inputs["mask"]["valid"][:, :, None, None].float()
            cr_vert_loss = (cr_vert_loss * cr_vert_mask).sum() / cr_vert_mask.sum().clamp_min(1.0)
            extra_loss += cr_vert_loss * cr_verts_weight
            extra_loss_dict["cr_vert_loss"] = cr_vert_loss

        if verts_2d_weight > 0.0:
            reproj_z_thr = 0.3
            pred_c_verts_safe = pred_c_verts_torso.clone()
            gt_c_verts_safe = gt_c_verts_torso.clone()
            pred_c_verts_safe[pred_c_verts_safe[..., 2].abs() <= reproj_z_thr] = reproj_z_thr
            gt_c_verts_safe[gt_c_verts_safe[..., 2].abs() <= reproj_z_thr] = reproj_z_thr

            pred_verts2d_01 = project_to_bi01(pred_c_verts_safe, inputs["bbx_xys"], inputs["K_fullimg"])
            gt_verts2d_01 = project_to_bi01(gt_c_verts_safe, inputs["bbx_xys"], inputs["K_fullimg"])

            valid_mask = (
                (gt_c_verts_safe[..., 2] > reproj_z_thr)
                * (pred_c_verts_safe[..., 2] > reproj_z_thr)
                * (gt_verts2d_01[..., 0] > 0.0)
                * (gt_verts2d_01[..., 0] < 1.0)
                * (gt_verts2d_01[..., 1] > 0.0)
                * (gt_verts2d_01[..., 1] < 1.0)
            )[..., None]
            valid_mask[~inputs["mask"]["valid"]] = False
            verts2d_loss = F.mse_loss(pred_verts2d_01, gt_verts2d_01, reduction="none")
            verts2d_loss = (verts2d_loss * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
            extra_loss += verts2d_loss * verts_2d_weight
            extra_loss_dict["verts2d_loss"] = verts2d_loss

    return extra_loss, extra_loss_dict


def compute_extra_global_torso_loss(inputs, outputs, ppl, mode):
    mask = inputs["mask"]["valid"].clone()

    extra_loss_dict = {}
    extra_loss = 0

    if ppl.weights.get("transl_w", 0.0) > 0.0:
        gt_transl_w = inputs["smpl_params_w"]["transl"]
        gt_global_orient_w = inputs["smpl_params_w"]["global_orient"]
        local_transl_vel = outputs["decode_dict"]["local_transl_vel"]
        pred_transl_w = rollout_local_transl_vel(
            local_transl_vel, gt_global_orient_w, gt_transl_w[:, [0]]
        )
        trans_w_loss = F.l1_loss(pred_transl_w, gt_transl_w, reduction="none")
        trans_w_mask = mask[..., None].expand_as(trans_w_loss)
        trans_w_loss = (trans_w_loss * trans_w_mask).sum() / trans_w_mask.sum().clamp_min(1.0)
        extra_loss += trans_w_loss * ppl.weights["transl_w"]
        extra_loss_dict["transl_w_loss"] = trans_w_loss

    return extra_loss, extra_loss_dict
