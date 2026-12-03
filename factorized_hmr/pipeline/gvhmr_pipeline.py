import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
import numpy as np
from einops import einsum, rearrange, repeat
from hydra.utils import instantiate
from factorized_hmr.utils.pylogger import Log

from factorized_hmr.utils.net_utils import get_scheduled_loss_weight, length_to_mask
from factorized_hmr.network.endecoder import EnDecoder
from factorized_hmr.network.postprocess import (
    pp_static_joint,
    process_ik,
    pp_static_joint_cam,
)
from factorized_hmr.utils import stats_compose

from pytorch3d.transforms import (
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
    axis_angle_to_matrix,
    matrix_to_axis_angle,
)
from factorized_hmr.utils.geo.hmr_cam import (
    compute_bbox_info_bedlam,
    compute_transl_full_cam,
    get_a_pred_cam,
    perspective_projection,
    project_to_bi01,
)
from factorized_hmr.utils.geo.hmr_global import (
    get_smpl_params_w_Rt_v2,
    rollout_local_transl_vel,
    get_static_joint_mask,
)
from factorized_hmr.utils.wis3d_utils import make_wis3d, add_motion_as_lines
from factorized_hmr.utils.smplx_utils import build_bodypart_idx_437


DEFAULT_IN_ATTR = ("obs", "f_cliffcam", "f_imgseq", "f_cam_angvel")


def _normalize_in_attr(in_attr):
    if in_attr is None:
        return list(DEFAULT_IN_ATTR)
    if isinstance(in_attr, str):
        return [in_attr]
    return list(in_attr)


def _get_input(inputs, key, aliases=()):
    for name in (key, *aliases):
        if name in inputs:
            return inputs[name]
    accepted = ", ".join((key, *aliases))
    raise KeyError(f"Missing condition input for '{key}'. Expected one of: {accepted}")


def build_gvhmr_f_condition(inputs, args, in_attr, cam_angvel_mean=None, cam_angvel_std=None):
    f_condition = {}
    for k in in_attr:
        if k == "obs":
            f_condition[k] = _get_input(inputs, "obs")
        elif k == "obs_rays":
            f_condition[k] = _get_input(inputs, "obs_rays")
        elif k == "f_cliffcam":
            if "f_cliffcam" in inputs:
                f_condition[k] = inputs["f_cliffcam"]
            else:
                f_condition[k] = compute_bbox_info_bedlam(inputs["bbx_xys"], inputs["K_fullimg"])
        elif k == "f_cam_angvel":
            if "f_cam_angvel" in inputs:
                f_cam_angvel = inputs["f_cam_angvel"]
            else:
                f_cam_angvel = _get_input(inputs, "cam_angvel")
                if args.normalize_cam_angvel:
                    f_cam_angvel = (f_cam_angvel - cam_angvel_mean) / cam_angvel_std
            f_condition[k] = f_cam_angvel
        elif k == "f_cam_t_vel":
            f_condition[k] = _get_input(inputs, "f_cam_t_vel", aliases=("cam_tvel",))
        elif k == "f_imgseq":
            f_condition[k] = _get_input(inputs, "f_imgseq")
        else:
            raise ValueError(
                f"Unknown GVHMR in_attr '{k}'. "
                "Supported keys are obs, obs_rays, f_cliffcam, f_cam_angvel, f_cam_t_vel, f_imgseq."
            )
    return f_condition


class Pipeline(nn.Module):
    def __init__(self, args, args_denoiser3d, **kwargs):
        super().__init__()
        self.args = args
        self.args_denoiser3d = args_denoiser3d
        self.in_attr = _normalize_in_attr(args.get("in_attr", DEFAULT_IN_ATTR))
        self.weights = args.weights  # loss weights

        # Networks
        self.denoiser3d = instantiate(args_denoiser3d, in_attr=self.in_attr, _recursive_=False)
        # Log.info(self.denoiser3d)

        # Normalizer
        self.endecoder: EnDecoder = instantiate(args.endecoder_opt, _recursive_=False)
        if self.args.normalize_cam_angvel:
            cam_angvel_stats = stats_compose.cam_angvel["manual"]
            self.register_buffer("cam_angvel_mean", torch.tensor(cam_angvel_stats["mean"]), persistent=False)
            self.register_buffer("cam_angvel_std", torch.tensor(cam_angvel_stats["std"]), persistent=False)

    # ========== Training ========== #

    def forward(self, inputs, train=False, postproc=False, static_cam=False):
        outputs = dict()
        length = inputs["length"]  # (B,) effective length of each sample

        # *. Conditions
        f_condition = build_gvhmr_f_condition(
            inputs,
            self.args,
            self.in_attr,
            cam_angvel_mean=getattr(self, "cam_angvel_mean", None),
            cam_angvel_std=getattr(self, "cam_angvel_std", None),
        )
        if train:
            f_condition = randomly_set_null_condition(f_condition, 0.1)

        # Forward & output
        model_output = self.denoiser3d(length=length, **f_condition)  # pred_x, pred_cam, static_conf_logits
        decode_dict = self.endecoder.decode(model_output["pred_x"])  # (B, L, C) -> dict
        outputs.update({"model_output": model_output, "decode_dict": decode_dict})

        # Post-processing
        outputs["pred_smpl_params_incam"] = {
            "body_pose": decode_dict["body_pose"],  # (B, L, 63)
            "betas": decode_dict["betas"],  # (B, L, 10)
            "global_orient": decode_dict["global_orient"],  # (B, L, 3)
            "transl": compute_transl_full_cam(model_output["pred_cam"], inputs["bbx_xys"], inputs["K_fullimg"]),
        }
        if not train:
            pred_smpl_params_global = get_smpl_params_w_Rt_v2(  # This function has for-loop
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
            outputs["static_conf_logits"] = model_output["static_conf_logits"]

            if postproc:  # apply post-processing
                if static_cam:  # extra post-processing to utilize static camera prior
                    outputs["pred_smpl_params_global"]["transl"] = pp_static_joint_cam(outputs, self.endecoder)
                else:
                    outputs["pred_smpl_params_global"]["transl"] = pp_static_joint(outputs, self.endecoder)
                body_pose = process_ik(outputs, self.endecoder)
                decode_dict["body_pose"] = body_pose
                outputs["pred_smpl_params_global"]["body_pose"] = body_pose
                outputs["pred_smpl_params_incam"]["body_pose"] = body_pose

            return outputs

        # ========== Compute Loss ========== #
        total_loss = 0
        mask = inputs["mask"]["valid"]  # (B, L)

        # 1. Simple loss: MSE
        pred_x = model_output["pred_x"]  # (B, L, C)
        target_x = self.endecoder.encode(inputs)['target_x']  # (B, L, C)
        simple_loss = F.mse_loss(pred_x, target_x, reduction="none")
        mask_simple = mask[:, :, None].expand(-1, -1, pred_x.size(2)).clone()  # (B, L, C)
        mask_simple[inputs["mask"]["spv_incam_only"], :, 142:] = False  # 3dpw training
        simple_loss = (simple_loss * mask_simple).mean()
        total_loss += simple_loss
        outputs["simple_loss"] = simple_loss

        # 2. Extra loss
        extra_funcs = [
            compute_extra_incam_loss,
            compute_extra_global_loss,
        ]
        for extra_func in extra_funcs:
            extra_loss, extra_loss_dict = extra_func(inputs, outputs, self)
            total_loss += extra_loss
            outputs.update(extra_loss_dict)

        outputs["loss"] = total_loss
        return outputs


class GvhmrTorsoPipeline(nn.Module):
    def __init__(self, args, args_denoiser3d, **kwargs):
        super().__init__()
        self.args = args
        self.args_denoiser3d = args_denoiser3d
        self.in_attr = _normalize_in_attr(args.get("in_attr", DEFAULT_IN_ATTR))
        self.weights = args.weights

        self.denoiser3d = instantiate(args_denoiser3d, in_attr=self.in_attr, _recursive_=False)
        self.endecoder: EnDecoder = instantiate(args.endecoder_opt, _recursive_=False)
        if self.args.normalize_cam_angvel:
            cam_angvel_stats = stats_compose.cam_angvel["manual"]
            self.register_buffer("cam_angvel_mean", torch.tensor(cam_angvel_stats["mean"]), persistent=False)
            self.register_buffer("cam_angvel_std", torch.tensor(cam_angvel_stats["std"]), persistent=False)

        self.body_pose_dim = len(self.endecoder.torso_joint_idx) * 6
        self.tail_dim = self.endecoder.get_motion_dim() - self.body_pose_dim
        
        self.register_buffer(
            "torso_fk_joint_idx",
            torch.tensor([j + 1 for j in self.endecoder.torso_joint_idx], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "torso_idx_437",
            build_bodypart_idx_437(self.endecoder.torso_joint_idx),
            persistent=False,
        )

    def forward(self, inputs, train=False, postproc=False, static_cam=False):
        outputs = dict()
        length = inputs["length"]

        f_condition = build_gvhmr_f_condition(
            inputs,
            self.args,
            self.in_attr,
            cam_angvel_mean=getattr(self, "cam_angvel_mean", None),
            cam_angvel_std=getattr(self, "cam_angvel_std", None),
        )
        if train:
            f_condition = randomly_set_null_condition(f_condition, 0.1)

        model_output = self.denoiser3d(length=length, **f_condition)
        decode_dict = self.endecoder.decode(model_output["pred_x"])
        outputs.update({"model_output": model_output, "decode_dict": decode_dict})

        outputs["pred_smpl_params_incam"] = {
            "body_pose": decode_dict["body_pose"],
            "betas": decode_dict["betas"],
            "global_orient": decode_dict["global_orient"],
            "transl": compute_transl_full_cam(model_output["pred_cam"], inputs["bbx_xys"], inputs["K_fullimg"]),
        }
        if not train and "global_orient_gv" in decode_dict and "local_transl_vel" in decode_dict:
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
            return outputs
        if not train:
            outputs["pred_smpl_params_global"] = {
                k: v.clone() if torch.is_tensor(v) else v
                for k, v in outputs["pred_smpl_params_incam"].items()
            }
            return outputs

        total_loss = 0
        pred_x = model_output["pred_x"]
        encoded = self.endecoder.encode(inputs)
        target_x = encoded["target_x"]
        target_x_mask = encoded["target_x_mask"].float()

        if self.weights.get("simple", 1.0) > 0.0:
            simple_loss = F.mse_loss(pred_x, target_x, reduction="none")
            simple_loss = (simple_loss * target_x_mask).sum() / target_x_mask.sum().clamp_min(1.0)
            total_loss += simple_loss * self.weights.get("simple", 1.0)
            outputs["simple_loss"] = simple_loss

        if self.weights.get("cam_beta", 0.0) > 0.0:
            pred_tail = pred_x[:, :, self.body_pose_dim:]
            target_tail = target_x[:, :, self.body_pose_dim:]
            tail_mask = target_x_mask[:, :, self.body_pose_dim:]
            cam_loss = F.mse_loss(pred_tail, target_tail, reduction="none")
            cam_loss = (cam_loss * tail_mask).sum() / tail_mask.sum().clamp_min(1.0)
            total_loss += cam_loss * self.weights["cam_beta"]
            outputs["cam_beta_loss"] = cam_loss

        extra_funcs = [
            compute_extra_incam_torso_gvhmr_loss,
            compute_extra_global_torso_gvhmr_loss,
        ]
        for extra_func in extra_funcs:
            extra_loss, extra_loss_dict = extra_func(inputs, outputs, self)
            total_loss += extra_loss
            outputs.update(extra_loss_dict)

        outputs["loss"] = total_loss
        return outputs


def randomly_set_null_condition(f_condition, uncond_prob=0.1):
    """Conditions are in shape (B, L, *)"""
    keys = list(f_condition.keys())
    for k in keys:
        if f_condition[k] is None:
            continue
        f_condition[k] = f_condition[k].clone()
        mask = torch.rand(f_condition[k].shape[:2], device=f_condition[k].device) < uncond_prob
        f_condition[k][mask] = 0.0
    return f_condition


def compute_extra_incam_loss(inputs, outputs, ppl):
    model_output = outputs["model_output"]
    decode_dict = outputs["decode_dict"]
    endecoder = ppl.endecoder
    weights = ppl.weights
    args = ppl.args

    extra_loss_dict = {}
    extra_loss = 0
    mask = inputs["mask"]["valid"]  # effective length mask
    mask_reproj = ~inputs["mask"]["spv_incam_only"]  # do not supervise reproj for 3DPW

    # Incam FK
    # prediction
    pred_c_j3d = endecoder.fk_v2(**outputs["pred_smpl_params_incam"])
    pred_cr_j3d = pred_c_j3d - pred_c_j3d[:, :, :1]  # (B, L, J, 3)

    # gt
    gt_c_j3d = endecoder.fk_v2(**inputs["smpl_params_c"])  # (B, L, J, 3)
    gt_cr_j3d = gt_c_j3d - gt_c_j3d[:, :, :1]  # (B, L, J, 3)

    # Root aligned C-MPJPE Loss
    if weights.cr_j3d > 0.0:
        cr_j3d_loss = F.mse_loss(pred_cr_j3d, gt_cr_j3d, reduction="none")
        cr_j3d_loss = (cr_j3d_loss * mask[..., None, None]).mean()
        extra_loss += cr_j3d_loss * weights.cr_j3d
        extra_loss_dict["cr_j3d_loss"] = cr_j3d_loss

    # Reprojection (to align with image)
    if weights.transl_c > 0.0:
        # pred_transl = decode_dict["transl"]  # (B, L, 3)
        # gt_transl = inputs["smpl_params_c"]["transl"]
        # transl_c_loss = F.l1_loss(pred_transl, gt_transl, reduction="none")
        # transl_c_loss = (transl_c_loss * mask[..., None]).mean()

        # Instead of supervising transl, we convert gt to pred_cam (prevent divide 0)
        pred_cam = model_output["pred_cam"]  # (B, L, 3)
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

        extra_loss_dict["transl_c_loss"] = transl_c_loss
        extra_loss += transl_c_loss * weights.transl_c

    if weights.j2d > 0.0:
        # prevent divide 0 or small value to overflow(fp16)
        reproj_z_thr = 0.3
        pred_c_j3d_z0_mask = pred_c_j3d[..., 2].abs() <= reproj_z_thr
        pred_c_j3d[pred_c_j3d_z0_mask] = reproj_z_thr
        gt_c_j3d_z0_mask = gt_c_j3d[..., 2].abs() <= reproj_z_thr
        gt_c_j3d[gt_c_j3d_z0_mask] = reproj_z_thr

        pred_j2d_01 = project_to_bi01(pred_c_j3d, inputs["bbx_xys"], inputs["K_fullimg"])
        gt_j2d_01 = project_to_bi01(gt_c_j3d, inputs["bbx_xys"], inputs["K_fullimg"])  # (B, L, J, 2)

        valid_mask = (
            (gt_c_j3d[..., 2] > reproj_z_thr)
            * (pred_c_j3d[..., 2] > reproj_z_thr)  # Be safe
            * (gt_j2d_01[..., 0] > 0.0)
            * (gt_j2d_01[..., 0] < 1.0)
            * (gt_j2d_01[..., 1] > 0.0)
            * (gt_j2d_01[..., 1] < 1.0)
        )[..., None]
        valid_mask[~mask_reproj] = False  # Do not supervise on 3dpw
        j2d_loss = F.mse_loss(pred_j2d_01, gt_j2d_01, reduction="none")
        j2d_loss = (j2d_loss * mask[..., None, None] * valid_mask).mean()

        extra_loss += j2d_loss * weights.j2d
        extra_loss_dict["j2d_loss"] = j2d_loss

    if weights.cr_verts > 0:
        # SMPL forward
        pred_c_verts437, pred_c_j17 = endecoder.smplx_model(**outputs["pred_smpl_params_incam"])
        root_ = pred_c_j17[:, :, [11, 12], :].mean(-2, keepdim=True)
        pred_cr_verts437 = pred_c_verts437 - root_

        gt_cr_verts437 = inputs["gt_cr_verts437"]  # (B, L, 437, 3)
        cr_vert_loss = F.mse_loss(pred_cr_verts437, gt_cr_verts437, reduction="none")
        cr_vert_loss = (cr_vert_loss * mask[:, :, None, None]).mean()
        extra_loss += cr_vert_loss * weights.cr_verts
        extra_loss_dict["cr_vert_loss"] = cr_vert_loss

    if weights.verts2d > 0:
        gt_c_verts437 = inputs["gt_c_verts437"]  # (B, L, 437, 3)

        # prevent divide 0 or small value to overflow(fp16)
        reproj_z_thr = 0.3
        pred_c_verts437_z0_mask = pred_c_verts437[..., 2].abs() <= reproj_z_thr
        pred_c_verts437[pred_c_verts437_z0_mask] = reproj_z_thr
        gt_c_verts437_z0_mask = gt_c_verts437[..., 2].abs() <= reproj_z_thr
        gt_c_verts437[gt_c_verts437_z0_mask] = reproj_z_thr

        pred_verts2d_01 = project_to_bi01(pred_c_verts437, inputs["bbx_xys"], inputs["K_fullimg"])
        gt_verts2d_01 = project_to_bi01(gt_c_verts437, inputs["bbx_xys"], inputs["K_fullimg"])  # (B, L, 437, 2)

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

        extra_loss += verts2d_loss * weights.verts2d
        extra_loss_dict["verts2d_loss"] = verts2d_loss

    return extra_loss, extra_loss_dict


def compute_extra_global_loss(inputs, outputs, ppl):
    decode_dict = outputs["decode_dict"]
    endecoder = ppl.endecoder
    weights = ppl.weights
    args = ppl.args

    extra_loss_dict = {}
    extra_loss = 0
    mask = inputs["mask"]["valid"].clone()  # (B, L)
    mask[inputs["mask"]["spv_incam_only"]] = False

    if weights.transl_w > 0:
        # compute pred_transl_w by rollout
        gt_transl_w = inputs["smpl_params_w"]["transl"]
        gt_global_orient_w = inputs["smpl_params_w"]["global_orient"]
        local_transl_vel = decode_dict["local_transl_vel"]
        pred_transl_w = rollout_local_transl_vel(local_transl_vel, gt_global_orient_w, gt_transl_w[:, [0]])

        trans_w_loss = F.l1_loss(pred_transl_w, gt_transl_w, reduction="none")
        trans_w_loss = (trans_w_loss * mask[..., None]).mean()
        extra_loss += trans_w_loss * weights.transl_w
        extra_loss_dict["transl_w_loss"] = trans_w_loss

    # Static-Conf loss
    if weights.static_conf_bce > 0:
        # Compute gt by thresholding velocity
        vel_thr = args.static_conf.vel_thr
        assert vel_thr > 0
        joint_ids = [7, 10, 8, 11, 20, 21]  # [L_Ankle, L_foot, R_Ankle, R_foot, L_wrist, R_wrist]
        gt_w_j3d = endecoder.fk_v2(**inputs["smpl_params_w"])  # (B, L, J=22, 3)
        static_gt = get_static_joint_mask(gt_w_j3d, vel_thr=vel_thr, repeat_last=True)  # (B, L, J)
        static_gt = static_gt[:, :, joint_ids].float()  # (B, L, J')
        pred_static_conf_logits = outputs["model_output"]["static_conf_logits"]

        static_conf_loss = F.binary_cross_entropy_with_logits(pred_static_conf_logits, static_gt, reduction="none")
        static_conf_loss = (static_conf_loss * mask[..., None]).mean()
        extra_loss += static_conf_loss * weights.static_conf_bce
        extra_loss_dict["static_conf_loss"] = static_conf_loss

    return extra_loss, extra_loss_dict


def compute_extra_incam_torso_gvhmr_loss(inputs, outputs, ppl):
    model_output = outputs["model_output"]
    endecoder = ppl.endecoder
    weights = ppl.weights

    extra_loss_dict = {}
    extra_loss = 0
    mask = inputs["mask"]["valid"]
    mask_reproj = ~inputs["mask"]["spv_incam_only"]

    pred_c_j3d = endecoder.fk_v2(**outputs["pred_smpl_params_incam"])
    pred_cr_j3d = pred_c_j3d - pred_c_j3d[:, :, :1]
    gt_c_j3d = endecoder.fk_v2(**inputs["smpl_params_c"])
    gt_cr_j3d = gt_c_j3d - gt_c_j3d[:, :, :1]

    pred_c_j3d_torso = pred_c_j3d[:, :, ppl.torso_fk_joint_idx]
    pred_cr_j3d_torso = pred_cr_j3d[:, :, ppl.torso_fk_joint_idx]
    gt_c_j3d_torso = gt_c_j3d[:, :, ppl.torso_fk_joint_idx]
    gt_cr_j3d_torso = gt_cr_j3d[:, :, ppl.torso_fk_joint_idx]

    if weights.get("transl_c", 0.0) > 0.0:
        pred_cam = model_output["pred_cam"]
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
        transl_c_loss = F.mse_loss(pred_cam, gt_pred_cam, reduction="none")
        transl_c_loss = (transl_c_loss * mask[..., None] * valid_mask).mean()
        extra_loss_dict["transl_c_loss"] = transl_c_loss
        extra_loss += transl_c_loss * weights.transl_c

    if weights.get("cr_j3d", 0.0) > 0.0:
        cr_j3d_loss = F.mse_loss(pred_cr_j3d_torso, gt_cr_j3d_torso, reduction="none")
        cr_j3d_loss = (cr_j3d_loss * mask[..., None, None]).mean()
        extra_loss += cr_j3d_loss * weights.cr_j3d
        extra_loss_dict["cr_j3d_loss"] = cr_j3d_loss

    if weights.get("j2d", 0.0) > 0.0:
        reproj_z_thr = 0.3
        pred_c_j3d_safe = pred_c_j3d_torso.clone()
        gt_c_j3d_safe = gt_c_j3d_torso.clone()
        pred_c_j3d_safe[pred_c_j3d_safe[..., 2].abs() <= reproj_z_thr] = reproj_z_thr
        gt_c_j3d_safe[gt_c_j3d_safe[..., 2].abs() <= reproj_z_thr] = reproj_z_thr

        pred_j2d_01 = project_to_bi01(pred_c_j3d_safe, inputs["bbx_xys"], inputs["K_fullimg"])
        gt_j2d_01 = project_to_bi01(gt_c_j3d_safe, inputs["bbx_xys"], inputs["K_fullimg"])

        valid_mask = (
            (gt_c_j3d_safe[..., 2] > reproj_z_thr)
            * (pred_c_j3d_safe[..., 2] > reproj_z_thr)
            * (gt_j2d_01[..., 0] > 0.0)
            * (gt_j2d_01[..., 0] < 1.0)
            * (gt_j2d_01[..., 1] > 0.0)
            * (gt_j2d_01[..., 1] < 1.0)
        )[..., None]
        valid_mask[~mask_reproj] = False
        j2d_loss = F.mse_loss(pred_j2d_01, gt_j2d_01, reduction="none")
        j2d_loss = (j2d_loss * mask[..., None, None] * valid_mask).mean()
        extra_loss += j2d_loss * weights.j2d
        extra_loss_dict["j2d_loss"] = j2d_loss

    if weights.get("cr_verts", 0.0) > 0.0 or weights.get("verts2d", 0.0) > 0.0:
        pred_c_verts437, pred_c_j17 = endecoder.smplx_model(**outputs["pred_smpl_params_incam"])
        root_ = pred_c_j17[:, :, [11, 12], :].mean(-2, keepdim=True)
        pred_cr_verts437 = pred_c_verts437 - root_

        torso_idx_437 = ppl.torso_idx_437
        pred_c_verts_torso = pred_c_verts437[:, :, torso_idx_437]
        pred_cr_verts_torso = pred_cr_verts437[:, :, torso_idx_437]
        gt_c_verts_torso = inputs["gt_c_verts437"][:, :, torso_idx_437]
        gt_cr_verts_torso = inputs["gt_cr_verts437"][:, :, torso_idx_437]

        if weights.get("cr_verts", 0.0) > 0.0:
            cr_vert_loss = F.mse_loss(pred_cr_verts_torso, gt_cr_verts_torso, reduction="none")
            cr_vert_loss = (cr_vert_loss * mask[:, :, None, None]).mean()
            extra_loss += cr_vert_loss * weights.cr_verts
            extra_loss_dict["cr_vert_loss"] = cr_vert_loss

        if weights.get("verts2d", 0.0) > 0.0:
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
            valid_mask[~mask_reproj] = False
            verts2d_loss = F.mse_loss(pred_verts2d_01, gt_verts2d_01, reduction="none")
            verts2d_loss = (verts2d_loss * mask[..., None, None] * valid_mask).mean()
            extra_loss += verts2d_loss * weights.verts2d
            extra_loss_dict["verts2d_loss"] = verts2d_loss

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

        direct_joint_idx = [0, 1, 2, 5, 8, 11, 12, 13]
        direct_mask = torch.zeros(
            gt_c_j3d.shape[:3], device=gt_c_j3d.device, dtype=torch.bool
        )
        direct_mask[..., direct_joint_idx] = True
        
        valid_proj_mask = (
            (gt_c_j3d[..., 2] > reproj_z_thr)
            & (pred_c_j3d[..., 2] > reproj_z_thr)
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


def compute_extra_global_torso_gvhmr_loss(inputs, outputs, ppl):
    mask = inputs["mask"]["valid"].clone()

    extra_loss_dict = {}
    extra_loss = 0

    if ppl.weights.get("transl_w", 0.0) > 0.0:
        gt_transl_w = inputs["smpl_params_w"]["transl"]
        gt_global_orient_w = inputs["smpl_params_w"]["global_orient"]
        local_transl_vel = outputs["decode_dict"]["local_transl_vel"]
        pred_transl_w = rollout_local_transl_vel(local_transl_vel, gt_global_orient_w, gt_transl_w[:, [0]])

        trans_w_loss = F.l1_loss(pred_transl_w, gt_transl_w, reduction="none")
        trans_w_loss = (trans_w_loss * mask[..., None]).mean()
        extra_loss += trans_w_loss * ppl.weights.transl_w
        extra_loss_dict["transl_w_loss"] = trans_w_loss

    return extra_loss, extra_loss_dict
