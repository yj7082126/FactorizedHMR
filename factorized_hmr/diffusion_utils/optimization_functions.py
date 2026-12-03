import torch
import torch.nn.functional as F

from factorized_hmr.utils.geo.hmr_cam import compute_transl_full_cam, perspective_projection
from factorized_hmr.utils.rotation_conversions import axis_angle_to_matrix
from factorized_hmr.utils.vis.cv2_utils import (
    coco17_to_smplx21_batch,
    coco17_vis_to_smplx21_batch,
    openpose25_to_smplx21_batch,
    openpose25_vis_to_smplx21_batch,
)


class ProjectedDirectGuidance:
    """
    Sampling-time guidance using GT 2D pixels for the 12 directly supervised joints.

    Expected GT shape:
        gt_j2d_px: (B, L, 12, 2)

    The GT joint order must match:
        pred_j2d_px[:, :, direct_joint_idx, :]
    """

    def __init__(
        self,
        ppl,
        gt_j2d_px,
        decode_inputs,
        vis_mask,
        reproj_z_thr=0.3,
        guidance_scale=10000.0,
        direct_joint_idx=[3, 4, 6, 7, 15, 16, 17, 18, 19, 20],
        guidance_space="x",
        use_print=False,
        # beta=4.0,
    ):
        self.ppl = ppl
        self.decode_inputs = decode_inputs
        self.vis_mask = vis_mask
        self.reproj_z_thr = reproj_z_thr
        self.guidance_scale = guidance_scale
        self.guidance_space = guidance_space
        # self.beta = beta

        self.bbx_xys = decode_inputs["bbx_xys"]
        self.K_fullimg = decode_inputs['K_fullimg']
        self.j2d_visible_mask = decode_inputs["condition_mask"]["j2d_visible_mask"]
        if self.j2d_visible_mask is not None:
            if self.j2d_visible_mask.shape[-1] == 17:
                self.j2d_visible_mask = coco17_vis_to_smplx21_batch(self.j2d_visible_mask)
            elif self.j2d_visible_mask.shape[-1] == 25:
                self.j2d_visible_mask = openpose25_vis_to_smplx21_batch(self.j2d_visible_mask)

        self.direct_joint_idx = direct_joint_idx
        # self.direct_joint_idx = [6, 7, 19, 20]
        if gt_j2d_px.shape[-2] == 17:
            gt_j2d_px = coco17_to_smplx21_batch(gt_j2d_px)
        elif gt_j2d_px.shape[-2] == 25:
            gt_j2d_px = openpose25_to_smplx21_batch(gt_j2d_px)
        elif gt_j2d_px.shape[-2] != 21:
            raise ValueError(
                f"ProjectedDirectGuidance expects 17, 21, or 25 keypoints, got {gt_j2d_px.shape[-2]}"
            )
        self.gt_j2d_px = gt_j2d_px[:, :, self.direct_joint_idx, :2]
        self.use_print = use_print

    @torch.enable_grad()
    def __call__(self, x, t, p_mean_var, **model_kwargs):
        pred_xstart = p_mean_var["pred_xstart"]
        grad_target = pred_xstart if self.guidance_space == "pred_xstart" else x
        
        decode_inputs = model_kwargs.get("decode_inputs", self.decode_inputs)
        decode_dict = self.ppl.endecoder.decode(pred_xstart, decode_inputs)

        if p_mean_var.get("pred_cam", None) is not None:
            pred_smpl_params_incam = {
                "body_pose": decode_dict["body_pose"],
                "betas": decode_dict["betas"],
                "global_orient": decode_dict["global_orient"],
                "transl": compute_transl_full_cam(
                    p_mean_var["pred_cam"], self.bbx_xys, self.K_fullimg
                ),
            }
        else:
            pred_smpl_params_incam = {
                "body_pose": decode_dict["body_pose"],
                "betas": decode_dict["betas"],
                "global_orient": self.decode_inputs["smpl_params_c"]["global_orient"],
                "transl": self.decode_inputs["smpl_params_c"]["transl"]
            }    
        pred_c_j3d = self.ppl.endecoder.fk_v2(**pred_smpl_params_incam)[:, :, 1:, :]
        # pred_c_j3d = decode_dict['joint_pos']
        
        pred_j2d_px = perspective_projection(pred_c_j3d, self.K_fullimg)
        pred_j2d_px_direct = pred_j2d_px[:, :, self.direct_joint_idx, :]
        pred_c_j3d_direct = pred_c_j3d[:, :, self.direct_joint_idx, :]

        proj_mask = (
            (pred_c_j3d_direct[..., 2] > self.reproj_z_thr) & self.vis_mask[..., None]
        )

        if self.j2d_visible_mask is not None:
            if self.j2d_visible_mask.shape[-1] == 21:
                visible_mask = self.j2d_visible_mask[:, :, self.direct_joint_idx]
            else:
                visible_mask = self.j2d_visible_mask
            proj_mask = proj_mask & visible_mask

        proj_mask = proj_mask[..., None].float()

        proj_direct_loss = F.l1_loss(
            pred_j2d_px_direct,
            self.gt_j2d_px,
            reduction="none",
            # beta=self.beta,
        )
        # if self.use_print:
        #     print(proj_direct_loss[0].mean(0))
        proj_direct_loss = (proj_direct_loss * proj_mask).sum() / proj_mask.sum().clamp_min(1.0)
        if self.use_print:
            print(pred_j2d_px_direct[0])
            print(self.gt_j2d_px[0])
            print(proj_direct_loss)

        grad = torch.autograd.grad(
            -self.guidance_scale * proj_direct_loss,
            grad_target,
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )[0]
        grad_norm = grad.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-6)
        grad = grad / grad_norm.view(-1, 1, 1)
        grad_mask = torch.zeros_like(grad_target)
        grad_mask[..., :126] = 1
        grad = grad * grad_mask
        grad = grad * self.guidance_scale
        return grad


class RootParamGuidance:
    """
    Sampling-time guidance using a camera-root prior.

    This is intended for stage-2 inpainting/refinement, where stage 1 provides
    an initial camera-space root estimate that should act as a soft anchor
    rather than a hard fixed condition.

    Expected target shapes:
        target_global_orient: (B, L, 3) axis-angle
        target_transl:        (B, L, 3)
    """

    def __init__(
        self,
        ppl,
        target_global_orient,
        target_transl,
        decode_inputs,
        vis_mask,
        guidance_scale=100.0,
        orient_weight=1.0,
        transl_weight=1.0,
        guidance_space="x",
    ):
        self.ppl = ppl
        self.decode_inputs = decode_inputs
        self.vis_mask = vis_mask
        self.guidance_scale = guidance_scale
        self.orient_weight = orient_weight
        self.transl_weight = transl_weight
        self.guidance_space = guidance_space

        self.bbx_xys = decode_inputs["bbx_xys"]
        self.K_fullimg = decode_inputs["K_fullimg"]
        self.target_global_orient = target_global_orient
        self.target_transl = target_transl

    @torch.enable_grad()
    def __call__(self, x, t, p_mean_var, **model_kwargs):
        pred_xstart = p_mean_var["pred_xstart"]
        grad_target = pred_xstart if self.guidance_space == "pred_xstart" else x

        decode_inputs = model_kwargs.get("decode_inputs", self.decode_inputs)
        decode_dict = self.ppl.endecoder.decode(pred_xstart, decode_inputs)

        if p_mean_var.get("pred_cam", None) is None:
            raise KeyError("RootParamGuidance requires `pred_cam` in p_mean_var.")

        pred_global_orient = decode_dict["global_orient"]
        pred_transl = compute_transl_full_cam(
            p_mean_var["pred_cam"], self.bbx_xys, self.K_fullimg
        )

        valid_mask = self.vis_mask[..., None].float()

        pred_R = axis_angle_to_matrix(pred_global_orient)
        target_R = axis_angle_to_matrix(self.target_global_orient.to(pred_global_orient))
        rel_R = pred_R @ target_R.transpose(-1, -2)
        trace = rel_R.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        orient_err = torch.acos(torch.clamp((trace - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6))
        orient_loss = (orient_err[..., None] * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)

        transl_loss = F.mse_loss(
            pred_transl,
            self.target_transl.to(pred_transl),
            reduction="none",
        )
        transl_loss = (transl_loss * valid_mask).sum() / valid_mask.expand_as(transl_loss).sum().clamp_min(1.0)

        root_loss = self.orient_weight * orient_loss + self.transl_weight * transl_loss

        grad = torch.autograd.grad(
            -self.guidance_scale * root_loss,
            grad_target,
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )[0]
        grad_norm = grad.flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-6)
        grad = grad / grad_norm.view(-1, 1, 1)
        grad = grad * self.guidance_scale
        return grad
