import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra.utils import instantiate

from factorized_hmr.utils.geo.hmr_cam import perspective_projection
from factorized_hmr.utils.net_utils import length_to_mask


def _loss_weight(weights, *names):
    return max(float(weights.get(name, 0.0)) for name in names)


def _clone_params(params):
    return {k: v.clone() for k, v in params.items()}


def _masked_mean(loss, mask):
    while mask.dim() < loss.dim():
        mask = mask.unsqueeze(-1)
    mask = mask.to(dtype=loss.dtype, device=loss.device).expand_as(loss)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def _smooth_l1_or_l1(pred, target, beta=0.02):
    if beta is None or beta <= 0:
        return F.l1_loss(pred, target, reduction="none")
    return F.smooth_l1_loss(pred, target, reduction="none", beta=beta)


def _second_order_accel(x):
    return x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]


class SparseToSmplxRefinerPipeline(nn.Module):
    """Training pipeline for Stage-1-anchored sparse vertices -> SMPL-X.

    The target sparse vertices come from the full camera-space SMPL-X sequence.
    The Stage-1 initialization is built separately, usually by zeroing the
    non-torso body joints while keeping root, translation, betas, and torso
    body-pose joints from the same sequence.
    """

    def __init__(self, args, refiner, **kwargs):
        super().__init__()
        del kwargs
        self.args = args
        self.weights = args.get("weights", {})
        self.refiner = instantiate(refiner, _recursive_=False)
        self.endecoder = instantiate(args.endecoder_opt, _recursive_=False)

    @property
    def target_mode(self):
        return self.refiner.target_mode

    def zero_unknown_body_pose(self, params):
        out = _clone_params(params)
        body = out["body_pose"].reshape(*out["body_pose"].shape[:2], 21, 3).clone()
        body[:, :, self.refiner.unknown_body_joint_idx] = 0.0
        out["body_pose"] = body.reshape(*body.shape[:2], 63)
        return out

    def make_stage1_params(self, inputs):
        source_key = self.args.get("stage1_param_key", "smpl_params_c")
        if source_key not in inputs:
            raise KeyError(f"Missing Stage-1 parameter source {source_key!r}")
        stage1_params = _clone_params(inputs[source_key])
        if self.args.get("zero_unknown_body_pose", True):
            stage1_params = self.zero_unknown_body_pose(stage1_params)
        if self.args.get("detach_stage1", True):
            stage1_params = {k: v.detach() for k, v in stage1_params.items()}
        return stage1_params

    def sparse_from_params(self, params):
        if self.target_mode == "v437":
            verts437, joints17 = self.refiner.sparse_model(**params)
            return {
                "vertices": verts437,
                "verts437": verts437,
                "joints17": joints17,
            }

        verts569, support132, verts437, joints17 = self.refiner.sparse_model.forward_v569(
            **params
        )
        return {
            "vertices": verts569,
            "support132": support132,
            "verts437": verts437,
            "joints17": joints17,
        }

    def maybe_add_target_noise(self, target_vertices, train):
        noise_std = float(self.args.get("target_vertex_noise_std", 0.0))
        if train and noise_std > 0.0:
            target_vertices = target_vertices + torch.randn_like(target_vertices) * noise_std
        return target_vertices

    def forward(
        self,
        inputs,
        train=False,
        compute_loss=None,
        return_intermediate=False,
        **kwargs,
    ):
        del kwargs
        if compute_loss is None:
            compute_loss = train
        target_fields = self.sparse_from_params(inputs["smpl_params_c"])
        target_vertices = target_fields["vertices"].detach()
        target_vertices_in = self.maybe_add_target_noise(target_vertices, train=train)
        stage1_params = self.make_stage1_params(inputs)

        refiner_outputs = self.refiner(
            target_vertices_in,
            stage1_params,
            return_intermediate=return_intermediate or self.args.get("return_intermediate", False),
        )
        pred_params = refiner_outputs["pred_smpl_params"]
        pred_fields = self.sparse_from_params(pred_params)

        outputs = {
            **refiner_outputs,
            "pred_smpl_params_incam": pred_params,
            "stage1_smpl_params_incam": stage1_params,
            "target_vertices": target_vertices,
            "target_vertices_input": target_vertices_in,
            "target_verts437": target_fields["verts437"],
            "target_c_joints17": target_fields["joints17"],
            "pred_vertices": pred_fields["vertices"],
            "pred_verts437": pred_fields["verts437"],
            "pred_c_joints17": pred_fields["joints17"],
        }
        if "support132" in target_fields:
            outputs["target_support132"] = target_fields["support132"]
            outputs["pred_support132"] = pred_fields["support132"]

        if compute_loss:
            loss, loss_dict = self.compute_losses(inputs, outputs)
            outputs["loss"] = loss
            outputs.update(loss_dict)
        return outputs

    def compute_losses(self, inputs, outputs):
        weights = self.weights
        total_loss = torch.zeros((), device=outputs["pred_vertices"].device)
        loss_dict = {}

        B, L = outputs["pred_vertices"].shape[:2]
        frame_mask = length_to_mask(inputs["length"], L).to(outputs["pred_vertices"].device)
        sparse_beta = self.args.get("sparse_loss_beta", 0.02)
        pose_beta = self.args.get("pose_loss_beta", 0.02)
        joint_beta = self.args.get("joint_loss_beta", 0.02)

        sparse_weight = weights.get("sparse_vertex", 1.0)
        if sparse_weight > 0.0:
            sparse_loss = _smooth_l1_or_l1(
                outputs["pred_vertices"],
                outputs["target_vertices"],
                beta=sparse_beta,
            )
            sparse_loss = _masked_mean(sparse_loss, frame_mask[:, :, None, None])
            total_loss = total_loss + sparse_loss * sparse_weight
            loss_dict["sparse_vertex_loss"] = sparse_loss

        pose_weight = weights.get("pose_unknown", 0.0)
        pred_body = outputs["pred_smpl_params_incam"]["body_pose"].reshape(B, L, 21, 3)
        gt_body = inputs["smpl_params_c"]["body_pose"].reshape(B, L, 21, 3)
        stage1_body = outputs["stage1_smpl_params_incam"]["body_pose"].reshape(B, L, 21, 3)
        unknown_idx = outputs["unknown_body_joint_idx"]
        if pose_weight > 0.0:
            pose_loss = _smooth_l1_or_l1(
                pred_body[:, :, unknown_idx],
                gt_body[:, :, unknown_idx],
                beta=pose_beta,
            )
            pose_loss = _masked_mean(pose_loss, frame_mask[:, :, None, None])
            total_loss = total_loss + pose_loss * pose_weight
            loss_dict["pose_unknown_loss"] = pose_loss

        pose_reg_weight = weights.get("pose_reg", 0.0)
        if pose_reg_weight > 0.0:
            pose_delta = pred_body[:, :, unknown_idx] - stage1_body[:, :, unknown_idx]
            pose_reg_loss = _masked_mean(pose_delta.pow(2), frame_mask[:, :, None, None])
            total_loss = total_loss + pose_reg_loss * pose_reg_weight
            loss_dict["pose_reg_loss"] = pose_reg_loss

        temporal_pose_weight = weights.get("temporal_pose", weights.get("temporal_smoothness", 0.0))
        if temporal_pose_weight > 0.0 and L > 2:
            pose_acc = _second_order_accel(pred_body[:, :, unknown_idx])
            accel_mask = frame_mask[:, 2:] & frame_mask[:, 1:-1] & frame_mask[:, :-2]
            temporal_pose_loss = _masked_mean(pose_acc.pow(2), accel_mask[:, :, None, None])
            total_loss = total_loss + temporal_pose_loss * temporal_pose_weight
            loss_dict["temporal_pose_loss"] = temporal_pose_loss

        temporal_vertices_weight = weights.get("temporal_vertices", 0.0)
        if temporal_vertices_weight > 0.0 and L > 2:
            vert_acc = _second_order_accel(outputs["pred_vertices"])
            accel_mask = frame_mask[:, 2:] & frame_mask[:, 1:-1] & frame_mask[:, :-2]
            temporal_vertices_loss = _masked_mean(vert_acc.pow(2), accel_mask[:, :, None, None])
            total_loss = total_loss + temporal_vertices_loss * temporal_vertices_weight
            loss_dict["temporal_vertices_loss"] = temporal_vertices_loss

        coco17_c_weight = _loss_weight(
            weights, "coco17_c", "v569_coco17_c", "v549_coco17_c"
        )
        if coco17_c_weight > 0.0:
            coco17_c_loss = _smooth_l1_or_l1(
                outputs["pred_c_joints17"],
                outputs["target_c_joints17"],
                beta=joint_beta,
            )
            coco17_c_loss = _masked_mean(coco17_c_loss, frame_mask[:, :, None, None])
            total_loss = total_loss + coco17_c_loss * coco17_c_weight
            loss_dict["coco17_c_loss"] = coco17_c_loss

        coco17_cr_weight = _loss_weight(
            weights, "coco17_cr", "v569_coco17_cr", "v549_coco17_cr"
        )
        if coco17_cr_weight > 0.0:
            pred_root = outputs["pred_c_joints17"][:, :, [11, 12], :].mean(-2, keepdim=True)
            target_root = outputs["target_c_joints17"][:, :, [11, 12], :].mean(-2, keepdim=True)
            pred_cr = outputs["pred_c_joints17"] - pred_root
            target_cr = outputs["target_c_joints17"] - target_root
            coco17_cr_loss = _smooth_l1_or_l1(pred_cr, target_cr, beta=joint_beta)
            coco17_cr_loss = _masked_mean(coco17_cr_loss, frame_mask[:, :, None, None])
            total_loss = total_loss + coco17_cr_loss * coco17_cr_weight
            loss_dict["coco17_cr_loss"] = coco17_cr_loss

        proj_weight = weights.get("coco17_proj", 0.0)
        if proj_weight > 0.0 and "K_fullimg" in inputs:
            reproj_z_thr = float(self.args.get("reproj_z_thr", 0.3))
            pred_j = torch.cat(
                [
                    outputs["pred_c_joints17"][..., :2],
                    outputs["pred_c_joints17"][..., 2:3].clamp_min(reproj_z_thr),
                ],
                dim=-1,
            )
            target_j = torch.cat(
                [
                    outputs["target_c_joints17"][..., :2],
                    outputs["target_c_joints17"][..., 2:3].clamp_min(reproj_z_thr),
                ],
                dim=-1,
            )
            pred_j2d = perspective_projection(pred_j, inputs["K_fullimg"])
            target_j2d = perspective_projection(target_j, inputs["K_fullimg"])
            valid = (
                (pred_j[..., 2] > reproj_z_thr)
                & (target_j[..., 2] > reproj_z_thr)
                & frame_mask[:, :, None]
            )
            proj_loss = F.smooth_l1_loss(pred_j2d, target_j2d, reduction="none", beta=4.0)
            proj_loss = _masked_mean(proj_loss, valid[:, :, :, None])
            total_loss = total_loss + proj_loss * proj_weight
            loss_dict["coco17_proj_loss"] = proj_loss

        return total_loss, loss_dict
