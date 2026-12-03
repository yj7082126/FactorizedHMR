import torch
import torch.nn as nn

from factorized_hmr.utils.body_model.smplx_lite import SmplxLiteV437Coco17
from factorized_hmr.utils.smplx_utils import build_bodypart_idx_437


def rigid_align_points(source, target, align_idx=None, eps=1e-8):
    """Rigidly align source points to target points with a differentiable Kabsch fit."""
    out_dtype = source.dtype
    autocast_device = source.device.type if source.device.type in {"cuda", "cpu"} else "cuda"
    with torch.amp.autocast(device_type=autocast_device, enabled=False):
        source_f = source.float()
        target_f = target.float()
        if align_idx is not None:
            source_fit = source_f[..., align_idx, :]
            target_fit = target_f[..., align_idx, :]
        else:
            source_fit = source_f
            target_fit = target_f

        source_center = source_fit.mean(dim=-2, keepdim=True)
        target_center = target_fit.mean(dim=-2, keepdim=True)
        source_zero = source_fit - source_center
        target_zero = target_fit - target_center

        cov = source_zero.transpose(-1, -2) @ target_zero
        u, _, vh = torch.linalg.svd(cov)
        v = vh.transpose(-1, -2)
        det = torch.det(v @ u.transpose(-1, -2))
        diag = torch.ones(*det.shape, 3, device=source.device, dtype=source_f.dtype)
        diag[..., -1] = torch.where(det < 0, -1.0, 1.0)
        rot = v @ torch.diag_embed(diag) @ u.transpose(-1, -2)

        aligned = (source_f - source_center) @ rot + target_center
        trans = (target_center - source_center @ rot).squeeze(-2)
    return aligned.to(out_dtype), rot.to(out_dtype), trans.to(out_dtype)


class SparseToSmplxUpdateMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=1024, num_layers=3, dropout=0.0):
        super().__init__()
        layers = []
        dim = in_dim
        for _ in range(max(num_layers - 1, 1)):
            layers.extend(
                [
                    nn.Linear(dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                ]
            )
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            dim = hidden_dim
        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Stage1AnchoredSparseToSmplxRefiner(nn.Module):
    """DuoMo-style sparse-vertex to SMPLX refiner with optional Stage-1 anchors.

    When ``fix_stage1`` is true, global orientation, translation, betas, and the
    configured fixed body joints are copied from Stage 1 after every cascade
    stage. Only the remaining body joints receive predicted updates.

    When ``fix_stage1`` is false, Stage-1 values are only initialization and the
    MLP cascade predicts updates for global orientation, translation, betas, and
    all 21 body-pose joints.
    """

    def __init__(
        self,
        target_mode="v569",
        fixed_body_joint_idx=(0, 1, 2, 5, 8, 11, 12, 13),
        fix_stage1=True,
        num_stages=3,
        hidden_dim=1024,
        num_layers=3,
        dropout=0.0,
        update_scale=0.05,
        align=True,
        align_body_joint_idx=(11, 14),
    ):
        super().__init__()
        if target_mode not in {"v437", "v569"}:
            raise ValueError(f"target_mode must be 'v437' or 'v569', got {target_mode!r}")

        self.target_mode = target_mode
        self.vertex_count = 437 if target_mode == "v437" else 569
        self.fix_stage1 = bool(fix_stage1)
        self.num_stages = int(num_stages)
        self.update_scale = float(update_scale)
        self.align = bool(align)

        fixed_idx = torch.tensor(sorted(set(int(i) for i in fixed_body_joint_idx)), dtype=torch.long)
        unknown_idx = torch.tensor([i for i in range(21) if i not in set(fixed_idx.tolist())], dtype=torch.long)
        self.register_buffer("fixed_body_joint_idx", fixed_idx, persistent=False)
        self.register_buffer("unknown_body_joint_idx", unknown_idx, persistent=False)

        align_idx_437 = build_bodypart_idx_437(align_body_joint_idx).long()
        if target_mode == "v569":
            align_idx = align_idx_437 + 132
        else:
            align_idx = align_idx_437
        self.register_buffer("align_vertex_idx", align_idx, persistent=False)

        self.sparse_model = SmplxLiteV437Coco17()
        for param in self.sparse_model.parameters():
            param.requires_grad_(False)

        self.update_dim = len(unknown_idx) * 3 if self.fix_stage1 else 3 + 3 + 10 + 21 * 3
        in_dim = self.vertex_count * 3
        self.mlps = nn.ModuleList(
            [
                SparseToSmplxUpdateMLP(
                    in_dim=in_dim,
                    out_dim=self.update_dim,
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    dropout=dropout,
                )
                for _ in range(self.num_stages)
            ]
        )

    def _canonicalize_params(self, stage1_params):
        body_pose = stage1_params["body_pose"]
        if body_pose.dim() == 4:
            body_pose = body_pose.reshape(*body_pose.shape[:2], -1)
        if body_pose.shape[-1] != 63:
            raise ValueError(f"body_pose must have 63 dims, got {tuple(body_pose.shape)}")

        B, L = body_pose.shape[:2]
        params = {"body_pose": body_pose}
        for key, dim in [("global_orient", 3), ("transl", 3), ("betas", 10)]:
            value = stage1_params[key]
            if value.dim() == 2:
                value = value[:, None, :].expand(B, L, dim).contiguous()
            if value.shape[:2] != (B, L) or value.shape[-1] != dim:
                raise ValueError(f"{key} expected {(B, L, dim)}, got {tuple(value.shape)}")
            params[key] = value
        return params

    def _clone_init_params(self, stage1_params):
        params = self._canonicalize_params(stage1_params)
        if self.fix_stage1:
            return {key: value.detach().clone() for key, value in params.items()}
        return {key: value.clone() for key, value in params.items()}

    def sparse_forward(self, params):
        if self.target_mode == "v437":
            verts, _ = self.sparse_model(**params)
            return verts
        verts, _, _, _ = self.sparse_model.forward_v569(**params)
        return verts

    def _apply_update(self, params, delta, stage1_params):
        if self.fix_stage1:
            body_pose = params["body_pose"].reshape(*params["body_pose"].shape[:2], 21, 3).clone()
            unknown_delta = delta.reshape(*delta.shape[:2], len(self.unknown_body_joint_idx), 3)
            body_pose[:, :, self.unknown_body_joint_idx] = (
                body_pose[:, :, self.unknown_body_joint_idx]
                + unknown_delta * self.update_scale
            )

            fixed_body_pose = stage1_params["body_pose"].reshape(
                *stage1_params["body_pose"].shape[:2], 21, 3
            )
            body_pose[:, :, self.fixed_body_joint_idx] = fixed_body_pose[
                :, :, self.fixed_body_joint_idx
            ].detach()
            return {
                "global_orient": stage1_params["global_orient"].detach(),
                "transl": stage1_params["transl"].detach(),
                "betas": stage1_params["betas"].detach(),
                "body_pose": body_pose.reshape(*body_pose.shape[:2], 63),
            }

        cursor = 0
        global_delta = delta[..., cursor : cursor + 3]
        cursor += 3
        transl_delta = delta[..., cursor : cursor + 3]
        cursor += 3
        betas_delta = delta[..., cursor : cursor + 10]
        cursor += 10
        body_delta = delta[..., cursor : cursor + 63]
        return {
            "global_orient": params["global_orient"] + global_delta * self.update_scale,
            "transl": params["transl"] + transl_delta * self.update_scale,
            "betas": params["betas"] + betas_delta * self.update_scale,
            "body_pose": params["body_pose"] + body_delta * self.update_scale,
        }

    def forward(self, target_vertices, stage1_params, return_intermediate=False):
        if target_vertices.dim() != 4 or target_vertices.shape[-2:] != (self.vertex_count, 3):
            raise ValueError(
                f"target_vertices must be (B, L, {self.vertex_count}, 3), "
                f"got {tuple(target_vertices.shape)}"
            )

        stage1_params = self._canonicalize_params(stage1_params)
        params = self._clone_init_params(stage1_params)
        stage_outputs = []

        for stage_idx, mlp in enumerate(self.mlps):
            pred_vertices = self.sparse_forward(params)
            if self.align and self.align_vertex_idx.numel() >= 3:
                aligned_vertices, rot, trans = rigid_align_points(
                    pred_vertices,
                    target_vertices,
                    align_idx=self.align_vertex_idx,
                )
            else:
                aligned_vertices = pred_vertices
                rot = None
                trans = None

            vertex_error = target_vertices - aligned_vertices
            delta = mlp(vertex_error.reshape(*vertex_error.shape[:2], -1))
            params = self._apply_update(params, delta, stage1_params)

            if return_intermediate:
                stage_outputs.append(
                    {
                        "stage_idx": stage_idx,
                        "pred_vertices": pred_vertices,
                        "aligned_vertices": aligned_vertices,
                        "vertex_error": vertex_error,
                        "delta": delta,
                        "align_rot": rot,
                        "align_trans": trans,
                    }
                )

        pred_vertices = self.sparse_forward(params)
        output = {
            "pred_smpl_params": params,
            "pred_vertices": pred_vertices,
            "fixed_body_joint_idx": self.fixed_body_joint_idx,
            "unknown_body_joint_idx": self.unknown_body_joint_idx,
        }
        output.update(params)
        if return_intermediate:
            output["stage_outputs"] = stage_outputs
        return output
