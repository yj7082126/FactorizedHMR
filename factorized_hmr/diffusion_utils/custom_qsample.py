import torch

from factorized_hmr.diffusion_utils.gaussian_diffusion import _apply_known_values
from factorized_hmr.utils.rotation_conversions import _r6d_to_aa


class StructuredQSamplerInpaint:
    def __init__(
        self,
        endecoder,
        body_pose_dim,
        joint_pos_dim,
        rot_noise_scale=1.0,
        pos_noise_scale=None,
        cam_noise_scale=None,
    ):
        self.endecoder = endecoder
        self.body_pose_dim = body_pose_dim
        self.joint_pos_dim = joint_pos_dim
        self.rot_noise_scale = rot_noise_scale
        self.pos_noise_scale = (
            rot_noise_scale if pos_noise_scale is None else pos_noise_scale
        )
        self.cam_noise_scale = (
            rot_noise_scale if cam_noise_scale is None else cam_noise_scale
        )
        self.feature_type = self._resolve_feature_type(endecoder.encode_type)
        self.torso_joint_idx = getattr(endecoder, "torso_joint_idx", [])

    def _resolve_feature_type(self, encode_type):
        feature_map = {
            "inpainting": "inpainting",
            "inpainting_full": "inpainting_full",
            "inpainting_torso": "inpainting_torso",
        }
        if encode_type not in feature_map:
            raise ValueError(
                f"StructuredQSamplerInpaint does not support encode_type={encode_type!r}"
            )
        return feature_map[encode_type]

    def _select_fk_params(self, inputs, ref_tensor):
        if getattr(self.endecoder, "joint_pos_space", "world") == "camera":
            smpl_params = inputs["smpl_params_c"]
        else:
            smpl_params = inputs.get("smpl_params_w", inputs.get("smpl_params", None))

        if smpl_params is not None:
            fk_params = {
                "betas": smpl_params["betas"].to(ref_tensor),
                "global_orient": smpl_params.get("global_orient", None),
                "transl": smpl_params.get("transl", None),
            }
            if getattr(self.endecoder, "relative_pos", False):
                fk_params["global_orient"] = torch.zeros_like(ref_tensor[..., :3])
                fk_params["transl"] = torch.zeros_like(ref_tensor[..., :3])
            return fk_params

        given = inputs.get("given_params", None)
        if given is None:
            raise KeyError(
                "Structured q-sampling requires either smpl_params_[w/c] or given_params"
            )
        fk_params = {
            "betas": given[..., 9:19].to(ref_tensor),
            "global_orient": _r6d_to_aa(given[..., :6].to(ref_tensor)),
            "transl": given[..., 6:9].to(ref_tensor),
        }
        if getattr(self.endecoder, "relative_pos", False):
            fk_params["global_orient"] = torch.zeros_like(ref_tensor[..., :3])
            fk_params["transl"] = torch.zeros_like(ref_tensor[..., :3])
        return fk_params

    def _build_full_body_pose_r6d(self, rot_t, inputs):
        if self.feature_type != "inpainting_torso":
            return rot_t

        full_body_pose = inputs["target_body_pose"].to(rot_t).clone()
        for local_idx, joint_idx in enumerate(self.torso_joint_idx):
            src_start = local_idx * 6
            dst_start = joint_idx * 6
            full_body_pose[..., dst_start : dst_start + 6] = rot_t[
                ..., src_start : src_start + 6
            ]
        return full_body_pose

    def _compute_pos_from_rot(self, rot_t, inputs):
        if self.joint_pos_dim <= 0:
            return None

        full_body_pose_r6d = self._build_full_body_pose_r6d(rot_t, inputs)
        body_pose_aa = _r6d_to_aa(full_body_pose_r6d.reshape(*full_body_pose_r6d.shape[:2], -1, 6)).flatten(-2)
        fk_params = self._select_fk_params(inputs, full_body_pose_r6d)
        joints = self.endecoder.fk_v2(
            body_pose=body_pose_aa,
            betas=fk_params["betas"],
            global_orient=fk_params["global_orient"],
            transl=fk_params["transl"],
        )[:, :, 1:, :]

        if self.feature_type == "inpainting_torso":
            joints = joints[:, :, self.torso_joint_idx, :]
        return joints.reshape(joints.shape[0], joints.shape[1], -1)

    def __call__(self, x_start, t, inputs, diffusion):
        with torch.no_grad():
            x_start_denorm = self.endecoder.denormalize(x_start, self.feature_type)
            motion_mask = inputs.get("motion_mask", torch.ones_like(x_start_denorm[..., :1]))
            rot_end = min(self.body_pose_dim, x_start_denorm.shape[-1])
            pos_end = min(
                self.body_pose_dim + self.joint_pos_dim,
                x_start_denorm.shape[-1],
            )
            x_t_denorm = x_start_denorm.clone()

            rot_0 = x_start_denorm[..., :rot_end]
            rot_noise = torch.randn_like(rot_0) * self.rot_noise_scale
            rot_t = diffusion.q_sample(rot_0, t, noise=rot_noise, known_mask=motion_mask[..., :rot_end])
            x_t_denorm[..., :rot_end] = rot_t

            if pos_end > rot_end:
                pos_t = self._compute_pos_from_rot(rot_t, inputs)
                x_t_denorm[..., rot_end:pos_end] = pos_t

            if pos_end < x_start_denorm.shape[-1]:
                tail_0 = x_start_denorm[..., pos_end:]
                tail_noise = torch.randn_like(tail_0) * self.cam_noise_scale
                tail_t = diffusion.q_sample(tail_0, t, noise=tail_noise, known_mask=motion_mask[..., pos_end:])
                x_t_denorm[..., pos_end:] = tail_t

            x_t = self.endecoder.normalize(x_t_denorm, self.feature_type)
            return _apply_known_values(x_t, x_start, motion_mask)
