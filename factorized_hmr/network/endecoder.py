# This code is based on git@github.com:zju3dv/GVHMR.git

from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn

import factorized_hmr.utils.matrix as matrix
from factorized_hmr.utils.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_rotation_6d,
    _aa_to_r6d, _r6d_to_aa,
)
from factorized_hmr.utils.torch_transform import (
    angle_axis_to_quaternion,
    get_y_heading_q,
    quat_apply,
    quat_conjugate,
    quat_mul,
    quaternion_to_angle_axis,
)
from factorized_hmr.utils.smplx_utils import build_bodypart_idx_437, make_smplx

from factorized_hmr.utils.geo.augment_noisy_pose import gaussian_augment
from factorized_hmr.utils.geo.hmr_global import (
    get_local_transl_vel,
    get_static_joint_mask,
    rollout_local_transl_vel,
)
from factorized_hmr.utils.inpaint_utils import add_inpaint_fields, add_other_inpaint_fields
from factorized_hmr.utils.geo.hmr_cam import get_a_pred_cam

from . import stats_compose


class EnDecoder(nn.Module):
    def __init__(
        self,
        stats_name="DEFAULT_01",
        encode_type="gvhmr",
        feature_arr=None,
        stats_arr=None,
        noise_pose_k=10,
        clip_std=False,
        torso_joint_idx=[],
        add_known_elements=[],
        joint_pos_dim=0,
        joint_pos_space="world",
        relative_pos=False,
    ):
        super().__init__()
        if encode_type in ["gvhmr", "gvhmr_torso", "gvhmr_torso_local", "humanml3d", 
                           "inpainting", "inpaint_camrot", "inpainting_full", "inpainting_torso",
                           "inpainting_v437", "inpainting_v569"]:
            feature_arr = [encode_type]
            stats_arr = [stats_name]

        # Define feature dimensions as a class attribute
        joint_pos_dim = 0 if joint_pos_dim is None else int(joint_pos_dim)
        torso_joint_idx = list(torso_joint_idx)
        num_torso_joints = len(torso_joint_idx)
        torso_pose_dim = 6 * num_torso_joints
        torso_joint_pos_dim = 3 * num_torso_joints
        self.FEATURE_DIMS = {
            "gvhmr": 151,
            "gvhmr_torso": torso_pose_dim + 25,
            "gvhmr_torso_local": torso_pose_dim + 16,
            "humanml3d": 143,
            "inpainting": 126 + joint_pos_dim,
            "inpaint_camrot": 132,
            "inpainting_full": 126 + joint_pos_dim + (28 if stats_name == "INPAINT_V2_wPredCam" else 25),
            "inpainting_torso": torso_pose_dim + torso_joint_pos_dim + 25,
            "inpainting_v437": 437 * 3,
            "inpainting_v569": 569 * 3,

        }

        # Store stats for each feature type
        self.stats_dict = {}
        for feature, stats_name in zip(feature_arr, stats_arr):
            stats = getattr(stats_compose, stats_name)
            mean = torch.tensor(stats["mean"]).float()
            std = torch.tensor(stats["std"]).float()
            stats_indices = None

            if stats_name == "INPAINT_BODY_POSE_R6D_ALL":
                mean = mean[:126]
                std = std[:126]
                if joint_pos_dim > 0:
                    pos_stats = getattr(stats_compose, "INPAINT_JOINT_POS_ALL")
                    pos_mean = torch.tensor(pos_stats["mean"]).float()[:joint_pos_dim]
                    pos_std = torch.tensor(pos_stats["std"]).float()[:joint_pos_dim]
                    mean = torch.cat([mean, pos_mean], dim=0)
                    std = torch.cat([std, pos_std], dim=0)
            elif feature == "inpainting_torso":
                pose_idx = []
                pos_idx = []
                for joint_idx in torso_joint_idx:
                    pose_idx.extend(range(joint_idx * 6, (joint_idx + 1) * 6))
                    pos_idx.extend(range(126 + joint_idx * 3, 126 + (joint_idx + 1) * 3))
                tail_idx = list(range(189, 214))
                stats_indices = torch.tensor(pose_idx + pos_idx + tail_idx, dtype=torch.long)
            elif feature == "inpainting_full":
                pose_idx = list(range(126))
                pos_idx = list(range(126, 126 + joint_pos_dim))
                tail_end = 217 if stats_name == "INPAINT_V2_wPredCam" else 214
                tail_idx = list(range(189, tail_end))
                stats_indices = torch.tensor(pose_idx + pos_idx + tail_idx, dtype=torch.long)
            elif feature == "gvhmr_torso":
                pose_idx = []
                for joint_idx in torso_joint_idx:
                    pose_idx.extend(range(joint_idx * 6, (joint_idx + 1) * 6))
                tail_idx = list(range(126, 151))
                stats_indices = torch.tensor(pose_idx + tail_idx, dtype=torch.long)
            elif feature == "gvhmr_torso_local":
                pose_idx = []
                for joint_idx in torso_joint_idx:
                    pose_idx.extend(range(joint_idx * 6, (joint_idx + 1) * 6))
                tail_idx = list(range(126, 142))
                stats_indices = torch.tensor(pose_idx + tail_idx, dtype=torch.long)

            if clip_std:
                std = torch.clamp(std, 0.1, 1)

            self.stats_dict[feature] = {"mean": mean, "std": std, "indices": stats_indices}

        # Store feature configuration
        self.feature_arr = feature_arr
        self.stats_arr = stats_arr
        self.clip_std = clip_std

        # option
        self.noise_pose_k = noise_pose_k
        self.encode_type = encode_type
        self.obs_indices_dict = None
        self.torso_joint_idx = torso_joint_idx
        self.num_torso_joints = num_torso_joints
        self.torso_pose_dim = torso_pose_dim
        self.torso_joint_pos_dim = torso_joint_pos_dim
        self.joint_pos_dim = joint_pos_dim
        self.joint_pos_space = joint_pos_space  # "world" or "camera"
        self.relative_pos = relative_pos
        self.add_known_elements = add_known_elements
        self.inpainting_full_has_pred_cam = stats_name == "INPAINT_V2_wPredCam"
        
        # smpl
        self.smplx_model = make_smplx("supermotion_v437coco17")
        parents = self.smplx_model.parents[:22]
        self.register_buffer("parents_tensor", parents, False)
        self.parents = parents.tolist()

    def _get_gvhmr_torso_slices(self):
        pose_end = self.torso_pose_dim
        betas_end = pose_end + 10
        global_orient_end = betas_end + 6
        global_orient_gv_end = global_orient_end + 6
        local_transl_vel_end = global_orient_gv_end + 3
        return {
            "body_pose": slice(0, pose_end),
            "betas": slice(pose_end, betas_end),
            "global_orient": slice(betas_end, global_orient_end),
            "global_orient_gv": slice(global_orient_end, global_orient_gv_end),
            "local_transl_vel": slice(global_orient_gv_end, local_transl_vel_end),
        }

    def _get_gvhmr_torso_local_slices(self):
        pose_end = self.torso_pose_dim
        betas_end = pose_end + 10
        global_orient_end = betas_end + 6
        return {
            "body_pose": slice(0, pose_end),
            "betas": slice(pose_end, betas_end),
            "global_orient": slice(betas_end, global_orient_end),
        }

    def _get_inpaint_torso_slices(self):
        pose_end = self.torso_pose_dim
        joint_pos_end = pose_end + self.torso_joint_pos_dim
        betas_end = joint_pos_end + 10
        global_orient_end = betas_end + 6
        global_orient_gv_end = global_orient_end + 6
        local_transl_vel_end = global_orient_gv_end + 3
        return {
            "body_pose": slice(0, pose_end),
            "joint_pos": slice(pose_end, joint_pos_end),
            "betas": slice(joint_pos_end, betas_end),
            "global_orient": slice(betas_end, global_orient_end),
            "global_orient_gv": slice(global_orient_end, global_orient_gv_end),
            "local_transl_vel": slice(global_orient_gv_end, local_transl_vel_end),
        }

    def _get_inpaint_full_slices(self):
        pose_end = 126
        joint_pos_end = pose_end + self.joint_pos_dim
        betas_end = joint_pos_end + 10
        global_orient_end = betas_end + 6
        global_orient_gv_end = global_orient_end + 6
        local_transl_vel_end = global_orient_gv_end + 3
        slices = {
            "body_pose": slice(0, pose_end),
            "joint_pos": slice(pose_end, joint_pos_end),
            "betas": slice(joint_pos_end, betas_end),
            "global_orient": slice(betas_end, global_orient_end),
            "global_orient_gv": slice(global_orient_end, global_orient_gv_end),
            "local_transl_vel": slice(global_orient_gv_end, local_transl_vel_end),
        }
        if self.inpainting_full_has_pred_cam:
            slices["pred_cam"] = slice(local_transl_vel_end, local_transl_vel_end + 3)
        return slices

    def normalize(self, x, feature_type, indices=[]):
        """Normalize input using stats for specific feature type"""
        stats = self.stats_dict[feature_type]
        indices = indices if len(indices) > 0 else stats.get("indices")
        mean = stats["mean"]
        std = stats["std"]
        if indices is not None:
            mean = mean[indices]
            std = std[indices]
        return (x - mean[..., :x.shape[-1]].to(x)) / std[..., :x.shape[-1]].to(x)

    def denormalize(self, x_norm, feature_type, indices=[]):
        """Denormalize input using stats for specific feature type"""
        stats = self.stats_dict[feature_type]
        indices = indices if len(indices) > 0 else stats.get("indices")
        mean = stats["mean"]
        std = stats["std"]
        if indices is not None:
            mean = mean[indices]
            std = std[indices]
        return x_norm * std[..., :x_norm.shape[-1]].to(x_norm) + mean[..., :x_norm.shape[-1]].to(x_norm)

    def get_noisyobs(self, data, return_type="r6d"):
        """
        Noisy observation contains local pose with noise
        Args:
            data (dict):
                body_pose: (B, L, J*3) or (B, L, J, 3)
        Returns:
            noisy_bosy_pose: (B, L, J, 6) or (B, L, J, 3) or (B, L, 3, 3) depends on return_type
        """
        body_pose = data["body_pose"]  # (B, L, 63)
        B, L, _ = body_pose.shape
        body_pose = body_pose.reshape(B, L, -1, 3)

        # (B, L, J, C)
        return_mapping = {"R": 0, "r6d": 1, "aa": 2}
        return_id = return_mapping[return_type]
        noisy_bosy_pose = gaussian_augment(body_pose, self.noise_pose_k, to_R=True)[
            return_id
        ]
        return noisy_bosy_pose

    def fk_v2(
        self, body_pose, betas, global_orient=None, transl=None, get_intermediate=False, *args, **kwargs
    ):
        """
        Args:
            body_pose: (B, L, 63)
            betas: (B, L, 10)
            global_orient: (B, L, 3)
        Returns:
            joints: (B, L, 22, 3)
        """
        B, L = body_pose.shape[:2]
        if global_orient is None:
            global_orient = torch.zeros((B, L, 3), device=body_pose.device)
        aa = torch.cat([global_orient, body_pose], dim=-1).reshape(B, L, -1, 3)
        rotmat = axis_angle_to_matrix(aa)  # (B, L, 22, 3, 3)

        skeleton = self.smplx_model.get_skeleton(betas)[..., :22, :]  # (B, L, 22, 3)
        local_skeleton = skeleton - skeleton[:, :, self.parents_tensor]
        local_skeleton = torch.cat(
            [skeleton[:, :, :1], local_skeleton[:, :, 1:]], dim=2
        )

        if transl is not None:
            local_skeleton[..., 0, :] += transl  # B, L, 22, 3

        mat = matrix.get_TRS(rotmat, local_skeleton)  # B, L, 22, 4, 4
        fk_mat = matrix.forward_kinematics(mat, self.parents)  # B, L, 22, 4, 4
        joints = matrix.get_position(fk_mat)  # B, L, 22, 3
        if not get_intermediate:
            return joints
        else:
            return joints, mat, fk_mat

    def get_local_pos(self, betas):
        skeleton = self.smplx_model.get_skeleton(betas)[..., :22, :]  # (B, L, 22, 3)
        local_skeleton = skeleton - skeleton[:, :, self.parents_tensor]
        local_skeleton = torch.cat(
            [skeleton[:, :, :1], local_skeleton[:, :, 1:]], dim=2
        )
        return local_skeleton

    def get_static_gt(self, inputs, vel_thr):
        joint_ids = [
            7,
            10,
            8,
            11,
            20,
            21,
        ]  # [L_Ankle, L_foot, R_Ankle, R_foot, L_wrist, R_wrist]
        gt_w_j3d = self.fk_v2(**inputs["smpl_params_w"])  # (B, L, J=22, 3)
        static_gt = get_static_joint_mask(
            gt_w_j3d, vel_thr=vel_thr, repeat_last=True
        )  # (B, L, J)
        static_gt = static_gt[:, :, joint_ids].float()  # (B, L, J')
        return static_gt

    def calc_joint_pos(self, inputs, observed_mask=None):
        if self.joint_pos_space == "camera":
            p = inputs["smpl_params_c"]
        else:
            p = inputs.get("smpl_params_w", inputs.get('smpl_params', None))
        B, L = p['body_pose'].shape[:2]

        fk_params = dict(p)
        if self.relative_pos:
            fk_params["global_orient"] = torch.zeros_like(p["body_pose"][..., :3])
            fk_params["transl"] = torch.zeros_like(p["body_pose"][..., :3])

        gt_j3d = self.fk_v2(**fk_params)  # (B, L, 22, 3)
        target_pos = gt_j3d[:, :, 1:, :].reshape(B, L, -1)        # (B, L, 63)
        if observed_mask is not None:
            obs_mask_3d = observed_mask.repeat_interleave(3, dim=-1).to(target_pos)
            known_pos = target_pos * (1.0 - obs_mask_3d)
        else:
            known_pos = target_pos
        results = {
            "known_body_joints": known_pos,
            "target_body_joints": target_pos,
        }
        return results
                
    def encode(self, inputs, *args, **kwargs):
        """Composite encoder that combines multiple feature types"""
        encoded_features = defaultdict(list)

        for feature in self.feature_arr:
            if feature == "gvhmr":
                encoded = self.encode_gvhmr(inputs, *args, **kwargs)
            elif feature == "gvhmr_torso":
                encoded = self.encode_gvhmr_torso(inputs, *args, **kwargs)
            elif feature == "gvhmr_torso_local":
                encoded = self.encode_gvhmr_torso_local(inputs, *args, **kwargs)
            elif feature == "humanml3d":
                encoded = self.encode_humanml3d(inputs, *args, **kwargs)
            elif feature == "inpainting":
                encoded = self.encode_inpaint(inputs, *args, **kwargs)
            elif feature == "inpaint_camrot":
                encoded = self.encode_inpaint_camrot(inputs, *args, **kwargs)
            elif feature == "inpainting_full":
                encoded = self.encode_inpaintfull(inputs, *args, **kwargs)
            elif feature == "inpainting_torso":
                encoded = self.encode_inpainttorso(inputs, *args, **kwargs)
            elif feature == "inpainting_v437":
                encoded = self.encode_inpaint_v437(inputs, *args, **kwargs)
            elif feature == "inpainting_v569":
                encoded = self.encode_inpaint_v569(inputs, *args, **kwargs)
            # encoded_features.append(encoded)
            for key, value in encoded.items():
                encoded_features[key].append(value)

        # Concatenate all encoded features
        return_batch = {key: torch.cat(values, dim=-1) for key, values in encoded_features.items()}
        return_batch["device"] = return_batch["target_x"].device
        return_batch["B"], return_batch["L"] = return_batch["target_x"].shape[:2]
        return return_batch

    def encode_humanml3d(self, inputs, *args, **kwargs):
        """
        definition: {
                body_pose_r6d,  # (B, L, (J-1)*6) -> 0:126
                betas, # (B, L, 10) -> 126:136
                root_data,  # (B, L, 10) -> 136:143
            }
        """
        self.obs_indices_dict = {
            "body_pose": torch.arange(126),
            "betas": torch.arange(126, 136),
            "root_data": torch.arange(136, 143),
        }
        B, L = inputs["smpl_params_w"]["body_pose"].shape[:2]
        # cam
        smpl_params_w = inputs["smpl_params_w"]
        body_pose = smpl_params_w["body_pose"].reshape(B, L, 21, 3)
        body_pose_r6d = _aa_to_r6d(body_pose).flatten(-2)
        betas = smpl_params_w["betas"]
        global_orient = smpl_params_w["global_orient"]
        trans = smpl_params_w["transl"].clone()

        root_quat = angle_axis_to_quaternion(global_orient)
        heading_quat = get_y_heading_q(root_quat)
        heading_quat_inv = quat_conjugate(heading_quat)
        root_quat_wo_heading = quat_mul(heading_quat_inv, root_quat)
        # root_quat_wo_heading = quaternion_to_cont6d(root_quat_wo_heading)
        root_quat_wo_heading = quaternion_to_angle_axis(root_quat_wo_heading)

        init_heading_quat_inv = heading_quat_inv[:, [0]].repeat(1, L, 1)

        """XZ at origin"""
        root_y = trans[..., [1]]
        root_pos_init = trans[:, [0]]
        root_pose_init_xz = root_pos_init * torch.tensor([1, 0, 1]).to(root_pos_init)
        trans = trans - root_pose_init_xz

        """All initially face Z+"""
        trans = quat_apply(init_heading_quat_inv, trans)
        heading_quat = quat_mul(
            heading_quat, init_heading_quat_inv
        )  # normalize heading coordiante, so the heading is 0 for the first frame
        heading_quat_inv = quat_conjugate(heading_quat)

        """Root Linear Velocity"""
        # (seq_len - 1, 3)
        velocity = trans[:, 1:] - trans[:, :-1]
        velocity = torch.cat([velocity, velocity[:, [-1]]], axis=1)
        #     print(r_rot.shape, velocity.shape)
        velocity = quat_apply(heading_quat_inv, velocity)
        l_velocity = velocity[..., [0, 2]]
        """Root Angular Velocity"""
        # (seq_len - 1, 4)
        r_angles = torch.arctan2(heading_quat[..., 2:3], heading_quat[..., :1]) * 2
        r_velocity = r_angles[:, 1:] - r_angles[:, :-1]
        r_velocity[r_velocity > np.pi] -= 2 * np.pi
        r_velocity[r_velocity < -np.pi] += 2 * np.pi
        r_velocity = torch.cat([r_velocity, r_velocity[:, [-1]]], axis=1)

        root_data = torch.cat(
            [r_velocity, l_velocity, root_y, root_quat_wo_heading], axis=-1
        )
        # 126 + 10 + 7 = 143d
        x = torch.cat([body_pose_r6d, betas, root_data], dim=-1)
        target_x = self.normalize(x, "humanml3d")
        return {"target_x" : target_x}

    def encode_gvhmr(self, inputs, mode="regression", *args, **kwargs):
        """
        definition: {
                body_pose_r6d,  # (B, L, (J-1)*6) -> 0:126
                betas, # (B, L, 10) -> 126:136
                global_orient_r6d,  # (B, L, 6) -> 136:142  incam
                global_orient_gv_r6d: # (B, L, 6) -> 142:148  gv
                local_transl_vel,  # (B, L, 3) -> 148:151, smpl-coord
            }
        """
        self.obs_indices_dict = {
            "body_pose": torch.arange(126),
            "betas": torch.arange(126, 136),
            "global_orient": torch.arange(136, 142),
            "global_orient_gv": torch.arange(142, 148),
            "local_transl_vel": torch.arange(148, 151),
        }

        B, L = inputs["K_fullimg"].shape[:2]
        # cam
        smpl_params_c = inputs["smpl_params_c"]
        body_pose = smpl_params_c["body_pose"].reshape(B, L, 21, 3)
        body_pose_r6d = _aa_to_r6d(body_pose).flatten(-2)
        
        betas = smpl_params_c["betas"]
        global_orient_R = axis_angle_to_matrix(smpl_params_c["global_orient"])
        global_orient_r6d = matrix_to_rotation_6d(global_orient_R)

        # global
        R_c2gv = inputs["R_c2gv"]  # (B, L, 3, 3)
        global_orient_gv_r6d = matrix_to_rotation_6d(R_c2gv @ global_orient_R)

        # local_transl_vel
        smpl_params_w = inputs["smpl_params_w"]
        local_transl_vel = get_local_transl_vel(
            smpl_params_w["transl"], smpl_params_w["global_orient"]
        )
        if False:  # debug
            transl_recover = rollout_local_transl_vel(
                local_transl_vel,
                smpl_params_w["global_orient"],
                smpl_params_w["transl"][:, [0]],
            )
            print((transl_recover - smpl_params_w["transl"]).abs().max())

        # returns
        x = torch.cat(
            [
                body_pose_r6d,
                betas,
                global_orient_r6d,
                global_orient_gv_r6d,
                local_transl_vel,
            ],
            dim=-1,
        )
        target_x = self.normalize(x, "gvhmr")
        
        if mode == "diffusion":
            target_x[inputs["mask"]["2d_only"]] = inputs["regression_outputs"][
                "model_output"
            ]["pred_x_start"][inputs["mask"]["2d_only"]]
        else:
            target_x[inputs["mask"]["2d_only"]] = 0
        valid_mask = inputs["mask"]["valid"]
        target_x_mask = torch.ones_like(target_x).bool()
        target_x_mask[inputs["mask"]["2d_only"]] = False
        target_x_mask[inputs["mask"]["spv_incam_only"], :, 142:] = False
        target_x_mask = target_x_mask & valid_mask[:, :, None]
        
        return {"target_x" : target_x, "target_x_mask": target_x_mask}

    def encode_gvhmr_torso(self, inputs, mode="regression", *args, **kwargs):
        slices = self._get_gvhmr_torso_slices()
        self.obs_indices_dict = {
            "body_pose": torch.arange(slices["body_pose"].start, slices["body_pose"].stop),
            "betas": torch.arange(slices["betas"].start, slices["betas"].stop),
            "global_orient": torch.arange(slices["global_orient"].start, slices["global_orient"].stop),
            "global_orient_gv": torch.arange(slices["global_orient_gv"].start, slices["global_orient_gv"].stop),
            "local_transl_vel": torch.arange(slices["local_transl_vel"].start, slices["local_transl_vel"].stop),
        }

        B, L = inputs["K_fullimg"].shape[:2]
        torso_joint_idx = self.torso_joint_idx

        smpl_params_c = inputs["smpl_params_c"]
        body_pose = smpl_params_c["body_pose"].reshape(B, L, 21, 3)
        body_pose_r6d = _aa_to_r6d(body_pose)
        body_pose_r6d = body_pose_r6d[:, :, torso_joint_idx].flatten(-2)

        betas = smpl_params_c["betas"]
        global_orient_R = axis_angle_to_matrix(smpl_params_c["global_orient"])
        global_orient_r6d = matrix_to_rotation_6d(global_orient_R)

        R_c2gv = inputs["R_c2gv"]
        global_orient_gv_r6d = matrix_to_rotation_6d(R_c2gv @ global_orient_R)

        smpl_params_w = inputs["smpl_params_w"]
        local_transl_vel = get_local_transl_vel(
            smpl_params_w["transl"], smpl_params_w["global_orient"]
        )

        x = torch.cat(
            [
                body_pose_r6d,
                betas,
                global_orient_r6d,
                global_orient_gv_r6d,
                local_transl_vel,
            ],
            dim=-1,
        )
        target_x = self.normalize(x, "gvhmr_torso")

        if mode == "diffusion":
            target_x[inputs["mask"]["2d_only"]] = inputs["regression_outputs"][
                "model_output"
            ]["pred_x_start"][inputs["mask"]["2d_only"]]
        else:
            target_x[inputs["mask"]["2d_only"]] = 0
        valid_mask = inputs["mask"]["valid"]
        target_x_mask = torch.ones_like(target_x).bool()
        target_x_mask[inputs["mask"]["2d_only"]] = False
        target_x_mask[inputs["mask"]["spv_incam_only"], :, slices["global_orient_gv"].start:] = False
        target_x_mask = target_x_mask & valid_mask[:, :, None]

        return {"target_x": target_x, "target_x_mask": target_x_mask}

    def encode_gvhmr_torso_local(self, inputs, mode="regression", *args, **kwargs):
        slices = self._get_gvhmr_torso_local_slices()
        self.obs_indices_dict = {
            "body_pose": torch.arange(slices["body_pose"].start, slices["body_pose"].stop),
            "betas": torch.arange(slices["betas"].start, slices["betas"].stop),
            "global_orient": torch.arange(slices["global_orient"].start, slices["global_orient"].stop),
        }

        B, L = inputs["K_fullimg"].shape[:2]
        torso_joint_idx = self.torso_joint_idx

        smpl_params_c = inputs["smpl_params_c"]
        body_pose = smpl_params_c["body_pose"].reshape(B, L, 21, 3)
        body_pose_r6d = _aa_to_r6d(body_pose)
        body_pose_r6d = body_pose_r6d[:, :, torso_joint_idx].flatten(-2)

        betas = smpl_params_c["betas"]
        global_orient_R = axis_angle_to_matrix(smpl_params_c["global_orient"])
        global_orient_r6d = matrix_to_rotation_6d(global_orient_R)

        x = torch.cat(
            [
                body_pose_r6d,
                betas,
                global_orient_r6d,
            ],
            dim=-1,
        )
        target_x = self.normalize(x, "gvhmr_torso_local")

        if mode == "diffusion":
            target_x[inputs["mask"]["2d_only"]] = inputs["regression_outputs"][
                "model_output"
            ]["pred_x_start"][inputs["mask"]["2d_only"]]
        else:
            target_x[inputs["mask"]["2d_only"]] = 0
        valid_mask = inputs["mask"]["valid"]
        target_x_mask = torch.ones_like(target_x).bool()
        target_x_mask[inputs["mask"]["2d_only"]] = False
        target_x_mask = target_x_mask & valid_mask[:, :, None]

        return {"target_x": target_x, "target_x_mask": target_x_mask}

    def encode_inpaint(self, inputs, for_eval=False, use_target=False, *args, **kwargs):
        """Build the diffusion target for FlowBodyCompleter.

        Base (joint_pos_dim == 0): returns (B, L, 126) body_pose_r6d, optionally z-scored.
        Over-parameterized (joint_pos_dim > 0): appends FK-computed GT joint positions
        → (B, L, 126 + joint_pos_dim).  Positions are computed from raw (pre-normalization)
        rotations so the two slices live in different spaces, matching the training setup.

        Args:
            target_body_pose_r6d: (B, L, 126)  raw 6D rotations
            given_params:         (B, L, 19)   global_orient_r6d(6) | transl(3) | betas(10)
            joint_pos_dim:        int           63 for over-parameterized, 0 for rotation-only
            observed_only:        bool          if True, return torso-only conditioning
        Returns:
            target: (B, L, 126) or (B, L, 126 + joint_pos_dim)
        """
        
        B, L = inputs["K_fullimg"].shape[:2]
        length = inputs["length"]
        torso_joint_idx = self.torso_joint_idx
        
        inpaint_data = {}
        inpaint_fields = add_inpaint_fields(
            smpl_params=inputs["smpl_params_w"],   # world-space GT
            length=length, max_len=L, torso_joint_idx=torso_joint_idx,
        )
        inpaint_data.update(inpaint_fields)
        inpaint_fields_c = add_inpaint_fields(
            smpl_params=inputs["smpl_params_c"],   # cam-space GT
            length=length, max_len=L, torso_joint_idx=torso_joint_idx,
        )
        inpaint_data.update({'given_cam_params': inpaint_fields_c['given_params']})
        
        target_x = inpaint_data["known_body_pose"] if not use_target else inpaint_data["target_body_pose"]
        target_x_mask = inpaint_data["observed_mask"].repeat_interleave(6, dim=-1)  
        if self.joint_pos_dim > 0:
            joint_positions = self.calc_joint_pos(inputs, observed_mask=inpaint_data["observed_mask"])
            inpaint_data.update(joint_positions)
            target_pos = inpaint_data['known_body_joints'] if not use_target else inpaint_data['target_body_joints'] 
            target_x = torch.cat([target_x, target_pos], dim=-1)
            obs_mask_3d = inpaint_data["observed_mask"].repeat_interleave(3, dim=-1)
            target_x_mask = torch.cat([target_x_mask, obs_mask_3d], dim=-1)
            
        target_x = self.normalize(target_x, "inpainting")
        
        inpaint_data['target_x'] = target_x
        inpaint_data['target_x_mask'] = target_x_mask
        return inpaint_data

    def encode_inpaint_camrot(self, inputs, for_eval=False, use_target=False, *args, **kwargs):
        B, L = inputs["K_fullimg"].shape[:2]
        length = inputs["length"]
        torso_joint_idx = self.torso_joint_idx

        inpaint_data = {}
        inpaint_fields = add_inpaint_fields(
            smpl_params=inputs["smpl_params_w"],
            length=length, max_len=L, torso_joint_idx=torso_joint_idx,
        )
        inpaint_data.update(inpaint_fields)

        target_x = inpaint_data["known_body_pose"] if not use_target else inpaint_data["target_body_pose"]
        target_x_mask = inpaint_data["observed_mask"].repeat_interleave(6, dim=-1)

        global_orient_c_r6d = matrix_to_rotation_6d(
            axis_angle_to_matrix(inputs["smpl_params_c"]["global_orient"])
        )
        target_x = torch.cat([target_x, global_orient_c_r6d], dim=-1)
        target_x_mask = torch.cat(
            [target_x_mask, torch.ones_like(global_orient_c_r6d).bool()],
            dim=-1,
        )

        target_x = self.normalize(target_x, "inpaint_camrot")

        inpaint_data["target_x"] = target_x
        inpaint_data["target_x_mask"] = target_x_mask
        return inpaint_data

    def encode_inpaintfull(self, inputs, for_eval=False, use_target=False, *args, **kwargs):
        B, L = inputs["K_fullimg"].shape[:2]
        length = inputs["length"]
        torso_joint_idx = self.torso_joint_idx
        
        inpaint_data = {}
        inpaint_fields = add_inpaint_fields(
            smpl_params=inputs["smpl_params_w"],   # world-space GT
            length=length, max_len=L, torso_joint_idx=torso_joint_idx,
        )
        target_x = inpaint_fields["known_body_pose"] if not use_target else inpaint_fields["target_body_pose"]
        target_x_mask = inpaint_fields["observed_mask"].repeat_interleave(6, dim=-1)  
        inpaint_data.update(inpaint_fields)

        if self.joint_pos_dim > 0:
            joint_positions = self.calc_joint_pos(inputs, observed_mask=inpaint_data["observed_mask"])
            target_pos = joint_positions['known_body_joints'] if not use_target else joint_positions['target_body_joints']
            obs_mask_3d = inpaint_fields["observed_mask"].repeat_interleave(3, dim=-1)
            target_x = torch.cat([target_x, target_pos], dim=-1)
            target_x_mask = torch.cat([target_x_mask, obs_mask_3d], dim=-1)
            inpaint_data.update(joint_positions)
        
        # if "offset" not in inputs and for_eval:
        #     # during eval, we may not have access to the offset in inputs, but we can compute it from the skeleton
        #     smpl_params_w = inputs["smpl_params_w"]
        #     betas = smpl_params_w["betas"]
        #     skeleton = self.smplx_model.get_skeleton(betas)[:, :, 0]  # (B, L, 3)
        #     inputs['offset'] = skeleton
            
        # Append the final 25 dims of inpainting_full:
        #   target_x[..., 189:214]      = [betas(10), global_orient_c(6), global_orient_gv(6), local_transl_vel(3)]
        #   target_x_mask[..., 189:214] = 1 for model-predicted/supervised entries, 0 for given/overwritten entries.
        add_vals, add_vals_mask = add_other_inpaint_fields(
            inputs, known_elements=self.add_known_elements, for_eval=for_eval
        )
        target_x = torch.cat([target_x, add_vals], dim=-1,)
        target_x_mask = torch.cat([target_x_mask, add_vals_mask], dim=-1)

        if self.inpainting_full_has_pred_cam:
            pred_cam = get_a_pred_cam(
                inputs["smpl_params_c"]["transl"], inputs["bbx_xys"], inputs["K_fullimg"]
            )
            valid_pred_cam = torch.isfinite(pred_cam).all(dim=-1, keepdim=True)
            pred_cam = torch.nan_to_num(pred_cam, nan=0.0, posinf=0.0, neginf=0.0)
            # print(pred_cam)
            target_x = torch.cat([target_x, pred_cam], dim=-1)
            target_x_mask = torch.cat(
                [target_x_mask, valid_pred_cam.expand_as(pred_cam)], dim=-1
            )
        
        target_x = self.normalize(target_x, "inpainting_full")
        
        inpaint_data['target_x'] = target_x
        inpaint_data['target_x_mask'] = target_x_mask
        return inpaint_data

    def encode_inpainttorso(self, inputs, for_eval=False, use_target=False, *args, **kwargs):
        B, L = inputs["K_fullimg"].shape[:2]
        length = inputs["length"]
        torso_joint_idx = self.torso_joint_idx

        inpaint_data = {}
        inpaint_fields = add_inpaint_fields(
            smpl_params=inputs["smpl_params_w"],
            length=length, max_len=L, torso_joint_idx=torso_joint_idx,
        )
        target_x = inpaint_fields["known_body_pose"] if not use_target else inpaint_fields["target_body_pose"]
        target_x_mask = inpaint_fields["observed_mask"].repeat_interleave(6, dim=-1)
        inpaint_data.update(inpaint_fields)

        joint_positions = self.calc_joint_pos(inputs, observed_mask=inpaint_data["observed_mask"])
        target_pos = joint_positions["known_body_joints"] if not use_target else joint_positions["target_body_joints"]
        obs_mask_3d = inpaint_fields["observed_mask"].repeat_interleave(3, dim=-1)
        target_x = torch.cat([target_x, target_pos], dim=-1)
        target_x_mask = torch.cat([target_x_mask, obs_mask_3d], dim=-1)
        inpaint_data.update(joint_positions)

        add_vals, add_vals_mask = add_other_inpaint_fields(
            inputs, known_elements=self.add_known_elements, for_eval=for_eval
        )
        target_x = torch.cat([target_x, add_vals], dim=-1)
        target_x_mask = torch.cat([target_x_mask, add_vals_mask], dim=-1)

        torso_pose_idx = []
        torso_pos_idx = []
        for joint_idx in torso_joint_idx:
            torso_pose_idx.extend(range(joint_idx * 6, (joint_idx + 1) * 6))
            torso_pos_idx.extend(range(126 + joint_idx * 3, 126 + (joint_idx + 1) * 3))
        target_idx = torso_pose_idx + torso_pos_idx + list(range(189, 214))
        target_x = target_x[..., target_idx]
        target_x_mask = torch.ones_like(target_x, dtype=torch.bool)

        target_x = self.normalize(target_x, "inpainting_torso")

        inpaint_data["target_x"] = target_x
        inpaint_data["target_x_mask"] = target_x_mask
        return inpaint_data

    def encode_inpaint_v437(self, inputs, *args, **kwargs):
        """Encode camera-space SMPL-X lite V437 vertices as a flat target.

        The target is produced directly from the original batch's camera-space
        SMPL-X parameters and normalized with the `inpainting_v437` statistics.
        """
        smpl_params_c = inputs["smpl_params_c"]
        B, L = smpl_params_c["body_pose"].shape[:2]

        with torch.cuda.amp.autocast(enabled=False):
            verts437, joints17 = self.smplx_model(**smpl_params_c)

        v437_root = joints17[:, :, [11, 12], :].mean(dim=-2, keepdim=True)
        target_verts437 = (verts437 - v437_root).reshape(B, L, -1)
        target_x = self.normalize(target_verts437, "inpainting_v437")
        target_x_mask = torch.ones(B, L, 437, 3, dtype=torch.bool, device=target_x.device)
        if len(self.torso_joint_idx) > 0:
            torso_idx_437 = build_bodypart_idx_437(self.torso_joint_idx).to(target_x.device)
            target_x_mask[:, :, torso_idx_437] = False
        target_x_mask = target_x_mask.reshape(B, L, -1)
        known_x = target_x * (~target_x_mask).to(target_x)

        return {
            "target_x": target_x,
            "target_x_mask": target_x_mask,
            "known_x": known_x,
            "target_verts437": target_verts437,
            "target_cr_verts437": target_verts437,
            "known_cr_verts437": target_verts437 * (~target_x_mask).to(target_verts437),
            "v437_root": v437_root.squeeze(-2),
        }

    def encode_inpaint_v569(self, inputs, *args, **kwargs):
        """Encode COCO17-support vertices plus V437 vertices as a flat target.

        The target layout is fixed as:
            [support_132, verts_437]

        The first 132 vertices are the sparse SMPL-X vertices required by the
        existing COCO17 regressor in `SmplxLiteV437Coco17`; the remaining 437
        vertices are the original V437 set. All vertices are root-relative. The
        hard torso anchors are still applied only to the V437 portion.
        """
        smpl_params_c = inputs["smpl_params_c"]
        B, L = smpl_params_c["body_pose"].shape[:2]

        with torch.cuda.amp.autocast(enabled=False):
            verts569, support132, verts437, joints17 = self.smplx_model.forward_v569(
                **smpl_params_c
            )

        v569_root = joints17[:, :, [11, 12], :].mean(dim=-2, keepdim=True)
        support132_cr = support132 - v569_root
        verts437_cr = verts437 - v569_root
        joints17_cr = joints17 - v569_root
        target_verts569 = (verts569 - v569_root).reshape(B, L, -1)
        target_x = self.normalize(target_verts569, "inpainting_v569")

        target_x_mask = torch.ones(B, L, 569, 3, dtype=torch.bool, device=target_x.device)
        if len(self.torso_joint_idx) > 0:
            torso_idx_437 = build_bodypart_idx_437(self.torso_joint_idx).to(target_x.device)
            target_x_mask[:, :, 132 + torso_idx_437] = False
        target_x_mask = target_x_mask.reshape(B, L, -1)
        known_x = target_x * (~target_x_mask).to(target_x)

        return {
            "target_x": target_x,
            "target_x_mask": target_x_mask,
            "known_x": known_x,
            "target_verts569": target_verts569,
            "target_cr_verts569": target_verts569,
            "known_cr_verts569": target_verts569 * (~target_x_mask).to(target_verts569),
            "target_cr_support132": support132_cr,
            "target_verts437": verts437_cr.reshape(B, L, -1),
            "target_cr_verts437": verts437_cr.reshape(B, L, -1),
            "target_c_joints17": joints17,
            "target_cr_joints17": joints17_cr,
            "v437_root": v569_root.squeeze(-2),
            "v569_root": v569_root.squeeze(-2),
        }

    def encode_translw(self, inputs):
        """
        definition: {
                body_pose_r6d,  # (B, L, (J-1)*6) -> 0:126
                betas, # (B, L, 10) -> 126:136
                global_orient_r6d,  # (B, L, 6) -> 136:142  incam
                global_orient_gv_r6d: # (B, L, 6) -> 142:148  gv
                local_transl_vel,  # (B, L, 3) -> 148:151, smpl-coord
            }
        """
        # local_transl_vel
        smpl_params_w = inputs["smpl_params_w"]
        local_transl_vel = get_local_transl_vel(
            smpl_params_w["transl"], smpl_params_w["global_orient"]
        )

        # returns
        x = local_transl_vel
        x_norm = (x - self.stats_dict["gvhmr"]["mean"][-3:]) / self.stats_dict["gvhmr"][
            "std"
        ][-3:]
        return x_norm

    def decode(self, x_norm, inputs={}):
        """Composite decoder that handles multiple feature types"""
        current_idx = 0
        decoded_outputs = {}

        for feature in self.feature_arr:
            feature_size = self.FEATURE_DIMS[feature]
            feature_norm = x_norm[..., current_idx : current_idx + feature_size]

            if feature == "gvhmr":
                decoded = self.decode_gvhmr(feature_norm)
            elif feature == "gvhmr_torso":
                decoded = self.decode_gvhmr_torso(feature_norm, inputs)
            elif feature == "gvhmr_torso_local":
                decoded = self.decode_gvhmr_torso_local(feature_norm, inputs)
            elif feature == "humanml3d":
                decoded = self.decode_humanml3d(feature_norm)
            elif feature == "inpainting":
                decoded = self.decode_inpaint(feature_norm, inputs)
            elif feature == "inpaint_camrot":
                decoded = self.decode_inpaint_camrot(feature_norm, inputs)
            elif feature == "inpainting_full":
                decoded = self.decode_inpaintfull(feature_norm, inputs)
            elif feature == "inpainting_torso":
                decoded = self.decode_inpainttorso(feature_norm, inputs)
            elif feature == "inpainting_v437":
                decoded = self.decode_inpaint_v437(feature_norm, inputs)
            elif feature == "inpainting_v569":
                decoded = self.decode_inpaint_v569(feature_norm, inputs)
                
            decoded_outputs.update(decoded)
            current_idx += feature_size

        return decoded_outputs

    def decode_humanml3d(self, x_norm):
        """x_norm: (B, L, C)"""
        B, L, C = x_norm.shape
        x = self.denormalize(x_norm, "humanml3d")

        body_pose_r6d = x[:, :, :126]
        betas = x[:, :, 126:136]
        root_data = x[:, :, 136:143]

        body_pose = _r6d_to_aa(body_pose_r6d.reshape(B, L, -1, 6)).flatten(-2)
        offset = self.smplx_model.get_skeleton(betas)[:, :, 0]

        rot_vel = root_data[..., 0]
        r_rot_ang = torch.zeros_like(rot_vel).to(root_data.device)
        """Get Y-axis rotation from rotation velocity"""
        r_rot_ang[..., 1:] = rot_vel[..., :-1]
        r_rot_ang = torch.cumsum(r_rot_ang, dim=-1)
        r_rot_quat = torch.zeros(root_data.shape[:-1] + (4,)).to(root_data)
        r_rot_quat[..., 0] = torch.cos(r_rot_ang / 2)
        r_rot_quat[..., 2] = torch.sin(r_rot_ang / 2)

        r_pos = torch.zeros(root_data.shape[:-1] + (3,)).to(root_data)
        r_pos[..., 1:, [0, 2]] = root_data[..., :-1, 1:3]
        """Add Y-axis rotation to root position"""
        r_pos = quat_apply(r_rot_quat, r_pos)
        r_pos = torch.cumsum(r_pos, dim=-2)
        r_pos[..., 1] = root_data[..., 3]
        # return r_rot_quat, r_pos, r_rot_ang
        # root_rot_wo_heading = rotation_6d_to_matrix(root_data[..., 4:])
        # root_rot_wo_heading = cont6d_to_matrix(root_data[..., 4:])
        # root_rot = quaternion_to_matrix(r_rot_quat) @ root_rot_wo_heading
        # global_orient_w = matrix_to_axis_angle(root_rot)
        global_orient_w = quaternion_to_angle_axis(
            quat_mul(r_rot_quat, angle_axis_to_quaternion(root_data[..., 4:]))
        )

        output = {
            "body_pose": body_pose,
            "betas": betas,
            "global_orient_w": global_orient_w,
            "transl_w": r_pos,
            "offset": offset,
        }

        return output

    def decode_gvhmr(self, x_norm):
        """x_norm: (B, L, C)"""
        B, L, C = x_norm.shape
        x = self.denormalize(x_norm, "gvhmr")

        body_pose_r6d = x[:, :, :126]
        betas = x[:, :, 126:136]
        global_orient_r6d = x[:, :, 136:142]
        global_orient_gv_r6d = x[:, :, 142:148]
        local_transl_vel = x[:, :, 148:151]

        body_pose = _r6d_to_aa(body_pose_r6d.reshape(B, L, -1, 6)).flatten(-2)
        global_orient_c = _r6d_to_aa(global_orient_r6d)
        global_orient_gv = _r6d_to_aa(global_orient_gv_r6d)

        offset = self.smplx_model.get_skeleton(betas)[:, :, 0]
        output = {
            "body_pose": body_pose,
            "betas": betas,
            "global_orient": global_orient_c,
            "global_orient_gv": global_orient_gv,
            "local_transl_vel": local_transl_vel,
            "offset": offset,
        }

        return output

    def decode_gvhmr_torso(self, x_norm, inputs={}):
        B, L, C = x_norm.shape
        x = self.denormalize(x_norm, "gvhmr_torso")
        slices = self._get_gvhmr_torso_slices()

        body_pose_r6d = x[:, :, slices["body_pose"]]
        betas = x[:, :, slices["betas"]]
        global_orient_r6d = x[:, :, slices["global_orient"]]
        global_orient_gv_r6d = x[:, :, slices["global_orient_gv"]]
        local_transl_vel = x[:, :, slices["local_transl_vel"]]

        body_pose = _r6d_to_aa(body_pose_r6d.reshape(B, L, -1, 6)).reshape(B, L, -1)
        global_orient_c = _r6d_to_aa(global_orient_r6d)
        global_orient_gv = _r6d_to_aa(global_orient_gv_r6d)

        torso_joint_idx = self.torso_joint_idx
        body_pose_full = torch.zeros(B, L, 63, device=body_pose.device, dtype=body_pose.dtype)
        for i, joint_idx in enumerate(torso_joint_idx):
            body_pose_full[:, :, joint_idx * 3:(joint_idx + 1) * 3] = body_pose[:, :, i * 3:(i + 1) * 3]

        offset = self.smplx_model.get_skeleton(betas)[:, :, 0]
        output = {
            "body_pose": body_pose_full,
            "betas": betas,
            "global_orient": global_orient_c,
            "global_orient_gv": global_orient_gv,
            "local_transl_vel": local_transl_vel,
            "offset": offset,
        }

        return output

    def decode_gvhmr_torso_local(self, x_norm, inputs={}):
        B, L, C = x_norm.shape
        x = self.denormalize(x_norm, "gvhmr_torso_local")
        slices = self._get_gvhmr_torso_local_slices()

        body_pose_r6d = x[:, :, slices["body_pose"]]
        betas = x[:, :, slices["betas"]]
        global_orient_r6d = x[:, :, slices["global_orient"]]

        body_pose = _r6d_to_aa(body_pose_r6d.reshape(B, L, -1, 6)).reshape(B, L, -1)
        global_orient_c = _r6d_to_aa(global_orient_r6d)

        torso_joint_idx = self.torso_joint_idx
        body_pose_full = torch.zeros(B, L, 63, device=body_pose.device, dtype=body_pose.dtype)
        for i, joint_idx in enumerate(torso_joint_idx):
            body_pose_full[:, :, joint_idx * 3:(joint_idx + 1) * 3] = body_pose[:, :, i * 3:(i + 1) * 3]

        offset = self.smplx_model.get_skeleton(betas)[:, :, 0]
        output = {
            "body_pose": body_pose_full,
            "betas": betas,
            "global_orient": global_orient_c,
            "offset": offset,
        }

        return output

    def decode_inpaint(self, x_norm, inputs):
        """Decode FlowBodyCompleter diffusion output into SMPL body pose + global params.

        Pairs with encode_inpaint: reverses normalization, merges predicted limb rotations
        with known (torso) rotations, and when present also merges the appended
        torso joint-position slice. Returns a flat dict mirroring decode_gvhmr.
        global_orient / transl / betas come directly from inputs["given_params"].

        Args:
            pred_x:           (B, L, 126+)  raw denoiser output
            inputs:           dict with:
                                known_body_pose  (B, L, 126+) torso joints in 6D and,
                                                 when enabled, torso joint positions
                                observed_mask    (B, L, 21)  1 = predict/supervise, 0 = given/overwrite
                                given_params     (B, L, 19)  global_orient_r6d(6)|transl(3)|betas(10)

        Returns:
            dict with:
                body_pose      (B, L, 63)   merged axis-angle body pose (unknown=pred, known=given)
                joint_pos      (B, L, 21, 3) merged joint positions if the position slice is enabled
                betas          (B, L, 10)   shape params from given_params
                global_orient  (B, L, 3)    world-space root orient (axis-angle) from given_params
                transl         (B, L, 3)    world-space root translation from given_params
        """
        B, L, C = x_norm.shape
        
        pred_x = self.denormalize(x_norm, "inpainting")
        pred_r6d = pred_x[:, :, :126]
        
        if "known_body_pose" in inputs:
            known_r6d = inputs["known_body_pose"]
            obs_mask_6d = inputs["observed_mask"].repeat_interleave(6, dim=-1).to(pred_r6d)
            merged_r6d = pred_r6d * obs_mask_6d + known_r6d * (1.0 - obs_mask_6d)
        else:
            merged_r6d = pred_r6d
        output = { "body_pose": _r6d_to_aa(merged_r6d.reshape(B, L, 21, 6)).reshape(B, L, 63), }

        if self.joint_pos_dim > 0:
            pred_pos = pred_x[:, :, 126:126+self.joint_pos_dim]
            if "known_body_joints" in inputs:
                known_pos = inputs["known_body_joints"]
                obs_mask_3d = inputs["observed_mask"].repeat_interleave(3, dim=-1).to(pred_pos)
                merged_pos = pred_pos * obs_mask_3d + known_pos * (1.0 - obs_mask_3d)
            else:
                merged_pos = pred_pos
            output["joint_pos"] = merged_pos.reshape(B, L, -1, 3)

        if "given_params" in inputs:
            given = inputs["given_params"]
            global_orient = _r6d_to_aa(given[..., :6])
            transl = given[..., 6:9]
            betas = given[..., 9:19]

            output.update({
                "betas": betas,
                "global_orient": global_orient,
                "transl": transl,
            })
        return output

    def decode_inpaint_camrot(self, x_norm, inputs):
        B, L, C = x_norm.shape

        pred_x = self.denormalize(x_norm, "inpaint_camrot")
        pred_r6d = pred_x[:, :, :126]
        pred_global_orient_r6d = pred_x[:, :, 126:132]

        if "known_body_pose" in inputs:
            known_r6d = inputs["known_body_pose"]
            obs_mask_6d = inputs["observed_mask"].repeat_interleave(6, dim=-1).to(pred_r6d)
            merged_r6d = pred_r6d * obs_mask_6d + known_r6d * (1.0 - obs_mask_6d)
        else:
            merged_r6d = pred_r6d

        output = {
            "body_pose": _r6d_to_aa(merged_r6d.reshape(B, L, 21, 6)).reshape(B, L, 63),
            "global_orient": _r6d_to_aa(pred_global_orient_r6d),
        }

        if "given_cam_params" in inputs:
            output["betas"] = inputs["given_cam_params"][..., 9:19]
        elif "smpl_params_c" in inputs:
            output["betas"] = inputs["smpl_params_c"]["betas"]

        return output

    def decode_inpaintfull(self, x_norm, inputs):
        B, L, C = x_norm.shape
        
        target_x = inputs['target_x']
        target_x_mask = inputs['target_x_mask']
        # Merge model output with the encoded known values in normalized space first.
        # This keeps the decode path consistent with target_x_mask semantics:
        #   1 -> use model prediction
        #   0 -> copy the given value from target_x
        target_x_mask = target_x_mask.to(dtype=x_norm.dtype, device=x_norm.device)
        pred_x = x_norm * target_x_mask + target_x * (1.0 - target_x_mask)
        
        pred_x = self.denormalize(pred_x, "inpainting_full")

        slices = self._get_inpaint_full_slices()
        pred_r6d = pred_x[:, :, slices["body_pose"]]
        joint_pos = pred_x[:, :, slices["joint_pos"]]
        betas = pred_x[:, :, slices["betas"]]
        global_orient_r6d = pred_x[:, :, slices["global_orient"]]
        global_orient_gv_r6d = pred_x[:, :, slices["global_orient_gv"]]
        local_transl_vel = pred_x[:, :, slices["local_transl_vel"]]
        pred_cam = pred_x[:, :, slices["pred_cam"]] if self.inpainting_full_has_pred_cam else None
        if pred_cam is not None:
            pred_cam = pred_cam.clone()
            torch.clamp_min_(pred_cam[..., 0], 0.25)
        body_pose = _r6d_to_aa(pred_r6d.reshape(B, L, 21, 6)).reshape(B, L, 63)
        global_orient_c = _r6d_to_aa(global_orient_r6d)
        global_orient_gv = _r6d_to_aa(global_orient_gv_r6d)

        offset = self.smplx_model.get_skeleton(betas)[:, :, 0]
        output = {
            "body_pose": body_pose,
            "betas": betas,
            "global_orient": global_orient_c,
            "global_orient_gv": global_orient_gv,
            "local_transl_vel": local_transl_vel,
            "offset": offset,
        }
        if self.joint_pos_dim > 0:
            output["joint_pos"] = joint_pos.reshape(B, L, -1, 3)
        if pred_cam is not None:
            output["pred_cam"] = pred_cam

        return output

    def decode_inpainttorso(self, x_norm, inputs):
        B, L, C = x_norm.shape

        # target_x = inputs["target_x"]
        # target_x_mask = inputs["target_x_mask"]
        # pred_x = x_norm * target_x_mask + target_x * (1 - target_x_mask)

        pred_x = self.denormalize(x_norm, "inpainting_torso")
        slices = self._get_inpaint_torso_slices()

        pred_r6d = pred_x[:, :, slices["body_pose"]]
        joint_pos = pred_x[:, :, slices["joint_pos"]]
        betas = pred_x[:, :, slices["betas"]]
        global_orient_r6d = pred_x[:, :, slices["global_orient"]]
        global_orient_gv_r6d = pred_x[:, :, slices["global_orient_gv"]]
        local_transl_vel = pred_x[:, :, slices["local_transl_vel"]]

        body_pose = _r6d_to_aa(pred_r6d.reshape(B, L, -1, 6)).reshape(B, L, -1)
        joint_pos = joint_pos.reshape(B, L, -1, 3)
        global_orient_c = _r6d_to_aa(global_orient_r6d)
        global_orient_gv = _r6d_to_aa(global_orient_gv_r6d)

        torso_joint_idx = self.torso_joint_idx
        body_pose_full = torch.zeros(B, L, 63, device=body_pose.device, dtype=body_pose.dtype)
        joint_pos_full = torch.zeros(B, L, 21, 3, device=joint_pos.device, dtype=joint_pos.dtype)
        for i, joint_idx in enumerate(torso_joint_idx):
            body_pose_full[:, :, joint_idx * 3:(joint_idx + 1) * 3] = body_pose[:, :, i * 3:(i + 1) * 3]
            joint_pos_full[:, :, joint_idx] = joint_pos[:, :, i]

        offset = self.smplx_model.get_skeleton(betas)[:, :, 0]
        output = {
            "body_pose": body_pose_full,
            "joint_pos": joint_pos_full,
            "betas": betas,
            "global_orient": global_orient_c,
            "global_orient_gv": global_orient_gv,
            "local_transl_vel": local_transl_vel,
            "offset": offset,
        }

        return output

    def decode_inpaint_v437(self, x_norm, inputs={}):
        """Decode normalized flat V437 vertices to raw root-relative vertices."""
        B, L, C = x_norm.shape
        if "target_x" in inputs and "target_x_mask" in inputs:
            target_x = inputs["target_x"].to(x_norm)
            target_x_mask = inputs["target_x_mask"].to(dtype=x_norm.dtype, device=x_norm.device)
            x_norm = x_norm * target_x_mask + target_x * (1.0 - target_x_mask)
        verts437 = self.denormalize(x_norm, "inpainting_v437").reshape(B, L, 437, 3)
        output = {
            "verts437": verts437,
            "pred_verts437": verts437,
            "pred_cr_verts437": verts437,
        }
        if "v437_root" in inputs:
            output["pred_c_verts437"] = verts437 + inputs["v437_root"][:, :, None, :]
        return output

    def decode_inpaint_v569(self, x_norm, inputs={}):
        """Decode normalized flat V569 vertices to raw root-relative vertices.

        Output layout is [COCO17 support 132, V437]. The COCO17 joints are
        regressed from the support vertices, matching `SmplxLiteV437Coco17`.
        """
        B, L, C = x_norm.shape
        if "target_x" in inputs and "target_x_mask" in inputs:
            target_x = inputs["target_x"].to(x_norm)
            target_x_mask = inputs["target_x_mask"].to(dtype=x_norm.dtype, device=x_norm.device)
            x_norm = x_norm * target_x_mask + target_x * (1.0 - target_x_mask)

        verts569 = self.denormalize(x_norm, "inpainting_v569").reshape(B, L, 569, 3)
        support132 = verts569[:, :, :132]
        verts437 = verts569[:, :, 132:]
        smplx2coco17 = self.smplx_model.smplx2coco17_interestd.to(support132)
        joints17 = torch.einsum("vj,...vc->...jc", smplx2coco17, support132)

        output = {
            "verts569": verts569,
            "pred_verts569": verts569,
            "pred_cr_verts569": verts569,
            "pred_cr_support132": support132,
            "verts437": verts437,
            "pred_verts437": verts437,
            "pred_cr_verts437": verts437,
            "pred_cr_joints17": joints17,
        }

        root = inputs.get("v569_root", inputs.get("v437_root", None))
        if root is not None:
            output["pred_c_verts569"] = verts569 + root[:, :, None, :]
            output["pred_c_support132"] = support132 + root[:, :, None, :]
            output["pred_c_verts437"] = verts437 + root[:, :, None, :]
            output["pred_c_joints17"] = joints17 + root[:, :, None, :]
        return output

    def decode_translw(self, x_norm):
        return (
            x_norm * self.stats_dict["gvhmr"]["std"][-3:]
            + self.stats_dict["gvhmr"]["mean"][-3:]
        )

    def get_motion_dim(self):
        """Calculate total dimension based on enabled features"""
        return sum(self.FEATURE_DIMS[feature] for feature in self.feature_arr)

    def get_obs_indices(self, obs):
        return self.obs_indices_dict[obs]
