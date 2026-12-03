import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle, matrix_to_quaternion, quaternion_to_matrix
import factorized_hmr.utils.matrix as matrix
from factorized_hmr.utils.net_utils import gaussian_smooth
from factorized_hmr.utils.rotation_conversions import rotation_6d_to_matrix


def get_R_c2gv(R_w2c, axis_gravity_in_w=[0, 0, -1]):
    """
    Args:
        R_w2c: (*, 3, 3)
    Returns:
        R_c2gv: (*, 3, 3)
    """
    device = R_w2c.device
    dtype = R_w2c.dtype
    if isinstance(axis_gravity_in_w, list):
        axis_gravity_in_w = torch.tensor(axis_gravity_in_w, device=device, dtype=dtype)
    else:
        axis_gravity_in_w = axis_gravity_in_w.to(device=device, dtype=dtype)
    while axis_gravity_in_w.ndim < R_w2c.ndim - 1:
        axis_gravity_in_w = axis_gravity_in_w.unsqueeze(-2)
    axis_z_in_c = torch.tensor([0, 0, 1], device=device, dtype=dtype)

    # get gv-coord axes in in c-coord
    axis_y_of_gv = torch.einsum("...ij,...j->...i", R_w2c, axis_gravity_in_w)  # (*, 3)
    axis_x_of_gv = axis_y_of_gv.cross(axis_z_in_c.expand_as(axis_y_of_gv), dim=-1)
    # normalize
    axis_x_of_gv_norm = axis_x_of_gv.norm(dim=-1, keepdim=True)
    axis_x_of_gv = axis_x_of_gv / (axis_x_of_gv_norm + 1e-5)
    axis_x_of_gv[axis_x_of_gv_norm.squeeze(-1) < 1e-5] = torch.tensor(
        [1.0, 0.0, 0.0], device=device, dtype=dtype
    )  # use cam x-axis as axis_x_of_gv
    axis_z_of_gv = axis_x_of_gv.cross(axis_y_of_gv, dim=-1)

    R_gv2c = torch.stack([axis_x_of_gv, axis_y_of_gv, axis_z_of_gv], dim=-1)  # (*, 3, 3)
    R_c2gv = R_gv2c.transpose(-1, -2)  # (*, 3, 3)
    return R_c2gv


def get_T_w2c_from_c2w(R_c2w, t_c2w):
    """Build a world-to-camera transform from camera-to-world parameters.

    Args:
        R_c2w: (..., 3, 3), camera-to-world rotation.
        t_c2w: (..., 3), camera origin in world coordinates.
    Returns:
        T_w2c: (..., 4, 4), transform such that x_c = R_w2c @ x_w + t_w2c.
    """
    R_w2c = R_c2w.mT
    t_w2c = -(R_w2c @ t_c2w[..., None])[..., 0]

    T_w2c = torch.eye(4, device=R_c2w.device, dtype=R_c2w.dtype)
    T_w2c = T_w2c.expand(R_c2w.shape[:-2] + (4, 4)).clone()
    T_w2c[..., :3, :3] = R_w2c
    T_w2c[..., :3, 3] = t_w2c
    return T_w2c


def get_w_rootparam_from_c_rootparam(
    global_orient_c,
    transl_c,
    R_c2w,
    t_c2w,
    offset=None,
):
    """Transform camera-space SMPL root params with camera-to-world extrinsics.

    This is the inverse of ``get_c_rootparam`` for a camera pose represented as
    ``x_w = R_c2w @ x_c + t_c2w``.
    """
    R_c = axis_angle_to_matrix(global_orient_c)
    R_w = R_c2w @ R_c
    global_orient_w = matrix_to_axis_angle(R_w)

    if offset is None:
        offset = torch.zeros_like(transl_c)
    else:
        offset = offset.to(device=transl_c.device, dtype=transl_c.dtype)
        while offset.ndim < transl_c.ndim:
            offset = offset.unsqueeze(0)

    transl_w = torch.einsum(
        "...ij,...j->...i", R_c2w, transl_c + offset
    ) + t_c2w - offset
    return global_orient_w, transl_w


def get_gv_rootparam_from_c2w(
    global_orient_c,
    R_c2w,
    axis_gravity_in_w=[0, 0, -1],
):
    """Compute gravity-view root orientation from camera root orientation.

    Args:
        global_orient_c: (..., 3), camera-space root orientation axis-angle.
        R_c2w: (..., 3, 3), camera-to-world rotation.
        axis_gravity_in_w: (3,) or broadcastable (..., 3) gravity direction.
    Returns:
        global_orient_gv: (..., 3), gravity-view root orientation axis-angle.
        R_c2gv: (..., 3, 3), camera-to-gravity-view rotation.
    """
    R_w2c = R_c2w.mT
    R_c2gv = get_R_c2gv(R_w2c, axis_gravity_in_w=axis_gravity_in_w)
    R_c = axis_angle_to_matrix(global_orient_c)
    global_orient_gv = matrix_to_axis_angle(R_c2gv @ R_c)
    return global_orient_gv, R_c2gv


def get_gv_local_motion_from_c2w(
    global_orient_c,
    transl_c,
    R_c2w,
    t_c2w,
    axis_gravity_in_w=[0, 0, -1],
    offset=None,
):
    """Convert camera-to-world camera motion into GENMO GV/root-velocity fields.

    This produces the two global-motion latent fields used by the GVHMR-style
    decoder: ``global_orient_gv`` and ``local_transl_vel``.
    """
    global_orient_gv, R_c2gv = get_gv_rootparam_from_c2w(
        global_orient_c=global_orient_c,
        R_c2w=R_c2w,
        axis_gravity_in_w=axis_gravity_in_w,
    )
    global_orient_w, transl_w = get_w_rootparam_from_c_rootparam(
        global_orient_c=global_orient_c,
        transl_c=transl_c,
        R_c2w=R_c2w,
        t_c2w=t_c2w,
        offset=offset,
    )
    local_transl_vel = get_local_transl_vel(transl_w, global_orient_w)
    return {
        "global_orient_gv": global_orient_gv,
        "local_transl_vel": local_transl_vel,
        "global_orient_w": global_orient_w,
        "transl_w": transl_w,
        "R_c2gv": R_c2gv,
        "T_w2c": get_T_w2c_from_c2w(R_c2w, t_c2w),
    }


def _get_R_t_to_0_from_R_c2gv(R_c2gv, cam_angvel):
    def as_identity(R):
        is_I = matrix_to_axis_angle(R).norm(dim=-1) < 1e-5
        R = R.clone()
        R[is_I] = torch.eye(3, device=R.device, dtype=R.dtype)[None].expand(
            is_I.sum(), -1, -1
        )
        return R

    B = cam_angvel.shape[0]
    R_t_to_tp1 = rotation_6d_to_matrix(cam_angvel)
    R_t_to_tp1 = as_identity(R_t_to_tp1)

    view_axis_gv = R_c2gv[..., 2]
    R_cnext2gv = R_c2gv @ R_t_to_tp1.mT
    view_axis_gv_next = R_cnext2gv[..., 2]

    vec1_xyz = view_axis_gv.clone()
    vec1_xyz[..., 1] = 0
    vec1_xyz = F.normalize(vec1_xyz, dim=-1)
    vec2_xyz = view_axis_gv_next.clone()
    vec2_xyz[..., 1] = 0
    vec2_xyz = F.normalize(vec2_xyz, dim=-1)

    aa_tp1_to_t = vec2_xyz.cross(vec1_xyz, dim=-1)
    aa_tp1_to_t_angle = torch.acos(
        torch.clamp((vec1_xyz * vec2_xyz).sum(dim=-1, keepdim=True), -1.0, 1.0)
    )
    aa_tp1_to_t = F.normalize(aa_tp1_to_t, dim=-1) * aa_tp1_to_t_angle

    aa_tp1_to_t = gaussian_smooth(aa_tp1_to_t, dim=-2)
    R_tp1_to_t = axis_angle_to_matrix(aa_tp1_to_t).mT

    R_t_to_0 = [
        torch.eye(3, device=R_t_to_tp1.device, dtype=R_t_to_tp1.dtype)[None].expand(
            B, -1, -1
        )
    ]
    for i in range(1, R_t_to_tp1.shape[1]):
        R_t_to_0.append(R_t_to_0[-1] @ R_tp1_to_t[:, i])
    R_t_to_0 = torch.stack(R_t_to_0, dim=1)
    return as_identity(R_t_to_0)


def get_gv_local_motion_from_c2w_decoder_aligned(
    global_orient_c,
    transl_c,
    R_c2w,
    t_c2w,
    cam_angvel,
    axis_gravity_in_w=[0, 0, -1],
    offset=None,
    num_iters=3,
):
    """Convert TRAM c2w to GV/local fields that round-trip through the decoder.

    ``get_smpl_params_w_Rt_v2`` smooths the camera yaw integration before rolling
    out world orientation. A raw c2w->GV conversion is therefore not a lossless
    input to that decoder. This helper solves the small fixed-point problem for
    ``global_orient_gv`` and computes local velocity in the decoder's final
    orientation frame, so decoding the returned fields reconstructs the direct
    camera-to-world root motion.
    """
    motion = get_gv_local_motion_from_c2w(
        global_orient_c=global_orient_c,
        transl_c=transl_c,
        R_c2w=R_c2w,
        t_c2w=t_c2w,
        axis_gravity_in_w=axis_gravity_in_w,
        offset=offset,
    )

    R_c = axis_angle_to_matrix(global_orient_c)
    R_target = axis_angle_to_matrix(motion["global_orient_w"])
    global_orient_gv = motion["global_orient_gv"]

    for _ in range(num_iters):
        R_gv = axis_angle_to_matrix(global_orient_gv)
        R_c2gv = R_gv @ R_c.mT
        R_t_to_0 = _get_R_t_to_0_from_R_c2gv(R_c2gv, cam_angvel)
        global_orient_gv = matrix_to_axis_angle(R_t_to_0.mT @ R_target)

    R_gv = axis_angle_to_matrix(global_orient_gv)
    R_c2gv = R_gv @ R_c.mT
    R_t_to_0 = _get_R_t_to_0_from_R_c2gv(R_c2gv, cam_angvel)
    decoded_global_orient = matrix_to_axis_angle(R_t_to_0 @ R_gv)
    local_transl_vel = get_local_transl_vel(
        motion["transl_w"], decoded_global_orient
    )

    motion.update(
        {
            "global_orient_gv": global_orient_gv,
            "local_transl_vel": local_transl_vel,
            "decoded_global_orient_w": decoded_global_orient,
            "R_c2gv_decoder": R_c2gv,
        }
    )
    return motion


tsf_axisangle = {
    "ay->ay": [0, 0, 0],
    "any->ay": [0, 0, torch.pi],
    "az->ay": [-torch.pi / 2, 0, 0],
    "ay->any": [0, 0, torch.pi],
}


def get_tgtcoord_rootparam(global_orient, transl, gravity_vec=None, tgt_gravity_vec=None, tsf="ay->ay"):
    """Rotate around the origin center, to match the new gravity direction
    Args:
        global_orient: torch.tensor, (*, 3)
        transl: torch.tensor, (*, 3)
        gravity_vec: torch.tensor, (3,)
        tgt_gravity_vec: torch.tensor, (3,)
    Returns:
        tgt_global_orient: torch.tensor, (*, 3)
        tgt_transl: torch.tensor, (*, 3)
        R_g2tg: (3, 3)
    """
    # get rotation matrix
    device = global_orient.device
    dtype = global_orient.dtype
    if gravity_vec is None and tgt_gravity_vec is None:
        aa = torch.tensor(tsf_axisangle[tsf], device=device, dtype=dtype)
        R_g2tg = axis_angle_to_matrix(aa)  # (3, 3)
    else:
        raise NotImplementedError
        # TODO: Impl this function
        gravity_vec = torch.tensor(gravity_vec).float().to(device)
        gravity_vec = gravity_vec / gravity_vec.norm()
        tgt_gravity_vec = torch.tensor(tgt_gravity_vec).float().to(device)
        tgt_gravity_vec = tgt_gravity_vec / tgt_gravity_vec.norm()
        # pick one identity axis
        axis_identity = torch.tensor([0, 0, 0]).float().to(device)
        for i in (gravity_vec == 0) & (tgt_global_orient == 0):
            if i:
                axis_identity[i] = 1
                break

    # rotate
    global_orient_R = axis_angle_to_matrix(global_orient)  # (*, 3, 3)
    tgt_global_orient = matrix_to_axis_angle(R_g2tg @ global_orient_R)  # (*, 3, 3)
    tgt_transl = torch.einsum("...ij,...j->...i", R_g2tg, transl)

    return tgt_global_orient, tgt_transl, R_g2tg


@autocast(enabled=False)
def get_smpl_params_w_Rt_v2(
    global_orient_gv,
    local_transl_vel,
    global_orient_c,
    cam_angvel,
    flip_y=True,
    R_c2gv=None,
    tsf="ay->ay",
):
    """Reconstruct world-space root orientation and translation in GV0.

    Args:
        cam_angvel: (*, L, 6), defined as R @ R_w2c^t = R_w2c^{t+1}
        flip_y: apply the legacy final ``any->ay`` transform.
        R_c2gv: optional precomputed camera-to-gravity-view rotation.
    """

    def as_identity(R):
        is_I = matrix_to_axis_angle(R).norm(dim=-1) < 1e-5
        R[is_I] = torch.eye(3, device=R.device, dtype=R.dtype)[None].expand(
            is_I.sum(), -1, -1
        )
        return R

    B = cam_angvel.shape[0]
    R_t_to_tp1 = rotation_6d_to_matrix(cam_angvel)
    R_t_to_tp1 = as_identity(R_t_to_tp1)

    R_gv = axis_angle_to_matrix(global_orient_gv)
    R_c = axis_angle_to_matrix(global_orient_c)

    if R_c2gv is None:
        R_c2gv = R_gv @ R_c.mT
    view_axis_gv = R_c2gv[..., 2]

    R_cnext2gv = R_c2gv @ R_t_to_tp1.mT
    view_axis_gv_next = R_cnext2gv[..., 2]

    vec1_xyz = view_axis_gv.clone()
    vec1_xyz[..., 1] = 0
    vec1_xyz = F.normalize(vec1_xyz, dim=-1)
    vec2_xyz = view_axis_gv_next.clone()
    vec2_xyz[..., 1] = 0
    vec2_xyz = F.normalize(vec2_xyz, dim=-1)

    aa_tp1_to_t = vec2_xyz.cross(vec1_xyz, dim=-1)
    aa_tp1_to_t_angle = torch.acos(
        torch.clamp((vec1_xyz * vec2_xyz).sum(dim=-1, keepdim=True), -1.0, 1.0)
    )
    aa_tp1_to_t = F.normalize(aa_tp1_to_t, dim=-1) * aa_tp1_to_t_angle

    aa_tp1_to_t = gaussian_smooth(aa_tp1_to_t, dim=-2)
    R_tp1_to_t = axis_angle_to_matrix(aa_tp1_to_t).mT

    R_t_to_0 = [torch.eye(3, device=R_t_to_tp1.device, dtype=R_t_to_tp1.dtype)[None].expand(B, -1, -1)]
    for i in range(1, R_t_to_tp1.shape[1]):
        R_t_to_0.append(R_t_to_0[-1] @ R_tp1_to_t[:, i])
    R_t_to_0 = torch.stack(R_t_to_0, dim=1)
    R_t_to_0 = as_identity(R_t_to_0)

    global_orient = matrix_to_axis_angle(R_t_to_0 @ R_gv)
    transl = rollout_local_transl_vel(local_transl_vel, global_orient)

    if flip_y:
        global_orient, transl, _ = get_tgtcoord_rootparam(
            global_orient, transl, tsf=tsf
        )

    return {"global_orient": global_orient, "transl": transl}


def get_c_rootparam(global_orient, transl, T_w2c, offset):
    """
    Args:
        global_orient: torch.tensor, (F, 3)
        transl: torch.tensor, (F, 3)
        T_w2c: torch.tensor, (*, 4, 4)
        offset: torch.tensor, (3,)
    Returns:
        R_c: torch.tensor, (F, 3)
        t_c: torch.tensor, (F, 3)
    """
    assert global_orient.shape == transl.shape and len(global_orient.shape) == 2
    R_w = axis_angle_to_matrix(global_orient)  # (F, 3, 3)
    t_w = transl  # (F, 3)

    R_w2c = T_w2c[..., :3, :3]  # (*, 3, 3)
    t_w2c = T_w2c[..., :3, 3]  # (*, 3)
    if len(R_w2c.shape) == 2:
        R_w2c = R_w2c[None].expand(R_w.size(0), -1, -1)  # (F, 3, 3)
        t_w2c = t_w2c[None].expand(t_w.size(0), -1)

    R_c = matrix_to_axis_angle(R_w2c @ R_w)  # (F, 3)
    t_c = torch.einsum("fij,fj->fi", R_w2c, t_w + offset) + t_w2c - offset  # (F, 3)
    return R_c, t_c


def get_T_w2c_from_wcparams(global_orient_w, transl_w, global_orient_c, transl_c, offset):
    """
    Args:
        global_orient_w: torch.tensor, (F, 3)
        transl_w: torch.tensor, (F, 3)
        global_orient_c: torch.tensor, (F, 3)
        transl_c: torch.tensor, (F, 3)
        offset: torch.tensor, (*, 3)
    Returns:
        T_w2c: torch.tensor, (F, 4, 4)
    """
    assert global_orient_w.shape == transl_w.shape and len(global_orient_w.shape) == 2
    assert global_orient_c.shape == transl_c.shape and len(global_orient_c.shape) == 2

    R_w = axis_angle_to_matrix(global_orient_w)  # (F, 3, 3)
    t_w = transl_w  # (F, 3)
    R_c = axis_angle_to_matrix(global_orient_c)  # (F, 3, 3)
    t_c = transl_c  # (F, 3)

    R_w2c = R_c @ R_w.transpose(-1, -2)  # (F, 3, 3)
    t_w2c = t_c + offset - torch.einsum("fij,fj->fi", R_w2c, t_w + offset)  # (F, 3)
    T_w2c = torch.eye(4, device=global_orient_w.device).repeat(R_w.size(0), 1, 1)  # (F, 4, 4)
    T_w2c[..., :3, :3] = R_w2c  # (F, 3, 3)
    T_w2c[..., :3, 3] = t_w2c  # (F, 3)
    return T_w2c


def get_local_transl_vel(transl, global_orient):
    """
    transl velocity is in local coordinate (or, SMPL-coord)
    Args:
        transl: (*, L, 3)
        global_orient: (*, L, 3)
    Returns:
        transl_vel: (*, L, 3)
    """
    assert len(transl.shape) == len(global_orient.shape)
    global_orient_R = axis_angle_to_matrix(global_orient)  # (B, L, 3, 3)
    transl_vel = transl[..., 1:, :] - transl[..., :-1, :]  # (B, L-1, 3)
    transl_vel = torch.cat([transl_vel, transl_vel[..., [-1], :]], dim=-2)  # (B, L, 3)  last-padding

    # v_local = R^T @ v_global
    local_transl_vel = torch.einsum("...lij,...li->...lj", global_orient_R, transl_vel)
    return local_transl_vel


def rollout_local_transl_vel(local_transl_vel, global_orient, transl_0=None):
    """
    transl velocity is in local coordinate (or, SMPL-coord)
    Args:
        local_transl_vel: (*, L, 3)
        global_orient: (*, L, 3)
        transl_0: (*, 1, 3), if not provided, the start point is 0
    Returns:
        transl: (*, L, 3)
    """
    global_orient_R = axis_angle_to_matrix(global_orient)
    transl_vel = torch.einsum("...lij,...lj->...li", global_orient_R, local_transl_vel)

    # set start point
    if transl_0 is None:
        transl_0 = transl_vel[..., :1, :].clone().detach().zero_()
    transl_ = torch.cat([transl_0, transl_vel[..., :-1, :]], dim=-2)

    # rollout from start point
    transl = torch.cumsum(transl_, dim=-2)
    return transl


def get_local_transl_vel_alignhead(transl, global_orient):
    # assume global_orient is ay
    global_orient_rot = axis_angle_to_matrix(global_orient)  # (*, 3, 3)
    global_orient_quat = matrix_to_quaternion(global_orient_rot)  # (*, 4)

    global_orient_quat_xyzw = matrix.quat_wxyz2xyzw(global_orient_quat)  # (*, 4)
    head_quat_xyzw = matrix.calc_heading_quat(global_orient_quat_xyzw, head_ind=2, gravity_axis="y")  # (*, 4)
    head_quat = matrix.quat_xyzw2wxyz(head_quat_xyzw)  # (*, 4)
    head_rot = quaternion_to_matrix(head_quat)
    head_aa = matrix_to_axis_angle(head_rot)

    local_transl_vel_alignhead = get_local_transl_vel(transl, head_aa)
    return local_transl_vel_alignhead


def rollout_local_transl_vel_alignhead(local_transl_vel_alignhead, global_orient, transl_0=None):
    # assume global_orient is ay
    global_orient_rot = axis_angle_to_matrix(global_orient)  # (*, 3, 3)
    global_orient_quat = matrix_to_quaternion(global_orient_rot)  # (*, 4)

    global_orient_quat_xyzw = matrix.quat_wxyz2xyzw(global_orient_quat)  # (*, 4)
    head_quat_xyzw = matrix.calc_heading_quat(global_orient_quat_xyzw, head_ind=2, gravity_axis="y")  # (*, 4)
    head_quat = matrix.quat_xyzw2wxyz(head_quat_xyzw)  # (*, 4)
    head_rot = quaternion_to_matrix(head_quat)
    head_aa = matrix_to_axis_angle(head_rot)

    transl = rollout_local_transl_vel(local_transl_vel_alignhead, head_aa, transl_0)
    return transl


def get_local_transl_vel_alignhead_absy(transl, global_orient):
    # assume global_orient is ay
    global_orient_rot = axis_angle_to_matrix(global_orient)  # (*, 3, 3)
    global_orient_quat = matrix_to_quaternion(global_orient_rot)  # (*, 4)

    global_orient_quat_xyzw = matrix.quat_wxyz2xyzw(global_orient_quat)  # (*, 4)
    head_quat_xyzw = matrix.calc_heading_quat(global_orient_quat_xyzw, head_ind=2, gravity_axis="y")  # (*, 4)
    head_quat = matrix.quat_xyzw2wxyz(head_quat_xyzw)  # (*, 4)
    head_rot = quaternion_to_matrix(head_quat)
    head_aa = matrix_to_axis_angle(head_rot)

    local_transl_vel_alignhead = get_local_transl_vel(transl, head_aa)
    abs_y = torch.cumsum(local_transl_vel_alignhead[..., [1]], dim=-2)  # (*, L, 1)
    local_transl_vel_alignhead_absy = torch.cat(
        [local_transl_vel_alignhead[..., [0]], abs_y, local_transl_vel_alignhead[..., [2]]], dim=-1
    )

    return local_transl_vel_alignhead_absy


def rollout_local_transl_vel_alignhead_absy(local_transl_vel_alignhead_absy, global_orient, transl_0=None):
    # assume global_orient is ay
    global_orient_rot = axis_angle_to_matrix(global_orient)  # (*, 3, 3)
    global_orient_quat = matrix_to_quaternion(global_orient_rot)  # (*, 4)

    global_orient_quat_xyzw = matrix.quat_wxyz2xyzw(global_orient_quat)  # (*, 4)
    head_quat_xyzw = matrix.calc_heading_quat(global_orient_quat_xyzw, head_ind=2, gravity_axis="y")  # (*, 4)
    head_quat = matrix.quat_xyzw2wxyz(head_quat_xyzw)  # (*, 4)
    head_rot = quaternion_to_matrix(head_quat)
    head_aa = matrix_to_axis_angle(head_rot)

    local_transl_vel_alignhead_y = (
        local_transl_vel_alignhead_absy[..., 1:, [1]] - local_transl_vel_alignhead_absy[..., :-1, [1]]
    )
    local_transl_vel_alignhead_y = torch.cat(
        [local_transl_vel_alignhead_absy[..., :1, [1]], local_transl_vel_alignhead_y], dim=-2
    )
    local_transl_vel_alignhead = torch.cat(
        [
            local_transl_vel_alignhead_absy[..., [0]],
            local_transl_vel_alignhead_y,
            local_transl_vel_alignhead_absy[..., [2]],
        ],
        dim=-1,
    )

    transl = rollout_local_transl_vel(local_transl_vel_alignhead, head_aa, transl_0)
    return transl


def get_local_transl_vel_alignhead_absgy(transl, global_orient):
    # assume global_orient is ay
    global_orient_rot = axis_angle_to_matrix(global_orient)  # (*, 3, 3)
    global_orient_quat = matrix_to_quaternion(global_orient_rot)  # (*, 4)

    global_orient_quat_xyzw = matrix.quat_wxyz2xyzw(global_orient_quat)  # (*, 4)
    head_quat_xyzw = matrix.calc_heading_quat(global_orient_quat_xyzw, head_ind=2, gravity_axis="y")  # (*, 4)
    head_quat = matrix.quat_xyzw2wxyz(head_quat_xyzw)  # (*, 4)
    head_rot = quaternion_to_matrix(head_quat)
    head_aa = matrix_to_axis_angle(head_rot)

    local_transl_vel_alignhead = get_local_transl_vel(transl, head_aa)
    abs_y = transl[..., [1]]  # (*, L, 1)
    local_transl_vel_alignhead_absy = torch.cat(
        [local_transl_vel_alignhead[..., [0]], abs_y, local_transl_vel_alignhead[..., [2]]], dim=-1
    )

    return local_transl_vel_alignhead_absy


def rollout_local_transl_vel_alignhead_absgy(local_transl_vel_alignhead_absgy, global_orient, transl_0=None):
    # assume global_orient is ay
    global_orient_rot = axis_angle_to_matrix(global_orient)  # (*, 3, 3)
    global_orient_quat = matrix_to_quaternion(global_orient_rot)  # (*, 4)

    global_orient_quat_xyzw = matrix.quat_wxyz2xyzw(global_orient_quat)  # (*, 4)
    head_quat_xyzw = matrix.calc_heading_quat(global_orient_quat_xyzw, head_ind=2, gravity_axis="y")  # (*, 4)
    head_quat = matrix.quat_xyzw2wxyz(head_quat_xyzw)  # (*, 4)
    head_rot = quaternion_to_matrix(head_quat)
    head_aa = matrix_to_axis_angle(head_rot)

    local_transl_vel_alignhead_y = (
        local_transl_vel_alignhead_absgy[..., 1:, [1]] - local_transl_vel_alignhead_absgy[..., :-1, [1]]
    )
    local_transl_vel_alignhead_y = torch.cat(
        [local_transl_vel_alignhead_y, local_transl_vel_alignhead_y[..., -1:, :]], dim=-2
    )
    if transl_0 is not None:
        transl_0 = transl_0.clone()
        transl_0[..., 1] = local_transl_vel_alignhead_absgy[..., :1, 1]
    else:
        transl_0 = local_transl_vel_alignhead_absgy.clone()[..., :1, :]  # (*, 1, 3)
        transl_0[..., :1, 0] = 0.0
        transl_0[..., :1, 2] = 0.0

    local_transl_vel_alignhead = torch.cat(
        [
            local_transl_vel_alignhead_absgy[..., [0]],
            local_transl_vel_alignhead_y,
            local_transl_vel_alignhead_absgy[..., [2]],
        ],
        dim=-1,
    )

    transl = rollout_local_transl_vel(local_transl_vel_alignhead, head_aa, transl_0)
    return transl


def rollout_vel(vel, transl_0=None):
    """
    Args:
        vel: (*, L, 3)
        transl_0: (*, 1, 3), if not provided, the start point is 0
    Returns:
        transl: (*, L, 3)
    """
    # set start point
    if transl_0 is None:
        assert len(vel.shape) == len(transl_0.shape)
        transl_0 = vel[..., :1, :].clone().detach().zero_()
    transl_ = torch.cat([transl_0, vel[..., :-1, :]], dim=-2)

    # rollout from start point
    transl = torch.cumsum(transl_, dim=-2)
    return transl


def get_static_joint_mask(w_j3d, vel_thr=0.25, smooth=False, repeat_last=False):
    """
    w_j3d: (*, L, J, 3)
    vel_thr: HuMoR uses 0.15m/s
    """
    joint_v_ = (w_j3d[..., 1:, :, :] - w_j3d[..., :-1, :, :]).pow(2).sum(-1).sqrt() / 0.033  # (*, L-1, J)
    if smooth:
        joint_v_ = gaussian_smooth(joint_v_, 3, -2)

    static_joint_mask = joint_v_ < vel_thr  # 1 as stable, 0 as moving

    if repeat_last:  # repeat the last frame, this makes the shape same as w_j3d
        static_joint_mask = torch.cat([static_joint_mask, static_joint_mask[..., [-1], :]], dim=-2)

    return static_joint_mask
