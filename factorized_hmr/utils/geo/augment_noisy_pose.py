import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle, matrix_to_rotation_6d
import factorized_hmr.utils.matrix as matrix
from factorized_hmr import PROJ_ROOT

# COCO_ORDER (17): 0 nose, 1 left_eye,  2 right_eye,  3 left_ear, 4 right_ear
# 5 left_shoulder, 6 right_shoulder, 7 left_elbow, 8 right_elbow, 9 left_wrist, 10 right_wrist
# 11 left_hip, 12 right_hip, 13 left_knee, 14 right_knee, 15 left_ankle, 16 right_ankle
COCO17_AUG = {k: v.flatten() for k, v in torch.load(PROJ_ROOT / "factorized_hmr/utils/body_model/coco_aug_dict.pth", weights_only=True).items()}
COCO17_AUG_CUDA = {}
COCO17_TREE = [[5, 6], 0, 0, 1, 2, -1, -1, 5, 6, 7, 8, -1, -1, 11, 12, 13, 14, 15, 15, 15, 16, 16, 16]

# SMPLX_ORDER (21): 0 left_hip, 1 right_hip, 2 spine1, 3 left_knee, 4 right_knee, 
# 5 spine2, 6 left_ankle, 7 right_ankle, 8 spine3, 9 left_foot, 10 right_foot, 
# 11 neck, 12 left_collar, 13 right_collar, 14 head, 15 left_shoulder, 16 right_shoulder, 
# 17 left_elbow, 18 right_elbow, 19 left_wrist, 20 right_wrist
SMPLX21_AUG = {k: v.flatten() for k, v in torch.load(PROJ_ROOT / "factorized_hmr/utils/body_model/smplx21_aug_dict.pth", weights_only=True).items()}
SMPLX21_AUG_CUDA = {}
SMPLX21_TREE = [
    -1,   # 0  left_hip
    -1,   # 1  right_hip
    [0, 1],  # 2  spine1 depends on both hips
    0,    # 3  left_knee
    1,    # 4  right_knee
    2,    # 5  spine2
    3,    # 6  left_ankle
    4,    # 7  right_ankle
    5,    # 8  spine3
    6,    # 9  left_foot
    7,    # 10 right_foot
    8,    # 11 neck
    11,   # 12 left_collar
    11,   # 13 right_collar
    11,   # 14 head
    12,   # 15 left_shoulder
    13,   # 16 right_shoulder
    15,   # 17 left_elbow
    16,   # 18 right_elbow
    17,   # 19 left_wrist
    18,   # 20 right_wrist
]



def gaussian_augment(body_pose, std_angle=10.0, to_R=True):
    """
    Args:
        body_pose torch.Tensor: (..., J, 3) axis-angle if to_R is True, else rotmat (..., J, 3, 3)
        std_angle: scalar or list, in degree
    """

    body_pose = body_pose.clone()

    if to_R:
        body_pose_R = axis_angle_to_matrix(body_pose)  # (B, L, J, 3, 3)
    else:
        body_pose_R = body_pose
    shape = body_pose_R.shape[:-2]
    device = body_pose.device

    # 1. Simulate noise
    # angle:
    std_angle = torch.tensor(std_angle).to(device).reshape(-1)  # allow scalar or list
    noise_angle = torch.randn(shape, device=device) * std_angle * torch.pi / 180

    # axis: avoid zero vector
    noise_axis = torch.rand((*shape, 3), device=device)
    mask_ = torch.norm(noise_axis, dim=-1) < 1e-6
    noise_axis[mask_] = 1

    noise_axis = noise_axis / torch.norm(noise_axis, dim=-1, keepdim=True)
    noise_aa = noise_angle[..., None] * noise_axis  # (B, L, J, 3)
    noise_R = axis_angle_to_matrix(noise_aa)  # (B, L, J, 3, 3)

    # 2. Add noise to body pose
    new_body_pose_R = matrix.get_mat_BfromA(body_pose_R, noise_R)  # (B, L, J, 3, 3)
    # new_body_pose_R = torch.matmul(noise_R, body_pose_R)
    new_body_pose_r6d = matrix_to_rotation_6d(new_body_pose_R)  # (B, L, J, 6)
    new_body_pose_aa = matrix_to_axis_angle(new_body_pose_R)  # (B, L, J, 3)

    return new_body_pose_R, new_body_pose_r6d, new_body_pose_aa


# ========= Augment Joint 3D ======== #


def get_jitter(shape=(8, 120, 17), s_jittering=5e-2):
    """Guassian jitter modeling."""
    shape, n_els = shape[:-1], shape[-1]
    use_aug = COCO17_AUG if n_els == 17 else SMPLX21_AUG
    jittering_noise = (
        torch.normal(
            mean=torch.zeros((*shape, n_els, 3)),
            std=use_aug["jittering"].reshape(1, 1, n_els, 1).expand(*shape, -1, 3),
        )
        * s_jittering
    )
    return jittering_noise


def get_jitter_cuda(shape=(8, 120, 17), s_jittering=5e-2):
    shape, n_els = shape[:-1], shape[-1]
    use_aug = COCO17_AUG_CUDA if n_els == 17 else SMPLX21_AUG_CUDA
    aug = COCO17_AUG if n_els == 17 else SMPLX21_AUG
    if "jittering" not in use_aug:
        use_aug["jittering"] = aug["jittering"].cuda().reshape(1, 1, n_els, 1)
    jittering = use_aug["jittering"]
    jittering_noise = torch.randn((*shape, n_els, 3), device="cuda") * jittering * s_jittering
    return jittering_noise


def get_lfhp(shape=(8, 120, 17), s_peak=3e-1, s_peak_mask=5e-3):
    """Low-frequency high-peak noise modeling."""
    shape, n_els = shape[:-1], shape[-1]
    use_aug = COCO17_AUG if n_els == 17 else SMPLX21_AUG
    
    def get_peak_noise_mask():
        peak_noise_mask = torch.rand(*shape, n_els) * use_aug["pmask"]
        peak_noise_mask = peak_noise_mask < s_peak_mask
        return peak_noise_mask

    peak_noise_mask = get_peak_noise_mask()  # (B, L, 17)
    peak_noise = peak_noise_mask.float().unsqueeze(-1).repeat(1, 1, 1, 3)
    peak_noise = peak_noise * torch.randn(3) * use_aug["peak"].reshape(n_els, 1) * s_peak
    return peak_noise


def get_lfhp_cuda(shape=(8, 120, 17), s_peak=3e-1, s_peak_mask=5e-3):
    shape, n_els = shape[:-1], shape[-1]
    use_aug = COCO17_AUG_CUDA if n_els == 17 else SMPLX21_AUG_CUDA
    aug = COCO17_AUG if n_els == 17 else SMPLX21_AUG
    if "peak" not in use_aug:
        use_aug["pmask"] = aug["pmask"].cuda()
        use_aug["peak"] = aug["peak"].cuda().reshape(n_els, 1)

    pmask, peak = use_aug["pmask"], use_aug["peak"] 
    peak_noise_mask = torch.rand(*shape, n_els, device="cuda") * pmask < s_peak_mask
    peak_noise = (
        peak_noise_mask.float().unsqueeze(-1).expand(-1, -1, -1, 3) * torch.randn(3, device="cuda") * peak * s_peak
    )
    return peak_noise


def get_bias(shape=(8, 120, 17), s_bias=1e-1):
    """Bias noise modeling."""
    b, l, j = shape
    bias_noise = torch.normal(mean=torch.zeros((b, j, 3)), std=COCO17_AUG["bias"].reshape(1, j, 1)) * s_bias
    bias_noise = bias_noise[:, None].expand(-1, l, -1, -1)  # (B, L, J, 3), the whole sequence is moved by the same bias
    return bias_noise


def get_bias_cuda(shape=(8, 120, 17), s_bias=1e-1):
    shape, n_els = shape[:-1], shape[-1]
    use_aug = COCO17_AUG_CUDA if n_els == 17 else SMPLX21_AUG_CUDA
    aug = COCO17_AUG if n_els == 17 else SMPLX21_AUG
    if "bias" not in use_aug:
        use_aug["bias"] = aug["bias"].cuda().reshape(1, n_els, 1)

    bias = use_aug["bias"]
    bias_noise = torch.randn((shape[0], n_els, 3), device="cuda") * bias * s_bias
    bias_noise = bias_noise[:, None].expand(-1, shape[1], -1, -1)
    return bias_noise


def get_wham_aug_kp3d(shape=(8, 120, 17)):
    # aug = get_bias(shape).cuda() + get_lfhp(shape).cuda() + get_jitter(shape).cuda()
    aug = get_bias_cuda(shape) + get_lfhp_cuda(shape) + get_jitter_cuda(shape)
    return aug


def get_visible_mask(shape=(8, 120, 17), s_mask=0.03):
    """Mask modeling."""
    # Per-frame and joint
    shape, n_els = shape[:-1], shape[-1]
    mask = torch.rand(*shape, n_els) < s_mask
    visible = (~mask).clone()  # (B, L, n_els)

    visible = visible.reshape(-1, n_els)  # (BL, elements)
    for child in range(n_els):
        parent = COCO17_TREE[child] if n_els == 17 else SMPLX21_TREE[child]
        if parent == -1:
            continue
        if isinstance(parent, list):
            visible[:, child] *= visible[:, parent[0]] * visible[:, parent[1]]
        else:
            visible[:, child] *= visible[:, parent]
    visible = visible.reshape(*shape, n_els).clone()  # (B, L, J)
    return visible


def get_invisible_legs_mask(shape, s_mask=0.03):
    """
    Both legs are invisible for a random duration.
    """
    B, L, J = shape[:3]
    starts = torch.randint(0, L - 90, (B,))
    ends = starts + torch.randint(30, 90, (B,))
    mask_range = torch.arange(L).unsqueeze(0).expand(B, -1)
    mask_to_apply = (mask_range >= starts.unsqueeze(1)) & (mask_range < ends.unsqueeze(1))
    mask_to_apply = mask_to_apply.unsqueeze(2).expand(-1, -1, J).clone()
    mask_to_apply[:, :, :11] = False  # only both legs are invisible
    mask_to_apply = mask_to_apply & (torch.rand(B, 1, 1) < s_mask)
    return mask_to_apply


# def randomly_occlude_lower_half(i_x2d, s_mask=0.03):
#     """
#     Randomly occlude the lower half of the image.
#     """
#     raise NotImplementedError
#     B, L, N, _ = i_x2d.shape
#     i_x2d = i_x2d.clone()

#     # a period of time when the lower half of the image is invisible
#     starts = torch.randint(0, L - 90, (B,))
#     ends = starts + torch.randint(30, 90, (B,))
#     mask_range = torch.arange(L).unsqueeze(0).expand(B, -1)
#     mask_to_apply = (mask_range >= starts.unsqueeze(1)) & (mask_range < ends.unsqueeze(1))
#     mask_to_apply = mask_to_apply.unsqueeze(2).expand(-1, -1, N)  # (B, L, N)

#     # only the lower half of the image is invisible
#     i_x2d
#     i_x2d[..., 1] / 2

#     mask_to_apply = mask_to_apply & (torch.rand(B, 1, 1) < s_mask)
#     return mask_to_apply


def randomly_modify_hands_legs(j3d):
    B, L, J, _ = j3d.shape
    hands = [9, 10] if J == 17 else [19, 20]
    legs = [15, 16] if J == 17 else [9, 10]
    p_switch_hand = 0.001
    p_switch_leg = 0.001
    p_wrong_hand0 = 0.001
    p_wrong_hand1 = 0.001
    p_wrong_leg0 = 0.001
    p_wrong_leg1 = 0.001

    mask = torch.rand(B, L) < p_switch_hand
    j3d[mask][:, hands] = j3d[mask][:, hands[::-1]]
    mask = torch.rand(B, L) < p_switch_leg
    j3d[mask][:, legs] = j3d[mask][:, legs[::-1]]
    mask = torch.rand(B, L) < p_wrong_hand0
    j3d[mask][:, hands[0]] = j3d[mask][:, hands[1]]
    mask = torch.rand(B, L) < p_wrong_hand1
    j3d[mask][:, hands[1]] = j3d[mask][:, hands[0]]
    mask = torch.rand(B, L) < p_wrong_leg0
    j3d[mask][:, legs[0]] = j3d[mask][:, legs[1]]
    mask = torch.rand(B, L) < p_wrong_leg1
    j3d[mask][:, legs[1]] = j3d[mask][:, legs[0]]

    return j3d
