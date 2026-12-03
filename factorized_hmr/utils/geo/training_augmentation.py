import torch


def apply_temporal_joint_dropout(
    conf,
    joint_groups,
    p_window=0.3,
    min_window=8,
    max_window=24,
    p_full_body=0.05,
):
    """Drop correlated joint groups over short temporal windows."""
    conf = conf.clone()
    B, L, J = conf.shape
    device = conf.device
    all_joints = torch.arange(J, device=device)
    group_names = list(joint_groups.keys())

    for b in range(B):
        if torch.rand((), device=device) >= p_window:
            continue
        num_windows = 1 + int(torch.rand((), device=device) < 0.35)
        for _ in range(num_windows):
            win_len = int(
                torch.randint(min_window, max(max_window, min_window) + 1, (1,), device=device).item()
            )
            win_len = min(win_len, L)
            start = int(torch.randint(0, max(L - win_len + 1, 1), (1,), device=device).item())
            end = start + win_len
            if torch.rand((), device=device) < p_full_body:
                joints = all_joints
            else:
                group = group_names[int(torch.randint(0, len(group_names), (1,), device=device).item())]
                joints = torch.tensor(joint_groups[group], device=device, dtype=torch.long)
            conf[b, start:end, joints] = 0.0
    return conf


def apply_grouped_jitter(
    xy,
    joint_groups,
    p_group=0.4,
    base_std=4.0,
    distal_scale=1.5,
):
    """Add detector-like correlated 2D offsets to joint groups."""
    xy = xy.clone()
    B, L, _, _ = xy.shape
    device = xy.device
    distal_groups = {"left_arm", "right_arm", "left_leg", "right_leg"}

    for group_name, joint_ids in joint_groups.items():
        if not joint_ids:
            continue
        apply_mask = torch.rand(B, 1, 1, 1, device=device) < p_group
        std = base_std * (distal_scale if group_name in distal_groups else 1.0)
        offset = torch.randn(B, L, 1, 2, device=device) * std
        xy[:, :, joint_ids] = xy[:, :, joint_ids] + offset * apply_mask
    return xy


def apply_bbox_jitter(
    bbx_xys,
    p_apply=0.5,
    center_std=0.03,
    scale_std=0.08,
    smooth=True,
):
    """Perturb bbox center and scale over time."""
    bbx_xys = bbx_xys.clone()
    B, L, _ = bbx_xys.shape
    device = bbx_xys.device

    apply_mask = (torch.rand(B, 1, 1, device=device) < p_apply).float()
    center_noise = torch.randn(B, L, 2, device=device) * center_std
    scale_noise = torch.randn(B, L, 1, device=device) * scale_std

    if smooth and L > 1:
        center_noise[:, 1:] = 0.7 * center_noise[:, :-1] + 0.3 * center_noise[:, 1:]
        scale_noise[:, 1:] = 0.7 * scale_noise[:, :-1] + 0.3 * scale_noise[:, 1:]

    size = bbx_xys[..., [2]].clamp_min(1e-6)
    bbx_xys[..., :2] = bbx_xys[..., :2] + center_noise * size * apply_mask
    bbx_xys[..., 2:3] = size * (1.0 + scale_noise * apply_mask)
    bbx_xys[..., 2:3].clamp_(min=1e-3)
    return bbx_xys


def apply_ray_noise(
    rays,
    conf=None,
    p_apply=0.5,
    angle_std=0.01,
    outlier_std=0.05,
    p_outlier=0.05,
):
    """Perturb unit rays in angular space and renormalize."""
    rays = rays.clone()
    B, L, J, _ = rays.shape
    device = rays.device

    apply_mask = (torch.rand(B, 1, 1, 1, device=device) < p_apply).float()
    base_noise = torch.randn_like(rays) * angle_std
    outlier_mask = (torch.rand(B, L, J, 1, device=device) < p_outlier).float()
    outlier_noise = torch.randn_like(rays) * outlier_std
    noise = base_noise + outlier_mask * outlier_noise

    if conf is not None:
        conf_scale = (1.0 - conf.clamp(0.0, 1.0))[..., None]
        noise = noise * (0.5 + conf_scale)

    noisy = rays + noise * apply_mask
    noisy = noisy / noisy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return noisy


def apply_confidence_flicker(
    conf,
    joint_groups=None,
    p_apply=0.4,
    low=0.05,
    high=0.6,
    min_window=4,
    max_window=16,
):
    """Reduce confidence on short windows without forcing hard occlusion."""
    conf = conf.clone()
    B, L, J = conf.shape
    device = conf.device
    group_names = list(joint_groups.keys()) if joint_groups else []

    for b in range(B):
        if torch.rand((), device=device) >= p_apply:
            continue
        num_windows = 1 + int(torch.rand((), device=device) < 0.4)
        for _ in range(num_windows):
            win_len = int(
                torch.randint(min_window, max(max_window, min_window) + 1, (1,), device=device).item()
            )
            win_len = min(win_len, L)
            start = int(torch.randint(0, max(L - win_len + 1, 1), (1,), device=device).item())
            end = start + win_len
            if group_names and torch.rand((), device=device) < 0.7:
                group = group_names[int(torch.randint(0, len(group_names), (1,), device=device).item())]
                joints = torch.tensor(joint_groups[group], device=device, dtype=torch.long)
            else:
                joints = torch.arange(J, device=device)
            scale = torch.empty((), device=device).uniform_(low, high)
            conf[b, start:end, joints] = conf[b, start:end, joints] * scale
    return conf.clamp_(0.0, 1.0)


def default_joint_groups(num_joints):
    """Return coarse joint groups for COCO17 or SMPLX21 layouts."""
    if num_joints == 17:
        return {
            "left_arm": [5, 7, 9],
            "right_arm": [6, 8, 10],
            "left_leg": [11, 13, 15],
            "right_leg": [12, 14, 16],
            "upper_body": [0, 1, 2, 3, 4, 5, 6],
            "lower_body": [11, 12, 13, 14, 15, 16],
        }
    if num_joints == 21:
        return {
            "left_arm": [12, 15, 17, 19],
            "right_arm": [13, 16, 18, 20],
            "left_leg": [0, 3, 6, 9],
            "right_leg": [1, 4, 7, 10],
            "upper_body": [2, 5, 8, 11, 12, 13, 14, 15, 16],
            "lower_body": [0, 1, 3, 4, 6, 7, 9, 10],
        }
    idx = list(range(num_joints))
    return {"all": idx}
