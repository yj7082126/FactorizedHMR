from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

try:
    PIL_BICUBIC = Image.Resampling.BICUBIC
except AttributeError:
    PIL_BICUBIC = Image.BICUBIC


def _as_numpy(data):
    if hasattr(data, "detach"):
        data = data.detach()
    if hasattr(data, "cpu"):
        data = data.cpu()
    return np.asarray(data)


def _normalize(vec, eps=1e-8):
    vec = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec / np.clip(norm, eps, None)


def sample_frame_indices(length, num_samples=5, start=None, end=None):
    if length <= 0:
        raise ValueError("length must be positive")
    start = 0 if start is None else int(start)
    end = length - 1 if end is None else int(end)
    if end < start:
        raise ValueError("end must be >= start")
    num_samples = max(1, int(num_samples))
    return np.linspace(start, end, num_samples).round().astype(int)


def convert_w2c_extrinsics_to_poses(R_w2c, T_w2c):
    R_w2c = _as_numpy(R_w2c).reshape(-1, 3, 3).astype(np.float32)
    T_w2c = _as_numpy(T_w2c).reshape(-1, 3).astype(np.float32)
    R_c2w = np.transpose(R_w2c, (0, 2, 1))
    centers = -np.einsum("nij,nj->ni", R_c2w, T_w2c)
    return centers, R_c2w


def make_pseudo_camera_poses(
    target_points,
    side_offset=0.35,
    up_offset=0.22,
    back_offset=0.8,
):
    target_points = _as_numpy(target_points).reshape(-1, 3).astype(np.float32)
    if len(target_points) == 1:
        tangents = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    else:
        tangents = np.gradient(target_points, axis=0)
        tangents[0] = target_points[1] - target_points[0]
        tangents[-1] = target_points[-1] - target_points[-2]
        tangents = _normalize(tangents)

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    side_dirs = np.cross(world_up[None], tangents)
    degenerate = np.linalg.norm(side_dirs, axis=1) < 1e-6
    side_dirs[degenerate] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    side_dirs = _normalize(side_dirs)

    centers = (
        target_points
        + side_dirs * side_offset
        + world_up[None] * up_offset
        - tangents * back_offset
    )

    forward = _normalize(target_points - centers)
    right = np.cross(forward, world_up[None])
    degenerate = np.linalg.norm(right, axis=1) < 1e-6
    right[degenerate] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right = _normalize(right)
    up = _normalize(np.cross(right, forward))

    rotations = np.stack([right, up, forward], axis=-1)
    return centers, rotations


def _prepare_images(
    images,
    indices=None,
    thumb_size=88,
    border=2,
    border_value=255,
    rotation_degrees=None,
):
    if indices is None:
        selected = images
    else:
        selected = [images[i] for i in indices]

    if rotation_degrees is None:
        rotation_degrees = [0.0] * len(selected)
    else:
        rotation_degrees = list(rotation_degrees)
        if len(rotation_degrees) != len(selected):
            raise ValueError("rotation_degrees must match the number of selected images")

    processed = []
    for image, rot in zip(selected, rotation_degrees):
        image = _as_numpy(image)
        if image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
            image = np.moveaxis(image, 0, -1)
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=-1)
        if image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)
        if image.shape[-1] == 4:
            image = image[..., :3]
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255.0).clip(0, 255)
            image = image.astype(np.uint8)

        h, w = image.shape[:2]
        scale = thumb_size / max(h, w)
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))
        yy = np.linspace(0, h - 1, new_h).round().astype(int)
        xx = np.linspace(0, w - 1, new_w).round().astype(int)
        thumb = image[yy][:, xx]
        canvas = np.zeros(
            (new_h + border * 2, new_w + border * 2, 4),
            dtype=np.uint8,
        )
        canvas[..., :3] = border_value
        canvas[..., 3] = 0
        canvas[border:-border, border:-border, :3] = thumb
        canvas[border:-border, border:-border, 3] = 255
        canvas[:border, :, 3] = 255
        canvas[-border:, :, 3] = 255
        canvas[:, :border, 3] = 255
        canvas[:, -border:, 3] = 255
        if abs(float(rot)) > 1e-3:
            canvas = np.asarray(
                Image.fromarray(canvas, mode="RGBA").rotate(
                    float(rot),
                    resample=PIL_BICUBIC,
                    expand=True,
                    fillcolor=(255, 255, 255, 0),
                )
            )
        processed.append(canvas)
    return processed


def _rotate_in_plane(right, down, degrees):
    if abs(float(degrees)) < 1e-6:
        return right, down
    theta = np.deg2rad(float(degrees))
    c = np.cos(theta)
    s = np.sin(theta)
    right_new = right * c - down * s
    down_new = right * s + down * c
    return right_new, down_new


def _apply_camera_roll(rotation, degrees):
    rotation = np.asarray(rotation, dtype=np.float32)
    right = rotation[:, 0]
    down = rotation[:, 1]
    forward = rotation[:, 2]
    right, down = _rotate_in_plane(right, down, degrees)
    return np.stack([right, down, forward], axis=-1)


def _image_plane_corners(center, rotation, length=0.18, width=0.11, height=0.08, roll_degrees=0.0):
    center = np.asarray(center, dtype=np.float32)
    right = rotation[:, 0]
    down = rotation[:, 1]
    forward = rotation[:, 2]
    right, down = _rotate_in_plane(right, down, roll_degrees)
    plane_center = center + forward * length
    corners = np.stack(
        [
            plane_center - right * width - down * height,
            plane_center + right * width - down * height,
            plane_center + right * width + down * height,
            plane_center - right * width + down * height,
        ],
        axis=0,
    )
    return corners


def _draw_image_plane(ax, image, corners):
    image = np.asarray(image)
    if image.dtype != np.float32:
        image = image.astype(np.float32) / 255.0

    h, w = image.shape[:2]
    top_left, top_right, bottom_right, bottom_left = corners

    u = np.linspace(0.0, 1.0, w + 1, dtype=np.float32)
    v = np.linspace(0.0, 1.0, h + 1, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    grid = (
        top_left[None, None] * (1 - uu[..., None]) * (1 - vv[..., None])
        + top_right[None, None] * uu[..., None] * (1 - vv[..., None])
        + bottom_left[None, None] * (1 - uu[..., None]) * vv[..., None]
        + bottom_right[None, None] * uu[..., None] * vv[..., None]
    )

    ax.plot_surface(
        grid[..., 0],
        grid[..., 1],
        grid[..., 2],
        rstride=1,
        cstride=1,
        facecolors=image,
        shade=False,
        antialiased=False,
    )


def _draw_frustum(ax, center, corners, color="0.2", lw=1.4):
    for corner in corners:
        ax.plot(
            [center[0], corner[0]],
            [center[1], corner[1]],
            [center[2], corner[2]],
            color=color,
            lw=lw,
        )
    loop = np.concatenate([corners, corners[:1]], axis=0)
    ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], color=color, lw=lw)


def _add_axes_marker(ax, center, rotation, axis_length=0.18, axis_lw=2.2):
    axis_colors = ("#e41a1c", "#4daf4a", "#377eb8")
    for axis_id, color in enumerate(axis_colors):
        axis_vec = rotation[:, axis_id]
        ax.quiver(
            center[0],
            center[1],
            center[2],
            axis_vec[0],
            axis_vec[1],
            axis_vec[2],
            color=color,
            length=axis_length,
            normalize=True,
            arrow_length_ratio=0.28,
            linewidths=axis_lw,
            pivot="tail",
        )


def _set_equal_3d_bounds(ax, points, pad_ratio=0.18):
    points = np.asarray(points, dtype=np.float32)
    xyz_min = points.min(axis=0)
    xyz_max = points.max(axis=0)
    center = (xyz_min + xyz_max) * 0.5
    span = np.max(xyz_max - xyz_min)
    span = max(float(span), 1e-3)
    radius = span * (0.5 + pad_ratio)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


@dataclass
class CameraMotionFigureArtists:
    fig: object
    ax: object
    frame_indices: np.ndarray
    camera_centers: np.ndarray
    camera_rotations: np.ndarray


def plot_camera_motion_figure(
    images,
    camera_centers,
    camera_rotations,
    path_points=None,
    frame_indices=None,
    image_rotation_degrees=None,
    thumb_zoom=0.42,
    thumb_size=92,
    axis_length=0.24,
    frustum_length=0.2,
    frustum_width=0.16,
    frustum_height=0.12,
    path_color="#d62728",
    figsize=(7.5, 2.6),
    elev=18,
    azim=-62,
    show_path=True,
):
    import matplotlib.pyplot as plt

    camera_centers = _as_numpy(camera_centers).reshape(-1, 3).astype(np.float32)
    camera_rotations = _as_numpy(camera_rotations).reshape(-1, 3, 3).astype(np.float32)
    if len(camera_centers) != len(camera_rotations):
        raise ValueError("camera_centers and camera_rotations must have the same length")

    if frame_indices is None:
        frame_indices = np.arange(len(camera_centers), dtype=int)
    else:
        frame_indices = np.asarray(frame_indices, dtype=int)

    thumbs = _prepare_images(
        images,
        indices=frame_indices,
        thumb_size=thumb_size,
        rotation_degrees=image_rotation_degrees,
    )
    if len(thumbs) != len(camera_centers):
        raise ValueError("images and camera pose selections must have the same length")

    if path_points is None:
        path_points = camera_centers
    else:
        path_points = _as_numpy(path_points).reshape(-1, 3).astype(np.float32)

    fig = plt.figure(figsize=figsize, dpi=200)
    ax = fig.add_subplot(111, projection="3d")

    if show_path and len(path_points) > 1:
        ax.plot(
            path_points[:, 0],
            path_points[:, 1],
            path_points[:, 2],
            color=path_color,
            lw=3.0,
            alpha=0.95,
        )

    if image_rotation_degrees is None:
        image_rotation_degrees = np.zeros(len(thumbs), dtype=np.float32)
    else:
        image_rotation_degrees = np.asarray(image_rotation_degrees, dtype=np.float32)

    image_corners_list = []
    for image, center, rotation, roll_degrees in zip(
        thumbs, camera_centers, camera_rotations, image_rotation_degrees
    ):
        h, w = image.shape[:2]
        aspect = w / max(h, 1)
        width = frustum_width
        height = width / max(aspect, 1e-6) * 0.5
        height = max(height, frustum_height * 0.55)
        height = min(height, frustum_height * 1.35)
        corners = _image_plane_corners(
            center,
            rotation,
            length=frustum_length,
            width=width,
            height=height,
            roll_degrees=roll_degrees,
        )
        image_corners_list.append(corners)
        _draw_image_plane(ax, image, corners)
        _draw_frustum(ax, center, corners)
        _add_axes_marker(ax, center, rotation, axis_length=axis_length)

    bounds_points = np.concatenate(
        [path_points, camera_centers] + image_corners_list,
        axis=0,
    )
    _set_equal_3d_bounds(ax, bounds_points)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    return CameraMotionFigureArtists(
        fig=fig,
        ax=ax,
        frame_indices=frame_indices,
        camera_centers=camera_centers,
        camera_rotations=camera_rotations,
    )


def make_camera_motion_figure(
    images,
    root_positions,
    frame_indices=None,
    num_samples=5,
    start=None,
    end=None,
    path_points=None,
    side_offset=0.35,
    up_offset=0.22,
    back_offset=0.8,
    **plot_kwargs,
):
    root_positions = _as_numpy(root_positions).reshape(-1, 3).astype(np.float32)
    if frame_indices is None:
        frame_indices = sample_frame_indices(
            len(root_positions),
            num_samples=num_samples,
            start=start,
            end=end,
        )
    frame_indices = np.asarray(frame_indices, dtype=int)

    sampled_roots = root_positions[frame_indices]
    camera_centers, camera_rotations = make_pseudo_camera_poses(
        sampled_roots,
        side_offset=side_offset,
        up_offset=up_offset,
        back_offset=back_offset,
    )
    if path_points is None:
        path_points, _ = make_pseudo_camera_poses(
            root_positions,
            side_offset=side_offset,
            up_offset=up_offset,
            back_offset=back_offset,
        )

    return plot_camera_motion_figure(
        images=images,
        camera_centers=camera_centers,
        camera_rotations=camera_rotations,
        path_points=path_points,
        frame_indices=frame_indices,
        **plot_kwargs,
    )


def make_arc_camera_poses(
    num_cameras,
    radius=1.0,
    arc_degrees=90.0,
    start_degrees=-45.0,
    base_height=0.0,
    height_variation=0.08,
    focal_point=(0.0, 0.0, 0.0),
):
    num_cameras = int(num_cameras)
    if num_cameras <= 0:
        raise ValueError("num_cameras must be positive")

    focal_point = np.asarray(focal_point, dtype=np.float32)
    angles = np.deg2rad(
        np.linspace(start_degrees, start_degrees + arc_degrees, num_cameras)
    ).astype(np.float32)
    phase = np.linspace(0.0, np.pi, num_cameras, dtype=np.float32)

    centers = np.stack(
        [
            radius * np.cos(angles),
            np.full(num_cameras, base_height, dtype=np.float32)
            + height_variation * np.sin(phase),
            radius * np.sin(angles),
        ],
        axis=1,
    )

    forward = _normalize(focal_point[None] - centers)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up[None])
    degenerate = np.linalg.norm(right, axis=1) < 1e-6
    right[degenerate] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right = _normalize(right)
    up = _normalize(np.cross(right, forward))

    rotations = np.stack([right, up, forward], axis=-1)
    return centers, rotations


def make_shared_focus_camera_poses(
    num_cameras,
    width=1.6,
    depth_base=0.08,
    depth_variation=0.18,
    base_height=0.0,
    height_variation=0.05,
    focal_point=(0.0, 0.0, 0.9),
    roll_degrees=0.0,
):
    num_cameras = int(num_cameras)
    if num_cameras <= 0:
        raise ValueError("num_cameras must be positive")

    focal_point = np.asarray(focal_point, dtype=np.float32)
    t = np.linspace(-1.0, 1.0, num_cameras, dtype=np.float32)
    curve = 1.0 - t**2

    centers = np.stack(
        [
            0.5 * width * t,
            np.full(num_cameras, base_height, dtype=np.float32)
            + height_variation * curve,
            np.full(num_cameras, depth_base, dtype=np.float32)
            + depth_variation * curve,
        ],
        axis=1,
    )

    # Keep the image planes upright and only yaw them toward the shared focus point.
    forward = focal_point[None] - centers
    forward[:, 1] = 0.0
    degenerate = np.linalg.norm(forward, axis=1) < 1e-6
    forward[degenerate] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    forward = _normalize(forward)

    down = np.tile(np.array([0.0, -1.0, 0.0], dtype=np.float32), (num_cameras, 1))
    right = np.cross(forward, down)
    degenerate = np.linalg.norm(right, axis=1) < 1e-6
    right[degenerate] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right = _normalize(right)

    rotations = np.stack([right, down, forward], axis=-1)
    if np.isscalar(roll_degrees):
        rolls = np.full(num_cameras, float(roll_degrees), dtype=np.float32)
    else:
        rolls = np.asarray(roll_degrees, dtype=np.float32)
        if len(rolls) != num_cameras:
            raise ValueError("roll_degrees must be scalar or length num_cameras")
    rotations = np.stack(
        [_apply_camera_roll(rotations[i], rolls[i]) for i in range(num_cameras)],
        axis=0,
    )
    return centers, rotations


def make_stylized_camera_motion_figure(
    images,
    frame_indices=None,
    num_samples=5,
    start=None,
    end=None,
    radius=1.0,
    arc_degrees=90.0,
    start_degrees=-45.0,
    base_height=0.0,
    height_variation=0.08,
    focal_point=(0.0, -0.12, 0.0),
    path_radius=None,
    path_height=-0.03,
    path_height_variation=0.03,
    camera_roll_degrees=-32.0,
    image_rotation_span_degrees=0.0,
    **plot_kwargs,
):
    total_frames = len(images)
    if frame_indices is None:
        frame_indices = sample_frame_indices(
            total_frames,
            num_samples=num_samples,
            start=start,
            end=end,
        )
    frame_indices = np.asarray(frame_indices, dtype=int)

    width = radius * 1.7
    depth_base = radius * 0.08
    depth_variation = radius * 0.18
    shared_focal_point = (
        float(focal_point[0]),
        float(focal_point[1]),
        float(radius * 0.9 + focal_point[2]),
    )

    camera_centers, camera_rotations = make_shared_focus_camera_poses(
        num_cameras=len(frame_indices),
        width=width,
        depth_base=depth_base,
        depth_variation=depth_variation,
        base_height=base_height,
        height_variation=height_variation,
        focal_point=shared_focal_point,
        roll_degrees=camera_roll_degrees,
    )

    path_radius = radius if path_radius is None else float(path_radius)
    path_points, _ = make_shared_focus_camera_poses(
        num_cameras=max(64, len(frame_indices) * 16),
        width=path_radius * 1.7,
        depth_base=path_radius * 0.02,
        depth_variation=path_radius * 0.12,
        base_height=path_height,
        height_variation=path_height_variation,
        focal_point=shared_focal_point,
        roll_degrees=0.0,
    )

    image_rotation_degrees = np.linspace(
        image_rotation_span_degrees * 0.5,
        -image_rotation_span_degrees * 0.5,
        len(frame_indices),
        dtype=np.float32,
    )

    return plot_camera_motion_figure(
        images=images,
        camera_centers=camera_centers,
        camera_rotations=camera_rotations,
        path_points=path_points,
        frame_indices=frame_indices,
        image_rotation_degrees=image_rotation_degrees,
        **plot_kwargs,
    )


def launch_stylized_camera_motion_figure_editor(
    images,
    frame_indices=None,
    num_samples=5,
    start=None,
    end=None,
    save_path=None,
    **initial_kwargs,
):
    try:
        import ipywidgets as widgets
        import matplotlib.pyplot as plt
        from IPython.display import display
    except ImportError as exc:
        raise ImportError(
            "launch_stylized_camera_motion_figure_editor requires ipywidgets, matplotlib, and IPython"
        ) from exc

    if frame_indices is None:
        frame_indices = sample_frame_indices(
            len(images),
            num_samples=num_samples,
            start=start,
            end=end,
        )
    frame_indices = np.asarray(frame_indices, dtype=int)

    defaults = {
        "focal_point_x": 0.0,
        "focal_point_y": -0.12,
        "focal_point_z": 0.0,
        "radius": 1.0,
        "base_height": 0.00,
        "height_variation": 0.03,
        "path_height": -0.03,
        "path_height_variation": 0.01,
        "camera_roll_degrees": -32.0,
        "image_rotation_span_degrees": 0.0,
        "frustum_length": 0.14,
        "frustum_width": 0.34,
        "frustum_height": 0.24,
        "axis_length": 0.19,
        "thumb_size": 96,
        "fig_width": 6.2,
        "fig_height": 2.2,
        "elev": 12.0,
        "azim": -64.0,
    }
    defaults.update(initial_kwargs)

    controls = {
        "focal_point_x": widgets.FloatSlider(
            value=float(defaults["focal_point_x"]), min=-1.0, max=1.0, step=0.01, description="focus x"
        ),
        "focal_point_y": widgets.FloatSlider(
            value=float(defaults["focal_point_y"]), min=-1.0, max=1.0, step=0.01, description="focus y"
        ),
        "focal_point_z": widgets.FloatSlider(
            value=float(defaults["focal_point_z"]), min=-1.0, max=1.5, step=0.01, description="focus z"
        ),
        "radius": widgets.FloatSlider(
            value=float(defaults["radius"]), min=0.3, max=2.0, step=0.01, description="radius"
        ),
        "base_height": widgets.FloatSlider(
            value=float(defaults["base_height"]), min=-0.5, max=0.5, step=0.01, description="base y"
        ),
        "height_variation": widgets.FloatSlider(
            value=float(defaults["height_variation"]), min=0.0, max=0.4, step=0.005, description="cam arc y"
        ),
        "path_height": widgets.FloatSlider(
            value=float(defaults["path_height"]), min=-0.5, max=0.5, step=0.01, description="path y"
        ),
        "path_height_variation": widgets.FloatSlider(
            value=float(defaults["path_height_variation"]), min=0.0, max=0.2, step=0.005, description="path arc y"
        ),
        "camera_roll_degrees": widgets.FloatSlider(
            value=float(defaults["camera_roll_degrees"]), min=-90.0, max=90.0, step=1.0, description="cam roll"
        ),
        "image_rotation_span_degrees": widgets.FloatSlider(
            value=float(defaults["image_rotation_span_degrees"]), min=-120.0, max=120.0, step=1.0, description="img rot"
        ),
        "frustum_length": widgets.FloatSlider(
            value=float(defaults["frustum_length"]), min=0.02, max=0.5, step=0.01, description="depth"
        ),
        "frustum_width": widgets.FloatSlider(
            value=float(defaults["frustum_width"]), min=0.05, max=0.8, step=0.01, description="img width"
        ),
        "frustum_height": widgets.FloatSlider(
            value=float(defaults["frustum_height"]), min=0.05, max=0.6, step=0.01, description="img height"
        ),
        "axis_length": widgets.FloatSlider(
            value=float(defaults["axis_length"]), min=0.02, max=0.5, step=0.01, description="axis len"
        ),
        "thumb_size": widgets.IntSlider(
            value=int(defaults["thumb_size"]), min=24, max=256, step=4, description="thumb px"
        ),
        "fig_width": widgets.FloatSlider(
            value=float(defaults["fig_width"]), min=3.0, max=12.0, step=0.1, description="fig w"
        ),
        "fig_height": widgets.FloatSlider(
            value=float(defaults["fig_height"]), min=1.5, max=6.0, step=0.1, description="fig h"
        ),
        "elev": widgets.FloatSlider(
            value=float(defaults["elev"]), min=-90.0, max=90.0, step=1.0, description="elev"
        ),
        "azim": widgets.FloatSlider(
            value=float(defaults["azim"]), min=-180.0, max=180.0, step=1.0, description="azim"
        ),
    }

    params_text = widgets.Textarea(
        value="",
        description="params",
        layout=widgets.Layout(width="100%", height="180px"),
    )
    output = widgets.Output()

    def _render(
        focal_point_x,
        focal_point_y,
        focal_point_z,
        radius,
        base_height,
        height_variation,
        path_height,
        path_height_variation,
        camera_roll_degrees,
        image_rotation_span_degrees,
        frustum_length,
        frustum_width,
        frustum_height,
        axis_length,
        thumb_size,
        fig_width,
        fig_height,
        elev,
        azim,
    ):
        current_kwargs = {
            "focal_point": (focal_point_x, focal_point_y, focal_point_z),
            "radius": radius,
            "base_height": base_height,
            "height_variation": height_variation,
            "path_height": path_height,
            "path_height_variation": path_height_variation,
            "camera_roll_degrees": camera_roll_degrees,
            "image_rotation_span_degrees": image_rotation_span_degrees,
            "frustum_length": frustum_length,
            "frustum_width": frustum_width,
            "frustum_height": frustum_height,
            "axis_length": axis_length,
            "thumb_size": int(thumb_size),
            "figsize": (fig_width, fig_height),
            "elev": elev,
            "azim": azim,
        }

        params_text.value = (
            "make_stylized_camera_motion_figure(\n"
            f"    images=images,\n"
            f"    frame_indices=np.array({frame_indices.tolist()}),\n"
            f"    focal_point={current_kwargs['focal_point']},\n"
            f"    radius={radius:.2f},\n"
            f"    base_height={base_height:.2f},\n"
            f"    height_variation={height_variation:.3f},\n"
            f"    path_height={path_height:.2f},\n"
            f"    path_height_variation={path_height_variation:.3f},\n"
            f"    camera_roll_degrees={camera_roll_degrees:.1f},\n"
            f"    image_rotation_span_degrees={image_rotation_span_degrees:.1f},\n"
            f"    frustum_length={frustum_length:.2f},\n"
            f"    frustum_width={frustum_width:.2f},\n"
            f"    frustum_height={frustum_height:.2f},\n"
            f"    axis_length={axis_length:.2f},\n"
            f"    thumb_size={int(thumb_size)},\n"
            f"    figsize=({fig_width:.1f}, {fig_height:.1f}),\n"
            f"    elev={elev:.1f},\n"
            f"    azim={azim:.1f},\n"
            ")"
        )

        artists = make_stylized_camera_motion_figure(
            images=images,
            frame_indices=frame_indices,
            **current_kwargs,
        )
        if save_path is not None:
            artists.fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)

        with output:
            output.clear_output(wait=True)
            display(artists.fig)
            plt.close(artists.fig)

    controller = widgets.interactive_output(_render, controls)
    controller.layout.display = "none"

    controls_box = widgets.VBox(
        [
            widgets.HBox([controls["focal_point_x"], controls["focal_point_y"], controls["focal_point_z"]]),
            widgets.HBox([controls["radius"], controls["base_height"], controls["height_variation"]]),
            widgets.HBox([controls["path_height"], controls["path_height_variation"], controls["camera_roll_degrees"]]),
            widgets.HBox([controls["frustum_length"], controls["frustum_width"], controls["frustum_height"]]),
            widgets.HBox([controls["axis_length"], controls["thumb_size"], controls["image_rotation_span_degrees"]]),
            widgets.HBox([controls["fig_width"], controls["fig_height"], controls["elev"], controls["azim"]]),
        ]
    )

    ui = widgets.VBox([controls_box, output, params_text, controller])
    display(ui)
    return {
        "ui": ui,
        "controller": controller,
        "controls": controls,
        "output": output,
        "params_text": params_text,
        "frame_indices": frame_indices,
    }
