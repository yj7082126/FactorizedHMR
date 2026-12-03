import os

import numpy as np
import torch
import wandb
from tqdm import tqdm

from factorized_hmr.utils.geo_transform import move_to_start_point_face_z
from factorized_hmr.utils.tools import wandb_run_exists
from factorized_hmr.utils.video_io_utils import get_writer
from factorized_hmr.utils.vis.renderer import (
    Renderer,
    get_global_cameras_static,
    get_ground_params_from_points,
)
from factorized_hmr.utils.geo.hmr_cam import create_camera_sensor


CRF = 23


def visualize_smpl_scene_mp4(
    vis_type, index, vid, v3d, gt_j3d, faces_smpl, J_regressor,
):
    verts_glob, _ = move_to_start_point_face_z(v3d, J_regressor)
    global_R, global_T, global_lights = get_global_cameras_static(verts_glob.cpu(), beta=2.0)
    vid_ = vid.replace("/", "_")
    fname = f"{index:03d}-{vid_}"
    if len(fname) > 100:
        fname = fname[:100]
    video_path = f"out/{vis_type}_video/{fname}.mp4"
    os.makedirs(os.path.dirname(video_path), exist_ok=True)

    length = verts_glob.shape[0]
    width, height = 512, 512
    _, _, K = create_camera_sensor(width, height, 24)
    renderer = Renderer(width, height, device="cuda", faces=faces_smpl, K=K, bin_size=0)
    scale, cx, cz = get_ground_params_from_points(verts_glob[:, 0], verts_glob)
    renderer.set_ground(scale * 1.5, cx, cz)
    color = torch.ones(3).float().cuda() * 0.8

    writer = get_writer(video_path, fps=30, crf=CRF)
    for i in range(length):
        cameras = renderer.create_camera(global_R[i], global_T[i])
        img = renderer.render_with_ground(verts_glob[[i]], color[None], cameras, global_lights)
        writer.write_frame(img)
    writer.close()

    if wandb_run_exists():
        return {f"{vis_type}/{fname}": wandb.Video(video_path)}
    return {}


def simple_render_mesh(render_dict):
    """Render an camera-space mesh, blank background"""
    width, height, focal_length = render_dict["whf"]
    faces = render_dict["faces"]
    verts = render_dict["verts"]

    renderer = Renderer(width, height, focal_length, device="cuda", faces=faces)
    outputs = []
    for i in tqdm(range(len(verts)), desc="Rendering"):
        img = renderer.render_mesh(verts[i].cuda(), colors=[0.8, 0.8, 0.8])
        outputs.append(img)
    outputs = np.stack(outputs, axis=0)
    return outputs


def simple_render_mesh_background(render_dict, VI=50, colors=[0.8, 0.8, 0.8]):
    """Render an camera-space mesh, blank background"""
    K = render_dict["K"]
    faces = render_dict["faces"]
    verts = render_dict["verts"]
    background = render_dict["background"]
    N_frames = len(verts)
    if len(background.shape) == 3:
        background = [background] * N_frames
    height, width = background[0].shape[:2]

    renderer = Renderer(width, height, device="cuda", faces=faces, K=K)
    outputs = []
    for i in tqdm(range(len(verts)), desc="Rendering"):
        img = renderer.render_mesh(
            verts[i].cuda(), colors=colors, background=background[i], VI=VI
        )
        outputs.append(img)
    outputs = np.stack(outputs, axis=0)
    return outputs
