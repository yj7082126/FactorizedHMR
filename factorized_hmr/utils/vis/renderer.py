from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image
from pytorch3d.structures import Meshes, Pointclouds
from pytorch3d.structures.meshes import join_meshes_as_scene

from factorized_hmr.utils.geo.hmr_cam import estimate_K, create_camera_sensor
from factorized_hmr.utils.geo_transform import apply_T_on_points, move_to_start_point_face_z
from factorized_hmr.utils.rotation_conversions import axis_angle_to_matrix
from factorized_hmr.utils.vis.cv2_utils import (
     draw_bbx_xys_on_image_batch, draw_bbx_xyxy_on_image_batch, 
     draw_kpts_with_conf_batch, draw_kpts_default_batch, draw_kpts_batch,
     draw_coco17_skeleton_batch, draw_openpose25_skeleton_batch,
     coco17_to_smplx21_batch
)
from factorized_hmr.utils.vis.renderer_tools import checkerboard_geometry
from factorized_hmr.utils.body_model import BodyModelSMPLH, BodyModelSMPLX

try:
    from pytorch3d.renderer import (
        Materials,
        MeshRasterizer,
        MeshRenderer,
        PerspectiveCameras,
        PointLights,
        RasterizationSettings,
        SoftPhongShader,
        TexturesVertex,
        PointsRasterizationSettings,
        PointsRasterizer,
        AlphaCompositor,
    )
    from pytorch3d.renderer.cameras import look_at_rotation

except ImportError:
    print("pytorch3d 3d renderer not loaded!")


colors_str_map = {
    "gray": [0.8, 0.8, 0.8],
    "green": [39, 194, 128],
}


def overlay_image_onto_background(image, mask, bbox, background):
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()

    out_image = background.copy()
    bbox = bbox[0].int().cpu().numpy().copy()
    roi_image = out_image[bbox[1] : bbox[3], bbox[0] : bbox[2]]

    roi_image[mask] = image[mask]
    out_image[bbox[1] : bbox[3], bbox[0] : bbox[2]] = roi_image

    return out_image


def update_intrinsics_from_bbox(K_org, bbox):
    device, dtype = K_org.device, K_org.dtype

    K = torch.zeros((K_org.shape[0], 4, 4)).to(device=device, dtype=dtype)
    K[:, :3, :3] = K_org.clone()
    K[:, 2, 2] = 0
    K[:, 2, -1] = 1
    K[:, -1, 2] = 1

    image_sizes = []
    for idx, bbox in enumerate(bbox):
        left, upper, right, lower = bbox
        cx, cy = K[idx, 0, 2], K[idx, 1, 2]

        new_cx = cx - left
        new_cy = cy - upper
        new_height = max(lower - upper, 1)
        new_width = max(right - left, 1)
        new_cx = new_width - new_cx
        new_cy = new_height - new_cy

        K[idx, 0, 2] = new_cx
        K[idx, 1, 2] = new_cy
        image_sizes.append((int(new_height), int(new_width)))

    return K, image_sizes


def perspective_projection(x3d, K, R=None, T=None):
    if R is not None:
        x3d = torch.matmul(R, x3d.transpose(1, 2)).transpose(1, 2)
    if T is not None:
        x3d = x3d + T.transpose(1, 2)

    x2d = torch.div(x3d, x3d[..., 2:])
    x2d = torch.matmul(K, x2d.transpose(-1, -2)).transpose(-1, -2)[..., :2]
    return x2d


def compute_bbox_from_points(X, img_w, img_h, scaleFactor=1.2):
    left = torch.clamp(X.min(1)[0][:, 0], min=0, max=img_w)
    right = torch.clamp(X.max(1)[0][:, 0], min=0, max=img_w)
    top = torch.clamp(X.min(1)[0][:, 1], min=0, max=img_h)
    bottom = torch.clamp(X.max(1)[0][:, 1], min=0, max=img_h)

    cx = (left + right) / 2
    cy = (top + bottom) / 2
    width = right - left
    height = bottom - top

    new_left = torch.clamp(cx - width / 2 * scaleFactor, min=0, max=img_w - 1)
    new_right = torch.clamp(cx + width / 2 * scaleFactor, min=1, max=img_w)
    new_top = torch.clamp(cy - height / 2 * scaleFactor, min=0, max=img_h - 1)
    new_bottom = torch.clamp(cy + height / 2 * scaleFactor, min=1, max=img_h)

    bbox = (
        torch.stack(
            (
                new_left.detach(),
                new_top.detach(),
                new_right.detach(),
                new_bottom.detach(),
            )
        )
        .int()
        .float()
        .T
    )

    return bbox


class Renderer:
    def __init__(
        self,
        width,
        height,
        focal_length=None,
        device="cuda",
        faces=None,
        K=None,
        bin_size=None,
    ):
        """set bin_size to 0 for no binning"""
        self.width = width
        self.height = height
        self.bin_size = bin_size
        assert (focal_length is not None) ^ (K is not None), (
            "focal_length and K are mutually exclusive"
        )

        self.device = device
        if faces is not None:
            if isinstance(faces, np.ndarray):
                faces = torch.from_numpy((faces).astype("int"))
            self.faces = faces.unsqueeze(0).to(self.device)

        self.initialize_camera_params(focal_length, K)
        self.lights = PointLights(device=device, location=[[0.0, 0.0, -10.0]])
        self.create_renderer()

    def create_renderer(self):
        self.rasterizer = MeshRasterizer(
            raster_settings=RasterizationSettings(
                image_size=self.image_sizes[0], 
                blur_radius=1e-5, bin_size=self.bin_size
            ),
        )
        self.shader = SoftPhongShader(
            device=self.device,
            lights=self.lights,
        )
        self.renderer = MeshRenderer(
            rasterizer=self.rasterizer,
            shader=self.shader,
        )

    def create_camera(self, R=None, T=None):
        if R is not None:
            self.R = R.clone().view(1, 3, 3).to(self.device)
        if T is not None:
            self.T = T.clone().view(1, 3).to(self.device)

        return PerspectiveCameras(
            device=self.device,
            R=self.R.mT,
            T=self.T,
            K=self.K_full,
            image_size=self.image_sizes,
            in_ndc=False,
        )

    def initialize_camera_params(self, focal_length, K):
        # Extrinsics
        self.R = (
            torch.diag(torch.tensor([1, 1, 1])).float().to(self.device).unsqueeze(0)
        )

        self.T = torch.tensor([0, 0, 0]).unsqueeze(0).float().to(self.device)

        # Intrinsics
        if K is not None:
            self.K = K.float().reshape(-1, 3, 3).to(self.device)
        else:
            assert focal_length is not None, "focal_length or K should be provided"
            self.K = (
                torch.tensor(
                    [
                        [focal_length, 0, self.width / 2],
                        [0, focal_length, self.height / 2],
                        [0, 0, 1],
                    ]
                )
                .float()
                .reshape(1, 3, 3)
                .to(self.device)
            )
        self.bboxes = torch.tensor([[0, 0, self.width, self.height]]).float()
        self.K_full, self.image_sizes = update_intrinsics_from_bbox(self.K, self.bboxes)
        self.cameras = self.create_camera()

    def set_intrinsic(self, K):
        self.K = K.reshape(1, 3, 3)

    def set_ground(self, length, center_x, center_z):
        device = self.device
        length, center_x, center_z = map(float, (length, center_x, center_z))
        v, f, vc, fc = map(
            torch.from_numpy,
            checkerboard_geometry(length=length, c1=center_x, c2=center_z, up="y"),
        )
        v, f, vc = v.to(device), f.to(device), vc.to(device)
        self.ground_geometry = [v, f, vc]

    def update_bbox(self, x3d, scale=2.0, mask=None):
        """Update bbox of cameras from the given 3d points

        x3d: input 3D keypoints (or vertices), (num_frames, num_points, 3)
        """

        if x3d.size(-1) != 3:
            x2d = x3d.unsqueeze(0)
        else:
            x2d = perspective_projection(
                x3d.unsqueeze(0), self.K, self.R, self.T.reshape(1, 3, 1)
            )

        if mask is not None:
            x2d = x2d[:, ~mask]

        bbox = compute_bbox_from_points(x2d, self.width, self.height, scale)
        self.bboxes = bbox

        self.K_full, self.image_sizes = update_intrinsics_from_bbox(self.K, bbox)
        self.cameras = self.create_camera()
        self.create_renderer()

    def reset_bbox(
        self,
    ):
        bbox = torch.zeros((1, 4)).float().to(self.device)
        bbox[0, 2] = self.width
        bbox[0, 3] = self.height
        self.bboxes = bbox

        self.K_full, self.image_sizes = update_intrinsics_from_bbox(self.K, bbox)
        self.cameras = self.create_camera()
        self.create_renderer()

    def project_points_to_full_image(self, points3d, cameras=None, world_space=False):
        if points3d.dim() == 2:
            points3d = points3d.unsqueeze(0)  # (1, J, 3)

        pts3d = points3d.to(self.device)
        cameras = self.cameras if cameras == None else cameras
        # PyTorch3D screen projection for current (cropped) camera/image_size
        # Output is in the cropped image coordinate system.
        pts_screen = cameras.transform_points_screen(
            pts3d, image_size=self.image_sizes
        )[..., :2]  # (N, J, 2)

        if world_space:
            pts_full = pts_screen
        else:
            # Match your render flip: torch.flip(image, [1, 2]) flips both y and x axes.
            pts_screen_flipped = pts_screen.clone()
            pts_screen_flipped[..., 0] = (self.width - 1) - pts_screen_flipped[..., 0]  # x
            pts_screen_flipped[..., 1] = (self.height - 1) - pts_screen_flipped[..., 1]  # y

            # Convert from cropped coords -> full-image coords by adding bbox top-left offset
            bbox = self.bboxes[0].int().to(self.device)  # (left, top, right, bottom)
            left, top = bbox[0], bbox[1]
            pts_full = pts_screen_flipped + torch.tensor([[[left, top]]], device=self.device)

        # Basic validity mask (optional but useful)
        z = cameras.transform_points(pts3d)[..., 2]  # camera-space z
        valid = (z > 1e-6)
        valid = valid & (pts_screen[..., 0] >= 0) & (pts_screen[..., 0] < self.width) & (pts_screen[..., 1] >= 0) & (pts_screen[..., 1] < self.height)

        return pts_full.detach().cpu(), valid.detach().cpu().to(dtype=torch.float32)

    def render_mesh(self, vertices, background=None, colors=[0.8, 0.8, 0.8], VI=50, 
                    faces=None, update_bbox=True, flip=True, return_mask=False, return_depth=False, 
                    *args, **kwargs):
        if update_bbox:
            self.update_bbox(vertices[::VI], scale=1.2)
        vertices = vertices.unsqueeze(0)

        if isinstance(colors, torch.Tensor):
            # per-vertex color
            verts_features = colors.to(device=vertices.device, dtype=vertices.dtype)
            colors = [0.8, 0.8, 0.8]
        else:
            if colors[0] > 1:
                colors = [c / 255.0 for c in colors]
            verts_features = (
                torch.tensor(colors)
                .reshape(1, 1, 3)
                .to(device=vertices.device, dtype=vertices.dtype)
            )
            verts_features = verts_features.repeat(1, vertices.shape[1], 1)
        textures = TexturesVertex(verts_features=verts_features)

        if faces is None:
            faces = self.faces
        mesh = Meshes(verts=vertices, faces=faces, textures=textures)

        materials = Materials(device=self.device, specular_color=(colors,), shininess=0)

        fragments = self.rasterizer(mesh, cameras=self.cameras)
        results = self.shader(fragments, mesh, cameras=self.cameras, materials=materials, lights=self.lights)

        if flip:
            results = torch.flip(results, [1, 2])
        image = results[0, ..., :3] * 255
        mask = results[0, ..., -1] > 1e-3
        depth = fragments.zbuf.min(dim=-1)[0][0]
        if flip:
            depth = torch.flip(depth, [0, 1])

        if background is None:
            background = np.ones((self.height, self.width, 3)).astype(np.uint8) * 255

        if update_bbox:
            bbox = self.bboxes
        else:
            bbox = torch.tensor([[0, 0, self.width, self.height]]).float().to(self.device)

        image = overlay_image_onto_background(image, mask, bbox, background.copy())
        mask_full = overlay_image_onto_background(
            mask.cpu().numpy().astype(np.uint8) * 255, mask, bbox, background.copy()[:, :, 0]
        )
        mask_full = (mask_full[...,None] / 255.).astype(np.float32)
        depth = overlay_image_onto_background(
            depth.cpu().numpy(), None, 
            bbox, np.ones((self.height, self.width)).astype(np.float32) * -1
        )

        self.reset_bbox()
        if return_mask:
            if return_depth:
                return image, mask_full, depth   
            return image, mask_full
        if return_depth:
            return image, depth
        return image
    
    def render_with_ground(
        self, verts, colors, cameras, lights, faces=None, opacity=1.0, *args, **kwargs
    ):
        """
        :param verts (N, V, 3), potential multiple people
        :param colors (N, 3) or (N, V, 3)
        :param faces (N, F, 3), optional, otherwise self.faces is used will be used
        """
        # Sanity check of input verts, colors and faces: (B, V, 3), (B, F, 3), (B, V, 3)
        N, V, _ = verts.shape
        if faces is None:
            faces = self.faces.clone().expand(N, -1, -1)
        else:
            assert len(faces.shape) == 3, "faces should have shape of (N, F, 3)"

        assert len(colors.shape) in [2, 3]
        if len(colors.shape) == 2:
            assert len(colors) == N, "colors of shape 2 should be (N, 3)"
            colors = colors[:, None]
        colors = colors.expand(N, V, -1)[..., :3]

        # (V, 3), (F, 3), (V, 3)
        gv, gf, gc = self.ground_geometry
        verts = list(torch.unbind(verts, dim=0)) + [gv]
        faces = list(torch.unbind(faces, dim=0)) + [gf]
        colors = list(torch.unbind(colors, dim=0)) + [gc[..., :3]]
        mesh = create_meshes(verts, faces, colors)

        materials = Materials(device=self.device, shininess=0)

        results = self.renderer(
            mesh, cameras=cameras, lights=lights, materials=materials
        )
        image = (results[0, ..., :3].cpu().numpy() * 255).astype(np.uint8)

        return image

    def render_with_ground_timeline(
        self, verts_list, colors, cameras, lights, faces=None, *args, **kwargs
    ):
        """
        :param verts (N, V, 3), potential multiple people
        :param colors (N, 3) or (N, V, 3)
        :param faces (N, F, 3), optional, otherwise self.faces is used will be used
        """
        # Sanity check of input verts, colors and faces: (B, V, 3), (B, F, 3), (B, V, 3)
        N, V, _ = verts_list[0].shape
        if faces is None:
            faces = self.faces.clone().expand(N, -1, -1)
        else:
            assert len(faces.shape) == 3, "faces should have shape of (N, F, 3)"
        final_img = Image.new("RGBA", (self.width, self.height))
        t_weights = torch.tensor([t / len(verts_list) for t in range(len(verts_list))])
        # t_weights = (t_weights) / torch.sum(t_weights)
        # import ipdb

        # ipdb.set_trace()
        # torch.save(
        #     {
        #         "verts_list": verts_list,
        #         "colors": colors,
        #         "cameras": cameras,
        #         "lights": lights,
        #         "faces": faces,
        #         "ground_geometry": self.ground_geometry,
        #     },
        #     "tmp.pth",
        # )
        for t, verts in enumerate(verts_list):
            N, V, _ = verts.shape

            assert len(colors.shape) in [2, 3]
            if len(colors.shape) == 2:
                assert len(colors) == N, "colors of shape 2 should be (N, 3)"
                colors = colors[:, None]
            colors = colors.expand(N, V, -1)[..., :3]

            # (V, 3), (F, 3), (V, 3)
            gv, gf, gc = self.ground_geometry
            verts = list(torch.unbind(verts, dim=0)) + [gv]
            faces_list = list(torch.unbind(faces, dim=0)) + [gf]
            colors_list = list(torch.unbind(colors, dim=0)) + [gc[..., :3]]
            mesh = create_meshes(verts, faces_list, colors_list)

            materials = Materials(device=self.device, shininess=0)
            results = self.renderer(
                mesh, cameras=cameras, lights=lights, materials=materials
            )
            # image = (results[0, ..., :3].cpu().numpy() * 255).astype(np.uint8)
            image = results[0, ..., :4].cpu().numpy() * 255
            image[..., 3] *= int(t_weights[t].item() * 255)
            image = image.astype(np.uint8)
            image = Image.fromarray(image, "RGBA")
            # image.putalpha(int(t_weights[t].item() * 255))
            final_img = Image.alpha_composite(final_img, image)
            # tmp_list.append(image)
        return final_img

class Renderer_Point:
    
    def __init__(self, width, height, K_fullimg, device='cuda'):
        self.width = width
        self.height = height
        self.K_fullimg = K_fullimg
        self.device = device

        raster_settings = PointsRasterizationSettings(
            image_size=(height, width), radius=0.008, points_per_pixel=8
        )
        self.rasterizer = PointsRasterizer(raster_settings=raster_settings)
        self.compositor = AlphaCompositor(background_color=[0, 0, 0])
        
    def create_camera(self, T_w2c_tmp, in_ndc=False):
        R = T_w2c_tmp[:, :3, :3]
        T = T_w2c_tmp[:, :3, 3]
        focal_length = torch.stack([self.K_fullimg[0, 0], self.K_fullimg[1, 1]], dim=0).unsqueeze(0)
        principal_point = torch.stack([self.K_fullimg[0, 2], self.K_fullimg[1, 2]], dim=0).unsqueeze(0)
        image_size = torch.tensor([[self.height, self.width]])

        cameras = PerspectiveCameras(
            focal_length=focal_length, 
            principal_point=principal_point,
            R=R, T=T, in_ndc=in_ndc, 
            image_size=image_size, 
            device=self.device
        )
        return cameras
    
    def create_point_cloud(self, points3d, colors, boundary_mask=None):
        """
        :param points3d (B, N, 3)
        :param colors (B, N, 3), in [0, 1]
        """
        if boundary_mask is not None:
            points3d = points3d[boundary_mask == False]
            colors = colors[boundary_mask == False]

        point_cloud = Pointclouds(
            points=[torch.tensor(points3d).to(self.device)], 
            features=[torch.tensor(colors).to(self.device, dtype=torch.float32)]
        )
        return point_cloud
    
    def __call__(self, point_cloud, camera):
        fragments = self.rasterizer(point_cloud, cameras=camera)
        r = self.rasterizer.raster_settings.radius
        dists2 = fragments.dists.permute(0, 3, 1, 2)
        render_rgba = self.compositor(
            fragments.idx.long().permute(0, 3, 1, 2),
            1 - dists2 / (r * r),
            point_cloud.features_packed().permute(1, 0),
            cameras=camera,
        )

        render_rgb = (render_rgba.permute(0, 2, 3, 1).detach().cpu().numpy() * 255).astype(np.uint8)[0]
        render_mask = (fragments.zbuf[0, ..., 0:1] == -1).float()
        render_mask = (render_mask * 255).cpu().numpy().astype(np.uint8)
        return render_rgb, render_mask

def create_meshes(verts, faces, colors):
    """
    :param verts (B, V, 3)
    :param faces (B, F, 3)
    :param colors (B, V, 3)
    """
    textures = TexturesVertex(verts_features=colors)
    meshes = Meshes(verts=verts, faces=faces, textures=textures)
    return join_meshes_as_scene(meshes)


def get_global_cameras(verts, device="cuda", distance=5, position=(-5.0, 5.0, 0.0)):
    """This always put object at the center of view"""
    positions = torch.tensor([position]).repeat(len(verts), 1)
    targets = verts.mean(1)

    directions = targets - positions
    directions = directions / torch.norm(directions, dim=-1).unsqueeze(-1) * distance
    positions = targets - directions

    rotation = look_at_rotation(positions, targets).mT
    translation = -(rotation @ positions.unsqueeze(-1)).squeeze(-1)

    lights = PointLights(device=device, location=[position])
    return rotation, translation, lights


def get_global_cameras_static(
    verts,
    beta=4.0,
    cam_height_degree=30,
    target_center_height=1.0,
    use_long_axis=False,
    vec_rot=45,
    device="cuda",
    *args, **kwargs
):
    L, V, _ = verts.shape

    # Compute target trajectory, denote as center + scale
    targets = verts.mean(1)  # (L, 3)
    targets[:, 1] = 0  # project to xz-plane
    target_center = targets.mean(0)  # (3,)
    target_scale, target_idx = torch.norm(targets - target_center, dim=-1).max(0)

    # a 45 degree vec from longest axis
    if use_long_axis:
        long_vec = targets[target_idx] - target_center  # (x, 0, z)
        long_vec = long_vec / torch.norm(long_vec)
        R = axis_angle_to_matrix(torch.tensor([0, np.pi / 4, 0])).to(long_vec)
        vec = R @ long_vec
    else:
        vec_rad = vec_rot / 180 * np.pi
        vec = torch.tensor([np.sin(vec_rad), 0, np.cos(vec_rad)]).float()
        vec = vec / torch.norm(vec)

    # Compute camera position (center + scale * vec * beta) + y=4
    target_scale = max(target_scale, 1.0) * beta
    position = target_center + vec * target_scale
    position[1] = (
        target_scale * np.tan(np.pi * cam_height_degree / 180) + target_center_height
    )

    # Compute camera rotation and translation
    positions = position.unsqueeze(0).repeat(L, 1)
    target_centers = target_center.unsqueeze(0).repeat(L, 1)
    target_centers[:, 1] = target_center_height
    rotation = look_at_rotation(positions, target_centers).mT
    translation = -(rotation @ positions.unsqueeze(-1)).squeeze(-1)

    lights = PointLights(device=device, location=[position.tolist()])
    return rotation, translation, lights


def get_global_cameras_static_v2(
    verts,
    beta=4.0,
    cam_height_degree=30,
    target_center_height=1.0,
    use_long_axis=False,
    vec_rot=45,
    device="cuda",
):
    L, V, _ = verts.shape

    # Compute target trajectory, denote as center + scale
    targets = verts.mean(1)  # (L, 3)
    targets[:, 1] = 0  # project to xz-plane
    target_center = targets.mean(0)  # (3,)
    target_scale, target_idx = torch.norm(targets - target_center, dim=-1).max(0)

    # a 45 degree vec from longest axis
    if use_long_axis:
        long_vec = targets[target_idx] - target_center  # (x, 0, z)
        long_vec = long_vec / torch.norm(long_vec)
        R = axis_angle_to_matrix(torch.tensor([0, np.pi / 4, 0])).to(long_vec)
        vec = R @ long_vec
    else:
        vec_rad = vec_rot / 180 * np.pi
        vec = torch.tensor([np.sin(vec_rad), 0, np.cos(vec_rad)]).float()
        vec = vec / torch.norm(vec)

    # Compute camera position (center + scale * vec * beta) + y=4
    target_scale = max(target_scale, 1.0) * beta
    position = target_center + vec * target_scale
    position[1] = (
        target_scale * np.tan(np.pi * cam_height_degree / 180) + target_center_height
    )

    # Compute camera rotation and translation
    # positions = position.unsqueeze(0).repeat(L, 1)
    # target_centers = target_center.unsqueeze(0).repeat(L, 1)
    target_center[1] = target_center_height
    # rotation = look_at_rotation(positions, target_centers).mT
    # translation = -(rotation @ positions.unsqueeze(-1)).squeeze(-1)

    # lights = PointLights(device=device, location=[position.tolist()])
    # return rotation, translation, lights
    up = torch.tensor([0, 1, 0])
    return position, target_center, up


def get_ground_params_from_points(root_points, vert_points):
    """xz-plane is the ground plane
    Args:
        root_points: (L, 3), to decide center
        vert_points: (L, V, 3), to decide scale
    """
    root_max = root_points.max(0)[0]  # (3,)
    root_min = root_points.min(0)[0]  # (3,)
    cx, _, cz = (root_max + root_min) / 2.0

    vert_max = vert_points.reshape(-1, 3).max(0)[0]  # (L, 3)
    vert_min = vert_points.reshape(-1, 3).min(0)[0]  # (L, 3)
    scale = (vert_max - vert_min)[[0, 2]].max()
    return float(scale), float(cx), float(cz)


class MainRenderer:
    def __init__(self):
        self.smpl = BodyModelSMPLH(
            model_path="inputs/checkpoints/body_models",
            model_type="smpl",
            gender="neutral",
            num_betas=10,
            create_body_pose=False,
            create_betas=False,
            create_global_orient=False,
            create_transl=False,
        ).cuda()

        self.smplx = BodyModelSMPLX(
            model_path="inputs/checkpoints/body_models",
            model_type="smplx",
            gender="neutral",
            num_pca_comps=12,
            flat_hand_mean=False,
        ).cuda()

        self.smplx2smpl = torch.load("factorized_hmr/utils/body_model/smplx2smpl_sparse.pt").cuda()
        self.J_regressor = torch.load("factorized_hmr/utils/body_model/smpl_neutral_J_regressor.pt").cuda()
        
        self.renderer_c_gt = None
        self.renderer_c_pred = None
        self.renderer_g = None
        
    def run_smpl(self, smplx_params, use_smplx=False):
        if smplx_params['body_pose'].shape[-1] == 69:
            results = self.smpl(**smplx_params)
            vertices = results.vertices.detach()
            joints = results.joints.detach()
        else:
            results = self.smplx(**smplx_params)
            if use_smplx == False:
                vertices = torch.stack(
                    [torch.matmul(self.smplx2smpl, v_) for v_ in results.vertices]
                ).detach()
            else:
                vertices = results.vertices.detach()
            joints = results.joints.detach()
        return vertices, joints
            
    def set_renderer(self, width, height, use_smplx=False, K_gt=None, K_pred=None, *args, **kwargs):
        self.W, self.H = width, height
        _, _, K_global = create_camera_sensor(self.W, self.H, 24)
        if K_gt is None:
            K_gt = estimate_K(self.W, self.H)
        else:
            if len(K_gt.shape) == 3:
                K_gt = K_gt[0]
        if K_pred is None:
            K_pred = estimate_K(self.W, self.H)
        else:
            if len(K_pred.shape) == 3:
                K_pred = K_pred[0]
        render_faces = self.smplx.faces if use_smplx else self.smpl.faces
        
        self.renderer_c_gt = Renderer(self.W, self.H, device="cuda", faces=render_faces, K=K_gt)
        self.renderer_c_pred = Renderer(self.W, self.H, device="cuda", faces=render_faces, K=K_pred)
        self.renderer_g = Renderer(self.W, self.H, device="cuda", faces=render_faces, K=K_global)

    def set_camera_vertices(self, smplx_params, use_smplx=False, *args, **kwargs):
        assert self.renderer_c_pred is not None, "Call set_renderer first to initialize renderers."
        vertices, joints = self.run_smpl(smplx_params, use_smplx=use_smplx)
        joints, valid = self.renderer_c_pred.project_points_to_full_image(joints)
        return vertices, joints

    def set_camera_from_global_vertices(self, smplx_params, T_w2c, use_smplx=True, *args, **kwargs):
        """Render camera-space vertices by first evaluating the mesh in world space.

        This matches the metric callbacks: build the mesh from world/global SMPL
        parameters, then transform vertices and joints with T_w2c.
        """
        assert self.renderer_c_pred is not None, "Call set_renderer first to initialize renderers."
        vertices_w, joints_w = self.run_smpl(smplx_params, use_smplx=use_smplx)

        T_w2c = T_w2c.to(vertices_w.device)
        vertices_c = apply_T_on_points(vertices_w, T_w2c)
        joints_c = apply_T_on_points(joints_w, T_w2c)
        joints_2d, valid = self.renderer_c_pred.project_points_to_full_image(joints_c)
        return vertices_w, vertices_c, joints_c, joints_2d, valid
    
    def set_global_vertices(self, smplx_params, use_smplx=False, *args, **kwargs):
        assert self.renderer_g is not None, "Call set_renderer first to initialize renderers."
        vertices, joints = self.run_smpl(smplx_params, use_smplx=use_smplx)

        vertices, joints = move_to_start_point_face_z(
            vertices.cpu(), self.J_regressor.cpu()
        )

        if kwargs.get("batch_type") == "raw":
            roll_pi = torch.diag(
                torch.tensor([-1.0, -1.0, 1.0], dtype=vertices.dtype)
            )
            vertices = torch.matmul(vertices, roll_pi)
            joints = torch.matmul(joints, roll_pi)

            ground_y = vertices[..., 1].amin()
            vertices[..., 1] -= ground_y
            joints[..., 1] -= ground_y

        global_R, global_T, global_lights = get_global_cameras_static(
            joints, *args, **kwargs
        )
        scale, cx, cz = get_ground_params_from_points(joints[:, 0], vertices)
        self.renderer_g.set_ground(scale * 1.5, cx, cz)
        return vertices, joints, (global_R, global_T, global_lights)
  
    def set_gt_vertices(self, smpl_params, T_w2c, use_smplx=False, *args, **kwargs):
        # gt_w_verts = self.smpl(**{k:v.cuda() for k,v in smpl_params.items()}).vertices    
        gt_w_verts, gt_w_joints = self.run_smpl(smpl_params, use_smplx=use_smplx)# (L, 6890, 3)
        gt_c_verts = apply_T_on_points(gt_w_verts, T_w2c.cuda())   # (L, 6890, 3)   
        gt_c_joints = apply_T_on_points(gt_w_joints, T_w2c.cuda())   # (L, 21, 3)
        # return gt_w_verts, gt_c_verts, gt_w_joints, gt_c_joints
        return gt_w_verts, gt_c_verts

    def get_raw_img(self, i, video_path, batch_type="raw", start_frame=0, plugin=None, *args, **kwargs):
        i += start_frame
        if batch_type == "raw":
            raw = Image.fromarray(iio.imread(video_path, plugin=plugin, index=i))  # (H, W, 3) RGB
        elif batch_type == "emdb":
            raw = Image.fromarray(iio.imread(video_path, plugin=plugin, index=int(i)))
            v_w, v_h = raw.size
            raw = raw.crop((0, 0, v_w // 2, v_h))
        elif batch_type == "3dpw":
            raw = Image.fromarray(iio.imread(video_path / f"image_{i:05d}.jpg"))
        elif batch_type == "rich":
            cam = Path(video_path).stem.split("_")[-1]
            images = sorted(list((video_path).glob(f"*_{cam}.jpeg")))
            raw = Image.fromarray(iio.imread(images[i]))
        return np.array(raw.resize((self.W, self.H)))
    
    def get_raw_annot_img(self, raw, bbx, kp, *args, **kwargs):
        raw_kp = np.array(raw).copy()
        if bbx.shape[-1] == 4:
            raw_kp = draw_bbx_xyxy_on_image_batch(bbx, [raw_kp], thickness=4)[0]
        else:
            raw_kp = draw_bbx_xys_on_image_batch(bbx, [raw_kp], thickness=4)[0]
            
        conf = torch.clamp((kp[...,  2] - 0.5) * 2, 0.0, 1.0)
        if kp.shape[-2] == 17:
            raw_kp = draw_coco17_skeleton_batch(
                [raw_kp[..., ::-1]], kp[..., :2], conf, thickness=4
            )[0][..., ::-1]
        elif kp.shape[-2] == 25:
            raw_kp = draw_openpose25_skeleton_batch(
                [raw_kp[..., ::-1]], kp
            )[0][..., ::-1]
        elif kp.shape[-2] == 21:
            raw_kp = draw_kpts_default_batch(
                [raw_kp[..., ::-1]], kp[..., :2], thickness=4
            )[0][..., ::-1]
        else:
            raw_kp = draw_kpts_with_conf_batch(
                [raw_kp[..., ::-1]], kp[..., :2], conf, thickness=4
            )[0][..., ::-1]      
        return raw_kp
        
    def get_cam_img(self, vert, background=None, colors=[0.8, 0.8, 0.8], render_for='pred', *args, **kwargs):
        if render_for == 'gt':
            img_cam = self.renderer_c_gt.render_mesh(vert.cuda(), background, colors=colors, *args, **kwargs)
        else:
            img_cam = self.renderer_c_pred.render_mesh(vert.cuda(), background, colors=colors, *args, **kwargs)
        return img_cam
    
    def get_global_img(self, vert, cameras, i, colors=[0.8, 0.8, 0.8], *args, **kwargs):
        cam = self.renderer_g.create_camera(cameras[0][i], cameras[1][i])
        verts = vert[[i]].cuda() if vert.dim() == 3 else vert[:, i].cuda()
        colors = torch.tensor([colors]).cuda() if len(colors) == 3 else torch.tensor(colors).cuda()
        img_pred_g = self.renderer_g.render_with_ground(
            verts, colors, cam, cameras[2], *args, **kwargs
        )
        return img_pred_g

    def get_cam_joints_img(self, joints_cam, i, render_type='pred', background=None, radius=5, *args, **kwargs):
        """Overlay body joints (camera-space) onto an image.

        joints_cam : (L, 21, 3) or (L, 63)  camera-space 3D joint positions,
                     e.g. pred_x[:, :, 126:].reshape(L, 21, 3)
        i          : frame index
        background : (H, W, 3) uint8 RGB; None → white canvas
        Returns    : (H, W, 3) uint8 RGB
        """
        if joints_cam.dim() == 4:
            joints_cam = joints_cam[0]
        if render_type == 'pred':
            assert self.renderer_c_pred is not None, "Call set_renderer first."
            pts, valid = self.renderer_c_pred.project_points_to_full_image(
                joints_cam[i : i + 1].cuda()
            )  # pts: (1, 21, 2) cpu float,  valid: (1, 21) cpu float
        else: #gt
            assert self.renderer_c_gt is not None, "Call set_renderer first."
            pts, valid = self.renderer_c_gt.project_points_to_full_image(
                joints_cam[i : i + 1].cuda()
            )  # pts: (1, 21, 2) cpu float,  valid: (1, 21) cpu float
            
        if background is None:
            background = np.ones((self.H, self.W, 3), dtype=np.uint8) * 255
        img_bgr = background[..., ::-1].copy()
        if pts.shape[-2] == 17:
            result = draw_coco17_skeleton_batch(
                [img_bgr], pts, thickness=radius
            )[0][..., ::-1]
        elif pts.shape[-2] == 25:
            result = draw_openpose25_skeleton_batch(
                [img_bgr], pts
            )[0][..., ::-1]
        elif pts.shape[-2] == 21:
            result = draw_kpts_default_batch(
                [img_bgr], pts, thickness=radius
            )[0][..., ::-1]
        else:
            result = draw_kpts_batch(
                [img_bgr], pts, thickness=radius
            )[0][..., ::-1]   
        return result

    def get_global_joints_img(self, joints_global_transformed, cameras, i, background=None, radius=5):
        """Overlay 21 body joints (world-space, pre-transformed) onto a global-view image.

        joints_global_transformed : (L, 21, 3) or (L, 63)  world joints after the
                                    same rigid transform applied by set_global_vertices
                                    (i.e. the joints output of move_to_start_point_face_z)
        cameras                   : (R, T, lights) tuple from set_global_vertices
        i                         : frame index
        background                : (H, W, 3) uint8 RGB; None → white canvas
        Returns                   : (H, W, 3) uint8 RGB
        """
        assert self.renderer_g is not None, "Call set_renderer first."
        if joints_global_transformed.dim() == 2:
            joints_global_transformed = joints_global_transformed.reshape(-1, 21, 3)
        cam = self.renderer_g.create_camera(cameras[0][i], cameras[1][i])
        pts, valid = self.renderer_g.project_points_to_full_image(
            joints_global_transformed[i : i + 1].cuda(), cameras=cam, world_space=True
        )  # pts: (1, 21, 2) cpu float,  valid: (1, 21) cpu float
        if background is None:
            background = np.ones((self.H, self.W, 3), dtype=np.uint8) * 255
        img_bgr = background[..., ::-1].copy()
        result = draw_kpts_with_conf_batch([img_bgr], pts, valid.float(), thickness=radius)[0]
        return result[..., ::-1]  # BGR → RGB
        
    def prepare_from_batch_outputs(
        self,
        batch,
        batch_type=None,
        *args, **kwargs
    ):
        # ── metadata ───────────────────────────────────────────────────────
        meta_render = batch['meta_render']
        if isinstance(meta_render, list):
            meta_render = meta_render[0]

        W, H = int(meta_render["width_height"][0]), int(meta_render["width_height"][1])

        kp2d    = meta_render.get("kp2d", None)     # (L, 17, 3)
        if kp2d is not None:
            kp2d = kp2d.cpu()
        bbx_xys = meta_render.get("bbx_xys", None)   # (L, 3)
        if bbx_xys is not None:
            bbx_xys = bbx_xys.cpu()
        K_gt = meta_render.get("K_target", meta_render["K"])
        K_pred = meta_render.get("K", estimate_K(W, H))
        #     K_render = K_target
        # else:
        #     K_render = meta_render.get("K", estimate_K(W, H))
        # if isinstance(K_pred, torch.Tensor):
        #     K_pred = K_pred.cuda()
            
        if 'frame_id' in meta_render:
            start_frame = meta_render['frame_id'][0]
        else:
            start_frame = 0

        # ── batch_type ─────────────────────────────────────────────────────
        name = meta_render["name"]
        if batch_type is None:
            if name.startswith("P"):
                batch_type = "emdb"
            elif "@" in name:
                batch_type = "rich"
            else:
                batch_type = "3dpw"

        # ── video path ─────────────────────────────────────────────────────
        video_path = None
        if batch_type == "emdb":
            category = name.split("_")[0]
            vname    = "_".join(name.split("_")[1:])
            video_path = Path("/data/datasets/emdb/") / f"{category}/{vname}/{name}_video.mp4"
        elif batch_type == "3dpw":
            vname      = "_".join(name.split("_")[:-1])
            video_path = Path("inputs/3DPW/origin/imageFiles") / vname
        elif batch_type == "rich":
            name = name.replace("@", "/")
            video_path = Path("/data/datasets/rich/") / name
        else:
            if meta_render.get("video_path", None) is not None:
                video_path = meta_render["video_path"]

        if 'smpl_params' in batch:
            if len(batch['smpl_params']['body_pose'].shape) > 2: 
                smpl_params={k: v[0] for k, v in batch['smpl_params'].items()}
            else:
                smpl_params=batch['smpl_params']
        else:
            smpl_params=None
      
        if 'gt_T_w2c' in batch:
            if len(batch['gt_T_w2c'].shape) > 3: 
                T_w2c=batch['gt_T_w2c'][0]
            else:
                T_w2c=batch['gt_T_w2c']
        else:
            T_w2c=None      
            
        render_kwargs = dict(
            width=W,
            height=H,
            batch_type=batch_type,
            video_path=video_path,
            start_frame=start_frame,
            kp2d=kp2d,
            bbx=bbx_xys,
            K_pred=K_pred,
            K_gt=K_gt,
            smpl_params=smpl_params,
            T_w2c=T_w2c
        )
        return render_kwargs
    
    def set_init(self, predict, elements, *args, **kwargs):
        self.elements = elements
        
        if len(set(elements).intersection(['cam', 'cam_raw'])) > 0:
            self.cam_verts, _ = self.set_camera_vertices(predict['pred_smpl_params_incam'], *args, **kwargs)
        if len(set(elements).intersection(['cam_gt', 'cam_gt_raw'])) > 0:
            self.gt_w_verts, self.gt_c_verts = self.set_gt_vertices(kwargs['smpl_params'], kwargs['T_w2c'])
        if len(set(elements).intersection(['cam_global', 'cam_global_raw'])) > 0:
            _kwargs = dict(kwargs)
            T_w2c = _kwargs.pop('T_w2c')
            _, self.vert_c_g, _, _, _ = self.set_camera_from_global_vertices(
                predict['pred_smpl_params_global'], T_w2c, *args, **_kwargs,
            )
        if len(set(elements).intersection(['global', 'global_w_gt', 'global_joints'])) > 0:
            self.pred_g_verts, _, self.pred_cameras = self.set_global_vertices(predict['pred_smpl_params_global'], *args, **kwargs)
        if len(set(elements).intersection(['global_gt', 'global_w_gt'])) > 0:
            self.gt_g_verts, _, self.gt_cameras = self.set_global_vertices(kwargs['smpl_params'], *args, **kwargs)
        if len(set(elements).intersection(['joints', 'cam_joints'])) > 0:
            self.joints_cam = predict.get('pred_joints_cam')
        if len(set(elements).intersection(['global_joints'])) > 0:
            self.joints_global = predict.get('pred_joints_global')


    def __call__(self, i, outputs=None, elements=None, width=None, height=None, 
                 *args, **kwargs):
        if isinstance(kwargs.get("K_gt", None), torch.Tensor) and kwargs["K_gt"].ndim > 2:
            kwargs["K_gt"] = kwargs["K_gt"].reshape(-1, 3, 3)[i : i + 1]
        if isinstance(kwargs.get("K_pred", None), torch.Tensor) and kwargs["K_pred"].ndim > 2:
            kwargs["K_pred"] = kwargs["K_pred"].reshape(-1, 3, 3)[i : i + 1]
            
        # if width is not None and height is not None:
        #     self.set_renderer(width, height, *args, **kwargs)
        if elements is not None and outputs is not None:
            self.set_init(outputs, elements, *args, **kwargs)
        elif elements is not None:
            self.elements = elements
            
        results = {}
        # if len(set(elements).intersection(['cam', 'cam_raw'])) > 0:
        #     cam_verts, _ = self.set_camera_vertices(predict['pred_smpl_params_incam'], *args, **kwargs)
        # if len(set(elements).intersection(['cam_gt', 'cam_gt_raw'])) > 0:
        #     gt_w_verts, gt_c_verts = self.set_gt_vertices(kwargs['smpl_params'], kwargs['T_w2c'])
        # if len(set(elements).intersection(['cam_global', 'cam_global_raw'])) > 0:
        #     _kwargs = dict(kwargs)
        #     T_w2c = _kwargs.pop('T_w2c')
        #     _, vert_c_g, _, _, _ = self.set_camera_from_global_vertices(
        #         predict['pred_smpl_params_global'], T_w2c, *args, **_kwargs,
        #     )
        # if len(set(elements).intersection(['global', 'global_w_gt', 'global_joints'])) > 0:
        #     pred_g_verts, _, pred_cameras = self.set_global_vertices(predict['pred_smpl_params_global'], *args, **kwargs)
        # if len(set(elements).intersection(['global_gt', 'global_w_gt'])) > 0:
        #     gt_g_verts, _, gt_cameras = self.set_global_vertices(kwargs['smpl_params'], *args, **kwargs)

        for k in self.elements:
            if k == 'raw':
                v = self.get_raw_img(i, *args, **kwargs)
            elif k == 'raw_annot':
                assert "bbx" in kwargs and "kp2d" in kwargs, "bbx and kp2d must be provided for raw_annot"
                raw = self.get_raw_img(i, *args, **kwargs)
                v = self.get_raw_annot_img(raw, kwargs['bbx'][i:i+1], kwargs['kp2d'][i:i+1])
            elif k == 'cam':
                v = self.get_cam_img(self.cam_verts[i], background=None, *args, **kwargs)
            elif k == 'cam_raw':
                raw = self.get_raw_img(i, *args, **kwargs)
                v = self.get_cam_img(self.cam_verts[i], background=raw, *args, **kwargs)
            elif k == 'cam_gt':
                v = self.get_cam_img(self.gt_c_verts[i], background=None, colors=[0.5, 0.8, 0.5], render_for='gt', *args, **kwargs)  
            elif k == 'cam_gt_raw':
                raw = self.get_raw_img(i, *args, **kwargs)
                v = self.get_cam_img(self.gt_c_verts[i], background=raw, colors=[0.5, 0.8, 0.5], render_for='gt', *args, **kwargs)  
            elif k == 'cam_global':
                v = self.get_cam_img(self.vert_c_g[i], background=None, *args, **kwargs)
            elif k == 'cam_global_raw':
                raw = self.get_raw_img(i, *args, **kwargs)
                v = self.get_cam_img(self.vert_c_g[i], background=raw, *args, **kwargs)
            elif k == 'global':
                v = self.get_global_img(self.pred_g_verts, self.pred_cameras, i, *args, **kwargs)
            elif k == 'global_gt':
                v = self.get_global_img(self.gt_g_verts, self.gt_cameras, i, colors=[0.5, 0.8, 0.5], *args, **kwargs)
            elif k == 'global_w_gt':
                v = self.get_global_img(
                    torch.cat([self.pred_g_verts[None], self.gt_g_verts[None]], dim=0), 
                    self.pred_cameras, 
                    i, colors=[[0.8, 0.8, 0.8], [0.5, 0.8, 0.5]], 
                *args, **kwargs)
            elif k == 'joints':
                v = self.get_cam_joints_img(self.joints_cam, i, *args, **kwargs) if self.joints_cam is not None else None
            elif k == 'cam_joints':
                raw = self.get_raw_img(i, *args, **kwargs)
                v = self.get_cam_joints_img(self.joints_cam, i, background=raw, *args, **kwargs) if self.joints_cam is not None else None
            elif k == 'cam_gt_joints':
                raw = self.get_raw_img(i, *args, **kwargs)
                v = self.get_cam_joints_img(self.joints_cam, i, render_type='gt', background=raw, *args, **kwargs) if self.joints_cam is not None else None
            elif k == 'global_joints':
                v = (
                    self.get_global_joints_img(self.joints_global, self.pred_cameras, i)
                    if self.joints_global is not None
                    else None
                )
            else:
                v = None
            results[k] = v

        return np.concatenate([results[k] for k in self.elements], axis=1), results
        
