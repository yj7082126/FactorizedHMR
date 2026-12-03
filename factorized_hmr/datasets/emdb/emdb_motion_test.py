
import torch
from torch.utils import data

from factorized_hmr import PROJ_ROOT
from factorized_hmr.utils.geo_transform import (
    compute_cam_angvel,
    compute_cam_tvel,
    normalize_T_w2c,
)
from factorized_hmr.utils.net_utils import get_valid_mask
from factorized_hmr.utils.pylogger import Log
from factorized_hmr.utils.rotation_conversions import matrix_to_axis_angle, quaternion_to_matrix
from factorized_hmr.utils.geo.flip_utils import flip_kp2d_coco17
from factorized_hmr.utils.geo.hmr_cam import estimate_K, resize_K

from .utils import EMDB1_NAMES, EMDB2_NAMES

VID_PRESETS = {1: EMDB1_NAMES, 2: EMDB2_NAMES}


def as_identity(R):
    is_I = matrix_to_axis_angle(R).norm(dim=-1) < 1e-5
    R[is_I] = torch.eye(3)[None].expand(is_I.sum(), -1, -1).to(R)
    return R


class EmdbSmplFullSeqDataset(data.Dataset):
    def __init__(self, split=1, flip_test=False, add_inpaint=False, torso_joint_idx=None):
        """
        split: 1 for EMDB-1, 2 for EMDB-2
        flip_test: if True, extra flip data will be returned
        add_inpaint: if True, inpainting fields will be added
        torso_joint_idx: index of the torso joint for inpainting
        """
        super().__init__()
        self.dataset_name = "EMDB"
        self.split = split
        self.add_inpaint = add_inpaint
        self.torso_joint_idx = torso_joint_idx
        self.dataset_id = f"EMDB_{split}"
        Log.info(f"[{self.dataset_name}] Full sequence, split={split}")

        # Load evaluation protocol from WHAM labels
        tic = Log.time()
        self.emdb_dir = PROJ_ROOT / "inputs/EMDB/hmr4d_support"
        # 'name', 'gender', 'smpl_params', 'mask', 'K_fullimg', 'T_w2c', 'bbx_xys', 'kp2d', 'features'
        self.labels = torch.load(self.emdb_dir / "emdb_vit_v4.pt")
        self.cam_traj = torch.load( self.emdb_dir / "emdb_dpvo_traj.pt")  # estimated with DPVO

        # Setup dataset index
        self.idx2meta = []
        for vid in VID_PRESETS[split]:
            seq_length = len(self.labels[vid]["mask"])
            self.idx2meta.append((vid, 0, seq_length))  # start=0, end=seq_length
        Log.info(f"[{self.dataset_name}] {len(self.idx2meta)} sequences. Elapsed: {Log.time() - tic:.2f}s")

        # If flip_test is enabled, we will return extra data for flipped test
        self.flip_test = flip_test
        if self.flip_test:
            Log.info(f"[{self.dataset_name}] Flip test enabled")

        self.use_gvhmr_trans = True
        self.gvhmr_cache = torch.load("inputs/GVHMR_outputs.pt")[self.dataset_id]
        
        
    def __len__(self):
        return len(self.idx2meta)

    def _load_data(self, idx):
        data = {}

        # [vid, start, end]
        vid, start, end = self.idx2meta[idx]
        length = end - start
        meta = {
            "dataset_id": self.dataset_id,
            "vid": vid,
            "vid-start-end": (start, end),
        }
        data.update({"meta": meta, "length": length})

        label = self.labels[vid]
        # smpl_params in world
        gender = label["gender"]
        smpl_params = label["smpl_params"]
        mask = label["mask"]
        mask_dict = {
            "valid": mask,
            "has_img_mask": get_valid_mask(length, length),
            "has_2d_mask": get_valid_mask(length, length),
            "has_cam_mask": get_valid_mask(length, length),
            "has_audio_mask": get_valid_mask(length, 0),
            "has_music_mask": get_valid_mask(length, 0),
            # "2d_only": False,
        }
        data.update({"smpl_params": smpl_params, "gender": gender, "mask": mask_dict})
        
        gvhmr_pred = self.gvhmr_cache[vid]  # overwrite smpl_params with GVHMR output for better cam traj estimation and flip test
        smplx_params_c = gvhmr_pred["pred_smpl_params_incam"]
        smplx_params_w = gvhmr_pred["pred_smpl_params_global"]
        data.update({'smpl_params_c': smplx_params_c, 'smpl_params_w': smplx_params_w})
        
        og_K_fullimg = label["K_fullimg"]  # We use estimated K
        width_height = (1440, 1920) if vid != "P0_09_outdoor_walk" else (720, 960)
        K_fullimg = estimate_K(*width_height)
        # T_w2c = label["T_w2c"]  # use GT camera trajectory
        gt_T_w2c = label["T_w2c"]
        data.update(
            {
                "K_fullimg": K_fullimg,
                # "T_w2c": T_w2c,
                # "scales": scales,
                # "mean_scale": mean_scale,
                "T_w2c": gt_T_w2c,
                "gt_T_w2c": gt_T_w2c,
            }
        )

        # R_w2c -> cam_angvel
        use_DPVO = False
        if use_DPVO:
            traj = self.cam_traj[data["meta"]["vid"]]  # (L, 7)
            R_w2c = quaternion_to_matrix(traj[:, [6, 3, 4, 5]]).mT  # (L, 3, 3)
            t_c2w = traj[:, :3]
        else:  # GT
            # L = data["T_w2c"].shape[0]
            norm_T_w2c = normalize_T_w2c(data["gt_T_w2c"])

            R_w2c = norm_T_w2c[:, :3, :3]
            t_w2c = norm_T_w2c[:, :3, 3]

            data["cam_angvel"] = compute_cam_angvel(R_w2c)  # (L, 6)
            data["cam_tvel"] = compute_cam_tvel(t_w2c)  # (L, 3)
            data["R_w2c"] = R_w2c

        # image bbx, features
        bbx_xys = label["bbx_xys"]
        f_imgseq = label["features"]
        kp2d = label["kp2d"]
        data.update({"bbx_xys": bbx_xys, "f_imgseq": f_imgseq, "kp2d": kp2d})

        # to render a video
        video_path = self.emdb_dir / f"videos/{vid}.mp4"
        frame_id = torch.where(mask)[0].long()
        resize_factor = 0.5
        width_height_render = torch.tensor(width_height) * resize_factor
        K_render = resize_K(K_fullimg, resize_factor)
        K_og_render = resize_K(og_K_fullimg, resize_factor)
        bbx_xys_render = bbx_xys * resize_factor
        kp2d_render = kp2d.clone()
        kp2d_render[..., :2] *= resize_factor
        
        data["meta_render"] = {
            "split": self.split, "name": vid,
            "video_path": str(video_path),
            "resize_factor": resize_factor,
            "frame_id": frame_id,
            "width_height": width_height_render.int(),
            "K_target": K_og_render,
            "K" : K_render,
            "bbx_xys": bbx_xys_render,
            "kp2d": kp2d_render,
            "R_cam_type": "DPVO" if use_DPVO else "GtGyro",
        }

        # if enable flip_test
        if self.flip_test:
            imgfeat_dir = self.emdb_dir / "imgfeats/emdb_flip"
            f_img_dict = torch.load(imgfeat_dir / f"{vid}.pt")

            flipped_bbx_xys = f_img_dict["bbx_xys"].float()  # (L, 3)
            flipped_features = f_img_dict["features"].float()  # (L, 1024)
            width = width_height[0]
            flipped_kp2d = flip_kp2d_coco17(kp2d, width)  # (L, 17, 3)

            R_flip_x = torch.tensor([[1, 0, 0], [0, -1, 0], [0, 0, -1]]).float()
            flipped_R_w2c = R_flip_x @ R_w2c.clone()
            flipped_t_w2c = (R_flip_x @ t_w2c.clone()[..., None])[..., 0]
            flipped_T_w2c = torch.eye(4)[None].repeat(length, 1, 1).to(flipped_R_w2c)
            flipped_T_w2c[:, :3, :3] = flipped_R_w2c
            flipped_T_w2c[:, :3, 3] = flipped_t_w2c

            data_flip = {
                "bbx_xys": flipped_bbx_xys,
                "f_imgseq": flipped_features,
                "kp2d": flipped_kp2d,
                "cam_angvel": compute_cam_angvel(flipped_R_w2c),
                "cam_tvel": compute_cam_tvel(flipped_t_w2c),
                "R_w2c": flipped_R_w2c,
            }

            flipped_K_fullimg = K_fullimg.clone()
            data_flip.update(
                {
                    "K_fullimg": flipped_K_fullimg,
                    "T_w2c": flipped_T_w2c,
                }
            )
            data["flip_test"] = data_flip

        return data

    def _process_data(self, data):
        length = data["length"]
        data["K_fullimg"] = data["K_fullimg"][None].repeat(length, 1, 1)
        return data

    def __getitem__(self, idx):
        data = self._load_data(idx)
        data = self._process_data(data)
        return data
