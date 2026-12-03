from pathlib import Path
import json
import numpy as np
import cv2
import torch
from pytorch3d.transforms import (
    axis_angle_to_matrix,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)

from factorized_hmr.utils.pylogger import Log
from factorized_hmr.datasets.imgfeat_motion.base_dataset import ImgfeatMotionDatasetBase
from factorized_hmr.utils.net_utils import repeat_to_max_len, repeat_to_max_len_dict, get_valid_mask
from factorized_hmr.utils.geo_transform import compute_cam_angvel, compute_cam_tvel, normalize_T_w2c
from factorized_hmr.network.hmr2.utils.preproc import crop_and_resize

class Uni3CAlignedDatasetV1(ImgfeatMotionDatasetBase):
    def __init__(
        self, 
        random = True,
        n_els = -1,
        load_image=True,
        image_crop_size=512,
        load_indices=[0],
        use_tvec=False,
    ):
        self.root = Path("inputs/uni3c_aligned")
        self.max_motion_frames = 120
        self.random = random
        self.n_els = n_els
        self.dataset_name = "UNI3C_SynthGenerated"
        self.load_image = load_image
        self.load_indices = [int(i) for i in load_indices]
        self.image_crop_size = image_crop_size
        self.use_tvec = use_tvec
        
        super().__init__()
        
    def _load_dataset(self):
        Log.info(f"[{self.dataset_name}] Loading from {str(self.root)} ...")
        
        self.indices = sorted([str(x.relative_to(self.root)) for x in self.root.glob("*/*")])
        if self.random:
            np.random.shuffle(self.indices)
        Log.info(f"[{self.dataset_name}] Loaded from {len(self.indices)} synthetic samples")

    def _load_aligned_images(self, mid, frame_indices, bbx_xys):
        if not self.load_image:
            return None
        if len(frame_indices) != len(bbx_xys):
            Log.info(f"[{self.dataset_name}] frame/bbx mismatch: {len(frame_indices)} vs {len(bbx_xys)} for {mid}")
            return None

        crops = []
        for frame_idx, bbx in zip(frame_indices, bbx_xys):
            input_path = self.root / f"{mid}/frames/{int(frame_idx):04d}.png"
            frame_bgr = cv2.imread(str(input_path))
            if frame_bgr is None:
                Log.info(f"[{self.dataset_name}] image not found/readable: {input_path}")
                return None
            frame = frame_bgr[..., ::-1]  # BGR -> RGB
            img_crop, _ = crop_and_resize(
                frame,
                bbx[:2].cpu().numpy(),
                float(bbx[2].item()),
                dst_size=self.image_crop_size,
                enlarge_ratio=1.0,
            )
            crops.append(img_crop)
        return torch.from_numpy(np.stack(crops))

    def _get_idx2meta(self):
        self.n_els = len(self.indices) if self.n_els == -1 else self.n_els
        self.idx2meta = {k: v for k, v in enumerate(self.indices[:self.n_els])}
        Log.info(f"[{self.dataset_name}] Using {len(self.idx2meta)} synthetic samples")

    def _resolve_load_indices(self, length):
        if length <= 0:
            return []
        resolved = []
        for i in self.load_indices:
            j = i if i >= 0 else length + i
            j = max(0, min(length - 1, j))
            resolved.append(int(j))
        return resolved

    def _load_data(self, idx):
        mid = self.idx2meta[idx]
        batch = torch.load(self.root / f"{mid}/batch_meta.pt")
        cam_info = json.loads((self.root / f"{mid}/cam_info.json").read_text())
        batch['meta']['vid'] = self.root / f"{mid}/final.mp4"
        batch['T_w2c'] = torch.from_numpy(np.array(cam_info['extrinsic'])).float()
        del batch['index']
        # batch["_dinov3_mid"] = mid
        return batch
    
    def _process_data(self, data, idx):
        max_len = self.max_motion_frames
        length = data.get("length", 120)
        
        # mid = data.get("_dinov3_mid", "")
        clip_len = int(data.get("length", data["bbx_xys"].shape[0]))
        rel_indices = self._resolve_load_indices(clip_len)
        bbx_sel = (
            data["bbx_xys"][torch.as_tensor(rel_indices, dtype=torch.long)]
            if len(rel_indices) > 0
            else data["bbx_xys"][0:0]
        )
        # mid = self.idx2meta[idx]
        # image = self._load_aligned_images(mid, rel_indices, bbx_sel)
        # data["image"] = image
        # data["image_frame_indices"] = torch.as_tensor(rel_indices, dtype=torch.long)
        # data["f_dinov3_imgseq"], data["f_dinov3_frame"] = None, None
        # if "mask" not in data:
        data["mask"] = {
            "valid": get_valid_mask(max_len, length),
            "has_img_mask": get_valid_mask(max_len, length),
            "has_2d_mask": get_valid_mask(max_len, length),
            "has_cam_mask": get_valid_mask(max_len, length),
            "has_audio_mask": get_valid_mask(max_len, 0),
            "has_music_mask": get_valid_mask(max_len, 0),
            "2d_only": False,
            "vitpose": False,
            "bbx_xys": False,
            "f_imgseq": False,
            "spv_incam_only": False,
            "invalid_contact": False,
        }
        # data["mask"]["f_dinov3_imgseq"] = False
        
        if "T_w2c" not in data:
            R_linspace, t_linspace = data["meta"]["R_linspace"]
            rs_move = np.zeros((R_linspace.shape[1], R_linspace.shape[0]))
            for i in range(R_linspace.shape[0]):
                rs_move[:, i] = np.interp(R_linspace[i], np.array([0.0, 1.0]), x[:, i])
            R_move = rotation_6d_to_matrix(torch.from_numpy(rs_move).float())

        # if self.use_tvec and ("T_w2c" in data):
        normed_T_w2c = normalize_T_w2c(data["T_w2c"])
        noisy_normed_T_w2c = normed_T_w2c.clone()
        noisy_t_w2c = noisy_normed_T_w2c[:, :3, 3]
        rand_scale = min(max(0.1, torch.randn(1) + 3), 10)
        noisy_t_w2c = noisy_t_w2c / rand_scale
        noisy_normed_T_w2c[:, :3, 3] = noisy_t_w2c
        data["cam_angvel"] = compute_cam_angvel(normed_T_w2c[:, :3, :3])
        data["cam_tvel"] = compute_cam_tvel(normed_T_w2c[:, :3, 3])
        data["noisy_cam_tvel"] = compute_cam_tvel(noisy_normed_T_w2c[:, :3, 3])
        # else:
        #     data["cam_tvel"] = None
        #     data["noisy_cam_tvel"] = None
        
        data["smpl_params_c"] = repeat_to_max_len_dict(data["smpl_params_c"], max_len)
        data["smpl_params_w"] = repeat_to_max_len_dict(data["smpl_params_w"], max_len)
        data["R_c2gv"] = repeat_to_max_len(data["R_c2gv"], max_len)
        data["bbx_xys"] = repeat_to_max_len(data["bbx_xys"], max_len)
        data["K_fullimg"] = repeat_to_max_len(data["K_fullimg"], max_len)
        data["f_imgseq"] = repeat_to_max_len(data["f_imgseq"], max_len)
        data["kp2d"] = repeat_to_max_len(data["kp2d"], max_len)
        data["cam_angvel"] = repeat_to_max_len(data["cam_angvel"], max_len)
        data["cam_tvel"] = repeat_to_max_len(data["cam_tvel"], max_len)
        data["noisy_cam_tvel"] = repeat_to_max_len(data["noisy_cam_tvel"], max_len)
        # if "_dinov3_mid" in data:
        #     del data["_dinov3_mid"]
        if "f_dinov3_frame" in data:
            del data["f_dinov3_frame"]
        if "f_dinov3_imgseq" in data:
            del data["f_dinov3_imgseq"]
        return data