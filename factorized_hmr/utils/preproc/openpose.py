import cv2
import numpy as np
import torch
from tqdm import tqdm

from factorized_hmr.utils.preproc.open_pose import OpenposeDetector
from factorized_hmr.utils.preproc.open_pose.body import Body


def crop_and_resize(img, bbx_xy, bbx_s, dst_size=256, enlarge_ratio=1.2):
    hs = bbx_s * enlarge_ratio / 2
    src = np.stack(
        [
            bbx_xy - hs,
            bbx_xy + np.array([hs, -hs]),
            bbx_xy,
        ]
    ).astype(np.float32)
    dst = np.array(
        [[0, 0], [dst_size - 1, 0], [dst_size / 2 - 0.5, dst_size / 2 - 0.5]],
        dtype=np.float32,
    )
    A = cv2.getAffineTransform(src, dst)
    img_crop = cv2.warpAffine(img, A, (dst_size, dst_size), flags=cv2.INTER_LINEAR)
    bbx_xys_final = np.array([*bbx_xy, bbx_s * enlarge_ratio], dtype=np.float32)
    return img_crop, bbx_xys_final


class OpenPoseExtractor:
    def __init__(
        self,
        ckpt_path="inputs/checkpoints/open_pose/body_25.pth",
        crop_size=256,
        tqdm_leave=True,
        device="cuda",
        batch_size=1,
        temporal_fill_missing=False,
        temporal_smooth_window=5,
    ):
        self.detector = OpenposeDetector(Body(ckpt_path)).to(device)
        self.crop_size = crop_size
        self.tqdm_leave = tqdm_leave
        self.batch_size = batch_size
        self.temporal_fill_missing = temporal_fill_missing
        self.temporal_smooth_window = temporal_smooth_window

    def _load_frames(self, video_path, img_ds=1.0, rotate=0, path_type="video", 
                     width=None, height=None, *args, **kwargs):
        if path_type == "video":
            from factorized_hmr.utils.video_io_utils import read_video_np

            frames = read_video_np(video_path, scale=img_ds, rotate=rotate)
        elif path_type == "image":
            frame = cv2.imread(str(video_path))[..., ::-1]
            frame = cv2.resize(frame, (0, 0), fx=img_ds, fy=img_ds)
            frames = frame[None]
        elif path_type == "np":
            assert isinstance(video_path, np.ndarray)
            frames = video_path
        else:
            raise ValueError(f"Unknown path_type: {path_type}")
        
        if 'EMDB' in str(video_path) or 'emdb' in str(video_path):
            frames = [frame[:, : frame.shape[1] // 2] for frame in frames]
        if width is not None and height is not None:
            frames = [cv2.resize(frame, (width, height)) for frame in frames]
        return frames

    def _select_best_pose(self, poses, bbx_xy=None, num_joints=25):
        if len(poses) == 0:
            out = np.full((num_joints, 3), np.nan, dtype=np.float32)
            out[:, 2] = 0.0
            return out

        if bbx_xy is not None:
            bbx_xy = np.asarray(bbx_xy, dtype=np.float32)
            pose_centers = []
            for pose in poses:
                valid = np.isfinite(pose[:, 0]) & np.isfinite(pose[:, 1]) & (pose[:, 2] > 0)
                if valid.any():
                    pose_centers.append(pose[valid, :2].mean(axis=0))
                else:
                    pose_centers.append(np.array([np.inf, np.inf], dtype=np.float32))
            dists = [np.linalg.norm(center - bbx_xy) for center in pose_centers]
            return poses[int(np.argmin(dists))].astype(np.float32)

        scores = [pose[:, 2].sum() for pose in poses]
        return poses[int(np.argmax(scores))].astype(np.float32)

    def _temporal_fill_xy(self, kp2d: torch.Tensor) -> torch.Tensor:
        """
        Fill missing x/y coordinates temporally per joint while preserving the
        original confidence values. Missing joints remain confidence 0 after
        filling.
        """
        if kp2d.numel() == 0:
            return kp2d

        arr = kp2d.detach().cpu().numpy().copy()
        num_frames, num_joints, num_channels = arr.shape
        if num_channels != 3:
            raise ValueError(f"Expected kp2d shape [F, J, 3], got {arr.shape}")

        conf = arr[..., 2].copy()
        xy = arr[..., :2]
        window = max(1, int(self.temporal_smooth_window))
        radius = window // 2

        for joint_idx in range(num_joints):
            joint_xy = xy[:, joint_idx]
            joint_conf = conf[:, joint_idx]
            valid = np.isfinite(joint_xy[:, 0]) & np.isfinite(joint_xy[:, 1]) & (joint_conf > 0)
            missing = ~valid

            if not missing.any():
                continue

            if valid.sum() == 0:
                joint_xy[missing] = 0.0
                xy[:, joint_idx] = joint_xy
                continue

            valid_idx = np.flatnonzero(valid)
            missing_idx = np.flatnonzero(missing)
            frame_idx = np.arange(num_frames)

            for dim in range(2):
                joint_xy[missing, dim] = np.interp(frame_idx[missing], valid_idx, joint_xy[valid, dim])

            if window > 1:
                smoothed = joint_xy.copy()
                for t in missing_idx:
                    lo = max(0, t - radius)
                    hi = min(num_frames, t + radius + 1)
                    smoothed[t] = joint_xy[lo:hi].mean(axis=0)
                joint_xy = smoothed

            xy[:, joint_idx] = joint_xy

        arr[..., :2] = xy
        arr[..., 2] = conf
        return torch.from_numpy(arr).to(device=kp2d.device, dtype=kp2d.dtype)

    @torch.no_grad()
    def extract(self, video_path, bbx_xys=None, batch_size=None, max_frames=None, scale=0.5, 
                *args, **kwargs):
        """
        Returns:
            kp2d: (F, 25, 3) torch.float32 in full-frame pixel coordinates
            bbx_xys_used: (F, 3) torch.float32 or None
        """
        frames = self._load_frames(video_path, *args, **kwargs)
        if max_frames is not None:
            frames = frames[:max_frames]

        # if bbx_xys is not None:
        #     frames_in, bbx_xys_used = self._crop_frames(frames, bbx_xys, img_ds=1.0)
        # else:
        #     frames_in = frames
        #     bbx_xys_used = None

        kp2d = []
        batch_size = max(1, int(batch_size if batch_size is not None else self.batch_size))
        iterator = range(0, len(frames), batch_size)
        for start in tqdm(iterator, desc="OpenPose", leave=self.tqdm_leave):
            end = min(start + batch_size, len(frames))
            frame_batch = frames[start:end]
            if len(frame_batch) == 1:
                batch_poses = [self.detector.detect_poses(frame_batch[0], scale=scale)]
            else:
                batch_poses = self.detector.detect_poses_batch(frame_batch, scale=scale)

            for offset, poses in enumerate(batch_poses):
                i = start + offset
                bbx_xy = None if bbx_xys is None else bbx_xys[i, :2]
                pose = self._select_best_pose(poses, bbx_xy=bbx_xy, num_joints=25)
                # if bbx_xys_used is not None:
                #     pose = self._uncrop_pose(pose, bbx_xys_used[i].numpy())
                kp2d.append(torch.from_numpy(pose))

        kp2d = torch.stack(kp2d, dim=0).float()
        if self.temporal_fill_missing:
            kp2d = self._temporal_fill_xy(kp2d)
        return kp2d
