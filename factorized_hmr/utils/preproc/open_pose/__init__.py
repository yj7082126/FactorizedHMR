# Openpose
# Original from CMU https://github.com/CMU-Perceptual-Computing-Lab/openpose
# 2nd Edited by https://github.com/Hzzone/pytorch-openpose
# 3rd Edited by ControlNet
# 4th Edited by ControlNet (added face and correct hands)
# 5th Edited by ControlNet (Improved JSON serialization/deserialization, and lots of bug fixs)
# This preprocessor is licensed by CMU for non-commercial use only.


import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import warnings
from typing import List

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

from . import util
from .body import Body

def HWC3(x):
    assert x.dtype == np.uint8
    if x.ndim == 2:
        x = x[:, :, None]
    assert x.ndim == 3
    H, W, C = x.shape
    assert C == 1 or C == 3 or C == 4
    if C == 3:
        return x
    if C == 1:
        return np.concatenate([x, x, x], axis=2)
    if C == 4:
        color = x[:, :, 0:3].astype(np.float32)
        alpha = x[:, :, 3:4].astype(np.float32) / 255.0
        y = color * alpha + 255.0 * (1.0 - alpha)
        y = y.clip(0, 255).astype(np.uint8)
        return y

def resize_image(input_image, resolution):
    H, W, C = input_image.shape
    H = float(H)
    W = float(W)
    k = float(resolution) / min(H, W)
    H *= k
    W *= k
    H = int(np.round(H / 64.0)) * 64
    W = int(np.round(W / 64.0)) * 64
    img = cv2.resize(input_image, (W, H), interpolation=cv2.INTER_LANCZOS4 if k > 1 else cv2.INTER_AREA)
    return img

def draw_poses(poses: List[np.ndarray], H, W):
    """
    Draw body-only OpenPose detections stored as [J, 3] pixel-space arrays.
    """
    canvas = np.zeros(shape=(H, W, 3), dtype=np.uint8)
    for pose in poses:
        canvas = util.draw_bodypose(canvas, pose)
    return canvas
    
def draw_poses_from_smplx_output(joints, valids, height, width, 
                                 model_type='smplx', openpose_format='coco19', canvas=None):
    from factorized_hmr.utils.body_model.utils import smpl_to_openpose

    openpose_idx = smpl_to_openpose(model_type=model_type, use_hands=False, use_face=False,
                    use_face_contour=False, openpose_format=openpose_format)
    
    if canvas is None:
        canvas = np.zeros(shape=(height, width, 3), dtype=np.uint8)
    for i in range(len(joints)):
        joint = joints[i, openpose_idx][list(range(0,8))+list(range(9,19))]
        valid = valids[i, openpose_idx][list(range(0,8))+list(range(9,19))]
        keypoints = np.full((joint.shape[0], 3), np.nan, dtype=np.float32)
        keypoints[:, 2] = 0.0
        for j, (keypoint, is_valid) in enumerate(zip(joint, valid)):
            if not is_valid:
                continue
            keypoints[j, 0] = keypoint[0].item()
            keypoints[j, 1] = keypoint[1].item()
            keypoints[j, 2] = 1.0
        canvas = util.draw_bodypose(canvas, keypoints)
    return canvas        


class OpenposeDetector:
    def __init__(self, body_estimation):
        self.body_estimation = body_estimation

    @classmethod
    def from_pretrained(cls, pretrained_model_or_path, filename=None, cache_dir=None, local_files_only=False):

        if pretrained_model_or_path == "lllyasviel/ControlNet":
            filename = filename or "annotator/ckpts/body_pose_model.pth"
        else:
            filename = filename or "body_pose_model.pth"

        if os.path.isdir(pretrained_model_or_path):
            body_model_path = os.path.join(pretrained_model_or_path, filename)
        else:
            body_model_path = hf_hub_download(pretrained_model_or_path, filename, cache_dir=cache_dir, local_files_only=local_files_only)

        body_estimation = Body(body_model_path)
        return cls(body_estimation)

    def to(self, device):
        self.body_estimation.to(device)
        return self

    def detect_poses(self, oriImg, include_hand=False, include_face=False, scale=1.0) -> List[np.ndarray]:
        """
        Detect body poses and return one [J, 3] array per person in pixel coordinates.
        """
        if include_hand or include_face:
            raise NotImplementedError("Hand and face outputs were removed; OpenposeDetector now returns body keypoints only.")
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")

        oriImg = oriImg[:, :, ::-1].copy()
        if scale != 1.0:
            ori_h, ori_w = oriImg.shape[:2]
            resized = cv2.resize(oriImg, (max(1, int(round(ori_w * scale))), max(1, int(round(ori_h * scale)))))
            poses = self.body_estimation(resized)
            inv_scale = 1.0 / scale
            for pose in poses:
                valid = np.isfinite(pose[:, 0]) & np.isfinite(pose[:, 1])
                pose[valid, :2] *= inv_scale
            return poses

        return self.body_estimation(oriImg)

    def detect_poses_batch(self, oriImgs, include_hand=False, include_face=False, scale=1.0):
        """
        Detect body poses for a batch of same-sized frames.
        """
        if include_hand or include_face:
            raise NotImplementedError("Hand and face outputs were removed; OpenposeDetector now returns body keypoints only.")
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")

        batch = [img[:, :, ::-1].copy() for img in oriImgs]
        if scale != 1.0:
            resized_batch = []
            for img in batch:
                ori_h, ori_w = img.shape[:2]
                resized_batch.append(
                    cv2.resize(img, (max(1, int(round(ori_w * scale))), max(1, int(round(ori_h * scale)))))
                )
            batch = resized_batch

        poses_batch = self.body_estimation.__call_batch__(batch)
        if scale != 1.0:
            inv_scale = 1.0 / scale
            for poses in poses_batch:
                for pose in poses:
                    valid = np.isfinite(pose[:, 0]) & np.isfinite(pose[:, 1])
                    pose[valid, :2] *= inv_scale
        return poses_batch
        
    def __call__(self, input_image, detect_resolution=512, image_resolution=512, include_body=True, include_hand=False, include_face=False, hand_and_face=None, output_type="pil", **kwargs):
        if hand_and_face is not None:
            warnings.warn("hand_and_face is deprecated. Use include_hand and include_face instead.", DeprecationWarning)
            include_hand = hand_and_face
            include_face = hand_and_face

        if "return_pil" in kwargs:
            warnings.warn("return_pil is deprecated. Use output_type instead.", DeprecationWarning)
            output_type = "pil" if kwargs["return_pil"] else "np"
        if type(output_type) is bool:
            warnings.warn("Passing `True` or `False` to `output_type` is deprecated and will raise an error in future versions")
            if output_type:
                output_type = "pil"

        if not isinstance(input_image, np.ndarray):
            input_image = np.array(input_image, dtype=np.uint8)

        input_image = HWC3(input_image)
        input_image = resize_image(input_image, detect_resolution)
        H, W, C = input_image.shape
        
        poses = self.detect_poses(input_image, include_hand, include_face)
        canvas = draw_poses(poses if include_body else [], H, W)

        detected_map = canvas
        detected_map = HWC3(detected_map)
        
        img = resize_image(input_image, image_resolution)
        H, W, C = img.shape

        detected_map = cv2.resize(detected_map, (W, H), interpolation=cv2.INTER_LINEAR)

        if output_type == "pil":
            detected_map = Image.fromarray(detected_map)

        return detected_map
