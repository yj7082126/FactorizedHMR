import cv2
import numpy as np
import math
import torch

from factorized_hmr.utils.wis3d_utils import get_colors_by_conf



def to_numpy(x):
    if isinstance(x, np.ndarray):
        return x.copy()
    elif isinstance(x, list):
        return np.array(x)
    return x.clone().cpu().numpy()


def draw_bbx_xys_on_image(bbx_xys, image, conf=True, color=(255, 178, 102), thickness=2):
    assert isinstance(bbx_xys, np.ndarray)
    assert isinstance(image, np.ndarray)
    image = image.copy()
    lu_point = (bbx_xys[:2] - bbx_xys[2:] / 2).astype(int)
    rd_point = (bbx_xys[:2] + bbx_xys[2:] / 2).astype(int)
    color = color if conf == True else (128, 128, 128)  # use provided color or gray
    image = cv2.rectangle(image, lu_point, rd_point, color, thickness=thickness)
    return image


def draw_bbx_xys_on_image_batch(bbx_xys_batch, image_batch, conf=None, color=(255, 178, 102), thickness=2):
    """conf: if provided, list of bool"""
    use_conf = conf is not None
    bbx_xys_batch = to_numpy(bbx_xys_batch)
    assert len(bbx_xys_batch) == len(image_batch)
    image_batch_out = []
    for i in range(len(bbx_xys_batch)):
        if use_conf:
            image_batch_out.append(draw_bbx_xys_on_image(bbx_xys_batch[i], image_batch[i], conf[i], color=color, thickness=thickness))
        else:
            image_batch_out.append(draw_bbx_xys_on_image(bbx_xys_batch[i], image_batch[i], color=color, thickness=thickness))
    return image_batch_out

def draw_bbx_xyxy_on_image(bbx_xys, image, conf=True, color=(255, 178, 102), thickness=2):
    bbx_xys = to_numpy(bbx_xys)
    image = to_numpy(image)
    color = (255, 178, 102) if conf else (128, 128, 128)  # orange or gray
    image = cv2.rectangle(
        image,
        (int(bbx_xys[0]), int(bbx_xys[1])),
        (int(bbx_xys[2]), int(bbx_xys[3])),
        color,
        2,
    )
    return image

def draw_bbx_xyxy_on_image_batch(bbx_xyxy_batch, image_batch, mask=None, conf=None, color=(255, 178, 102), thickness=2):
    """
    Args:
        conf: if provided, list of bool, mutually exclusive with mask
        mask: whether to draw, historically used
    """
    if mask is not None:
        assert conf is None
    if conf is not None:
        assert mask is None
    use_conf = conf is not None
    bbx_xyxy_batch = to_numpy(bbx_xyxy_batch)
    image_batch = to_numpy(image_batch)
    assert len(bbx_xyxy_batch) == len(image_batch)
    image_batch_out = []
    for i in range(len(bbx_xyxy_batch)):
        if use_conf:
            image_batch_out.append(draw_bbx_xyxy_on_image(bbx_xyxy_batch[i], image_batch[i], conf[i], color=color, thickness=thickness))
        else:
            if mask is None or mask[i]:
                image_batch_out.append(draw_bbx_xyxy_on_image(bbx_xyxy_batch[i], image_batch[i], color=color, thickness=thickness))
            else:
                image_batch_out.append(image_batch[i])
    return image_batch_out

def draw_kpts(frame, keypoints, color=(0, 255, 0), thickness=2):
    frame_ = frame.copy()
    for x, y in keypoints:
        cv2.circle(frame_, (int(x), int(y)), thickness, color, -1)
    return frame_

def draw_kpts_batch(frames, kp2d_batch, color=(0, 255, 0), thickness=2):
    """
    Args:
        kp2d_batch: (B, J, 2),
    """
    assert len(frames) == len(kp2d_batch)
    frames_ = []
    for i in range(len(frames)):
        frames_.append(draw_kpts(frames[i], kp2d_batch[i], color=color, thickness=thickness))
    return frames_

def draw_kpts_default(frame, kp2d, draw_limbs=True, thickness=2):
    """
    Draw 21 SMPL-X body joints (indices 1~21 if pelvis=0 is excluded) using
    a fixed OpenPose-like color palette based on joint index, not confidence.

    Args:
        frame:  (H, W, 3) BGR image
        kp2d:   (21, 2) or (21, 3), joint coordinates. Only first 2 dims are used.
                Assumed to correspond to SMPL-X joints:
                [left_hip, right_hip, spine1, left_knee, right_knee, spine2,
                 left_ankle, right_ankle, spine3, left_foot, right_foot, neck,
                 left_collar, right_collar, head, left_shoulder, right_shoulder,
                 left_elbow, right_elbow, left_wrist, right_wrist]
        thickness: circle radius if radius is None
        radius: explicit circle radius

    Returns:
        frame_: image with colored keypoints drawn
    """
    # OpenPose BODY_25 palette in RGB, Translated to 21 keypoints
    # This is the common per-joint palette used in OpenPose visualizations.

    colors_rgb = np.array([
        [  0,  85, 255],  # (0) 12 LHip
        [  0, 255, 170],  # (1) 9 RHip
        [255,   0,   0],  # (2) 8 MidHip (Spine1)
        [  0,   0, 255],  # (3) 13 LKnee
        [  0, 255, 255],  # (4) 10 RKnee
        [255,   0,   0],  # (5) 1 Neck   (Spine2)
        [ 85,   0, 255],  # (6) 14 LAnkle
        [  0, 170, 255],  # (7) 11 RAnkle
        [255,   0,   0],  # (8)  1 Neck   (Spine3)
        [ 85,   0, 255],  # (9) 19 LBigToe
        [  0, 170, 255],  # (10) 22 RBigToe
        [255,   0,   0],  # (11)  1 Neck
        [170, 255,   0],  # (12)  5 LShoulder
        [255,  85,   0],  # (13)  2 RShoulder
        [255,   0,  85],  # (14)  0 Nose
        [170, 255,   0],  # (15)  5 LShoulder
        [255,  85,   0],  # (16)  2 RShoulder
        [ 85, 255,   0],  # (17)  6 LElbow
        [255, 170,   0],  # (18)  3 RElbow
        [  0, 255,   0],  # (19)  7 LWrist
        [255, 255,   0],  # (20)  4 RWrist
    ], dtype=np.uint8)
    limb_seq = [
        (2, 5), (5, 8), (8, 11), (11, 14), # spine
        (8, 12), (12, 15), (15, 17), (17, 19), # left arm
        (8, 13), (13, 16), (16, 18), (18, 20), # right arm
        (2, 0), (0, 3), (3, 6), (6, 9), # left leg
        (2, 1), (1, 4), (4, 7), (7, 10), # right leg
    ]
    
    frame_ = frame.copy()
    for j in range(21):
        x, y = kp2d[j, :2]
        color = tuple(int(v) for v in colors_rgb[j][..., ::-1])
        if np.isnan(x) or np.isnan(y):
            continue
        cv2.circle(frame_, (int(x), int(y)), thickness, color, -1)
        
    if draw_limbs:
        for (j0, j1) in limb_seq:
            x0, y0 = kp2d[j0, :2]
            x1, y1 = kp2d[j1, :2]
            cur_frame = frame_.copy()

            if np.isnan(x0) or np.isnan(y0) or np.isnan(x1) or np.isnan(y1):
                continue
            Y = np.array([x0, x1])
            X = np.array([y0, y1])
            mX = np.mean(X)
            mY = np.mean(Y)
            length = np.hypot(X[0] - X[1], Y[0] - Y[1])
            angle = math.degrees(math.atan2(X[0] - X[1], Y[0] - Y[1]))

            polygon = cv2.ellipse2Poly(
                (int(mY), int(mX)), (int(length / 2), thickness),
                int(angle), 0, 360, 1
            )

            color = tuple(int(v) for v in colors_rgb[j1][..., ::-1])
            cv2.fillConvexPoly(cur_frame, polygon, color)
            frame_ = cv2.addWeighted(frame_, 0.4, cur_frame, 0.6, 0)
            
    return frame_

def draw_kpts_default_batch(frames, kp2d_batch, thickness=2):
    """
    Args:
        kp2d_batch: (B, J, 2),
    """
    assert len(frames) == len(kp2d_batch)
    frames_ = []
    for i in range(len(frames)):
        frames_.append(draw_kpts_default(frames[i], kp2d_batch[i], thickness=thickness))
    return frames_

def draw_kpts_with_conf(frame, kp2d, conf, thickness=2):
    """
    Args:
        kp2d: (J, 2),
        conf: (J,)
    """
    frame_ = frame.copy()
    conf = conf.reshape(-1)
    colors = get_colors_by_conf(conf)  # (J, 3)
    colors = colors[:, [2, 1, 0]].int().numpy().tolist()
    for j in range(kp2d.shape[0]):
        x, y = kp2d[j, :2]
        c = colors[j]
        cv2.circle(frame_, (int(x), int(y)), thickness, c, -1)
    return frame_

def draw_kpts_with_conf_batch(frames, kp2d_batch, conf_batch, thickness=2):
    """
    Args:
        kp2d_batch: (B, J, 2),
        conf_batch: (B, J)
    """
    assert len(frames) == len(kp2d_batch)
    assert len(frames) == len(conf_batch)
    frames_ = []
    for i in range(len(frames)):
        frames_.append(draw_kpts_with_conf(frames[i], kp2d_batch[i], conf_batch[i], thickness))
    return frames_

def draw_coco17_skeleton(img, keypoints, conf_thr=0, thickness=6):
    use_conf_thr = True if keypoints.shape[1] == 3 else False
    img = img.copy()
    # fmt:off
    coco_skel = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]]
    # fmt:on
    for bone in coco_skel:
        if use_conf_thr:
            kp1 = keypoints[bone[0]][:2].astype(int)
            kp2 = keypoints[bone[1]][:2].astype(int)
            kp1_c = keypoints[bone[0]][2]
            kp2_c = keypoints[bone[1]][2]
            if kp1_c > conf_thr and kp2_c > conf_thr:
                img = cv2.line(img, (kp1[0], kp1[1]), (kp2[0], kp2[1]), (0, 255, 0), thickness // 2)
            if kp1_c > conf_thr:
                img = cv2.circle(img, (kp1[0], kp1[1]), thickness, (0, 255, 0), -1)
            if kp2_c > conf_thr:
                img = cv2.circle(img, (kp2[0], kp2[1]), thickness, (0, 255, 0), -1)

        else:
            kp1 = keypoints[bone[0]][:2].astype(int)
            kp2 = keypoints[bone[1]][:2].astype(int)
            img = cv2.line(img, (kp1[0], kp1[1]), (kp2[0], kp2[1]), (0, 255, 0), thickness // 2)
    return img

def draw_coco17_skeleton_batch(imgs, keypoints_batch, conf_thr=0, thickness=6):
    assert len(imgs) == len(keypoints_batch)
    keypoints_batch = to_numpy(keypoints_batch)
    imgs_out = []
    for i in range(len(imgs)):
        imgs_out.append(draw_coco17_skeleton(imgs[i], keypoints_batch[i], conf_thr, thickness))
    return imgs_out


def draw_openpose25_skeleton(img, keypoints):
    keypoints = to_numpy(keypoints)
    img = to_numpy(img)

    if keypoints.shape[0] != 25 or keypoints.shape[1] not in (2, 3):
        raise ValueError(
            f"Expected keypoints of shape (25, 2) or (25, 3), got {tuple(keypoints.shape)}"
        )

    img = img.copy()
    use_conf = keypoints.shape[1] == 3
    stickwidth = 4
    point_radius = 4

    # Official OpenPose BODY_25 limb order and BGR palette, matching
    # factorized_hmr.utils.open_pose.util.draw_bodypose for 25-keypoint bodies.
    
    limb_seq = [[1,8],[1,2],[1,5],[2,3],[3,4],[5,6],[6,7],[8,9],[9,10],
                [10,11],[8,12],[12,13],[13,14],[1,0], [0,15],[15,17],[0,16],[16,18],\
                [14,19],[19,20],[14,21],[11,22], [22,23], [11,24]]
    # limb_seq = [
    #     [1,0],[1,2],[2,3],[3,4],[1,5],[5,6],[6,7],[1,8],[8,9],[9,10],\
    #     [10,11],[8,12],[12,13],[13,14],[0,15],[0,16],[15,17],[16,18],\
    #     [11,24],[11,22],[14,21],[14,19],[22,23],[19,20]]
    # limb_seq_colors = [
    #     [255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0], \
    #     [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], \
    #     [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85], [255,255,0], [255,255,85], [255,255,170],\
    #     [255,255,255],[170,255,255],[85,255,255],[0,255,255]
    # ]
    colors_rgb = np.array([
        [255, 0, 85], [255, 0, 0], 
        [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0], 
        [255, 0, 0], 
        [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], 
        [255, 0, 170], [170, 0, 255], [255, 0, 255], [85, 0, 255], 
        [0, 0, 255], [0, 0, 255], [0, 0, 255], [0, 255, 255], [0, 255, 255], [0, 255, 255]
        ], 
        dtype=np.uint8)

    def is_valid(idx):
        x, y = keypoints[idx, :2]
        if not np.isfinite(x) or not np.isfinite(y):
            return False
        if use_conf and keypoints[idx, 2] <= 0:
            return False
        return True

    for limb_idx, (j0, j1) in enumerate(limb_seq):
        if not (is_valid(j0) and is_valid(j1)):
            continue

        x0, y0 = keypoints[j0, :2]
        x1, y1 = keypoints[j1, :2]
        cur_img = img.copy()

        Y = np.array([x0, x1], dtype=np.float32)
        X = np.array([y0, y1], dtype=np.float32)
        mX = np.mean(X)
        mY = np.mean(Y)
        length = np.hypot(X[0] - X[1], Y[0] - Y[1])
        angle = math.degrees(math.atan2(X[0] - X[1], Y[0] - Y[1]))
        polygon = cv2.ellipse2Poly(
            (int(mY), int(mX)),
            (int(length / 2), stickwidth),
            int(angle),
            0,
            360,
            1,
        )

        color = tuple(int(v * 0.6) for v in colors_rgb[j1][::-1])
        cv2.fillConvexPoly(cur_img, polygon, color)
        img = cv2.addWeighted(img, 0.4, cur_img, 0.6, 0)

    for j in range(25):
        if not is_valid(j):
            continue
        x, y = keypoints[j, :2]
        color = tuple(int(v) for v in colors_rgb[j][..., ::-1])
        cv2.circle(img, (int(x), int(y)), point_radius, color, thickness=-1)

    return img


def draw_openpose25_skeleton_batch(imgs, keypoints_batch):
    assert len(imgs) == len(keypoints_batch)
    keypoints_batch = to_numpy(keypoints_batch)
    imgs_out = []
    for i in range(len(imgs)):
        imgs_out.append(draw_openpose25_skeleton(imgs[i], keypoints_batch[i]))
    return imgs_out


def openpose25_to_smplx21_batch(openpose_kpts):
    if openpose_kpts.ndim != 4 or openpose_kpts.shape[-2:] != (25, 3):
        raise ValueError(
            f"Expected input of shape [B, T, 25, 3], got {tuple(openpose_kpts.shape)}"
        )

    B, T, _, _ = openpose_kpts.shape
    device = openpose_kpts.device
    dtype = openpose_kpts.dtype
    xy = openpose_kpts[..., :2]
    conf = openpose_kpts[..., 2:3]

    MIDHIP = 8
    NECK = 1
    LHIP, RHIP = 12, 9
    LKNE, RKNE = 13, 10
    LANK, RANK = 14, 11
    LSHO, RSHO = 5, 2
    LELB, RELB = 6, 3
    LWRI, RWRI = 7, 4
    NOSE = 0
    LBIGTOE, RBIGTOE = 19, 22

    pelvis_xy = xy[..., MIDHIP, :]
    pelvis_cf = conf[..., MIDHIP, :]
    neck_xy = xy[..., NECK, :]
    neck_cf = conf[..., NECK, :]

    spine1_xy = pelvis_xy + (neck_xy - pelvis_xy) / 3.0
    spine2_xy = pelvis_xy + 2.0 * (neck_xy - pelvis_xy) / 3.0
    spine1_cf = (pelvis_cf + neck_cf) / 2.0
    spine2_cf = spine1_cf
    spine3_xy = neck_xy
    spine3_cf = neck_cf

    lcollar_xy = xy[..., LSHO, :]
    rcollar_xy = xy[..., RSHO, :]
    lcollar_cf = conf[..., LSHO, :]
    rcollar_cf = conf[..., RSHO, :]
    head_xy = xy[..., NOSE, :]
    head_cf = conf[..., NOSE, :]

    smplx21 = torch.zeros((B, T, 21, 3), device=device, dtype=dtype)

    smplx21[..., 0, :] = openpose_kpts[..., LHIP, :]
    smplx21[..., 1, :] = openpose_kpts[..., RHIP, :]
    smplx21[..., 3, :] = openpose_kpts[..., LKNE, :]
    smplx21[..., 4, :] = openpose_kpts[..., RKNE, :]
    smplx21[..., 6, :] = openpose_kpts[..., LANK, :]
    smplx21[..., 7, :] = openpose_kpts[..., RANK, :]
    smplx21[..., 9, :] = openpose_kpts[..., LBIGTOE, :]
    smplx21[..., 10, :] = openpose_kpts[..., RBIGTOE, :]
    smplx21[..., 15, :] = openpose_kpts[..., LSHO, :]
    smplx21[..., 16, :] = openpose_kpts[..., RSHO, :]
    smplx21[..., 17, :] = openpose_kpts[..., LELB, :]
    smplx21[..., 18, :] = openpose_kpts[..., RELB, :]
    smplx21[..., 19, :] = openpose_kpts[..., LWRI, :]
    smplx21[..., 20, :] = openpose_kpts[..., RWRI, :]

    smplx21[..., 2, :2] = spine1_xy
    smplx21[..., 2, 2:3] = spine1_cf
    smplx21[..., 5, :2] = spine2_xy
    smplx21[..., 5, 2:3] = spine2_cf
    smplx21[..., 8, :2] = spine3_xy
    smplx21[..., 8, 2:3] = spine3_cf

    smplx21[..., 11, :2] = neck_xy
    smplx21[..., 11, 2:3] = neck_cf
    smplx21[..., 12, :2] = lcollar_xy
    smplx21[..., 12, 2:3] = lcollar_cf
    smplx21[..., 13, :2] = rcollar_xy
    smplx21[..., 13, 2:3] = rcollar_cf
    smplx21[..., 14, :2] = head_xy
    smplx21[..., 14, 2:3] = head_cf

    return smplx21


def openpose25_vis_to_smplx21_batch(openpose_vis):
    """
    Convert OpenPose-25 visibility mask to SMPL-X-21 visibility mask.

    Args:
        openpose_vis: Bool tensor of shape [B, T, 25]

    Returns:
        smplx_vis: Bool tensor of shape [B, T, 21]
    """
    if openpose_vis.ndim != 3 or openpose_vis.shape[-1] != 25:
        raise ValueError(
            f"Expected input of shape [B, T, 25], got {tuple(openpose_vis.shape)}"
        )
    if openpose_vis.dtype != torch.bool:
        openpose_vis = openpose_vis.bool()

    B, T, _ = openpose_vis.shape
    device = openpose_vis.device
    MIDHIP = 8
    NECK = 1
    LHIP, RHIP = 12, 9
    LKNE, RKNE = 13, 10
    LANK, RANK = 14, 11
    LSHO, RSHO = 5, 2
    LELB, RELB = 6, 3
    LWRI, RWRI = 7, 4
    NOSE = 0
    LBIGTOE, RBIGTOE = 19, 22

    pelvis_vis = openpose_vis[..., MIDHIP]
    neck_vis = openpose_vis[..., NECK]
    spine1_vis = pelvis_vis & neck_vis
    spine2_vis = pelvis_vis & neck_vis
    spine3_vis = neck_vis

    smplx_vis = torch.zeros((B, T, 21), device=device, dtype=torch.bool)
    smplx_vis[..., 0] = openpose_vis[..., LHIP]
    smplx_vis[..., 1] = openpose_vis[..., RHIP]
    smplx_vis[..., 2] = spine1_vis
    smplx_vis[..., 3] = openpose_vis[..., LKNE]
    smplx_vis[..., 4] = openpose_vis[..., RKNE]
    smplx_vis[..., 5] = spine2_vis
    smplx_vis[..., 6] = openpose_vis[..., LANK]
    smplx_vis[..., 7] = openpose_vis[..., RANK]
    smplx_vis[..., 8] = spine3_vis
    smplx_vis[..., 9] = openpose_vis[..., LBIGTOE]
    smplx_vis[..., 10] = openpose_vis[..., RBIGTOE]
    smplx_vis[..., 11] = neck_vis
    smplx_vis[..., 12] = openpose_vis[..., LSHO]
    smplx_vis[..., 13] = openpose_vis[..., RSHO]
    smplx_vis[..., 14] = openpose_vis[..., NOSE]
    smplx_vis[..., 15] = openpose_vis[..., LSHO]
    smplx_vis[..., 16] = openpose_vis[..., RSHO]
    smplx_vis[..., 17] = openpose_vis[..., LELB]
    smplx_vis[..., 18] = openpose_vis[..., RELB]
    smplx_vis[..., 19] = openpose_vis[..., LWRI]
    smplx_vis[..., 20] = openpose_vis[..., RWRI]

    return smplx_vis

def coco17_to_smplx21_batch(coco_kpts):

    if coco_kpts.ndim != 4 or coco_kpts.shape[-2:] != (17, 3):
        raise ValueError(
            f"Expected input of shape [B, T, 17, 3], got {tuple(coco_kpts.shape)}"
        )
    B, T, _, _ = coco_kpts.shape
    device = coco_kpts.device
    dtype = coco_kpts.dtype

    xy = coco_kpts[..., :2]
    conf = coco_kpts[..., 2:3]

    # COCO indices
    NOSE = 0
    LSHO, RSHO = 5, 6
    LELB, RELB = 7, 8
    LWRI, RWRI = 9, 10
    LHIP, RHIP = 11, 12
    LKNE, RKNE = 13, 14
    LANK, RANK = 15, 16

    # ===== proxies =====

    pelvis_xy = (xy[..., LHIP, :] + xy[..., RHIP, :]) / 2.0
    pelvis_cf = (conf[..., LHIP, :] + conf[..., RHIP, :]) / 2.0

    neck_xy = (xy[..., LSHO, :] + xy[..., RSHO, :]) / 2.0
    neck_cf = (conf[..., LSHO, :] + conf[..., RSHO, :]) / 2.0

    # spine (linear interpolation)
    spine1_xy = pelvis_xy + (neck_xy - pelvis_xy) / 3.0
    spine2_xy = pelvis_xy + 2.0 * (neck_xy - pelvis_xy) / 3.0

    spine1_cf = (pelvis_cf + neck_cf) / 2.0
    spine2_cf = spine1_cf

    # spine3 ~ neck base
    spine3_xy = neck_xy
    spine3_cf = neck_cf

    # collar ~ slightly above shoulder (just reuse shoulder)
    lcollar_xy = xy[..., LSHO, :]
    rcollar_xy = xy[..., RSHO, :]
    lcollar_cf = conf[..., LSHO, :]
    rcollar_cf = conf[..., RSHO, :]

    # head from nose
    head_xy = xy[..., NOSE, :]
    head_cf = conf[..., NOSE, :]

    # ===== output =====
    smplx21 = torch.zeros((B, T, 21, 3), device=device, dtype=dtype)

    # direct
    smplx21[..., 0, :] = coco_kpts[..., LHIP, :]
    smplx21[..., 1, :] = coco_kpts[..., RHIP, :]
    smplx21[..., 3, :] = coco_kpts[..., LKNE, :]
    smplx21[..., 4, :] = coco_kpts[..., RKNE, :]
    smplx21[..., 6, :] = coco_kpts[..., LANK, :]
    smplx21[..., 7, :] = coco_kpts[..., RANK, :]
    smplx21[..., 15, :] = coco_kpts[..., LSHO, :]
    smplx21[..., 16, :] = coco_kpts[..., RSHO, :]
    smplx21[..., 17, :] = coco_kpts[..., LELB, :]
    smplx21[..., 18, :] = coco_kpts[..., RELB, :]
    smplx21[..., 19, :] = coco_kpts[..., LWRI, :]
    smplx21[..., 20, :] = coco_kpts[..., RWRI, :]

    # spine
    smplx21[..., 2, :2] = spine1_xy
    smplx21[..., 2, 2:3] = spine1_cf

    smplx21[..., 5, :2] = spine2_xy
    smplx21[..., 5, 2:3] = spine2_cf

    smplx21[..., 8, :2] = spine3_xy
    smplx21[..., 8, 2:3] = spine3_cf

    # feet (proxy = ankle)
    smplx21[..., 9, :] = coco_kpts[..., LANK, :]
    smplx21[..., 10, :] = coco_kpts[..., RANK, :]

    # neck
    smplx21[..., 11, :2] = neck_xy
    smplx21[..., 11, 2:3] = neck_cf

    # collar
    smplx21[..., 12, :2] = lcollar_xy
    smplx21[..., 12, 2:3] = lcollar_cf

    smplx21[..., 13, :2] = rcollar_xy
    smplx21[..., 13, 2:3] = rcollar_cf

    # head
    smplx21[..., 14, :2] = head_xy
    smplx21[..., 14, 2:3] = head_cf
    return smplx21

def coco17_vis_to_smplx21_batch(coco_vis):
    """
    Convert COCO-17 visibility mask to SMPL-X-21 visibility mask.

    Args:
        coco_vis: Bool tensor of shape [B, T, 17]

    Returns:
        smplx_vis: Bool tensor of shape [B, T, 21]
    """
    if coco_vis.ndim != 3 or coco_vis.shape[-1] != 17:
        raise ValueError(
            f"Expected input of shape [B, T, 17], got {tuple(coco_vis.shape)}"
        )
    if coco_vis.dtype != torch.bool:
        coco_vis = coco_vis.bool()

    B, T, _ = coco_vis.shape
    device = coco_vis.device

    # COCO indices
    NOSE = 0
    LSHO, RSHO = 5, 6
    LELB, RELB = 7, 8
    LWRI, RWRI = 9, 10
    LHIP, RHIP = 11, 12
    LKNE, RKNE = 13, 14
    LANK, RANK = 15, 16

    # ===== proxies =====
    pelvis_vis = coco_vis[..., LHIP] & coco_vis[..., RHIP]
    neck_vis = coco_vis[..., LSHO] & coco_vis[..., RSHO]

    spine1_vis = pelvis_vis & neck_vis
    spine2_vis = pelvis_vis & neck_vis
    spine3_vis = neck_vis

    lcollar_vis = coco_vis[..., LSHO]
    rcollar_vis = coco_vis[..., RSHO]
    head_vis = coco_vis[..., NOSE]

    # ===== output =====
    smplx_vis = torch.zeros((B, T, 21), device=device, dtype=torch.bool)

    # direct
    smplx_vis[..., 0] = coco_vis[..., LHIP]
    smplx_vis[..., 1] = coco_vis[..., RHIP]
    smplx_vis[..., 3] = coco_vis[..., LKNE]
    smplx_vis[..., 4] = coco_vis[..., RKNE]
    smplx_vis[..., 6] = coco_vis[..., LANK]
    smplx_vis[..., 7] = coco_vis[..., RANK]
    smplx_vis[..., 15] = coco_vis[..., LSHO]
    smplx_vis[..., 16] = coco_vis[..., RSHO]
    smplx_vis[..., 17] = coco_vis[..., LELB]
    smplx_vis[..., 18] = coco_vis[..., RELB]
    smplx_vis[..., 19] = coco_vis[..., LWRI]
    smplx_vis[..., 20] = coco_vis[..., RWRI]

    # spine
    smplx_vis[..., 2] = spine1_vis
    smplx_vis[..., 5] = spine2_vis
    smplx_vis[..., 8] = spine3_vis

    # feet (proxy = ankle)
    smplx_vis[..., 9] = coco_vis[..., LANK]
    smplx_vis[..., 10] = coco_vis[..., RANK]

    # neck / collar / head
    smplx_vis[..., 11] = neck_vis
    smplx_vis[..., 12] = lcollar_vis
    smplx_vis[..., 13] = rcollar_vis
    smplx_vis[..., 14] = head_vis

    return smplx_vis
