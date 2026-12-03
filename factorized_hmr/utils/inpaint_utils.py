"""Shared utilities for inpainting datasets.

Defines the fixed torso mask and the helper that appends inpainting fields to
any dataset's return_data dict:

  known_body_pose : (max_len, 126) float  – 6D rotation, torso joints only
  observed_mask   : (max_len, 21)  float  – 1 = predict/supervise, 0 = given/overwrite
  given_params    : (max_len, 19)  float  – global_orient_r6d(6) + transl(3) + betas(10)

Coordinate system: world-space SMPL params are used for all datasets to keep
given_params consistent across training (AMASS/BEDLAM/H36M) and evaluation
(3DPW/EMDB/RICH).
"""

import torch

from .rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_rotation_6d,
    _aa_to_r6d, _r6d_to_aa,
)
from .geo.hmr_global import (
    get_gv_local_motion_from_c2w,
    get_gv_local_motion_from_c2w_decoder_aligned,
    get_local_transl_vel,
    get_R_c2gv,
    get_T_w2c_from_c2w,
    get_T_w2c_from_wcparams,
)
from .geo.hmr_cam import compute_transl_full_cam
from .geo_transform import compute_cam_angvel, normalize_T_w2c

# body_pose covers skeleton joints 1–21 (0-indexed as 0–20 in the param).
# Default torso joints: spine1=2, spine2=5, spine3=8, neck=11
DEFAULT_TORSO_JOINT_IDX = [2, 5, 8, 11]

def get_inpaint_mask(torso_joint_idx, B=1, L=120, dtype=torch.float32, device='cuda'):
    torso_joint_idx = DEFAULT_TORSO_JOINT_IDX if torso_joint_idx is None else torso_joint_idx
    observed_mask = torch.ones(B, L, 21, dtype=dtype, device=device)
    if len(torso_joint_idx) == 0 or isinstance(torso_joint_idx[0], int):
        observed_mask[:, :, torso_joint_idx] = 0.0
    elif len(torso_joint_idx[0]) == 0 or isinstance(torso_joint_idx[0][0], int):
        for l in range(L):
            observed_mask[:, l, torso_joint_idx[l]] = 0.0
    else:
        for b in range(B):
            for l in range(L):
                observed_mask[b, l, torso_joint_idx[b][l]] = 0.0
    return observed_mask
    

def add_inpaint_fields(smpl_params, length=None, max_len=None, torso_joint_idx=None):
    device = smpl_params["body_pose"].device
    dtype = smpl_params["body_pose"].dtype
    unbatched = smpl_params["body_pose"].dim() == 2
    if unbatched:
        smpl_params = {
            k: v.unsqueeze(0) if v.dim() >= 2 else v
            for k, v in smpl_params.items()
        }

    bpose_aa = smpl_params["body_pose"][..., :63]
    B, L = bpose_aa.shape[:2]
    bpose_r6d = _aa_to_r6d(bpose_aa.reshape(B, L, 21, 3)).reshape(B, L, 126)
    
    observed_mask = get_inpaint_mask(torso_joint_idx, B=B, L=L, dtype=dtype, device=device)
    known_body_pose = _aa_to_r6d((bpose_aa * (1.0 - observed_mask.repeat_interleave(3, dim=-1))).reshape(B, L, -1, 3)).reshape(B, L, 126)
    target_body_pose = bpose_r6d

    if length is not None and max_len is not None:
        if not isinstance(length, torch.Tensor):
            length = torch.as_tensor(length)
        if length.ndim == 0:
            length = length.unsqueeze(0)
        length = length.to(device=device, dtype=torch.long)

        target_body_pose_pad = torch.zeros(B, max_len, 126, device=device, dtype=dtype)
        target_body_pose_pad[:, :min(L, max_len)] = target_body_pose[:, :max_len]
        known_body_pose_pad = torch.zeros(B, max_len, 126, device=device, dtype=dtype)
        known_body_pose_pad[:, :min(L, max_len)] = known_body_pose[:, :max_len]
        observed_mask_pad = torch.zeros(B, max_len, 21, device=device, dtype=dtype)
        observed_mask_pad[:, :min(L, max_len)] = observed_mask[:, :max_len]
        valid = (torch.arange(max_len, device=device)[None, :] < length[:, None])[..., None].to(dtype=dtype)
        target_body_pose = target_body_pose_pad * valid
        known_body_pose = known_body_pose_pad * valid
        observed_mask = observed_mask_pad * valid

    results = {
        "known_body_pose": known_body_pose,
        "observed_mask": observed_mask,
        "target_body_pose": target_body_pose,
    }

    if "betas" in smpl_params:
        betas = smpl_params["betas"]
        if betas.dim() == 1:
            betas = betas.view(1, 1, -1).expand(B, L, -1)
        elif betas.dim() == 2:
            betas = betas[:, None, :].expand(B, L, -1)
        given_params = torch.cat([
            _aa_to_r6d(smpl_params["global_orient"]),
            smpl_params["transl"],
            betas,
        ], dim=-1)
        if length is not None and max_len is not None:
            given_params_pad = torch.zeros(B, max_len, 19, device=device, dtype=dtype)
            given_params_pad[:, :min(L, max_len)] = given_params[:, :max_len]
            given_params = given_params_pad * valid
        results["given_params"] = given_params

    if unbatched:
        results = {k: v.squeeze(0) for k, v in results.items()}

    return results


def add_other_inpaint_fields(inputs, known_elements=['global_orient_c'], for_eval=False):
    """Build the extra 25-D `inpainting_full` fields and their prediction mask.

    The returned mask follows the inpainting convention:
    - `1` means this element should be predicted and supervised
    - `0` means this element is known/given and should be overwritten from input

    During training, target values are filled for all fields so predicted elements can
    be supervised. During evaluation, fields outside `known_elements` may be zero-filled.
    """
    device = inputs["K_fullimg"].device
    dtype = inputs["K_fullimg"].dtype
    B, L = inputs["K_fullimg"].shape[:2]
    
    add_vals = []
    add_vals_mask = []
        
        
    ## Betas : Shape param (B, L, 10)
    if 'betas' in known_elements or for_eval == False:
        betas = inputs["smpl_params_c"]["betas"]
    else:
        betas = torch.zeros((B, L, 10), device=device, dtype=dtype)
    if 'betas' in known_elements:
        betas_mask = torch.zeros_like(betas).bool()
    else:
        betas_mask = torch.ones_like(betas).bool()
    add_vals.append(betas)
    add_vals_mask.append(betas_mask)
    
    
    ## Global orient in cam (B, L, 6)
    if 'global_orient_c' in known_elements or for_eval == False:
        global_orient_R = axis_angle_to_matrix(inputs["smpl_params_c"]["global_orient"])
        global_orient_r6d = matrix_to_rotation_6d(global_orient_R)
    else:
        global_orient_r6d = torch.zeros((B, L, 6), device=device, dtype=dtype)  
    if 'global_orient_c' in known_elements:
        global_orient_r6d_mask = torch.zeros_like(global_orient_r6d).bool() 
    else:
        global_orient_r6d_mask = torch.ones_like(global_orient_r6d).bool()
    add_vals.append(global_orient_r6d)
    add_vals_mask.append(global_orient_r6d_mask)
    
    
    ## Global orient in GV (B, L, 6)
    if 'global_orient_gv' in known_elements or for_eval == False:
        R_c2gv = inputs.get("R_c2gv", None)  # (B, L, 3, 3)
        if R_c2gv is None:
            gravity_vec = torch.tensor([0, -1, 0], dtype=torch.float32)  # (3), BEDLAM is ay
            T_w2c = inputs.get("T_w2c", None)  # (B, L, 4, 4)
            if T_w2c is None:
                T_w2c = get_T_w2c_from_wcparams(
                    global_orient_w=inputs["smpl_params_w"]['global_orient'],
                    transl_w=inputs["smpl_params_w"]['transl'],
                    global_orient_c=inputs['smpl_params_c']['global_orient'],
                    transl_c=inputs['smpl_params_c']['transl'],
                    offset=inputs["offset"][0],
                )  # (F, 4, 4)
            R_c2gv = get_R_c2gv(T_w2c[:, :3, :3], gravity_vec)  # (F, 3, 3)    
        global_orient_gv_r6d = matrix_to_rotation_6d(R_c2gv @ global_orient_R)
    else:
        global_orient_gv_r6d = torch.zeros((B, L, 6), device=device, dtype=dtype)
    if 'global_orient_gv' in known_elements:
        global_orient_gv_r6d_mask = torch.zeros_like(global_orient_gv_r6d).bool() 
    else:
        global_orient_gv_r6d_mask = torch.ones_like(global_orient_gv_r6d).bool()
    add_vals.append(global_orient_gv_r6d)
    add_vals_mask.append(global_orient_gv_r6d_mask)
    
    ## Local transl vel in cam (B, L, 3)
    
    if 'local_transl_vel' in known_elements or for_eval == False:
        local_transl_vel = get_local_transl_vel(inputs['smpl_params_w']['transl'], inputs['smpl_params_w']['global_orient'])
    else:
        local_transl_vel = torch.zeros((B, L, 3), device=device, dtype=dtype)
    if 'local_transl_vel' in known_elements:
        local_transl_vel_mask = torch.zeros_like(local_transl_vel).bool() 
    else:
        local_transl_vel_mask = torch.ones_like(local_transl_vel).bool()
    add_vals.append(local_transl_vel)
    add_vals_mask.append(local_transl_vel_mask)
    
    add_vals = torch.cat(add_vals, dim=-1)
    add_vals_mask = torch.cat(add_vals_mask, dim=-1)

    # add_vals = torch.ones((B, L, 25)).to(device, dtype=dtype)  
    return add_vals, add_vals_mask


def _as_batched_sequence(value, B, L, device, dtype, target_ndim):
    value = torch.as_tensor(value, device=device, dtype=dtype)
    if value.ndim == target_ndim - 2:
        value = value.reshape((1, 1) + value.shape).expand(B, L, *value.shape[2:])
    elif value.ndim == target_ndim - 1:
        value = value[:L].unsqueeze(0)
    elif value.ndim == target_ndim:
        value = value[:, :L]
    else:
        raise ValueError(
            f"Unexpected tensor shape {tuple(value.shape)}; "
            f"expected rank {target_ndim - 1} or {target_ndim}."
        )

    if value.shape[0] == 1 and B > 1:
        value = value.expand(B, *value.shape[1:])
    if value.shape[:2] != (B, L):
        raise ValueError(
            f"Tensor shape {tuple(value.shape)} does not match batch shape {(B, L)}."
        )
    return value


def _get_tram_c2w(tram_camera, B, L, device, dtype):
    if "T_c2w" in tram_camera:
        T_c2w = _as_batched_sequence(
            tram_camera["T_c2w"], B, L, device, dtype, target_ndim=4
        )
        return T_c2w[..., :3, :3], T_c2w[..., :3, 3]

    R_c2w = tram_camera.get(
        "pred_cam_R", tram_camera.get("R_c2w", tram_camera.get("cam_R", None))
    )
    t_c2w = tram_camera.get(
        "pred_cam_T", tram_camera.get("t_c2w", tram_camera.get("cam_T", None))
    )
    if R_c2w is None or t_c2w is None:
        raise KeyError(
            "tram_camera must contain pred_cam_R/pred_cam_T, R_c2w/t_c2w, "
            "cam_R/cam_T, or T_c2w."
        )

    R_c2w = _as_batched_sequence(R_c2w, B, L, device, dtype, target_ndim=4)
    t_c2w = _as_batched_sequence(t_c2w, B, L, device, dtype, target_ndim=3)
    return R_c2w, t_c2w


def _get_outputs_dicts(outputs=None, model_output=None, decode_dict=None):
    if outputs is not None:
        model_output = outputs.get("model_output", model_output)
        decode_dict = outputs.get("decode_dict", decode_dict)
    return model_output, decode_dict


def _get_eval_tram_intrinsics(batch, B, L, device, dtype):
    """Return the intrinsics used by MetricMocap.apply_tram_cam_global."""
    meta_render = batch.get("meta_render", None)
    K_target = None
    if isinstance(meta_render, (list, tuple)) and len(meta_render) > 0:
        k_list = [m.get("K_target", None) for m in meta_render[:B]]
        if all(k is not None for k in k_list):
            K_target = torch.stack(
                [torch.as_tensor(k, device=device, dtype=dtype) for k in k_list],
                dim=0,
            )
    elif isinstance(meta_render, dict):
        K_target = meta_render.get("K_target", None)
        if K_target is not None:
            K_target = torch.as_tensor(K_target, device=device, dtype=dtype)
            if K_target.ndim == 2:
                K_target = K_target[None]

    if K_target is None:
        return _as_batched_sequence(
            batch["K_fullimg"], B, L, device, dtype, target_ndim=4
        )

    if K_target.shape[0] == 1 and B > 1:
        K_target = K_target.expand(B, -1, -1)
    if K_target.shape[0] != B:
        raise ValueError(
            f"K_target batch shape {tuple(K_target.shape)} does not match B={B}."
        )

    return K_target[:, None] * 2


def _get_batch_bbx_xys(batch, B, L, device, dtype):
    return _as_batched_sequence(
        batch["bbx_xys"], B, L, device, dtype, target_ndim=3
    )


def _get_pred_cam(model_output=None, decode_dict=None, pred_cam=None):
    if pred_cam is not None:
        return pred_cam
    if model_output is not None and model_output.get("pred_cam", None) is not None:
        return model_output["pred_cam"]
    if decode_dict is not None and decode_dict.get("pred_cam", None) is not None:
        return decode_dict["pred_cam"]
    return None


def _fill_init_from_decode(
    init_raw,
    decode_dict,
    global_orient_c,
    pred_cam,
    B,
    L,
    device,
    dtype,
    feature_type,
):
    if decode_dict is None or feature_type != "inpainting_full":
        return init_raw

    if "body_pose" in decode_dict:
        body_pose = _as_batched_sequence(
            decode_dict["body_pose"], B, L, device, dtype, target_ndim=3
        )
        init_raw[..., :126] = matrix_to_rotation_6d(
            axis_angle_to_matrix(body_pose.reshape(B, L, 21, 3))
        ).reshape(B, L, 126)

    if "joint_pos" in decode_dict:
        joint_pos = _as_batched_sequence(
            decode_dict["joint_pos"], B, L, device, dtype, target_ndim=4
        )
        init_raw[..., 126:189] = joint_pos.reshape(B, L, -1)[..., :63]

    if "betas" in decode_dict:
        init_raw[..., 189:199] = _as_batched_sequence(
            decode_dict["betas"], B, L, device, dtype, target_ndim=3
        )

    init_raw[..., 199:205] = matrix_to_rotation_6d(
        axis_angle_to_matrix(global_orient_c)
    )

    if pred_cam is not None and init_raw.shape[-1] >= 217:
        pred_cam = _as_batched_sequence(
            pred_cam, B, L, device, dtype, target_ndim=3
        )
        init_raw[..., 214:217] = pred_cam

    return init_raw


def get_world_motion_slices(endecoder, feature_type=None):
    """Return the GV/root-velocity slices for a GENMO motion feature tensor."""
    feature_type = feature_type or endecoder.feature_arr[0]
    if feature_type == "gvhmr":
        return {
            "global_orient_gv": slice(142, 148),
            "local_transl_vel": slice(148, 151),
        }
    if feature_type == "gvhmr_torso":
        slices = endecoder._get_gvhmr_torso_slices()
        return {
            "global_orient_gv": slices["global_orient_gv"],
            "local_transl_vel": slices["local_transl_vel"],
        }
    if feature_type == "inpainting_full":
        return {
            "global_orient_gv": slice(205, 211),
            "local_transl_vel": slice(211, 214),
        }
    if feature_type == "inpainting_torso":
        slices = endecoder._get_inpaint_torso_slices()
        return {
            "global_orient_gv": slices["global_orient_gv"],
            "local_transl_vel": slices["local_transl_vel"],
        }
    raise ValueError(
        f"World-motion slices are not defined for feature_type={feature_type!r}."
    )


def restrict_target_x_mask_to_world_motion(
    batch,
    endecoder,
    feature_type=None,
    fields=("global_orient_gv", "local_transl_vel"),
    inpaint_frame_stride=2,
    inpaint_frame_offset=0,
):
    """Make inpainting predict only selected GV/root-velocity field frames.

    This mutates and returns ``batch``. All non-world-motion latent dimensions are
    copied from ``target_x`` during sampling and decode. By default, world-motion
    fields are inpainted only on even zero-based frame indices, while odd indices
    are kept fixed from ``target_x``.
    """
    slices = get_world_motion_slices(endecoder, feature_type=feature_type)
    target_x_mask = batch["target_x_mask"]
    mask = torch.zeros_like(target_x_mask, dtype=torch.bool)
    for field in fields:
        if field not in slices:
            raise KeyError(f"Unknown world-motion field {field!r}.")
        mask[..., slices[field]] = True

    if inpaint_frame_stride is not None:
        if inpaint_frame_stride <= 0:
            raise ValueError("inpaint_frame_stride must be positive or None.")
        frame_dim = mask.shape[-2]
        frame_idx = torch.arange(frame_dim, device=mask.device)
        frame_mask = (
            frame_idx % inpaint_frame_stride
        ) == (inpaint_frame_offset % inpaint_frame_stride)
        if mask.dim() == 2:
            mask = mask & frame_mask[:, None]
        else:
            mask = mask & frame_mask[None, :, None]

    valid_mask = None
    batch_mask = batch.get("mask", None)
    if isinstance(batch_mask, dict) and "valid" in batch_mask:
        valid_mask = batch_mask["valid"].to(device=mask.device, dtype=torch.bool)
    elif "length" in batch:
        length = batch["length"]
        if not torch.is_tensor(length):
            length = torch.as_tensor(length, device=mask.device)
        length = length.to(device=mask.device, dtype=torch.long)
        if length.ndim == 0:
            length = length[None]
        frame_dim = mask.shape[-2]
        valid_mask = (
            torch.arange(frame_dim, device=mask.device)[None] < length[:, None]
        )
        if mask.dim() == 2:
            valid_mask = valid_mask[0]

    if valid_mask is not None:
        mask = mask & valid_mask[..., None]

    batch["target_x_mask"] = mask
    if "motion_mask" in batch:
        batch["motion_mask"] = mask.to(batch["motion_mask"].dtype)
    if "motion" in batch:
        if valid_mask is None:
            batch["motion"] = batch["target_x"]
        else:
            batch["motion"] = (
                batch["target_x"] * valid_mask[..., None].to(batch["target_x"])
            )
    return batch


def build_tram_motion_init(
    batch=None,
    endecoder=None,
    tram_camera=None,
    outputs=None,
    target_x=None,
    smpl_params_c=None,
    model_output=None,
    decode_dict=None,
    pred_cam=None,
    feature_type=None,
    axis_gravity_in_w=[0, 1, 0],
    offset=None,
    cam_angvel=None,
    decoder_aligned=True,
    decoder_align_iters=3,
    use_eval_tram_cam=True,
    fill_decode_fields=True,
    update_batch=False,
):
    """Build an img2img ``init_image`` from TRAM camera-to-world parameters.

    The returned init image is normalized like ``target_x`` and only replaces the
    GV orientation and local-translation-velocity slices. It does not alter
    ``target_x_mask``; callers can pass the returned tensor as ``batch["init_image"]``
    to use TRAM as a soft diffusion starting point.

    Args:
        batch: optional full model/eval batch. When provided with ``outputs`` or
            ``model_output``, this helper mirrors ``MetricMocap.apply_tram_cam_global``
            by recomputing camera translation from ``pred_cam`` with
            ``batch["meta_render"][0]["K_target"] * 2``.
        endecoder: GENMO ``EnDecoder`` instance with normalize/denormalize.
        tram_camera: dict with TRAM ``pred_cam_R`` and ``pred_cam_T``. Alternative
            keys ``R_c2w``/``t_c2w``, ``cam_R``/``cam_T``, or ``T_c2w`` are accepted.
        outputs: optional previous GENMO output dict. If present, ``decode_dict``
            and ``model_output`` are read from it.
        target_x: optional (B, L, C) or (L, C) normalized latent tensor. Defaults to
            ``batch["target_x"]``.
        smpl_params_c: fallback dict with camera-space ``global_orient`` and
            ``transl``. ``transl`` is ignored when ``pred_cam`` is available and
            ``use_eval_tram_cam`` is true.
        model_output: optional model output dict containing ``pred_cam``.
        decode_dict: optional decoded prediction dict. Its ``global_orient`` is
            preferred over ``smpl_params_c["global_orient"]`` because this matches
            the TRAM metric path.
        pred_cam: optional camera prediction override.
        feature_type: optional representation name. Defaults to
            ``endecoder.feature_arr[0]``.
        axis_gravity_in_w: gravity direction in TRAM/world coordinates. TRAM's
            camera-to-world output is first-camera/OpenCV-like, so ``+Y`` is the
            default gravity/down axis for this helper.
        offset: optional SMPL root offset, usually ``batch["offset"]``.
        cam_angvel: optional camera angular velocity used by
            ``get_smpl_params_w_Rt_v2``. If omitted, it is computed from TRAM c2w
            with the same normalized-camera convention used by the datasets.
        decoder_aligned: if True, build GV/local fields that round-trip through
            ``get_smpl_params_w_Rt_v2`` instead of raw c2w fields.
        use_eval_tram_cam: if true and ``pred_cam`` is available, recompute
            camera-space translation using the exact intrinsics used by
            ``apply_tram_cam_global``.
        fill_decode_fields: if true and ``decode_dict`` is available, also fill
            body pose, joint positions, betas, global camera orientation, and
            pred_cam in the returned init. This keeps restricted-mask decodes from
            copying stale non-world fields from ``target_x``.
        update_batch: if true, writes both ``batch["init_image"]`` and
            ``batch["target_x"]`` to the returned init image.

    Returns:
        init_image: normalized tensor with the same shape as ``target_x``.
        tram_motion: dict containing unnormalized ``global_orient_gv`` and
            ``local_transl_vel`` plus diagnostic world root params.
    """
    if torch.is_tensor(batch):
        old_target_x = batch
        batch = None
        smpl_params_c = tram_camera if smpl_params_c is None else smpl_params_c
        tram_camera = outputs
        outputs = None
        target_x = old_target_x if target_x is None else target_x

    if endecoder is None:
        raise ValueError("endecoder must be provided.")
    if tram_camera is None:
        raise ValueError("tram_camera must be provided.")

    model_output, decode_dict = _get_outputs_dicts(
        outputs=outputs, model_output=model_output, decode_dict=decode_dict
    )

    if target_x is None:
        if batch is None or "target_x" not in batch:
            raise ValueError("target_x must be provided when batch['target_x'] is unavailable.")
        target_x = batch["target_x"]

    unbatched = target_x.dim() == 2
    target_x_b = target_x.unsqueeze(0) if unbatched else target_x
    B, L = target_x_b.shape[:2]
    device = target_x_b.device
    dtype = target_x_b.dtype

    if smpl_params_c is None:
        if batch is not None and "smpl_params_c" in batch:
            smpl_params_c = batch["smpl_params_c"]
        elif decode_dict is None:
            raise ValueError(
                "smpl_params_c or decode_dict must be provided to obtain camera root orientation."
            )

    if decode_dict is not None and "global_orient" in decode_dict:
        global_orient_c_src = decode_dict["global_orient"]
    else:
        global_orient_c_src = smpl_params_c["global_orient"]

    global_orient_c = _as_batched_sequence(
        global_orient_c_src, B, L, device, dtype, target_ndim=3
    )

    pred_cam = _get_pred_cam(
        model_output=model_output, decode_dict=decode_dict, pred_cam=pred_cam
    )
    if use_eval_tram_cam and pred_cam is not None:
        if batch is None:
            raise ValueError(
                "batch is required to recompute camera translation from pred_cam."
            )
        transl_c = compute_transl_full_cam(
            _as_batched_sequence(pred_cam, B, L, device, dtype, target_ndim=3),
            _get_batch_bbx_xys(batch, B, L, device, dtype),
            _get_eval_tram_intrinsics(batch, B, L, device, dtype),
        )
    else:
        if smpl_params_c is None or "transl" not in smpl_params_c:
            raise ValueError(
                "smpl_params_c['transl'] is required when pred_cam is unavailable."
            )
        transl_c = _as_batched_sequence(
            smpl_params_c["transl"], B, L, device, dtype, target_ndim=3
        )

    if offset is None and decode_dict is not None and "offset" in decode_dict:
        offset = decode_dict["offset"]
    if offset is None and batch is not None and "offset" in batch:
        offset = batch["offset"]
    if offset is not None:
        offset = _as_batched_sequence(offset, B, L, device, dtype, target_ndim=3)

    R_c2w, t_c2w = _get_tram_c2w(tram_camera, B, L, device, dtype)
    if decoder_aligned:
        if cam_angvel is None and batch is not None and "cam_angvel" in batch:
            cam_angvel = batch["cam_angvel"]
        if cam_angvel is None:
            T_w2c = get_T_w2c_from_c2w(R_c2w, t_c2w)
            cam_angvel = []
            for b in range(B):
                norm_T_w2c = normalize_T_w2c(T_w2c[b])
                cam_angvel.append(compute_cam_angvel(norm_T_w2c[:, :3, :3]))
            cam_angvel = torch.stack(cam_angvel, dim=0)
        else:
            cam_angvel = _as_batched_sequence(
                cam_angvel, B, L, device, dtype, target_ndim=3
            )
        tram_motion = get_gv_local_motion_from_c2w_decoder_aligned(
            global_orient_c=global_orient_c,
            transl_c=transl_c,
            R_c2w=R_c2w,
            t_c2w=t_c2w,
            cam_angvel=cam_angvel,
            axis_gravity_in_w=axis_gravity_in_w,
            offset=offset,
            num_iters=decoder_align_iters,
        )
    else:
        tram_motion = get_gv_local_motion_from_c2w(
            global_orient_c=global_orient_c,
            transl_c=transl_c,
            R_c2w=R_c2w,
            t_c2w=t_c2w,
            axis_gravity_in_w=axis_gravity_in_w,
            offset=offset,
        )

    feature_type = feature_type or endecoder.feature_arr[0]
    init_raw = endecoder.denormalize(target_x_b, feature_type).clone()
    if fill_decode_fields:
        init_raw = _fill_init_from_decode(
            init_raw=init_raw,
            decode_dict=decode_dict,
            global_orient_c=global_orient_c,
            pred_cam=pred_cam,
            B=B,
            L=L,
            device=device,
            dtype=dtype,
            feature_type=feature_type,
        )
    global_orient_gv_r6d = matrix_to_rotation_6d(
        axis_angle_to_matrix(tram_motion["global_orient_gv"])
    )

    slices = get_world_motion_slices(endecoder, feature_type=feature_type)
    gv_slice = slices["global_orient_gv"]
    vel_slice = slices["local_transl_vel"]

    init_raw[..., gv_slice] = global_orient_gv_r6d
    init_raw[..., vel_slice] = tram_motion["local_transl_vel"]
    init_image = endecoder.normalize(init_raw, feature_type)

    if unbatched:
        init_image = init_image.squeeze(0)
        tram_motion = {
            k: v.squeeze(0) if torch.is_tensor(v) and v.shape[:1] == (1,) else v
            for k, v in tram_motion.items()
        }
    tram_motion["global_orient_c"] = global_orient_c.squeeze(0) if unbatched else global_orient_c
    tram_motion["transl_c"] = transl_c.squeeze(0) if unbatched else transl_c
    if update_batch:
        if batch is None:
            raise ValueError("update_batch=True requires batch.")
        batch["init_image"] = init_image
        batch["target_x"] = init_image
    return init_image, tram_motion
