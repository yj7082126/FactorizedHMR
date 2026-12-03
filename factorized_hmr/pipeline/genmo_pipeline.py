import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra.utils import instantiate
from torch.cuda.amp import autocast

from factorized_hmr.diffusion_utils.custom_qsample import StructuredQSamplerInpaint
from factorized_hmr.diffusion_utils.optimization_functions import ProjectedDirectGuidance
from factorized_hmr.utils.net_utils import (
    get_scheduled_loss_weight,
    length_to_mask,
)
from factorized_hmr.utils.rotation_conversions import (
    matrix_to_axis_angle,
    rotation_6d_to_matrix,
)
from factorized_hmr.network.endecoder import EnDecoder
from factorized_hmr.network.postprocess import (
    pp_static_joint,
    pp_static_joint_cam,
    process_ik,
)
from factorized_hmr.utils.geo.hmr_cam import (
    compute_transl_full_cam,
    get_a_pred_cam,
    project_to_bi01,
    perspective_projection,
)
from factorized_hmr.utils.geo.hmr_global import (
    get_c_rootparam,
    get_smpl_params_w_Rt_v2,
    get_static_joint_mask,
    rollout_local_transl_vel,
)
from factorized_hmr.utils.geo.augment_noisy_pose import SMPLX21_TREE
from factorized_hmr.utils.vis.cv2_utils import coco17_to_smplx21_batch



class Pipeline(nn.Module):
    def __init__(self, args, args_denoiser3d, **kwargs):
        super().__init__()
        self.args = args
        self.args_denoiser3d = args_denoiser3d
        self.weights = args.weights  # loss weights

        # Networks
        self.denoiser3d = instantiate(args_denoiser3d, _recursive_=False)
        # Log.info(self.denoiser3d)

        # Normalizer
        self.endecoder: EnDecoder = instantiate(args.endecoder_opt, _recursive_=False)

        self.denoiser3d.endecoder = self.endecoder

    def forward(
        self,
        inputs,
        train=False,
        postproc=False,
        static_cam=False,
        global_step=0,
        mode=None,
        test_mode=None,
        progress=False,
        return_mid=False,
        ratio=1.0
    ):
        outputs = dict()

        # Forward & output
        model_output = self.denoiser3d(
            inputs,
            train=train,
            postproc=postproc,
            static_cam=static_cam,
            mode=mode,
            test_mode=test_mode,
            progress=progress, 
            return_mid=return_mid,
            ratio=ratio
        )  # pred_x, pred_cam, static_conf_logits
        decode_dict = self.endecoder.decode(model_output["pred_x"])  # (B, L, C) -> dict
        outputs.update({"model_output": model_output, "decode_dict": decode_dict})

        # Post-processing``
        if "gvhmr" in self.endecoder.feature_arr:
            outputs["pred_smpl_params_incam"] = {
                "body_pose": decode_dict["body_pose"],  # (B, L, 63)
                "betas": decode_dict["betas"],  # (B, L, 10)
                "global_orient": decode_dict["global_orient"],  # (B, L, 3)
                "transl": compute_transl_full_cam(
                    model_output["pred_cam"], inputs["bbx_xys"], inputs["K_fullimg"]
                ),
            }

        if not train:
            # if eval_gen_only:
            #     inputs["cam_angvel"] = torch.zeros(decode_dict["global_orient_gv"].shape[:2] + (6,), device=decode_dict["global_orient_gv"].device)
            if "gvhmr" in self.endecoder.feature_arr:
                if self.args.get("infer_version", 2) == 2:
                    pred_smpl_params_global = (
                        get_smpl_params_w_Rt_v2(  # This function has for-loop
                            global_orient_gv=decode_dict["global_orient_gv"],
                            local_transl_vel=decode_dict["local_transl_vel"],
                            global_orient_c=decode_dict["global_orient"],
                            cam_angvel=inputs["cam_angvel"],
                        )
                    )
                    outputs["pred_smpl_params_global"] = {
                        "body_pose": decode_dict["body_pose"],
                        "betas": decode_dict["betas"],
                        **pred_smpl_params_global,
                    }
                    if "intermediate_decode_dict" in outputs:
                        intermediate_pred_smpl_params_global = []
                        for int_decode_dict in outputs["intermediate_decode_dict"]:
                            pred_smpl_params_global = get_smpl_params_w_Rt_v2(
                                global_orient_gv=int_decode_dict["global_orient_gv"],
                                local_transl_vel=int_decode_dict["local_transl_vel"],
                                global_orient_c=int_decode_dict["global_orient"],
                                cam_angvel=inputs["cam_angvel"],
                            )
                            pred_smpl_params_global = {
                                "body_pose": int_decode_dict["body_pose"],
                                "betas": int_decode_dict["betas"],
                                **pred_smpl_params_global,
                            }
                            intermediate_pred_smpl_params_global.append(
                                pred_smpl_params_global
                            )
                        outputs["intermediate_pred_smpl_params_global"] = (
                            intermediate_pred_smpl_params_global
                        )
            elif "body_pose" in decode_dict:
                outputs["pred_smpl_params_global"] = {
                    "body_pose": decode_dict["body_pose"],
                    "betas": decode_dict["betas"],
                    "global_orient": decode_dict["global_orient_w"],
                    "transl": decode_dict["transl_w"],
                }

            if "static_conf_logits" in model_output:
                outputs["static_conf_logits"] = model_output["static_conf_logits"]

            if (
                postproc
                and "gvhmr" in self.endecoder.feature_arr
                and self.args.get("infer_version", 2) != 3
            ):  # apply post-processing
                if static_cam:  # extra post-processing to utilize static camera prior
                    outputs["pred_smpl_params_global"]["transl"] = pp_static_joint_cam(
                        outputs, self.endecoder
                    )
                else:
                    outputs["pred_smpl_params_global"]["transl"] = pp_static_joint(
                        outputs, self.endecoder
                    )
                body_pose = process_ik(outputs, self.endecoder)
                decode_dict["body_pose"] = body_pose
                outputs["pred_smpl_params_global"]["body_pose"] = body_pose
                if "pred_smpl_params_incam" in outputs:
                    outputs["pred_smpl_params_incam"]["body_pose"] = body_pose

            return outputs

        # ========== Compute Loss ========== #
        total_loss = 0
        # mask = inputs["mask"]["valid"]  # (B, L)

        # 1. Simple loss: MSE
        if self.weights.get("simple", 1.0) > 0.0:
            pred_x = model_output["pred_x"][..., :151]  # (B, L, C)
            target_x = inputs["target_x"][..., :151]  # (B, L, C)
            target_x_mask = inputs["target_x_mask"][..., :151]  # (B, L, C)

            simple_loss = F.mse_loss(pred_x, target_x, reduction="none")

            simple_loss = (simple_loss * target_x_mask).mean()
            total_loss += simple_loss * self.weights.get("simple", 1.0)
            outputs["simple_loss"] = simple_loss

        # 2. Extra loss
        if "gvhmr" in self.endecoder.feature_arr:
            extra_funcs = [
                compute_extra_incam_loss,
                compute_extra_global_loss,
            ]
            for extra_func in extra_funcs:
                extra_loss, extra_loss_dict = extra_func(inputs, outputs, self, mode)
                total_loss += extra_loss
                outputs.update(extra_loss_dict)

        outputs["loss"] = total_loss
        return outputs


_SINGLE_PARENT_BONE_JOINTS = [
    joint_idx for joint_idx in range(1, len(SMPLX21_TREE))
    if isinstance(SMPLX21_TREE[joint_idx], int) and SMPLX21_TREE[joint_idx] >= 0
]
_SINGLE_PARENT_BONE_PARENTS = [SMPLX21_TREE[joint_idx] for joint_idx in _SINGLE_PARENT_BONE_JOINTS]


def compute_extra_incam_loss(inputs, outputs, ppl, mode):
    model_output = outputs["model_output"]
    # decode_dict = outputs["decode_dict"]
    endecoder = ppl.endecoder
    weights = ppl.weights

    # gen_only_losses = weights.get("gen_only_losses", "all")
    # gen_only = inputs.get("gen_only", None)
    # if weights.get("gen_only_no_reg_loss", False) and mode == "regression":
    #     gen_only_losses = []

    extra_loss_dict = {}
    extra_loss = 0
    mask = inputs["mask"]["valid"].clone()  # effective length mask
    mask[inputs["mask"]["2d_only"]] = False
    mask_reproj = ~inputs["mask"]["spv_incam_only"]  # do not supervise reproj for 3DPW
    mask_reproj_17 = torch.zeros_like(inputs["mask"]["valid"]).bool()
    mask_reproj_17[inputs["mask"]["2d_only"]] = True

    # Incam FK
    # prediction
    pred_c_j3d = endecoder.fk_v2(**outputs["pred_smpl_params_incam"])
    pred_cr_j3d = pred_c_j3d - pred_c_j3d[:, :, :1]  # (B, L, J, 3)
    # pred_c_j17 = endecoder.smplx_model(**outputs["pred_smpl_params_incam"])[1]
    # conf_c_j17 = inputs["det_kp2d_conf"]
    # pred_c_j17[conf_c_j17 < 0.1] = 0.0

    # gt
    gt_c_j3d = endecoder.fk_v2(**inputs["smpl_params_c"])  # (B, L, J, 3)
    gt_cr_j3d = gt_c_j3d - gt_c_j3d[:, :, :1]  # (B, L, J, 3)

    # Root aligned C-MPJPE Loss
    if weights.cr_j3d > 0.0:
        cr_j3d_loss = F.mse_loss(pred_cr_j3d, gt_cr_j3d, reduction="none")
        # if (
        #     gen_only is not None
        #     and gen_only_losses != "all"
        #     and "cr_j3d" not in gen_only_losses
        # ):
        #     cr_j3d_loss[gen_only] = 0
        cr_j3d_loss = (cr_j3d_loss * mask[..., None, None]).mean()
        extra_loss += cr_j3d_loss * weights.cr_j3d
        extra_loss_dict["cr_j3d_loss"] = cr_j3d_loss

    # Reprojection (to align with image)
    if weights.transl_c > 0.0:
        # pred_transl = decode_dict["transl"]  # (B, L, 3)
        # gt_transl = inputs["smpl_params_c"]["transl"]
        # transl_c_loss = F.l1_loss(pred_transl, gt_transl, reduction="none")
        # transl_c_loss = (transl_c_loss * mask[..., None]).mean()

        # Instead of supervising transl, we convert gt to pred_cam (prevent divide 0)
        pred_cam = model_output["pred_cam"]  # (B, L, 3)
        gt_transl = inputs["smpl_params_c"]["transl"]  # (B, L, 3)
        gt_pred_cam = get_a_pred_cam(
            gt_transl, inputs["bbx_xys"], inputs["K_fullimg"]
        )  # (B, L, 3)
        gt_pred_cam[gt_pred_cam.isinf()] = -1  # this will be handled by valid_mask
        # (compute_transl_full_cam(gt_pred_cam, inputs["bbx_xys"], inputs["K_fullimg"]) - gt_transl).abs().max()

        # Skip gts that are not good during random construction
        gt_j3d_z_min = inputs["gt_j3d"][..., 2].min(dim=-1)[0]
        valid_mask = (
            (gt_j3d_z_min > 0.3)
            * (gt_pred_cam[..., 0] > 0.3)
            * (gt_pred_cam[..., 0] < 5.0)
            * (gt_pred_cam[..., 1] > -3.0)
            * (gt_pred_cam[..., 1] < 3.0)
            * (gt_pred_cam[..., 2] > -3.0)
            * (gt_pred_cam[..., 2] < 3.0)
            * (inputs["bbx_xys"][..., 2] > 0)
        )[..., None]
        transl_c_loss = F.mse_loss(pred_cam, gt_pred_cam, reduction="none")
        # if (
        #     gen_only is not None
        #     and gen_only_losses != "all"
        #     and "transl_c" not in gen_only_losses
        # ):
        #     transl_c_loss[gen_only] = 0
        transl_c_loss = (transl_c_loss * mask[..., None] * valid_mask).mean()

        extra_loss_dict["transl_c_loss"] = transl_c_loss
        extra_loss += transl_c_loss * weights.transl_c

    if weights.j2d > 0.0:
        # prevent divide 0 or small value to overflow(fp16)
        reproj_z_thr = 0.3
        pred_c_j3d_z0_mask = pred_c_j3d[..., 2].abs() <= reproj_z_thr
        pred_c_j3d[pred_c_j3d_z0_mask] = reproj_z_thr
        # pred_c_j17_z0_mask = pred_c_j17[..., 2].abs() <= reproj_z_thr
        # pred_c_j17[pred_c_j17_z0_mask] = reproj_z_thr

        gt_c_j3d_z0_mask = gt_c_j3d[..., 2].abs() <= reproj_z_thr
        gt_c_j3d[gt_c_j3d_z0_mask] = reproj_z_thr

        pred_j2d_01 = project_to_bi01(
            pred_c_j3d, inputs["bbx_xys"], inputs["K_fullimg"]
        )
        # pred_j2d_17 = project_to_bi01(
        #     pred_c_j17, inputs["bbx_xys"], inputs["K_fullimg"]
        # )
        gt_j2d_01 = project_to_bi01(
            gt_c_j3d, inputs["bbx_xys"], inputs["K_fullimg"]
        )  # (B, L, J, 2)
        # gt_kp2d_normed = inputs["gt_kp2d_normed"]
        # valid_mask_j17 = inputs["valid_mask_j17"]
        # pred_j2d_17[conf_c_j17 < 0.5] = 0.0
        # gt_kp2d_normed[conf_c_j17 < 0.5] = 0.0

        valid_mask = (
            (gt_c_j3d[..., 2] > reproj_z_thr)
            * (pred_c_j3d[..., 2] > reproj_z_thr)  # Be safe
            * (gt_j2d_01[..., 0] > 0.0)
            * (gt_j2d_01[..., 0] < 1.0)
            * (gt_j2d_01[..., 1] > 0.0)
            * (gt_j2d_01[..., 1] < 1.0)
        )[..., None]
        valid_mask[~mask_reproj] = False  # Do not supervise on 3dpw
        # valid_mask_j17 = valid_mask_j17 & (pred_c_j17[..., 2] > reproj_z_thr)[..., None]

        j2d_loss = F.mse_loss(pred_j2d_01, gt_j2d_01, reduction="none")
        # j2d_17_loss = F.mse_loss(pred_j2d_17, gt_kp2d_normed, reduction="none")
        # if (
        #     gen_only is not None
        #     and gen_only_losses != "all"
        #     and "j2d" not in gen_only_losses
        # ):
        #     j2d_loss[gen_only] = 0
        j2d_loss = (j2d_loss * mask[..., None, None] * valid_mask).mean()
        # j2d_17_loss = (
        #     j2d_17_loss * mask_reproj_17[..., None, None] * valid_mask_j17
        # ).mean()

        extra_loss += j2d_loss * weights.j2d
        extra_loss_dict["j2d_loss"] = j2d_loss
        # extra_loss += j2d_17_loss * weights.j2d_17
        # extra_loss_dict["j2d_17_loss"] = j2d_17_loss

    if weights.cr_verts > 0:
        # SMPL forward
        pred_c_verts437, pred_c_j17 = endecoder.smplx_model(
            **outputs["pred_smpl_params_incam"]
        )
        root_ = pred_c_j17[:, :, [11, 12], :].mean(-2, keepdim=True)
        pred_cr_verts437 = pred_c_verts437 - root_

        gt_cr_verts437 = inputs["gt_cr_verts437"]  # (B, L, 437, 3)
        cr_vert_loss = F.mse_loss(pred_cr_verts437, gt_cr_verts437, reduction="none")
        # if (
        #     gen_only is not None
        #     and gen_only_losses != "all"
        #     and "cr_verts" not in gen_only_losses
        # ):
        #     cr_vert_loss[gen_only] = 0
        cr_vert_loss = (cr_vert_loss * mask[:, :, None, None]).mean()
        extra_loss += cr_vert_loss * weights.cr_verts
        extra_loss_dict["cr_vert_loss"] = cr_vert_loss

    if weights.verts2d > 0:
        gt_c_verts437 = inputs["gt_c_verts437"]  # (B, L, 437, 3)

        # prevent divide 0 or small value to overflow(fp16)
        reproj_z_thr = 0.3
        pred_c_verts437_z0_mask = pred_c_verts437[..., 2].abs() <= reproj_z_thr
        pred_c_verts437[pred_c_verts437_z0_mask] = reproj_z_thr
        gt_c_verts437_z0_mask = gt_c_verts437[..., 2].abs() <= reproj_z_thr
        gt_c_verts437[gt_c_verts437_z0_mask] = reproj_z_thr

        pred_verts2d_01 = project_to_bi01(
            pred_c_verts437, inputs["bbx_xys"], inputs["K_fullimg"]
        )
        gt_verts2d_01 = project_to_bi01(
            gt_c_verts437, inputs["bbx_xys"], inputs["K_fullimg"]
        )  # (B, L, 437, 2)

        valid_mask = (
            (gt_c_verts437[..., 2] > reproj_z_thr)
            * (pred_c_verts437[..., 2] > reproj_z_thr)  # Be safe
            * (gt_verts2d_01[..., 0] > 0.0)
            * (gt_verts2d_01[..., 0] < 1.0)
            * (gt_verts2d_01[..., 1] > 0.0)
            * (gt_verts2d_01[..., 1] < 1.0)
        )[..., None]
        valid_mask[~mask_reproj] = False  # Do not supervise on 3dpw
        verts2d_loss = F.mse_loss(pred_verts2d_01, gt_verts2d_01, reduction="none")
        # if (
        #     gen_only is not None
        #     and gen_only_losses != "all"
        #     and "verts2d" not in gen_only_losses
        # ):
        #     verts2d_loss[gen_only] = 0
        verts2d_loss = (verts2d_loss * mask[..., None, None] * valid_mask).mean()

        extra_loss += verts2d_loss * weights.verts2d
        extra_loss_dict["verts2d_loss"] = verts2d_loss

    return extra_loss, extra_loss_dict


def compute_extra_global_loss(inputs, outputs, ppl, mode):
    decode_dict = outputs["decode_dict"]
    endecoder = ppl.endecoder
    weights = ppl.weights
    args = ppl.args

    extra_loss_dict = {}
    extra_loss = 0
    mask = inputs["mask"]["valid"].clone()  # (B, L)
    mask[inputs["mask"]["spv_incam_only"]] = False
    mask[inputs["mask"]["2d_only"]] = False
    mask_contact = mask.clone()
    mask_contact[inputs["mask"]["invalid_contact"]] = False

    if weights.transl_w > 0:
        # compute pred_transl_w by rollout
        gt_transl_w = inputs["smpl_params_w"]["transl"]
        gt_global_orient_w = inputs["smpl_params_w"]["global_orient"]
        local_transl_vel = decode_dict["local_transl_vel"]
        pred_transl_w = rollout_local_transl_vel(
            local_transl_vel, gt_global_orient_w, gt_transl_w[:, [0]]
        )

        trans_w_loss = F.l1_loss(pred_transl_w, gt_transl_w, reduction="none")
        # if (
        #     gen_only is not None
        #     and gen_only_losses != "all"
        #     and "transl_w" not in gen_only_losses
        # ):
        #     trans_w_loss[gen_only] = 0
        trans_w_loss = (trans_w_loss * mask[..., None]).mean()
        extra_loss += trans_w_loss * weights.transl_w
        extra_loss_dict["transl_w_loss"] = trans_w_loss

    # Static-Conf loss
    if weights.static_conf_bce > 0:
        # Compute gt by thresholding velocity
        vel_thr = args.static_conf.vel_thr
        assert vel_thr > 0
        joint_ids = [
            7,
            10,
            8,
            11,
            20,
            21,
        ]  # [L_Ankle, L_foot, R_Ankle, R_foot, L_wrist, R_wrist]
        gt_w_j3d = endecoder.fk_v2(**inputs["smpl_params_w"])  # (B, L, J=22, 3)
        static_gt = get_static_joint_mask(
            gt_w_j3d, vel_thr=vel_thr, repeat_last=True
        )  # (B, L, J)
        static_gt = static_gt[:, :, joint_ids].float()  # (B, L, J')
        pred_static_conf_logits = outputs["model_output"]["static_conf_logits"]

        static_conf_loss = F.binary_cross_entropy_with_logits(
            pred_static_conf_logits, static_gt, reduction="none"
        )
        # if (
        #     gen_only is not None
        #     and gen_only_losses != "all"
        #     and "static_conf_bce" not in gen_only_losses
        # ):
        #     static_conf_loss[gen_only] = 0
        static_conf_loss = (static_conf_loss * mask_contact[..., None]).mean()
        extra_loss += static_conf_loss * weights.static_conf_bce
        extra_loss_dict["static_conf_loss"] = static_conf_loss

    return extra_loss, extra_loss_dict


class InpaintPipeline(nn.Module):
    """Pipeline for FlowBodyCompleter.  Pairs with InpaintGENMODiffusion.

    Mirrors Pipeline but with inpainting-specific losses:
        simple    : MSE restricted to inpainted joints (observed_mask == 1)
        static_conf_bce : optional, same as Pipeline
    """

    def __init__(
        self,
        args,
        args_denoiser3d,
        **kwargs,
    ):
        super().__init__()
        self.args = args
        self.args_denoiser3d = args_denoiser3d
        self.weights = args.get("weights", {})
        self.static_conf = args.get("static_conf", {})
        self.use_structured_q_sampler = args.get("use_structured_q_sampler", False)

        self.denoiser3d = instantiate(args_denoiser3d, _recursive_=False)
        self.endecoder = instantiate(args.endecoder_opt, _recursive_=False)
        self.body_pose_dim = self.denoiser3d.denoiser.body_pose_dim
        self.joint_pos_dim = self.denoiser3d.denoiser.joint_pos_dim
        self.denoiser3d.endecoder = self.endecoder
        if self.use_structured_q_sampler and self.endecoder is not None:
            diffusion_cfg = self.denoiser3d.model_cfg.diffusion
            self.structured_q_sampler = StructuredQSamplerInpaint(
                endecoder=self.endecoder,
                body_pose_dim=self.body_pose_dim,
                joint_pos_dim=self.joint_pos_dim,
                rot_noise_scale=diffusion_cfg.get("rot_noise_scale", 1.0),
                pos_noise_scale=diffusion_cfg.get("pos_noise_scale", None),
                cam_noise_scale=diffusion_cfg.get("cam_noise_scale", None),
            )
            self.denoiser3d.structured_q_sampler = self.structured_q_sampler
        else:
            self.structured_q_sampler = None
        
        # self.use_gvhmr_trans = True
        # self.gvhmr_cache = torch.load("inputs/GVHMR_outputs.pt")


    def get_inpainting_camera_global_orient_transl(self, inputs, decode_dict, pred_cam=None):
        if "smpl_params_c" in inputs:
            # print("Using smpl_params_c for incam supervision.")
            global_orient_c = inputs["smpl_params_c"]["global_orient"]
            transl_c = inputs["smpl_params_c"]["transl"]
        elif "T_w2c" in inputs and "given_params" in inputs:
            # print("Using given_params and T_w2c for incam supervision.")
            global_orient_w = matrix_to_axis_angle(
                rotation_6d_to_matrix(inputs["given_params"][..., :6])
            )
            transl_w = inputs["given_params"][..., 6:9]
            betas_w = inputs["given_params"][..., 9:19]
            T_w2c = inputs["T_w2c"]
            global_orient_c = []
            transl_c = []
            for b in range(global_orient_w.shape[0]):
                offset = self.endecoder.smplx_model.get_skeleton(betas_w[b, 0])[0]  # (3)
                go_c_b, transl_c_b = get_c_rootparam(
                    global_orient_w[b],
                    transl_w[b],
                    T_w2c[b],
                    offset,
                )
                global_orient_c.append(go_c_b)
                transl_c.append(transl_c_b)
            global_orient_c = torch.stack(global_orient_c, dim=0)
            transl_c = torch.stack(transl_c, dim=0)
        else:
            print("Warning: no cam supervision for incam params, using pred values. This may cause global drift but should be fine for short clips or gen-only setting.")
            global_orient_c = decode_dict["global_orient"]
            transl_c = decode_dict["transl"]
            
        # if pred_cam is not None:
        #     transl_c = compute_transl_full_cam(pred_cam, inputs["bbx_xys"], inputs["K_fullimg"])
        return global_orient_c, transl_c
        
        
    def postproc(self, outputs, static_cam=False):
        unbatched = outputs["pred_smpl_params_global"]["transl"].dim() == 2
        if unbatched:
            outputs["pred_smpl_params_global"] = {k: v.unsqueeze(0) for k, v in outputs["pred_smpl_params_global"].items()}
            if "pred_smpl_params_incam" in outputs:
                outputs["pred_smpl_params_incam"] = {k: v.unsqueeze(0) for k, v in outputs["pred_smpl_params_incam"].items()}
            if "static_conf_logits" in outputs:
                outputs["static_conf_logits"] = outputs["static_conf_logits"].unsqueeze(0)
         
        # Do not apply translation post-processing for GVHMR-based inference, due to the global drift issue
        # if static_cam:  # extra post-processing to utilize static camera prior
        #     outputs["pred_smpl_params_global"]["transl"] = pp_static_joint_cam(
        #         outputs, self.endecoder
        #     )
        # else:
        #     outputs["pred_smpl_params_global"]["transl"] = pp_static_joint(
        #         outputs, self.endecoder
        #     )
            
        body_pose = process_ik(outputs, self.endecoder)
        # decode_dict["body_pose"] = body_pose
        outputs["pred_smpl_params_global"]["body_pose"] = body_pose
        if "pred_smpl_params_incam" in outputs:
            outputs["pred_smpl_params_incam"]["body_pose"] = body_pose
        if unbatched:
            outputs["pred_smpl_params_global"] = {k: v.squeeze(0) for k, v in outputs["pred_smpl_params_global"].items()}
            if "pred_smpl_params_incam" in outputs:
                outputs["pred_smpl_params_incam"] = {k: v.squeeze(0) for k, v in outputs["pred_smpl_params_incam"].items()}
            if "static_conf_logits" in outputs:
                outputs["static_conf_logits"] = outputs["static_conf_logits"].squeeze(0)
        return outputs
        
    def process_outputs(self, batch, model_output, train=False, postproc=True, static_cam=False):
        # if not train:
        # decode_input = model_output["sample"] if not train else model_output["pred_x"]
        decode_input = model_output["sample"] if not train else model_output["pred_x"]
        decode_dict = self.endecoder.decode(decode_input, batch)
        outputs = {"model_output": model_output, "decode_dict": decode_dict}

        global_orient_c, transl_c = self.get_inpainting_camera_global_orient_transl(batch, decode_dict, model_output.get("pred_cam", None))
        
        outputs["pred_smpl_params_incam"] = {
            "body_pose": decode_dict["body_pose"],   # (B, L, 63)
            "betas": decode_dict["betas"],           # (B, L, 10)
            "global_orient": global_orient_c,        # (B, L, 3)
            "transl": transl_c,                      # (B, L, 3)
        }
        
        if not train:
            outputs["pred_smpl_params_global"] = decode_dict
            if "joint_pos" in decode_dict:
                outputs["pred_joint_pos"] = decode_dict["joint_pos"]
                del outputs["pred_smpl_params_global"]["joint_pos"]
            if "static_conf_logits" in model_output:
                outputs["static_conf_logits"] = model_output["static_conf_logits"]
            if postproc:  # apply post-processing
                # print("Applying post-processing for static camera prior...")
                outputs = self.postproc(outputs, static_cam=static_cam)
        return outputs
        
    def forward(
        self,
        inputs,
        train=False,
        postproc=False,
        static_cam=False,
        global_step=0,
        mode=None,
        test_mode=None,
        progress=False,
        return_mid=False,
        ratio=1.0,
        use_cond=False,
        cfg_scale=None,
    ):
        outputs = dict()

        if not train and use_cond:

            # gt_kp2d = coco17_to_smplx21_batch(inputs['kp2d'])
            gt_kp2d = inputs['kp2d']
            if gt_kp2d.shape[-2] != 21:
                gt_kp2d = coco17_to_smplx21_batch(inputs['kp2d'])
            vis_mask = length_to_mask(inputs["length"], gt_kp2d.shape[1])
            inputs["cond_fn"] = ProjectedDirectGuidance(
                ppl=self,
                gt_j2d_px=gt_kp2d,
                decode_inputs=inputs,
                vis_mask=vis_mask,
            )

        model_output = self.denoiser3d(
            inputs, train=train, mode=mode,
            progress=progress, return_mid=return_mid,
            ratio=ratio, use_cond=use_cond,
        )

        outputs = self.process_outputs(inputs, model_output, train=train, postproc=postproc, static_cam=static_cam)
        if not train:
            return outputs
        
        total_loss = 0

        extra_funcs = [
            compute_main_loss_inpaint,
            compute_extra_incam_loss_inpaint,
            compute_extra_global_loss_inpaint,
        ]
        for extra_func in extra_funcs:
            extra_loss, extra_loss_dict = extra_func(inputs, outputs, self, mode)
            total_loss += extra_loss
            outputs.update(extra_loss_dict)

        outputs["loss"] = total_loss
        return outputs


class InpaintCamrotPipeline(InpaintPipeline):
    def forward(
        self,
        inputs,
        train=False,
        postproc=False,
        static_cam=False,
        global_step=0,
        mode=None,
        test_mode=None,
        progress=False,
        return_mid=False,
        ratio=1.0,
        use_cond=False,
        cfg_scale=None,
    ):
        outputs = dict()
        effective_mode = "inpaint_camrot"

        if not train and use_cond:
            gt_kp2d = inputs["kp2d"]
            if gt_kp2d.shape[-2] != 21:
                gt_kp2d = coco17_to_smplx21_batch(inputs["kp2d"])
            vis_mask = length_to_mask(inputs["length"], gt_kp2d.shape[1])
            inputs["cond_fn"] = ProjectedDirectGuidance(
                ppl=self,
                gt_j2d_px=gt_kp2d,
                decode_inputs=inputs,
                vis_mask=vis_mask,
            )

        model_output = self.denoiser3d(
            inputs, train=train, mode=mode,
            progress=progress, return_mid=return_mid,
            ratio=ratio, use_cond=use_cond, cfg_scale=cfg_scale,
        )

        decode_input = model_output["sample"] if not train else model_output["pred_x"]
        decode_dict = self.endecoder.decode(decode_input, inputs)
        outputs = {"model_output": model_output, "decode_dict": decode_dict}

        outputs["pred_smpl_params_incam"] = {
            "body_pose": decode_dict["body_pose"],
            "betas": decode_dict["betas"],
            "global_orient": decode_dict["global_orient"],
            "transl": compute_transl_full_cam(
                model_output["pred_cam"], inputs["bbx_xys"], inputs["K_fullimg"]
            ),
        }

        if not train:
            if "joint_pos" in decode_dict:
                outputs["pred_joint_pos"] = decode_dict["joint_pos"]
            if "static_conf_logits" in model_output:
                outputs["static_conf_logits"] = model_output["static_conf_logits"]
            return outputs

        total_loss = 0
        extra_funcs = [
            compute_main_loss_inpaint,
            compute_extra_incam_loss_inpaint,
        ]
        for extra_func in extra_funcs:
            extra_loss, extra_loss_dict = extra_func(inputs, outputs, self, effective_mode)
            total_loss += extra_loss
            outputs.update(extra_loss_dict)

        outputs["loss"] = total_loss
        return outputs


def compute_main_loss_inpaint(inputs, outputs, ppl, mode):
    model_output = outputs["model_output"]
    pred_x = model_output["pred_x"]         # (B, L, 126) or (B, L, 189)
    motion = inputs["motion"]               # (B, L, 126) or (B, L, 189)
    motion_mask = inputs["motion_mask"]

    extra_loss_dict = {}
    extra_loss = 0

    if ppl.weights.get("simple", 1.0) > 0.0:
        # Rotation denoising loss on the 6D pose slice.
        # This is the main supervision that teaches the model to reconstruct
        # the articulated body pose for the masked / predicted joints.
        pred_rot = pred_x[:, :, :ppl.body_pose_dim]
        gt_rot = motion[:, :, :ppl.body_pose_dim]
        loss_mask = motion_mask[:, :, :ppl.body_pose_dim]
        simple_loss = F.mse_loss(pred_rot, gt_rot, reduction="none")
        simple_loss = (simple_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
        extra_loss += simple_loss * ppl.weights.get("simple", 1.0)
        extra_loss_dict["simple_loss"] = simple_loss
        extra_loss_dict["t_weights"] = model_output["t_weights"]


    if (
        pred_x.shape[-1] > ppl.body_pose_dim
        and ppl.weights.get("pos_j3d", 0.0) > 0
    ):
        # Direct joint-position loss on the explicit 63D position slice.
        # This makes the over-parameterized target carry usable geometric
        # structure instead of relying only on pose-to-joint conversion.
        pred_pos = pred_x[:, :, ppl.body_pose_dim:ppl.body_pose_dim + ppl.joint_pos_dim]
        gt_pos = motion[:, :, ppl.body_pose_dim:ppl.body_pose_dim + ppl.joint_pos_dim]
        loss_mask = motion_mask[:, :, ppl.body_pose_dim:ppl.body_pose_dim + ppl.joint_pos_dim]
        pos_loss = F.mse_loss(pred_pos, gt_pos, reduction="none")
        pos_loss = (pos_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
        extra_loss += pos_loss * ppl.weights.get("pos_j3d", 1.0)
        extra_loss_dict["pos_j3d_loss"] = pos_loss

    use_joint_pos_losses = mode != "inpaint_camrot"
    if (
        use_joint_pos_losses
        and pred_x.shape[-1] > ppl.body_pose_dim
        and ppl.weights.get("bone_j3d", 0.0) > 0
    ):
        # Bone-vector loss on parent-relative joint offsets.
        # This regularizes local limb geometry so the 63D joint slice is
        # structurally coherent, not just coordinate-wise close to GT.
        pred_pos = pred_x[:, :, ppl.body_pose_dim:ppl.body_pose_dim + ppl.joint_pos_dim]
        gt_pos = motion[:, :, ppl.body_pose_dim:ppl.body_pose_dim + ppl.joint_pos_dim]
        loss_mask = motion_mask[:, :, ppl.body_pose_dim:ppl.body_pose_dim + ppl.joint_pos_dim]

        B, L = pred_pos.shape[:2]
        J = ppl.joint_pos_dim // 3
        assert J == 21, f"bone_j3d expects 21 joints, got joint_pos_dim={ppl.joint_pos_dim}"

        pred_pos = pred_pos.view(B, L, J, 3)
        gt_pos = gt_pos.view(B, L, J, 3)
        joint_mask = loss_mask.view(B, L, J, 3)[..., :1]

        joint_ids = torch.tensor(_SINGLE_PARENT_BONE_JOINTS, device=pred_pos.device, dtype=torch.long)
        parent_ids = torch.tensor(_SINGLE_PARENT_BONE_PARENTS, device=pred_pos.device, dtype=torch.long)
        pred_bone = pred_pos[:, :, joint_ids, :] - pred_pos[:, :, parent_ids, :]
        gt_bone = gt_pos[:, :, joint_ids, :] - gt_pos[:, :, parent_ids, :]
        bone_mask = (joint_mask[:, :, joint_ids, :] * joint_mask[:, :, parent_ids, :]).expand_as(pred_bone)

        bone_loss = F.smooth_l1_loss(pred_bone, gt_bone, reduction="none", beta=0.02)
        bone_loss = (bone_loss * bone_mask).sum() / bone_mask.sum().clamp_min(1.0)
        extra_loss += bone_loss * ppl.weights.get("bone_j3d", 1.0)
        extra_loss_dict["bone_j3d_loss"] = bone_loss

    return extra_loss, extra_loss_dict


def compute_extra_incam_loss_inpaint(inputs, outputs, ppl, mode):
    model_output = outputs["model_output"]
    length = inputs["length"]
    B, L = model_output["pred_x"].shape[:2]
    vis_mask = length_to_mask(length, L)
    reproj_z_thr = 0.3
    mask = inputs["mask"]["valid"].clone()
    mask_reproj = ~inputs["mask"]["spv_incam_only"]

    extra_loss_dict = {}
    extra_loss = 0

    static_conf_logits = model_output.get("static_conf_logits")
    if (
        static_conf_logits is not None
        and "static_gt" in inputs
        and ppl.weights.get("static_conf_bce", 0) > 0
    ):
        # Static-contact classification loss for feet / wrists.
        # It gives the model contact cues that later help post-processing and
        # stabilize motion interpretation in ambiguous frames.
        static_conf_loss = F.binary_cross_entropy_with_logits(
            static_conf_logits, inputs["static_gt"], reduction="none"
        )
        static_conf_loss = (static_conf_loss * vis_mask[..., None].float()).mean()
        extra_loss += static_conf_loss * ppl.weights["static_conf_bce"]
        extra_loss_dict["static_conf_loss"] = static_conf_loss

    pred_c_j3d = ppl.endecoder.fk_v2(**outputs["pred_smpl_params_incam"])
    pred_cr_j3d = pred_c_j3d - pred_c_j3d[:, :, :1]
    gt_c_j3d = ppl.endecoder.fk_v2(**inputs["smpl_params_c"])
    gt_cr_j3d = gt_c_j3d - gt_c_j3d[:, :, :1]

    cr_j3d_weight = ppl.weights.get("cr_j3d", 0.0)
    if cr_j3d_weight > 0.0:
        cr_j3d_loss = F.mse_loss(pred_cr_j3d, gt_cr_j3d, reduction="none")
        cr_j3d_loss = (cr_j3d_loss * vis_mask[..., None, None].float()).sum() / vis_mask[..., None, None].float().sum().clamp_min(1.0)
        extra_loss += cr_j3d_loss * cr_j3d_weight
        extra_loss_dict["cr_j3d_loss"] = cr_j3d_loss

    jointr_j3d_weight = ppl.weights.get("jointr_j3d", 0.0)
    if (
        mode != "inpaint_camrot"
        and jointr_j3d_weight > 0.0
        and "joint_pos" in outputs["decode_dict"]
    ):
        pred_joint_pos = outputs["decode_dict"]["joint_pos"]
        pred_jointr_pos = pred_joint_pos - pred_joint_pos[:, :, :1, :]
        jointr_j3d_loss = F.mse_loss(pred_jointr_pos, gt_cr_j3d, reduction="none")
        jointr_j3d_loss = (jointr_j3d_loss * vis_mask[..., None, None].float()).sum() / vis_mask[..., None, None].float().sum().clamp_min(1.0)
        extra_loss += jointr_j3d_loss * jointr_j3d_weight
        extra_loss_dict["jointr_j3d_loss"] = jointr_j3d_loss

    transl_c_weight = ppl.weights.get("transl_c", 0.0)
    if transl_c_weight > 0.0 and "pred_cam" in model_output:
        pred_cam = model_output["pred_cam"]
        gt_transl = inputs["smpl_params_c"]["transl"]
        gt_pred_cam = get_a_pred_cam(gt_transl, inputs["bbx_xys"], inputs["K_fullimg"])
        gt_pred_cam[gt_pred_cam.isinf()] = -1

        gt_j3d_z_min = inputs["gt_j3d"][..., 2].min(dim=-1)[0]
        valid_mask = (
            (gt_j3d_z_min > 0.3)
            * (gt_pred_cam[..., 0] > 0.3)
            * (gt_pred_cam[..., 0] < 5.0)
            * (gt_pred_cam[..., 1] > -3.0)
            * (gt_pred_cam[..., 1] < 3.0)
            * (gt_pred_cam[..., 2] > -3.0)
            * (gt_pred_cam[..., 2] < 3.0)
            * (inputs["bbx_xys"][..., 2] > 0)
        )[..., None]
        transl_c_loss = F.mse_loss(pred_cam, gt_pred_cam, reduction="none")
        transl_c_loss = (transl_c_loss * mask[..., None] * valid_mask).mean()
        extra_loss += transl_c_loss * transl_c_weight
        extra_loss_dict["transl_c_loss"] = transl_c_loss

    cr_verts_weight = ppl.weights.get("cr_verts", 0.0)
    verts_2d_weight = ppl.weights.get("verts2d", 0.0)
    pred_c_verts437 = None
    if cr_verts_weight > 0.0 or verts_2d_weight > 0.0:
        pred_c_verts437, pred_c_j17 = ppl.endecoder.smplx_model(
            **outputs["pred_smpl_params_incam"]
        )
        root_ = pred_c_j17[:, :, [11, 12], :].mean(-2, keepdim=True)
        pred_cr_verts437 = pred_c_verts437 - root_

        if cr_verts_weight > 0.0:
            gt_cr_verts437 = inputs["gt_cr_verts437"]
            cr_vert_loss = F.mse_loss(pred_cr_verts437, gt_cr_verts437, reduction="none")
            cr_vert_loss = (cr_vert_loss * mask[:, :, None, None]).mean()
            extra_loss += cr_vert_loss * cr_verts_weight
            extra_loss_dict["cr_vert_loss"] = cr_vert_loss

        if verts_2d_weight > 0.0:
            gt_c_verts437 = inputs["gt_c_verts437"]
            pred_c_verts437_z0_mask = pred_c_verts437[..., 2].abs() <= reproj_z_thr
            pred_c_verts437[pred_c_verts437_z0_mask] = reproj_z_thr
            gt_c_verts437_z0_mask = gt_c_verts437[..., 2].abs() <= reproj_z_thr
            gt_c_verts437[gt_c_verts437_z0_mask] = reproj_z_thr

            pred_verts2d_01 = project_to_bi01(
                pred_c_verts437, inputs["bbx_xys"], inputs["K_fullimg"]
            )
            gt_verts2d_01 = project_to_bi01(
                gt_c_verts437, inputs["bbx_xys"], inputs["K_fullimg"]
            )

            valid_mask = (
                (gt_c_verts437[..., 2] > reproj_z_thr)
                * (pred_c_verts437[..., 2] > reproj_z_thr)
                * (gt_verts2d_01[..., 0] > 0.0)
                * (gt_verts2d_01[..., 0] < 1.0)
                * (gt_verts2d_01[..., 1] > 0.0)
                * (gt_verts2d_01[..., 1] < 1.0)
            )[..., None]
            valid_mask[~mask_reproj] = False
            verts2d_loss = F.mse_loss(pred_verts2d_01, gt_verts2d_01, reduction="none")
            verts2d_loss = (verts2d_loss * mask[..., None, None] * valid_mask).mean()
            extra_loss += verts2d_loss * verts_2d_weight
            extra_loss_dict["verts2d_loss"] = verts2d_loss

    consistency_weight = ppl.weights.get("joint_bone_consistency", 0.0)
    if (
        consistency_weight > 0.0
        and ppl.endecoder is not None
        and "joint_pos" in outputs["decode_dict"]
    ):
        # Consistency loss between the explicit joint-position slice and FK from pose.
        # It keeps the two prediction branches aligned so pose and joints do not
        # drift into separate, internally inconsistent explanations.
        pred_joint_pos = outputs["decode_dict"]["joint_pos"]  # (B, L, 21, 3)
        pred_fk_j3d = ppl.endecoder.fk_v2(**outputs["pred_smpl_params_incam"])[:, :, 1:22, :]

        joint_consistency_mask = vis_mask[..., None, None].float().expand_as(pred_joint_pos)
        joint_consistency_loss = F.smooth_l1_loss(
            pred_joint_pos,
            pred_fk_j3d,
            reduction="none",
            beta=0.02,
        )
        joint_consistency_loss = (
            joint_consistency_loss * joint_consistency_mask
        ).sum() / joint_consistency_mask.sum().clamp_min(1.0)

        joint_ids = torch.tensor(_SINGLE_PARENT_BONE_JOINTS, device=pred_joint_pos.device, dtype=torch.long)
        parent_ids = torch.tensor(_SINGLE_PARENT_BONE_PARENTS, device=pred_joint_pos.device, dtype=torch.long)
        pred_joint_bone = pred_joint_pos[:, :, joint_ids, :] - pred_joint_pos[:, :, parent_ids, :]
        pred_fk_bone = pred_fk_j3d[:, :, joint_ids, :] - pred_fk_j3d[:, :, parent_ids, :]
        bone_consistency_mask = vis_mask[..., None, None].float().expand_as(pred_joint_bone)
        bone_consistency_loss = F.smooth_l1_loss(
            pred_joint_bone,
            pred_fk_bone,
            reduction="none",
            beta=0.02,
        )
        bone_consistency_loss = (
            bone_consistency_loss * bone_consistency_mask
        ).sum() / bone_consistency_mask.sum().clamp_min(1.0)

        joint_bone_consistency_loss = joint_consistency_loss + bone_consistency_loss
        extra_loss += joint_bone_consistency_loss * consistency_weight
        extra_loss_dict["joint_bone_consistency_loss"] = joint_bone_consistency_loss
        extra_loss_dict["joint_consistency_loss"] = joint_consistency_loss
        extra_loss_dict["bone_consistency_loss"] = bone_consistency_loss

    fk_weight = ppl.weights.get("fk_j3d", 0.0)
    if fk_weight > 0 and ppl.endecoder is not None and "target_body_pose" in inputs:
        # Reprojection-style FK loss on predicted joints in normalized bbox space.
        # This ties pose predictions back to image-space evidence while still
        # flowing gradients through the differentiable in-camera kinematic chain.
        pred_c_j3d = torch.cat(
            [pred_c_j3d[..., :2], pred_c_j3d[..., 2:3].clamp_min(reproj_z_thr)],
            dim=-1,
        )
        gt_c_j3d = torch.cat(
            [gt_c_j3d[..., :2], gt_c_j3d[..., 2:3].clamp_min(reproj_z_thr)],
            dim=-1,
        )

        pred_j2d_01 = project_to_bi01(pred_c_j3d, inputs["bbx_xys"], inputs["K_fullimg"])
        gt_j2d_01 = project_to_bi01(gt_c_j3d, inputs["bbx_xys"], inputs["K_fullimg"])

        valid_mask = (
            (gt_c_j3d[..., 2] > reproj_z_thr)
            * (pred_c_j3d[..., 2] > reproj_z_thr)
            * (gt_j2d_01[..., 0] > 0.0)
            * (gt_j2d_01[..., 0] < 1.0)
            * (gt_j2d_01[..., 1] > 0.0)
            * (gt_j2d_01[..., 1] < 1.0)
        )[..., None]
        mask_reproj = ~inputs["mask"]["spv_incam_only"]
        valid_mask[~mask_reproj] = False

        limb_mask_pos = (
            inputs["observed_mask"][..., None].float()
            * vis_mask[..., None, None].float()
        )
        fk_loss = F.mse_loss(
            pred_j2d_01[:, :, 1:, :], gt_j2d_01[:, :, 1:, :], reduction="none"
        )
        loss_mask = limb_mask_pos * valid_mask[:, :, 1:, :]
        fk_loss = (fk_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
        extra_loss += fk_loss * fk_weight
        extra_loss_dict["fk_j3d_loss"] = fk_loss

    epoch = int(inputs.get("current_epoch", 0))
    proj_direct_weight = get_scheduled_loss_weight(
        ppl.weights.get("proj_direct", 0.0),
        epoch,
        ppl.args.get("loss_schedule", {}).get("proj_direct", None),
    )
    if (
        proj_direct_weight > 0.0
        and ppl.endecoder is not None
        and "gt_j3d" in inputs
        and "condition_mask" in inputs
        and "j2d_visible_mask" in inputs["condition_mask"]
    ):
        pred_j2d_px = perspective_projection(pred_c_j3d, inputs["K_fullimg"])
        gt_j2d_px = perspective_projection(gt_c_j3d, inputs["K_fullimg"])

        direct_joint_idx = [3, 4, 6, 7, 15, 16, 17, 18, 19, 20]
        direct_mask = torch.zeros(
            gt_c_j3d.shape[:3], device=gt_c_j3d.device, dtype=torch.bool
        )
        direct_mask[..., direct_joint_idx] = True

        valid_proj_mask = (
            (gt_c_j3d[..., 2] > reproj_z_thr)
            & (pred_c_j3d[..., 2] > reproj_z_thr)
            & vis_mask[..., None]
        )
        # proj_mask = (direct_mask & visible_mask & valid_proj_mask)[..., None].float()
        proj_mask = (direct_mask & valid_proj_mask)[..., None].float()

        proj_direct_loss = F.smooth_l1_loss(
            pred_j2d_px,
            gt_j2d_px,
            reduction="none",
            beta=4.0,
        )
        proj_direct_loss = (proj_direct_loss * proj_mask).sum() / proj_mask.sum().clamp_min(1.0)
        extra_loss += proj_direct_loss * proj_direct_weight
        extra_loss_dict["proj_direct_loss"] = proj_direct_loss

    return extra_loss, extra_loss_dict


def compute_extra_global_loss_inpaint(inputs, outputs, ppl, mode):
    extra_loss_dict = {}
    extra_loss = 0
    return extra_loss, extra_loss_dict
