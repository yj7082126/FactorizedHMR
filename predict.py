#!/usr/bin/env python
import argparse
import builtins
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import hydra
import imageio.v3 as iio
import torch
from hydra import compose, initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

from factorized_hmr.utils.geo.hmr_cam import estimate_K, get_bbx_xys_from_xyxy
from factorized_hmr.utils.net_utils import detach_to_cpu
from factorized_hmr.utils.preproc import Extractor, SimpleVO, Tracker, VitPoseExtractor
from factorized_hmr.utils.tools import overwrite_cfg_from_hparams
from factorized_hmr.utils.video_io_utils import get_writer
from factorized_hmr.utils.vis.renderer import MainRenderer


DEFAULT_GVHMR_CKPT = "inputs/checkpoints/gvhmr/gvhmr_siga24_release.ckpt"
DEFAULT_TORSO_EXP = "gvhmr_torso"
DEFAULT_TORSO_HPARAMS = f'inputs/checkpoints/gvhmr_torsoonly/{DEFAULT_TORSO_EXP}_/version_12/hparams.yaml'
DEFAULT_TORSO_CKPT = f'inputs/checkpoints/gvhmr_torsoonly/{DEFAULT_TORSO_EXP}_/version_12/checkpoints/s300000.ckpt'
DEFAULT_BODY_EXP = "inpaint_v3"
DEFAULT_BODY_HPARAMS = f'inputs/checkpoints/inpaint_mixed_v3/{DEFAULT_BODY_EXP}_/version_59/hparams.yaml'
DEFAULT_BODY_CKPT    = f'inputs/checkpoints/inpaint_mixed_v3/{DEFAULT_BODY_EXP}_/version_59/checkpoints/s120000.ckpt'
DEFAULT_TORSO_ZERO_INDICES = "2,5,8,11"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run FactorizedHMR prediction on one raw video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--gvhmr",
        action="store_true",
        help="Run only plain GVHMR prediction and skip the two-stage pipeline.",
    )
    parser.add_argument(
        "--torso-source",
        choices=["gvhmr", "torso_inpaint"],
        default="torso_inpaint",
        help="Model used for the torso/stage-1 prediction.",
    )
    parser.add_argument("--gvhmr-ckpt", default=DEFAULT_GVHMR_CKPT)
    parser.add_argument("--torso-exp", default=DEFAULT_TORSO_EXP)
    parser.add_argument("--torso-hparams", default=DEFAULT_TORSO_HPARAMS)
    parser.add_argument("--torso-ckpt", default=DEFAULT_TORSO_CKPT)
    parser.add_argument(
        "--torso-zero-indices",
        default=DEFAULT_TORSO_ZERO_INDICES,
        help="Comma-separated body_pose column indices to zero after torso_inpaint prediction. Empty string disables it.",
    )
    parser.add_argument("--body-exp", default=DEFAULT_BODY_EXP)
    parser.add_argument("--body-hparams", default=DEFAULT_BODY_HPARAMS)
    parser.add_argument("--body-ckpt", default=DEFAULT_BODY_CKPT)
    parser.add_argument("--track-id", type=int, default=None)
    parser.add_argument("--yolo-conf", type=float, default=0.5)
    parser.add_argument("--img-ds", type=float, default=0.5)
    parser.add_argument("--rotate", type=int, default=0)
    parser.add_argument("--vo-scale", type=float, default=0.5)
    parser.add_argument("--vo-step", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2048)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--render-elements",
        nargs="+",
        default=["raw_annot", "cam_raw", "global"],
    )
    parser.add_argument("--render-fps", type=int, default=30)
    parser.add_argument("--render-crf", type=int, default=23)
    parser.add_argument("--render-beta", type=float, default=2.0)
    return parser.parse_args()


def resolve_path(path_str):
    return str((REPO_ROOT / path_str).resolve()) if not Path(path_str).is_absolute() else str(Path(path_str).resolve())


def parse_index_list(value):
    if value is None:
        return []
    text = value.strip()
    if not text:
        return []
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def load_demo_gvhmr_model(ckpt_path, device):
    GlobalHydra.instance().clear()
    with initialize_config_module(version_base="1.3", config_module="factorized_hmr.configs"):
        cfg = compose(config_name="demo", overrides=["exp=gvhmr_default"])
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(resolve_path(ckpt_path))
    model = model.eval().to(device)
    if hasattr(model, "pipeline"):
        model.pipeline.training = False
    return model


def load_train_model(exp_name, hparams_path, ckpt_path, device):
    if not hparams_path or not ckpt_path:
        raise ValueError(f"{exp_name} requires both hparams and checkpoint paths.")
    # The saved torso hparams use ${eval:...} for joint and output dimensions.
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", builtins.eval)
    GlobalHydra.instance().clear()
    with initialize_config_module(version_base="1.3", config_module="factorized_hmr.configs"):
        cfg = compose(config_name="train", overrides=[f"exp={exp_name}"])
    cfg = overwrite_cfg_from_hparams(cfg, resolve_path(hparams_path))
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(resolve_path(ckpt_path))
    model = model.eval().to(device)
    if hasattr(model, "pipeline"):
        model.pipeline.training = False
        if hasattr(model.pipeline, "denoiser3d"):
            model.pipeline.denoiser3d.training = False
    return model


def print_track_summary(id_to_frame_ids, id_sorted):
    for track_id in id_sorted:
        frames = id_to_frame_ids[track_id]
        ranges = []
        start = prev = frames[0]
        for frame_id in frames[1:]:
            if frame_id == prev + 1:
                prev = frame_id
                continue
            ranges.append((start, prev))
            start = prev = frame_id
        ranges.append((start, prev))
        print(f"track id {track_id}: {len(frames)} frames, ranges: {ranges}")


@dataclass
class FactorizedHMRRuntime:
    """Reusable preprocessing and lazily loaded prediction models."""

    tracker: Tracker
    pose_extractor: VitPoseExtractor
    feature_extractor: Extractor
    device: torch.device
    torso_source: str = "torso_inpaint"
    gvhmr_ckpt: str = DEFAULT_GVHMR_CKPT
    torso_exp: str = DEFAULT_TORSO_EXP
    torso_hparams: str = DEFAULT_TORSO_HPARAMS
    torso_ckpt: str = DEFAULT_TORSO_CKPT
    torso_zero_indices: str = DEFAULT_TORSO_ZERO_INDICES
    body_exp: str = DEFAULT_BODY_EXP
    body_hparams: str = DEFAULT_BODY_HPARAMS
    body_ckpt: str = DEFAULT_BODY_CKPT
    _torso_model: object = field(default=None, init=False, repr=False)
    _body_model: object = field(default=None, init=False, repr=False)

    @classmethod
    def load(
        cls,
        device="cuda",
        torso_source="torso_inpaint",
        gvhmr_ckpt=DEFAULT_GVHMR_CKPT,
        torso_exp=DEFAULT_TORSO_EXP,
        torso_hparams=DEFAULT_TORSO_HPARAMS,
        torso_ckpt=DEFAULT_TORSO_CKPT,
        torso_zero_indices=DEFAULT_TORSO_ZERO_INDICES,
        body_exp=DEFAULT_BODY_EXP,
        body_hparams=DEFAULT_BODY_HPARAMS,
        body_ckpt=DEFAULT_BODY_CKPT,
    ):
        if torso_source not in ("gvhmr", "torso_inpaint"):
            raise ValueError(f"Unknown torso source: {torso_source}")
        return cls(
            tracker=Tracker(),
            pose_extractor=VitPoseExtractor(),
            feature_extractor=Extractor(),
            device=torch.device(device),
            torso_source=torso_source,
            gvhmr_ckpt=gvhmr_ckpt,
            torso_exp=torso_exp,
            torso_hparams=torso_hparams,
            torso_ckpt=torso_ckpt,
            torso_zero_indices=torso_zero_indices,
            body_exp=body_exp,
            body_hparams=body_hparams,
            body_ckpt=body_ckpt,
        )

    @property
    def torso_model(self):
        if self._torso_model is None:
            if self.torso_source == "gvhmr":
                self._torso_model = load_demo_gvhmr_model(self.gvhmr_ckpt, self.device)
            else:
                self._torso_model = load_train_model(
                    self.torso_exp, self.torso_hparams, self.torso_ckpt, self.device
                )
        return self._torso_model

    @property
    def body_model(self):
        if not self.body_ckpt:
            raise RuntimeError("This runtime has no body-stage checkpoint.")
        if self._body_model is None:
            self._body_model = load_train_model(
                self.body_exp, self.body_hparams, self.body_ckpt, self.device
            )
        return self._body_model

    def preprocess_video(
        self,
        video_path,
        track_id=None,
        yolo_conf=0.5,
        img_ds=0.5,
        rotate=0,
        vo_scale=0.5,
        vo_step=8,
    ):
        return preprocess_video(
            video_path=video_path,
            track_id=track_id,
            yolo_conf=yolo_conf,
            img_ds=img_ds,
            rotate=rotate,
            vo_scale=vo_scale,
            vo_step=vo_step,
            runtime=self,
        )

    def run_torso_stage(self, prep):
        zero_indices = (
            parse_index_list(self.torso_zero_indices)
            if self.torso_source == "torso_inpaint"
            else []
        )
        return run_torso_stage(self.torso_model, self.torso_source, prep, zero_indices)

    def run_body_stage(self, prep, torso_pred):
        return run_body_stage(self.body_model, prep, torso_pred)


def preprocess_video(video_path, track_id, yolo_conf, img_ds, rotate, vo_scale, vo_step, *, runtime=None):
    """Preprocess one video, optionally reusing an existing model runtime."""
    if runtime is None:
        runtime = FactorizedHMRRuntime.load()

    length, height, width, _ = iio.improps(video_path, plugin="pyav").shape
    k_fullimg = estimate_K(width, height).repeat(length, 1, 1)

    track_history = runtime.tracker.track(video_path, conf=yolo_conf)
    id_to_frame_ids, id_to_bbx_xyxys, id_sorted = runtime.tracker.sort_track_length(track_history, video_path)
    print_track_summary(id_to_frame_ids, id_sorted)

    selected_track_id = id_sorted[0] if track_id is None else track_id
    if selected_track_id not in id_to_frame_ids:
        raise ValueError(f"track_id={selected_track_id} not found. Available ids: {id_sorted}")

    frame_ids = torch.tensor(id_to_frame_ids[selected_track_id])
    bbx_xyxys = torch.tensor(id_to_bbx_xyxys[selected_track_id])
    bbx_xyxy = runtime.tracker.interpolate_smooth_bbx(frame_ids, bbx_xyxys, length=length)
    bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()

    vitpose = runtime.pose_extractor.extract(str(video_path), bbx_xys, img_ds=img_ds, rotate=rotate)
    vit_features = runtime.feature_extractor.extract_video_features(
        str(video_path), bbx_xys, img_ds=img_ds, rotate=rotate
    )
    simple_vo = SimpleVO(video_path, scale=vo_scale, step=vo_step, method="sift")
    vo_results = simple_vo.compute()
    r_w2c = torch.from_numpy(vo_results[:, :3, :3])
    t_w2c = torch.from_numpy(vo_results[:, :3, 3])

    return {
        "video_path": str(Path(video_path).resolve()),
        "length": length,
        "height": height,
        "width": width,
        "K_fullimg": k_fullimg,
        "bbx_xys": bbx_xys,
        "vitpose": vitpose,
        "vit_features": vit_features,
        "R_w2c": r_w2c,
        "t_w2c": t_w2c,
        "track_id": selected_track_id,
    }


def run_torso_stage(model, torso_source, prep, zero_indices):
    if torso_source == "gvhmr":
        data = model.get_data_for_predict(
            prep["length"],
            prep["height"],
            prep["width"],
            prep["K_fullimg"],
            prep["bbx_xys"],
            prep["vitpose"],
            prep["vit_features"],
            prep["R_w2c"],
            prep["t_w2c"],
        )
        data["meta_render"]["video_path"] = prep.get("video_path")
        pred = model.predict(data, static_cam=False, postproc=True)
        return data, pred

    data = model.get_data_for_predict(
        prep["length"],
        prep["height"],
        prep["width"],
        prep["K_fullimg"],
        prep["bbx_xys"],
        prep["vitpose"],
        prep["vit_features"],
        prep["R_w2c"],
        prep["t_w2c"],
    )
    data["meta_render"]["video_path"] = prep.get("video_path")
    pred = model.predict(data, postproc=True)
    if zero_indices:
        for key in ("pred_smpl_params_incam", "pred_smpl_params_global"):
            pred[key]["body_pose"][:, zero_indices] = 0
    return data, pred


def run_body_stage(model, prep, torso_pred):
    data = model.get_data_for_predict(
        prep["length"],
        prep["height"],
        prep["width"],
        torso_pred["pred_smpl_params_incam"].copy(),
        torso_pred["pred_smpl_params_global"].copy(),
        prep["K_fullimg"],
        prep["bbx_xys"],
        prep["vitpose"],
        prep["vit_features"],
        prep["R_w2c"],
    )
    data["meta_render"]["video_path"] = prep.get("video_path")
    pred = model.predict(data)
    return data, pred

def render_video(renderer, data, pred, output_path, 
                 elements = ['raw_annot', 'cam_raw', 'global'], 
                 fps = 30, crf = 23, beta = 2.0):
    render_kwargs = renderer.prepare_from_batch_outputs(data, batch_type="raw")
    renderer.set_renderer(**render_kwargs)
    writer = get_writer(output_path, fps=fps, crf=crf)
    num_frames = int(data["length"].item()) if torch.is_tensor(data["length"]) else int(data["length"])
    try:
        for frame_idx in tqdm(range(num_frames), desc="Rendering"):
            row, _ = renderer(
                i=frame_idx,
                outputs=pred,
                elements=elements,
                use_smplx=False,
                beta=beta,
                plugin="pyav",
                **render_kwargs,
            )
            writer.write_frame(row)
    finally:
        writer.close()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("predict.py currently requires CUDA.")

    if args.gvhmr:
        args.torso_source = "gvhmr"
        args.body_ckpt = None

    seed_everything(args.seed)
    device = torch.device("cuda")
    video_path = Path(resolve_path(args.video_path))
    output_dir = Path(resolve_path(args.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    runtime = FactorizedHMRRuntime.load(
        device=device,
        torso_source=args.torso_source,
        gvhmr_ckpt=args.gvhmr_ckpt,
        torso_exp=args.torso_exp,
        torso_hparams=args.torso_hparams,
        torso_ckpt=args.torso_ckpt,
        torso_zero_indices=args.torso_zero_indices,
        body_exp=args.body_exp,
        body_hparams=args.body_hparams,
        body_ckpt=args.body_ckpt,
    )
    prep = runtime.preprocess_video(
        video_path=video_path,
        track_id=args.track_id,
        yolo_conf=args.yolo_conf,
        img_ds=args.img_ds,
        rotate=args.rotate,
        vo_scale=args.vo_scale,
        vo_step=args.vo_step,
    )
    print(f"selected track id: {prep['track_id']}")

    torso_data, torso_pred = runtime.run_torso_stage(prep=prep)
    torch.save(detach_to_cpu(torso_pred), output_dir / "torso_pred.pt")

    final_data = torso_data
    final_pred = torso_pred
    if runtime.body_ckpt:
        final_data, final_pred = runtime.run_body_stage(
            prep=prep,
            torso_pred=torso_pred,
        )
        torch.save(detach_to_cpu(final_pred), output_dir / "final_pred.pt")
    else:
        torch.save(detach_to_cpu(final_pred), output_dir / "final_pred.pt")

    if args.render:
        renderer = MainRenderer()
        render_path = output_dir / "render.mp4"
        render_video(
            renderer=renderer,
            data=final_data,
            pred=final_pred,
            output_path=render_path,
            elements=args.render_elements,
            fps=args.render_fps,
            crf=args.render_crf,
            beta=args.render_beta,
        )
        print(f"saved render video: {render_path}")

    print(f"saved torso prediction: {output_dir / 'torso_pred.pt'}")
    print(f"saved final prediction: {output_dir / 'final_pred.pt'}")


if __name__ == "__main__":
    main()
