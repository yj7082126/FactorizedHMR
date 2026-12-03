from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from PIL import Image, ImageDraw

from factorized_hmr.utils.vis.renderer import MainRenderer


class VisSparseToSmplxCallback(pl.Callback):
    """Render 3DPW sparse-to-SMPLX validation sanity checks.

    Each rendered frame is a row of:
    raw image, GT mesh, Stage-1 anchored mesh, input v437 points, refined mesh.
    """

    def __init__(
        self,
        save_dir: str = "vis_sparse_to_smplx",
        frame_indices: list = None,
        vis_every_n_val: int = 1,
        point_radius: int = 2,
    ):
        super().__init__()
        self.save_dir_rel = save_dir
        self.frame_indices = frame_indices if frame_indices is not None else [0, 10, 20, 30]
        self.vis_every_n_val = vis_every_n_val
        self.point_radius = point_radius
        self.renderer = None
        self._rendered_epochs = set()

    def _get_renderer(self):
        if self.renderer is None:
            self.renderer = MainRenderer()
        return self.renderer

    def _ddp_barrier(self):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

    def _is_3dpw(self, batch):
        meta = batch.get("meta", None)
        if not meta:
            return False
        return meta[0].get("dataset_id") == "3DPW"

    def _valid_frame_indices(self, batch):
        if isinstance(batch["length"], torch.Tensor):
            length = int(batch["length"][0].item())
        else:
            length = int(batch["length"][0])
        indices = []
        for idx in self.frame_indices:
            frame_idx = idx if idx >= 0 else length + idx
            frame_idx = max(0, min(length - 1, int(frame_idx)))
            if frame_idx not in indices:
                indices.append(frame_idx)
        return indices

    def _slice_params(self, params, frame_idx):
        sliced = {}
        for key, value in params.items():
            if isinstance(value, torch.Tensor):
                if value.dim() >= 3 and value.shape[0] == 1:
                    value = value[0]
                if value.dim() >= 2:
                    value = value[frame_idx : frame_idx + 1]
            sliced[key] = value
        return sliced

    def _render_cam_mesh(self, params, frame_idx, render_kwargs):
        renderer = self._get_renderer()
        params_i = self._slice_params(params, frame_idx)
        verts, _ = renderer.set_camera_vertices(params_i, use_smplx=False)
        raw = renderer.get_raw_img(frame_idx, **render_kwargs)
        return renderer.get_cam_img(
            verts[0],
            background=raw,
            render_for="pred",
            **render_kwargs,
        )

    def _render_gt_mesh(self, frame_idx, render_kwargs):
        renderer = self._get_renderer()
        smpl_params_i = self._slice_params(render_kwargs["smpl_params"], frame_idx)
        T_w2c_i = render_kwargs["T_w2c"][frame_idx : frame_idx + 1]
        _, gt_c_verts = renderer.set_gt_vertices(smpl_params_i, T_w2c_i)
        raw = renderer.get_raw_img(frame_idx, **render_kwargs)
        return renderer.get_cam_img(
            gt_c_verts[0],
            background=raw,
            colors=[0.5, 0.8, 0.5],
            render_for="gt",
            **render_kwargs,
        )

    def _render_v437_points(self, points, frame_idx, raw, render_kwargs):
        if points is None:
            return raw
        if points.dim() == 4:
            points = points[0]
        if points.dim() != 3:
            return raw

        points_i = points[frame_idx].detach().cpu()
        K = render_kwargs["K_pred"]
        if isinstance(K, torch.Tensor):
            K = K.detach().cpu()
            if K.dim() == 3:
                K = K[frame_idx]
        else:
            K = torch.as_tensor(K, dtype=points_i.dtype)

        z = points_i[:, 2].clamp_min(1e-6)
        pts2d = torch.stack(
            [
                K[0, 0] * points_i[:, 0] / z + K[0, 2],
                K[1, 1] * points_i[:, 1] / z + K[1, 2],
            ],
            dim=-1,
        ).numpy()

        image = Image.fromarray(raw.copy())
        draw = ImageDraw.Draw(image)
        r = int(self.point_radius)
        width, height = image.size
        for x, y in pts2d:
            if x < 0 or y < 0 or x >= width or y >= height:
                continue
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 80, 40))
        return np.array(image)

    @torch.no_grad()
    def on_predict_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ):
        del pl_module, batch_idx, dataloader_idx
        if outputs is None or not self._is_3dpw(batch):
            return
        if self.vis_every_n_val <= 0 or trainer.current_epoch % self.vis_every_n_val != 0:
            return
        if trainer.current_epoch in self._rendered_epochs:
            return
        if "pred_smpl_params_incam" not in outputs or "stage1_smpl_params_incam" not in outputs:
            return

        self._rendered_epochs.add(trainer.current_epoch)
        self._ddp_barrier()
        if getattr(trainer, "global_rank", 0) != 0:
            self._ddp_barrier()
            return

        if trainer.log_dir is not None:
            save_dir = Path(trainer.log_dir) / self.save_dir_rel
        else:
            save_dir = Path(self.save_dir_rel)
        save_dir.mkdir(parents=True, exist_ok=True)

        name = batch["meta_render"][0]["name"]
        renderer = self._get_renderer()
        render_kwargs = renderer.prepare_from_batch_outputs(batch)
        renderer.set_renderer(use_smplx=False, **render_kwargs)

        points = outputs.get("target_verts437", outputs.get("target_vertices_input"))
        rows = []
        for frame_idx in self._valid_frame_indices(batch):
            raw = renderer.get_raw_img(frame_idx, **render_kwargs)
            gt = self._render_gt_mesh(frame_idx, render_kwargs)
            stage1 = self._render_cam_mesh(
                outputs["stage1_smpl_params_incam"], frame_idx, render_kwargs
            )
            v437 = self._render_v437_points(points, frame_idx, raw, render_kwargs)
            refined = self._render_cam_mesh(
                outputs["pred_smpl_params_incam"], frame_idx, render_kwargs
            )
            rows.append(np.concatenate([raw, gt, stage1, v437, refined], axis=1))

        if not rows:
            self._ddp_barrier()
            return
        grid = np.vstack(rows)
        save_path = save_dir / f"{name}_ep{trainer.current_epoch:04d}.png"
        Image.fromarray(grid).save(save_path)

        if (
            trainer.logger is not None
            and hasattr(trainer.logger, "experiment")
            and hasattr(trainer.logger.experiment, "add_image")
        ):
            img_t = torch.from_numpy(grid).permute(2, 0, 1).float() / 255.0
            trainer.logger.experiment.add_image(
                f"vis_sparse_to_smplx/{name}",
                img_t,
                global_step=trainer.global_step,
            )
        self._ddp_barrier()

    on_validation_batch_end = on_predict_batch_end
    on_test_batch_end = on_predict_batch_end
