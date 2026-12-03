from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from PIL import Image

from factorized_hmr.utils.vis.renderer import MainRenderer


class VisInpaintCallback(pl.Callback):
    """Render raw, GT camera mesh, and predicted camera mesh for inpainting validation."""

    def __init__(
        self,
        save_dir: str = "vis_inpaint",
        frame_indices: list = None,
        vis_every_n_val: int = 1,
    ):
        super().__init__()
        self.save_dir_rel = save_dir
        self.frame_indices = frame_indices if frame_indices is not None else [0, 10, 20, 30]
        self.vis_every_n_val = vis_every_n_val
        self.renderer = MainRenderer()

    @torch.no_grad()
    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        # Only visualise the first video of the epoch
        if batch_idx != 0:
            return
        # Frequency gate
        if self.vis_every_n_val <= 0 or trainer.current_epoch % self.vis_every_n_val != 0:
            return
        if outputs is None or "pred_smpl_params_global" not in outputs:
            return
        
        # Build save_dir relative to the current run's log directory
        if trainer.log_dir is not None:
            save_dir = Path(trainer.log_dir) / self.save_dir_rel
        else:
            save_dir = Path(self.save_dir_rel)
        save_dir.mkdir(parents=True, exist_ok=True)

        name = batch["meta_render"][0]["name"]


        render_kwargs = self.renderer.prepare_from_batch_outputs(batch)
        self.renderer.set_renderer(**render_kwargs)
        self.renderer.set_init(outputs, elements=["cam_gt", "cam_raw"], use_smplx=False, **render_kwargs)
        rows = []
        for i in self.frame_indices:
            row, render_results = self.renderer(
                i=i,
                elements=["cam_gt", "cam_raw"],
                **render_kwargs,
            )
            rows.append(row)

        grid = np.vstack(rows)  # (H * n_frames, W * 4, 3)

        # meta_render is collated as a list of dicts (collate_fn: keys starting with "meta")
        epoch = trainer.current_epoch
        save_path = save_dir / f"{name}_ep{epoch:04d}.png"
        Image.fromarray(grid).save(save_path)

        # Log to TensorBoard
        if trainer.logger is not None:
            img_t = torch.from_numpy(grid).permute(2, 0, 1).float() / 255.0  # (3, H, W)
            trainer.logger.experiment.add_image(
                f"vis_inpaint/{name}", img_t, global_step=trainer.global_step
            )

    on_validation_batch_end = on_predict_batch_end
    on_test_batch_end = on_predict_batch_end
