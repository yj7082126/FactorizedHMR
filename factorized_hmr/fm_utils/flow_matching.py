from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Generator, Optional

import torch

from .losses import masked_mean_square


@dataclass
class PathSample:
    x_t: torch.Tensor
    dx_t: torch.Tensor
    x_0: torch.Tensor
    x_1: torch.Tensor
    t: torch.Tensor


class FlowMatchingProcess:
    """Compatibility-shaped flow-matching process for linear conditional OT paths.

    This follows the same core transport used in many simple FM setups:
    x_t = (1 - t) * x_0 + t * x_1, with target velocity dx_t = x_1 - x_0.
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        num_inference_steps: int = 50,
        time_scaling: float = 1000.0,
        time_eps: float = 1e-5,
        ode_solver: str = "euler",
        ode_step_size: Optional[float] = None,
    ):
        self.num_timesteps = int(num_timesteps)
        self.original_num_steps = int(num_timesteps)
        self.num_inference_steps = int(num_inference_steps)
        self.time_scaling = float(time_scaling)
        self.time_eps = float(time_eps)
        self.ode_solver = str(ode_solver)
        self.ode_step_size = ode_step_size

    def clamp_time(self, t: torch.Tensor) -> torch.Tensor:
        return t.clamp(self.time_eps, 1.0 - self.time_eps)

    def _normalize_time(self, t: torch.Tensor) -> torch.Tensor:
        if not torch.is_floating_point(t):
            t = t.float()
        if torch.any(t > 1.0) or torch.any(t < 0.0):
            denom = max(self.original_num_steps - 1, 1)
            t = t / denom
        return self.clamp_time(t)

    def _scale_timesteps(self, t: torch.Tensor) -> torch.Tensor:
        t = self._normalize_time(t)
        max_index = max(int(round(self.time_scaling)) - 1, self.original_num_steps - 1, 0)
        scaled = torch.round(t * max_index)
        return scaled.clamp_(0, max_index).long()

    def sample_path(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        known_mask: Optional[torch.Tensor] = None,
    ) -> PathSample:
        t = self._normalize_time(t)
        if noise is None:
            noise = torch.randn_like(x_start)
        view_t = self._expand_time(t, x_start)
        x_t = (1.0 - view_t) * noise + view_t * x_start
        x_t = _apply_known_values(x_t, x_start, known_mask)
        dx_t = x_start - noise
        return PathSample(x_t=x_t, dx_t=dx_t, x_0=noise, x_1=x_start, t=t)

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        known_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.sample_path(
            x_start=x_start,
            t=t,
            noise=noise,
            known_mask=known_mask,
        ).x_t

    def velocity_to_target(
        self, velocity: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        t = self._normalize_time(t)
        view_t = self._expand_time(t, x_t)
        return x_t + (1.0 - view_t) * velocity

    def target_to_velocity(
        self, x_1: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        t = self._normalize_time(t)
        view_t = self._expand_time(t, x_t)
        return (x_1 - x_t) / (1.0 - view_t).clamp_min(self.time_eps)

    def training_losses(
        self,
        model,
        x_start: torch.Tensor,
        t: torch.Tensor,
        model_kwargs: Optional[Dict] = None,
        noise: Optional[torch.Tensor] = None,
        dataset=None,
        observed_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        del dataset
        model_kwargs = {} if model_kwargs is None else model_kwargs
        path_sample = self.sample_path(
            x_start=x_start, t=t, noise=noise, known_mask=observed_mask
        )
        model_output = model(
            path_sample.x_t,
            self._scale_timesteps(path_sample.t),
            **model_kwargs,
        )

        aux_output = {}
        if isinstance(model_output, dict):
            aux_output = dict(model_output)
            velocity = self._resolve_velocity_output(model_output, path_sample)
        else:
            velocity = model_output

        mask = None
        if isinstance(model_kwargs.get("y"), dict):
            mask = model_kwargs["y"].get("mask")
        if mask is None:
            mask = observed_mask

        velocity_mse = masked_mean_square(velocity, path_sample.dx_t, mask=mask)
        pred_xstart = self.velocity_to_target(velocity, path_sample.x_t, path_sample.t)

        terms = {
            "loss": velocity_mse,
            "velocity_mse": velocity_mse,
            "pred_xstart": pred_xstart,
            "pred_x_start": pred_xstart,
            "x_t": path_sample.x_t,
            "target_velocity": path_sample.dx_t,
        }
        terms.update(aux_output)
        return terms

    def ddim_sample_loop_with_aux(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        model_kwargs_modify_fn=None,
        device=None,
        progress=False,
        eta=0.0,
        skip_timesteps=0,
        repeat_final_timesteps=None,
        init_image=None,
        randomize_class=False,
        cond_fn_with_grad=False,
        dump_steps=None,
        const_noise=False,
        target_motion=None,
        guide=None,
        update_sample_fn=None,
        guide_2d=None,
        overwrite_2d=False,
        overwrite_data=None,
        guide_start_frac=0.0,
        known_mask=None,
        known_x=None,
        return_mid=False,
    ):
        del clip_denoised, denoised_fn, eta, dump_steps, const_noise
        del target_motion, guide, guide_2d, overwrite_2d, overwrite_data

        final = None
        intermediates = []
        for sample in self.ddim_sample_loop_progressive(
            model=model,
            shape=shape,
            noise=noise,
            model_kwargs=model_kwargs,
            model_kwargs_modify_fn=model_kwargs_modify_fn,
            device=device,
            progress=progress,
            skip_timesteps=skip_timesteps,
            repeat_final_timesteps=repeat_final_timesteps,
            init_image=init_image,
            randomize_class=randomize_class,
            cond_fn=cond_fn,
            cond_fn_with_grad=cond_fn_with_grad,
            update_sample_fn=update_sample_fn,
            guide_start_frac=guide_start_frac,
            known_x=known_x,
            known_mask=known_mask,
        ):
            intermediates.append(sample)
            final = sample

        if final is None:
            raise RuntimeError("Flow-matching sampling produced no outputs.")
        if return_mid:
            final["intermediates"] = intermediates
        return final

    def ddim_img2img_sample_loop(
        self,
        model,
        shape,
        ratio,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        model_kwargs_modify_fn=None,
        device=None,
        progress=False,
        eta=0.0,
        repeat_final_timesteps=None,
        init_image=None,
        randomize_class=False,
        cond_fn_with_grad=False,
        target_motion=None,
        guide=None,
        update_sample_fn=None,
        guide_2d=None,
        overwrite_2d=False,
        overwrite_data=None,
        inpaint_mask=None,
        exact_masking=None,
        guide_start_frac=0.7,
        return_mid=False,
        known_mask=None,
        known_x=None,
    ):
        del clip_denoised, denoised_fn, eta
        del target_motion, guide
        del guide_2d, overwrite_2d, overwrite_data

        if init_image is None:
            raise ValueError("init_image must be provided for ddim_img2img_sample_loop.")

        ratio = float(ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"ratio must be in [0, 1], got {ratio}.")

        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        if noise is None:
            noise = torch.randn(*shape, device=device)
        else:
            noise = noise.to(device)

        # In flow matching, t=0 is pure source noise and t=1 is the clean target.
        # An img2img noise ratio therefore maps to starting integration at
        # t_start = 1 - ratio.
        start_time = 1.0 - ratio
        skip_timesteps = int(round(start_time * self.num_inference_steps))
        skip_timesteps = min(max(skip_timesteps, 0), self.num_inference_steps - 1)

        if inpaint_mask is not None:
            inpaint_image = init_image

            def _mask_update_fn(
                img,
                out,
                i,
                is_final_repeat_timestep,
                before_repeat_timesteps,
                img_start,
            ):
                next_img = out["sample"]
                if update_sample_fn is not None:
                    next_img = _call_update_sample_fn(
                        update_sample_fn,
                        img,
                        out,
                        i,
                        is_final_repeat_timestep,
                        before_repeat_timesteps,
                        img_start,
                    )

                mask = inpaint_mask.to(device=next_img.device, dtype=next_img.dtype)
                ref = inpaint_image.to(device=next_img.device, dtype=next_img.dtype)
                ref_noise = noise.to(device=next_img.device, dtype=next_img.dtype)
                next_t = out["t"].to(device=next_img.device)
                ref_noised = self.q_sample(ref, next_t, ref_noise, known_mask=known_mask)
                return mask * ref_noised + (1.0 - mask) * next_img

            composed_update_sample_fn = _mask_update_fn
        else:
            composed_update_sample_fn = update_sample_fn

        final = None
        intermediates = []
        for sample in self.ddim_sample_loop_progressive(
            model=model,
            shape=shape,
            noise=noise,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            model_kwargs_modify_fn=model_kwargs_modify_fn,
            device=device,
            progress=progress,
            skip_timesteps=skip_timesteps,
            repeat_final_timesteps=repeat_final_timesteps,
            init_image=init_image,
            randomize_class=randomize_class,
            cond_fn_with_grad=cond_fn_with_grad,
            update_sample_fn=composed_update_sample_fn,
            guide_start_frac=guide_start_frac,
            known_x=known_x,
            known_mask=known_mask,
        ):
            intermediates.append(sample)
            final = sample

        if final is None:
            raise RuntimeError("Flow-matching img2img sampling produced no outputs.")
        if return_mid:
            final["intermediates"] = intermediates
        if inpaint_mask is not None and exact_masking:
            print("Applying exact masking to final output.")
            mask = inpaint_mask.to(device=final["sample"].device, dtype=final["sample"].dtype)
            ref = init_image.to(device=final["sample"].device, dtype=final["sample"].dtype)
            final["sample"] = mask * ref + (1.0 - mask) * final["sample"]
        return final

    def ddim_sample_loop_progressive(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        model_kwargs_modify_fn=None,
        device=None,
        progress=False,
        eta=0.0,
        skip_timesteps=0,
        repeat_final_timesteps=None,
        init_image=None,
        randomize_class=False,
        cond_fn_with_grad=False,
        target_motion=False,
        guide=None,
        update_sample_fn=None,
        guide_2d=None,
        overwrite_2d=False,
        overwrite_data=None,
        guide_start_frac=0.7,
        known_mask=None,
        known_x=None,
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        del clip_denoised, denoised_fn, eta
        del target_motion, guide
        del guide_2d, overwrite_2d, overwrite_data

        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        if noise is None:
            x = torch.randn(*shape, device=device)
        else:
            x = noise.to(device)

        x = _apply_known_values(x, known_x, known_mask)

        if skip_timesteps and init_image is None:
            init_image = torch.zeros_like(x)

        time_grid = torch.linspace(0.0, 1.0, self.num_inference_steps + 1, device=device)
        time_grid = time_grid[int(skip_timesteps) :]
        if time_grid.numel() < 2:
            time_grid = torch.tensor([0.0, 1.0], device=device)

        if init_image is not None:
            t0 = time_grid[0].expand(shape[0])
            x = self.q_sample(
                init_image.to(device),
                t0,
                noise=x,
                known_mask=known_mask,
            )

        img_start = x.clone()
        num_steps = max(time_grid.numel() - 1, 1)
        num_repeat_steps = 0
        if repeat_final_timesteps is not None:
            repeat_final_timesteps = str(repeat_final_timesteps)
            if "%" in repeat_final_timesteps:
                num_repeat_steps = int(
                    int(repeat_final_timesteps.replace("%", "")) / 100 * num_steps
                )
            else:
                num_repeat_steps = int(repeat_final_timesteps)
            num_repeat_steps = max(num_repeat_steps, 0)

        guide_start_frac = float(guide_start_frac)
        guide_start_frac = min(max(guide_start_frac, 0.0), 1.0)
        guide_start_step = min(int(guide_start_frac * num_steps), num_steps - 1)

        current = x
        total_steps = num_steps + num_repeat_steps
        if progress:
            from tqdm.auto import tqdm

            iterator = tqdm(range(total_steps))
        else:
            iterator = range(total_steps)

        for k in iterator:
            idx = min(k, num_steps - 1)
            t_cur = time_grid[idx]
            t_next = time_grid[idx + 1]
            dt = t_next - t_cur
            batch_t = torch.full((shape[0],), t_cur.item(), device=device)

            if randomize_class and isinstance(model_kwargs, dict) and "y" in model_kwargs:
                y = model_kwargs["y"]
                if torch.is_tensor(y) and getattr(model, "num_classes", None) is not None:
                    model_kwargs["y"] = torch.randint(
                        low=0,
                        high=model.num_classes,
                        size=y.shape,
                        device=y.device,
                    )

            cur_kwargs = model_kwargs
            if model_kwargs_modify_fn is not None:
                is_final_repeat_timestep = k >= total_steps - num_repeat_steps
                try:
                    cur_kwargs = model_kwargs_modify_fn(
                        model_kwargs, current, idx, is_final_repeat_timestep
                    )
                except TypeError:
                    cur_kwargs = model_kwargs_modify_fn(model_kwargs, current, idx)
            else:
                is_final_repeat_timestep = False

            step = self._ode_step(
                model=model,
                x=current,
                t=batch_t,
                dt=dt,
                model_kwargs=cur_kwargs,
                cond_fn=cond_fn if (cond_fn is not None and idx >= guide_start_step) else None,
                cond_fn_with_grad=cond_fn_with_grad,
            )
            out = {
                "sample": _apply_known_values(step["sample"], known_x, known_mask),
                "pred_xstart": _apply_known_values(step["pred_xstart"], known_x, known_mask),
                "pred_x_start": _apply_known_values(step["pred_xstart"], known_x, known_mask),
                "pred_x": _apply_known_values(step.get("pred_x", step["pred_xstart"]), known_x, known_mask),
                "velocity": step["velocity"],
                "t": torch.full((shape[0],), t_next.item(), device=device),
            }
            for key, value in step.items():
                if key not in out:
                    out[key] = value
            yield out

            if update_sample_fn is not None:
                before_repeat_timesteps = k == total_steps - num_repeat_steps - 1
                current = _call_update_sample_fn(
                    update_sample_fn,
                    current,
                    out,
                    idx,
                    is_final_repeat_timestep,
                    before_repeat_timesteps,
                    img_start,
                )
            else:
                current = out["sample"]

    def _ode_step(self, model, x, t, dt, model_kwargs, cond_fn=None, cond_fn_with_grad=False):
        if self.ode_solver == "heun":
            return self._heun_step(model, x, t, dt, model_kwargs, cond_fn, cond_fn_with_grad)
        return self._euler_step(model, x, t, dt, model_kwargs, cond_fn, cond_fn_with_grad)

    def _euler_step(self, model, x, t, dt, model_kwargs, cond_fn=None, cond_fn_with_grad=False):
        velocity, pred_xstart, aux_output = self._predict_velocity(
            model, x, t, model_kwargs, cond_fn=cond_fn, cond_fn_with_grad=cond_fn_with_grad
        )
        sample = x + dt * velocity
        return {
            "sample": sample,
            "pred_xstart": pred_xstart,
            "velocity": velocity,
            **aux_output,
        }

    def _heun_step(self, model, x, t, dt, model_kwargs, cond_fn=None, cond_fn_with_grad=False):
        v0, pred_xstart, aux_output = self._predict_velocity(
            model, x, t, model_kwargs, cond_fn=cond_fn, cond_fn_with_grad=cond_fn_with_grad
        )
        x_euler = x + dt * v0
        t_next = self.clamp_time(t + dt)
        v1, _, _ = self._predict_velocity(
            model, x_euler, t_next, model_kwargs, cond_fn=cond_fn, cond_fn_with_grad=cond_fn_with_grad
        )
        velocity = 0.5 * (v0 + v1)
        sample = x + dt * velocity
        pred_xstart = self.velocity_to_target(velocity, x, t)
        return {
            "sample": sample,
            "pred_xstart": pred_xstart,
            "velocity": velocity,
            **aux_output,
        }

    def _predict_velocity(self, model, x, t, model_kwargs, cond_fn=None, cond_fn_with_grad=False):
        model_kwargs = {} if model_kwargs is None else model_kwargs
        use_grad = cond_fn_with_grad and cond_fn is not None
        with torch.set_grad_enabled(use_grad):
            x_in = x.detach().requires_grad_() if use_grad else x
            model_output = model(x_in, self._scale_timesteps(t), **model_kwargs)
            aux_output = {}
            if isinstance(model_output, dict):
                aux_output = dict(model_output)
                velocity = self._resolve_velocity_output(model_output, x_t=x_in, t=t)
            else:
                velocity = model_output
            pred_xstart = self.velocity_to_target(velocity, x_in, t)

            if cond_fn is not None:
                cond_aux = dict(aux_output)
                cond_aux["pred_xstart"] = pred_xstart
                cond_aux["pred_x_start"] = pred_xstart
                guidance = cond_fn(
                    x_in, self._scale_timesteps(t), cond_aux, **model_kwargs
                )
                if getattr(cond_fn, "guidance_space", "x") == "pred_xstart":
                    pred_xstart = pred_xstart + guidance
                    velocity = self.target_to_velocity(pred_xstart, x_in, t)
                else:
                    velocity = velocity + guidance
                pred_xstart = self.velocity_to_target(velocity, x_in, t)

        if use_grad:
            velocity = velocity.detach()
            pred_xstart = pred_xstart.detach()
            aux_output = {
                key: value.detach() if torch.is_tensor(value) else value
                for key, value in aux_output.items()
            }
        aux_output.setdefault("pred_xstart", pred_xstart)
        aux_output.setdefault("pred_x_start", pred_xstart)
        aux_output.setdefault("pred_x", aux_output.get("pred_x_start", pred_xstart))
        return velocity, pred_xstart, aux_output

    def _resolve_velocity_output(self, model_output, path_sample=None, x_t=None, t=None):
        if "pred_v" in model_output:
            return model_output["pred_v"]
        if "velocity" in model_output:
            return model_output["velocity"]
        if "model_output" in model_output:
            return model_output["model_output"]
        if "pred_x_start" in model_output:
            if path_sample is not None:
                return self.target_to_velocity(
                    model_output["pred_x_start"], path_sample.x_t, path_sample.t
                )
            return self.target_to_velocity(model_output["pred_x_start"], x_t, t)
        if "pred_xstart" in model_output:
            if path_sample is not None:
                return self.target_to_velocity(
                    model_output["pred_xstart"], path_sample.x_t, path_sample.t
                )
            return self.target_to_velocity(model_output["pred_xstart"], x_t, t)
        raise KeyError(
            "Expected one of pred_v, velocity, model_output, pred_x_start, or pred_xstart."
        )

    @staticmethod
    def _expand_time(t: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        while t.dim() < target.dim():
            t = t.unsqueeze(-1)
        return t


def _expand_mask(mask: Optional[torch.Tensor], x: torch.Tensor) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    while len(mask.shape) < len(x.shape):
        mask = mask.unsqueeze(0)
    if mask.shape[-1] != x.shape[-1]:
        mask = mask.repeat_interleave(x.shape[-1] // mask.shape[-1], dim=-1)
    return mask.to(device=x.device, dtype=x.dtype).expand_as(x)


def _apply_known_values(
    x: torch.Tensor,
    known_x: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
) -> torch.Tensor:
    # mask : 1 for x (values to figure out), 0 for known_x (values to keep)

    if known_x is None or mask is None:
        return x
    mask = _expand_mask(mask, x)
    return mask * x + (1.0 - mask) * known_x


def _call_update_sample_fn(update_sample_fn, img, out, i, is_final_repeat_timestep, before_repeat_timesteps, img_start):
    try:
        return update_sample_fn(
            img,
            out,
            i,
            is_final_repeat_timestep,
            before_repeat_timesteps,
            img_start,
        )
    except TypeError:
        return update_sample_fn(img, out, i)
