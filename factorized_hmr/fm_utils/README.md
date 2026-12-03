`factorized_hmr.fm_utils` is a compatibility-oriented flow-matching package intended to
replace `factorized_hmr.diffusion_utils` in follow-up integration work.

Current design:
- Linear conditional OT path: `x_t = (1 - t) * x_0 + t * x_1`
- Velocity target: `dx_t = x_1 - x_0`
- Continuous-time training with timestep samplers that return `t in [0, 1]`
- ODE-based generation exposed through a diffusion-shaped
  `ddim_sample_loop_with_aux(...)` API

Key references used for this scaffold:
- `facebookresearch/flow_matching`: affine probability paths and ODE solvers
- `AdaptiveMotorControlLab/FMPose3D`: direct linear interpolation training and
  Euler sampling for pose generation

This package is intentionally additive only. No existing imports or files are
modified yet.
