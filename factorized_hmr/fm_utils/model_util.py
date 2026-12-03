from __future__ import annotations

from .flow_matching import FlowMatchingProcess
from .respace import parse_num_inference_steps


def create_flow_matching(cfg, training):
    train_steps = int(getattr(cfg, "train_num_steps", 1000))
    time_scaling = float(getattr(cfg, "time_scaling", train_steps))
    time_eps = float(getattr(cfg, "time_eps", 1e-5))
    ode_solver = getattr(cfg, "ode_solver", "euler")
    ode_step_size = getattr(cfg, "ode_step_size", None)
    sample_steps = getattr(
        cfg,
        "train_timestep_respacing" if training else "test_timestep_respacing",
        "",
    )
    num_inference_steps = parse_num_inference_steps(
        getattr(cfg, "default_sampling_steps", 50), sample_steps
    )

    return FlowMatchingProcess(
        num_timesteps=train_steps,
        num_inference_steps=num_inference_steps,
        time_scaling=time_scaling,
        time_eps=time_eps,
        ode_solver=ode_solver,
        ode_step_size=ode_step_size,
    )
