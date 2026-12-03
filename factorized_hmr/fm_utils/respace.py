from __future__ import annotations


def _as_positive_int(value):
    value = int(value)
    if value <= 0:
        raise ValueError(f"Expected a positive integer, got {value}")
    return value


def parse_num_inference_steps(default_steps, timestep_respacing):
    if timestep_respacing in (None, "", []):
        return _as_positive_int(default_steps)
    if isinstance(timestep_respacing, int):
        return _as_positive_int(timestep_respacing)
    if isinstance(timestep_respacing, (list, tuple)):
        return _as_positive_int(timestep_respacing[-1])

    value = str(timestep_respacing).strip()
    if not value:
        return _as_positive_int(default_steps)
    if "," in value:
        return _as_positive_int(value.split(",")[-1])
    return _as_positive_int(value)
