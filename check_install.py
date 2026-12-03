"""Check Python imports and model configuration without loading checkpoints."""

import sys

import torch
from hydra import compose, initialize_config_module
from hydra.utils import get_class

import predict  # noqa: F401 - importing the entry point checks its dependencies


def main():
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError(f"Expected Python 3.10; found {sys.version.split()[0]}")

    with initialize_config_module(version_base="1.3", config_module="factorized_hmr.configs"):
        for experiment in ("gvhmr_torso", "inpaint_v3"):
            cfg = compose(config_name="train", overrides=[f"exp={experiment}"])
            model_class = get_class(cfg.model._target_)
            print(f"{experiment}: {model_class.__module__}.{model_class.__name__}")

    print(f"PyTorch {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
    print("Installation import and configuration checks passed.")


if __name__ == "__main__":
    main()
