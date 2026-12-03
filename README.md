# FactorizedHMR: A Hybrid Framework for Video Human Mesh Recovery

Patrick Kwon · Chen Chen  
Institute of Artificial Intelligence, University of Central Florida

[**Paper (arXiv)**](https://arxiv.org/abs/2605.14854) · [**Project page**](https://yj7082126.github.io/factorizedhmr/)

<table>
  <tr>
    <td width="50%"><img src="assets/Fig3-1.png" alt="Example video and FactorizedHMR reconstruction" width="100%"></td>
    <td width="50%"><img src="assets/Fig2-2.png" alt="FactorizedHMR two-stage pipeline" width="100%"></td>
  </tr>
</table>

## Introduction

### Abstract

FactorizedHMR recovers 3D human motion from video in two stages. A deterministic model estimates the torso and root motion, which are often better constrained by the image. A conditional flow-matching model then completes the more ambiguous non-torso articulation and world motion. The paper also introduces a synthetic data pipeline for paired image, camera, and motion supervision. See the [paper](https://arxiv.org/abs/2605.14854) for the method and results.

## Install

### Environment

The tested inference environment is Linux x86_64, Python 3.10, CUDA 12.1, and PyTorch 2.4.1. From the repository root:

```bash
conda create -n factorized-hmr python=3.10 -y
conda activate factorized-hmr
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python check_install.py
```

### Inputs and outputs

Create the directories used by the inference script:

```bash
mkdir -p inputs/checkpoints outputs
```

**SMPL and SMPL-X models.** Register and download the body models from the official [SMPL](https://smpl.is.tue.mpg.de/) and [SMPL-X](https://smpl-x.is.tue.mpg.de/) sites. The default inference and rendering setup uses the neutral models at these paths:

```text
inputs/checkpoints/body_models/
├── smplx/SMPLX_NEUTRAL.npz
└── smpl/SMPL_NEUTRAL.pkl
```

**Preprocessing checkpoints.** Download the HMR2, ViTPose, and YOLO weights from the [GVHMR checkpoint folder](https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD?usp=drive_link), subject to their respective licenses, and place them here:

```text
inputs/checkpoints/
├── hmr2/epoch=10-step=25000.ckpt
├── vitpose/vitpose-h-multi-coco.pth
└── yolo/yolov8x.pt
```

**FactorizedHMR checkpoints.** 

Coming Soon

### Training and evaluation data

Coming Soon

## Inference

Run the two-stage model on a video and save its predictions and rendered result:

```bash
python predict.py \
  --video-path assets/example_video/tennis.mp4 \
  --output-dir outputs/tennis \
  --render
```

The command writes `torso_pred.pt`, `final_pred.pt`, and `render.mp4` to the output directory. Replace `--video-path` with your own video; use `--track-id` to select a person if needed. The [test notebook](test.ipynb) provides the same workflow interactively. Run `python predict.py --help` for all options. Inference requires a CUDA GPU.

## Training

Coming soon.

## Citation

**Acknowledgements.** We thank the authors of [GVHMR](https://arxiv.org/abs/2409.06662) ([code](https://github.com/zju3dv/GVHMR)) and [GENMO](https://arxiv.org/abs/2505.01425) ([code](https://github.com/NVlabs/GENMO), now GEM) for sharing the research and implementations that helped shape FactorizedHMR. We are also grateful to the teams behind [4D-Humans/HMR2](https://github.com/shubham-goel/4D-Humans), [ViTPose](https://github.com/ViTAE-Transformer/ViTPose), and [SMPL-X](https://github.com/vchoutas/smplx) for making their models and code available to the community.

```bibtex
@inproceedings{kwon2026factorizedhmr,
  title     = {{FactorizedHMR}: A Hybrid Framework for Video Human Mesh Recovery},
  author    = {Patrick Kwon and Chen Chen},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2605.14854}
}
```
