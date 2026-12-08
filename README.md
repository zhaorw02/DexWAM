<h3 align="center">DexWAM: Learning General Dexterous World Action Model <br> from Egocentric Human Data</h3>

<p align="center">
  <a href="https://zhaorw02.github.io/">Ruowen Zhao</a><sup>1,2</sup>,
  Rongxu Cui<sup>2</sup>,
  Jingrui Pang<sup>1</sup>,
  <a href="https://liuzuyan.github.io/">Zuyan Liu</a><sup>1</sup>,
  Jiangfeng Liu<sup>2</sup>,
  Jiahui Tian<sup>2</sup>,<br>
  Shuhe Huang<sup>1,2</sup>,
  Chengwen Zhang<sup>1</sup>,
  <a href="https://xiang-cd.github.io/">Chendong Xiang</a><sup>1,2</sup>,
  Kai Ma<sup>1,2</sup>,
  Hengkai Tan<sup>1,2</sup>,
  <a href="https://ml.cs.tsinghua.edu.cn/~jun/index.shtml">Jun Zhu</a><sup>1,2,✉</sup>
  <br>
  <sup>1</sup>Tsinghua University, <sup>2</sup>ShengShu, <sup>✉</sup>Corresponding Author
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.09718"><img src="https://img.shields.io/badge/arXiv-2612.09718-b31b1b" alt="arXiv: 2612.09718"></a>
  &nbsp;&nbsp;
  <a href="https://zhaorw02.github.io/DexWAM"><img src="https://img.shields.io/badge/Project-Page-brightgreen" alt="Project Page"></a>
  &nbsp;&nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="License: MIT"></a>
  &nbsp;&nbsp;
  <a href="https://www.youtube.com/watch?v=9evKxn71T7c"><img src="https://img.shields.io/badge/YouTube-Video-red" alt="YouTube Video"></a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/zzzrw/DexWAM"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Weights-HF-orange" alt="Weights on Hugging Face"></a>
</p>


https://github.com/user-attachments/assets/c7407dc0-1ecc-4b6c-919a-7007454409a0

## Overview

![Overview of DexWAM](assets/overview.png)

**Figure 1. Overview of DexWAM.** DexWAM learns a general dexterous world action model (WAM) from large-scale egocentric human experience through a three-stage training framework. To enable effective human-to-robot transfer, human demonstrations undergo filtering, retargeting to robot hand kinematics, alignment, and hierarchical language annotation. DexWAM achieves strong performance across diverse manipulation tasks and generalizes to unseen environments, consistently outperforming strong VLA and WAM baselines.


## Installation

```bash
git clone https://github.com/zhaorw02/DexWAM.git
cd DexWAM
```

## Environment Setup

Install the FlashAttention wheel that matches your environment.

```bash
conda create -n dexwam python=3.10 -y
conda activate dexwam
pip install -U pip
pip install torch==2.9.0+cu130 torchvision==0.24.0+cu130 --index-url https://download.pytorch.org/whl/cu130
pip install "flash-attn-4[cu13]==4.0.0b42"
DS_BUILD_OPS=0 pip install -e .
```

## Model Preparation

### 1. Download Wan assets

```bash
mkdir -p checkpoints

huggingface-cli download Wan-AI/Wan2.2-TI2V-5B \
  --include "diffusion_pytorch_model*.safetensors" \
            "diffusion_pytorch_model.safetensors.index.json" \
            "Wan2.2_VAE.pth" \
            "models_t5_umt5-xxl-enc-bf16.pth" \
            "google/umt5-xxl/*" \
  --local-dir checkpoints/Wan-AI/Wan2.2-TI2V-5B
```

The assets are provided by [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B). Set `model.model_id` and `model.tokenizer_model_id` in `configs/train.yaml` to the **absolute path** of the downloaded directory. Set `vae_pretrained_path` to its `Wan2.2_VAE.pth` file and `redirect_common_files: false` to use the downloaded local assets.

### 2. Load the pretrained DexWAM checkpoint

Pretrained DexWAM checkpoint download: [🤗 DexWAM](https://huggingface.co/zzzrw/DexWAM).

Download the checkpoint and set its local path in `configs/train.yaml`:

```yaml
init_checkpoint: your path
```


## Dataset Setup

```text
datasets_dir/                 # dataset root
└── your_task/
    ├── episode_0/
    │   ├── data.hdf5
    │   └── videos/
    │       ├── head_right.mp4
    │       ├── hand_left.mp4
    │       └── hand_right.mp4
    └── episode_1/
        └── ...
```


## Action Conversion

We recommend converting your robot's commanded joints to end-effector (EEF) poses for training. 

## Compute Normalization

By default, we use relative EEF wrist poses in the base-link frame. Hand joint positions remain absolute. We use q01/q99 normalization.

Replace the `TODO` paths and run:

```bash
python scripts/compute_norm.py \
  --root datasets_dir \
  --task your_task \
  --qpos-repr absolute \
  --output TODO
```

Set `data.train.norm_path` in `configs/train.yaml` to the generated JSON. Alternatively, fill in the paths in [compute_norm.sh](compute_norm.sh) and run `bash compute_norm.sh`.

## Real Robot Post Training

All training, model, and dataset settings are in `configs/train.yaml`.

```bash
NPROC_PER_NODE=8 bash train.sh
```

## BibTeX

If you find our work helpful, please consider citing:

```bibtex
@misc{zhao2026dexwamlearninggeneraldexterous,
      title={DexWAM: Learning General Dexterous World Action Model from Egocentric Human Data},
      author={Ruowen Zhao and Rongxu Cui and Jingrui Pang and Zuyan Liu and Jiangfeng Liu and Jiahui Tian and Shuhe Huang and Chengwen Zhang and Chendong Xiang and Kai Ma and Hengkai Tan and Jun Zhu},
      year={2026},
      eprint={2612.09718},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.09718},
}
```

## Acknowledgement

Our code is based on these wonderful repositories: [FastWAM](https://github.com/yuantianyuan01/FastWAM) and [Wan2.2](https://github.com/Wan-Video/Wan2.2).
