# AIR: Amortized Image Reconstruction Framework for Self-Supervised Feed-Forward 2D Gaussian Splatting

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Paper](https://img.shields.io/badge/Paper-AIR-b31b1b.svg)](https://arxiv.org/abs/2605.20820)

This repository contains the official implementation of **AIR: Amortized Image Reconstruction Framework for Self-Supervised Feed-Forward 2D Gaussian Splatting**.

AIR addresses image reconstruction with 2D Gaussian splatting. It predicts a compact Gaussian representation in a single feed-forward pass, avoiding the costly per-image iterative optimization used by previous Gaussian-based image representation methods.

The main contributions are:

- A self-supervised feed-forward framework for amortized 2D Gaussian image reconstruction.
- Progressive residual prediction with learned confidence and local window attention.
- The single `confidence_v1` training recipe: live confidence-weighted RGB, a same-geometry unweighted RGB auxiliary loss, and a count penalty.

For a complete understanding of the method, please refer to our paper: **AIR: Amortized Image Reconstruction Framework for Self-Supervised Feed-Forward 2D Gaussian Splatting**. [TODO: add paper/arXiv link]

## Overview

The pipeline progressively reconstructs an image from an empty canvas. At each stage, AIR predicts Gaussian increments from the current residual, predicts confidence-weighted primitives, and accumulates the activated Gaussians into the final representation.

<div align="center">
  <img src="./assets/pipeline.png" alt="AIR pipeline" />
</div>
<sub>
<strong>Overview of AIR.</strong> Each head consumes the live residual of the confidence-weighted cumulative render. Training keeps all candidate rows; inference can physically prune candidates by confidence. The unweighted RGB auxiliary render reuses the same predictions and geometry.
</sub>

## Quick Start

### Repository Structure

```bash
.
├── configs                 # Training configuration files
├── model                   # AIRNet, Gaussian heads, quantization, rendering utilities
├── train                   # PyTorch Lightning training pipeline
├── test                    # Inference, metrics, visualization, and I/O helpers
├── submodules              # Local dependencies: gsplat and fused-ssim
├── train.sh                # Example training command
├── train_slurm.sh            # SLURM multi-node DDP training template
├── infer.sh                # Example inference command
└── requirements.txt        # Python dependencies
```

### Setup

Clone the repository and create the conda environment:

```bash
git clone https://github.com/whoiszzj/AIR.git
cd AIR
conda create -n AIR python=3.12
conda activate AIR
pip install -r requirements.txt
mkdir -p checkpoints data output workspace
```

### Data & Checkpoints

Prepare your image dataset and checkpoints:

```bash
./data  # demo datasets
├── kodak
│   ├── kodim01.png
│   ├── kodim02.png
│   └── kodim03.png
└── 0844x2.png

./checkpoints
└── dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
```

The current model uses native `confidence_v1` checkpoints produced by this training entrypoint. Older reconstruction checkpoints have a different head layout and are not silently partially loaded. Keep the verified gsplat package installed in the active environment; production training checks its build identity and source inventory without running GPU prechecks.

## Run a Simple Demo

Run inference on a single image with the default script:

```bash
bash infer.sh
```

The default inference script expects:

```bash
CHECKPOINT=workspace/confidence_v1/checkpoints/step_00120000.ckpt
IMAGE=data/0844x2.png
OUTPUT=output
```

You can also call the Python entrypoint directly:

```bash
python test/infer.py \
  --checkpoint workspace/confidence_v1/checkpoints/step_00120000.ckpt \
  --image data/0844x2.png \
  --output output
```

The `--image` argument accepts either a single image file or a directory containing supported image formats (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`).

The output structure for a single image is:

```bash
./output
└── 0844x2
    ├── info.json
    ├── image.jpg
    ├── render_stage_*.jpg
    ├── error_stage_*.png
    ├── mse_error_stage_*.png
    ├── ssim_error_stage_*.png
    ├── image_points.png
    ├── position_density.png
    └── position_density.npy
```

The `info.json` file records reconstruction metrics, Gaussian counts and timings. `confidence_v1` does not enable quantization.
Note that the inference script runs the same image 10 times for timing. For practical use, you can comment out that timing block to improve per-image processing speed. You can also disable unnecessary visualization outputs.

## Test on Your Own Dataset

1. Put images into a directory, for example:

```bash
./data/my_images
├── image_001.png
├── image_002.png
└── image_003.png
```

2. Run batch inference:

```bash
python test/infer.py \
  --checkpoint workspace/confidence_v1/checkpoints/step_00120000.ckpt \
  --image data/my_images \
  --output output
```

3. Results will be saved as:

```bash
./output
└── my_images
    ├── summary.json
    ├── image_001
    │   ├── info.json
    │   ├── image.jpg
    │   └── render_stage_*.jpg
    ├── image_002
    └── image_003
```

## Training

### Configuration

The production configuration is `configs/train_config.json`.

Before training, update dataset paths in the selected config file:

```json
{
  "train_data": {
    "datasets": [
      {
        "name": "[TODO: dataset name]",
        "path": "[TODO: path to training images]",
        "weight": 1.0,
        "label_type": "normal"
      }
    ]
  },
  "valid_data": {
    "datasets": [
      {
        "name": "[TODO: validation dataset name]",
        "path": "[TODO: path to validation images]",
        "weight": 1.0,
        "label_type": "normal"
      }
    ]
  }
}
```

### Start Training

Run the provided training script:

```bash
bash train.sh
```

The default recipe uses four progressive heads, confidence initialized to 0.9 and reset to 0.9 after each full-head clone, count weight 0.005 (head age 2k→8k), and unweighted RGB auxiliary weight 0.25 (head age 0→2k). There is no binary penalty or teacher optimization. Heads activate after the 30k/50k/70k validations, immediately before the next update. AdamW and the epoch-based SequentialLR are unchanged. Defaults are FP32, batch 5 per GPU, no accumulation, seed 114514, and 12×10,000 updates.

```bash
python train/train_airnet_pl.py \
  --config configs/train_config.json \
  --workspace workspace/confidence_v1 \
  --batch_size_forward 5 \
  --enable_mixed_precision False \
  --max_epochs 12 --num_iterations 10000 --seed 114514
```

Resume in the same workspace by adding:

```bash
--checkpoint workspace/confidence_v1/checkpoints/step_00010000.ckpt
```

This restores the complete model, AdamW, scheduler, loops and per-rank RNG. The checkpoint `.sha256` file, model version, training recipe, data identities, sources and installed native library are checked; legacy weights-only files are not treated as resumable training state.

For multi-node training on a SLURM cluster, we also provide `train_slurm.sh` as a DDP launch template:

```bash
sbatch train_slurm.sh
```

Before submitting the job, update the `TODO` fields in `train_slurm.sh`, including the partition, project path, conda environment, config file, workspace, and checkpoint path.

### Checkpoints and Logs

Training outputs are saved under the selected workspace:

```bash
./workspace/confidence_v1
├── config.json
├── validation_manifest.json
├── checkpoints
│   ├── step_00010000.ckpt
│   ├── step_00010000.ckpt.sha256
│   └── ...
└── tensorboard_logs
```

Launch TensorBoard with:

```bash
tensorboard --logdir workspace/confidence_v1/tensorboard_logs
```

## Train Your Own Checkpoints

1. Set training and validation dataset paths in `configs/train_config.json`.
2. Place the original pretrained DINOv3 encoder weights under `checkpoints/`.
3. Run `train.sh` or customize the SLURM template; no preliminary training stage is needed.
4. Use a native `confidence_v1` checkpoint with `test/infer.py`.

## Acknowledgments

This work is supported by the Natural Science Foundation of China under Grant 62302174. The computation is completed in the HPC Platform of Huazhong University of Science and Technology. We also thank Farsee2 Technology Ltd for providing devices to support the validation of our method.

Thanks to the following open-source projects and libraries:

1. [GaussianImage](https://github.com/Xinjie-Q/GaussianImage)
2. [Instant-GI](https://github.com/whoiszzj/Instant-GI.git)
3. [Image-GS](https://github.com/NYU-ICL/image-gs.git)
4. [gsplat](https://github.com/nerfstudio-project/gsplat)
5. [DINOv3](https://github.com/facebookresearch/dinov3)
6. [PyTorch-Lightning](https://github.com/Lightning-AI/pytorch-lightning)
7. [Torch-KDTree](https://github.com/thomgrand/torch_kdtree.git)

## Citation

If you find this work useful or relevant to your research, please cite:

```bibtex
@misc{zeng2026airamortizedimagereconstruction,
      title={AIR: Amortized Image Reconstruction Framework for Self-Supervised Feed-Forward 2D Gaussian Splatting}, 
      author={Zhaojie Zeng and Yuesong Wang and Yawei Luo and Tao Guan},
      year={2026},
      eprint={2605.20820},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.20820}, 
}
```

## License

This project is released under the [MIT License](./LICENSE).

## BUG?

This library is under active development, and there may be bugs or incomplete documentation. If you encounter any issues, please feel free to open an issue or submit a pull request.
