# AIR: Amortized Image Reconstruction Framework for Self-Supervised Feed-Forward 2D Gaussian Splatting

[Paper](https://arxiv.org/abs/2605.20820) · [Installation](#installation) · [Checkpoints](#checkpoints) · [Inference](#inference) · [Training](#training) · [Training recipes](configs/README.md) · [Project layout](#project-layout) · [License](LICENSE)

**Zhaojie Zeng, Yuesong Wang, Yawei Luo, Tao Guan**

AIR represents an image as a set of 2D Gaussians in four feed-forward stages. The first predictor sees the input image. Each subsequent predictor sees the difference between the input and the reconstruction so far. It adds Gaussians to correct that error while keeping the earlier Gaussians fixed.

![AIR predicts Gaussian attributes and confidence from each residual. Training uses weighted and raw colors. Inference selects candidates by confidence.](assets/pipeline.png)

Each stage predicts one candidate per patch. During training, confidence weights each candidate's color so that the reconstruction loss can supervise both attributes and confidence. An auxiliary render supervises the raw colors. Fine-tuning adds a second branch that selects candidates before rendering and computes its own residuals.

At inference, AIR keeps candidates with confidence **at least τ** and renders their raw colors. Change τ to adjust the Gaussian count with the same checkpoint. For example, raising τ from 0 to 0.5 on Kodak with the 5 × 5 model reduces the mean count from 63,450 to 51,600 at a cost of 0.14 dB.

## Paper results

Mean results for the floating-point models on Kodak (24 images) and DIV2K X2 validation (100 images). PS7 and PS5 use 7 × 7 and 5 × 5 patches, respectively, in all four stages.

| Dataset | Model | τ | Gaussians (k) | PSNR (dB) | MS-SSIM | Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Kodak | PS7 | 0 | 32.56 | 31.61 | 0.9810 | 0.141 |
| Kodak | PS7 | 0.5 | 27.68 | 31.55 | 0.9801 | 0.141 |
| Kodak | PS5 | 0 | 63.45 | **33.81** | **0.9901** | 0.141 |
| Kodak | PS5 | 0.5 | 51.60 | 33.67 | 0.9891 | 0.141 |
| DIV2K X2 | PS7 | 0 | 58.11 | 31.63 | 0.9874 | 0.274 |
| DIV2K X2 | PS7 | 0.5 | 47.12 | 31.56 | 0.9868 | 0.275 |
| DIV2K X2 | PS5 | 0 | 113.72 | **33.60** | **0.9930** | 0.277 |
| DIV2K X2 | PS5 | 0.5 | 85.63 | 33.45 | 0.9923 | 0.276 |

The paper measures synchronized wall-clock time on one RTX 4080 in FP32, one image at a time. Timing covers prediction, selection, rendering and residual updates. It excludes model loading, image I/O, input transfer and evaluation metrics.

## Installation

Use Linux, an NVIDIA GPU, a CUDA toolkit with `nvcc` matching the PyTorch build, Git and a C++ compiler. Run the commands from the repository root. Install the build dependencies first so the CUDA extensions can import PyTorch and `torch_kdtree` can run CMake.

```bash
git clone https://github.com/whoiszzj/AIR.git
cd AIR
conda create -n AIR python=3.12 -y
conda activate AIR
python -m pip install -r requirements-build.txt
python -m pip install --no-build-isolation -r requirements.txt
```

AIR uses the bundled [gsplat](submodules/gsplat) renderer and [fused-ssim](submodules/fused-ssim). If the environment already contains another build, rebuild both from this checkout before starting a run.

```bash
python -m pip install --no-build-isolation --no-deps --force-reinstall ./submodules/gsplat ./submodules/fused-ssim
```

## Checkpoints

Download the inference weights from [Google Drive](https://drive.google.com/drive/folders/1wTZgPe7cQ9nN4S6FnEWqKK8Gihnx1IIQ?usp=drive_link). For the examples below, choose **Phase 3**. Each checkpoint is self-contained (about 1.6 GB) and includes the AIR model weights and configuration. You do not need separate DINOv3 weights for inference.

| Phase | Download | Suggested use |
| --- | --- | --- |
| 1 | [`air_phase1_ps7_soft_110k.ckpt`](https://drive.google.com/file/d/1QIG_Kp3SDyQXeMm_Id8wlTK5SAjnfBFG/view?usp=drivesdk) | Inspect PS7 pretraining with `--soft` |
| 2 | [`air_phase2_ps7_soft_hard_140k.ckpt`](https://drive.google.com/file/d/1tizwpUBF8fTl0vqXSxUJx0OHZ_mpRw8Q/view?usp=drivesdk) | PS7 reconstruction |
| 3 | [`air_phase3_ps5_adapt_50k.ckpt`](https://drive.google.com/file/d/1BQEkb7Q6X_FVGbVeuH_9OaVdx22rGqb2/view?usp=drivesdk) | **PS5 reconstruction (recommended)** |
| 4 | [`air_phase4_ps5_quant_40k.ckpt`](https://drive.google.com/file/d/1qPkesuveAjzGmO6nbeROgIFsJgyyimsn/view?usp=drivesdk) | PS5 reconstruction with quantized output |

**To download one checkpoint**, click its filename above and download [`SHA256SUMS`](https://drive.google.com/file/d/1jE7VK0h-VdmUdDnEcBGW-jAyCKyFdtGt/view?usp=drivesdk). Save both files directly in `checkpoints/release/` with their original names. Create the directory if needed.

**To download all four checkpoints** (about 6.3 GB) and `SHA256SUMS` into `checkpoints/release/`, run this command from the repository root.

```bash
python download_checkpoints.py
```

Only load checkpoints from a trusted source. Verify the files you downloaded and check that each selected filename is marked `OK`.

```bash
(cd checkpoints/release && sha256sum --check --ignore-missing SHA256SUMS)
```

The release files are for inference only. To continue training with `--init-from` or `--resume`, use a [full training checkpoint](configs/README.md).

## Inference

Run `bash infer.sh` to reconstruct `data/0844x2.png` with the downloaded Phase 3 checkpoint. To use a different checkpoint in the examples below, set `CKPT` to its path. If you trained Phase 3 locally, set `CKPT=workspace/phase3/checkpoints/step_00050000.ckpt`.

```bash
CKPT=checkpoints/release/air_phase3_ps5_adapt_50k.ckpt

# Single image, all candidates retained
bash infer.sh --checkpoint "$CKPT" --image data/0844x2.png --threshold 0

# Directory, prune candidates below 0.5
bash infer.sh --checkpoint "$CKPT" --image data/kodak --threshold 0.5 --output output/ps5

# Inspect the confidence-weighted training branch
python test/infer.py --checkpoint "$CKPT" --image data/0844x2.png --soft --output output/soft
```

The default is `--threshold 0`. Use a value in [0, 1] for hard selection or pass `--soft` on its own. At τ = 0 the model keeps all candidates with their raw colors. Soft rendering multiplies the colors by confidence, so the two modes can produce different images. Use `--no-conda` with the shell script to run the active Python interpreter.

Each image gets a directory with stage renders, error maps, Gaussian positions and `info.json`. The JSON records the reconstruction metrics, actual Gaussian counts and timing over ten runs after one warm-up. Directory input also produces `summary.json`. The bundled Kodak images are a small demo subset. Use images with both dimensions above 160 pixels for five-scale MS-SSIM. The optional LPIPS metric may download VGG weights on first use.

With a Phase 4 checkpoint, hard inference also writes `render_quantized.png` and a `quantized` metrics block with PSNR, MS-SSIM and estimated bits per pixel before entropy coding. The intermediate stages still use floating-point residuals. Only the final set of retained Gaussians is quantized.

## Training

The [configuration guide](configs/README.md) covers local data preparation, all phase commands, resource settings and checkpoint recovery. You can inspect a recipe with just Python, before installing CUDA dependencies or preparing data.

```bash
bash train.sh --config configs/phase3_ps5_adapt.json --describe
```

| Phase | Recipe | Starting point | Updates |
| --- | --- | --- | ---: |
| 1 | [PS7 pretraining](configs/phase1_ps7_pretrain.json) | DINOv3 ViT-B/16, progressive Soft training | 110k in the paper, 120k configured limit |
| 2 | [PS7 fine-tuning](configs/phase2_ps7_soft_hard.json) | Continue Phase 1 at 110k, add hard selection | 30k to reach 140k |
| 3 | [PS5 adaptation](configs/phase3_ps5_adapt.json) | Resize the four PS7 patch kernels and restart AdamW | 50k |
| 4 | [PS5 quantization](configs/phase4_ps5_quantize.json) | Phase 3 at 50k, calibrate on training images | 10k shared ranges, then 30k with ranges frozen |
| 4 | [PS7 quantization](configs/phase4_ps7_quantize.json) | Alternative starting from Phase 2 at 140k | 30k joint updates |

The paper uses ImageNet and four A100 GPUs. Local runs build their own image indices, validation manifest and checkpoint history. Keep each phase in its own workspace. Use `--init-from` to start the next phase and `--resume` to continue an interrupted phase.

## Project layout

Start with [infer.sh](infer.sh) to reconstruct images or [train.sh](train.sh) to train a model. To see how AIR predicts and renders Gaussians, open [model/airnet.py](model/airnet.py).

```text
AIR/
├── infer.sh                    Run inference on an image or a folder
├── train.sh                    Launch a training phase
├── download_checkpoints.py     Download weights from a Google Drive folder
├── requirements-build.txt      PyTorch and tools needed to build the extensions
├── requirements.txt            Python packages and local CUDA extensions
├── configs/                    Training settings and instructions
│   ├── README.md               Prepare data, run each phase and resume training
│   ├── common.json             Settings shared by all phases
│   └── phase*.json             Settings for pretraining, fine-tuning and quantization
├── model/                      AIR network and rendering code
│   ├── airnet.py               Run the four stages and combine their Gaussians
│   ├── gaussian_head.py        Predict Gaussian attributes and confidence
│   ├── modules.py              Shared layers for image features and patches
│   ├── quantize.py             Quantize Gaussian attributes and estimate bit usage
│   ├── utils.py                Convert coordinates and render Gaussians
│   ├── dinov3/                 Image encoder used in the paper
│   └── convnext_unet/          Alternative ConvNeXt encoder and U-Net decoder
├── train/                      Training and validation code
│   ├── train_airnet_pl.py      Parse training options and start the trainer
│   ├── configuration.py        Merge and check training settings
│   ├── readable_index.py       Build and verify lists of readable images
│   ├── image_io.py             Decode images into RGB
│   ├── dataloader.py           Augment images and group them into batches
│   ├── pl_module.py            Run training and validation steps
│   ├── losses.py               Compute reconstruction and confidence losses
│   ├── checkpoint.py           Save, verify and restore training state
│   ├── quantization/           Quantization settings and training state
│   │   ├── calibration.py      Estimate ranges from training images
│   │   └── checkpoint.py       Verify quantizer state when resuming training
│   └── utils.py                Set up optimizers and learning rate schedules
├── test/                       Inference and evaluation code
│   ├── infer.py                Parse inference options and load the model
│   ├── pipeline.py             Reconstruct and evaluate each image
│   ├── io_utils.py             Locate checkpoints and read input images
│   ├── metrics.py              Compute quality scores and summarize results
│   ├── visualization.py        Save renders, error maps and Gaussian density maps
│   └── format.py               Format results as JSON
├── submodules/                 Bundled CUDA extensions
│   ├── gsplat/                 Render 2D Gaussians
│   └── fused-ssim/             Compute structural similarity for the training loss
├── data/                       Sample inputs for inference
│   ├── 0844x2.png              Single-image example
│   └── kodak/                  Three Kodak images for the folder example
├── assets/pipeline.png         Pipeline diagram shown in this README
└── LICENSE                     MIT license for AIR
```

The examples also use three local folders that Git ignores.

| Folder | Contents |
| --- | --- |
| `checkpoints/` | DINOv3 pretraining weights at the top level and AIR inference weights in `release/` |
| `workspace/` | Image indices, training logs and full checkpoints for each phase |
| `output/` | Reconstructed images, visualizations and evaluation results |

## Citation

```bibtex
@misc{zeng2026airamortizedimagereconstruction,
  title={AIR: Amortized Image Reconstruction Framework for Self-Supervised Feed-Forward 2D Gaussian Splatting},
  author={Zhaojie Zeng and Yuesong Wang and Yawei Luo and Tao Guan},
  year={2026},
  eprint={2605.20820},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2605.20820}
}
```

## Acknowledgments

This work is supported by the Natural Science Foundation of China under Grant 62302174. We thank the HPC Platform of Huazhong University of Science and Technology for computing resources and Farsee2 Technology Ltd for providing devices for validation.

We build on [GaussianImage](https://github.com/Xinjie-Q/GaussianImage), [Instant-GI](https://github.com/whoiszzj/Instant-GI), [Image-GS](https://github.com/NYU-ICL/image-gs), [gsplat](https://github.com/nerfstudio-project/gsplat), [DINOv3](https://github.com/facebookresearch/dinov3), [PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning) and [Torch-KDTree](https://github.com/thomgrand/torch_kdtree).

## License

AIR is released under the [MIT License](LICENSE). See the notices in the bundled third-party source directories for their respective licenses.
