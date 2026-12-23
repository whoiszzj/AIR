# Training AIR on local images

Run the commands from the repository root after [installing AIR](../README.md#installation). Each phase inherits the architecture, image transforms and runtime settings in [common.json](common.json). The commands below use one node with four GPUs. The JSON defaults match the paper's two nodes with two GPUs each. To use one GPU, set `--devices 1` in the shared arguments and reduce the per-device batch size as needed.

## Prepare the inputs

1. Obtain the DINOv3 ViT-B/16 LVD-1689M weights from [DINOv3](https://github.com/facebookresearch/dinov3). Place the file at `checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`. Only the first phase needs this file.
2. Choose separate training and validation directories. AIR uses the images themselves as targets. No class labels are required.
3. Build the CPU indices once in a new directory. Use the same indices for every phase.

```bash
python -m train.readable_index \
  --train /path/to/train --val /path/to/val --output workspace/index
```

The [index builder](../train/readable_index.py) decodes PNG, JPEG and WebP files recursively with the [training decoder](../train/image_io.py). An unreadable image stops the build and reports its path. The index records absolute paths, so distributed workers need the same mounts. Training checks the index header, item list and decoder hashes and saves the validation sample and image dimensions in each workspace.

For a smaller dataset, adjust these settings before starting Phase 1.

- Set `valid_data.max_valid_num` in [common.json](common.json) to a positive multiple of the number of GPUs, at most the size of the validation split. The default is 10,000.
- An epoch is 10,000 optimizer updates by default. Plan for at least `steps_per_epoch × batch_size × devices × num_nodes × accumulate_grad_batches` training images. Use a smaller batch or epoch length if needed. Keep phase boundaries divisible by the epoch length. For example, with 1,000 updates per epoch, pass `--max-epochs 110` in Phase 1 to reach the required 110k checkpoint. Learning rate schedules advance by epoch.
- For quantization, set `quantization.calibration.sample_count` in [phase4_quantization_common.json](phase4_quantization_common.json) to a multiple of the GPU count that fits the training pool. The default is 20,000 images sampled without replacement.

## Run the phases

These Bash examples use a separate workspace per phase. To inspect any recipe without reading images, loading weights or starting training, use `bash train.sh --config configs/phase2_ps7_soft_hard.json --describe`.

```bash
COMMON=(--data workspace/index --num-nodes 1 --devices 4)

# Phase 1. Stop at the paper's 110k checkpoint (11 epochs of 10k updates).
bash train.sh "${COMMON[@]}" --config configs/phase1_ps7_pretrain.json \
  --workspace workspace/phase1 --max-epochs 11

# Phase 2. Continue the same optimizer and scheduler through 140k.
bash train.sh "${COMMON[@]}" --config configs/phase2_ps7_soft_hard.json \
  --workspace workspace/phase2 --init-from workspace/phase1/checkpoints/step_00110000.ckpt

# Phase 3. Adapt the PS7 model to PS5 with a new optimizer.
bash train.sh "${COMMON[@]}" --config configs/phase3_ps5_adapt.json \
  --workspace workspace/phase3 --init-from workspace/phase2/checkpoints/step_00140000.ckpt

# Phase 4. Quantize PS5 after adaptation.
bash train.sh "${COMMON[@]}" --config configs/phase4_ps5_quantize.json \
  --workspace workspace/quant_ps5 --init-from workspace/phase3/checkpoints/step_00050000.ckpt
```

For PS7 quantization, branch directly from the Phase 2 checkpoint.

```bash
bash train.sh "${COMMON[@]}" --config configs/phase4_ps7_quantize.json \
  --workspace workspace/quant_ps7 --init-from workspace/phase2/checkpoints/step_00140000.ckpt
```

For Slurm, [train_slurm.sh](../train_slurm.sh) reads `CONFIG` and `RUN_ROOT`, accepts `AIRNET_PYTHON` and `RESUME_CHECKPOINT`, and forwards additional CLI arguments. Match the allocation to the training topology. Override the template partition and comment at submission with your site's settings. Set the Slurm account separately if required.

## What changes between phases

- **PS7 pretraining** activates the predictors at steps 0, 30k, 50k and 70k. AdamW starts with a base learning rate of 1e-5 for the encoders and 1e-4 elsewhere. The per-GPU batch size is 5. The configuration permits 120k updates. If you run the full recipe, still select the 110k checkpoint for Phase 2.
- **PS7 fine-tuning** restores the network, AdamW, scheduler, training loop and each rank's random state. Keep the same rank count, precision, seed, accumulation and epoch length as Phase 1. The batch size changes to 3 per GPU. Each update samples one threshold uniformly from [0, 0.5] for all four stages. Validation uses 0.5.
- **PS5 adaptation** resizes all four patch projection kernels from 7 × 7 to 5 × 5 by bicubic interpolation with antialiasing, then scales the weights by 49/25. The other weights carry over unchanged. A fresh AdamW uses 1.25e-6 for the encoders and 1.25e-5 elsewhere.
- **Quantization** calibrates eight channels on the retained Gaussians. The bit widths are 8/8 for position offsets, 7/7 for scales, 7 for rotation and 8/4/4 for Y/Cr/Cb. PS5 first trains shared ranges alone for 10k updates. It then freezes those ranges and trains the predictors and image-specific offsets for 30k updates. PS7 trains both jointly for 30k updates. The codec learning rate is 1e-4.

Validation's `parameter_bpp` counts the ANS payload and estimated table overhead. The paper's supplementary BPP uses a different convention. It counts the uncompressed attribute bits, one selection bit per candidate and 16 FP32 adjustments per image.

## Resume an interrupted run

Keep the original workspace, effective configuration, validation manifest, source tree, installed extensions and image indices. Use the same arguments and replace `--init-from` with `--resume` pointing to a checkpoint in that workspace. For example, after 20k PS5 updates, run

```bash
bash train.sh "${COMMON[@]}" --config configs/phase3_ps5_adapt.json \
  --workspace workspace/phase3 --resume workspace/phase3/checkpoints/step_00020000.ckpt
```

Each completed epoch produces a full `.ckpt` and a matching `.ckpt.sha256`. Keep both files. Only load checkpoints from trusted sources. A new phase verifies its parent before restoring the required state. A resume also checks the current run's source and native library identities, optimizer, scheduler, loop counters and per-rank random states. For Phase 4, retain the workspace's `quantization/` directory so training can verify calibration and restore learned ranges.

Inspect `training_metrics.jsonl`, `validation_metrics.jsonl` or run `tensorboard --logdir workspace/phase3/tensorboard_logs`.
