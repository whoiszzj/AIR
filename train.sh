#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

"${PYTHON_BIN}" train/train_airnet_pl.py \
  --config configs/train_config.json \
  --workspace workspace/confidence_v1 \
  --batch_size_forward 5 \
  --gradient_accumulation_steps 1 \
  --enable_gradient_checkpointing True \
  --enable_mixed_precision False \
  --max_epochs 12 \
  --num_iterations 10000 \
  --log_every 20 \
  --vis_every 2000 \
  --num_vis_images 32 \
  --enable_tensorboard True \
  --seed 114514
