#!/usr/bin/env bash
#SBATCH --job-name=AIR-train
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --comment=TODO_slurm_comment
#SBATCH --no-requeue
#SBATCH --propagate=NONE

# Supply site-specific partition and project options with sbatch. Run from the repository root.
set -euo pipefail
: "${SLURM_JOB_ID:?Requires an explicitly submitted Slurm allocation}"
: "${CONFIG:?Set CONFIG to a phase configuration}"
: "${RUN_ROOT:?Set RUN_ROOT to the experiment workspace}"
export AIRNET_CODE_ROOT="$(realpath "${AIRNET_CODE_ROOT:-${SLURM_SUBMIT_DIR}}")"
PYTHON="${AIRNET_PYTHON:-python3}"
unset PYTHONPATH TORCH_EXTENSIONS_DIR
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$RUN_ROOT"
RUN_ROOT="$(realpath "$RUN_ROOT")"
exec 9>"$RUN_ROOT/.active.lock"
flock -n 9 || { echo 'Workspace already has an active training owner' >&2; exit 2; }
cd "$AIRNET_CODE_ROOT"
ARGS=(--config "$CONFIG" --workspace "$RUN_ROOT")
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then ARGS+=(--resume "$RESUME_CHECKPOINT"); fi
exec srun --nodes="$SLURM_NNODES" --ntasks="$SLURM_NTASKS" \
    --distribution=block:block --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
    --kill-on-bad-exit=1 "$PYTHON" -B -m train.train_airnet_pl "${ARGS[@]}" "$@"
