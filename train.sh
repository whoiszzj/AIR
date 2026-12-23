#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONNOUSERSITE=1
exec "${AIRNET_PYTHON:-${PYTHON_BIN:-python3}}" -B -m train.train_airnet_pl "$@"
