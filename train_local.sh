#!/usr/bin/env bash
# train on this PC (RTX 3060 12GB)
# ./train_local.sh       ->  20 hours of training
# ./train_local.sh 48    ->  48 hours
# stop with Ctrl+C and run it again with the same number to continue
set -euo pipefail
cd "$(dirname "$0")"

hours=${1:-20}

# /tmp is too small for installing PyTorch
mkdir -p data/tmp
export TMPDIR="$PWD/data/tmp"

if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
.venv/bin/pip install -q -r requirements.txt

export HF_HOME="$PWD/data/hf"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

.venv/bin/python data.py

# small batch so it fits in 12GB, systemd-inhibit stops the PC from sleeping
systemd-inhibit --what=sleep --why="training my model" \
    .venv/bin/python -u train.py --hours "$hours" --batch 8 --accumulate 8 --save-minutes 15 \
    2>&1 | tee -a train.log
