#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

CONFIG="${CONFIG:-configs/small.yaml}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
GPUS=${GPUS:-$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)}

exec torchrun --standalone --nproc_per_node="${GPUS}" \
  train.py "$CONFIG" "$@"
