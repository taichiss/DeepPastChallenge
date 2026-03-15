#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/dev/DeepPastChallenge"
STAGE1_OUT="${ROOT}/results/byt5_large_stage1_lr1e-5_300steps"
STAGE2_OUT="${ROOT}/results/byt5_large_stage2_20ep"
STAGE2_LOG="${STAGE2_OUT}/nohup_stage2.log"

STAGE1_CKPT="${1:-}"
if [ -z "${STAGE1_CKPT}" ]; then
  STAGE1_CKPT="${STAGE1_OUT}/byt5-large/checkpoint-300"
fi

if [ ! -d "${STAGE1_CKPT}" ]; then
  echo "[Stage2] ERROR: checkpoint dir not found: ${STAGE1_CKPT}" | tee -a "${STAGE2_LOG}"
  exit 1
fi

mkdir -p "${STAGE2_OUT}"

export CUDA_VISIBLE_DEVICES=0
if [ -d "/usr/lib/wsl/lib" ]; then
  export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
fi

echo "[Stage2] Starting from: ${STAGE1_CKPT}" | tee -a "${STAGE2_LOG}"

UV_CACHE_DIR=/tmp/uv-cache \
BYT5_MODELS=google/byt5-large \
BYT5_DATA_PATH=data/train.csv \
BYT5_INIT_CHECKPOINT="${STAGE1_CKPT}" \
BYT5_LR=1e-4 \
BYT5_EPOCHS=20 \
BYT5_MAX_LENGTH=512 \
BYT5_BATCH_SIZE=1 \
BYT5_GRAD_ACCUM=8 \
BYT5_GRAD_CHECKPOINT=0 \
BYT5_EVAL_STEPS=0 \
BYT5_SAVE_STEPS=0 \
BYT5_SAVE_EVERY_EPOCHS=1 \
BYT5_SAVE_TOTAL_LIMIT=25 \
BYT5_OUTPUT_DIR=results/byt5_large_stage2_20ep \
uv run python script/compare_byt5_sizes.py >> "${STAGE2_LOG}" 2>&1

echo "[Stage2] Completed." | tee -a "${STAGE2_LOG}"
