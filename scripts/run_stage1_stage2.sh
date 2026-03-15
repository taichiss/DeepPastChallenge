#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/dev/DeepPastChallenge"
STAGE1_OUT="${ROOT}/results/byt5_large_stage1_lr1e-5_300steps"
STAGE2_OUT="${ROOT}/results/byt5_large_stage2_20ep"
STAGE1_LOG="${STAGE1_OUT}/nohup_stage1.log"
STAGE2_LOG="${STAGE2_OUT}/nohup_stage2.log"

mkdir -p "$STAGE1_OUT" "$STAGE2_OUT"

export CUDA_VISIBLE_DEVICES=0
if [ -d "/usr/lib/wsl/lib" ]; then
  export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
fi

check_gpu() {
  echo "[GPU] Preflight check..." | tee -a "$STAGE1_LOG"
  /home/dev/DeepPastChallenge/.venv/bin/python - <<'PY'
import torch
print("torch", torch.__version__)
print("torch.version.cuda", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device_count", torch.cuda.device_count())
    print("device_name", torch.cuda.get_device_name(0))
else:
    raise SystemExit(2)
PY
}

run_stage1() {
  echo "[Stage1] Starting..." | tee -a "$STAGE1_LOG"
  UV_CACHE_DIR=/tmp/uv-cache \
  BYT5_MODELS=google/byt5-large \
  BYT5_DATA_PATH=data/additional_training_data.csv \
  BYT5_DROP_TRAIN_OVERLAP=1 \
  BYT5_LR=1e-5 \
  BYT5_MAX_STEPS=300 \
  BYT5_WARMUP_STEPS=30 \
  BYT5_MAX_LENGTH=512 \
  BYT5_OUTPUT_DIR=results/byt5_large_stage1_lr1e-5_300steps \
  BYT5_EVAL_STEPS=100 \
  BYT5_SAVE_STEPS=100 \
  BYT5_SAVE_TOTAL_LIMIT=5 \
  BYT5_VAL_SPLIT=0.15 \
  uv run python script/compare_byt5_sizes.py >> "$STAGE1_LOG" 2>&1
  echo "[Stage1] Completed." | tee -a "$STAGE1_LOG"
}

get_stage1_best_ckpt() {
  /home/dev/DeepPastChallenge/.venv/bin/python - <<'PY'
import json
from pathlib import Path

state = Path("/home/dev/DeepPastChallenge/results/byt5_large_stage1_lr1e-5_300steps/byt5-large/trainer_state.json")
if not state.exists():
    print("")
    raise SystemExit(0)

data = json.loads(state.read_text())
best = data.get("best_model_checkpoint") or ""
if not best:
    ckpts = sorted(Path("/home/dev/DeepPastChallenge/results/byt5_large_stage1_lr1e-5_300steps/byt5-large").glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
    best = str(ckpts[-1]) if ckpts else ""
print(best)
PY
}

prepare_stage2_dir() {
  if [ -d "${STAGE2_OUT}/byt5-large" ]; then
    if ls "${STAGE2_OUT}/byt5-large"/checkpoint-* >/dev/null 2>&1; then
      ts=$(date +%Y%m%d_%H%M%S)
      mv "$STAGE2_OUT" "${STAGE2_OUT}.bak_${ts}"
      mkdir -p "$STAGE2_OUT"
      echo "[Stage2] Moved existing output to ${STAGE2_OUT}.bak_${ts}" | tee -a "$STAGE2_LOG"
    fi
  fi
}

run_stage2() {
  local best_ckpt="$1"
  if [ -z "$best_ckpt" ]; then
    echo "[Stage2] ERROR: best checkpoint not found." | tee -a "$STAGE2_LOG"
    exit 1
  fi
  echo "[Stage2] Starting from: $best_ckpt" | tee -a "$STAGE2_LOG"
  UV_CACHE_DIR=/tmp/uv-cache \
  BYT5_MODELS=google/byt5-large \
  BYT5_DATA_PATH=data/train.csv \
  BYT5_INIT_CHECKPOINT="$best_ckpt" \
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
  uv run python script/compare_byt5_sizes.py >> "$STAGE2_LOG" 2>&1
  echo "[Stage2] Completed." | tee -a "$STAGE2_LOG"
}

check_gpu
run_stage1
best_ckpt=$(get_stage1_best_ckpt)
prepare_stage2_dir
run_stage2 "$best_ckpt"
