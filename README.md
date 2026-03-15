# Deep Past Challenge

Kaggle competition: Akkadian (cuneiform transliteration) → English machine translation.

This repository is a playground for training and inference experiments (primarily ByT5) with a focus on
reproducible runs driven by environment variables.

## Quickstart

This repository is designed to run with `uv` (see `pyproject.toml` / `uv.lock`).

```bash
uv sync
```

## Repository Layout

```
DeepPastChallenge/
├── data/           # Data files
│   ├── train.csv                    # Training data
│   ├── test.csv                     # Test data
│   ├── sample_submission.csv        # Submission template
│   ├── publications.csv             # Publications (~580MB)
│   ├── published_texts.csv          # Published texts (~11MB)
│   ├── OA_Lexicon_eBL.csv           # Lexicon
│   ├── eBL_Dictionary.csv           # Dictionary
│   ├── Sentences_Oare_FirstWord_LinNum.csv
│   ├── bibliography.csv
│   ├── resources.csv
│   └── deep-past-initiative-machine-translation.zip
│
├── doc/            # Docs
│   ├── overview/   # Competition overview / dataset notes
│   └── disccusion/ # Kaggle discussions (archived)
│
├── notebook/       # Notebooks & research scripts
│   ├── dpc-starter-*.ipynb          # Baselines (train/infer)
│   ├── byt5-*.ipynb / *.py          # ByT5 experiments
│   ├── chunky_v*.py                 # Long-text chunking
│   ├── *-mbr-*.ipynb                # MBR decoding
│   └── *ensemble*.ipynb             # Ensembling / averaging
│
├── script/         # Training/inference scripts (used)
│   ├── compare_byt5_sizes.py        # Main training driver (ByT5 sizes, LoRA, partial FT)
│   └── submission.py                # Kaggle submission helper(s)
├── scripts/        # Utility / experiment scripts
│   └── cls_lora_experiment.py       # Doc-classification × LoRA experiments
└── README.md
```

## Key Techniques

| Area | Notes |
|------|------|
| Models | ByT5 (primary), TranslateGemma (exploratory) |
| Decoding | Beam search, MBR decoding, weight averaging |
| Preprocessing | Gap normalization, character normalization, alignment, chunking |
| Postprocessing | Unicode fractions, de-duplication, forbidden-character removal |
| HP tuning | Optuna (e.g., `num_beams`, `length_penalty`) |
| Metric | `sqrt(BLEU × chrF++)` (chrF++ uses `word_order=2`) |

## Document Classification (Rule-Based)

- Build `train_add_cls.csv` using rule-based labeling, then run class-specific LoRA experiments.
- See `doc/document_classification_rules.md` for the rules.

Classes:

- `letter`
- `administrative regulation`
- `legal/judgement`
- `debt/loan`
- `account/list/receipt`
- `seal`
- `other`

## Model Strategy (Implementation-Aligned Summary)

- Start from a ByT5-large base checkpoint (example:
  `results/byt5_large_full_512_3000steps/byt5-large/checkpoint-2490`).
- Split training data by document class and train LoRA adapters per class (selected classes).
- Compare “base model vs class-specific LoRA” on the same validation split.

LoRA classes:

- `letter`
- `account/list/receipt`
- `debt/loan`
- `seal`

## Running Class-Specific LoRA Experiments

### Small-Scale Smoke Test

```bash
uv run python scripts/cls_lora_experiment.py \
  --csv data/train_add_cls.csv \
  --base_ckpt results/byt5_large_full_512_3000steps/byt5-large/checkpoint-2490 \
  --out_dir results/cls_lora_experiment \
  --train_n 100 --val_n 20 \
  --epochs 3 --max_steps 10 --batch_size 2 --lr 2e-4 \
  --max_source_len 512 --max_target_len 512 \
  --max_new_tokens 256 --num_beams 4 \
  --grad_checkpoint 1 --fp16 0
```

### Full Run (Use All Samples)

```bash
uv run python scripts/cls_lora_experiment.py \
  --csv data/train_add_cls.csv \
  --base_ckpt results/byt5_large_full_512_3000steps/byt5-large/checkpoint-2490 \
  --out_dir results/cls_lora_experiment \
  --train_n 0 --val_n 10 \
  --epochs 3 --max_steps 3000 --batch_size 2 --lr 5e-5 \
  --max_source_len 256 --max_target_len 256 \
  --max_new_tokens 512 --num_beams 4 \
  --grad_checkpoint 1 --fp16 0
```

### Background Run (nohup)

```bash
nohup uv run python scripts/cls_lora_experiment.py \
  --csv data/train_add_cls.csv \
  --base_ckpt results/byt5_large_full_512_3000steps/byt5-large/checkpoint-2490 \
  --out_dir results/cls_lora_experiment \
  --train_n 0 --val_n 10 \
  --epochs 3 --max_steps 3000 --batch_size 2 --lr 5e-5 \
  --max_source_len 256 --max_target_len 256 \
  --max_new_tokens 512 --num_beams 4 \
  --grad_checkpoint 1 --fp16 0 \
  > results/cls_lora_experiment/nohup_cls_lora_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

### Outputs

- `results/cls_lora_experiment/<class>/adapter/` LoRA adapter
- `results/cls_lora_experiment/<class>/merged/` Merged (LoRA merged into base) model
- `results/cls_lora_experiment/metrics_summary.json` Metrics summary

## Training ByT5 XL / XXL (compare_byt5_sizes.py)

All ByT5-size training in this repo is driven by `script/compare_byt5_sizes.py` and configured via `BYT5_*`
environment variables.

### GPU Preflight (Recommended)

Before launching long runs, confirm CUDA is visible from the same shell you will use for training:

```bash
nvidia-smi

uv run python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device_count:", torch.cuda.device_count())
    print("device_name:", torch.cuda.get_device_name(0))
PY
```

### ByT5-XL (LoRA + Partial Fine-Tune)

This configuration trains:
- `encoder` last 2 blocks
- `decoder` last 2 blocks
- decoder final layer norm
- `lm_head`
- plus LoRA on attention projections (`q`, `k`, `v`, `o`)

```bash
OUT_DIR="results/byt5_xl_lora_partial_6000steps"
mkdir -p "${OUT_DIR}"

nohup env \
  UV_CACHE_DIR=/tmp/uv-cache \
  BYT5_MODELS=google/byt5-xl \
  BYT5_DATA_PATH=data/train.csv \
  BYT5_OUTPUT_DIR="${OUT_DIR}" \
  BYT5_VAL_SPLIT=0.15 \
  BYT5_MAX_LENGTH=512 \
  BYT5_LR=1e-4 \
  BYT5_BATCH_SIZE=1 \
  BYT5_GRAD_ACCUM=8 \
  BYT5_GRAD_CHECKPOINT=1 \
  BYT5_MAX_STEPS=6000 \
  BYT5_EVAL_STEPS=3000 \
  BYT5_SAVE_STEPS=3000 \
  BYT5_SAVE_TOTAL_LIMIT=3 \
  BYT5_XL_LORA=1 \
  BYT5_LORA_R=16 \
  BYT5_LORA_ALPHA=32 \
  BYT5_LORA_DROPOUT=0.05 \
  BYT5_PARTIAL_FINETUNE=1 \
  BYT5_PARTIAL_ENC_LAST_N=2 \
  BYT5_PARTIAL_DEC_LAST_N=2 \
  BYT5_PARTIAL_DEC_FINAL_LN=1 \
  BYT5_PARTIAL_LM_HEAD=1 \
  BYT5_PARTIAL_KEEP_LORA=1 \
  uv run python script/compare_byt5_sizes.py \
  > "${OUT_DIR}/nohup_xl_lora_partial_6000steps.log" 2>&1 &
```

Notes:
- The script auto-resumes if `checkpoint-*` exists under `BYT5_OUTPUT_DIR/byt5-xl/`.
- Increase to `BYT5_MAX_STEPS=12000` to continue longer (keep the same output dir to resume).

### ByT5-XXL (4-bit + LoRA)

ByT5-XXL is very large. This repo loads it in 4-bit (bitsandbytes) and trains LoRA on attention by default.

```bash
OUT_DIR="results/byt5_xxl_4bit_lora_3000steps"
mkdir -p "${OUT_DIR}"

nohup env \
  UV_CACHE_DIR=/tmp/uv-cache \
  BYT5_MODELS=google/byt5-xxl \
  BYT5_XXL_4BIT=1 \
  BYT5_DATA_PATH=data/train.csv \
  BYT5_OUTPUT_DIR="${OUT_DIR}" \
  BYT5_VAL_SPLIT=0.15 \
  BYT5_MAX_LENGTH=256 \
  BYT5_LR=1e-4 \
  BYT5_BATCH_SIZE=1 \
  BYT5_GRAD_ACCUM=8 \
  BYT5_GRAD_CHECKPOINT=1 \
  BYT5_MAX_STEPS=3000 \
  BYT5_EVAL_STEPS=1000 \
  BYT5_SAVE_STEPS=1000 \
  BYT5_SAVE_TOTAL_LIMIT=4 \
  BYT5_LORA_R=16 \
  BYT5_LORA_ALPHA=32 \
  BYT5_LORA_DROPOUT=0.05 \
  uv run python script/compare_byt5_sizes.py \
  > "${OUT_DIR}/nohup_xxl_4bit_lora_3000steps.log" 2>&1 &
```

Notes:
- XXL requires enough system RAM and disk for the checkpoint; if you see mmap/RAM errors, reduce concurrency and/or
  add swap.
- `BYT5_MAX_LENGTH=256` is a practical default for 16GB-class GPUs; increase only if you have headroom.

### Outputs (compare_byt5_sizes.py)

After a run, the script writes:
- `BYT5_OUTPUT_DIR/comparison_results.json` and `BYT5_OUTPUT_DIR/comparison_results.csv`
- `BYT5_OUTPUT_DIR/<model_short_name>/trainer_log.jsonl` and `BYT5_OUTPUT_DIR/<model_short_name>/trainer_log.csv`

## Competition Strategy Docs

For the full write-up, see `doc/strategy/`:

| File | Description |
|------|-------------|
| [strategy_overview.md](doc/strategy/strategy_overview.md) | Overall approach and competition pitfalls |
| [strategy_byt5_t5.md](doc/strategy/strategy_byt5_t5.md) | ByT5 strategy details (preprocess → infer → postprocess) |
| [strategy_gemma_transfer.md](doc/strategy/strategy_gemma_transfer.md) | TranslateGemma strategy and LoRA settings |
| [preprocessing_guide.md](doc/strategy/preprocessing_guide.md) | Preprocessing guidelines (with code) |

## Competition-Specific Notes

- **Gap markers**: normalize `x`, `...` to `<gap>` (`<big_gap>` is deprecated for the latest data).
- **Fractions**: postprocess into Unicode fractions (`½`, `⅓`, etc.), with a space between integer and fraction (`2 ½`).
- **LLM post-editing**: generally hurts due to surface-matching evaluation; avoid paraphrasing.
- **ByT5**: byte-level modeling is robust to noisy transliteration (diacritics, bracketed gaps, mixed symbols).
- **Input prefix**: many experiments use `translate Akkadian to English: ` as an instruction-style prefix.
