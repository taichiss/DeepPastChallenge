#!/usr/bin/env python3
"""
ByT5-XL freeze-middle training script.

Trains ByT5-XL with LoRA on all attention heads + selective layer unfreezing.
Freezes a band of middle layers in both encoder and decoder, trains early + late
layers plus LoRA adapters, decoder final LN, and LM head.

Usage:
  FREEZE_MID_START=8 FREEZE_MID_END=28 uv run python scripts/train_xl_freeze_middle.py

All config via env vars (see TrainConfig below).
"""

import os
import gc
import re
import json
import time
import math
import logging
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import pandas as pd
import numpy as np
import torch

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Env helpers
# ──────────────────────────────────────────────

def _env_int(name: str, default: int) -> int:
    val = os.getenv(name, "").strip()
    if not val:
        return default
    try:
        return int(val)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name, "").strip()
    if not val:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _env_opt_int(name: str, default: Optional[int]) -> Optional[int]:
    val = os.getenv(name, "").strip().lower()
    if not val or val in {"none", "null"}:
        return default
    try:
        return int(val)
    except ValueError:
        return default


# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

@dataclass
class TrainConfig:
    # Data
    data_path: str = os.getenv("DATA_PATH", "data/train.csv")
    output_dir: str = os.getenv("OUTPUT_DIR", "results/byt5_xl_freeze_middle")
    val_split: float = _env_float("VAL_SPLIT", 0.15)
    max_train_samples: Optional[int] = _env_opt_int("MAX_TRAIN_SAMPLES", None)
    max_val_samples: Optional[int] = _env_opt_int("MAX_VAL_SAMPLES", None)

    # Curriculum: stage 1 = external data only, stage 2 = 50/50 external + DATA_PATH
    # Comma-separated list of CSV files for external/auxiliary data
    curriculum_data: str = os.getenv("CURRICULUM_DATA", "").strip()
    curriculum_stage1_steps: int = _env_int("CURRICULUM_STAGE1_STEPS", 12000)
    curriculum_stage2_ratio: float = _env_float("CURRICULUM_STAGE2_RATIO", 0.5)  # fraction of main data in stage 2

    # Training
    epochs: int = _env_int("EPOCHS", 15)
    max_steps: Optional[int] = _env_opt_int("MAX_STEPS", None)
    learning_rate: float = _env_float("LR", 1e-4)
    max_length: int = _env_int("MAX_LENGTH", 256)
    batch_size: int = _env_int("BATCH_SIZE", 1)
    grad_accum: int = _env_int("GRAD_ACCUM", 8)
    warmup_steps: int = _env_int("WARMUP_STEPS", 0)
    logging_steps: int = _env_int("LOGGING_STEPS", 5)
    eval_steps: int = _env_int("EVAL_STEPS", 100)
    eval_samples: int = _env_int("EVAL_SAMPLES", 10)  # subset for mid-training evals (full val at end)
    save_steps: int = _env_int("SAVE_STEPS", 32)
    save_total_limit: int = _env_int("SAVE_TOTAL_LIMIT", 4)
    bf16: bool = os.getenv("BF16", "0").strip() != "0"
    seed: int = 42

    # Checkpoint resume
    init_checkpoint: str = os.getenv("INIT_CHECKPOINT", "").strip()

    # LoRA
    lora_r: int = _env_int("LORA_R", 16)
    lora_alpha: int = _env_int("LORA_ALPHA", 32)
    lora_dropout: float = _env_float("LORA_DROPOUT", 0.05)
    lora_target_modules: List[str] = field(default_factory=lambda: ["q", "k", "v", "o"])

    # Freeze-middle (encoder: 36 layers, decoder: 12 layers in byt5-xl)
    freeze_mid_start_enc: int = _env_int("FREEZE_MID_START_ENC", 8)
    freeze_mid_end_enc: int = _env_int("FREEZE_MID_END_ENC", 28)
    freeze_mid_start_dec: int = _env_int("FREEZE_MID_START_DEC", 3)
    freeze_mid_end_dec: int = _env_int("FREEZE_MID_END_DEC", 9)

    # Logging
    wandb_project: str = os.getenv("WANDB_PROJECT", "deep-past-challenge")
    wandb_run_name: str = os.getenv("WANDB_RUN_NAME", "")

    # RTX 50xx workaround
    attn_implementation: str = "eager"


# ──────────────────────────────────────────────
# Preprocessing (from compare_byt5_sizes.py)
# ──────────────────────────────────────────────

BIG_GAP = re.compile(r'(\.{3,}|…+|……|\[\.+\])')
SMALL_GAP = re.compile(r'(xx+|\[x\]|\bx\b(?!\w))', re.I)
ANNOTATION = re.compile(r'\((fem|plur|pl|sing|singular|plural|\?|!)\.?\s*\w*\)', re.I)
SUBSCRIPT = str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789')
SPECIAL   = str.maketrans('ḫḪ', 'hH')

FRACTION_PATTERNS = [
    (re.compile(r'(\d+)\.5\b'),     r'\1 ½'),
    (re.compile(r'\b0\.5\b'),       '½'),
    (re.compile(r'(\d+)\.25\b'),    r'\1 ¼'),
    (re.compile(r'\b0\.25\b'),      '¼'),
    (re.compile(r'(\d+)\.75\b'),    r'\1 ¾'),
    (re.compile(r'\b0\.75\b'),      '¾'),
    (re.compile(r'(\d+)\.3{3,}\b'), r'\1 ⅓'),
    (re.compile(r'\b0\.3{3,}\b'),   '⅓'),
    (re.compile(r'(\d+)\.6{3,}\b'), r'\1 ⅔'),
    (re.compile(r'\b0\.6{3,}\b'),   '⅔'),
]


def preprocess_src(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = BIG_GAP.sub('<gap>', text)
    text = SMALL_GAP.sub('<gap>', text)
    text = text.translate(SPECIAL)
    text = text.translate(SUBSCRIPT)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def preprocess_tgt(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = ANNOTATION.sub('', text)
    text = re.sub(r'\[([^\]]+)\]', r'\1', text)
    text = text.replace('<gap>', '\x00GAP\x00')
    text = re.sub(r'[!?()"——<>⌈⌋⌊\[\]+ʾ/;]', '', text)
    text = text.replace('\x00GAP\x00', '<gap>')
    for pat, rep in FRACTION_PATTERNS:
        text = pat.sub(rep, text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def simple_sentence_aligner(df: pd.DataFrame) -> pd.DataFrame:
    aligned = []
    for _, row in df.iterrows():
        src = str(row['transliteration'])
        tgt = str(row['translation'])
        tgt_sents = [t.strip() for t in re.split(r'(?<=[.!?])\s+', tgt) if t.strip()]
        src_lines = [s.strip() for s in src.split('\n') if s.strip()]
        if len(tgt_sents) > 1 and len(tgt_sents) == len(src_lines):
            for s, t in zip(src_lines, tgt_sents):
                if len(s) > 3 and len(t) > 3:
                    aligned.append({'transliteration': s, 'translation': t})
        else:
            aligned.append({'transliteration': src, 'translation': tgt})
    return pd.DataFrame(aligned)


# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────

def compute_metrics_from_lists(preds: List[str], refs: List[str]) -> Dict[str, float]:
    try:
        import sacrebleu
        bleu = sacrebleu.corpus_bleu(preds, [refs]).score
        chrf = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
        geo  = math.sqrt(bleu * chrf) if bleu > 0 and chrf > 0 else 0.0
        return {"bleu": round(bleu, 4), "chrf": round(chrf, 4), "geo_mean": round(geo, 4)}
    except ImportError:
        logger.warning("sacrebleu not found, skipping metrics")
        return {"bleu": 0.0, "chrf": 0.0, "geo_mean": 0.0}


def cuda_batched_matmul_ok() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        q = torch.randn(1, 8, 41, 64, device="cuda")
        k = torch.randn(1, 8, 41, 64, device="cuda")
        _ = torch.matmul(q, k.transpose(3, 2))
        return True
    except Exception as e:
        logger.warning(f"CUDA batched matmul check failed: {e}")
        return False


# ──────────────────────────────────────────────
# Freeze-middle logic
# ──────────────────────────────────────────────

def apply_freeze_middle(model, cfg: TrainConfig):
    """Freeze all params, then selectively unfreeze:
    - LoRA adapters (always)
    - Encoder/decoder layers outside the frozen middle band
    - Decoder final layer norm
    - LM head
    """
    # Get layer counts from the underlying model (unwrap LoRA)
    base_config = model.config
    if hasattr(base_config, 'to_dict') and 'num_layers' not in base_config.to_dict():
        if hasattr(model, 'get_base_model'):
            base_config = model.get_base_model().config
    enc_n = getattr(base_config, "num_layers", None) or 36
    dec_n = getattr(base_config, "num_decoder_layers", None) or enc_n

    enc_mid_start = min(cfg.freeze_mid_start_enc, enc_n)
    enc_mid_end = min(cfg.freeze_mid_end_enc, enc_n)
    dec_mid_start = min(cfg.freeze_mid_start_dec, dec_n)
    dec_mid_end = min(cfg.freeze_mid_end_dec, dec_n)

    enc_train = set(range(0, enc_mid_start)) | set(range(enc_mid_end, enc_n))
    dec_train = set(range(0, dec_mid_start)) | set(range(dec_mid_end, dec_n))

    logger.info("Freeze-middle config:")
    logger.info("  Encoder (%d layers): frozen %d-%d, training 0-%d and %d-%d",
                enc_n, enc_mid_start, enc_mid_end - 1,
                enc_mid_start - 1, enc_mid_end, enc_n - 1)
    logger.info("  Decoder (%d layers): frozen %d-%d, training 0-%d and %d-%d",
                dec_n, dec_mid_start, dec_mid_end - 1,
                dec_mid_start - 1, dec_mid_end, dec_n - 1)
    logger.info("  Encoder: %d trainable, %d frozen", len(enc_train), enc_n - len(enc_train))
    logger.info("  Decoder: %d trainable, %d frozen", len(dec_train), dec_n - len(dec_train))

    # Freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    enc_re = re.compile(r"encoder\.block\.(\d+)\.")
    dec_re = re.compile(r"decoder\.block\.(\d+)\.")

    unfrozen_names = []
    for name, p in model.named_parameters():
        if not p.dtype.is_floating_point:
            continue

        # LoRA params always trainable
        if "lora_" in name:
            p.requires_grad = True
            continue

        # Encoder layers
        m = enc_re.search(name)
        if m:
            if int(m.group(1)) in enc_train:
                p.requires_grad = True
                unfrozen_names.append(name)
            continue

        # Decoder layers
        m = dec_re.search(name)
        if m:
            if int(m.group(1)) in dec_train:
                p.requires_grad = True
                unfrozen_names.append(name)
            continue

        # Decoder final layer norm
        if "decoder.final_layer_norm" in name:
            p.requires_grad = True
            unfrozen_names.append(name)
            continue

        # LM head
        if "lm_head" in name:
            p.requires_grad = True
            unfrozen_names.append(name)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    lora_params = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "lora_" in n)
    base_params = trainable - lora_params

    logger.info("Trainable params: %s / %s (%.2f%%)", f"{trainable:,}", f"{total:,}",
                100 * trainable / total)
    logger.info("  LoRA params: %s", f"{lora_params:,}")
    logger.info("  Base params (unfrozen layers): %s", f"{base_params:,}")

    # Log a sample of unfrozen base param names for verification
    if unfrozen_names:
        logger.info("  Sample unfrozen base params:")
        seen_layers = set()
        for name in unfrozen_names:
            # Extract layer identifier
            m = re.search(r"(encoder|decoder)\.block\.(\d+)", name)
            layer_id = f"{m.group(1)}.block.{m.group(2)}" if m else name.split(".")[0]
            if layer_id not in seen_layers:
                seen_layers.add(layer_id)
                logger.info("    %s", name)

    if base_params == 0:
        logger.error("WARNING: No base model params unfrozen! Check freeze-middle config.")


# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────

def load_and_normalize_csv(path: str) -> pd.DataFrame:
    """Load a CSV and normalize column names to transliteration/translation."""
    df = pd.read_csv(path)
    # Handle various column naming conventions
    renames = {}
    if "akkadian" in df.columns and "transliteration" not in df.columns:
        renames["akkadian"] = "transliteration"
    if "english" in df.columns and "translation" not in df.columns:
        renames["english"] = "translation"
    if "translation_en" in df.columns and "translation" not in df.columns:
        renames["translation_en"] = "translation"
    if renames:
        df = df.rename(columns=renames)
    # Keep only the columns we need
    df = df[["transliteration", "translation"]].dropna()
    return df


def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    """Apply preprocessing to a dataframe with transliteration/translation columns."""
    df = df.copy()
    df['input_text'] = df['transliteration'].apply(
        lambda x: "translate Akkadian to English: " + preprocess_src(x))
    df['target_text'] = df['translation'].apply(preprocess_tgt)
    return df


def train(cfg: TrainConfig):
    from transformers import (
        AutoTokenizer, AutoModelForSeq2SeqLM,
        DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from datasets import Dataset, concatenate_datasets

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    use_curriculum = bool(cfg.curriculum_data)

    # ── Load main data (always needed for val, and stage 2 if curriculum) ──
    logger.info("Loading main data from %s ...", cfg.data_path)
    main_df = load_and_normalize_csv(cfg.data_path)
    logger.info("Main data raw rows: %d", len(main_df))
    main_df = simple_sentence_aligner(main_df)
    logger.info("Main data after alignment: %d", len(main_df))

    main_df = main_df.sample(frac=1, random_state=cfg.seed).reset_index(drop=True)

    # Val split (always from main data)
    n_val = int(len(main_df) * cfg.val_split)
    if cfg.max_val_samples is not None:
        n_val = min(cfg.max_val_samples, n_val)
    val_df = main_df.iloc[:n_val].reset_index(drop=True)
    main_train_df = main_df.iloc[n_val:].reset_index(drop=True)
    logger.info("Main train: %d | Val: %d", len(main_train_df), len(val_df))

    # ── Load curriculum data ──
    ext_df = None
    if use_curriculum:
        ext_parts = []
        for path in cfg.curriculum_data.split(","):
            path = path.strip()
            if not path:
                continue
            logger.info("Loading curriculum data: %s", path)
            part = load_and_normalize_csv(path)
            logger.info("  %d rows", len(part))
            ext_parts.append(part)
        ext_df = pd.concat(ext_parts, ignore_index=True)
        ext_df = ext_df.sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
        logger.info("Total curriculum data: %d rows", len(ext_df))

    # ── Prepare dataframes ──
    val_df = prepare_df(val_df)
    main_train_df = prepare_df(main_train_df)

    if use_curriculum:
        ext_df = prepare_df(ext_df)
        # Stage 1: external only
        stage1_ds = Dataset.from_pandas(ext_df[['input_text', 'target_text']])
        # Stage 2: interleave external + main
        ratio = cfg.curriculum_stage2_ratio
        n_main = len(main_train_df)
        n_ext_s2 = int(n_main * (1 - ratio) / ratio) if ratio > 0 else len(ext_df)
        ext_s2 = ext_df.sample(n=min(n_ext_s2, len(ext_df)), random_state=cfg.seed)
        combined = pd.concat([main_train_df, ext_s2], ignore_index=True)
        combined = combined.sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
        stage2_ds = Dataset.from_pandas(combined[['input_text', 'target_text']])
        logger.info("Stage 1: %d samples (external only)", len(stage1_ds))
        logger.info("Stage 2: %d samples (%d main + %d external, %.0f%% main)",
                     len(stage2_ds), n_main, len(ext_s2), ratio * 100)
    else:
        train_ds = Dataset.from_pandas(main_train_df[['input_text', 'target_text']])

    val_ds = Dataset.from_pandas(val_df[['input_text', 'target_text']])

    # ── Tokenizer ──
    load_name = cfg.init_checkpoint or "google/byt5-xl"
    if cfg.init_checkpoint:
        logger.info("Using init checkpoint: %s", cfg.init_checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(load_name)

    def tokenize(examples):
        model_inputs = tokenizer(
            examples['input_text'], max_length=cfg.max_length, truncation=True)
        labels = tokenizer(
            text_target=examples['target_text'], max_length=cfg.max_length, truncation=True)
        model_inputs['labels'] = labels['input_ids']
        return model_inputs

    # ── Tokenize datasets ──
    if use_curriculum:
        tokenized_stage1 = stage1_ds.map(tokenize, batched=True, remove_columns=stage1_ds.column_names)
        tokenized_stage2 = stage2_ds.map(tokenize, batched=True, remove_columns=stage2_ds.column_names)
    else:
        tokenized_train = train_ds.map(tokenize, batched=True, remove_columns=train_ds.column_names)

    tokenized_val_full = val_ds.map(tokenize, batched=True, remove_columns=val_ds.column_names)

    # Small subset for mid-training evals (fast); full set used only at final eval
    eval_n = min(cfg.eval_samples, len(tokenized_val_full))
    tokenized_val_small = tokenized_val_full.select(range(eval_n))
    logger.info("Eval subsets: %d samples for mid-training, %d for final", eval_n, len(tokenized_val_full))

    # ── Model ──
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("Loading google/byt5-xl ...")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        load_name, attn_implementation=cfg.attn_implementation)

    # ── LoRA ──
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    logger.info("Applying LoRA: r=%d, alpha=%d, dropout=%.2f, targets=%s",
                cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout, cfg.lora_target_modules)
    model = get_peft_model(model, lora_config)

    # ── Freeze middle ──
    apply_freeze_middle(model, cfg)

    # ── Gradient checkpointing ──
    model.gradient_checkpointing_enable()

    # ── Shared training setup ──
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, pad_to_multiple_of=8)
    use_eval = len(val_df) > 0

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        if hasattr(preds, 'ndim') and preds.ndim == 3:
            preds = np.argmax(preds, axis=-1)
        preds = np.clip(preds.astype(np.int64), 0, tokenizer.vocab_size - 1)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        return compute_metrics_from_lists(decoded_preds, decoded_labels)

    # ── Wandb sample prediction callback ──
    from transformers import TrainerCallback

    # Pick a few fixed samples from val for consistent tracking
    n_samples = min(5, len(val_df))
    sample_inputs = val_df['input_text'].head(n_samples).tolist()
    sample_refs = val_df['target_text'].head(n_samples).tolist()

    class PredictionLogCallback(TrainerCallback):
        def __init__(self):
            self.step_offset = 0

        def on_evaluate(self, args, state, control, model=None, **kwargs):
            if model is None:
                return
            try:
                import wandb
                if not wandb.run:
                    return
                model.eval()
                rows = []
                with torch.inference_mode():
                    for src, ref in zip(sample_inputs, sample_refs):
                        tok = tokenizer(src, return_tensors="pt", max_length=cfg.max_length, truncation=True)
                        tok = {k: v.to(model.device) for k, v in tok.items()}
                        out = model.generate(**tok, num_beams=4, max_new_tokens=256)
                        pred = tokenizer.decode(out[0], skip_special_tokens=True)
                        rows.append({"src": src[:200], "ref": ref[:200], "pred": pred[:200]})
                table = wandb.Table(columns=["src", "ref", "pred"], data=[[r["src"], r["ref"], r["pred"]] for r in rows])
                step = state.global_step + self.step_offset
                wandb.log({"predictions": table}, step=step)
            except Exception as e:
                logger.warning("Failed to log predictions to wandb: %s", e)

    prediction_callback = PredictionLogCallback()

    class FullModelSaveCallback(TrainerCallback):
        """Save full model state alongside PEFT checkpoints for both inference and resumption."""
        def on_save(self, args, state, control, **kwargs):
            ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"

            # 1. Save modified base layer weights (for resumption)
            base_weights_path = ckpt_dir / "base_model_trainable.pt"
            try:
                trainable_state = {
                    name: param.data.cpu()
                    for name, param in model.named_parameters()
                    if param.requires_grad and "lora_" not in name
                }
                torch.save(trainable_state, str(base_weights_path))
                logger.info("Saved %d trainable base params to %s",
                           len(trainable_state), base_weights_path)
            except Exception as e:
                logger.warning("Failed to save base weights: %s", e)

            # 2. Save full merged model (for inference)
            full_dir = ckpt_dir / "full_model"
            try:
                model.merge_adapter()
                base = model.get_base_model()
                base.save_pretrained(str(full_dir))
                tokenizer.save_pretrained(str(full_dir))
                model.unmerge_adapter()
                logger.info("Saved full merged model to %s", full_dir)
            except Exception as e:
                logger.warning("Failed to save full model: %s", e)

    full_save_callback = FullModelSaveCallback()

    load_best = bool(use_eval and (cfg.save_steps % cfg.eval_steps == 0))

    def make_args(stage_steps, stage_output_dir):
        return Seq2SeqTrainingArguments(
            output_dir                  = str(stage_output_dir),
            eval_strategy               = "steps" if use_eval else "no",
            eval_steps                  = cfg.eval_steps if use_eval else 1,
            save_strategy               = "steps",
            save_steps                  = cfg.save_steps,
            load_best_model_at_end      = False,  # handled at final eval
            metric_for_best_model       = "geo_mean" if use_eval else None,
            greater_is_better           = True if use_eval else None,
            learning_rate               = cfg.learning_rate,
            warmup_steps                = cfg.warmup_steps,
            optim                       = "adafactor",
            label_smoothing_factor      = 0.1,
            bf16                        = cfg.bf16,
            per_device_train_batch_size = cfg.batch_size,
            per_device_eval_batch_size  = cfg.batch_size,
            gradient_accumulation_steps = cfg.grad_accum,
            weight_decay                = 0.01,
            save_total_limit            = cfg.save_total_limit,
            num_train_epochs            = cfg.epochs,
            max_steps                   = stage_steps if stage_steps else -1,
            predict_with_generate       = True,
            generation_max_length       = cfg.max_length,
            logging_steps               = cfg.logging_steps,
            report_to                   = "wandb",
            run_name                    = cfg.wandb_run_name or None,
            seed                        = cfg.seed,
        )

    # ── wandb config ──
    os.environ["WANDB_PROJECT"] = cfg.wandb_project

    t_start = time.time()

    if use_curriculum:
        # ── Stage 1: external data only ──
        stage1_steps = cfg.curriculum_stage1_steps
        stage2_steps = (cfg.max_steps or 18000) - stage1_steps

        stage1_dir = output_dir / "stage1"
        stage1_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=== STAGE 1: External data only (%d steps) ===", stage1_steps)
        args1 = make_args(stage1_steps, stage1_dir)
        trainer = Seq2SeqTrainer(
            model=model, args=args1, train_dataset=tokenized_stage1,
            eval_dataset=tokenized_val_small if use_eval else None,
            processing_class=tokenizer, data_collator=data_collator,
            compute_metrics=compute_metrics if use_eval else None,
            callbacks=[prediction_callback, full_save_callback],
        )

        try:
            import wandb
            if wandb.run:
                wandb.config.update({
                    "freeze_mid_start_enc": cfg.freeze_mid_start_enc,
                    "freeze_mid_end_enc": cfg.freeze_mid_end_enc,
                    "freeze_mid_start_dec": cfg.freeze_mid_start_dec,
                    "freeze_mid_end_dec": cfg.freeze_mid_end_dec,
                    "lora_r": cfg.lora_r, "lora_alpha": cfg.lora_alpha,
                    "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "total_params": sum(p.numel() for p in model.parameters()),
                    "curriculum": True,
                    "stage1_steps": stage1_steps, "stage2_steps": stage2_steps,
                    "stage2_ratio": cfg.curriculum_stage2_ratio,
                }, allow_val_change=True)
        except Exception:
            pass

        resume_ckpt = None
        ckpts = sorted(stage1_dir.glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
        if ckpts:
            resume_ckpt = str(ckpts[-1])
            logger.info("Resuming stage 1 from: %s", resume_ckpt)

        trainer.train(resume_from_checkpoint=resume_ckpt)

        # ── Stage 2: interleaved data ──
        logger.info("=== STAGE 2: Interleaved data (%d steps) ===", stage2_steps)
        stage2_dir = output_dir / "stage2"
        stage2_dir.mkdir(parents=True, exist_ok=True)

        # Use a single continued run: offset global_step so stage 2 doesn't overwrite stage 1
        args2 = make_args(stage2_steps, stage2_dir)
        # Prevent stage 2 from starting a new wandb run
        args2.report_to = []

        trainer = Seq2SeqTrainer(
            model=model, args=args2, train_dataset=tokenized_stage2,
            eval_dataset=tokenized_val_small if use_eval else None,
            processing_class=tokenizer, data_collator=data_collator,
            compute_metrics=compute_metrics if use_eval else None,
            callbacks=[prediction_callback, full_save_callback],
        )

        # Offset the step counter to continue from stage 1
        trainer.state.global_step = stage1_steps

        # Re-enable wandb logging with offset steps
        class WandbOffsetCallback(TrainerCallback):
            def __init__(self, offset):
                self.offset = offset

            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs is None:
                    return
                try:
                    import wandb
                    if wandb.run:
                        offset_logs = {}
                        for k, v in logs.items():
                            if isinstance(v, (int, float)):
                                offset_logs[k] = v
                        offset_logs["train/global_step"] = state.global_step + self.offset
                        wandb.log(offset_logs, step=state.global_step + self.offset)
                except Exception:
                    pass

        trainer.add_callback(WandbOffsetCallback(stage1_steps))
        prediction_callback.step_offset = stage1_steps

        resume_ckpt = None
        ckpts = sorted(stage2_dir.glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
        if ckpts:
            resume_ckpt = str(ckpts[-1])
            logger.info("Resuming stage 2 from: %s", resume_ckpt)

        trainer.train(resume_from_checkpoint=resume_ckpt)

    else:
        # ── Single-stage training ──
        max_steps = cfg.max_steps if cfg.max_steps and cfg.max_steps > 0 else None
        args = make_args(max_steps, output_dir)
        trainer = Seq2SeqTrainer(
            model=model, args=args, train_dataset=tokenized_train,
            eval_dataset=tokenized_val_small if use_eval else None,
            processing_class=tokenizer, data_collator=data_collator,
            compute_metrics=compute_metrics if use_eval else None,
            callbacks=[prediction_callback, full_save_callback],
        )

        try:
            import wandb
            if wandb.run:
                wandb.config.update({
                    "freeze_mid_start_enc": cfg.freeze_mid_start_enc,
                    "freeze_mid_end_enc": cfg.freeze_mid_end_enc,
                    "freeze_mid_start_dec": cfg.freeze_mid_start_dec,
                    "freeze_mid_end_dec": cfg.freeze_mid_end_dec,
                    "lora_r": cfg.lora_r, "lora_alpha": cfg.lora_alpha,
                    "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "total_params": sum(p.numel() for p in model.parameters()),
                    "curriculum": False,
                }, allow_val_change=True)
        except Exception:
            pass

        logger.info("Starting training ...")
        resume_ckpt = None
        ckpts = sorted(output_dir.glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
        if ckpts:
            resume_ckpt = str(ckpts[-1])
            logger.info("Resuming from checkpoint: %s", resume_ckpt)

        trainer.train(resume_from_checkpoint=resume_ckpt)

    elapsed = time.time() - t_start

    # ── Final eval (full val set) ──
    if use_eval:
        logger.info("Final evaluation on full val set (%d samples) ...", len(tokenized_val_full))
        trainer.eval_dataset = tokenized_val_full
        eval_result = trainer.evaluate()
        metrics = {k.replace("eval_", ""): v for k, v in eval_result.items()}
        logger.info("Final: geo_mean=%.4f, BLEU=%.2f, chrF++=%.2f",
                     metrics.get("geo_mean", 0), metrics.get("bleu", 0), metrics.get("chrf", 0))

    # ── Sample translations ──
    sample_inputs = val_df['input_text'].head(5).tolist()
    sample_refs = val_df['target_text'].head(5).tolist()

    model.eval()
    with torch.inference_mode():
        for inp, ref in zip(sample_inputs, sample_refs):
            tok = tokenizer(inp, return_tensors="pt", max_length=cfg.max_length, truncation=True)
            tok = {k: v.to(model.device) for k, v in tok.items()}
            out = model.generate(**tok, num_beams=4, max_new_tokens=256)
            pred = tokenizer.decode(out[0], skip_special_tokens=True)
            logger.info("  src : %s", inp[:80])
            logger.info("  ref : %s", ref[:80])
            logger.info("  pred: %s", pred[:80])
            logger.info("")

    # ── Save logs ──
    try:
        log_path = output_dir / "trainer_log.jsonl"
        with open(log_path, "w", encoding="utf-8") as f:
            for entry in trainer.state.log_history:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        pd.DataFrame(trainer.state.log_history).to_csv(output_dir / "trainer_log.csv", index=False)
    except Exception as e:
        logger.warning("Failed to save trainer logs: %s", e)

    # ── Save final full model ──
    final_model_dir = output_dir / "final_model"
    try:
        model.merge_adapter()
        base = model.get_base_model()
        base.save_pretrained(str(final_model_dir))
        tokenizer.save_pretrained(str(final_model_dir))
        model.unmerge_adapter()
        logger.info("Saved final merged model to %s", final_model_dir)
    except Exception as e:
        logger.warning("Failed to save final model: %s", e)

    logger.info("Training complete in %.1f min. Output: %s", elapsed / 60, output_dir)


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

def main():
    cfg = TrainConfig()

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    if torch.cuda.is_available():
        if cfg.attn_implementation == "eager":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)

        if not cuda_batched_matmul_ok():
            logger.error("CUDA batched GEMM unstable. Cannot run on GPU.")
            return

    logger.info("Device: %s", "cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Config: freeze_enc=%d-%d, freeze_dec=%d-%d, lr=%s, max_len=%d, lora_r=%d",
                cfg.freeze_mid_start_enc, cfg.freeze_mid_end_enc,
                cfg.freeze_mid_start_dec, cfg.freeze_mid_end_dec,
                cfg.learning_rate, cfg.max_length, cfg.lora_r)

    train(cfg)


if __name__ == "__main__":
    main()
