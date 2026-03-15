#!/usr/bin/env python3
"""
ByT5 サイズ比較学習スクリプト
small (300M) / base (580M) / large (1.2B) / xl (3.7B) / xxl (12B) を順次ファインチューニングし、
val の geo_mean (√(BLEU × chrF++)) を比較する。

使い方:
  uv run python script/compare_byt5_sizes.py

結果は results/byt5_comparison/ に保存される。
xxl は LoRA を適用（他はフルファインチューニング）。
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
# 設定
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


@dataclass
class CompareConfig:
    # データ
    data_path: str = os.getenv("BYT5_DATA_PATH", "data/train.csv")
    output_dir: str = os.getenv("BYT5_OUTPUT_DIR", "results/byt5_comparison")

    # モデルリスト
    models: List[str] = field(default_factory=lambda: [
        "google/byt5-small",
        "google/byt5-base",
        "google/byt5-large",
        "google/byt5-xl",
        "google/byt5-xxl",
    ])

    # 環境変数 BYT5_MODELS があれば優先（例: "google/byt5-large"）
    def resolved_models(self) -> List[str]:
        env = os.getenv("BYT5_MODELS", "").strip()
        if env:
            return [m.strip() for m in env.split(",") if m.strip()]
        return self.models

    # 学習設定（None なら全件）
    max_train_samples: Optional[int] = _env_opt_int("BYT5_MAX_TRAIN_SAMPLES", None)  # 学習に使うサンプル数 (None=全件)
    max_val_samples:   Optional[int] = _env_opt_int("BYT5_MAX_VAL_SAMPLES", None)    # 検証に使うサンプル数 (None=全件)
    val_split:         float = _env_float("BYT5_VAL_SPLIT", 0.15) # 検証割合

    epochs: int = _env_int("BYT5_EPOCHS", 15)
    learning_rate: float = _env_float("BYT5_LR", 1e-4)
    max_length: int = _env_int("BYT5_MAX_LENGTH", 256)  # ByT5-large の VRAM 対策で 256 (full: 512)
    batch_size: int = _env_int("BYT5_BATCH_SIZE", 1)
    grad_accum: int = _env_int("BYT5_GRAD_ACCUM", 8)
    gradient_checkpointing: bool = os.getenv("BYT5_GRAD_CHECKPOINT", "1").strip() != "0"  # VRAM 節約
    logging_steps: int = _env_int("BYT5_LOGGING_STEPS", 10)
    eval_steps: int = _env_int("BYT5_EVAL_STEPS", 32)
    save_steps: int = _env_int("BYT5_SAVE_STEPS", 32)  # steps で保存する場合に使用
    save_every_epochs: int = _env_int("BYT5_SAVE_EVERY_EPOCHS", 5)
    save_total_limit: int = _env_int("BYT5_SAVE_TOTAL_LIMIT", 4)
    max_steps: Optional[int] = _env_opt_int("BYT5_MAX_STEPS", None)
    warmup_steps: int = _env_int("BYT5_WARMUP_STEPS", 0)

    seed: int = 42

    # データ処理
    drop_train_overlap: bool = os.getenv("BYT5_DROP_TRAIN_OVERLAP", "0").strip() != "0"

    # Stage2 などで初期化に使うチェックポイント
    init_checkpoint: str = os.getenv("BYT5_INIT_CHECKPOINT", "").strip()

    # アテンション実装
    # RTX 50xx + PyTorch 2.10 で SDPA が CUBLAS_STATUS_INVALID_VALUE を起こす場合があるため
    # まずは安定な eager を既定にする。
    attn_implementation: str = "eager"  # "eager" | "sdpa"

    # CUDA が不安定な場合は CPU にフォールバック
    use_cpu: bool = False

    # 評価
    eval_bleu: bool = True
    eval_chrf: bool = True
    skip_final_eval: bool = os.getenv("BYT5_SKIP_FINAL_EVAL", "0").strip() != "0"

    # LoRA (XXL 向け)
    lora_r: int = _env_int("BYT5_LORA_R", 16)
    lora_alpha: int = _env_int("BYT5_LORA_ALPHA", 32)
    lora_dropout: float = _env_float("BYT5_LORA_DROPOUT", 0.05)
    lora_target_modules: List[str] = field(default_factory=lambda: ["q", "k", "v", "o"])
    xxl_use_4bit: bool = os.getenv("BYT5_XXL_4BIT", "1").strip() != "0"
    xl_use_lora: bool = os.getenv("BYT5_XL_LORA", "0").strip() != "0"
    xl_head_only: bool = os.getenv("BYT5_XL_HEAD_ONLY", "0").strip() != "0"

    # Partial fine-tuning (base weights)
    partial_finetune: bool = os.getenv("BYT5_PARTIAL_FINETUNE", "0").strip() != "0"
    partial_enc_last_n: int = _env_int("BYT5_PARTIAL_ENC_LAST_N", 2)
    partial_dec_last_n: int = _env_int("BYT5_PARTIAL_DEC_LAST_N", 2)
    partial_train_dec_final_ln: bool = os.getenv("BYT5_PARTIAL_DEC_FINAL_LN", "1").strip() != "0"
    partial_train_lm_head: bool = os.getenv("BYT5_PARTIAL_LM_HEAD", "1").strip() != "0"
    partial_keep_lora: bool = os.getenv("BYT5_PARTIAL_KEEP_LORA", "1").strip() != "0"

    # Mixed precision
    fp16: bool = os.getenv("BYT5_FP16", "0").strip() != "0"
    bf16: bool = os.getenv("BYT5_BF16", "0").strip() != "0"

    def use_lora_for(self, model_name: str) -> bool:
        short = model_name.split("/")[-1].lower()
        if short.endswith("xxl"):
            return True
        if self.xl_use_lora and short.endswith("xl") and not short.endswith("xxl"):
            return True
        return False


# ──────────────────────────────────────────────
# 前処理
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
    """transliteration 側の前処理"""
    if not isinstance(text, str):
        return ""
    text = BIG_GAP.sub('<gap>', text)
    text = SMALL_GAP.sub('<gap>', text)
    text = text.translate(SPECIAL)
    text = text.translate(SUBSCRIPT)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def preprocess_tgt(text: str) -> str:
    """translation 側の前処理"""
    if not isinstance(text, str):
        return ""
    text = ANNOTATION.sub('', text)
    # 角括弧内の補完テキスト保持、括弧除去
    text = re.sub(r'\[([^\]]+)\]', r'\1', text)
    # 禁止文字 (gap タグを保護)
    text = text.replace('<gap>', '\x00GAP\x00')
    text = re.sub(r'[!?()"——<>⌈⌋⌊\[\]+ʾ/;]', '', text)
    text = text.replace('\x00GAP\x00', '<gap>')
    # 分数変換
    for pat, rep in FRACTION_PATTERNS:
        text = pat.sub(rep, text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def simple_sentence_aligner(df: pd.DataFrame) -> pd.DataFrame:
    """文アライメント：英文数 = アッカド行数が一致する場合のみ分割"""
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
# 評価
# ──────────────────────────────────────────────

def compute_metrics_from_lists(preds: List[str], refs: List[str]) -> Dict[str, float]:
    """BLEU, chrF++, geo_mean を計算"""
    try:
        import sacrebleu
        bleu  = sacrebleu.corpus_bleu(preds, [refs]).score
        chrf  = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
        geo   = math.sqrt(bleu * chrf) if bleu > 0 and chrf > 0 else 0.0
        return {"bleu": round(bleu, 4), "chrf": round(chrf, 4), "geo_mean": round(geo, 4)}
    except ImportError:
        logger.warning("sacrebleu not found, skipping metrics")
        return {"bleu": 0.0, "chrf": 0.0, "geo_mean": 0.0}


def cuda_batched_matmul_ok() -> bool:
    """RTX 50xx などで strided batched GEMM が落ちるかの簡易チェック"""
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
# メイン学習ループ
# ──────────────────────────────────────────────

def train_and_eval_model(model_name: str, train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: CompareConfig) -> Dict:
    """1モデルを学習・評価して結果 dict を返す"""
    from transformers import (
        AutoTokenizer, AutoModelForSeq2SeqLM, BitsAndBytesConfig,
        DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments
    )
    from datasets import Dataset
    import numpy as np

    short_name = model_name.split("/")[-1]
    model_output_dir = Path(cfg.output_dir) / short_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"\n{'='*60}")
    logger.info(f"  Model: {model_name}")
    logger.info(f"  Train: {len(train_df)} | Val: {len(val_df)}")
    logger.info(f"{'='*60}")

    # ── 前処理 ──
    train_df = train_df.copy()
    val_df   = val_df.copy()

    train_df['input_text']  = train_df['transliteration'].apply(
        lambda x: "translate Akkadian to English: " + preprocess_src(x))
    train_df['target_text'] = train_df['translation'].apply(preprocess_tgt)

    val_df['input_text']    = val_df['transliteration'].apply(
        lambda x: "translate Akkadian to English: " + preprocess_src(x))
    val_df['target_text']   = val_df['translation'].apply(preprocess_tgt)

    train_ds = Dataset.from_pandas(train_df[['input_text', 'target_text']])
    val_ds   = Dataset.from_pandas(val_df[['input_text', 'target_text']])

    # ── トークナイザ ──
    load_name = cfg.init_checkpoint or model_name
    if cfg.init_checkpoint:
        logger.info(f"Using init checkpoint: {cfg.init_checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(load_name)

    def tokenize(examples):
        model_inputs = tokenizer(
            examples['input_text'],
            max_length=cfg.max_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=examples['target_text'],
            max_length=cfg.max_length,
            truncation=True,
        )
        model_inputs['labels'] = labels['input_ids']
        return model_inputs

    tokenized_train = train_ds.map(tokenize, batched=True, remove_columns=train_ds.column_names)
    use_eval = len(val_df) > 0
    tokenized_val = None
    if use_eval:
        tokenized_val = val_ds.map(tokenize, batched=True, remove_columns=val_ds.column_names)

    # ── モデル ──
    gc.collect()
    if torch.cuda.is_available() and not cfg.use_cpu:
        torch.cuda.empty_cache()

    # SDPA を避けたい場合は eager を使用
    use_lora = cfg.use_lora_for(model_name)
    load_kwargs = {
        "attn_implementation": cfg.attn_implementation,
    }

    # XXL は 4bit + LoRA 前提で軽量化（GPU 全載せ）
    if use_lora and cfg.xxl_use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        load_kwargs.update({
            "quantization_config": bnb_config,
            "device_map": {"": 0},
        })
    elif cfg.fp16:
        load_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForSeq2SeqLM.from_pretrained(
        load_name,
        **load_kwargs,
    )
    if use_lora:
        from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
        if cfg.xxl_use_4bit:
            try:
                model = prepare_model_for_kbit_training(model)
            except Exception:
                pass
        lora_config = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
            task_type=TaskType.SEQ_2_SEQ_LM,
        )
        logger.info(
            "Applying LoRA: r=%s, alpha=%s, dropout=%s, target_modules=%s",
            cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout, cfg.lora_target_modules
        )
        model = get_peft_model(model, lora_config)
        try:
            model.print_trainable_parameters()
        except Exception:
            pass

    # XL は head のみ学習（optional, LoRA 併用時は無効）
    if (not use_lora) and cfg.xl_head_only and (short_name.endswith("xl") and not short_name.endswith("xxl")):
        logger.info("Applying head-only training for %s (lm_head/shared only).", short_name)
        for p in model.parameters():
            p.requires_grad = False
        for name, p in model.named_parameters():
            if name.startswith("lm_head") or name.startswith("shared"):
                p.requires_grad = True
        try:
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in model.parameters())
            logger.info("Trainable params: %s / %s (%.4f%%)", trainable, total, 100 * trainable / total)
        except Exception:
            pass

    # 部分更新（LoRA + 最終層のみ）
    if cfg.partial_finetune:
        import re
        logger.info("Applying partial fine-tune: enc_last=%s, dec_last=%s, dec_final_ln=%s, lm_head=%s",
                    cfg.partial_enc_last_n, cfg.partial_dec_last_n,
                    cfg.partial_train_dec_final_ln, cfg.partial_train_lm_head)
        for p in model.parameters():
            p.requires_grad = False

        # keep LoRA params trainable
        if cfg.partial_keep_lora:
            for name, p in model.named_parameters():
                if "lora_" in name:
                    p.requires_grad = True

        # determine last layer indices
        enc_n = getattr(model.config, "num_layers", None)
        dec_n = getattr(model.config, "num_decoder_layers", None) or enc_n
        enc_last = set(range(max(0, (enc_n or 0) - cfg.partial_enc_last_n), enc_n or 0))
        dec_last = set(range(max(0, (dec_n or 0) - cfg.partial_dec_last_n), dec_n or 0))

        enc_re = re.compile(r"^encoder\\.block\\.(\\d+)\\.")
        dec_re = re.compile(r"^decoder\\.block\\.(\\d+)\\.")

        for name, p in model.named_parameters():
            m = enc_re.match(name)
            if m and int(m.group(1)) in enc_last:
                p.requires_grad = True
                continue
            m = dec_re.match(name)
            if m and int(m.group(1)) in dec_last:
                p.requires_grad = True
                continue
            if cfg.partial_train_dec_final_ln and name.startswith("decoder.final_layer_norm"):
                p.requires_grad = True
                continue
            if cfg.partial_train_lm_head and name.startswith("lm_head"):
                p.requires_grad = True

        try:
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in model.parameters())
            logger.info("Trainable params: %s / %s (%.4f%%)", trainable, total, 100 * trainable / total)
        except Exception:
            pass
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, pad_to_multiple_of=8)

    compute_metrics = None
    if use_eval:
        # ── 評価関数 ──
        def compute_metrics(eval_preds):
            preds, labels = eval_preds
            if isinstance(preds, tuple):
                preds = preds[0]
            if hasattr(preds, 'ndim') and preds.ndim == 3:
                preds = np.argmax(preds, axis=-1)
            preds  = np.clip(preds.astype(np.int64), 0, tokenizer.vocab_size - 1)
            labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
            decoded_preds  = tokenizer.batch_decode(preds,  skip_special_tokens=True)
            decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
            metrics = compute_metrics_from_lists(decoded_preds, decoded_labels)
            return metrics

    # ── TrainingArguments ──
    # steps 計算（eval は毎epoch、保存はsave_every_epochsごと）
    steps_per_epoch = max(1, math.ceil(len(train_df) / (cfg.batch_size * cfg.grad_accum)))
    eval_steps = steps_per_epoch
    if cfg.eval_steps and cfg.eval_steps > 0:
        eval_steps = cfg.eval_steps
    if cfg.save_steps and cfg.save_steps > 0:
        save_steps = cfg.save_steps
    else:
        save_steps = max(1, steps_per_epoch * max(1, cfg.save_every_epochs))
    max_steps = cfg.max_steps if cfg.max_steps and cfg.max_steps > 0 else None

    use_fp16 = bool(cfg.fp16 and not cfg.bf16)
    use_bf16 = bool(cfg.bf16)

    load_best = bool(use_eval and (save_steps % eval_steps == 0))
    if use_eval and not load_best:
        logger.warning(
            "load_best_model_at_end disabled because save_steps (%s) is not a multiple of eval_steps (%s).",
            save_steps, eval_steps
        )

    args = Seq2SeqTrainingArguments(
        output_dir                  = str(model_output_dir),
        eval_strategy               = "steps" if use_eval else "no",
        eval_steps                  = eval_steps if use_eval else 1,
        save_strategy               = "steps",
        save_steps                  = save_steps,
        load_best_model_at_end      = load_best,
        metric_for_best_model       = "geo_mean" if use_eval else None,
        greater_is_better           = True if use_eval else None,
        learning_rate               = cfg.learning_rate,
        warmup_steps                = cfg.warmup_steps,
        optim                       = "adafactor",
        label_smoothing_factor      = 0.1,
        fp16                        = use_fp16,
        bf16                        = use_bf16,
        per_device_train_batch_size = cfg.batch_size,
        per_device_eval_batch_size  = cfg.batch_size,
        gradient_accumulation_steps = cfg.grad_accum,
        weight_decay                = 0.01,
        save_total_limit            = cfg.save_total_limit,
        num_train_epochs            = cfg.epochs,
        max_steps                   = max_steps if max_steps is not None else -1,
        predict_with_generate       = True,
        generation_max_length       = cfg.max_length,
        logging_steps               = cfg.logging_steps,
        report_to                   = "none",
        seed                        = cfg.seed,
        use_cpu                     = cfg.use_cpu,
    )

    trainer = Seq2SeqTrainer(
        model            = model,
        args             = args,
        train_dataset    = tokenized_train,
        eval_dataset     = tokenized_val if use_eval else None,
        processing_class = tokenizer,   # transformers 5.x: tokenizer → processing_class
        data_collator    = data_collator,
        compute_metrics  = compute_metrics,
    )

    t_start = time.time()
    logger.info(f"▶ Training {short_name} ...")
    # 既存のチェックポイントがあれば再開
    resume_ckpt = None
    ckpts = sorted(model_output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
    if ckpts:
        resume_ckpt = str(ckpts[-1])
        logger.info(f"Resuming from checkpoint: {resume_ckpt}")
    trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed = time.time() - t_start

    # ── 最終評価 ──
    final_metrics = {}
    if use_eval and not cfg.skip_final_eval:
        logger.info(f"▶ Final evaluation for {short_name} ...")
        eval_result = trainer.evaluate()
        final_metrics = {k.replace("eval_", ""): v for k, v in eval_result.items()}

    # ── 推論サンプル ──
    sample_src_df = val_df if use_eval else train_df
    sample_inputs = sample_src_df['input_text'].head(5).tolist()
    sample_refs   = sample_src_df['target_text'].head(5).tolist()
    sample_preds  = []

    model.eval()
    with torch.inference_mode():
        for inp in sample_inputs:
            tok = tokenizer(inp, return_tensors="pt", max_length=cfg.max_length, truncation=True)
            tok = {k: v.to(model.device) for k, v in tok.items()}
            out = model.generate(**tok, num_beams=4, max_new_tokens=256)
            sample_preds.append(tokenizer.decode(out[0], skip_special_tokens=True))

    # クリーンアップ
    del model
    gc.collect()
    if torch.cuda.is_available() and not cfg.use_cpu:
        torch.cuda.empty_cache()

    # ログ保存（学習曲線向け）
    try:
        log_path = model_output_dir / "trainer_log.jsonl"
        with open(log_path, "w", encoding="utf-8") as f:
            for entry in trainer.state.log_history:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        log_csv_path = model_output_dir / "trainer_log.csv"
        pd.DataFrame(trainer.state.log_history).to_csv(log_csv_path, index=False)
    except Exception as e:
        logger.warning(f"Failed to save trainer logs: {e}")

    result = {
        "model":       model_name,
        "params_M":    {
            "byt5-small": 300,
            "byt5-base":  580,
            "byt5-large": 1200,
            "byt5-xl":    3700,
            "byt5-xxl":   12000,
        }.get(short_name, "?"),
        "lora":        bool(use_lora),
        "train_time_min": round(elapsed / 60, 1),
        "bleu":        final_metrics.get("bleu", 0),
        "chrf":        final_metrics.get("chrf", 0),
        "geo_mean":    final_metrics.get("geo_mean", 0),
        "best_checkpoint": trainer.state.best_model_checkpoint if use_eval else None,
        "samples":     [{"input": i, "ref": r, "pred": p}
                        for i, r, p in zip(sample_inputs[:3], sample_refs[:3], sample_preds[:3])],
    }
    logger.info(f"✅ {short_name}: geo_mean={result['geo_mean']:.4f}, "
                f"BLEU={result['bleu']:.2f}, chrF++={result['chrf']:.2f}, "
                f"time={result['train_time_min']}min")
    return result


# ──────────────────────────────────────────────
# エントリポイント
# ──────────────────────────────────────────────

def main():
    cfg = CompareConfig()
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    # シード固定
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    # SDPA を避ける設定（CUBLAS_INVALID_VALUE 対策）
    if torch.cuda.is_available():
        if cfg.attn_implementation == "eager":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)

        if not cfg.use_cpu and not cuda_batched_matmul_ok():
            logger.warning("CUDA batched GEMM が不安定なため、CPU にフォールバックします。")
            cfg.use_cpu = True

    # データ読み込み
    device_name = "CPU" if cfg.use_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device_name}")

    logger.info(f"Loading data from {cfg.data_path} ...")
    df = pd.read_csv(cfg.data_path)
    logger.info(f"Raw rows: {len(df)}")

    # translation_en → translation に揃える
    if "translation" not in df.columns and "translation_en" in df.columns:
        df = df.rename(columns={"translation_en": "translation"})
        logger.info("Renamed column: translation_en -> translation")

    # train.csv と重複する oare_id を除外（Stage1 用）
    data_path = Path(cfg.data_path).resolve()
    train_path = (Path(__file__).parent.parent / "data" / "train.csv").resolve()
    if cfg.drop_train_overlap and data_path != train_path:
        if "oare_id" in df.columns:
            try:
                train_ids = pd.read_csv(train_path, usecols=["oare_id"], dtype=str)["oare_id"].dropna()
                before = len(df)
                df = df[~df["oare_id"].isin(set(train_ids))]
                logger.info(f"Dropped overlap with train.csv: {before} -> {len(df)}")
            except Exception as e:
                logger.warning(f"Failed to drop train overlap: {e}")
        else:
            logger.warning("drop_train_overlap is on but oare_id column is missing; skipping.")

    # 文アライメント
    df = simple_sentence_aligner(df)
    logger.info(f"After alignment: {len(df)} sentence pairs")

    # シャッフル・制限
    df = df.sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
    if cfg.max_train_samples is not None or cfg.max_val_samples is not None:
        total_limit = 0
        if cfg.max_train_samples is not None:
            total_limit += cfg.max_train_samples
        if cfg.max_val_samples is not None:
            total_limit += cfg.max_val_samples
        if total_limit > 0:
            df = df.iloc[:min(len(df), total_limit)]

    # Train/Val 分割
    n_val   = int(len(df) * cfg.val_split)
    if cfg.max_val_samples is not None:
        n_val = min(cfg.max_val_samples, n_val)
    n_train = len(df) - n_val
    val_df   = df.iloc[:n_val].reset_index(drop=True)
    train_df = df.iloc[n_val:n_val + n_train].reset_index(drop=True)

    logger.info(f"Train: {len(train_df)} | Val: {len(val_df)}")

    # ── 全モデル学習・評価 ──
    all_results = []
    for model_name in cfg.resolved_models():
        try:
            result = train_and_eval_model(model_name, train_df, val_df, cfg)
            all_results.append(result)
        except torch.cuda.OutOfMemoryError:
            logger.error(f"OOM for {model_name}! Skipping.")
            all_results.append({"model": model_name, "error": "OOM"})
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            logger.error(f"Error for {model_name}: {e}")
            all_results.append({"model": model_name, "error": str(e)})

    # ── 結果サマリー ──
    summary_path = Path(cfg.output_dir) / "comparison_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    logger.info(f"\nResults saved to {summary_path}")

    # CSV サマリー（可視化・集計用）
    summary_csv = Path(cfg.output_dir) / "comparison_results.csv"
    try:
        flat_rows = []
        for r in all_results:
            row = {k: v for k, v in r.items() if k not in ("samples",)}
            flat_rows.append(row)
        pd.DataFrame(flat_rows).to_csv(summary_csv, index=False)
        logger.info(f"Results CSV saved to {summary_csv}")
    except Exception as e:
        logger.warning(f"Failed to save results CSV: {e}")

    # 学習曲線向けの結合ログ
    curves_csv = Path(cfg.output_dir) / "learning_curves.csv"
    try:
        curve_rows = []
        for model_name in cfg.resolved_models():
            short = model_name.split("/")[-1]
            log_csv = Path(cfg.output_dir) / short / "trainer_log.csv"
            if not log_csv.exists():
                continue
            df_log = pd.read_csv(log_csv)
            if df_log.empty:
                continue
            df_log.insert(0, "model", short)
            curve_rows.append(df_log)
        if curve_rows:
            pd.concat(curve_rows, ignore_index=True).to_csv(curves_csv, index=False)
            logger.info(f"Learning curves CSV saved to {curves_csv}")
    except Exception as e:
        logger.warning(f"Failed to save learning curves CSV: {e}")

    print("\n" + "="*65)
    print(f"{'Model':<22} {'Params':>8} {'geo_mean':>10} {'BLEU':>8} {'chrF++':>8} {'Time(min)':>10}")
    print("-"*65)
    for r in all_results:
        if "error" in r:
            print(f"{r['model'].split('/')[-1]:<22} {'?':>8} {'ERROR':>10} {r['error'][:20]}")
        else:
            print(f"{r['model'].split('/')[-1]:<22} {str(r['params_M'])+'M':>8} "
                  f"{r['geo_mean']:>10.4f} {r['bleu']:>8.2f} {r['chrf']:>8.2f} {r['train_time_min']:>10.1f}")
    print("="*65)

    # サンプル翻訳表示
    for r in all_results:
        if "samples" in r:
            print(f"\n── {r['model'].split('/')[-1]} 翻訳サンプル ──")
            for s in r["samples"][:2]:
                print(f"  src : {s['input'][:80]}...")
                print(f"  ref : {s['ref'][:80]}")
                print(f"  pred: {s['pred'][:80]}")
                print()


if __name__ == "__main__":
    main()
