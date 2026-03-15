#!/usr/bin/env python3
"""
Small-scale LoRA specialization experiment for document classes.

- Trains one LoRA adapter per class on a tiny split (train=100, val=20)
- Evaluates base vs class-specific adapter on the same validation split
- Saves adapters + merged models + metrics summary
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


@dataclass
class Split:
    train: List[dict]
    val: List[dict]


def load_rows(csv_path: Path) -> List[dict]:
    import csv

    rows: List[dict] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def make_splits(
    rows: List[dict],
    classes: List[str],
    train_n: int,
    val_n: int,
    val_ratio: float,
    val_override: Dict[str, int],
    seed: int,
) -> Dict[str, Split]:
    rng = random.Random(seed)
    splits: Dict[str, Split] = {}
    for cls in classes:
        cls_rows = [r for r in rows if r.get("rule_class") == cls]
        rng.shuffle(cls_rows)
        # Adjust counts if not enough samples
        n_total = len(cls_rows)
        # Decide validation count (priority: override > fixed val_n > ratio > none)
        if cls in val_override:
            n_val = min(val_override[cls], n_total)
        elif val_n > 0:
            n_val = min(val_n, n_total)
        elif val_ratio and val_ratio > 0:
            n_val = int(n_total * val_ratio)
            n_val = max(1, n_val) if n_total > 1 else n_total
        else:
            n_val = 0
        if n_val >= n_total and n_total > 0:
            n_val = n_total - 1
        # train_n <= 0 means "use all remaining after val split"
        if train_n <= 0:
            n_train = max(0, n_total - n_val)
        else:
            n_train = min(train_n, max(0, n_total - n_val))
        train = cls_rows[:n_train]
        val = cls_rows[n_train : n_train + n_val]
        splits[cls] = Split(train=train, val=val)
    return splits


def compute_metrics(preds: List[str], refs: List[str]) -> Dict[str, float]:
    try:
        import sacrebleu
    except Exception as e:
        raise RuntimeError("sacrebleu is required for metrics") from e

    bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    chrf = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
    geo = math.sqrt(bleu * chrf) if bleu > 0 and chrf > 0 else 0.0
    return {"bleu": bleu, "chrf": chrf, "geo_mean": geo}


def build_dataset(rows: List[dict]) -> List[Tuple[str, str]]:
    data: List[Tuple[str, str]] = []
    for r in rows:
        src = r.get("transliteration") or ""
        tgt = r.get("translation") or r.get("translation_en") or ""
        data.append((src, tgt))
    return data


def tokenize_dataset(tokenizer, pairs: List[Tuple[str, str]], max_source_len: int, max_target_len: int):
    from datasets import Dataset

    sources = [p[0] for p in pairs]
    targets = [p[1] for p in pairs]

    def preprocess(examples):
        # transformers>=5 removed as_target_tokenizer; use text_target instead
        model_inputs = tokenizer(
            examples["source"],
            text_target=examples["target"],
            max_length=max_source_len,
            max_target_length=max_target_len,
            truncation=True,
        )
        return model_inputs

    ds = Dataset.from_dict({"source": sources, "target": targets})
    ds = ds.map(preprocess, batched=True, remove_columns=["source", "target"])
    return ds


def generate_predictions(model, tokenizer, sources: List[str], max_new_tokens: int, num_beams: int, device):
    import torch
    from tqdm import tqdm

    preds: List[str] = []
    model.eval()
    for src in tqdm(sources, desc="Generating", leave=False):
        inputs = tokenizer(src, return_tensors="pt", truncation=True).to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        preds.append(text)
    return preds


def train_lora(
    base_ckpt: Path,
    out_dir: Path,
    train_pairs: List[Tuple[str, str]],
    val_pairs: List[Tuple[str, str]],
    max_source_len: int,
    max_target_len: int,
    epochs: int,
    max_steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    grad_checkpoint: bool,
    fp16: bool,
):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq
    from peft import LoraConfig, get_peft_model, TaskType

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(base_ckpt))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(base_ckpt))

    # Apply LoRA
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q", "k", "v", "o"],
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    model = get_peft_model(model, lora_config)

    model.to(device)
    if grad_checkpoint:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    train_ds = tokenize_dataset(tokenizer, train_pairs, max_source_len, max_target_len)
    val_ds = tokenize_dataset(tokenizer, val_pairs, max_source_len, max_target_len)

    max_steps = max_steps if max_steps and max_steps > 0 else -1
    args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir / "trainer"),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        fp16=fp16,
        gradient_checkpointing=grad_checkpoint,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="no",
        report_to=[],
        seed=seed,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    trainer.train()

    # Save adapter
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Merge and save full model
    merged_dir = out_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    return adapter_dir, merged_dir


def eval_model(model_path: Path, pairs: List[Tuple[str, str]], max_new_tokens: int, num_beams: int):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_path))
    model.to(device)

    sources = [p[0] for p in pairs]
    refs = [p[1] for p in pairs]
    preds = generate_predictions(model, tokenizer, sources, max_new_tokens, num_beams, device)
    metrics = compute_metrics(preds, refs)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="data/train_add_cls.csv")
    parser.add_argument("--base_ckpt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="results/cls_lora_experiment")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_n", type=int, default=100, help="<=0 to use all available after val split")
    parser.add_argument("--val_n", type=int, default=20, help="<=0 to disable validation split")
    parser.add_argument("--val_ratio", type=float, default=0.0, help="If >0 and val_n<=0, use ratio for val split")
    parser.add_argument(
        "--val_override",
        type=str,
        default="",
        help="Override val count per class, e.g. \"account/list/receipt=40,letter=50\"",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=0, help="If >0, override epochs with fixed max steps")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_source_len", type=int, default=512)
    parser.add_argument("--max_target_len", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--grad_checkpoint", type=int, default=1, help="1 to enable gradient checkpointing")
    parser.add_argument("--fp16", type=int, default=1, help="1 to enable fp16, 0 to disable")
    args = parser.parse_args()

    seed_everything(args.seed)

    csv_path = Path(args.csv)
    base_ckpt = Path(args.base_ckpt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(csv_path)

    classes = [
        "letter",
        "account/list/receipt",
        "debt/loan",
        "seal",
    ]

    # parse val_override
    val_override: Dict[str, int] = {}
    if args.val_override:
        for part in args.val_override.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"Invalid val_override segment: {part}")
            k, v = part.split("=", 1)
            k = k.strip()
            v = v.strip()
            if not v.isdigit():
                raise ValueError(f"Invalid val_override value: {part}")
            val_override[k] = int(v)

    splits = make_splits(rows, classes, args.train_n, args.val_n, args.val_ratio, val_override, args.seed)

    # save splits for reproducibility
    splits_path = out_dir / "splits.json"
    serializable = {
        cls: {
            "train_ids": [r["oare_id"] for r in sp.train],
            "val_ids": [r["oare_id"] for r in sp.val],
        }
        for cls, sp in splits.items()
    }
    splits_path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {}

    # evaluate base model once per class
    for cls, split in splits.items():
        train_pairs = build_dataset(split.train)
        val_pairs = build_dataset(split.val)

        if len(train_pairs) == 0 or len(val_pairs) == 0:
            summary[cls] = {"error": "not enough samples"}
            continue

        cls_dir = out_dir / cls.replace("/", "_")
        cls_dir.mkdir(parents=True, exist_ok=True)

        # Train LoRA
        adapter_dir, merged_dir = train_lora(
            base_ckpt,
            cls_dir,
            train_pairs,
            val_pairs,
            args.max_source_len,
            args.max_target_len,
            args.epochs,
            args.max_steps,
            args.batch_size,
            args.lr,
            args.seed,
            bool(args.grad_checkpoint),
            bool(args.fp16),
        )

        if val_pairs:
            # Evaluate base model on val
            base_metrics = eval_model(base_ckpt, val_pairs, args.max_new_tokens, args.num_beams)
            # Evaluate merged adapter on val
            lora_metrics = eval_model(merged_dir, val_pairs, args.max_new_tokens, args.num_beams)
        else:
            base_metrics = {}
            lora_metrics = {}

        summary[cls] = {
            "n_train": len(train_pairs),
            "n_val": len(val_pairs),
            "base": base_metrics,
            "lora": lora_metrics,
            "adapter_dir": str(adapter_dir),
            "merged_dir": str(merged_dir),
        }

        # Save per-class summary
        (cls_dir / "metrics.json").write_text(
            json.dumps(summary[cls], ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # Save overall summary
    summary_path = out_dir / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Saved metrics to", summary_path)


if __name__ == "__main__":
    main()
