#!/usr/bin/env python3
"""
ByT5 XL / XXL の学習動作確認（最小ステップ）
- XL: fp16 でロードして 1 step 学習
- XXL: 4bit + CPUオフロードでロードし LoRA を適用して 1 step 学習
"""

import gc
import logging
import os
from typing import Optional

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("byt5-train-check")


def _clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _gpu_total_gib() -> int:
    if not torch.cuda.is_available():
        return 0
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    return max(1, int(total_bytes / (1024 ** 3)))


def _device_from_map_value(v) -> Optional[torch.device]:
    if v is None:
        return None
    if isinstance(v, int):
        return torch.device(f"cuda:{v}")
    if isinstance(v, str):
        if v == "cpu":
            return torch.device("cpu")
        if v.startswith("cuda"):
            return torch.device(v)
    return None


def _input_device(model) -> torch.device:
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for key in ("shared", "encoder.embed_tokens", "decoder.embed_tokens"):
            if key in device_map:
                dev = _device_from_map_value(device_map[key])
                if dev is not None:
                    return dev
    return next(model.parameters()).device


def _load_sample_pair():
    df = pd.read_csv("data/train.csv").dropna()
    row = df.iloc[0]
    src = f"translate Akkadian to English: {row['transliteration']}"
    tgt = str(row["translation"])
    return src, tgt


def _tokenize_pair(tokenizer, src: str, tgt: str, max_length: int = 64):
    model_inputs = tokenizer(src, max_length=max_length, truncation=True, return_tensors="pt")
    labels = tokenizer(text_target=tgt, max_length=max_length, truncation=True, return_tensors="pt")["input_ids"]
    # pad token -> -100
    labels = labels.clone()
    labels[labels == tokenizer.pad_token_id] = -100
    model_inputs["labels"] = labels
    return model_inputs


def _train_one_step(model, tokenizer, src: str, tgt: str):
    model.train()
    model.config.use_cache = False
    inputs = _tokenize_pair(tokenizer, src, tgt)
    device = _input_device(model)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4)

    outputs = model(**inputs)
    loss = outputs.loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    logger.info("train step OK: loss=%.4f", float(loss.detach().cpu()))


def train_xl():
    model_name = "google/byt5-xl"
    logger.info("=== Train check: %s (fp16) ===", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        dtype=torch.float16,
        device_map="auto",
    )
    try:
        model.gradient_checkpointing_enable()
    except Exception:
        pass

    src, tgt = _load_sample_pair()
    _train_one_step(model, tokenizer, src, tgt)

    del model
    _clear_cuda()


def train_xxl_with_lora():
    model_name = "google/byt5-xxl"
    logger.info("=== Train check: %s (4bit + LoRA) ===", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    # まずは GPU 全載せ（4bit）を試す
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map={"": 0},
        )
    except Exception as e:
        logger.warning("GPU-only 4bit load failed: %s", e)
        # CPU オフロードはこの transformers 版では制限されることがあるため一旦断念
        raise

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q", "k", "v", "o"],
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    model = get_peft_model(model, lora_config)
    try:
        model.gradient_checkpointing_enable()
    except Exception:
        pass

    src, tgt = _load_sample_pair()
    _train_one_step(model, tokenizer, src, tgt)

    del model
    _clear_cuda()


def main():
    logger.info("cuda_available=%s", torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("gpu=%s", torch.cuda.get_device_name(0))

    try:
        train_xl()
    except Exception as e:
        logger.exception("XL train check failed: %s", e)
    try:
        train_xxl_with_lora()
    except Exception as e:
        logger.exception("XXL train check failed: %s", e)
    logger.info("Done.")


if __name__ == "__main__":
    main()
