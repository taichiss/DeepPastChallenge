#!/usr/bin/env python3
"""
ByT5 XL / XXL のロード確認スクリプト
- XL: fp16 でロードを試み、失敗時は 4bit にフォールバック
- XXL: 4bit でロードし、LoRA を適用
結果は標準出力にログされる（リダイレクト推奨）
"""

import gc
import logging
import os

import torch
from transformers import AutoModelForSeq2SeqLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("byt5-load-check")


def _clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _log_device_map(model):
    device_map = getattr(model, "hf_device_map", None)
    if device_map:
        logger.info("device_map=%s", device_map)


def _gpu_total_gib() -> int:
    if not torch.cuda.is_available():
        return 0
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    return max(1, int(total_bytes / (1024 ** 3)))


def load_xl():
    model_name = "google/byt5-xl"
    logger.info("=== Loading %s (fp16) ===", model_name)
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            dtype=torch.float16,
            device_map="auto",
        )
        _log_device_map(model)
        logger.info("Loaded %s (fp16) OK", model_name)
        del model
        _clear_cuda()
        return
    except Exception as e:
        logger.warning("fp16 load failed for %s: %s", model_name, e)
        _clear_cuda()

    logger.info("Retrying %s with 4bit (bitsandbytes) ...", model_name)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
    )
    _log_device_map(model)
    logger.info("Loaded %s (4bit) OK", model_name)
    del model
    _clear_cuda()


def load_xxl_with_lora():
    model_name = "google/byt5-xxl"
    logger.info("=== Loading %s (4bit) + LoRA ===", model_name)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    try:
        # まずは GPU に全載せを試みる
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map={"": 0},
        )
        logger.info("Loaded %s on GPU-only (4bit) OK", model_name)
    except Exception as e:
        logger.warning("GPU-only 4bit load failed for %s: %s", model_name, e)
        _clear_cuda()
        # CPU オフロードを許可して再試行
        gpu_gib = _gpu_total_gib()
        max_memory = {
            0: f"{max(1, gpu_gib - 2)}GiB",
            "cpu": "48GiB",
        }
        offload_folder = os.path.join("results", "byt5_comparison", "offload")
        os.makedirs(offload_folder, exist_ok=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            max_memory=max_memory,
            offload_folder=offload_folder,
        )
        logger.info("Loaded %s with CPU offload (4bit) OK", model_name)
    _log_device_map(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q", "k", "v", "o"],
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    model = get_peft_model(model, lora_config)
    try:
        model.print_trainable_parameters()
    except Exception:
        pass
    logger.info("LoRA applied OK for %s", model_name)

    del model
    _clear_cuda()


def main():
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    logger.info("cuda_available=%s", torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("gpu=%s", torch.cuda.get_device_name(0))

    load_xl()
    load_xxl_with_lora()

    logger.info("Done.")


if __name__ == "__main__":
    main()
