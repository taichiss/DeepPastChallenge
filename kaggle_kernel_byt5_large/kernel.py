#!/usr/bin/env python3
"""
Standalone Kaggle kernel entry for ByT5-large inference.
Uses an internal byte-level tokenizer to avoid tokenizer config mismatches.
"""

import re
from pathlib import Path
from typing import List, Optional

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM
from tqdm.auto import tqdm


# ──────────────────────────────────────────────
# Paths (Kaggle)
# ──────────────────────────────────────────────
MODEL_PATH = "/kaggle/input/models/suzukitaichi/byt5-large-full-15ep/pytorch/default/1/byt5_large_full_15ep/byt5-large/checkpoint-2490"
TEST_PATH = "/kaggle/input/deep-past-initiative-machine-translation/test.csv"
OUT_PATH = "/kaggle/working/submission.csv"

# Generation params
BATCH_SIZE = 4
MAX_INPUT_LENGTH = 256
MAX_NEW_TOKENS = 256
NUM_BEAMS = 4
LENGTH_PENALTY = 1.0


# ──────────────────────────────────────────────
# Preprocess (same as training)
# ──────────────────────────────────────────────
BIG_GAP = re.compile(r'(\.{3,}|…+|……|\[\.+\])')
SMALL_GAP = re.compile(r'(xx+|\[x\]|\bx\b(?!\w))', re.I)
SUBSCRIPT = str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789')
SPECIAL = str.maketrans('ḫḪ', 'hH')


def preprocess_src(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = BIG_GAP.sub('<gap>', text)
    text = SMALL_GAP.sub('<gap>', text)
    text = text.translate(SPECIAL)
    text = text.translate(SUBSCRIPT)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def postprocess_pred(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r'\s+', ' ', text).strip()


def chunked(items: List[str], n: int):
    for i in range(0, len(items), n):
        yield items[i:i + n]


class SimpleByT5Tokenizer:
    pad_id = 0
    eos_id = 1
    unk_id = 2
    offset = 3
    byte_vocab = 256

    def encode(self, text: str, max_length: Optional[int] = None) -> List[int]:
        if not isinstance(text, str):
            text = ""
        b = text.encode("utf-8")
        ids = [byte + self.offset for byte in b]
        if max_length is not None:
            max_body = max(max_length - 1, 0)
            ids = ids[:max_body]
        ids.append(self.eos_id)
        return ids

    def batch_encode(self, texts: List[str], max_length: Optional[int] = None):
        seqs = [self.encode(t, max_length=max_length) for t in texts]
        max_len = max(len(s) for s in seqs) if seqs else 0
        input_ids = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            if not s:
                continue
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            attention_mask[i, : len(s)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def decode(self, ids: List[int]) -> str:
        byte_arr = bytearray()
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.unk_id):
                continue
            if self.offset <= idx < self.offset + self.byte_vocab:
                byte_arr.append(idx - self.offset)
        return byte_arr.decode("utf-8", errors="ignore")

    def batch_decode(self, sequences: List[List[int]]) -> List[str]:
        return [self.decode(seq) for seq in sequences]


def infer(
    model_path: str,
    texts: List[str],
    batch_size: int,
    max_input_length: int,
    max_new_tokens: int,
    num_beams: int,
    length_penalty: float,
    device: torch.device,
) -> List[str]:
    tokenizer = SimpleByT5Tokenizer()
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_path)).to(device)
    model.eval()
    if model.config.pad_token_id is None:
        model.config.pad_token_id = 0
    if model.config.eos_token_id is None:
        model.config.eos_token_id = 1

    use_bf16 = device.type == "cuda" and getattr(torch.cuda, "is_bf16_supported", lambda: False)()

    preds: List[str] = []
    for batch in tqdm(list(chunked(texts, batch_size)), desc="Generating"):
        enc = tokenizer.batch_encode(batch, max_length=max_input_length)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            if use_bf16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model.generate(
                        **enc,
                        num_beams=num_beams,
                        max_new_tokens=max_new_tokens,
                        length_penalty=length_penalty,
                        early_stopping=True,
                        pad_token_id=0,
                        eos_token_id=1,
                    )
            else:
                out = model.generate(
                    **enc,
                    num_beams=num_beams,
                    max_new_tokens=max_new_tokens,
                    length_penalty=length_penalty,
                    early_stopping=True,
                    pad_token_id=0,
                    eos_token_id=1,
                )
        batch_preds = tokenizer.batch_decode(out.detach().cpu().tolist())
        preds.extend([postprocess_pred(p) for p in batch_preds])
    return preds


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_path = Path(TEST_PATH)
    if not test_path.exists():
        # Fallback: find any test.csv under /kaggle/input
        candidates = list(Path("/kaggle/input").rglob("test.csv"))
        if candidates:
            test_path = candidates[0]
        else:
            raise FileNotFoundError(f"TEST_PATH not found: {TEST_PATH}")

    test_df = pd.read_csv(test_path)
    inputs = [
        "translate Akkadian to English: " + preprocess_src(t)
        for t in test_df["transliteration"].tolist()
    ]

    preds = infer(
        MODEL_PATH,
        inputs,
        BATCH_SIZE,
        MAX_INPUT_LENGTH,
        MAX_NEW_TOKENS,
        NUM_BEAMS,
        LENGTH_PENALTY,
        device,
    )

    out_df = pd.DataFrame({"id": test_df["id"].tolist(), "translation": preds})
    out_path = Path(OUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    print(out_df.head(3).to_csv(index=False))


if __name__ == "__main__":
    main()
