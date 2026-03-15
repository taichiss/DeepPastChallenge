#!/usr/bin/env python3
"""
Kaggle inference script with rule-based class routing.

- Apply document classification to test.csv
- If class is account/list/receipt or seal -> use LoRA merged models
- Otherwise -> use base model
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM
from tqdm.auto import tqdm


# ──────────────────────────────────────────────
# Paths (Kaggle)
# ──────────────────────────────────────────────
TEST_PATH = "/kaggle/input/competitions/deep-past-initiative-machine-translation/test.csv"
OUT_PATH = "/kaggle/working/submission.csv"

BASE_MODEL = (
    "/kaggle/input/models/suzukitaichi/byt5-large-full-15ep/pytorch/default/1/"
    "byt5_large_full_15ep/byt5-large/checkpoint-2490"
)
LORA_ACCOUNT = (
    "/kaggle/input/models/suzukitaichi/lora/pytorch/default/1/"
    "cls_lora_experiment/account_list_receipt/merged"
)
LORA_SEAL = (
    "/kaggle/input/models/suzukitaichi/lora/pytorch/default/1/"
    "cls_lora_experiment/seal/merged"
)

# Generation params
BATCH_SIZE = 4
MAX_INPUT_LENGTH = 256
MAX_NEW_TOKENS = 512
NUM_BEAMS = 4
LENGTH_PENALTY = 1.0


# ──────────────────────────────────────────────
# Preprocess (same as training)
# ──────────────────────────────────────────────
BIG_GAP = re.compile(r"(\.{3,}|…+|……|\[\. +\])")
SMALL_GAP = re.compile(r"(xx+|\[x\]|\bx\b(?!\w))", re.I)
SUBSCRIPT = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
SPECIAL = str.maketrans("ḫḪ", "hH")


def preprocess_src(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = BIG_GAP.sub("<gap>", text)
    text = SMALL_GAP.sub("<gap>", text)
    text = text.translate(SPECIAL)
    text = text.translate(SUBSCRIPT)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def postprocess_pred(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def chunked(items: List[str], n: int):
    for i in range(0, len(items), n):
        yield items[i : i + n]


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


# ──────────────────────────────────────────────
# Rule-based classifier (same logic as build_train_add_cls.py)
# ──────────────────────────────────────────────
CONTENT_MARKERS = {
    "um-ma",
    "a-na",
    "qí-bi",
    "qí-bi₄",
    "qi-bi",
    "qi-bi4",
    "i-šu",
    "i-shu",
    "i-ṣé-er",
    "i-se-er",
    "i-ša-qal",
    "il₅-qé",
    "il5-qé",
    "il-qé",
    "il₅-qe",
    "il5-qe",
    "il-qe",
    "IGI",
    "ITU",
    "li-mu-um",
    "i-na",
    "di-nam",
    "dí-nam",
}

UNIT_MARKERS = {
    "GÍN",
    "GIN",
    "ma-na",
    "AN.NA",
    "KÙ.BABBAR",
    "KÙ.GI",
    "URUDU",
    "SÌLA",
    "ŠE",
    "TÚG",
    "ANŠE",
    "GUR",
    "ŠU.NÍGIN",
}


def _tokens(s: str) -> List[str]:
    return s.split()


def _is_number(tok: str) -> bool:
    return bool(re.match(r"^\d", tok))


def _strip_seal_prefix(tr: str) -> Tuple[str, bool]:
    w = _tokens(tr)
    if not w:
        return tr, False
    if w[0] not in ("KIŠIB", "KISIB"):
        return tr, False
    idx = None
    for i, tok in enumerate(w):
        if tok in CONTENT_MARKERS or tok in UNIT_MARKERS or _is_number(tok):
            idx = i
            break
    if idx is None:
        return "", True
    if idx == 0:
        for i, tok in enumerate(w[1:], start=1):
            if tok in CONTENT_MARKERS or tok in UNIT_MARKERS or _is_number(tok):
                idx = i
                break
    if idx is None:
        return "", True
    return " ".join(w[idx:]), True


def _rule_legal(tr: str) -> bool:
    t = tr.lower()
    return ("di-nam" in t or "dí-nam" in t) and (
        "i-dí-in" in t or "i-di-in" in t or "i-din" in t
    )


def _rule_admin(tr: str) -> bool:
    t = tr.lower()
    return t.startswith("um-ma kà-ru-um") or t.startswith("um-ma ka-ru-um")


def _rule_letter(tr: str) -> bool:
    t = tr.lower()
    if _rule_admin(tr):
        return False
    if t.startswith("um-ma"):
        return True
    if t.startswith("a-na") and (
        "qí-bi" in t[:120] or "qi-bi" in t[:120] or "qí-bi₄" in t[:120] or "qí-bi4" in t[:120]
    ):
        return True
    return False


def _rule_debt(tr: str) -> bool:
    w = _tokens(tr)
    early = False
    for tok in w[:30]:
        if tok in ("i-šu", "i-shu", "i-ṣé-er", "i-se-er", "i-ša-qal"):
            early = True
            break
    if not early:
        return False
    for tok in w[:40]:
        if tok in UNIT_MARKERS:
            return True
    return False


def _rule_account(tr: str) -> bool:
    t = tr.lower()
    w = _tokens(tr)
    if "il₅-q" in t or "il5-q" in t or "il-q" in t:
        return True
    terms = [
        "ṭup-pu-um",
        "tup-pu-um",
        "na-áš-pé-ra-tum",
        "na-áš-pè-er-tum",
        "na-áš-pe-ra-tum",
        "na-áš-pe-er-tum",
        "na-áš-pè-er-tum",
    ]
    if sum(t.count(term) for term in terms) >= 2:
        return True
    if "ŠU.NÍGIN" in tr or "šu.nígin" in t:
        return True
    unit_count = 0
    num_count = 0
    for tok in w[:60]:
        if tok in UNIT_MARKERS:
            unit_count += 1
        if _is_number(tok):
            num_count += 1
    if unit_count >= 4 and num_count >= 3:
        return True
    if w and _is_number(w[0]) and any(tok in UNIT_MARKERS for tok in w[:20]):
        return True
    return False


def classify(tr: str) -> str:
    stripped, had = _strip_seal_prefix(tr)
    s = stripped if had else tr
    s = s.strip()
    if not s:
        return "seal"
    if _rule_legal(s):
        return "legal/judgement"
    if _rule_admin(s):
        return "administrative regulation"
    if _rule_letter(s):
        return "letter"
    if _rule_debt(s):
        return "debt/loan"
    if _rule_account(s):
        return "account/list/receipt"
    if tr.strip().startswith("KIŠIB") or tr.strip().startswith("KISIB"):
        return "seal"
    return "other"


# ──────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────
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
    for batch in tqdm(list(chunked(texts, batch_size)), desc=f"Generating ({Path(model_path).name})"):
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
    # free GPU memory
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return preds


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_path = Path(TEST_PATH)
    if not test_path.exists():
        candidates = list(Path("/kaggle/input").rglob("test.csv"))
        if candidates:
            test_path = candidates[0]
        else:
            raise FileNotFoundError(f"TEST_PATH not found: {TEST_PATH}")

    test_df = pd.read_csv(test_path)
    raw_texts = test_df["transliteration"].tolist()

    # classify on raw transliteration
    classes = [classify(t) for t in raw_texts]

    # preprocess for translation
    inputs = [
        "translate Akkadian to English: " + preprocess_src(t)
        for t in raw_texts
    ]

    # route indices
    idx_account = [i for i, c in enumerate(classes) if c == "account/list/receipt"]
    idx_seal = [i for i, c in enumerate(classes) if c == "seal"]
    idx_base = [i for i, c in enumerate(classes) if c not in ("account/list/receipt", "seal")]

    # routing stats (debug)
    class_counts = Counter(classes)
    print("Routing counts:")
    print("  account/list/receipt:", len(idx_account))
    print("  seal:", len(idx_seal))
    print("  base:", len(idx_base))
    print("  class distribution (top 8):")
    for cls, cnt in class_counts.most_common(8):
        print(f"    {cls}: {cnt}")

    preds = [""] * len(inputs)

    if idx_account:
        texts = [inputs[i] for i in idx_account]
        out = infer(LORA_ACCOUNT, texts, BATCH_SIZE, MAX_INPUT_LENGTH, MAX_NEW_TOKENS, NUM_BEAMS, LENGTH_PENALTY, device)
        for i, p in zip(idx_account, out):
            preds[i] = p

    if idx_seal:
        texts = [inputs[i] for i in idx_seal]
        out = infer(LORA_SEAL, texts, BATCH_SIZE, MAX_INPUT_LENGTH, MAX_NEW_TOKENS, NUM_BEAMS, LENGTH_PENALTY, device)
        for i, p in zip(idx_seal, out):
            preds[i] = p

    if idx_base:
        texts = [inputs[i] for i in idx_base]
        out = infer(BASE_MODEL, texts, BATCH_SIZE, MAX_INPUT_LENGTH, MAX_NEW_TOKENS, NUM_BEAMS, LENGTH_PENALTY, device)
        for i, p in zip(idx_base, out):
            preds[i] = p

    out_df = pd.DataFrame({"id": test_df["id"].tolist(), "translation": preds})
    out_path = Path(OUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    print(out_df.head(3).to_csv(index=False))


if __name__ == "__main__":
    main()
