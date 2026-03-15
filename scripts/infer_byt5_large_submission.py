#!/usr/bin/env python3
"""
ByT5-large inference script for Kaggle submission.

Local defaults (can be overridden by CLI args / env):
  - model_path: results/byt5_large_full_15ep/byt5-large/checkpoint-2490
    - or env: BYT5_MODEL_PATH
    - or Kaggle path if exists:
      /kaggle/input/models/suzukitaichi/byt5-large-full-15ep/pytorch/default/1/byt5_large_full_15ep/byt5-large
    - if a directory with checkpoint-* is given, the latest checkpoint is auto-selected
  - tokenizer_path: optional env BYT5_TOKENIZER_PATH (if tokenizer files are missing in the checkpoint)
    - for ByT5, tokenizer_config.json alone is sufficient
  - simple_tokenizer: use built-in byte-level tokenizer (useful if Kaggle env has incompatible transformers)
  - test_data_path: data/test.csv
  - output_path: results/byt5_large_full_15ep/submission.csv
  - train_data_path: data/train.csv (used for --smoke_train)

Kaggle usage example:
  python script/infer_byt5_large_submission.py \\
    --model_path /kaggle/input/your-model/checkpoint-2490 \\
    --test_data_path /kaggle/input/deep-past-initiative-machine-translation/test.csv \\
    --output_path /kaggle/working/submission.csv
"""

import argparse
import os
import re
from pathlib import Path
from typing import List, Optional

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, ByT5Tokenizer
from tqdm.auto import tqdm


# ──────────────────────────────────────────────
# Preprocess (same as training)
# ──────────────────────────────────────────────
BIG_GAP = re.compile(r'(\.{3,}|…+|……|\[\.+\])')
SMALL_GAP = re.compile(r'(xx+|\[x\]|\bx\b(?!\w))', re.I)
SUBSCRIPT = str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789')
SPECIAL   = str.maketrans('ḫḪ', 'hH')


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


def chunked(iterable: List[str], n: int):
    for i in range(0, len(iterable), n):
        yield iterable[i:i + n]


def _select_checkpoint(path: Path) -> Path:
    if (path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists():
        return path
    ckpts = [p for p in path.glob("checkpoint-*") if p.is_dir()]
    if not ckpts:
        return path
    def _step(p: Path) -> int:
        try:
            return int(p.name.split("-")[-1])
        except Exception:
            return -1
    return sorted(ckpts, key=_step)[-1]


def _resolve_tokenizer_path(model_path: Path, root_path: Path, override: Optional[str] = None) -> str:
    def _tokenizer_class(p: Path) -> str:
        cfg = p / "tokenizer_config.json"
        if not cfg.exists():
            return ""
        try:
            import json
            data = json.loads(cfg.read_text(encoding="utf-8"))
            return str(data.get("tokenizer_class", ""))
        except Exception:
            return ""

    # Optional CLI/env override (highest priority)
    if override:
        p = Path(override)
        return str(p.parent) if p.is_file() else override
    env = os.getenv("BYT5_TOKENIZER_PATH", "").strip()
    if env:
        p = Path(env)
        return str(p.parent) if p.is_file() else env

    # If tokenizer_config exists, prefer it. ByT5Tokenizer doesn't require vocab files.
    if (model_path / "tokenizer_config.json").exists():
        cls = _tokenizer_class(model_path)
        if cls == "ByT5Tokenizer":
            return str(model_path)
        # For other tokenizers, ensure vocab file exists
        if (model_path / "spiece.model").exists() or (model_path / "tokenizer.json").exists():
            return str(model_path)

    # If root has tokenizer files, use it
    if (root_path / "tokenizer_config.json").exists():
        cls = _tokenizer_class(root_path)
        if cls == "ByT5Tokenizer":
            return str(root_path)
        if (root_path / "spiece.model").exists() or (root_path / "tokenizer.json").exists():
            return str(root_path)

    # Fallback to base model (requires internet)
    return "google/byt5-large"


def _load_tokenizer(tokenizer_path: str) -> AutoTokenizer:
    # Workaround for older transformers that choke on list-type extra_special_tokens
    kwargs = {}
    cfg_path = Path(tokenizer_path) / "tokenizer_config.json"
    cfg_class = ""
    if cfg_path.exists():
        try:
            import json
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_class = str(data.get("tokenizer_class", ""))
            if cfg_class == "ByT5Tokenizer":
                # Force consistent ByT5 settings across transformers versions
                extra_ids = data.get("extra_ids", 125)
                if not isinstance(extra_ids, int) or extra_ids <= 0:
                    extra_ids = 125
                kwargs["extra_ids"] = extra_ids
                kwargs["additional_special_tokens"] = None
                kwargs["extra_special_tokens"] = {}
        except Exception:
            pass
    # If this is ByT5, instantiate directly to avoid config incompatibilities
    if cfg_class == "ByT5Tokenizer":
        return ByT5Tokenizer(extra_ids=125, additional_special_tokens=None)
    try:
        tok = AutoTokenizer.from_pretrained(tokenizer_path, **kwargs)
        # If wrong tokenizer gets picked, force ByT5Tokenizer
        if tok.__class__.__name__ != "ByT5Tokenizer":
            tok = ByT5Tokenizer.from_pretrained(tokenizer_path, extra_ids=125, additional_special_tokens=None, extra_special_tokens={})
        return tok
    except AttributeError as e:
        if "list" in str(e) and "keys" in str(e):
            return ByT5Tokenizer.from_pretrained(tokenizer_path, extra_ids=125, additional_special_tokens=None, extra_special_tokens={})
        raise


class _SimpleByT5Tokenizer:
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
    tokenizer_path_override: Optional[str] = None,
    simple_tokenizer: bool = False,
) -> List[str]:
    model_root = Path(model_path)
    resolved_model_path = _select_checkpoint(model_root)
    if simple_tokenizer:
        tokenizer_path = "<simple_byte_tokenizer>"
        print(f"[INFO] resolved_model_path: {resolved_model_path}")
        print(f"[INFO] tokenizer_path: {tokenizer_path}")
        tokenizer = _SimpleByT5Tokenizer()
    else:
        tokenizer_path = _resolve_tokenizer_path(resolved_model_path, model_root, tokenizer_path_override)
        print(f"[INFO] resolved_model_path: {resolved_model_path}")
        print(f"[INFO] tokenizer_path: {tokenizer_path}")
        tokenizer = _load_tokenizer(tokenizer_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(str(resolved_model_path)).to(device)
    model.eval()
    if model.config.pad_token_id is None:
        model.config.pad_token_id = 0
    if model.config.eos_token_id is None:
        model.config.eos_token_id = 1

    use_bf16 = device.type == "cuda" and getattr(torch.cuda, "is_bf16_supported", lambda: False)()

    preds: List[str] = []
    for batch in tqdm(list(chunked(texts, batch_size)), desc="Generating"):
        if simple_tokenizer:
            enc = tokenizer.batch_encode(batch, max_length=max_input_length)
        else:
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_length,
            )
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
                    )
            else:
                out = model.generate(
                    **enc,
                    num_beams=num_beams,
                    max_new_tokens=max_new_tokens,
                    length_penalty=length_penalty,
                    early_stopping=True,
                )
        if simple_tokenizer:
            batch_preds = tokenizer.batch_decode(out.detach().cpu().tolist())
        else:
            batch_preds = tokenizer.batch_decode(out, skip_special_tokens=True)
        preds.extend([postprocess_pred(p) for p in batch_preds])
    return preds


def main():
    def _default_model_path() -> str:
        kaggle_path = "/kaggle/input/models/suzukitaichi/byt5-large-full-15ep/pytorch/default/1/byt5_large_full_15ep/byt5-large"
        local_path = "results/byt5_large_full_15ep/byt5-large/checkpoint-2490"
        env = os.getenv("BYT5_MODEL_PATH", "").strip()
        if env:
            return env
        if Path(kaggle_path).exists():
            return kaggle_path
        return local_path

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=_default_model_path())
    parser.add_argument("--test_data_path", default="data/test.csv")
    parser.add_argument("--output_path", default="results/byt5_large_full_15ep/submission.csv")
    parser.add_argument(
        "--train_data_path",
        default="/kaggle/input/deep-past-initiative-machine-translation/train.csv"
        if Path("/kaggle/input/deep-past-initiative-machine-translation/train.csv").exists()
        else "data/train.csv",
        help="used for --smoke_train",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_input_length", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--length_penalty", type=float, default=1.0)
    parser.add_argument("--tokenizer_path", default=None, help="override tokenizer path")
    parser.add_argument(
        "--simple_tokenizer",
        action="store_true",
        help="use built-in byte-level tokenizer (ignores tokenizer files)",
    )
    parser.add_argument("--limit", type=int, default=None, help="limit samples for quick test")
    parser.add_argument("--smoke_train", action="store_true", help="run smoke test on train.csv and print samples")
    # Kaggle/Colab notebooks pass extra args (e.g., -f kernel.json). Ignore them.
    parsed = parser.parse_known_args()
    args = parsed[0] if isinstance(parsed, tuple) else parsed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.smoke_train:
        train_df = pd.read_csv(args.train_data_path).head(3)
        srcs = [
            "translate Akkadian to English: " + preprocess_src(t)
            for t in train_df["transliteration"].tolist()
        ]
        preds = infer(
            args.model_path, srcs, args.batch_size, args.max_input_length,
            args.max_new_tokens, args.num_beams, args.length_penalty, device,
            tokenizer_path_override=args.tokenizer_path,
            simple_tokenizer=args.simple_tokenizer,
        )
        for s, p, r in zip(srcs, preds, train_df["translation"].tolist()):
            print("SRC :", s[:120])
            print("PRED:", p[:120])
            print("REF :", str(r)[:120])
            print()
        return

    test_df = pd.read_csv(args.test_data_path)
    if args.limit is not None:
        test_df = test_df.head(args.limit)

    inputs = [
        "translate Akkadian to English: " + preprocess_src(t)
        for t in test_df["transliteration"].tolist()
    ]

    preds = infer(
        args.model_path, inputs, args.batch_size, args.max_input_length,
        args.max_new_tokens, args.num_beams, args.length_penalty, device,
        tokenizer_path_override=args.tokenizer_path,
        simple_tokenizer=args.simple_tokenizer,
    )

    out_df = pd.DataFrame({"id": test_df["id"].tolist(), "translation": preds})
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
