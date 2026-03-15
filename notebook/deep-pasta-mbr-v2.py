# Import standard libraries
import os

# Set environment variables before importing PyTorch
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"
os.environ["TORCH_CUDNN_V8_API_ENABLED"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "true"

# ---------------------------
# 2) Imports & Setup
# ---------------------------

# Import standard libraries
import re
import json
import random
import logging
import warnings
from pathlib import Path
from dataclasses import dataclass
from contextlib import nullcontext  # (NEW) for clean autocast fallback
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple, Union

# Import third-party libraries
import pandas as pd
import numpy as np

# Import PyTorch
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

# Import Transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Import progress bar
from tqdm.auto import tqdm

# (NEW) sacrebleu for MBR scoring
import sacrebleu

# Suppress warnings
warnings.filterwarnings("ignore")


# ---------------------------
# (NEW) BF16-only AMP helpers
# ---------------------------

def _cuda_bf16_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    except Exception:
        return False


def _bf16_autocast_ctx(device: torch.device, enabled: bool):
    """
    BF16-only autocast.
    - If enabled and bf16 supported: autocast(bfloat16)
    - Otherwise: nullcontext (FP32)
    """
    if enabled and device.type == "cuda" and _cuda_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


# ---------------------------
# 3) Configuration
# ---------------------------

@dataclass
class UltraConfig:
    # ============ PATHS ============
    test_data_path: str = "/kaggle/input/deep-past-initiative-machine-translation/test.csv"
    model_path: str = "/kaggle/input/models/mattiaangeli/byt5-akkadian-mbr-v2/pytorch/default/1"
    output_dir: str = "/kaggle/working/"

    # ============ PROCESSING ============
    max_length: int = 384
    batch_size: int = 4
    num_workers: int = 4

    # ============ GENERATION ============
    num_beams: int = 8
    max_new_tokens: int = 256
    length_penalty: float = 1.3
    early_stopping: bool = True
    no_repeat_ngram_size: int = 0

    # (NEW) MBR knobs
    use_mbr: bool = True
    mbr_num_beam_cands: int = 4
    mbr_num_sample_cands: int = 2
    mbr_top_p: float = 0.9
    mbr_temperature: float = 0.7
    mbr_pool_cap: int = 32

    # ============ OPTIMIZATIONS ============
    # NOTE:  If bf16 unsupported, it silently falls back to fp32.
    use_mixed_precision: bool = True
    use_better_transformer: bool = True
    use_bucket_batching: bool = True
    use_vectorized_postproc: bool = True
    use_adaptive_beams: bool = True
    use_auto_batch_size: bool = False

    # ============ OTHER ============
    aggressive_postprocessing: bool = True
    checkpoint_freq: int = 100
    num_buckets: int = 4

    def __post_init__(self):
        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create output directory
        Path(self.output_dir).mkdir(exist_ok=True, parents=True)

        # Disable CUDA-dependent optimizations if no GPU
        if not torch.cuda.is_available():
            self.use_mixed_precision = False
            self.use_better_transformer = False

        # (NEW) derived flag: bf16-only AMP will be used iff supported
        self.use_bf16_amp = bool(self.use_mixed_precision and self.device.type == "cuda" and _cuda_bf16_supported())


# ---------------------------
# 4) Logging Setup
# ---------------------------

def setup_logging(output_dir: str) -> logging.Logger:
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True, parents=True)

    # Define log file path
    log_file = Path(output_dir) / "inference_ultra.log"

    # Remove existing handlers
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file),
        ],
    )

    # Return logger
    return logging.getLogger(__name__)

_ALLOWED_FRACS = [
    (1.0 / 6.0, "0.16666"),
    (1.0 / 4.0, "0.25"),
    (1.0 / 3.0, "0.33333"),
    (1.0 / 2.0, "0.5"),
    (2.0 / 3.0, "0.66666"),
    (3.0 / 4.0, "0.75"),
    (5.0 / 6.0, "0.83333"),
]
_FRAC_TOL = 2e-3
_FLOAT_ARTIFACT_RE = re.compile(r"(?<![\w/])(\d+\.\d{6,})(?![\w/])")
_PN_RE = re.compile(r"\bPN\b")
_QUOTES_RE = re.compile(r'[“”"‘’]')
_SOFT_GRAM_PARENS_RE = re.compile(
    r"\(\s*(?:fem|plur|pl|sing|singular|plural|\?|\!)"
    r"(?:\.\s*(?:plur|plural|sing|singular))?"
    r"\.?\s*[^)]*\)",
    re.I,
)

def ascii_to_diacritics(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    s = s.replace("sz", "š").replace("SZ", "Š")
    s = s.replace("s,", "ṣ").replace("S,", "Ṣ")
    s = s.replace("t,", "ṭ").replace("T,", "Ṭ")
    s = _V2.sub(lambda m: m.group(1).translate(_ACUTE), s)
    s = _V3.sub(lambda m: m.group(1).translate(_GRAVE), s)
    return s

def _canon_decimal_str(x: float) -> str:
    ip = int(math.floor(x + 1e-12))
    frac = x - ip
    best = None
    for v, dec in _ALLOWED_FRACS:
        d = abs(frac - v)
        if best is None or d < best[0]:
            best = (d, dec)
    if best and best[0] <= _FRAC_TOL:
        dec = best[1]
        if ip == 0:
            return dec
        return f"{ip}{dec[1:]}" if dec.startswith("0.") else f"{ip}+{dec}"
    return f"{x:.5f}".rstrip("0").rstrip(".")

def normalize_float_artifacts(text: str) -> str:
    s = "" if text is None else str(text)
    def repl(m):
        raw = m.group(1)
        try:
            return _canon_decimal_str(float(raw))
        except Exception:
            return raw
    return _FLOAT_ARTIFACT_RE.sub(repl, s)


# ============================================================
# Gaps (Mind the Gaps) — canonicalize to "<gap>"
# ============================================================
_TAG_GAP_RE      = re.compile(r"<\s*gap\s*>", re.I)
_TAG_BIGGAP_RE   = re.compile(r"<\s*big[\s_\-]*gap\s*>", re.I)
_BARE_BIGGAP_RE  = re.compile(r"\bbig[\s_\-]*gap\b", re.I)

_ELLIPSIS_RE     = re.compile(r"(?:\.{3,}|…+|……|\[\.+\])")
_BRACKET_X_RE    = re.compile(r"(\[\s*x\s*\]|\(\s*x\s*\))", re.I)
_XTOKEN_RUN_RE   = re.compile(r"\bx(?:\s+x)+\b", re.I)
_XRUN_RE         = re.compile(r"(?<!\w)x{2,}(?!\w)", re.I)
_XTOK_RE         = re.compile(r"(?<!\w)x(?!\w)", re.I)

_WS_RE           = re.compile(r"\s+")

def normalize_gaps(text: str) -> str:
    if text is None:
        return ""
    t = str(text)

    t = _TAG_BIGGAP_RE.sub("<gap>", t)
    t = _TAG_GAP_RE.sub("<gap>", t)
    t = _BARE_BIGGAP_RE.sub("<gap>", t)

    t = _XTOKEN_RUN_RE.sub("<gap>", t)
    t = _ELLIPSIS_RE.sub("<gap>", t)
    t = _BRACKET_X_RE.sub("<gap>", t)
    t = _XRUN_RE.sub("<gap>", t)
    t = _XTOK_RE.sub("<gap>", t)
    return t

def collapse_gap_runs_tokens(tokens: List[str], mode: str) -> List[str]:
    mode = (mode or "none").lower().strip()
    if mode in ("none", ""):
        return tokens
    if mode in ("big_only", "any2big"):
        mode = "single"

    out = []
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i] == "<gap>":
            j = i
            while j < n and tokens[j] == "<gap>":
                j += 1
            out.append("<gap>")
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return out

def space_gap_token(s: str) -> str:
    """
    Space-separate <gap> unless hyphen-attached.
    Keeps <gap>-A-šùr intact.
    """
    if s is None:
        return ""
    t = str(s)
    t = re.sub(r"(?<![\s\-])<gap>", " <gap>", t)
    t = re.sub(r"<gap>(?![\s\-])", "<gap> ", t)
    return t


# ============================================================
# ASCII/Oracc/ATF -> host diacritics (minimal + safe)
# ============================================================
_V2 = re.compile(r"([aAeEiIuU])(?:2|₂)")
_V3 = re.compile(r"([aAeEiIuU])(?:3|₃)")
_ACUTE = str.maketrans({"a":"á","e":"é","i":"í","u":"ú","A":"Á","E":"É","I":"Í","U":"Ú"})
_GRAVE = str.maketrans({"a":"à","e":"è","i":"ì","u":"ù","A":"À","E":"È","I":"Ì","U":"Ù"})

TRANSLIT_SPECIAL_CHAR_MAP = {
    "ḫ": "h", "Ḫ": "H",
    "ʾ": "",
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "—": "-", "–": "-",
}
TRANSLIT_SPECIAL_SEQ_MAP = {"mₓ": "m", "zₓ": "z"}
_SUB_X = "ₓ"
_CHAR_TRANS = str.maketrans(TRANSLIT_SPECIAL_CHAR_MAP)

_DET_PARENS_RE = re.compile(r"\(([A-Za-z0-9]{1,4})\)")

_PN_RE = re.compile(r"\bPN\b")

class OptimizedPreprocessor:
    def __init__(self):
        self._char_trans = _CHAR_TRANS

    def preprocess_input_text(self, text: str) -> str:
        if text is None or (isinstance(text, float) and pd.isna(text)):
            return ""
        s = str(text)
        s = ascii_to_diacritics(s)
        s = _DET_PARENS_RE.sub(r"{\1}", s)
        s = normalize_gaps(s)

        for k, v in TRANSLIT_SPECIAL_SEQ_MAP.items():
            s = s.replace(k, v)

        s = s.translate(self._char_trans).replace(_SUB_X, "")
        s = normalize_float_artifacts(s)
        s = _WS_RE.sub(" ", s).strip()
        return s

    def preprocess_batch(self, texts: List[str]) -> List[str]:
        ser = pd.Series(texts).fillna("").astype(str)
        ser = ser.apply(ascii_to_diacritics)
        ser = ser.str.replace(_DET_PARENS_RE, r"{\1}", regex=True)
        ser = ser.apply(normalize_gaps)
        for k, v in TRANSLIT_SPECIAL_SEQ_MAP.items():
            ser = ser.str.replace(k, v, regex=False)
        ser = ser.str.translate(self._char_trans)
        ser = ser.str.replace(_SUB_X, "", regex=False)
        ser = ser.str.replace(_FLOAT_ARTIFACT_RE, lambda m: _canon_decimal_str(float(m.group(1))), regex=True)
        ser = ser.str.replace(_WS_RE, " ", regex=True).str.strip()
        return ser.tolist()

class VectorizedPostprocessor:
    def __init__(
        self,
        aggressive: bool = True,
        infer_defaults: bool = True,
        gap_collapse: Optional[str] = None,
        empty_fallback: str = "",
        fix_repeats: bool = True,  # keep if you want; can hurt sometimes
    ):
        self.aggressive = bool(aggressive)
        self.infer_defaults = bool(infer_defaults)
        self.fix_repeats = bool(fix_repeats)

        if gap_collapse is None:
            self.gap_collapse = "single" if self.infer_defaults else "none"
        else:
            self.gap_collapse = str(gap_collapse).lower().strip()

        self.empty_fallback = "" if empty_fallback is None else str(empty_fallback)

        self._pn_re = _PN_RE

        # soft tag-parens removal
        self._soft_gram_parens_re = _SOFT_GRAM_PARENS_RE

        # remove quotes (but keep apostrophe ')
        self._quotes_re = _QUOTES_RE

        # KEEP '/' because train.csv/test labels can still contain "5 / 12"
        # Also keep unicode fractions (½ etc.) — do NOT normalize them away.
        self.forbidden_chars = "()“”‘’—–<>⌈⌋⌊+ʾ"  # removed '/' and removed ASCII quotes because handled separately
        self.forbidden_trans = str.maketrans("", "", self.forbidden_chars)

        self.patterns = {
            "gap_legacy": re.compile(r"(\[x\]|\(x\)|\bx\b)", re.I),
            "big_gap_legacy": re.compile(r"(\.{3,}|…|\[\.+\])"),
            "repeated_words": re.compile(r"\b(\w+)(?:\s+\1\b)+"),
            "whitespace": _WS_RE,
            "punct_space": re.compile(r"\s+([.,:;])"),
            "repeated_punct": re.compile(r"([.,:;])\1+"),
        }

        # month roman -> integer (harmless)
        self._month_roman_re = re.compile(r"\bMonth\s+(XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)\b", re.IGNORECASE)
        self._roman2int = {
            "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6,
            "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12,
        }

    def _month_repl(self, m):
        r = m.group(1).upper()
        return f"Month {self._roman2int.get(r, r)}"

    def _collapse_gaps_str(self, t: str) -> str:
        toks = collapse_gap_runs_tokens(str(t).split(), self.gap_collapse)
        return " ".join(toks)

    def postprocess_batch(self, translations: List[str]) -> List[str]:
        s = pd.Series(translations)

        valid_mask = s.apply(lambda x: isinstance(x, str) and (len(x.strip()) > 0))
        if not bool(valid_mask.all()):
            s.loc[~valid_mask] = self.empty_fallback

        # 0) gaps + PN
        s = s.apply(normalize_gaps)
        s = s.str.replace(self._pn_re, "<gap>", regex=True)

        # 1) whitespace + trim
        s = s.str.replace(self.patterns["whitespace"], " ", regex=True).str.strip()

        if self.aggressive:
            # legacy gap safety
            s = s.str.replace(self.patterns["gap_legacy"], "<gap>", regex=True)
            s = s.str.replace(self.patterns["big_gap_legacy"], "<gap>", regex=True)

            # remove ONLY grammatical-tag parentheses (soft)
            s = s.str.replace(self._soft_gram_parens_re, " ", regex=True)

            # remove quotes (curly + ASCII), keep apostrophe '
            s = s.str.replace(self._quotes_re, "", regex=True)

            # collapse gap runs if desired
            if self.gap_collapse not in ("none", ""):
                s = s.apply(self._collapse_gaps_str)

            # protect <gap>
            s = s.str.replace("<gap>", "\x00GAP\x00", regex=False)

            # delete truly unwanted chars (NOT '/')
            s = s.str.translate(self.forbidden_trans)

            # restore gap with spaces (translations should have spaces around <gap>)
            s = s.str.replace("\x00GAP\x00", " <gap> ", regex=False)

            # squash float artifacts only (safe)
            s = s.str.replace(_FLOAT_ARTIFACT_RE, lambda m: _canon_decimal_str(float(m.group(1))), regex=True)

            # month roman -> int
            s = s.str.replace(self._month_roman_re, self._month_repl, regex=True)

            # optional repeat fixing (can sometimes hurt; keep configurable)
            if self.fix_repeats:
                s = s.str.replace(self.patterns["repeated_words"], r"\1", regex=True)
                for n in range(4, 1, -1):
                    pattern = r"\b((?:\w+\s+){" + str(n - 1) + r"}\w+)(?:\s+\1\b)+"
                    s = s.str.replace(pattern, r"\1", regex=True)

            s = s.str.replace(self.patterns["punct_space"], r"\1", regex=True)
            s = s.str.replace(self.patterns["repeated_punct"], r"\1", regex=True)

            s = s.str.replace(self.patterns["whitespace"], " ", regex=True).str.strip()

        if self.empty_fallback:
            s = s.replace("", self.empty_fallback)

        return s.tolist()


# ---------------------------
# 7) Bucket Batch Sampler
# ---------------------------

class BucketBatchSampler(Sampler):
    # Initialize sampler
    def __init__(self, dataset: Dataset, batch_size: int, num_buckets: int, logger: logging.Logger, shuffle: bool = False):
        # Store settings
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.logger = logger

        # Compute lengths for bucketing
        lengths = [len(text.split()) for _, text in dataset]

        # Sort indices by length
        sorted_indices = sorted(range(len(lengths)), key=lambda i: lengths[i])

        # Create buckets
        bucket_size = max(1, len(sorted_indices) // max(1, num_buckets))
        self.buckets = []

        for i in range(num_buckets):
            start = i * bucket_size
            end = None if i == num_buckets - 1 else (i + 1) * bucket_size
            self.buckets.append(sorted_indices[start:end])

        # Log bucket details
        self.logger.info(f"Created {num_buckets} buckets:")
        for i, bucket in enumerate(self.buckets):
            bucket_lengths = [lengths[idx] for idx in bucket] if len(bucket) > 0 else [0]
            self.logger.info(
                f"  Bucket {i}: {len(bucket)} samples, length range [{min(bucket_lengths)}, {max(bucket_lengths)}]"
            )

    # Yield batches
    def __iter__(self):
        for bucket in self.buckets:
            if self.shuffle:
                random.shuffle(bucket)

            for i in range(0, len(bucket), self.batch_size):
                yield bucket[i : i + self.batch_size]

    # Return number of batches
    def __len__(self):
        total = 0
        for bucket in self.buckets:
            total += (len(bucket) + self.batch_size - 1) // self.batch_size
        return total


# ---------------------------
# 8) Dataset
# ---------------------------

class AkkadianDataset(Dataset):
    # Initialize dataset
    def __init__(self, dataframe: pd.DataFrame, preprocessor: OptimizedPreprocessor, logger: logging.Logger):
        # Store ids
        self.sample_ids = dataframe["id"].tolist()

        # Preprocess in batch
        raw_texts = dataframe["transliteration"].tolist()
        preprocessed = preprocessor.preprocess_batch(raw_texts)

        # Add task prefix
        self.input_texts = ["translate Akkadian to English: " + text for text in preprocessed]

        # Log dataset info
        logger.info(f"Dataset created with {len(self.sample_ids)} samples")

    # Return size
    def __len__(self):
        return len(self.sample_ids)

    # Return item
    def __getitem__(self, index: int):
        return self.sample_ids[index], self.input_texts[index]


# ---------------------------
# 9) Ultra-Optimized Inference Engine
# ---------------------------

class UltraInferenceEngine:
    # Initialize engine
    def __init__(self, config: UltraConfig, logger: logging.Logger):
        # Store config and logger
        self.config = config
        self.logger = logger

        # Create helpers
        self.preprocessor = OptimizedPreprocessor()
        self.postprocessor = VectorizedPostprocessor(aggressive=config.aggressive_postprocessing)

        # (NEW) MBR metrics (sentence-level)
        # We use chrF++ only for MBR similarity (fast-ish, stable); BLEU not needed for selection.
        self._CHRFPP_SENT = sacrebleu.metrics.CHRF(word_order=2)

        # Initialize results
        self.results = []

        # Load model and tokenizer
        self._load_model()

        # (NEW) log BF16 mode clearly
        if self.config.device.type == "cuda":
            self.logger.info(f"BF16 supported: {_cuda_bf16_supported()}")
            self.logger.info(f"BF16 autocast enabled: {self.config.use_bf16_amp}")

    # Load and optimize model
    def _load_model(self):
        # Log model load
        self.logger.info(f"Loading model from {self.config.model_path}")

        # Load model
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_path)
        self.model = self.model.to(self.config.device)
        self.model = self.model.eval()

        # Optional (safe) matmul precision hint
        if self.config.device.type == "cuda":
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_path)

        # Log parameter count
        num_params = sum(p.numel() for p in self.model.parameters())
        self.logger.info(f"Model loaded: {num_params:,} parameters")

        # Apply BetterTransformer if enabled
        if self.config.use_better_transformer and torch.cuda.is_available():
            try:
                # Import optimum lazily
                from optimum.bettertransformer import BetterTransformer

                # Apply transformation
                self.logger.info("Applying BetterTransformer...")
                self.model = BetterTransformer.transform(self.model)
                self.logger.info("✅ BetterTransformer applied (20-50% speedup)")
            except ImportError:
                self.logger.warning("⚠️  'optimum' not installed, skipping BetterTransformer")
                self.logger.warning("   Install with: !pip install optimum")
            except Exception as exc:
                self.logger.warning(f"⚠️  BetterTransformer failed: {exc}")

    # Collate function for DataLoader
    def _collate_fn(self, batch_samples):
        # Extract ids and texts
        batch_ids = [s[0] for s in batch_samples]
        batch_texts = [s[1] for s in batch_samples]

        # Tokenize
        tokenized = self.tokenizer(
            batch_texts,
            max_length=self.config.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        return batch_ids, tokenized

    # Adaptive beam selection
    def _get_adaptive_beam_size(self, attention_mask: torch.Tensor) -> int:
        # Return fixed beams if disabled
        if not self.config.use_adaptive_beams:
            return self.config.num_beams

        # Compute lengths
        lengths = attention_mask.sum(dim=1)

        # Choose beams based on length
        short_beams = max(4, self.config.num_beams // 2)
        beam_sizes = torch.where(
            lengths < 100,
            torch.tensor(short_beams, device=lengths.device),
            torch.tensor(self.config.num_beams, device=lengths.device),
        )

        # Use first element (batch-wise adaptive is possible, but keep simple/fast)
        return int(beam_sizes[0].item())

    # Save periodic checkpoints
    def _save_checkpoint(self):
        # Checkpoint only when frequency matches
        if len(self.results) > 0 and len(self.results) % self.config.checkpoint_freq == 0:
            checkpoint_path = Path(self.config.output_dir) / f"checkpoint_{len(self.results)}.csv"

            # Create DataFrame
            df = pd.DataFrame(self.results, columns=["id", "translation"])

            # Save
            df.to_csv(checkpoint_path, index=False)

            # Log
            self.logger.info(f"💾 Checkpoint: {len(self.results)} translations")

    # Optional: auto-tune batch size
    def find_optimal_batch_size(self, dataset: Dataset, start_bs: int = 32) -> int:
        # Log
        self.logger.info("🔍 Finding optimal batch size...")

        # Initialize binary search
        max_bs = start_bs
        min_bs = 1

        # Binary search loop
        while max_bs - min_bs > 1:
            # Choose midpoint
            test_bs = (max_bs + min_bs) // 2

            try:
                # Build test batch
                test_batch = [dataset[i] for i in range(min(test_bs, len(dataset)))]

                # Collate
                _, inputs = self._collate_fn(test_batch)

                # Run a tiny generation (BF16 only, else FP32)
                with torch.inference_mode():
                    ctx = _bf16_autocast_ctx(self.config.device, enabled=self.config.use_bf16_amp)
                    with ctx:
                        _ = self.model.generate(
                            input_ids=inputs.input_ids.to(self.config.device),
                            attention_mask=inputs.attention_mask.to(self.config.device),
                            num_beams=self.config.num_beams,
                            max_new_tokens=64,
                            use_cache=True,
                        )

                # Update min bound
                min_bs = test_bs
                self.logger.info(f"  ✅ Batch size {test_bs} works")

                # Cleanup
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except RuntimeError as exc:
                # Handle OOM
                if "out of memory" in str(exc).lower():
                    max_bs = test_bs
                    self.logger.info(f"  ❌ Batch size {test_bs} OOM")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    raise

        # Log result
        self.logger.info(f"🎯 Optimal batch size: {min_bs}")
        return min_bs

    @staticmethod
    def _dedup_keep_order(xs):
        seen = set()
        out = []
        for x in xs:
            x = str(x).strip()
            if x and x not in seen:
                out.append(x)
                seen.add(x)
        return out

    def _sim_chrfpp(self, a: str, b: str) -> float:
        a = (a or "").strip()
        b = (b or "").strip()
        if not a or not b:
            return 0.0
        # chrF++ sentence score
        return float(self._CHRFPP_SENT.sentence_score(a, [b]).score)

    def _mbr_pick(self, cands: List[str]) -> str:
        cands = self._dedup_keep_order(cands)
        if self.config.mbr_pool_cap is not None:
            cands = cands[: int(self.config.mbr_pool_cap)]

        n = len(cands)
        if n == 0:
            return ""
        if n == 1:
            return cands[0]

        # maximize average chrF++ similarity to others
        best_i, best_s = 0, -1e9
        for i in range(n):
            s = 0.0
            ai = cands[i]
            for j in range(n):
                if i == j:
                    continue
                s += self._sim_chrfpp(ai, cands[j])
            s /= max(1, n - 1)
            if s > best_s:
                best_s, best_i = s, i

        return cands[int(best_i)]

    def _generate_mbr_batch(self, input_ids, attention_mask, *, beam_size: int):
        """
        Returns: list[str] of length B (MBR-selected prediction per example)
        """
        gen_common = {
            "max_new_tokens": self.config.max_new_tokens,
            "repetition_penalty": 1.2,
            "use_cache": True,
        }

        B = int(input_ids.shape[0])

        # ----- beam candidates -----
        num_beam_cands = int(max(1, self.config.mbr_num_beam_cands))
        nb = int(max(1, beam_size))
        nb = int(max(nb, num_beam_cands))  # must be >= num_return_sequences

        beam_kwargs = dict(
            do_sample=False,
            num_beams=int(nb),
            num_return_sequences=int(num_beam_cands),
            length_penalty=float(self.config.length_penalty),
            early_stopping=bool(self.config.early_stopping),
        )

        beam_out = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **gen_common,
            **beam_kwargs,
        )
        beam_txt = self.tokenizer.batch_decode(beam_out, skip_special_tokens=True)

        pools = [[] for _ in range(B)]
        Rb = int(num_beam_cands)
        for i in range(B):
            pools[i].extend(beam_txt[i * Rb:(i + 1) * Rb])

        # ----- optional sampling candidates -----
        num_sample_cands = int(self.config.mbr_num_sample_cands)
        if num_sample_cands > 0:
            samp_out = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                num_beams=1,
                top_p=float(self.config.mbr_top_p),
                temperature=float(self.config.mbr_temperature),
                num_return_sequences=int(num_sample_cands),
                max_new_tokens=int(self.config.max_new_tokens),
                use_cache=True,
            )
            samp_txt = self.tokenizer.batch_decode(samp_out, skip_special_tokens=True)

            Rs = int(num_sample_cands)
            for i in range(B):
                pools[i].extend(samp_txt[i * Rs:(i + 1) * Rs])

        # ----- MBR pick per example -----
        chosen = [self._mbr_pick(p) for p in pools]
        return chosen

    # Run inference end-to-end
    def run_inference(self, test_df: pd.DataFrame) -> pd.DataFrame:
        # Log start
        self.logger.info("🚀 Starting ULTRA-OPTIMIZED inference")

        # Create dataset
        dataset = AkkadianDataset(test_df, self.preprocessor, self.logger)

        # Auto-tune batch size if enabled
        if self.config.use_auto_batch_size:
            optimal_bs = self.find_optimal_batch_size(dataset)
            self.config.batch_size = optimal_bs

        # Create DataLoader
        if self.config.use_bucket_batching:
            batch_sampler = BucketBatchSampler(
                dataset=dataset,
                batch_size=self.config.batch_size,
                num_buckets=self.config.num_buckets,
                logger=self.logger,
                shuffle=False,
            )

            dataloader = DataLoader(
                dataset,
                batch_sampler=batch_sampler,
                num_workers=self.config.num_workers,
                collate_fn=self._collate_fn,
                pin_memory=True,
                prefetch_factor=2,
                persistent_workers=True if self.config.num_workers > 0 else False,
            )
        else:
            dataloader = DataLoader(
                dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=self.config.num_workers,
                collate_fn=self._collate_fn,
                pin_memory=True,
                prefetch_factor=2,
                persistent_workers=True if self.config.num_workers > 0 else False,
            )

        # Log dataloader and optimizations
        self.logger.info(f"DataLoader created: {len(dataloader)} batches")
        self.logger.info("Active optimizations:")
        self.logger.info(f"  ✅ Mixed Precision flag: {self.config.use_mixed_precision} (BF16)")
        self.logger.info(f"  ✅ BF16 autocast active: {self.config.use_bf16_amp}")
        self.logger.info(f"  ✅ BetterTransformer: {self.config.use_better_transformer}")
        self.logger.info(f"  ✅ Bucket Batching: {self.config.use_bucket_batching}")
        self.logger.info(f"  ✅ Vectorized Postproc: {self.config.use_vectorized_postproc}")
        self.logger.info(f"  ✅ Adaptive Beams: {self.config.use_adaptive_beams}")
        self.logger.info(
            f"  ✅ MBR: {self.config.use_mbr} "
            f"(beam_cands={self.config.mbr_num_beam_cands}, sample_cands={self.config.mbr_num_sample_cands})"
        )

        # Reset results
        self.results = []

        # Inference loop
        with torch.inference_mode():
            for batch_idx, (batch_ids, tokenized) in enumerate(tqdm(dataloader, desc="🚀 Translating")):
                try:
                    # Move inputs
                    input_ids = tokenized.input_ids.to(self.config.device)
                    attention_mask = tokenized.attention_mask.to(self.config.device)

                    # Adaptive beams
                    beam_size = self._get_adaptive_beam_size(attention_mask)

                    # BF16-only autocast context (else FP32)
                    ctx = _bf16_autocast_ctx(self.config.device, enabled=self.config.use_bf16_amp)

                    with ctx:
                        if self.config.use_mbr:
                            cleaned_raw = self._generate_mbr_batch(input_ids, attention_mask, beam_size=beam_size)
                        else:
                            outputs = self.model.generate(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                num_beams=int(beam_size),
                                max_new_tokens=self.config.max_new_tokens,
                                length_penalty=self.config.length_penalty,
                                early_stopping=self.config.early_stopping,
                                use_cache=True,
                                **({"no_repeat_ngram_size": self.config.no_repeat_ngram_size}
                                   if self.config.no_repeat_ngram_size > 0 else {}),
                            )
                            cleaned_raw = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

                    # Postprocess
                    if self.config.use_vectorized_postproc:
                        cleaned = self.postprocessor.postprocess_batch(cleaned_raw)
                    else:
                        cleaned = [self.postprocessor.postprocess_batch([t])[0] for t in cleaned_raw]

                    # Store
                    self.results.extend(list(zip(batch_ids, cleaned)))

                    # Save checkpoint
                    self._save_checkpoint()

                    # Periodic cache clearing
                    if torch.cuda.is_available() and batch_idx % 10 == 0:
                        torch.cuda.empty_cache()

                except Exception as exc:
                    # Log error
                    self.logger.error(f"❌ Batch {batch_idx} error: {exc}")

                    # Fill empties for this batch
                    self.results.extend([(bid, "") for bid in batch_ids])

        # Log completion
        self.logger.info("✅ Inference completed")

        # Build results DataFrame
        results_df = pd.DataFrame(self.results, columns=["id", "translation"])

        # Validate
        self._validate_results(results_df)

        return results_df

    # Print validation report
    def _validate_results(self, df: pd.DataFrame):
        # Header
        print("\n" + "=" * 60)
        print("📊 VALIDATION REPORT")
        print("=" * 60)

        # Empty count
        empty = df["translation"].astype(str).str.strip().eq("").sum()
        print(f"\nEmpty: {empty} ({(empty / max(1, len(df))) * 100:.2f}%)")

        # Length stats
        lengths = df["translation"].astype(str).str.len()
        print("\n📏 Length stats:")
        print(f"   Mean: {lengths.mean():.1f}, Median: {lengths.median():.1f}")
        print(f"   Min: {lengths.min()}, Max: {lengths.max()}")

        # Very short translations
        short = ((lengths < 5) & (lengths > 0)).sum()
        if short > 0:
            print(f"   ⚠️  {short} very short translations")

        # Samples
        print("\n📝 Sample translations:")

        # Choose indices robustly
        sample_indices = [0]
        if len(df) > 2:
            sample_indices.append(len(df) // 2)
        if len(df) > 1:
            sample_indices.append(len(df) - 1)

        for idx in sample_indices:
            row = df.iloc[idx]
            text = str(row["translation"])
            preview = text[:70] + "..." if len(text) > 70 else text
            print(f"   ID {int(row['id']):4d}: {preview}")

        print("\n" + "=" * 60 + "\n")


# ---------------------------
# 10) IO Helpers
# ---------------------------

def print_environment_info():
    # Print PyTorch and CUDA info
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU Memory: {total_mem_gb:.2f} GB")
        print(f"BF16 supported: {_cuda_bf16_supported()} ")

    # Verify optimum availability (optional)
    try:
        from optimum.bettertransformer import BetterTransformer  # noqa: F401
        print("✅ BetterTransformer available!")
    except ImportError:
        print("❌ BetterTransformer NOT available")


def save_outputs(
    results_df: pd.DataFrame,
    config: UltraConfig,
    output_dir: str,
    logger: logging.Logger,
):
    # Define output paths
    output_path = Path(output_dir) / "submission.csv"
    config_path = Path(output_dir) / "ultra_config.json"

    # Save submission
    results_df.to_csv(output_path, index=False)
    logger.info(f"✅ Submission saved to {output_path}")

    # Build config dict
    config_dict = {
        "batch_size": config.batch_size,
        "num_beams": config.num_beams,
        "length_penalty": config.length_penalty,
        "no_repeat_ngram_size": config.no_repeat_ngram_size,
        "bf16_only_amp": {
            "use_mixed_precision_flag": config.use_mixed_precision,
            "bf16_supported": _cuda_bf16_supported(),
            "bf16_autocast_active": config.use_bf16_amp,
            "never_fp16": True,
        },
        "mbr": {
            "use_mbr": config.use_mbr,
            "mbr_num_beam_cands": config.mbr_num_beam_cands,
            "mbr_num_sample_cands": config.mbr_num_sample_cands,
            "mbr_top_p": config.mbr_top_p,
            "mbr_temperature": config.mbr_temperature,
            "mbr_pool_cap": config.mbr_pool_cap,
        },
        "optimizations": {
            "better_transformer": config.use_better_transformer,
            "bucket_batching": config.use_bucket_batching,
            "vectorized_postproc": config.use_vectorized_postproc,
            "adaptive_beams": config.use_adaptive_beams,
        },
    }

    # Save config json
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print("🎉 ULTRA-OPTIMIZED INFERENCE COMPLETE!")
    print("=" * 60)
    print(f"Submission file: {output_path}")
    print(f"Config file: {config_path}")
    print(f"Log file: {Path(output_dir) / 'inference_ultra.log'}")
    print(f"Total translations: {len(results_df)}")
    print("=" * 60)


def inspect_results(output_dir: str):
    # Load submission
    submission_path = Path(output_dir) / "submission.csv"
    submission = pd.read_csv(submission_path)

    # Print quick view
    print(f"Submission shape: {submission.shape}")

    print("\nFirst 10 translations:")
    print(submission.head(10))

    print("\nLast 10 translations:")
    print(submission.tail(10))

    # Length statistics
    lengths = submission["translation"].astype(str).str.len()
    print("\nLength distribution:")
    print(lengths.describe())

    # Empty checks
    empty = submission["translation"].astype(str).str.strip().eq("").sum()
    print(f"\nEmpty translations: {empty}")

    if empty > 0:
        print("\nEmpty translation IDs:")
        print(submission[submission["translation"].astype(str).str.strip().eq("")]["id"].tolist())


# ---------------------------
# 11) Main
# ---------------------------

def main():
    # Create config
    config = UltraConfig()

    # Setup logger
    logger = setup_logging(config.output_dir)
    logger.info("Logging initialized")

    # Print environment info
    print_environment_info()

    # Log configuration
    logger.info("Configuration:")
    logger.info(f"  Device: {config.device}")
    logger.info(f"  Batch size: {config.batch_size}")
    logger.info(f"  Beams: {config.num_beams}")
    logger.info("Optimizations:")
    logger.info(f"  Mixed Precision flag: {config.use_mixed_precision} (BF16)")
    logger.info(f"  BF16 supported: {_cuda_bf16_supported()}")
    logger.info(f"  BF16 autocast active: {config.use_bf16_amp}")
    logger.info(f"  BetterTransformer: {config.use_better_transformer}")
    logger.info(f"  Bucket Batching: {config.use_bucket_batching}")
    logger.info(f"  Vectorized Postproc: {config.use_vectorized_postproc}")
    logger.info(f"  Adaptive Beams: {config.use_adaptive_beams}")
    logger.info(f"  MBR: {config.use_mbr}")

    # Load test data
    logger.info(f"Loading test data from {config.test_data_path}")
    test_df = pd.read_csv(config.test_data_path, encoding="utf-8")
    logger.info(f"✅ Loaded {len(test_df)} test samples")

    # Print first samples
    print("\nFirst 5 samples:")
    print(test_df.head())

    # Create engine
    engine = UltraInferenceEngine(config, logger)

    # Run inference
    results_df = engine.run_inference(test_df)

    # Save results and config
    save_outputs(results_df, config, config.output_dir, logger)

    # Optional inspection
    inspect_results(config.output_dir)


if __name__ == "__main__":
    main()



