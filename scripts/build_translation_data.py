"""
build_translation_data.py
Step 1: Integrate existing CSV sources into a unified aligned training dataset.

Sources:
  1. train.csv              - gold pairs (oare_id / transliteration / translation)
  2. published_texts.csv    - AICC_translation + transliteration per text
  3. Sentences_Oare_FirstWord_LinNum.csv - sentence-level translation (aggregated per text_uuid)

Output: data/additional_training_data.csv
  Columns: oare_id, transliteration, translation_en, source, confidence

Usage:
  uv run python scripts/build_translation_data.py
"""

import re
import csv
import argparse
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
TRAIN_CSV = DATA_DIR / "train.csv"
PUB_TEXTS_CSV = DATA_DIR / "published_texts.csv"
SENTENCES_CSV = DATA_DIR / "Sentences_Oare_FirstWord_LinNum.csv"
OUTPUT_CSV = DATA_DIR / "additional_training_data.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Remove excess whitespace and normalise line endings."""
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def is_valid_pair(translit: str, translation: str) -> bool:
    """Basic sanity check: both sides must be non-trivially long."""
    if not translit or not translation:
        return False
    if len(translit.strip()) < 5 or len(translation.strip()) < 5:
        return False
    return True


# ---------------------------------------------------------------------------
# Source 1: train.csv (gold)
# ---------------------------------------------------------------------------

def load_train(path: Path) -> pd.DataFrame:
    log.info("Loading train.csv …")
    df = pd.read_csv(path, dtype=str)
    df = df.rename(columns={"translation": "translation_en"})
    df["source"] = "train"
    df["confidence"] = "high"
    df["transliteration"] = df["transliteration"].apply(clean_text)
    df["translation_en"] = df["translation_en"].apply(clean_text)
    df = df.dropna(subset=["oare_id", "transliteration", "translation_en"])
    df = df[df.apply(lambda r: is_valid_pair(r["transliteration"], r["translation_en"]), axis=1)]
    log.info(f"  train.csv → {len(df):,} valid rows")
    return df[["oare_id", "transliteration", "translation_en", "source", "confidence"]]


# ---------------------------------------------------------------------------
# Source 2: published_texts.csv  (AICC_translation)
# ---------------------------------------------------------------------------

def load_published_texts(path: Path, known_ids: set) -> pd.DataFrame:
    log.info("Loading published_texts.csv …")
    df = pd.read_csv(path, dtype=str)

    # Use AICC_translation as primary; fall back if empty
    df["translation_en"] = df["AICC_translation"].apply(clean_text)
    df["transliteration"] = df["transliteration"].apply(clean_text)
    df["source"] = "aicc"
    df["confidence"] = "high"

    # Only rows NOT already in train.csv
    df = df[~df["oare_id"].isin(known_ids)]
    df = df.dropna(subset=["oare_id", "transliteration", "translation_en"])
    df = df[df["translation_en"] != ""]
    df = df[df.apply(lambda r: is_valid_pair(r["transliteration"], r["translation_en"]), axis=1)]
    log.info(f"  published_texts.csv (AICC_translation) → {len(df):,} new valid rows")
    return df[["oare_id", "transliteration", "translation_en", "source", "confidence"]]


# ---------------------------------------------------------------------------
# Source 3: Sentences_Oare_FirstWord_LinNum.csv  (sentence-level)
# ---------------------------------------------------------------------------

def load_sentences(path: Path, pub_df: pd.DataFrame, known_ids: set) -> pd.DataFrame:
    """
    Aggregate sentence-level translations per text_uuid.
    Join with published_texts to get transliteration, using text_uuid == oare_id match.
    """
    log.info("Loading Sentences_Oare_FirstWord_LinNum.csv …")
    df = pd.read_csv(path, dtype=str)
    df["translation"] = df["translation"].apply(clean_text)

    # ----- Sentence-level pairs -----
    # Each row is one sentence with its translation.
    # 'first_word_transcription' gives us the starting word of the transliteration.
    # We don't have the full sentence transliteration here, so we aggregate per
    # text_uuid to produce document-level pairs.

    # Aggregate: group by text_uuid, join translations
    grouped = (
        df[df["translation"].str.len() > 3]
        .groupby("text_uuid")
        .agg(translation_en=("translation", lambda x: " ".join(x.dropna())))
        .reset_index()
    )
    grouped = grouped.rename(columns={"text_uuid": "oare_id"})
    grouped["translation_en"] = grouped["translation_en"].apply(clean_text)

    # Join with published_texts to get transliteration
    pub_slim = pub_df[["oare_id", "transliteration"]].copy()
    merged = grouped.merge(pub_slim, on="oare_id", how="inner")

    # Exclude already-known IDs
    merged = merged[~merged["oare_id"].isin(known_ids)]
    merged["source"] = "sentences"
    merged["confidence"] = "medium"
    merged = merged.dropna(subset=["oare_id", "transliteration", "translation_en"])
    merged = merged[
        merged.apply(lambda r: is_valid_pair(r["transliteration"], r["translation_en"]), axis=1)
    ]
    log.info(f"  Sentences CSV (aggregated) → {len(merged):,} new valid rows")
    return merged[["oare_id", "transliteration", "translation_en", "source", "confidence"]]


# ---------------------------------------------------------------------------
# Sentence-level splitting & alignment
# ---------------------------------------------------------------------------

def split_sentences(text: str) -> list[str]:
    """
    Simple sentence splitter for Akkadian transliteration and English translation.
    Splits on sentence-ending punctuation followed by a space/newline.
    """
    # Split on period/exclamation/question mark followed by whitespace
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def align_sentences(translit: str, translation: str) -> list[tuple[str, str]]:
    """
    Create sentence-level aligned pairs from document-level text.
    Uses a simple 1:1 alignment based on count; falls back to document level.
    """
    t_sents = split_sentences(translit)
    e_sents = split_sentences(translation)

    if len(t_sents) == 0 or len(e_sents) == 0:
        return []

    # Perfect 1:1 alignment
    if len(t_sents) == len(e_sents):
        return list(zip(t_sents, e_sents))

    # Allow 1:2 or 2:1 — heuristic proportional grouping
    # For simplicity, fall back to document-level pair when mismatched
    return [(translit, translation)]


def create_sentence_level_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand document-level pairs to sentence-level where possible.
    Returns a new dataframe with sentence-level pairs added.
    """
    log.info("Creating sentence-level alignment …")
    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Aligning"):
        pairs = align_sentences(row["transliteration"], row["translation_en"])
        for t, e in pairs:
            if is_valid_pair(t, e):
                records.append({
                    "oare_id": row["oare_id"],
                    "transliteration": t,
                    "translation_en": e,
                    "source": row["source"] + "_sent",
                    "confidence": row["confidence"],
                })

    result = pd.DataFrame(records)
    log.info(f"  Sentence-level pairs → {len(result):,} rows")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Build additional training data from existing CSVs")
    parser.add_argument("--no-sentences", action="store_true", help="Skip sentence-level alignment step")
    parser.add_argument("--output", default=str(OUTPUT_CSV), help="Output CSV path")
    args = parser.parse_args()

    output_path = Path(args.output)

    # ---- Step 1a: Load gold train data ----
    train_df = load_train(TRAIN_CSV)
    known_ids = set(train_df["oare_id"].dropna())

    # ---- Step 1b: Load published_texts (AICC) ----
    # Keep full published_texts for transliteration join later
    pub_df_full = pd.read_csv(PUB_TEXTS_CSV, dtype=str)
    pub_df_full["transliteration"] = pub_df_full["transliteration"].apply(clean_text)
    pub_df_full["AICC_translation"] = pub_df_full["AICC_translation"].apply(clean_text)

    aicc_df = pub_df_full.copy()
    aicc_df["translation_en"] = aicc_df["AICC_translation"]
    aicc_df["source"] = "aicc"
    aicc_df["confidence"] = "high"
    aicc_df = aicc_df[~aicc_df["oare_id"].isin(known_ids)]
    aicc_df = aicc_df.dropna(subset=["oare_id", "transliteration", "translation_en"])
    aicc_df = aicc_df[aicc_df["translation_en"] != ""]
    aicc_df = aicc_df[aicc_df.apply(
        lambda r: is_valid_pair(r["transliteration"], r["translation_en"]), axis=1
    )]
    aicc_df = aicc_df[["oare_id", "transliteration", "translation_en", "source", "confidence"]]
    log.info(f"  published_texts (AICC) → {len(aicc_df):,} new valid rows")

    known_ids |= set(aicc_df["oare_id"].dropna())

    # ---- Step 1c: Load sentences ----
    sent_df = load_sentences(SENTENCES_CSV, pub_df_full, known_ids)
    known_ids |= set(sent_df["oare_id"].dropna())

    # ---- Combine all document-level sources ----
    combined = pd.concat([train_df, aicc_df, sent_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["oare_id", "transliteration"])
    log.info(f"Combined (document-level): {len(combined):,} rows")

    # ---- Step 2: Sentence-level alignment ----
    if not args.no_sentences:
        sent_pairs = create_sentence_level_pairs(combined)
        # Add document-level too (for completeness)
        final = pd.concat([combined, sent_pairs], ignore_index=True)
        final = final.drop_duplicates(subset=["transliteration", "translation_en"])
    else:
        final = combined

    # ---- Save ----
    log.info(f"Saving {len(final):,} rows to {output_path} …")
    final.to_csv(output_path, index=False, quoting=csv.QUOTE_ALL)
    log.info("Done!")

    # ---- Summary ----
    print("\n=== Summary ===")
    print(final["source"].value_counts().to_string())
    print(f"\nTotal rows: {len(final):,}")
    print(f"Confidence breakdown:\n{final['confidence'].value_counts().to_string()}")
    print(f"\nOutput: {output_path}")


if __name__ == "__main__":
    main()
