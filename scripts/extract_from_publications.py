"""
extract_from_publications.py
Step 2: Mine transliteration+translation pairs from OCR text in publications.csv.

Strategy:
  - Filter pages with has_akkadian=true
  - Use regex patterns to detect tablet IDs followed by transliteration/translation blocks
  - Language detection for non-English translations
  - Output: data/ocr_extracted.csv

Usage:
  uv run python scripts/extract_from_publications.py
  uv run python scripts/extract_from_publications.py --max-chunks 100  # quick test
"""

import re
import csv
import argparse
import logging
from pathlib import Path
from typing import Iterator

import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
PUBS_CSV = DATA_DIR / "publications.csv"
BIB_CSV = DATA_DIR / "bibliography.csv"
OUTPUT_CSV = DATA_DIR / "ocr_extracted.csv"

# ---------------------------------------------------------------------------
# Tablet/text identifier patterns (Old Assyrian tablets)
# Common series: BIN, ICK, CCT, KTS, AKT, KTK, KTH, KTU, TPAK, TC, Kt., Içik
# ---------------------------------------------------------------------------
TABLET_ID_PATTERN = re.compile(
    r"""
    (?:
        (?:BIN|ICK|CCT|KTS|AKT|KTK|KTH|KTU|TPAK|TC|OIP|TPAK|AAA|ATHE|VS|kt|Kt\.)
        [\s\.\-]?
        (?:[IVX]+\s)?
        [\d]+
        (?:[a-z]|bis|env\.?)?
    |
        (?:P\d{6})          # CDLI numbers
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)

# Patterns for translation blocks: usually follow tablet ID and contain
# English/French/German sentence runs (capital letter + verb + period)
TRANSLATION_BLOCK_PATTERN = re.compile(
    r"(?:Translation[:\s]*|Traduction[:\s]*|Übersetzung[:\s]*)?([A-ZÜÄÖ\""„][^§•\n]{20,500}[.!?])",
    re.DOTALL,
)

# Transliteration patterns: Akkadian features (subscript digits, special chars, cuneiform logograms)
TRANSLIT_PATTERN = re.compile(
    r"(?:[a-zA-Zḫṭṣšĝŋ₁₂₃₄₅₆₇₈₉]+(?:[-–][a-zA-Zḫṭṣšĝŋ₁₂₃₄₅₆₇₈₉]+){2,})"
)

# ---------------------------------------------------------------------------
# Language detection (heuristic, no external API)
# ---------------------------------------------------------------------------

GERMAN_MARKERS = re.compile(r"\b(und|der|die|das|ein|eine|ist|war|haben|werden|nicht|mit|von|zu|eine|auch)\b", re.I)
FRENCH_MARKERS = re.compile(r"\b(le|la|les|un|une|des|est|sont|dans|que|qui|pour|avec|sur|par|au)\b", re.I)
TURKISH_MARKERS = re.compile(r"\b(ve|bir|bu|için|ile|da|de|den|dan|olan|var|ki|çok|bu)\b", re.I)


def detect_language(text: str) -> str:
    """Simple heuristic language detection."""
    if not text:
        return "en"
    scores = {
        "de": len(GERMAN_MARKERS.findall(text)),
        "fr": len(FRENCH_MARKERS.findall(text)),
        "tr": len(TURKISH_MARKERS.findall(text)),
    }
    best_lang, best_score = max(scores.items(), key=lambda x: x[1])
    # Require at least 3 markers to call it non-English
    if best_score >= 3:
        return best_lang
    return "en"


# ---------------------------------------------------------------------------
# OCR text parsing
# ---------------------------------------------------------------------------

def extract_pairs_from_page(page_text: str, pdf_name: str) -> list[dict]:
    """
    Attempt to extract (tablet_id, transliteration, translation) tuples from a page.
    Returns list of dicts.
    """
    results = []
    if not page_text or len(page_text) < 50:
        return results

    # Split into blocks by blank lines or section markers
    blocks = re.split(r"\n{2,}|(?<=\n)(?=\d+\.\s)|(?<=\n)(?=[A-Z]{2,}\s+\d)", page_text)

    for block in blocks:
        block = block.strip()
        if len(block) < 30:
            continue

        # Look for tablet ID
        id_match = TABLET_ID_PATTERN.search(block)
        if not id_match:
            continue
        tablet_id = id_match.group(0).strip()

        # Look for transliteration (Akkadian features: many hyphens + special chars)
        translit_parts = TRANSLIT_PATTERN.findall(block)
        if len(translit_parts) < 3:
            continue
        transliteration = " ".join(translit_parts)

        # Look for translation (longer prose sentences)
        trans_matches = TRANSLATION_BLOCK_PATTERN.findall(block)
        if not trans_matches:
            continue
        translation = " ".join(trans_matches).strip()

        # Avoid false positives: translation should be in prose, not more Akkadian
        if TRANSLIT_PATTERN.search(translation) and len(TRANSLIT_PATTERN.findall(translation)) > 5:
            continue  # likely Akkadian, not a real translation

        lang = detect_language(translation)
        results.append({
            "tablet_id": tablet_id,
            "transliteration": transliteration,
            "translation_raw": translation,
            "language": lang,
            "pdf_name": pdf_name,
            "confidence": "low",
            "source": "publications_ocr",
        })

    return results


def iter_publication_chunks(path: Path, chunksize: int = 500) -> Iterator[pd.DataFrame]:
    """Stream publications.csv in chunks to avoid OOM."""
    for chunk in pd.read_csv(path, dtype=str, chunksize=chunksize):
        yield chunk


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-chunks", type=int, default=None, help="Limit number of chunks (for testing)")
    parser.add_argument("--output", default=str(OUTPUT_CSV))
    args = parser.parse_args()

    output_path = Path(args.output)

    # Bibliography for source attribution
    bib = pd.read_csv(BIB_CSV, dtype=str)
    bib_map = dict(zip(bib["pdf_name"], bib["title"] + " (" + bib["year"].fillna("?") + ")"))

    log.info(f"Streaming {PUBS_CSV} …")
    all_results = []
    chunk_count = 0
    akkadian_pages = 0

    for chunk in tqdm(iter_publication_chunks(PUBS_CSV), desc="Chunks"):
        # Filter to has_akkadian=true pages only
        ak_chunk = chunk[chunk["has_akkadian"].str.lower() == "true"]
        akkadian_pages += len(ak_chunk)

        for _, row in ak_chunk.iterrows():
            pairs = extract_pairs_from_page(row.get("page_text", ""), row.get("pdf_name", ""))
            # Attach bibliography info
            for p in pairs:
                p["bib_title"] = bib_map.get(p["pdf_name"], "")
            all_results.extend(pairs)

        chunk_count += 1
        if args.max_chunks and chunk_count >= args.max_chunks:
            log.info(f"Stopping at {chunk_count} chunks (--max-chunks)")
            break

    log.info(f"Scanned {chunk_count} chunks, {akkadian_pages} Akkadian pages")
    log.info(f"Extracted {len(all_results)} raw pairs")

    if not all_results:
        log.warning("No pairs extracted. OCR mining yielded nothing.")
        return

    df = pd.DataFrame(all_results)

    # Language stats
    log.info(f"Language distribution:\n{df['language'].value_counts().to_string()}")

    # Save
    df.to_csv(output_path, index=False, quoting=csv.QUOTE_ALL)
    log.info(f"Saved to {output_path}")

    print("\n=== OCR Extraction Summary ===")
    print(f"Total pairs extracted: {len(df):,}")
    print(f"Language breakdown:\n{df['language'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
