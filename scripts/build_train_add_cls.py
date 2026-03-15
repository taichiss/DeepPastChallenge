#!/usr/bin/env python3
"""
Build train_add_cls.csv by applying rule-based document classification.

Optionally validate against published_texts.csv genre_label with a coarse mapping.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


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


def tokens(s: str) -> List[str]:
    return s.split()


def is_number(tok: str) -> bool:
    return bool(re.match(r"^\d", tok))


def strip_seal_prefix(tr: str) -> Tuple[str, bool]:
    w = tokens(tr)
    if not w:
        return tr, False
    if w[0] not in ("KIŠIB", "KISIB"):
        return tr, False
    idx = None
    for i, tok in enumerate(w):
        if tok in CONTENT_MARKERS or tok in UNIT_MARKERS or is_number(tok):
            idx = i
            break
    if idx is None:
        return "", True
    if idx == 0:
        for i, tok in enumerate(w[1:], start=1):
            if tok in CONTENT_MARKERS or tok in UNIT_MARKERS or is_number(tok):
                idx = i
                break
    if idx is None:
        return "", True
    return " ".join(w[idx:]), True


def rule_legal(tr: str) -> bool:
    t = tr.lower()
    return ("di-nam" in t or "dí-nam" in t) and (
        "i-dí-in" in t or "i-di-in" in t or "i-din" in t
    )


def rule_admin(tr: str) -> bool:
    t = tr.lower()
    return t.startswith("um-ma kà-ru-um") or t.startswith("um-ma ka-ru-um")


def rule_letter(tr: str) -> bool:
    t = tr.lower()
    if rule_admin(tr):
        return False
    if t.startswith("um-ma"):
        return True
    if t.startswith("a-na") and (
        "qí-bi" in t[:120] or "qi-bi" in t[:120] or "qí-bi₄" in t[:120] or "qí-bi4" in t[:120]
    ):
        return True
    return False


def rule_debt(tr: str) -> bool:
    w = tokens(tr)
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


def rule_account(tr: str) -> bool:
    t = tr.lower()
    w = tokens(tr)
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
    count = 0
    for term in terms:
        count += t.count(term)
    if count >= 2:
        return True
    if "ŠU.NÍGIN" in tr or "šu.nígin" in t:
        return True
    unit_count = 0
    num_count = 0
    for tok in w[:60]:
        if tok in UNIT_MARKERS:
            unit_count += 1
        if is_number(tok):
            num_count += 1
    if unit_count >= 4 and num_count >= 3:
        return True
    if w and is_number(w[0]) and any(tok in UNIT_MARKERS for tok in w[:20]):
        return True
    return False


def classify(tr: str) -> str:
    stripped, had_seal_prefix = strip_seal_prefix(tr)
    s = stripped if had_seal_prefix else tr
    s = s.strip()
    if not s:
        return "seal"
    if rule_legal(s):
        return "legal/judgement"
    if rule_admin(s):
        return "administrative regulation"
    if rule_letter(s):
        return "letter"
    if rule_debt(s):
        return "debt/loan"
    if rule_account(s):
        return "account/list/receipt"
    if tr.strip().startswith("KIŠIB") or tr.strip().startswith("KISIB"):
        return "seal"
    return "other"


def load_published_genres(path: Path) -> Dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return {row["oare_id"]: row.get("genre_label", "") for row in reader if row.get("oare_id")}


def validate(rows: List[dict], published: Dict[str, str]) -> None:
    # Coarse mapping for sanity-check only
    mapping = {
        "letter": "letter",
        "administrative regulation": "administrative regulation",
        "administrative regulation | testimony": "administrative regulation",
        "debt note": "debt/loan",
        "list": "account/list/receipt",
        "settlement of accounts": "account/list/receipt",
        "note": "account/list/receipt",
        "memo": "account/list/receipt",
        "note for the file": "account/list/receipt",
        "legal writing(s)": "legal/judgement",
        "judgement | agreement": "legal/judgement",
    }

    total = 0
    matched = 0
    by_class = Counter()
    by_gold = Counter()
    confusion = Counter()

    for r in rows:
        gid = r.get("oare_id")
        gold = published.get(gid, "")
        if not gold or gold == "unknown" or gold == "#N/A":
            continue
        gold_mapped = mapping.get(gold)
        if not gold_mapped:
            continue
        pred = r.get("rule_class", "")
        total += 1
        by_class[pred] += 1
        by_gold[gold_mapped] += 1
        confusion[(gold_mapped, pred)] += 1
        if pred == gold_mapped:
            matched += 1

    print("Validation (coarse-mapped, known labels only)")
    print(f"  total={total}, matched={matched}, acc={matched/total:.3f}" if total else "  no data")
    if total:
        print("  by gold:")
        for k, v in by_gold.most_common():
            print(f"    {k}: {v}")
        print("  top confusions:")
        for (g, p), v in confusion.most_common(10):
            if g != p:
                print(f"    {g} -> {p}: {v}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/train.csv")
    parser.add_argument("--output", type=str, default="data/train_add_cls.csv")
    parser.add_argument("--validate", action="store_true", help="Validate with published_texts.csv")
    parser.add_argument("--published", type=str, default="data/published_texts.csv")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)

    rows: List[dict] = []
    with in_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row:
                continue
            tr = row.get("transliteration", "") or ""
            row["rule_class"] = classify(tr)
            rows.append(row)

    # write
    fieldnames = list(rows[0].keys()) if rows else ["oare_id", "transliteration", "translation", "rule_class"]
    if "rule_class" not in fieldnames:
        fieldnames.append("rule_class")
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Wrote {out_path} ({len(rows)} rows)")

    if args.validate:
        published = load_published_genres(Path(args.published))
        validate(rows, published)


if __name__ == "__main__":
    main()
