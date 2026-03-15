# Document Classification Rules (Rule-Based)

This note summarizes the rule-based document classification logic we discussed and used to generate `data/train_add_cls.csv`.

The goal is a compact set of classes with a clean fallback to `other` for ambiguous or broken texts.

## Target Classes

- `letter`
- `administrative regulation` (kārum directives)
- `legal/judgement`
- `debt/loan`
- `account/list/receipt`
- `seal`
- `other` (fallback)

## High-Level Flow (Order Matters)

1. If the text starts with `KIŠIB` / `KISIB`, strip the seal prefix block (see below).
2. If nothing remains, label as `seal`.
3. `legal/judgement` rule.
4. `administrative regulation` rule.
5. `letter` rule.
6. `debt/loan` rule.
7. `account/list/receipt` rule.
8. If original text started with `KIŠIB` but no rule matched, label as `seal`.
9. Otherwise `other`.

## Seal Prefix Stripping

Purpose: `KIŠIB` often introduces seal blocks before the actual content. We strip those blocks so content can be classified.

Procedure:

- If the first token is `KIŠIB` or `KISIB`, scan tokens until a content marker, unit marker, or number appears.
- Content markers include: `um-ma`, `a-na`, `qí-bi`, `i-šu`, `i-ṣé-er`, `i-ša-qal`, `il₅-qe`, `IGI`, `ITU`, `li-mu-um`, `i-na`, `di-nam`.
- Unit markers include: `GÍN`, `GIN`, `ma-na`, `AN.NA`, `KÙ.BABBAR`, `KÙ.GI`, `URUDU`, `SÌLA`, `ŠE`, `TÚG`, `ANŠE`, `GUR`, `ŠU.NÍGIN`.
- Numbers are tokens that start with a digit.

If no content marker is found, the text is treated as `seal` only.

## Class Rules (Details)

### `legal/judgement`

- Condition: text contains `di-nam` or `dí-nam` and also contains `i-dí-in` / `i-di-in` / `i-din`.

### `administrative regulation`

- Condition: starts with `um-ma kà-ru-um` or `um-ma ka-ru-um`.

### `letter`

- Condition A: starts with `um-ma` (but not `um-ma kà-ru-um`).
- Condition B: starts with `a-na` and contains `qí-bi` / `qi-bi` within the first 120 characters.

### `debt/loan`

- Condition A: one of `i-šu`, `i-shu`, `i-ṣé-er`, `i-se-er`, `i-ša-qal` appears within the first 30 tokens.
- Condition B: at least one unit marker appears within the first 40 tokens.

### `account/list/receipt`

Any of the following:

- Contains `il₅-q` / `il5-q` / `il-q` anywhere (receipt indicator).
- Contains list terms repeated 2 or more times:
  - `ṭup-pu-um`, `tup-pu-um`, `na-áš-pé-ra-tum`, `na-áš-pè-er-tum`, variants.
- Contains `ŠU.NÍGIN` (sum total).
- High quantity density:
  - At least 4 unit markers and at least 3 numeric tokens in the first 60 tokens.
- Starts with a number and has a unit marker in the first 20 tokens.

### `seal`

- Empty after seal-prefix stripping, or
- Original text starts with `KIŠIB` / `KISIB` and no other rule matched.

### `other`

- Anything else.

## Current Coverage (train_add_cls.csv)

Counts from the latest rule application:

- total: 1561
- letter: 528
- account/list/receipt: 493
- debt/loan: 155
- seal: 74
- legal/judgement: 25
- administrative regulation: 9
- other: 277

## Rationale Notes

- `KIŠIB` is a reliable seal marker, but seal blocks often precede other content. Stripping avoids false `seal` labels.
- `um-ma` at the start is a strong letter indicator, except for kārum regulations (`um-ma kà-ru-um`).
- Debt notes are best captured by `i-šu`/`i-ṣé-er` combined with nearby unit markers.
- Inventory/accounting texts often lack a single canonical phrase; numeric/unit density and `ŠU.NÍGIN` are robust signals.

## Known Limitations

- Fragmentary texts (`<gap>`) often fall into `other` even if they are letters or accounts.
- `a-na` without `qí-bi` may include directives or other genres that are not separated.
- `account/list/receipt` is a broad bucket by design; further splitting may be needed for fine-grained analysis.

## Files

- Rule application output: `data/train_add_cls.csv`
- Classifier logic is embedded in scripts used during analysis (see project history).
