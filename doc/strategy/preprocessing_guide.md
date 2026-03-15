# 前処理ガイドライン

## 重要度ランキング

| 処理 | 重要度 | LB への直接影響 |
|------|--------|--------------|
| Gap 正規化 | ★★★ | 大（モデルが gap を正しく翻訳できるか） |
| フォーマット正規化（決定詞・注釈） | ★★★ | 大 |
| 文アライメント | ★★★ | 大（ただし誤ると逆効果） |
| 文字コード正規化 | ★★ | 中（ダイアクリティクス保持） |
| 分数変換（後処理で対応も可） | ★★ | 中 |
| 双方向拡張 | ★ | 小（要検証） |

---

## 1. Gap 正規化（最重要）

### 現在（データセット更新後）
```python
# transliteration 入力側
BIG_GAP_PATTERN = re.compile(r'(\.{3,}|…+|……|\[\.+\])')
SMALL_GAP_PATTERN = re.compile(r'(xx+|\s+x\s+|\[x\])')

def normalize_gaps(text):
    text = BIG_GAP_PATTERN.sub('<gap>', text)  # <big_gap>は廃止
    text = SMALL_GAP_PATTERN.sub('<gap>', text)
    # gap が連続する場合は1つに
    text = re.sub(r'(<gap>\s*)+', '<gap> ', text).strip()
    return text
```
> **注**: データセット更新（2/18 以降）で `<big_gap>` は廃止。`<gap>` に統一。

### gap の境界付き単語
- `<gap>-A-šùr` のように gap が単語に付着している場合は保持
- 逆に `<gap>-<gap>-` のような連続は 1 `<gap>` に統合

---

## 2. 文字コード正規化

### 保持する文字（評価データに存在）
```
š Š   ṣ Ṣ   ṭ Ṭ
á Á   à À   ā
í Í   ì Ì   ī
ú Ú   ù Ù   ū
é É   è È   ē
½ ⅓ ⅔ ¼ ¾ ⅙ ⅚
{d} {tu} 等の決定詞
数字 0-9（整数のみ、サブスクリプトは除去）
```

### 除去・変換する文字（transliteration 側）
```python
# ḫ/Ḫ → h/H（評価データに ḫ なし）
text = text.translate(str.maketrans('ḫḪ', 'hH'))

# 下付き数字 → ASCII
text = text.translate(str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789'))

# (d) → {d} （決定詞の括弧統一）
text = re.sub(r'\(([a-zA-Z]+)\)', r'{\1}', text)
```

### 除去する文字（translation 側）
```python
FORBIDDEN = '!?()\"——<>⌈⌋⌊[]+ʾ/;'
# <gap> タグを保護してから除去
text = text.replace('<gap>', '\x00GAP\x00')
text = text.translate(str.maketrans('', '', FORBIDDEN))
text = text.replace('\x00GAP\x00', '<gap>')
```

### 注釈の除去（translation 側）
```python
# (fem. plur.) (sing.) (pl.) (fem.) 等
text = re.sub(r'\((fem|plur|pl|sing|singular|plural|\?|!)\.?\s*\w*\)', '', text, flags=re.I)
# 角括弧内の翻訳者補完: [its excise] → its excise
text = re.sub(r'\[([^\]]+)\]', r'\1', text)
```

---

## 3. 文アライメント

### 方法 1: 簡易ヒューリスティック
```python
def simple_sentence_aligner(df):
    aligned = []
    for _, row in df.iterrows():
        src = str(row['transliteration'])
        tgt = str(row['translation'])
        
        tgt_sents = [t.strip() for t in re.split(r'(?<=[.!?])\s+', tgt) if t.strip()]
        src_lines = [s.strip() for s in src.split('\n') if s.strip()]
        
        if len(tgt_sents) > 1 and len(tgt_sents) == len(src_lines):
            for s, t in zip(src_lines, tgt_sents):
                if len(s) > 3 and len(t) > 3:
                    aligned.append({'transliteration': s, 'translation': t})
        else:
            aligned.append({'transliteration': src, 'translation': tgt})
    return pd.DataFrame(aligned)
```

### 方法 2: Sentences_Oare_FirstWord_LinNum.csv を活用
- `text_uuid` = `train.csv` の `oare_id` でジョイン
- 253/1561 文書のみ対応（16.2%）
- 手動アライメントと組み合わせて使用

### 品質フィルタ
```python
# 長さ比率でアライメントエラーを除去
df['length_ratio'] = df['tgt_word_count'] / df['src_word_count'].clip(lower=1)
df = df[(df['length_ratio'] >= 0.5) & (df['length_ratio'] <= 3.0)]
```

---

## 4. 数値・分数の正規化

### transliteration 側
- 小数（`0.33333`, `1.25` 等）はそのまま（モデルが学習する）
- ただし Unicode 分数（`½`, `⅓`）は保持

### translation 側（後処理で対応推奨）
```python
FRACTION_PATTERNS = [
    (r'(\d+)\.5\b',     r'\1 ½'),
    (r'\b0\.5\b',       '½'),
    (r'(\d+)\.25\b',    r'\1 ¼'),
    (r'\b0\.25\b',      '¼'),
    (r'(\d+)\.75\b',    r'\1 ¾'),
    (r'\b0\.75\b',      '¾'),
    (r'(\d+)\.3{3,}\b', r'\1 ⅓'),   # 0.3333... → ⅓
    (r'(\d+)\.6{3,}\b', r'\1 ⅔'),   # 0.6666... → ⅔
    (r'(\d+)\.1666\b',  r'\1 ⅙'),
    (r'(\d+)\.8333\b',  r'\1 ⅚'),
]
for pattern, replacement in FRACTION_PATTERNS:
    text = re.sub(pattern, replacement, text)
```

---

## 5. 追加データの収集（publications.csv）

### 推奨パイプライン（公式提案）
1. `publications.csv` の OCR テキストから翻訳を抽出（LLM 活用）
2. `published_texts.csv` の識別子でアライメント
3. 非英語翻訳（仏・独・土語等）は英語に変換
4. 文レベルアライメントを実施

### 注意
- OCR 品質が低い箇所が多い
- 非 Old Assyrian テキスト（別時代・ジャンル）は混入させない
- archibab.fr（Old Babylonian）はある程度近い → 活用検討余地あり

---

## 6. データバリデーション チェックリスト

- [ ] transliteration 側の `<gap>` が正規化されているか
- [ ] `ḫ/Ḫ` が `h/H` に変換されているか
- [ ] 下付き数字が除去されているか
- [ ] `(d)` が `{d}` に変換されているか
- [ ] translation 側の注釈 `(fem. plur.)` 等が除去されているか
- [ ] 角括弧 `[...]` の扱われ方（内容保持・括弧除去）
- [ ] 長さ比率の外れ値を除去したか
- [ ] 512 token 超のサンプルを処理したか
- [ ] 分数の変換が正しいか（`2 ½` ← スペースあり）
