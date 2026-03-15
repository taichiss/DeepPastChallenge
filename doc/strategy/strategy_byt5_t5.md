# 戦略 A: ByT5 / T5 系

## なぜ ByT5 か

| 観点 | ByT5 | mT5 / Flan-T5 |
|------|------|---------------|
| トークナイザ | バイトレベル（UTF-8 バイト列）| サブワード（BPE/SentencePiece） |
| OOV 対応 | 完全対応（未知語なし）| OOV が多発 |
| ノイズ耐性 | 高い | 低い |
| アッカド語への転移 | 良好（文字レベルで適応）| 語彙ミスマッチが大きい |
| 推論速度 | 遅い（シーケンスが長い）| 速い |
| 参考スコア | **LB 34.x**（公開上位）| 低め |

ByT5 はバイトレベルで処理するため、アッカド語の特殊文字・ダイアクリティクスをそのまま扱える。  
Flan-T5 は語彙ミスマッチが大きいが、学習データを十分に与えれば快適なターゲット提案候補になる。

---

## 1. 前処理

### 1.1 Gap 正規化
```python
# input (transliteration) 側
big_gap_pattern = re.compile(r'(\.{3,}|…+|……)')
small_gap_pattern = re.compile(r'(xx+|\s+x\s+)')
text = big_gap_pattern.sub('<gap>', text)   # 更新後は <big_gap> は廃止
text = small_gap_pattern.sub('<gap>', text)

# output (translation) 側も同様に変換
```

### 1.2 フォーマット正規化（重要度★★★）
```
() 決定詞 → {}  例: (d)UTU → {d}UTU
(fem. plur.) 等の注釈 → 削除
ḫ/Ḫ → h/H（評価データに ḫ なし）
下付き数字 ₀₁₂₃₄₅₆₇₈₉ → ASCII 数字
! ? ; — –  < > ⌈⌋⌊[ ] + ʾ / の除去（translation 側）
```

### 1.3 文アライメント（訓練データ拡張）
- `simple_sentence_aligner`: 英語側の文数 = アッカド語の行数が一致する場合のみ 1:1 に分割
- 参考 notebook: `dpc-starter-train.py`
- 注意: 不正確なアライメントは LB 低下につながる（Discussion 要確認）
- 長さ比率（tgt_word / src_word）で外れ値を除去

### 1.4 双方向データ拡張（オプション）
```python
# Akkadian → English (本来タスク)
input_text = "translate Akkadian to English: " + transliteration
target_text = translation

# English → Akkadian (逆翻訳・データ補強)
input_text = "translate English to Akkadian: " + translation
target_text = transliteration
```
→ 訓練データ 2 倍化。ただし本タスクへの直接効果は要検証。

---

## 2. モデル選択

| モデル | サイズ | 推奨用途 |
|--------|--------|---------|
| `google/byt5-small` | 300M | ベースライン・高速実験 |
| `google/byt5-base`  | 580M | デフォルト候補 |
| `google/byt5-large` | 1.2B | 精度上限を目指す場合 |

> 公開 LB 34.x の上位モデルは `byt5-base` or `byt5-large` 相当と推測。

---

## 3. 学習

### 3.1 基本設定
```python
# HuggingFace Seq2SeqTrainer
args = Seq2SeqTrainingArguments(
    learning_rate       = 1e-4,
    optim               = "adafactor",       # T5 系はAdafactorが定石
    label_smoothing_factor = 0.2,
    fp16                = False,             # ByT5 は FP32 推奨（NaN 防止）
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 8,         # 実効 batch_size 8
    num_train_epochs    = 20,
    max_length          = 512,               # ByT5 はバイト列で長くなる
    predict_with_generate = True,
)
```

### 3.2 最大長の注意
- ByT5 の場合、バイト列は日本語文字と違いアッカド語記号が多く **512 byte ≒ 512 文字** 程度
- 512 トークンを超える訓練データは手動でトリミングまたは文アライメントが必要
- 512 を超えるサンプルは `chunking` で分割して処理（推論時も同様）

### 3.3 評価指標
```python
# 幾何平均（コンペ指標）
geo_mean = (chrf * bleu) ** 0.5 if chrf > 0 and bleu > 0 else 0.0
```
- `sacrebleu` を使用（`evaluate` ライブラリ経由でも可）
- chrF++ は word_order=2 で計算（`sacrebleu.corpus_chrf(..., word_order=2)`）

### 3.4 Optuna によるハイパーパラメータ最適化
- 検索空間: `num_beams` (4–16), `length_penalty` (0.5–2.0)
- Val セット 100 サンプルで高速探索
- `byt5-optuna-tuning-chunked-beam-search.py` 参照
- 最適値の目安: `num_beams=8`, `length_penalty=1.5`

---

## 4. 推論

### 4.1 入力プレフィックス
```python
input = "translate Akkadian to English: " + preprocessed_transliteration
```

### 4.2 長文チャンキング（重要）
```python
CHUNK_THRESHOLD = 50  # 単語数がこれを超えたらチャンキング
CHUNK_MIN_WORDS = 15
CHUNK_MAX_WORDS = 30

CLAUSE_MARKERS = [
    r'KIŠIB\s+',      # 封印マーカー
    r'IGI\s+',        # 証人マーカー  
    r'um-ma\s+',      # 引用マーカー
    r'a-na\s+\S+\s+qí-bi',  # 命令定式
    r'šu-ma\s+',      # 条件節
]
```
- 節境界でテキストを分割 → 各チャンクを独立翻訳 → 結合

### 4.3 Beam Search 設定
```python
model.generate(
    num_beams         = 8,
    max_new_tokens    = 512,
    length_penalty    = 1.5,   # 長い翻訳を促進
    early_stopping    = True,
    use_cache         = True,
)
```

### 4.4 MBR デコーディング（上位戦略）
```python
# Beam 候補 + サンプリング候補を生成し、chrF++ 最大化候補を選択
config.use_mbr = True
config.mbr_num_beam_cands  = 4    # Beam 生成候補数
config.mbr_num_sample_cands = 2   # Temperature サンプリング候補数
config.mbr_top_p       = 0.9
config.mbr_temperature = 0.7
```
- 各候補同士の chrF++ 平均が最大のものを選択
- 計算コスト増だが品質向上

### 4.5 Adaptive Beam（最適化）
```python
# 入力が短いテキストには Beam 数を減らして高速化
short_beams = max(4, num_beams // 2)
beam_size = short_beams if input_length < 100 else num_beams
```

### 4.6 Bucket Batching（速度最適化）
- 入力長でサンプルをソートし、類似長をバッチ化 → パディング削減

---

## 5. 後処理

### 5.1 分数変換（必須）
```python
text = re.sub(r'(\d+)\.5\b', r'\1½', text)
text = re.sub(r'\b0\.5\b', '½', text)
text = re.sub(r'(\d+)\.25\b', r'\1¼', text)
text = re.sub(r'(\d+)\.75\b', r'\1¾', text)
text = re.sub(r'(\d+)\.3+\b', r'\1⅓', text)   # 0.3333 → ⅓
text = re.sub(r'(\d+)\.6+\b', r'\1⅔', text)   # 0.6666 → ⅔
# 整数+分数の間にスペース: "2 ½" （公式確認済み）
```

### 5.2 重複フレーズ除去（hallucination 対策）
```python
def remove_phrase_repeats(text):
    """スライディングウィンドウで 3-8 語の重複フレーズを除去"""
    for phrase_len in range(8, 2, -1):
        # 連続する同一フレーズを 1 つに統合
        ...
```

### 5.3 ログ禁止文字除去
```python
forbidden_chars = '!?()\"——<>⌈⌋⌊[]+ʾ/;'
# ただし <gap> と <big_gap> タグは保護してから除去
```

### 5.4 Gap 後処理
```python
# 生成テキスト中の残存 gap 表現を統一
text = re.sub(r'(\[x\]|\(x\)|\bx\b)', '<gap>', text)
text = '<gap>'.join(text.replace('<gap> <gap>', '<gap>').split())  # 重複統合
```

### 5.5 trailing fragment トリム
```python
# 100文字超かつ文末が英字で終わる場合、最後の文末句読点まで切り詰め
if len(text) > 100 and text[-1].isalpha():
    # 最後の [.?!] まで遡ってトリム
```

---

## 6. アンサンブル / Weight Averaging

### Weight Averaging
- 異なるエポックのモデル重みを平均化
- 参考: `dpc-weight-averaging-clean-repetition.py`

### スコア参考値（公開コード）
| 手法 | LB スコア |
|------|----------|
| Baseline (ByT5-base, beam=4) | ~30 |
| Chunking + gap 正規化 | ~32 |
| Optuna チューニング (beam=8, lp=1.5) | ~33 |
| + MBR デコーディング | ~34 |
| + 後処理強化（分数・重複除去） | ~34.2 |

---

## 参考 Notebook

| ファイル | 内容 |
|----------|------|
| `dpc-starter-train.py` | 基本学習（ByT5, 双方向拡張, 文アライメント） |
| `chunky_v1_5_0.py` | 推論 + chunking + 後処理 v1.5 |
| `byt5-optuna-tuning-chunked-beam-search.py` | Optuna + Chunking + Beam 探索 |
| `akkadian-translation-with-mbr.py` | MBR デコーディング実装 |
| `dpc-weight-averaging-clean-repetition.py` | Weight Averaging |
