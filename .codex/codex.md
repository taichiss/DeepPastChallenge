## INSTRUCTION
- Python 環境は UV で構築する。
- 返答は日本語で行う。
- 本プロジェクトは「Deep Past Challenge」（アッカド語の楔形文字から英語への機械翻訳 Kaggle コンペ）。
- 主要データは `data/` に配置（`train.csv` / `test.csv` / 辞書 CSV など）。
- コンペ概要やデータ説明は `doc/overview/` にある。
- 実験・学習・推論は主に `notebook/` 配下のノートブックやスクリプトを参照する。
- `script/` は未使用のスクリプト置き場。

## GPU 実行の再発防止ルール（必須）
- GPUジョブを開始する前に、**必ず同じWSL bashで**プリフライトを実行し、結果をログに残す。
- プリフライト必須項目:
  - `nvidia-smi`
  - `.venv/bin/python - <<'PY' ... torch.cuda.is_available() ... PY`
  - `/dev/nvidia*` と `/proc/driver/nvidia/version` の存在確認
- `torch.cuda.is_available()` が False の場合は**実行禁止**。CPUフォールバックは**ユーザー明示指示がある場合のみ**許可。
- 実行環境が不一致の疑いがある場合は、**ユーザーのWSL bashでの実行を優先**し、こちらでは実行しない。
- GPU実行時は `BYT5_REQUIRE_CUDA=1` を必ず指定し、GPU不可なら即終了させる。

## コンペ戦略（重要ルール）

戦略詳細は `doc/strategy/` を参照すること。以下は必ず守るべき要点:

### 前処理
- Gap 正規化: `x`, `[x]`, `...` → `<gap>`（`<big_gap>` は最新データ更新後廃止）
- 文字変換: `ḫ/Ḫ` → `h/H`、下付き数字 → ASCII
- 評価データ形式に合わせ、**ダイアクリティクス（š,ṣ,ā 等）は保持**
- 注釈 `(fem. plur.)` 等は translation 側から除去
- 禁止文字: `!?()\"——<>⌈⌋⌊[]+ʾ/;` は translation から除去

### モデル
- **主力**: ByT5（バイトレベル処理でアッカド語の特殊文字・ノイズに強い）
- TranslateGemma: LoRA + 4-bit QLoRA で実験可能だが、T4 では推論が遅い
- 入力プレフィックス: `"translate Akkadian to English: " + text`

### 推論
- 長文（50語超）は節境界でチャンキング（`chunky_v1_5_0.py` 参照）
- 最適パラメータ: `num_beams=8`, `length_penalty=1.5`
- MBR デコーディング（chrF++ で候補選択）で品質向上

### 後処理（必須）
- Unicode 分数変換: `0.5` → `½`, `0.333` → `⅓`（整数+分数の間にスペース: `2 ½`）
- 重複フレーズ除去（hallucination 対策）
- **LLM による後処理（パラフレーズ）は禁止**: 表面マッチング評価でスコア低下

### 評価指標
- `sqrt(BLEU × chrF++)` の幾何平均（chrF++ は `word_order=2`）
- 目標スコア: 35点台以上（公開上位 ~34.2）
