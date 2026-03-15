# 戦略 B: GemmaTransfer（TranslateGemma）系

## モデル概要

- **TranslateGemma** (`google/translategemma-4b-it`): 2026/01 公開
- Gemma アーキテクチャ（decoder-only LLM）ベースの多言語翻訳モデル
- 対応 55 言語（アッカド語は **未対応** → ファインチューニング前提）
- BPE トークナイザ（ByT5 と違いサブワード）
- 論文: https://arxiv.org/abs/2601.09012

---

## ByT5 との比較

| 観点 | TranslateGemma | ByT5 |
|------|---------------|------|
| パラメータ | 4B（大） | 300M–1.2B |
| トークナイザ | BPE（サブワード）| バイトレベル |
| アッカド語語彙 | ほぼ未学習 | 問題なし（文字レベル） |
| 推論速度 | 遅い | 速い |
| ファインチューニング難度 | 高い（LoRA 推奨）| 低い |
| LB 実績（コンペ内）| 未達成（Discussion 報告）| 34.x（公開上位） |
| GPU 要件 | A100 推奨（T4 は困難）| T4 で動作可 |

---

## 1. 前処理（ByT5 と共通 + 追加考慮）

### 共通前処理
→ `strategy_byt5_t5.md` の前処理セクションを参照

### GemmaTransfer 固有の考慮事項

#### トークナイザの問題
- Gemma の BPE はアッカド語音訳記号を未学習
- 特殊文字（`š`, `ṣ`, `ṭ`, `ā` 等）が細かくトークン分割される
- → トークン数が爆発し `max_length` を超えやすい → チャンキング必須

#### プロンプト設計（Instruction-tuning 前提）
```python
# it（instruction-tuned）バリアントを使う場合
prompt = """<start_of_turn>user
Translate the following Akkadian (Old Assyrian) transliteration into English.
Provide only the translation, no explanations.

Akkadian: {transliteration}
<end_of_turn>
<start_of_turn>model
"""
```

---

## 2. モデル設定

### LoRA / QLoRA によるファインチューニング
```python
from peft import LoraConfig, get_peft_model
from transformers import BitsAndBytesConfig

# 4-bit 量子化（T4 でもメモリ削減可能）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)
```

### A100 vs T4 の判断
- T4 (16GB): 4-bit 量子化 + LoRA で動作するが推論が非常に遅い
- A100 (40GB): 推奨（Kaggle では +$50/time 程度）
- **コンペ外 GPU（Colab Pro+ / RunPod など）使用は許可されている**

---

## 3. 学習

### 3.1 SFT（Supervised Fine-Tuning）
```python
from trl import SFTTrainer, SFTConfig

sft_config = SFTConfig(
    output_dir="./gemma-akkadian",
    max_seq_length=1024,
    num_train_epochs=5,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    optim="paged_adamw_8bit",   # bitsandbytes 最適化
    save_strategy="epoch",
    bf16=True,                   # A100 では BF16 が安定
)
```

### 3.2 注意点
- Decoder-only のため、通常の seq2seq とは異なり **入力+ターゲットを結合** して学習
- `<gap>` 等の特殊トークンを明示的にトークナイザに追加
- label マスキング: プロンプト部分は loss 対象外

### 3.3 データ量の問題
- 訓練データ ~1,500 件は Gemma のような大型モデルには **非常に少ない**
- 追加データの活用が重要:

| データソース | 規模 | 注意点 |
|------------|------|--------|
| ORACC Akkadian-English corpus | 大 | 時代・ジャンルが異なる（Kaggle host 推奨しない）|
| publications.csv の OCR テキスト | ~880 PDF | LLM でアライメント処理が必要 |
| 双方向翻訳 | 2x 拡張 | 逆方向タスクの寄与は要検証 |
| published_texts.csv + 外部 DB | ~8000 件 | 翻訳なし、追加データ収集要 |

---

## 4. 推論

### 4.1 生成設定
```python
# decoder-only の場合
outputs = model.generate(
    **inputs,
    max_new_tokens=512,
    num_beams=4,          # 大型モデルでは Beam=4 以上は遅い
    do_sample=False,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
)
# プロンプト部分を除いてデコード
generated = tokenizer.decode(outputs[0][len(inputs['input_ids'][0]):], skip_special_tokens=True)
```

### 4.2 速度問題への対処
- Discussion 報告: `num_beams=4` でも生成が非常に遅い
- → バッチ推論 + `num_beams=1` (greedy) でまず結果を確認
- → A100 等の強力 GPU で `num_beams=4` にスケールアップ

### 4.3 チャンキング
- ByT5 と同様の節境界チャンキングを適用
- ただし BPE トークン数換算で閾値を調整（`CHUNK_THRESHOLD` を小さくする）

---

## 5. 後処理（ByT5 と共通）

→ `strategy_byt5_t5.md` の後処理セクションを参照  
（分数変換・重複除去・gap 統合 等は完全共通）

### GemmaTransfer 固有の後処理
- モデルがプロンプトの一部を繰り返す傾向 → 先頭のプロンプト文字列を strip
- LLM 的な自然言語化（"at a rate of..." 等）がスコアを下げる可能性
  → ~~Gemma を後処理に使う~~ はしない（Discussion で検証済み）

---

## 6. リスクと対策

| リスク | 対策 |
|--------|------|
| 訓練データが少なすぎる | 文アライメントで拡張 + 双方向 |
| BPE がアッカド語記号を細分化 | トークン追加 / 最大長拡張 |
| 推論が遅すぎて提出失敗 | greedy or beam=1 を試す |
| LoRA の rank/alpha 設定ミス | r=16, alpha=32 から始める |
| GPU メモリ不足 | 4-bit QLoRA + gradient checkpoint |

---

## 7. 戦略の優先順位

1. **まず ByT5 系で LB 34+ を確認**（実績あり、実装容易）
2. GemmaTransfer は **追加的な多様性** として試みる
3. 両戦略のアンサンブルが最終的な差別化ポイント

> **DISCUSSION 報告**: TranslateGemma は T4 では実用困難。A100 等の外部 GPU を用意するか、  
> LoRA + 4-bit で試験的に試した後に本格投入を判断すること。

---

## 参考リソース

- TranslateGemma HuggingFace: `google/translategemma-4b-it`
- 論文: https://arxiv.org/abs/2601.09012
- Kaggle Discussion: [Translate Gemma](../disccusion/Translate%20Gemma)
- `dpc-infer-with-post-processing-by-llm.py`: LLM 後処理実装例（参考のみ）
