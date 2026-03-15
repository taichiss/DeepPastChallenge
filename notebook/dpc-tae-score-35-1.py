# # Akkadian → English MT (ByT5)
# 
# End-to-end Kaggle notebook: model loading, sanity checks, batch inference, and submission generation.



# ## 1️⃣ Setup & Imports



import os
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM



# ## 2️⃣ Paths & Device



MODEL_PATH = "/kaggle/input/akkadian-byt5-model/transformers/default/1/akkadian_final_model"
TRAIN_PATH = "/kaggle/input/deep-past-initiative-machine-translation/train.csv"
TEST_PATH = "/kaggle/input/deep-past-initiative-machine-translation/test.csv"

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)



# ## 3️⃣ Load Model & Tokenizer



tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(device)
model.eval()

print("Model & tokenizer loaded")



# ## 4️⃣ Load Data



train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Train rows:", len(train_df))
print("Test rows:", len(test_df))
train_df.head()



# ## 5️⃣ Single-Sentence Sanity Check



text = test_df.iloc[0]["transliteration"]
print("INPUT:", text)

inputs = tokenizer(text, return_tensors="pt").to(device)

with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=120,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=4,
        repetition_penalty=1.3
    )

print("OUTPUT:", tokenizer.decode(output[0], skip_special_tokens=True))



# ## 6️⃣ Train Sample vs Prediction (Debug Only)



sample = train_df.sample(5, random_state=42)

for _, row in sample.iterrows():
    print("—" * 50)
    print("SRC :", row["transliteration"])
    print("GT  :", row["translation"])

    inputs = tokenizer(row["transliteration"], return_tensors="pt").to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=120,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=4,
            repetition_penalty=1.3
        )

    print("PRED:", tokenizer.decode(output[0], skip_special_tokens=True))



# ## 7️⃣ Batch Inference on test.csv



BATCH_SIZE = 16
translations = []

for i in range(0, len(test_df), BATCH_SIZE):
    batch = test_df.iloc[i:i+BATCH_SIZE]["transliteration"].tolist()
    inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=4,
            repetition_penalty=1.3
        )

    translations.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))
    if i % 200 == 0:
        print(f"Processed {i}/{len(test_df)}")



# ## 8️⃣ Build Submission



assert len(translations) == len(test_df)

submission = test_df[["id"]].copy()
submission["translation"] = translations
submission.to_csv("submission.csv", index=False)

submission.head()



# ## ✅ Done
# 
# Upload `submission.csv` to Kaggle.


