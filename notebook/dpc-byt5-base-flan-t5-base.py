# V14: Update with 2 stage predicition



import os
import gc
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm.auto import tqdm
import re

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

COMP_DIR = "/kaggle/input/deep-past-initiative-machine-translation"
TEST_DATA_PATH = f"{COMP_DIR}/test.csv"
SAMPLE_SUB_PATH = f"{COMP_DIR}/sample_submission.csv"

# Model 1: Byt5 Akkadian Translator
TRANSLATOR_MODEL_DIR = "/kaggle/input/byt5-base-20/byt5-base-akkadian"

# Model 2: The LLM 
LLM_MODEL_DIR = "/kaggle/input/flan-t5/pytorch/base/4" 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRANSLATOR_PREFIX = "translate Akkadian to English: "

BATCH_SIZE = 32
MAX_SRC = 512 

# Load Data
test_df = pd.read_csv(TEST_DATA_PATH)
sub_df  = pd.read_csv(SAMPLE_SUB_PATH)
OUT_ID  = sub_df.columns[0]
OUT_COL = sub_df.columns[1]
ids = test_df[OUT_ID].tolist()

class InferenceDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=512):
        self.texts = texts
        self.tok = tokenizer
        self.max_len = max_len
        
    def __len__(self): return len(self.texts)
    
    def __getitem__(self, i):
        enc = self.tok(
            self.texts[i],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }




# # STAGE 1: RAW TRANSLATION



tokenizer = AutoTokenizer.from_pretrained(TRANSLATOR_MODEL_DIR, local_files_only=True)
model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATOR_MODEL_DIR, local_files_only=True).to(DEVICE)
model.eval()

# Prepare Inputs
input_texts = [TRANSLATOR_PREFIX + str(t) for t in test_df["transliteration"].tolist()]
ds = InferenceDataset(input_texts, tokenizer, max_len=MAX_SRC)
dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

gen_kwargs = dict(
    num_beams=4, length_penalty=1.0, max_new_tokens=256, early_stopping=True
)

raw_preds = []
with torch.no_grad():
    for batch in tqdm(dl, desc="Translating"):
        out = model.generate(
            input_ids=batch["input_ids"].to(DEVICE),
            attention_mask=batch["attention_mask"].to(DEVICE),
            **gen_kwargs
        )
        dec = tokenizer.batch_decode(out, skip_special_tokens=True)
        raw_preds.extend(dec)


del model, tokenizer, ds, dl
gc.collect()
torch.cuda.empty_cache()




# # STAGE 2: POLISHING with Flan-T5



if not os.path.exists(LLM_MODEL_DIR):
    print(f"WARNING: LLM Path {LLM_MODEL_DIR} not found. Using raw predictions.")
    final_preds = raw_preds
else:
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_DIR, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL_DIR, local_files_only=True).to(DEVICE)
    model.eval()

    llm_prompts = [
        f"Fix grammar and rewrite as a single coherent English sentence: {text}" 
        for text in raw_preds
    ]
    
    ds = InferenceDataset(llm_prompts, tokenizer, max_len=512)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

    llm_kwargs = dict(
        num_beams=4, length_penalty=1.0, max_new_tokens=256, early_stopping=True
    )

    polished_preds = []
    with torch.no_grad():
        for batch in tqdm(dl, desc="Polishing"):
            out = model.generate(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
                **llm_kwargs
            )
            dec = tokenizer.batch_decode(out, skip_special_tokens=True)
            polished_preds.extend(dec)
            
    final_preds = polished_preds



# # FINAL POST-PROCESSING



def final_cleanup(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "")).strip()
    if not s: return "broken text"
    
    if len(s) > 280:
        cut = max(s.rfind(".", 0, 280), s.rfind("!", 0, 280), s.rfind("?", 0, 280))
        if cut > 60:
            s = s[:cut+1].strip()
        else:
            s = s[:280].rstrip() + "."
            
    if s and s[-1] not in ".!?":
        s += "."
    return s

clean_preds = [final_cleanup(p) for p in final_preds]

submission = pd.DataFrame({OUT_ID: ids, OUT_COL: clean_preds})
submission.to_csv("/kaggle/working/submission.csv", index=False)
submission.head()



preview = pd.DataFrame({
    "id": test_df["id"],
    "original_transliteration": test_df["transliteration"],
    "predicted_translation": clean_preds
})

for _, r in preview.head(10).iterrows():
    print("="*90)
    print("id:", r["id"])
    print("ORIGINAL:", r["original_transliteration"])
    print("PREDICT :", r["predicted_translation"])


