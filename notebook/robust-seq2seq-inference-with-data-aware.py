!pip install -q "transformers>=4.38.0,<6.0.0"
!pip install -q torch
!pip install -q sentencepiece
!pip install -q accelerate>=0.30.0



import numpy as np
import pandas as pd
import os
import torch
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline, logging
import matplotlib.pyplot as plt
logging.set_verbosity_error()



class Config:
    MODEL_PATH = "/kaggle/input/dpc-starter-infer-add-sentencealign/model_weights"
    TRAIN_CSV = "/kaggle/input/deep-past-challenge/train.csv"
    TEST_CSV = "/kaggle/input/deep-past-challenge/test.csv"
    
    MAX_LENGTH = 128
    BATCH_SIZE = 8   
    BEAM_SIZE = 4    
    SEED = 42



device = 0 if torch.cuda.is_available() else -1
print("Using GPU" if device==0 else "Using CPU")



def batch_translate(texts, batch_size=Config.BATCH_SIZE):
    predictions = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch = [str(t) if t else "" for t in batch]

        outputs = translator(
            batch,
            max_length=Config.MAX_LENGTH,
            num_beams=Config.BEAM_SIZE
        )

        predictions.extend([o["generated_text"] for o in outputs])

    return predictions



if os.path.exists(Config.TRAIN_CSV):
    print("Loading train data...")
    train_df = pd.read_csv(Config.TRAIN_CSV)

    print("Train Shape:", train_df.shape)
    display(train_df.head())

    print("Missing Values:")
    print(train_df.isnull().sum())

    train_df["akkadian_len"] = train_df["akkadian_text"].astype(str).apply(len)
    train_df["english_len"] = train_df["english_text"].astype(str).apply(len)

    display(train_df[["akkadian_len","english_len"]].describe())

    train_df["akkadian_len"].hist(bins=50)
    plt.title("Train Akkadian Length")
    plt.show()



if os.path.exists(Config.TRAIN_CSV):
    print("Loading train data...")
    train_df = pd.read_csv(Config.TRAIN_CSV)

    print("Train Shape:", train_df.shape)
    display(train_df.head())

    print("Missing Values:")
    print(train_df.isnull().sum())

    train_df["akkadian_len"] = train_df["akkadian_text"].astype(str).apply(len)
    train_df["english_len"] = train_df["english_text"].astype(str).apply(len)

    display(train_df[["akkadian_len","english_len"]].describe())

    train_df["akkadian_len"].hist(bins=50)
    plt.title("Train Akkadian Length")
    plt.show()



def preprocess_akkadian(text):
    if pd.isna(text):
        return ""
    return str(text).replace("[", "").replace("]", "").strip()



def batch_translate(texts, batch_size=Config.BATCH_SIZE):
    results = []
    
    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i:i+batch_size]
        batch = [t if isinstance(t,str) else "" for t in batch]
        
        try:
            translations = translator(batch)
            results.extend([t['translation_text'] for t in translations])
        except:
            results.extend([""] * len(batch))
            
    return results



if os.path.exists(Config.TRAIN_CSV):
    print("Running validation...")
    train_full = pd.read_csv(Config.TRAIN_CSV)

    sample_size = min(200, len(train_full))
    _, val_df = train_test_split(train_full, test_size=sample_size, random_state=Config.SEED)

    val_sources = val_df['akkadian_text'].apply(preprocess_akkadian).tolist()
    val_refs = val_df['english_text'].fillna("").tolist()

    val_preds = batch_translate(val_sources)
    bleu = sacrebleu.corpus_bleu(val_preds, [val_refs])

    print(f"BLEU Score: {bleu.score:.2f}")



if os.path.exists(Config.TEST_CSV):
    print("Generating submission...")

    test_df = pd.read_csv(Config.TEST_CSV)
    test_df['cleaned'] = test_df['akkadian_text'].apply(preprocess_akkadian)

    final_preds = batch_translate(test_df['cleaned'].tolist())

    submission = pd.DataFrame({
        "id": test_df["id"],
        "translated_text": final_preds
    })

    submission.to_csv("/kaggle/working/submission.csv", index=False)
    print("submission.csv saved successfully!")


