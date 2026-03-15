!pip install /kaggle/input/datasets/richwomanbtc/langdetect-whl/langdetect-1.0.9-py3-none-any.whl
!pip install /kaggle/input/datasets/richwomanbtc/langdetect-whl/six-1.16.0-py2.py3-none-any.whl




!pip install /kaggle/input/datasets/junaid512/sentencepiece-wheel/sentencepiece-0.2.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl



import os
import re
import gc
import logging
import warnings
import random
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

import transformers
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    get_linear_schedule_with_warmup,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

# For language detection (already installed in Kaggle)
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
class Config:
    # Paths
    train_path = "/kaggle/input/deep-past-initiative-machine-translation/train.csv"
    test_path = "/kaggle/input/deep-past-initiative-machine-translation/test.csv"
    published_path = "/kaggle/input/deep-past-initiative-machine-translation/publications.csv"
    published_texts_path = "/kaggle/input/deep-past-initiative-machine-translation/published_texts.csv"
    lexicon_path = "/kaggle/input/deep-past-initiative-machine-translation/OA_Lexicon_eBL.csv"
    ebl_dict_path = "/kaggle/input/deep-past-initiative-machine-translation/eBL_Dictionary.csv"
    output_dir = "/kaggle/working/"
    
    # Model path – you must add the ByT5-large model as a dataset
    model_path = "/kaggle/input/notebooks/gpch2159/google-byt5-large"   # change to your dataset path
    
    # Preprocessing
    max_source_length = 512
    max_target_length = 512
    min_sentence_length = 5
    
    # Training
    batch_size = 4
    gradient_accumulation_steps = 8
    learning_rate = 5e-5
    num_epochs = 15
    warmup_ratio = 0.1
    weight_decay = 0.01
    max_grad_norm = 1.0
    label_smoothing = 0.1
    
    # Generation
    num_beams = 8
    length_penalty = 1.5
    early_stopping = True
    no_repeat_ngram_size = 3
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = Config()
os.makedirs(config.output_dir, exist_ok=True)
logger.info(f"Using device: {config.device}")



def load_data():
    train = pd.read_csv(config.train_path)
    test = pd.read_csv(config.test_path)
    published = pd.read_csv(config.published_path)
    published_texts = pd.read_csv(config.published_texts_path)
    lexicon = pd.read_csv(config.lexicon_path)
    ebl_dict = pd.read_csv(config.ebl_dict_path)
    logger.info(f"Train: {len(train)} rows")
    logger.info(f"Test: {len(test)} rows")
    logger.info(f"Publications: {len(published)} rows")
    logger.info(f"Published texts: {len(published_texts)} rows")
    return train, test, published, published_texts, lexicon, ebl_dict

train, test, published, published_texts, lexicon, ebl_dict = load_data()



class AkkadianPreprocessor:
    """Cleans Akkadian transliterations per competition instructions."""
    def __init__(self):
        self.remove_chars = r'[!?/]'
        self.remove_brackets = r'[\[\]˹˺]'
        self.big_gap = re.compile(r'\[x\]|…+|\.{3,}')
        self.small_gap = re.compile(r'\bx\b')
        self.subscript_map = str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789')
        self.h_map = str.maketrans('ḫḪ', 'hH')
        
    def __call__(self, text: str) -> str:
        if pd.isna(text) or not isinstance(text, str):
            return ""
        text = str(text)
        text = re.sub(self.remove_chars, '', text)
        text = re.sub(self.remove_brackets, '', text)
        text = self.big_gap.sub(' <big_gap> ', text)
        text = self.small_gap.sub(' <gap> ', text)
        text = text.translate(self.subscript_map)
        text = text.translate(self.h_map)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

class EnglishPreprocessor:
    """Cleans English translations."""
    def __init__(self):
        self.remove_notations = re.compile(r'\([!?]\)|\(fem\)|\(plur\)|\(sing\)|\(?\)|\(!\)|\[.*?\]')
        self.repeated_punct = re.compile(r'([.,;:])\1+')
        
    def __call__(self, text: str) -> str:
        if pd.isna(text):
            return ""
        text = str(text)
        text = self.remove_notations.sub('', text)
        text = self.repeated_punct.sub(r'\1', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

akk_preproc = AkkadianPreprocessor()
eng_preproc = EnglishPreprocessor()



def is_akkadian_like(text: str) -> bool:
    return ('-' in text) or ('{' in text) or ('}' in text) or any(c.isdigit() for c in text)

def split_sentences(text: str) -> List[str]:
    text = re.sub(r'(\d)\.(\d)', r'\1<dot>\2', text)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.replace('<dot>', '.') for s in sentences]
    return [s.strip() for s in sentences if len(s.strip()) > 20]

def extract_parallel_pairs(published_df: pd.DataFrame, max_pages: int = None) -> pd.DataFrame:
    pairs = []
    pages = published_df if max_pages is None else published_df.head(max_pages)
    
    for idx, row in tqdm(pages.iterrows(), total=len(pages), desc="Extracting pairs"):
        page_text = row['page_text']
        if pd.isna(page_text) or len(page_text) < 100:
            continue
        
        sents = split_sentences(page_text)
        if len(sents) < 2:
            continue
        
        akk_indices = []
        eng_indices = []
        for i, sent in enumerate(sents):
            if is_akkadian_like(sent):
                akk_indices.append(i)
            else:
                try:
                    if detect(sent) == 'en':
                        eng_indices.append(i)
                except:
                    pass
        
        for a_i in akk_indices:
            best_dist = 100
            best_e_i = None
            for e_i in eng_indices:
                dist = abs(a_i - e_i)
                if dist < best_dist and dist <= 3:
                    best_dist = dist
                    best_e_i = e_i
            if best_e_i is not None:
                akk_text = akk_preproc(sents[a_i])
                eng_text = eng_preproc(sents[best_e_i])
                if len(akk_text) >= config.min_sentence_length and len(eng_text) >= config.min_sentence_length:
                    pairs.append((akk_text, eng_text))
    
    df = pd.DataFrame(pairs, columns=['transliteration', 'translation'])
    df.drop_duplicates(inplace=True)
    logger.info(f"Extracted {len(df)} parallel pairs")
    return df

extracted_df = extract_parallel_pairs(published)



train_clean = train.copy()
train_clean['transliteration'] = train_clean['transliteration'].apply(akk_preproc)
train_clean['translation'] = train_clean['translation'].apply(eng_preproc)

train_clean = train_clean[
    (train_clean['transliteration'].str.len() > config.min_sentence_length) &
    (train_clean['translation'].str.len() > config.min_sentence_length)
]

full_train = pd.concat([
    train_clean[['transliteration', 'translation']],
    extracted_df
], ignore_index=True)
full_train.drop_duplicates(inplace=True)
logger.info(f"Final training size: {len(full_train)}")



from sklearn.model_selection import train_test_split

train_df, val_df = train_test_split(full_train, test_size=0.1, random_state=42)
logger.info(f"Train: {len(train_df)} | Val: {len(val_df)}")



!pip install /kaggle/input/datasets/junaid512/sentencepiece-wheel/sentencepiece-0.2.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl



# Check if the model path exists
if not os.path.exists(config.model_path):
    raise FileNotFoundError(
        f"Model path {config.model_path} does not exist.\n"
        "Please add the ByT5-large model as a dataset and update config.model_path."
    )

# Load tokenizer – use slow tokenizer (requires sentencepiece, which is installed)
# Install sentencepiece if not already (but Kaggle base image has it? Let's ensure)
try:
    import sentencepiece
except ImportError:
    # If missing, install from a wheel (as before)
    wheel_path = "/kaggle/input/sentencepiece-wheel/sentencepiece-0.2.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    if os.path.exists(wheel_path):
        import subprocess
        subprocess.run(['pip', 'install', wheel_path, '--no-deps', '--no-index'], check=True)
    else:
        logger.warning("sentencepiece not installed; trying to proceed anyway.")

# Load tokenizer without use_fast (i.e., slow tokenizer) – it will use sentencepiece
tokenizer = AutoTokenizer.from_pretrained(config.model_path, use_fast=False)
model = AutoModelForSeq2SeqLM.from_pretrained(config.model_path).to(config.device)

logger.info("Tokenizer and model loaded successfully.")



class AkkadianDataset(Dataset):
    def __init__(self, df, tokenizer, max_source_len, max_target_len, prefix="translate Akkadian to English: "):
        self.sources = [prefix + x for x in df['transliteration']]
        self.targets = df['translation'].tolist()
        self.tokenizer = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len
        
    def __len__(self):
        return len(self.sources)
    
    def __getitem__(self, idx):
        source = self.sources[idx]
        target = self.targets[idx]
        source_tokens = self.tokenizer(source, max_length=self.max_source_len, truncation=True, return_tensors='pt')
        target_tokens = self.tokenizer(target, max_length=self.max_target_len, truncation=True, return_tensors='pt')
        return {
            'input_ids': source_tokens['input_ids'][0],
            'attention_mask': source_tokens['attention_mask'][0],
            'labels': target_tokens['input_ids'][0],
        }

train_dataset = AkkadianDataset(train_df, tokenizer, config.max_source_length, config.max_target_length)
val_dataset = AkkadianDataset(val_df, tokenizer, config.max_source_length, config.max_target_length)

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)



training_args = Seq2SeqTrainingArguments(
    output_dir=os.path.join(config.output_dir, "checkpoints"),
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=config.learning_rate,
    per_device_train_batch_size=config.batch_size,
    per_device_eval_batch_size=config.batch_size * 2,
    gradient_accumulation_steps=config.gradient_accumulation_steps,
    num_train_epochs=config.num_epochs,
    weight_decay=config.weight_decay,
    warmup_ratio=config.warmup_ratio,
    max_grad_norm=config.max_grad_norm,
    logging_dir=os.path.join(config.output_dir, "logs"),
    logging_steps=100,
    predict_with_generate=False,                # No compute_metrics to avoid library issues
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    fp16=True,
    dataloader_num_workers=2,
    report_to="none",
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
)

trainer.train()
trainer.save_model(os.path.join(config.output_dir, "final_model"))
tokenizer.save_pretrained(os.path.join(config.output_dir, "final_model"))



def run_inference(model, tokenizer, test_df, config):
    model.eval()
    test_texts = ["translate Akkadian to English: " + akk_preproc(x) for x in test_df['transliteration']]
    ids = test_df['id'].tolist()
    
    all_translations = []
    batch_size = config.batch_size * 2
    for i in tqdm(range(0, len(test_texts), batch_size)):
        batch = test_texts[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=config.max_source_length).to(config.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=config.max_target_length,
                num_beams=config.num_beams,
                length_penalty=config.length_penalty,
                early_stopping=config.early_stopping,
                no_repeat_ngram_size=config.no_repeat_ngram_size,
            )
        translations = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        all_translations.extend(translations)
    
    # Postprocess
    all_translations = [eng_preproc(t) for t in all_translations]
    return pd.DataFrame({"id": ids, "translation": all_translations})

submission = run_inference(model, tokenizer, test, config)
submission.to_csv(os.path.join(config.output_dir, "submission.csv"), index=False)
logger.info("Submission saved.")



def validate(model, tokenizer, val_df, config):
    model.eval()
    sources = ["translate Akkadian to English: " + akk_preproc(x) for x in val_df['transliteration']]
    references = [eng_preproc(x) for x in val_df['translation']]
    
    predictions = []
    batch_size = config.batch_size * 2
    for i in tqdm(range(0, len(sources), batch_size)):
        batch = sources[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=config.max_source_length).to(config.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=config.max_target_length, num_beams=config.num_beams)
        preds = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        predictions.extend(preds)
    
    bleu_score = bleu.compute(predictions=predictions, references=[[r] for r in references])
    chrf_score = chrf.compute(predictions=predictions, references=[[r] for r in references])
    geo_mean = (bleu_score['score'] * chrf_score['score']) ** 0.5
    logger.info(f"Validation BLEU: {bleu_score['score']:.2f}, chrF: {chrf_score['score']:.2f}, GeoMean: {geo_mean:.2f}")
    return geo_mean

validate(model, tokenizer, val_df, config)






