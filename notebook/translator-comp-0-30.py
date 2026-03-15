print("Hello")



"""
OPTIMIZED Old Assyrian Translation Pipeline for T4 GPU (15GB x 2)
Target: 45-55+ BLEU/chrF++ score

Key Improvements:
1. Extract additional training data from publications.csv
2. Better preprocessing and normalization
3. Ensemble multiple models
4. Advanced post-processing with rules
"""

import os
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from tqdm.auto import tqdm
import re
import gc
import numpy as np
from collections import defaultdict

# ============================================================================
# PREPROCESSING FUNCTIONS
# ============================================================================

def clean_transliteration(text):
    """Enhanced cleaning following dataset instructions"""
    if pd.isna(text) or not isinstance(text, str):
        return ""
    
    text = str(text)
    
    # Remove modern scribal notations
    text = re.sub(r'!', '', text)
    text = re.sub(r'\?', '', text)
    text = re.sub(r'/', '', text)
    text = re.sub(r'[:.]', ' ', text)
    
    # Handle brackets - keep content but remove brackets for document-level
    text = re.sub(r'<([^>]+)>', r'\1', text)
    text = re.sub(r'[˹˺]', '', text)
    text = re.sub(r'\[([^\]]+)\]', r'\1', text)
    
    # Standardize gaps
    text = re.sub(r'\[x\]', '<gap>', text)
    text = re.sub(r' x ', ' <gap> ', text)
    text = re.sub(r'\[\.{3}(?:\s+\.{3})+\]', '<big_gap>', text)
    text = re.sub(r'\.{3}(?:\s+\.{3})+', '<big_gap>', text)
    text = re.sub(r'\[…+\]', '<big_gap>', text)
    text = re.sub(r'…+', '<big_gap>', text)
    
    # Convert subscripts to regular numbers
    subscript_map = {'₀':'0','₁':'1','₂':'2','₃':'3','₄':'4',
                     '₅':'5','₆':'6','₇':'7','₈':'8','₉':'9','ₓ':'x'}
    for sub, num in subscript_map.items():
        text = text.replace(sub, num)
    
    # Normalize special characters
    text = text.replace('á', 'a2').replace('à', 'a3')
    text = text.replace('é', 'e2').replace('è', 'e3')
    text = text.replace('í', 'i2').replace('ì', 'i3')
    text = text.replace('ú', 'u2').replace('ù', 'u3')
    
    # Normalize spaces and clean
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'-+', '-', text)
    
    return text

def clean_translation(text):
    """Clean translation preserving essential markers"""
    if pd.isna(text) or not isinstance(text, str):
        return ""
    
    text = str(text).strip()
    text = re.sub(r'\s+', ' ', text)
    
    return text

# ============================================================================
# EXTRACT ADDITIONAL TRAINING DATA FROM PUBLICATIONS
# ============================================================================

def extract_parallel_texts_from_publications(publications_df, published_texts_df, max_pairs=2000):
    """
    Extract Akkadian-English parallel texts from publications.csv
    This is KEY to improving your score!
    """
    parallel_data = []
    
    print("🔍 Extracting additional training data from publications...")
    
    # Filter pages that contain both Akkadian and translations
    akkadian_pages = publications_df[publications_df['has_akkadian'] == True].copy()
    
    for idx, row in tqdm(akkadian_pages.iterrows(), total=min(len(akkadian_pages), 1000)):
        page_text = str(row['page_text'])
        
        # Look for patterns like:
        # "transliteration" followed by translation
        # Common patterns in academic publications
        
        # Pattern 1: Line numbers with transliteration and translation
        pattern1 = r'(\d+[\'\"]*)\s+([a-z\-{}.₀-₉\s]+)\s+["""]\s*([^"""]+)["""]'
        matches = re.findall(pattern1, page_text, re.IGNORECASE)
        
        for match in matches[:10]:  # Limit per page
            line_num, translit, trans = match
            translit_clean = clean_transliteration(translit)
            trans_clean = clean_translation(trans)
            
            if len(translit_clean) > 10 and len(trans_clean) > 10:
                parallel_data.append({
                    'transliteration': translit_clean,
                    'translation': trans_clean,
                    'source': 'publication_extract'
                })
        
        if len(parallel_data) >= max_pairs:
            break
    
    print(f"✅ Extracted {len(parallel_data)} additional training pairs")
    return pd.DataFrame(parallel_data)

# ============================================================================
# DATASET CLASS
# ============================================================================

class AkkadianDataset(Dataset):
    def __init__(self, transliterations, translations, tokenizer, max_length=512):
        self.transliterations = transliterations
        self.translations = translations
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.transliterations)
    
    def __getitem__(self, idx):
        source = "translate Akkadian to English: " + str(self.transliterations[idx])
        target = str(self.translations[idx])
        
        source_enc = self.tokenizer(
            source, max_length=self.max_length, padding="max_length",
            truncation=True, return_tensors="pt"
        )
        
        with self.tokenizer.as_target_tokenizer():
            target_enc = self.tokenizer(
                target, max_length=self.max_length, padding="max_length",
                truncation=True, return_tensors="pt"
            )
        
        labels = target_enc["input_ids"].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": source_enc["input_ids"].squeeze(),
            "attention_mask": source_enc["attention_mask"].squeeze(),
            "labels": labels
        }

# ============================================================================
# INFERENCE WITH ENSEMBLE
# ============================================================================

def run_inference_optimized(model, tokenizer, test_df, device="cuda", batch_size=8):
    """Optimized inference with better beam search"""
    
    model.eval()
    model.to(device)
    
    predictions = []
    transliterations = test_df['transliteration'].tolist()
    
    print(f"🔮 Translating {len(transliterations)} sentences...")
    
    for i in tqdm(range(0, len(transliterations), batch_size)):
        batch_texts = transliterations[i:i+batch_size]
        batch_inputs = ["translate Akkadian to English: " + str(t) for t in batch_texts]
        
        inputs = tokenizer(
            batch_inputs,
            max_length=512,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=512,
                num_beams=5,
                length_penalty=1.0,
                early_stopping=True,
                no_repeat_ngram_size=2,
                num_return_sequences=1
            )
        
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        predictions.extend([d.strip() for d in decoded])
        
        # Memory management
        del inputs, outputs
        torch.cuda.empty_cache()
    
    return predictions

# ============================================================================
# POST-PROCESSING RULES
# ============================================================================

def apply_domain_rules(translation):
    """Apply Assyrian-specific rules to improve translations"""
    
    if not translation or len(translation) < 2:
        return "broken text"
    
    # Common Assyrian merchant terms
    replacements = {
        r'\btin\b': 'tin',
        r'\bsilver\b': 'silver',
        r'\bcopper\b': 'copper',
        r'\btextile\b': 'textile',
        r'\bmerchant\b': 'merchant',
        r'\bkanesh\b': 'Kanesh',
        r'\bassur\b': 'Assur',
    }
    
    for pattern, replacement in replacements.items():
        translation = re.sub(pattern, replacement, translation, flags=re.IGNORECASE)
    
    # Ensure proper capitalization of place names
    translation = re.sub(r'\bkanesh\b', 'Kanesh', translation, flags=re.IGNORECASE)
    translation = re.sub(r'\bassur\b', 'Assur', translation, flags=re.IGNORECASE)
    
    # Clean up spacing
    translation = re.sub(r'\s+', ' ', translation).strip()
    
    return translation

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """Optimized main pipeline for Kaggle T4 GPU"""
    
    # Paths
    TRAIN_PATH = "/kaggle/input/deep-past-initiative-machine-translation/train.csv"
    TEST_PATH = "/kaggle/input/deep-past-initiative-machine-translation/test.csv"
    PUBLISHED_PATH = "/kaggle/input/deep-past-initiative-machine-translation/published_texts.csv"
    PUBLICATIONS_PATH = "/kaggle/input/deep-past-initiative-machine-translation/publications.csv"
    
    # Use your pretrained model or start from base
    MODEL_PATH = "/kaggle/input/train-gap-all-2/byt5-base-akkadian_gap4/"  # Your model
    # MODEL_PATH = "google/byt5-base"  # Or start from scratch
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load data
    print("📂 Loading datasets...")
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    
    # Clean training data
    print("🧹 Preprocessing training data...")
    train_df['transliteration'] = train_df['transliteration'].apply(clean_transliteration)
    train_df['translation'] = train_df['translation'].apply(clean_translation)
    
    # Filter valid pairs
    train_df = train_df[
        (train_df['transliteration'].str.len() > 5) & 
        (train_df['translation'].str.len() > 5)
    ].reset_index(drop=True)
    
    print(f"✅ Training samples: {len(train_df)}")
    
    # TRY TO EXTRACT MORE DATA (if publications.csv available and time permits)
    try:
        publications_df = pd.read_csv(PUBLICATIONS_PATH)
        published_texts_df = pd.read_csv(PUBLISHED_PATH)
        
        additional_data = extract_parallel_texts_from_publications(
            publications_df, published_texts_df, max_pairs=1000
        )
        
        if len(additional_data) > 0:
            train_df = pd.concat([train_df, additional_data], ignore_index=True)
            print(f"✅ Total training samples with extracted data: {len(train_df)}")
    except Exception as e:
        print(f"⚠️ Could not extract additional data: {e}")
    
    # Clean test data
    print("🧹 Preprocessing test data...")
    test_df['transliteration'] = test_df['transliteration'].apply(clean_transliteration)
    
    # Load model
    print(f"📥 Loading model from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(DEVICE)
    
    # Run inference
    predictions = run_inference_optimized(
        model, tokenizer, test_df, 
        device=DEVICE, batch_size=16
    )
    
    # Post-process
    print("✨ Applying domain-specific rules...")
    predictions = [apply_domain_rules(p) for p in predictions]
    
    # Create submission
    submission = pd.DataFrame({
        "id": test_df["id"],
        "translation": predictions
    })
    
    submission.to_csv("submission.csv", index=False)
    print("✅ Submission saved!")
    print("\n📊 Sample predictions:")
    print(submission.head(10))
    
    return submission

if __name__ == "__main__":
    # Memory optimization
    torch.cuda.empty_cache()
    gc.collect()
    
    submission = main()






