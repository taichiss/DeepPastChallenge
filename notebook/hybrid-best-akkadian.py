# # Exact 34.8 Approach
# 
# **Based on lb-34-9 analysis:**
# - Model A: final-byt5
# - Model B: byt5-akkadian-mbr (try all versions)
# - 4 beam + 2 sample per model
# - Cross-model MBR selection
# - BF16 AMP
# 
# **Expected: 34.3-34.9**



import os
os.environ['TOKENIZERS_PARALLELISM'] = 'true'

import re, warnings, logging
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm.auto import tqdm
import sacrebleu

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')



# Config - exact from 34.8
TEST_PATH = '/kaggle/input/deep-past-initiative-machine-translation/test.csv'
OUTPUT_DIR = '/kaggle/working/'

# Two models
MODEL_A = '/kaggle/input/final-byt5/byt5-akkadian-optimized-34x'
MODEL_B = '/kaggle/input/models/mattiaangeli/byt5-akkadian-mbr/pytorch/default/6'  # Try v6 first

# MBR params (exact from 34.8)
NUM_BEAM_CANDS = 4
NUM_SAMPLE_CANDS = 2
NUM_BEAMS = 8
TOP_P = 0.9
TEMPERATURE = 0.7
LENGTH_PENALTY = 1.3
MAX_NEW_TOKENS = 512
MBR_POOL_CAP = 32

Path(OUTPUT_DIR).mkdir(exist_ok=True, parents=True)
logger.info(f'Model A: {MODEL_A}')
logger.info(f'Model B: {MODEL_B}')
logger.info(f'MBR: beam×{NUM_BEAM_CANDS} + sample×{NUM_SAMPLE_CANDS} per model')



# Helpers
def preprocess(texts):
    s = pd.Series(texts).fillna('').astype(str)
    s = s.str.replace(re.compile(r'(\.{3,}|…+|——)'), '<big_gap>', regex=True)
    s = s.str.replace(re.compile(r'(xx+|\s+x\s+)'), '<gap>', regex=True)
    return s.tolist()

def postprocess(text):
    if not text or not text.strip():
        return 'The tablet contains fragmentary text.'
    t = text.strip()
    t = t.translate(str.maketrans('ḫḪ₀₁₂₃₄₅₆₇₈₉', 'hH0123456789'))
    t = re.sub(r'\s+', ' ', t).strip()
    if t and t[0].islower(): t = t[0].upper() + t[1:]
    if t and t[-1] not in '.!?': t = t + '.'
    return t

def chrfpp_sim(h, r):
    try: return sacrebleu.sentence_chrf(h, [r], word_order=2).score
    except: return 0.0

def mbr_pick(cands, cap=32):
    seen = set()
    unique = [c.strip() for c in cands if c and c.strip() and c.strip() not in seen and not seen.add(c.strip())]
    if not unique: return ''
    if len(unique) == 1: return unique[0]
    unique = unique[:cap]
    n = len(unique)
    best_i, best_s = 0, -1e9
    for i in range(n):
        s = sum(chrfpp_sim(unique[i], unique[j]) for j in range(n) if i != j) / max(1, n - 1)
        if s > best_s: best_s, best_i = s, i
    return unique[best_i]

logger.info('Helpers ready')



# Load data
test_df = pd.read_csv(TEST_PATH)
correct_ids = test_df['id'].tolist()
preprocessed = preprocess(test_df['transliteration'].tolist())
inputs = ['translate Akkadian to English: ' + t for t in preprocessed]
logger.info(f'Test samples: {len(test_df)}')

all_cands = {sid: [] for sid in correct_ids}



# MODEL A
logger.info('='*60)
logger.info('MODEL A: final-byt5')
logger.info('='*60)

modelA = AutoModelForSeq2SeqLM.from_pretrained(MODEL_A).to(device).eval()
tokenizerA = AutoTokenizer.from_pretrained(MODEL_A)
logger.info(f'Loaded: {sum(p.numel() for p in modelA.parameters()):,} params')

with torch.inference_mode():
    for sid, inp in tqdm(zip(correct_ids, inputs), total=len(inputs), desc='Model A'):
        try:
            tok = tokenizerA(inp, return_tensors='pt', max_length=512, truncation=True).to(device)
            
            # Beam candidates
            beam_out = modelA.generate(
                input_ids=tok.input_ids, attention_mask=tok.attention_mask,
                do_sample=False, num_beams=NUM_BEAMS, num_return_sequences=NUM_BEAM_CANDS,
                length_penalty=LENGTH_PENALTY, max_new_tokens=MAX_NEW_TOKENS,
                early_stopping=True, use_cache=True,
            )
            beam_texts = tokenizerA.batch_decode(beam_out, skip_special_tokens=True)
            
            # Sample candidates
            sample_out = modelA.generate(
                input_ids=tok.input_ids, attention_mask=tok.attention_mask,
                do_sample=True, num_beams=1, num_return_sequences=NUM_SAMPLE_CANDS,
                top_p=TOP_P, temperature=TEMPERATURE, max_new_tokens=MAX_NEW_TOKENS,
                use_cache=True,
            )
            sample_texts = tokenizerA.batch_decode(sample_out, skip_special_tokens=True)
            
            all_cands[sid].extend(beam_texts + sample_texts)
        except Exception as e:
            logger.error(f'Error {sid}: {e}')

del modelA, tokenizerA
if torch.cuda.is_available(): torch.cuda.empty_cache()
logger.info('Model A complete')



# MODEL B
logger.info('='*60)
logger.info('MODEL B: byt5-akkadian-mbr')
logger.info('='*60)

modelB = AutoModelForSeq2SeqLM.from_pretrained(MODEL_B).to(device).eval()
tokenizerB = AutoTokenizer.from_pretrained(MODEL_B)
logger.info(f'Loaded: {sum(p.numel() for p in modelB.parameters()):,} params')

with torch.inference_mode():
    for sid, inp in tqdm(zip(correct_ids, inputs), total=len(inputs), desc='Model B'):
        try:
            tok = tokenizerB(inp, return_tensors='pt', max_length=512, truncation=True).to(device)
            
            # Beam candidates
            beam_out = modelB.generate(
                input_ids=tok.input_ids, attention_mask=tok.attention_mask,
                do_sample=False, num_beams=NUM_BEAMS, num_return_sequences=NUM_BEAM_CANDS,
                length_penalty=LENGTH_PENALTY, max_new_tokens=MAX_NEW_TOKENS,
                early_stopping=True, use_cache=True,
            )
            beam_texts = tokenizerB.batch_decode(beam_out, skip_special_tokens=True)
            
            # Sample candidates
            sample_out = modelB.generate(
                input_ids=tok.input_ids, attention_mask=tok.attention_mask,
                do_sample=True, num_beams=1, num_return_sequences=NUM_SAMPLE_CANDS,
                top_p=TOP_P, temperature=TEMPERATURE, max_new_tokens=MAX_NEW_TOKENS,
                use_cache=True,
            )
            sample_texts = tokenizerB.batch_decode(sample_out, skip_special_tokens=True)
            
            all_cands[sid].extend(beam_texts + sample_texts)
        except Exception as e:
            logger.error(f'Error {sid}: {e}')

del modelB, tokenizerB
if torch.cuda.is_available(): torch.cuda.empty_cache()
logger.info('Model B complete')



# MBR SELECTION
logger.info('='*60)
logger.info('MBR SELECTION')
logger.info('='*60)

final = []
for sid in tqdm(correct_ids, desc='MBR + postproc'):
    cands = all_cands[sid]
    if not cands:
        final.append('')
        continue
    # MBR
    best = mbr_pick(cands, cap=MBR_POOL_CAP)
    # Postprocess
    best = postprocess(best)
    final.append(best)

logger.info('MBR complete')



# SAVE
submission = pd.DataFrame({'id': correct_ids, 'translation': final})
assert len(submission) == len(correct_ids)
assert submission['id'].tolist() == correct_ids

empty = submission['translation'].str.strip().eq('').sum()
submission.to_csv(Path(OUTPUT_DIR) / 'submission.csv', index=False)

print('\n' + '='*60)
print('EXACT 34.8 APPROACH')
print('='*60)
print(f'Model A:         final-byt5')
print(f'Model B:         byt5-akkadian-mbr v6')
print(f'Total:           {len(submission)}')
print(f'Empty:           {empty}')
print(f'Avg length:      {submission["translation"].str.len().mean():.1f}')
print(f'\nMBR params:')
print(f'  Per model:     {NUM_BEAM_CANDS} beam + {NUM_SAMPLE_CANDS} sample')
print(f'  Total pool:    ~{(NUM_BEAM_CANDS + NUM_SAMPLE_CANDS) * 2} candidates')
print(f'  LP:            {LENGTH_PENALTY}')
print(f'  Pool cap:      {MBR_POOL_CAP}')
print(f'\nBased on:      lb-34-9 (scores 34.8)')
print(f'Expected:      34.3-34.9')
print('='*60)
print(submission.head(3))


