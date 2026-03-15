# # Processing Training Data
# 
# ref: https://www.kaggle.com/code/teruzuki061/akkadianfurtherdataprocessing



import pandas as pd



filepath = "/kaggle/input/deep-past-initiative-machine-translation/train.csv"
df = pd.read_csv(filepath)
df.head()



import re
class DataCleaner():
    def __init__(self, df, inplace=True):
        self.df = df
        self.inplace = inplace

    def _replace_gaps(self, text):
        if pd.isna(text): 
            return text
        
        text = re.sub(r'\[\.{3}(?:\s+\.{3})+\]\s+\.{3}(?:\s+\.{3})+', '<big_gap>', text)
        text = re.sub(r'\[\.{3}(?:\s+\.{3})+\]', '<big_gap>', text)
        text = re.sub(r'\.{3}(?:\s+\.{3})+', '<big_gap>', text)
    
        text = re.sub(r'\[x\]', '<gap>', text)
        text = re.sub(r' x ', ' <gap> ', text)
        text = re.sub(r'\[…\]', '<big_gap>', text)
        text = re.sub(r'\[\.\.\.\]', '<big_gap>', text)
        text = re.sub(r'…', '<big_gap>', text)
        text = re.sub(r'\.\.\.', '<big_gap>', text)
        text = re.sub(r'(x)+', '<gap>', text)
    
        return text

    def _clean_gaps(self, text):
      if pd.isna(text): 
            return text
      text = re.sub(r'<gap> x ', ' <gap> ', text)
      text = re.sub(r'x <gap>', ' <gap>', text)
      text = re.sub(r'<gap> <gap>', '<gap>', text)
      text = re.sub(r'(<gap> )+', r'\1', text)
      return text

    def _clean_transliteration(self, text):
    
        # 1. Remove specific single punctuation and symbols: !, ?, /, :, — (em dash)
        # Angle brackets < > are handled by the <.*?> pattern later.
        # The period '.' is handled specifically to keep periods between numbers.
        text = re.sub(r'[!?⁄:—]', '', text)
    
        # Remove periods that are not between two digits.
        # This handles the user's request:
        # - Periods between numbers (e.g., '0.83333') will be kept.
        # - Periods between letters (e.g., 'KÙ.BABBAR') will be removed.
        # - Periods at the end/start of words or standalone will be removed.
        text = re.sub(r'(?<!\d)\.(?!\d)', '', text)
        # 2. Remove patterns: < > (content inside), ˹ ˺ (content inside), [ ] (content inside)
        # The non-greedy quantifier `*?` ensures it matches the smallest possible string.
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'˹.*?˺', '', text)
        text = re.sub(r'\[.*?\]', '', text)
    
        # 3. Replace subscripted numbers with their non-subscripted counterparts
        subscript_map = {
            '₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4',
            '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9'
        }
        for sub, normal in subscript_map.items():
            text = text.replace(sub, normal)
    
        # Clean up any extra spaces that might result from removals (e.g., double spaces to single space)
        text = re.sub(r'\s+', ' ', text).strip()
    
        return text

        
    def clean_transliterations(self, colnames: list, df=None, inplace: bool=None):
        inplace = self.inplace if inplace is None else inplace
        df = self.df if df is None else df
        df = df.copy() if not inplace else df
        # check
        for colname in colnames:
            if not(colname in df.columns):
                raise valueError(
                    f"Column name \'{colname}\' not found in df.columns.\n"\
                    f"df.columns : {df.columns}"
                )
        # apply
        for colname in colnames:
            df[colname] = df[colname]\
                .apply(self._clean_transliteration)\
                .apply(self._replace_gaps)\
                .apply(self._clean_gaps)

        return df
        



data_cleaner = DataCleaner(df=df)
df = data_cleaner.clean_transliterations(['transliteration'])



print("Cleaned Akkadian column added to DataFrame.")

# Display a sample of original and cleaned text
df.head()



# df.to_csv("clean_train.csv")






