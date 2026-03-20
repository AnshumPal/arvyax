
# =============================================================
# WHY text_features.py?
# =============================================================
# Model cannot read raw text like "I felt calm today"
# This file converts journal_text into numbers using TF-IDF
#
# TF-IDF = Term Frequency × Inverse Document Frequency
#   - common words ("the", "a") → low score
#   - important words ("calm", "restless") → high score
#
# Output: 999 numeric columns from journal_text
# These columns feed directly into Brain 1 (emotion model)
# =============================================================

import os
import sys
import pandas as pd
import numpy as np
import joblib
import yaml

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..')
)
sys.path.append(ROOT)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# =============================================================
# LOAD CONFIG
# =============================================================

def load_config() -> dict:
    config_path = os.path.join(ROOT, 'configs', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# =============================================================
# BUILD TEXT FEATURES
# Two extra features added along with TF-IDF:
#   text_length   = how many words in journal_text
#   is_short_text = 1 if text_length < 10 else 0
#                   used by Brain 3 to penalize confidence
# =============================================================

def build_text_features(
    df: pd.DataFrame,
    mode: str = 'train',
    vectorizer=None
) -> tuple:
    """
    Converts journal_text into TF-IDF numeric features

    Args:
        df         : raw dataframe with journal_text column
        mode       : 'train' → fit + transform
                     'predict' → transform only (use saved vectorizer)
        vectorizer : pass saved vectorizer when mode='predict'

    Returns:
        tuple: (tfidf_df, vectorizer)
            tfidf_df   → dataframe with 999 tfidf columns
            vectorizer → fitted TfidfVectorizer (save this!)
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    config = load_config()

    max_features  = config['features']['text_max_features']
    ngram_range   = tuple(config['features']['text_ngram_range'])

    # clean text — fill any nulls
    texts = df['journal_text'].astype(str).fillna('unknown')

    # ==========================================================
    # STEP 1 — Add text_length and is_short_text
    # These are extra features DERIVED from journal_text
    # text_length   → model learns "short text = less reliable"
    # is_short_text → Brain 3 uses this to penalize confidence
    # ==========================================================

    short_threshold = config['thresholds']['short_text_length']

    text_length   = texts.apply(lambda x: len(x.split()))
    is_short_text = (text_length < short_threshold).astype(int)

    logger.info(f"text_length range    : {text_length.min()} - {text_length.max()}")
    logger.info(f"Short texts (<{short_threshold} words): {is_short_text.sum()} rows")

    # ==========================================================
    # STEP 2 — Apply TF-IDF
    # mode='train'   → fit vectorizer on training data
    # mode='predict' → use already fitted vectorizer
    # ==========================================================

    if mode == 'train':
        logger.info(f"Fitting TF-IDF | max_features={max_features} | ngram={ngram_range}")

        vectorizer = TfidfVectorizer(
            max_features = max_features,
            ngram_range  = ngram_range,
            stop_words   = 'english',
            min_df       = 2,
            strip_accents = 'unicode',
            lowercase    = True
        )
        tfidf_matrix = vectorizer.fit_transform(texts)

    elif mode == 'predict':
        if vectorizer is None:
            raise ValueError(
                "mode='predict' requires a fitted vectorizer.\n"
                "Load it with: joblib.load('models/tfidf_vectorizer.pkl')"
            )
        logger.info("Transforming text with saved vectorizer")
        tfidf_matrix = vectorizer.transform(texts)

    else:
        raise ValueError(f"mode must be 'train' or 'predict' — got '{mode}'")

    # ==========================================================
    # STEP 3 — Convert to DataFrame
    # Each word becomes one column: tfidf_calm, tfidf_restless...
    # ==========================================================

    tfidf_df = pd.DataFrame(
        tfidf_matrix.toarray(),
        columns=[f'tfidf_{w}' for w in vectorizer.get_feature_names_out()],
        index=df.index
    )

    # add derived features
    tfidf_df['text_length']   = text_length.values
    tfidf_df['is_short_text'] = is_short_text.values

    logger.info(f"TF-IDF shape         : {tfidf_df.shape}")
    logger.info(f"Actual vocab size     : {tfidf_matrix.shape[1]}")

    return tfidf_df, vectorizer


# =============================================================
# SAVE + LOAD VECTORIZER
# Train once → save → load for predictions
# =============================================================

def save_vectorizer(vectorizer, path: str = None):
    if path is None:
        path = os.path.join(ROOT, 'models', 'tfidf_vectorizer.pkl')
    joblib.dump(vectorizer, path)
    logger.info(f"Vectorizer saved → {path}")


def load_vectorizer(path: str = None):
    if path is None:
        path = os.path.join(ROOT, 'models', 'tfidf_vectorizer.pkl')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Vectorizer not found at {path}\n"
            f"Run train.py first to create it."
        )
    vectorizer = joblib.load(path)
    logger.info(f"Vectorizer loaded ← {path}")
    return vectorizer


# =============================================================
# QUICK TEST
# py src/features/text_features.py
# =============================================================

if __name__ == '__main__':
    from src.data.loader import load_raw_data

    print('\nTesting text_features.py...\n')

    df = load_raw_data()

    tfidf_df, vectorizer = build_text_features(df, mode='train')

    print(f'TF-IDF shape     : {tfidf_df.shape}')
    print(f'Vocab size       : {len(vectorizer.vocabulary_)}')
    print(f'text_length mean : {tfidf_df["text_length"].mean():.1f}')
    print(f'Short texts      : {tfidf_df["is_short_text"].sum()}')
    print(f'\nTop 10 words:')
    top_words = tfidf_df.drop(
        columns=["text_length", "is_short_text"]
    ).sum().sort_values(ascending=False).head(10)
    for word, score in top_words.items():
        print(f'  {word:<30} {score:.2f}')

    save_vectorizer(vectorizer)
    print('\nVectorizer saved ✅')