# =============================================================
# WHY meta_features.py?
# =============================================================
# Raw metadata columns cannot go directly into the model:
#   - sleep_hours has missing values (NaN)
#   - time_of_day is a string ("morning", "evening")
#   - ambience_type is a string ("forest", "ocean")
#
# This file:
#   1. Fills missing values
#   2. Encodes categorical strings to numbers
#   3. Returns clean numeric columns
#
# Output: 11 clean numeric columns ready for Brain 1
# =============================================================

import os
import sys
import json
import pandas as pd
import numpy as np

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..')
)
sys.path.append(ROOT)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# =============================================================
# ENCODING MAPS
# Exact same maps used in 02_feature_engineering.ipynb
# Saved to models/encoding_maps.json for predict.py
# =============================================================

ENCODING_MAPS = {

    # ordinal — order matters (vague < conflicted < clear)
    'reflection_quality': {
        'vague'     : 0,
        'conflicted': 1,
        'clear'     : 2
    },

    # ordinal — time order matters
    'time_of_day': {
        'early_morning': 0,
        'morning'      : 1,
        'afternoon'    : 2,
        'evening'      : 3,
        'night'        : 4
    },

    # label encode — no natural order
    'ambience_type': {
        'cafe'    : 0,
        'forest'  : 1,
        'mountain': 2,
        'ocean'   : 3,
        'rain'    : 4
    },

    # label encode — no natural order
    'previous_day_mood': {
        'calm'       : 0,
        'focused'    : 1,
        'mixed'      : 2,
        'neutral'    : 3,
        'overwhelmed': 4,
        'restless'   : 5
    },

    # label encode — noisy signal, low weight in Brain 3
    'face_emotion_hint': {
        'none'        : 0,
        'calm_face'   : 1,
        'happy_face'  : 2,
        'neutral_face': 3,
        'tense_face'  : 4,
        'tired_face'  : 5
    },

    # target encoding — emotional_state
    'emotional_state': {
        'calm'       : 0,
        'focused'    : 1,
        'mixed'      : 2,
        'neutral'    : 3,
        'overwhelmed': 4,
        'restless'   : 5
    }
}

# inverse map — for converting predictions back to labels
EMOTION_MAP_INV = {v: k for k, v in ENCODING_MAPS['emotional_state'].items()}


# =============================================================
# STEP 1 — FILL MISSING VALUES
# sleep_hours  → median  (numeric)
# previous_day_mood → mode  (categorical)
# face_emotion_hint → 'none' (already a valid category)
# =============================================================

def fill_missing(df: pd.DataFrame, mode: str = 'train') -> pd.DataFrame:
    """
    Handles missing values in metadata columns

    Args:
        df   : raw dataframe
        mode : 'train' → compute fill values from data
               'predict' → use fixed fill values

    Returns:
        pd.DataFrame with no missing values
    """
    df = df.copy()

    # sleep_hours → fill with median
    if df['sleep_hours'].isnull().any():
        if mode == 'train':
            fill_val = df['sleep_hours'].median()
        else:
            fill_val = 6.0  # median from training data
        df['sleep_hours'] = df['sleep_hours'].fillna(fill_val)
        logger.info(f"sleep_hours missing filled with {fill_val}")

    # previous_day_mood → fill with mode
    if 'previous_day_mood' in df.columns and df['previous_day_mood'].isnull().any():
        if mode == 'train':
            fill_val = df['previous_day_mood'].mode()[0]
        else:
            fill_val = 'mixed'  # mode from training data
        df['previous_day_mood'] = df['previous_day_mood'].fillna(fill_val)
        logger.info(f"previous_day_mood missing filled with '{fill_val}'")

    # face_emotion_hint → fill with 'none' (valid category)
    if 'face_emotion_hint' in df.columns and df['face_emotion_hint'].isnull().any():
        df['face_emotion_hint'] = df['face_emotion_hint'].fillna('none')
        logger.info("face_emotion_hint missing filled with 'none'")

    logger.info(f"Missing values after fill: {df.isnull().sum().sum()}")

    return df


# =============================================================
# STEP 2 — ENCODE CATEGORICAL COLUMNS
# Converts string categories to numbers
# Uses exact same maps as feature engineering notebook
# =============================================================

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encodes categorical columns to numeric

    Returns:
        pd.DataFrame with encoded columns added
        Original string columns kept for reference
    """
    df = df.copy()

    encode_cols = [
        'reflection_quality',
        'time_of_day',
        'ambience_type',
        'previous_day_mood',
        'face_emotion_hint'
    ]

    for col in encode_cols:
        if col not in df.columns:
            continue

        enc_col = f'{col}_enc'
        df[enc_col] = df[col].map(ENCODING_MAPS[col])

        # check for unmapped values
        unmapped = df[enc_col].isnull().sum()
        if unmapped > 0:
            logger.warning(f"{col} has {unmapped} unmapped values → filling with 0")
            df[enc_col] = df[enc_col].fillna(0)
        else:
            logger.info(f"{col} encoded ✅")

    return df


# =============================================================
# STEP 3 — BUILD FINAL METADATA FEATURE MATRIX
# Selects only the encoded numeric columns
# =============================================================

def build_meta_features(
    df: pd.DataFrame,
    mode: str = 'train'
) -> pd.DataFrame:
    """
    Runs all metadata preprocessing steps:
    1. Fill missing values
    2. Encode categoricals
    3. Return clean numeric feature matrix

    Args:
        df   : raw dataframe
        mode : 'train' or 'predict'

    Returns:
        pd.DataFrame: 11 clean numeric metadata columns
    """
    logger.info(f"Building metadata features | mode={mode}")

    # step 1 — fill missing
    df = fill_missing(df, mode=mode)

    # step 2 — encode categoricals
    df = encode_categoricals(df)

    # step 3 — select final metadata columns
    meta_cols = [
        'sleep_hours',
        'energy_level',
        'stress_level',
        'duration_min',
        'time_of_day_enc',
        'ambience_type_enc',
        'previous_day_mood_enc',
        'face_emotion_hint_enc',
        'reflection_quality_enc'
    ]

    meta_df = df[meta_cols].copy()

    logger.info(f"Metadata features shape : {meta_df.shape}")

    return meta_df


# =============================================================
# SAVE ENCODING MAPS
# predict.py loads these to encode test data same way
# =============================================================

def save_encoding_maps():
    path = os.path.join(ROOT, 'models', 'encoding_maps.json')
    with open(path, 'w') as f:
        json.dump(ENCODING_MAPS, f, indent=2)
    logger.info(f"Encoding maps saved → {path}")


# =============================================================
# QUICK TEST
# py src/features/meta_features.py
# =============================================================

if __name__ == '__main__':
    from src.data.loader import load_raw_data

    print('\nTesting meta_features.py...\n')

    df = load_raw_data()

    meta_df = build_meta_features(df, mode='train')

    print(f'\nMetadata features shape : {meta_df.shape}')
    print(f'Columns: {meta_df.columns.tolist()}')
    print(f'\nFirst 3 rows:')
    print(meta_df.head(3))
    print(f'\nMissing values: {meta_df.isnull().sum().sum()}')

    save_encoding_maps()
    print('\nEncoding maps saved ✅')