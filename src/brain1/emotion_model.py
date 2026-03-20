# =============================================================
# WHY emotion_model.py?
# =============================================================
# This is Brain 1 — Part A
# It predicts WHAT emotion the user is feeling
#
# Input  : RAW dataframe (not processed features.csv)
# Output : predicted_state + confidence score
#
# IMPORTANT FIX — Data Leakage Prevention:
#   OLD approach (WRONG):
#     fit TF-IDF on ALL data → then split → inflated 0.975 F1
#   NEW approach (CORRECT):
#     split FIRST → fit TF-IDF on TRAIN only → honest 0.63+ F1
#
# 6 possible emotions:
#   calm, focused, mixed, neutral, overwhelmed, restless
# =============================================================

import os
import sys
import json
import pandas as pd
import numpy as np
import joblib
import yaml
from datetime import date

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..')
)
sys.path.append(ROOT)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# =============================================================
# EMOTION MAPS
# =============================================================

EMOTION_MAP = {
    'calm'       : 0,
    'focused'    : 1,
    'mixed'      : 2,
    'neutral'    : 3,
    'overwhelmed': 4,
    'restless'   : 5
}

EMOTION_MAP_INV = {v: k for k, v in EMOTION_MAP.items()}


# =============================================================
# LOAD CONFIG
# =============================================================

def load_config() -> dict:
    config_path = os.path.join(ROOT, 'configs', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# =============================================================
# BUILD FEATURE MATRIX — CORRECT WAY
# Split first → fit TF-IDF on train only → no data leakage
# =============================================================

def build_features(df: pd.DataFrame, mode: str = 'train', vectorizer=None):
    """
    Builds feature matrix correctly:
    - mode='train'   → fits TF-IDF on train data only
    - mode='predict' → transforms using saved vectorizer

    Args:
        df         : raw dataframe
        mode       : 'train' or 'predict'
        vectorizer : pass saved vectorizer for predict mode

    Returns:
        X          : feature matrix
        vectorizer : fitted vectorizer (save this!)
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from src.features.meta_features import build_meta_features

    config        = load_config()
    max_features  = config['features']['text_max_features']
    ngram_range   = tuple(config['features']['text_ngram_range'])
    short_thresh  = config['thresholds']['short_text_length']

    # text derived features
    texts         = df['journal_text'].astype(str).fillna('unknown')
    text_length   = texts.apply(lambda x: len(x.split()))
    is_short_text = (text_length < short_thresh).astype(int)

    # metadata features
    meta_df = build_meta_features(df, mode=mode)

    # TF-IDF
    if mode == 'train':
        vectorizer = TfidfVectorizer(
            max_features  = max_features,
            ngram_range   = ngram_range,
            stop_words    = 'english',
            min_df        = 2,
            strip_accents = 'unicode',
            lowercase     = True
        )
        tfidf_matrix = vectorizer.fit_transform(texts)
        logger.info(f"TF-IDF fitted on train | vocab={tfidf_matrix.shape[1]}")

    else:
        if vectorizer is None:
            vectorizer = joblib.load(
                os.path.join(ROOT, 'models', 'tfidf_vectorizer.pkl')
            )
        tfidf_matrix = vectorizer.transform(texts)
        logger.info(f"TF-IDF transformed | vocab={tfidf_matrix.shape[1]}")

    tfidf_df = pd.DataFrame(
        tfidf_matrix.toarray(),
        columns=[f'tfidf_{w}' for w in vectorizer.get_feature_names_out()],
        index=df.index
    )

    # combine all features
    X = pd.concat([
        meta_df.reset_index(drop=True),
        tfidf_df.reset_index(drop=True),
        pd.Series(text_length.values,   name='text_length'),
        pd.Series(is_short_text.values, name='is_short_text')
    ], axis=1)

    return X, vectorizer


# =============================================================
# TRAIN EMOTION MODEL — CORRECT PIPELINE
# =============================================================

def train_emotion_model(df: pd.DataFrame):
    """
    Full correct pipeline:
    1. Encode target
    2. Split FIRST
    3. Fit TF-IDF on TRAIN only
    4. Train XGBoost
    5. Evaluate on val

    Args:
        df : raw dataframe with all 13 columns

    Returns:
        model, vectorizer, scores
    """
    from xgboost import XGBClassifier
    from sklearn.model_selection import train_test_split

    config = load_config()
    params = config['model']['emotion']

    # encode target
    y = df['emotional_state'].map(EMOTION_MAP)

    # ==========================================================
    # STEP 1 — SPLIT FIRST (prevents data leakage)
    # ==========================================================
    train_idx, val_idx = train_test_split(
        df.index,
        test_size    = 0.2,
        random_state = 42,
        stratify     = y
    )

    df_train = df.loc[train_idx]
    df_val   = df.loc[val_idx]
    y_train  = y.loc[train_idx]
    y_val    = y.loc[val_idx]

    logger.info(f"Train: {len(df_train)} | Val: {len(df_val)}")

    # ==========================================================
    # STEP 2 — FIT TFIDF ON TRAIN ONLY
    # ==========================================================
    X_train, vectorizer = build_features(df_train, mode='train')
    X_val,   _          = build_features(df_val,   mode='predict',
                                          vectorizer=vectorizer)

    logger.info(f"Feature matrix | train={X_train.shape} | val={X_val.shape}")

    # ==========================================================
    # STEP 3 — TRAIN MODEL
    # ==========================================================
    logger.info(f"Training emotion model | params={params}")

    model = XGBClassifier(
        n_estimators  = params['n_estimators'],
        max_depth     = params['max_depth'],
        learning_rate = params['learning_rate'],
        eval_metric   = params['eval_metric'],
        random_state  = 42,
        n_jobs        = -1
    )

    model.fit(X_train, y_train)
    logger.info("Emotion model trained ✅")

    # ==========================================================
    # STEP 4 — EVALUATE ON VAL
    # ==========================================================
    scores = evaluate_emotion_model(model, X_val, y_val)

    return model, vectorizer, scores


# =============================================================
# PREDICT EMOTION
# =============================================================

def predict_emotion(model, X: pd.DataFrame) -> tuple:
    """
    Predicts emotional state + confidence

    Returns:
        predicted_states : list of emotion strings
        confidences      : list of floats 0-1
    """
    y_pred_encoded = model.predict(X)
    y_pred_proba   = model.predict_proba(X)
    confidences    = y_pred_proba.max(axis=1)
    predicted_states = [EMOTION_MAP_INV[p] for p in y_pred_encoded]

    logger.info(f"Predictions done | samples={len(X)}")
    logger.info(f"Mean confidence  : {confidences.mean():.4f}")

    return predicted_states, confidences


# =============================================================
# EVALUATE
# =============================================================

def evaluate_emotion_model(model, X_val, y_val) -> dict:
    from sklearn.metrics import f1_score, accuracy_score

    y_pred = model.predict(X_val)
    f1     = f1_score(y_val, y_pred, average='weighted')
    acc    = accuracy_score(y_val, y_pred)

    scores = {
        'f1_weighted': round(f1, 4),
        'accuracy'   : round(acc, 4)
    }

    logger.info(f"Emotion Model Evaluation:")
    logger.info(f"  F1 (weighted) : {scores['f1_weighted']}")
    logger.info(f"  Accuracy      : {scores['accuracy']}")

    return scores


# =============================================================
# SAVE + LOAD
# =============================================================

def save_emotion_model(model, vectorizer, scores: dict = None):
    # save model
    model_path = os.path.join(ROOT, 'models', 'emotion_model.pkl')
    joblib.dump(model, model_path)
    logger.info(f"Emotion model saved → {model_path}")

    # save vectorizer
    vec_path = os.path.join(ROOT, 'models', 'tfidf_vectorizer.pkl')
    joblib.dump(vectorizer, vec_path)
    logger.info(f"Vectorizer saved    → {vec_path}")

    # update metadata
    if scores:
        meta_path = os.path.join(ROOT, 'models', 'model_metadata.json')
        with open(meta_path, 'r') as f:
            metadata = json.load(f)

        metadata['emotion_model'].update({
            'trained_on'   : str(date.today()),
            'f1_score'     : scores.get('f1_weighted'),
            'accuracy'     : scores.get('accuracy'),
            'classes'      : list(EMOTION_MAP.keys()),
            'note'         : 'TF-IDF fit on train only — no data leakage'
        })

        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info("model_metadata.json updated ✅")


def load_emotion_model(path: str = None):
    if path is None:
        path = os.path.join(ROOT, 'models', 'emotion_model.pkl')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found: {path}\nRun train.py first"
        )
    model = joblib.load(path)
    logger.info(f"Emotion model loaded ← {path}")
    return model


# =============================================================
# QUICK TEST
# py src/brain1/emotion_model.py
# =============================================================

if __name__ == '__main__':
    from src.data.loader import load_raw_data

    print('\nTesting emotion_model.py — correct pipeline...\n')

    # load RAW data (not features.csv)
    df = load_raw_data()

    # train with correct pipeline
    model, vectorizer, scores = train_emotion_model(df)

    # sample predictions
    sample = df.head(5)
    X_sample, _ = build_features(
        sample, mode='predict', vectorizer=vectorizer
    )
    states, confs = predict_emotion(model, X_sample)

    print('\nSample predictions:')
    for i, (state, conf) in enumerate(zip(states, confs)):
        true = sample.iloc[i]['emotional_state']
        match = '✅' if state == true else '❌'
        print(f'  Row {i+1}: pred={state:<12} true={true:<12} conf={conf:.4f} {match}')

    # save
    save_emotion_model(model, vectorizer, scores)
    print('\nAll saved ✅')