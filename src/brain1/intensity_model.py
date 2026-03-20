# =============================================================
# WHY intensity_model.py?
# =============================================================
# Brain 1 — Part B
# Predicts HOW STRONG the emotion is (1-5 scale)
#
# Model Decision:
#   Initially tried XGBRegressor → predicted 3 for everything
#   (model defaulted to mean when signal was weak)
#
#   Fixed to XGBClassifier treating 1-5 as 5 classes
#   → better separation between intensity levels
#
# This is documented in error analysis as a key finding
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
# LOAD CONFIG
# =============================================================

def load_config() -> dict:
    config_path = os.path.join(ROOT, 'configs', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# =============================================================
# TRAIN INTENSITY MODEL
# =============================================================

def train_intensity_model(df: pd.DataFrame, vectorizer=None):
    """
    Trains XGBClassifier on intensity (1-5 as 5 classes)

    Args:
        df         : raw dataframe
        vectorizer : fitted vectorizer from emotion_model

    Returns:
        model, scores
    """
    from xgboost import XGBClassifier
    from sklearn.model_selection import train_test_split
    from src.brain1.emotion_model import build_features

    config = load_config()
    params = config['model']['intensity']

    # target — shift to 0-4 for XGBoost classifier
    # (XGBoost needs classes starting from 0)
    y = df['intensity'] - 1  # 1-5 → 0-4

    # ==========================================================
    # STEP 1 — SPLIT FIRST
    # ==========================================================
    train_idx, val_idx = train_test_split(
        df.index,
        test_size    = 0.2,
        random_state = 42,
        stratify     = df['emotional_state'].map({
            'calm': 0, 'focused': 1, 'mixed': 2,
            'neutral': 3, 'overwhelmed': 4, 'restless': 5
        })
    )

    df_train = df.loc[train_idx]
    df_val   = df.loc[val_idx]
    y_train  = y.loc[train_idx]
    y_val    = y.loc[val_idx]

    logger.info(f"Train: {len(df_train)} | Val: {len(df_val)}")

    # ==========================================================
    # STEP 2 — USE SAME VECTORIZER as emotion model
    # ==========================================================
    if vectorizer is None:
        vec_path = os.path.join(ROOT, 'models', 'tfidf_vectorizer.pkl')
        if os.path.exists(vec_path):
            vectorizer = joblib.load(vec_path)
            logger.info("Loaded saved vectorizer ✅")

    X_train, _ = build_features(
        df_train, mode='predict', vectorizer=vectorizer
    )
    X_val, _   = build_features(
        df_val, mode='predict', vectorizer=vectorizer
    )

    logger.info(f"Feature matrix | train={X_train.shape} | val={X_val.shape}")

    # ==========================================================
    # STEP 3 — TRAIN AS CLASSIFIER (5 classes: 0-4)
    # ==========================================================
    logger.info("Training intensity as CLASSIFICATION (5 classes: 1-5)")

    model = XGBClassifier(
        n_estimators  = params['n_estimators'],
        max_depth     = params['max_depth'],
        learning_rate = params['learning_rate'],
        eval_metric   = 'mlogloss',
        random_state  = 42,
        n_jobs        = -1
    )

    model.fit(X_train, y_train)
    logger.info("Intensity model trained ✅")

    # ==========================================================
    # STEP 4 — EVALUATE
    # ==========================================================
    scores = evaluate_intensity_model(model, X_val, y_val)

    return model, scores


# =============================================================
# PREDICT INTENSITY
# =============================================================

def predict_intensity(model, X: pd.DataFrame) -> tuple:
    """
    Predicts intensity 1-5

    Returns:
        predicted_intensities : list of ints 1-5
        intensity_confidence  : list of floats 0-1
    """
    # predict class (0-4) → shift back to 1-5
    y_pred_encoded = model.predict(X)
    y_pred_final   = y_pred_encoded + 1  # 0-4 → 1-5

    # confidence = max probability
    y_pred_proba = model.predict_proba(X)
    confidence   = y_pred_proba.max(axis=1)

    logger.info(f"Intensity predictions done | samples={len(X)}")
    logger.info(f"Mean predicted intensity   : {y_pred_final.mean():.2f}")
    logger.info(f"Mean confidence            : {confidence.mean():.4f}")

    return y_pred_final.tolist(), confidence.tolist()


# =============================================================
# EVALUATE
# =============================================================

def evaluate_intensity_model(model, X_val, y_val) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.metrics import mean_absolute_error

    y_pred    = model.predict(X_val)
    acc       = accuracy_score(y_val, y_pred)
    f1        = f1_score(y_val, y_pred, average='weighted')

    # MAE in original 1-5 scale
    mae = mean_absolute_error(y_val + 1, y_pred + 1)

    scores = {
        'accuracy'   : round(acc, 4),
        'f1_weighted': round(f1, 4),
        'mae'        : round(mae, 4)
    }

    logger.info("Intensity Model Evaluation:")
    logger.info(f"  Accuracy      : {scores['accuracy']}")
    logger.info(f"  F1 (weighted) : {scores['f1_weighted']}")
    logger.info(f"  MAE           : {scores['mae']}")

    return scores


# =============================================================
# SAVE + LOAD
# =============================================================

def save_intensity_model(model, scores: dict = None):
    model_path = os.path.join(ROOT, 'models', 'intensity_model.pkl')
    joblib.dump(model, model_path)
    logger.info(f"Intensity model saved → {model_path}")

    if scores:
        meta_path = os.path.join(ROOT, 'models', 'model_metadata.json')
        with open(meta_path, 'r') as f:
            metadata = json.load(f)

        metadata['intensity_model'].update({
            'trained_on': str(date.today()),
            'accuracy'  : scores.get('accuracy'),
            'f1'        : scores.get('f1_weighted'),
            'mae'       : scores.get('mae'),
            'note'      : 'Classification approach — 5 classes (1-5)'
        })

        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info("model_metadata.json updated ✅")


def load_intensity_model(path: str = None):
    if path is None:
        path = os.path.join(ROOT, 'models', 'intensity_model.pkl')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found: {path}\nRun train.py first"
        )
    model = joblib.load(path)
    logger.info(f"Intensity model loaded ← {path}")
    return model


# =============================================================
# QUICK TEST
# py src/brain1/intensity_model.py
# =============================================================

if __name__ == '__main__':
    from src.data.loader import load_raw_data

    print('\nTesting intensity_model.py...\n')

    df = load_raw_data()

    # train
    model, scores = train_intensity_model(df)

    # sample predictions
    import joblib
    from src.brain1.emotion_model import build_features

    vec      = joblib.load(os.path.join(ROOT, 'models', 'tfidf_vectorizer.pkl'))
    sample   = df.head(5)
    X_sample, _ = build_features(sample, mode='predict', vectorizer=vec)

    intensities, confs = predict_intensity(model, X_sample)
    true_vals = sample['intensity'].tolist()

    print('\nSample predictions:')
    for i, (pred, true, conf) in enumerate(
        zip(intensities, true_vals, confs)
    ):
        match = '✅' if pred == true else '❌'
        print(f'  Row {i+1}: pred={pred} true={true} conf={conf:.4f} {match}')

    save_intensity_model(model, scores)
    print('\nAll saved ✅')