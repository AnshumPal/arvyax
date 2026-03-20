# =============================================================
# WHY train.py?
# =============================================================
# One command to train everything from scratch
#
# How to run:
#   py train.py
#
# What it does:
#   1. Loads raw training data
#   2. Validates data
#   3. Trains emotion model → saves emotion_model.pkl
#   4. Trains intensity model → saves intensity_model.pkl
#   5. Saves tfidf_vectorizer.pkl
#   6. Saves encoding_maps.json
#   7. Updates model_metadata.json
#
# After this run:
#   py predict.py → generates predictions.csv
# =============================================================

import os
import sys

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.append(ROOT)

from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_training():

    logger.info("=" * 55)
    logger.info("ARVYAX TRAINING PIPELINE")
    logger.info("=" * 55)

    # ==========================================================
    # STEP 1 — Load raw data
    # ==========================================================
    logger.info("Step 1: Loading raw training data...")
    from src.data.loader import load_raw_data
    df = load_raw_data()
    logger.info(f"Raw data shape: {df.shape} ✅")

    # ==========================================================
    # STEP 2 — Validate
    # ==========================================================
    logger.info("Step 2: Validating data...")
    from src.data.validator import validate_all
    validate_all(df, mode='train')

    # ==========================================================
    # STEP 3 — Save encoding maps
    # ==========================================================
    logger.info("Step 3: Saving encoding maps...")
    from src.features.meta_features import save_encoding_maps
    save_encoding_maps()

    # ==========================================================
    # STEP 4 — Train emotion model
    # Fits TF-IDF on train split → saves vectorizer
    # ==========================================================
    logger.info("Step 4: Training emotion model...")
    from src.brain1.emotion_model import (
        train_emotion_model,
        save_emotion_model
    )
    emotion_model, vectorizer, emotion_scores = train_emotion_model(df)
    save_emotion_model(emotion_model, vectorizer, emotion_scores)
    logger.info(f"Emotion model F1: {emotion_scores['f1_weighted']} ✅")

    # ==========================================================
    # STEP 5 — Train intensity model
    # Uses same vectorizer from emotion model
    # ==========================================================
    logger.info("Step 5: Training intensity model...")
    from src.brain1.intensity_model import (
        train_intensity_model,
        save_intensity_model
    )
    intensity_model, intensity_scores = train_intensity_model(
        df, vectorizer=vectorizer
    )
    save_intensity_model(intensity_model, intensity_scores)
    logger.info(f"Intensity model RMSE: {intensity_scores['rmse']} ✅")

    # ==========================================================
    # STEP 6 — Summary
    # ==========================================================
    logger.info("=" * 55)
    logger.info("TRAINING COMPLETE ✅")
    logger.info("=" * 55)
    logger.info(f"Emotion F1       : {emotion_scores['f1_weighted']}")
    logger.info(f"Emotion Accuracy : {emotion_scores['accuracy']}")
    logger.info(f"Intensity RMSE   : {intensity_scores['rmse']}")
    logger.info(f"Intensity MAE    : {intensity_scores['mae']}")
    logger.info("=" * 55)
    logger.info("Models saved in models/ folder")
    logger.info("Now run: py predict.py")
    logger.info("=" * 55)

    print("\n" + "=" * 55)
    print("TRAINING SUMMARY")
    print("=" * 55)
    print(f"Emotion F1       : {emotion_scores['f1_weighted']}")
    print(f"Emotion Accuracy : {emotion_scores['accuracy']}")
    print(f"Intensity RMSE   : {intensity_scores['rmse']}")
    print(f"Intensity MAE    : {intensity_scores['mae']}")
    print("=" * 55)
    print("All models saved ✅")
    print("Run: py predict.py → generates predictions.csv")
    print("=" * 55)


if __name__ == '__main__':
    run_training()