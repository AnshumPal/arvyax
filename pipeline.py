# =============================================================
# WHY pipeline.py?
# =============================================================
# This is the CONDUCTOR of the entire system
# It connects Brain 1 → Brain 2 → Brain 3 in order
#
# Flow:
#   Raw input row
#       ↓
#   Brain 1 → predicted_state + predicted_intensity + confidence
#       ↓
#   Brain 2 → what_to_do + when_to_do
#       ↓
#   Brain 3 → final_confidence + uncertain_flag + message
#       ↓
#   Final prediction row
#
# Used by:
#   train.py  → to build and save all models
#   predict.py→ to generate predictions.csv
# =============================================================

import os
import sys
import pandas as pd
import numpy as np
import joblib

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.append(ROOT)

from src.utils.logger import get_logger

# Brain 1
from src.brain1.emotion_model import (
    predict_emotion,
    load_emotion_model,
    build_features
)
from src.brain1.intensity_model import (
    predict_intensity,
    load_intensity_model
)

# Brain 2
from src.brain2.what_engine import decide_what
from src.brain2.when_engine import decide_when

# Brain 3
from src.brain3.contradiction import detect_contradiction
from src.brain3.confidence    import compute_confidence
from src.brain3.uncertain_flag import (
    compute_uncertain_flag,
    generate_message
)

logger = get_logger(__name__)


# =============================================================
# LOAD ALL MODELS
# =============================================================

def load_all_models():
    """
    Loads all saved models from models/ folder

    Returns:
        dict with emotion_model, intensity_model, vectorizer
    """
    logger.info("Loading all models...")

    models = {
        'emotion_model'  : load_emotion_model(),
        'intensity_model': load_intensity_model(),
        'vectorizer'     : joblib.load(
            os.path.join(ROOT, 'models', 'tfidf_vectorizer.pkl')
        )
    }

    logger.info("All models loaded ✅")
    return models


# =============================================================
# PREDICT SINGLE ROW
# =============================================================

def predict_single(row: dict, models: dict) -> dict:
    """
    Runs full pipeline on a single input row

    Args:
        row    : dict with all input columns
        models : loaded models dict

    Returns:
        dict with all prediction outputs
    """
    # convert to single-row dataframe
    df_row = pd.DataFrame([row])

    # ==========================================================
    # BRAIN 1 — Emotion + Intensity
    # ==========================================================

    # build features
    X, _ = build_features(
        df_row,
        mode       = 'predict',
        vectorizer = models['vectorizer']
    )

    # predict emotion
    states, em_confidences = predict_emotion(
        models['emotion_model'], X
    )
    predicted_state      = states[0]
    base_confidence      = float(em_confidences[0])

    # predict intensity
    intensities, _ = predict_intensity(
        models['intensity_model'], X
    )
    predicted_intensity = intensities[0]

    # ==========================================================
    # BRAIN 2 — What + When
    # ==========================================================

    what_to_do, _ = decide_what(
        predicted_emotion  = predicted_state,
        stress_level       = float(row.get('stress_level', 3)),
        energy_level       = float(row.get('energy_level', 3)),
        sleep_hours        = float(row.get('sleep_hours', 6)),
        predicted_intensity= predicted_intensity
    )

    when_to_do, _ = decide_when(
        time_of_day         = str(row.get('time_of_day', 'morning')),
        predicted_intensity = predicted_intensity,
        what_to_do          = what_to_do,
        stress_level        = float(row.get('stress_level', 3))
    )

    # ==========================================================
    # BRAIN 3 — Confidence + Uncertainty
    # ==========================================================

    # text features
    text        = str(row.get('journal_text', ''))
    text_length = len(text.split())

    # contradiction detection
    contra_flag, contra_score, _ = detect_contradiction(
        journal_text = text,
        stress_level = float(row.get('stress_level', 3)),
        sleep_hours  = float(row.get('sleep_hours', 6)),
        energy_level = float(row.get('energy_level', 3))
    )

    # adjusted confidence
    final_confidence = compute_confidence(
        base_confidence    = base_confidence,
        text_length        = text_length,
        reflection_quality = str(row.get('reflection_quality', 'clear')),
        face_emotion_hint  = str(row.get('face_emotion_hint', 'none')),
        contradiction_flag = contra_flag
    )

    # uncertain flag
    uncertain_flag, _ = compute_uncertain_flag(
        final_confidence   = final_confidence,
        contradiction_flag = contra_flag,
        text_length        = text_length,
        reflection_quality = str(row.get('reflection_quality', 'clear'))
    )

    # supportive message (bonus)
    message = generate_message(
        predicted_emotion = predicted_state,
        what_to_do        = what_to_do,
        when_to_do        = when_to_do,
        uncertain_flag    = uncertain_flag
    )

    return {
        'id'                 : row.get('id', ''),
        'predicted_state'    : predicted_state,
        'predicted_intensity': predicted_intensity,
        'confidence'         : round(final_confidence, 4),
        'uncertain_flag'     : uncertain_flag,
        'what_to_do'         : what_to_do,
        'when_to_do'         : when_to_do,
        'message'            : message
    }


# =============================================================
# PREDICT BATCH — Full DataFrame
# =============================================================

def predict_batch(df: pd.DataFrame, models: dict) -> pd.DataFrame:
    """
    Runs pipeline on entire dataframe

    Args:
        df     : raw test dataframe
        models : loaded models dict

    Returns:
        pd.DataFrame: predictions for all rows
    """
    logger.info(f"Running pipeline on {len(df)} rows...")

    results = []

    for i, (_, row) in enumerate(df.iterrows()):
        prediction = predict_single(row.to_dict(), models)
        results.append(prediction)

        if (i + 1) % 20 == 0:
            logger.info(f"Processed {i+1}/{len(df)} rows")

    predictions_df = pd.DataFrame(results)

    logger.info(f"Pipeline complete ✅ | {len(predictions_df)} predictions")
    logger.info(f"Uncertain flags    : {predictions_df['uncertain_flag'].sum()}")
    logger.info(f"Mean confidence    : {predictions_df['confidence'].mean():.4f}")

    return predictions_df


# =============================================================
# QUICK TEST
# =============================================================

if __name__ == '__main__':
    from src.data.loader import load_test_data

    print('\nTesting pipeline.py...\n')

    # load models
    models = load_all_models()

    # load test data
    df_test = load_test_data()

    print(f'Test data shape: {df_test.shape}')
    print(f'Running pipeline on first 5 rows...\n')

    # run on first 5 rows
    sample    = df_test.head(5)
    results   = predict_batch(sample, models)

    print('\nSample predictions:')
    print(results[[
        'id', 'predicted_state', 'predicted_intensity',
        'confidence', 'uncertain_flag', 'what_to_do', 'when_to_do'
    ]].to_string(index=False))

    print('\nSupportive messages:')
    for _, row in results.iterrows():
        print(f'\n  [{row["predicted_state"]}] → {row["what_to_do"]}')
        print(f'  {row["message"]}')