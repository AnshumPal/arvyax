# =============================================================
# WHY predict.py?
# =============================================================
# This is the FINAL step of the entire system
#
# What it does:
#   1. Loads all trained models
#   2. Loads test data (arvyax_test_inputs_120.csv)
#   3. Runs full pipeline on all 120 rows
#   4. Saves predictions.csv — the DELIVERABLE
#
# How to run:
#   py predict.py
#
# Output:
#   predictions.csv with columns:
#   id, predicted_state, predicted_intensity,
#   confidence, uncertain_flag, what_to_do, when_to_do
# =============================================================

import os
import sys
import pandas as pd

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.append(ROOT)

from src.utils.logger      import get_logger
from src.data.loader       import load_test_data, load_config
from src.data.validator    import validate_all
from pipeline              import load_all_models, predict_batch

logger = get_logger(__name__)


# =============================================================
# MAIN PREDICT FUNCTION
# =============================================================

def run_predictions():
    """
    Full prediction pipeline:
    1. Load models
    2. Load + validate test data
    3. Run pipeline on all rows
    4. Save predictions.csv
    """

    logger.info("=" * 55)
    logger.info("ARVYAX PREDICTION PIPELINE")
    logger.info("=" * 55)

    # ==========================================================
    # STEP 1 — Load all models
    # ==========================================================
    logger.info("Step 1: Loading models...")
    models = load_all_models()

    # ==========================================================
    # STEP 2 — Load test data
    # ==========================================================
    logger.info("Step 2: Loading test data...")
    df_test = load_test_data()
    logger.info(f"Test data shape: {df_test.shape}")

    # ==========================================================
    # STEP 3 — Validate test data
    # ==========================================================
    logger.info("Step 3: Validating test data...")
    validate_all(df_test, mode='test')

    # ==========================================================
    # STEP 4 — Run pipeline on all rows
    # ==========================================================
    logger.info("Step 4: Running pipeline...")
    predictions_df = predict_batch(df_test, models)

    # ==========================================================
    # STEP 5 — Keep only required columns
    # ==========================================================
    output_cols = [
        'id',
        'predicted_state',
        'predicted_intensity',
        'confidence',
        'uncertain_flag',
        'what_to_do',
        'when_to_do'
    ]
    predictions_df = predictions_df[output_cols]

    # ==========================================================
    # STEP 6 — Save predictions.csv
    # ==========================================================
    config      = load_config()
    output_path = config['output']['predictions_path']

    predictions_df.to_csv(output_path, index=False)

    logger.info("=" * 55)
    logger.info(f"predictions.csv saved → {output_path} ✅")
    logger.info(f"Total rows           : {len(predictions_df)}")
    logger.info(f"Uncertain flags      : {predictions_df['uncertain_flag'].sum()}")
    logger.info(f"Mean confidence      : {predictions_df['confidence'].mean():.4f}")
    logger.info("=" * 55)

    # ==========================================================
    # STEP 7 — Print summary
    # ==========================================================
    print('\n' + '=' * 55)
    print('PREDICTION SUMMARY')
    print('=' * 55)

    print(f'\nTotal predictions    : {len(predictions_df)}')
    print(f'Uncertain flags      : {predictions_df["uncertain_flag"].sum()}')
    print(f'Mean confidence      : {predictions_df["confidence"].mean():.4f}')

    print('\nEmotion Distribution:')
    emotion_counts = predictions_df['predicted_state'].value_counts()
    for emotion, count in emotion_counts.items():
        pct = count / len(predictions_df) * 100
        print(f'  {emotion:<12} : {count:>3} ({pct:.1f}%)')

    print('\nIntensity Distribution:')
    intensity_counts = predictions_df['predicted_intensity'].value_counts().sort_index()
    for intensity, count in intensity_counts.items():
        print(f'  Level {intensity} : {count:>3} rows')

    print('\nWhat to Do Distribution:')
    what_counts = predictions_df['what_to_do'].value_counts()
    for action, count in what_counts.items():
        print(f'  {action:<15} : {count:>3}')

    print('\nWhen to Do Distribution:')
    when_counts = predictions_df['when_to_do'].value_counts()
    for timing, count in when_counts.items():
        print(f'  {timing:<18} : {count:>3}')

    print(f'\nFirst 10 predictions:')
    print(predictions_df.head(10).to_string(index=False))

    print(f'\npredictions.csv saved ✅')

    return predictions_df


# =============================================================
# RUN
# =============================================================

if __name__ == '__main__':
    run_predictions()