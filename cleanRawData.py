# =============================================================
# clean_raw_data.py
# =============================================================
# Run this ONCE if raw data got extra columns accidentally
# Keeps only the original 13 columns
#
# When to run:
#   - raw data shape is not (1200, 13)
#   - extra columns like text_length, positive_text etc. appeared
#
# How to run:
#   py clean_raw_data.py
# =============================================================

import pandas as pd
import os
import sys

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.append(ROOT)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# original 13 columns only
ORIGINAL_COLS = [
    'id',
    'journal_text',
    'ambience_type',
    'duration_min',
    'sleep_hours',
    'energy_level',
    'stress_level',
    'time_of_day',
    'previous_day_mood',
    'face_emotion_hint',
    'reflection_quality',
    'emotional_state',
    'intensity'
]

def clean_raw_data():
    import yaml
    config_path = os.path.join(ROOT, 'configs', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    raw_path = config['data']['raw_path']

    logger.info(f"Loading raw data from : {raw_path}")
    df = pd.read_csv(raw_path)
    logger.info(f"Shape before clean    : {df.shape}")

    # check if cleaning needed
    if df.shape[1] == 13:
        logger.info("Raw data already clean (13 columns) ✅")
        return

    # find extra columns
    extra_cols = [c for c in df.columns if c not in ORIGINAL_COLS]
    logger.warning(f"Extra columns found   : {extra_cols}")

    # keep only original 13
    df = df[ORIGINAL_COLS]
    logger.info(f"Shape after clean     : {df.shape}")

    # save back
    df.to_csv(raw_path, index=False)
    logger.info(f"Saved clean data to   : {raw_path} ✅")
    logger.info("Now run 02_feature_engineering.ipynb → Restart & Run All")


if __name__ == '__main__':
    print('\nCleaning raw data...\n')
    clean_raw_data()
    print('\nDone! Now run 02_feature_engineering.ipynb\n')