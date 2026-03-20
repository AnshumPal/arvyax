# CHECK 1 — Schema Validation
# train = 13 columns, test = 11 columns

# CHECK 2 — Missing Values
# sleep=7, mood=15, face=123 → warning

# CHECK 3 — Target Columns
# emotional_state + intensity → train only

# CHECK 4 — Categorical Values
# "beach" in ambience → warning ❌

# CHECK 5 — Numeric Ranges
# sleep 3-9, energy 1-5, stress 1-5



import os
import sys
import pandas as pd

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..')
)
sys.path.append(ROOT)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# =============================================================
# EXPECTED COLUMNS
# =============================================================

# training data must have all 13 columns
REQUIRED_TRAIN_COLS = [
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
    'emotional_state',    # target
    'intensity'           # target
]

# test data has no labels — 11 columns only
REQUIRED_TEST_COLS = [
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
    'reflection_quality'
]

# target columns — must exist in training data
TARGET_COLS = ['emotional_state', 'intensity']

# valid values for categorical columns
VALID_VALUES = {
    'ambience_type'     : ['forest', 'ocean', 'mountain', 'rain', 'cafe'],
    'time_of_day'       : ['morning', 'afternoon', 'evening',
                           'night', 'early_morning'],
    'reflection_quality': ['clear', 'vague', 'conflicted'],
    'emotional_state'   : ['calm', 'focused', 'mixed',
                           'neutral', 'overwhelmed', 'restless'],
}


# =============================================================
# VALIDATE SCHEMA — check all columns exist
# =============================================================

def validate_schema(df: pd.DataFrame, mode: str = 'train') -> bool:
    """
    Checks if all required columns are present

    Args:
        df   : dataframe to validate
        mode : 'train' or 'test'

    Returns:
        True if valid, raises ValueError if not
    """
    required = REQUIRED_TRAIN_COLS if mode == 'train' else REQUIRED_TEST_COLS

    missing_cols = [c for c in required if c not in df.columns]

    if missing_cols:
        logger.error(f"Missing columns : {missing_cols}")
        raise ValueError(
            f"\nMissing columns in {mode} data: {missing_cols}\n"
            f"Expected: {required}"
        )

    logger.info(f"Schema valid | mode={mode} | columns={len(df.columns)} ✅")
    return True


# =============================================================
# VALIDATE MISSING VALUES — check how many nulls
# =============================================================

def validate_missing(df: pd.DataFrame) -> dict:
    """
    Reports missing values per column

    Returns:
        dict of column → missing count
    """
    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if len(missing) == 0:
        logger.info("No missing values found ✅")
    else:
        logger.warning(f"Missing values detected:")
        for col, count in missing.items():
            pct = count / len(df) * 100
            logger.warning(f"  {col:<25} : {count} ({pct:.1f}%)")

    return missing.to_dict()


# =============================================================
# VALIDATE TARGET COLUMNS — check labels are present
# =============================================================

def validate_target_columns(df: pd.DataFrame) -> bool:
    """
    Checks emotional_state and intensity exist
    Only for training data — test data has no labels

    Returns:
        True if valid, raises ValueError if not
    """
    missing_targets = [t for t in TARGET_COLS if t not in df.columns]

    if missing_targets:
        logger.error(f"Missing target columns : {missing_targets}")
        raise ValueError(
            f"\nTarget columns missing: {missing_targets}\n"
            f"Are you using test data instead of training data?"
        )

    logger.info(f"Target columns present ✅ → {TARGET_COLS}")
    return True


# =============================================================
# VALIDATE CATEGORICAL VALUES — check no unknown categories
# =============================================================

def validate_categories(df: pd.DataFrame) -> dict:
    """
    Checks categorical columns have only expected values

    Returns:
        dict of column → unexpected values found
    """
    issues = {}

    for col, valid in VALID_VALUES.items():
        if col not in df.columns:
            continue

        # get unique values ignoring NaN
        actual = set(df[col].dropna().unique())
        expected = set(valid)
        unexpected = actual - expected

        if unexpected:
            logger.warning(f"{col} has unexpected values: {unexpected}")
            issues[col] = list(unexpected)
        else:
            logger.info(f"{col} categories valid ✅")

    return issues


# =============================================================
# VALIDATE NUMERIC RANGES — check no out of range values
# =============================================================

def validate_numeric_ranges(df: pd.DataFrame) -> dict:
    """
    Checks numeric columns are within expected ranges

    Returns:
        dict of column → out of range count
    """
    ranges = {
        'sleep_hours' : (3.0, 9.0),
        'energy_level': (1, 5),
        'stress_level': (1, 5),
        'duration_min': (1, 60),
        'intensity'   : (1, 5)
    }

    issues = {}

    for col, (min_val, max_val) in ranges.items():
        if col not in df.columns:
            continue

        out_of_range = df[
            (df[col] < min_val) | (df[col] > max_val)
        ][col].count()

        if out_of_range > 0:
            logger.warning(f"{col} has {out_of_range} out of range values")
            issues[col] = out_of_range
        else:
            logger.info(f"{col} range valid ✅")

    return issues


# =============================================================
# VALIDATE ALL — run all checks at once
# =============================================================

def validate_all(df: pd.DataFrame, mode: str = 'train') -> bool:
    """
    Runs all validation checks in one call

    Args:
        df   : dataframe to validate
        mode : 'train' or 'test'

    Returns:
        True if all checks pass
    """
    logger.info(f"Starting validation | mode={mode} | shape={df.shape}")
    logger.info("=" * 50)

    # 1. schema check
    validate_schema(df, mode)

    # 2. missing values
    validate_missing(df)

    # 3. target columns (train only)
    if mode == 'train':
        validate_target_columns(df)

    # 4. categorical values
    validate_categories(df)

    # 5. numeric ranges
    validate_numeric_ranges(df)

    logger.info("=" * 50)
    logger.info(f"All validations passed ✅ | mode={mode}")

    return True


# =============================================================
# QUICK TEST — run directly to verify
# py src/data/validator.py
# =============================================================

if __name__ == '__main__':
    from src.data.loader import load_raw_data, load_test_data

    print('\nTesting validator.py...\n')

    # validate training data
    print('--- Training Data ---')
    df_train = load_raw_data()
    validate_all(df_train, mode='train')

    print()

    # validate test data
    print('--- Test Data ---')
    df_test = load_test_data()
    validate_all(df_test, mode='test')