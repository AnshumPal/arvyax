# =============================================================
# WHY loader.py?
# =============================================================
# Instead of writing pd.read_csv() in every file,
# loader.py does it once, cleanly, from config.yaml.
#
# Benefits:
#   - Path change → fix only in loader.py
#   - Every load is logged automatically
#   - Used by train.py, predict.py, and all notebooks
#
# Instead of this everywhere:
#   df = pd.read_csv('../data/raw/dataset.csv')
#
# Just write this anywhere:
#   from src.data.loader import load_raw_data
#   df = load_raw_data()
#
# One librarian → everyone gets correct data, every time.
# =============================================================

import os
import sys
import pandas as pd
import yaml

# =============================================================
# ROOT PATH — always points to arvyax-ml/ folder
# no matter from where you run this file
# =============================================================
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
    """
    Reads configs/config.yaml
    All paths and settings come from here
    Nothing is hardcoded in this file
    """
    config_path = os.path.join(ROOT, 'configs', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def _resolve_path(relative_path: str) -> str:
    """
    Converts relative path from config.yaml
    to absolute path from ROOT folder

    Example:
        'data/raw/dataset.csv'
        → 'C:/Users/.../arvyax-ml/data/raw/dataset.csv'
    """
    return os.path.join(ROOT, relative_path)


# =============================================================
# LOAD RAW TRAINING DATA
# =============================================================

def load_raw_data() -> pd.DataFrame:
    """
    Loads original training dataset from data/raw/

    Used by:
    - 01_eda.ipynb
    - 02_feature_engineering.ipynb
    - 04_error_analysis.ipynb

    Returns:
        pd.DataFrame: raw dataset with all 13 columns
    """
    config   = load_config()
    raw_path = _resolve_path(config['data']['raw_path'])

    logger.info(f"Loading raw data from : {raw_path}")

    if not os.path.exists(raw_path):
        logger.error(f"File not found : {raw_path}")
        raise FileNotFoundError(
            f"\nFile not found : {raw_path}\n"
            f"Check config.yaml → data.raw_path"
        )

    df = pd.read_csv(raw_path)

    logger.info(f"Loaded successfully   | Shape: {df.shape}")
    logger.info(f"Columns               : {df.columns.tolist()}")

    return df


# =============================================================
# LOAD TEST DATA
# =============================================================

def load_test_data() -> pd.DataFrame:
    """
    Loads test dataset from data/test/
    This file has NO emotional_state or intensity columns

    Used by:
    - predict.py → generates predictions.csv

    Returns:
        pd.DataFrame: test dataset with 11 columns (no labels)
    """
    config    = load_config()
    test_path = _resolve_path(config['data']['test_path'])

    logger.info(f"Loading test data from : {test_path}")

    if not os.path.exists(test_path):
        logger.error(f"File not found : {test_path}")
        raise FileNotFoundError(
            f"\nFile not found : {test_path}\n"
            f"Check config.yaml → data.test_path"
        )

    df = pd.read_csv(test_path)

    logger.info(f"Loaded successfully    | Shape: {df.shape}")

    return df


# =============================================================
# LOAD PROCESSED FEATURES
# =============================================================

def load_processed_data() -> pd.DataFrame:
    """
    Loads cleaned + feature engineered data from data/processed/
    This file is created by 02_feature_engineering.ipynb

    Used by:
    - train.py
    - 03_model_experiments.ipynb
    - 04_error_analysis.ipynb

    Returns:
        pd.DataFrame: processed features ready for model training
    """
    config         = load_config()
    processed_path = _resolve_path(config['data']['processed_path'])

    logger.info(f"Loading processed data from : {processed_path}")

    if not os.path.exists(processed_path):
        logger.error(f"File not found : {processed_path}")
        raise FileNotFoundError(
            f"\nFile not found : {processed_path}\n"
            f"Please run 02_feature_engineering.ipynb first"
        )

    df = pd.read_csv(processed_path)

    logger.info(f"Loaded successfully         | Shape: {df.shape}")

    return df


# =============================================================
# QUICK TEST — run from anywhere:
# py src/data/loader.py
# =============================================================

if __name__ == '__main__':
    print(f'\nProject ROOT : {ROOT}')
    print('Testing loader.py...\n')

    try:
        df_raw = load_raw_data()
        print(f'Raw data      : {df_raw.shape} ')
    except FileNotFoundError as e:
        print(f'Raw data      : NOT FOUND {e}')

    try:
        df_test = load_test_data()
        print(f'Test data     : {df_test.shape} ')
    except FileNotFoundError as e:
        print(f'Test data     : NOT FOUND {e}')

    try:
        df_proc = load_processed_data()
        print(f'Processed data: {df_proc.shape} ')
    except FileNotFoundError as e:
        print(f'Processed data: NOT FOUND {e}')