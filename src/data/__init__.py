# src/data/__init__.py
# Makes src/data a Python package
# Exposes loader and validator functions directly

from src.data.loader import (
    load_raw_data,
    load_test_data,
    load_processed_data,
    load_config
)



from src.data.validator import (
    validate_schema,
    validate_missing,
    validate_target_columns,
    validate_categories,
    validate_numeric_ranges,
    validate_all
)