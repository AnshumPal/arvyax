# =============================================================
# WHY when_engine.py?
# =============================================================
# Brain 2 — Part B
# Decides WHEN to do the recommended action
#
# Logic:
#   → time_of_day gates what timing makes sense
#   → intensity modulates urgency
#   → high intensity → do it NOW
#   → low intensity → can wait
#   → night → never "now" for work tasks
#
# Output options:
#   now, within_15_min, later_today, tonight, tomorrow_morning
# =============================================================

import os
import sys

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..')
)
sys.path.append(ROOT)
from src.utils.logger import get_logger
from src.brain2.rules import (
    WHEN_RULES, DEFAULT_WHEN,
    get_intensity_bucket
)

logger = get_logger(__name__)

# valid timing options
VALID_TIMINGS = [
    'now', 'within_15_min',
    'later_today', 'tonight',
    'tomorrow_morning'
]

# actions that should never be "now" at night
CANT_DO_NOW_AT_NIGHT = ['deep_work', 'light_planning', 'movement']


def decide_when(
    time_of_day        : str,
    predicted_intensity: int,
    what_to_do         : str,
    stress_level       : float
) -> tuple:
    """
    Decides when to do the recommended action

    Args:
        time_of_day         : raw metadata (morning/afternoon/etc)
        predicted_intensity : from Brain 1 (1-5)
        what_to_do          : from what_engine.py
        stress_level        : raw metadata (1-5)

    Returns:
        tuple: (timing, reason)
    """

    # ==========================================================
    # STEP 1 — Special case: rest/breathing always NOW
    # ==========================================================
    if what_to_do in ['rest', 'box_breathing'] and stress_level >= 4:
        logger.info(f"Urgent action {what_to_do} → now")
        return 'now', 'urgent_action'

    # ==========================================================
    # STEP 2 — Get intensity bucket
    # ==========================================================
    intensity_bucket = get_intensity_bucket(predicted_intensity)

    # ==========================================================
    # STEP 3 — Look up WHEN_RULES table
    # ==========================================================
    rule_key = (time_of_day, intensity_bucket)
    timing   = WHEN_RULES.get(rule_key)

    if timing:
        # =======================================================
        # STEP 4 — Night override
        # Don't recommend work tasks "now" at night
        # =======================================================
        if time_of_day == 'night' and what_to_do in CANT_DO_NOW_AT_NIGHT:
            timing = 'tomorrow_morning'
            logger.info(f"Night override → tomorrow_morning")
            return timing, 'night_override'

        logger.info(f"Rule matched: {rule_key} → {timing}")
        return timing, f'rule:{rule_key}'

    # ==========================================================
    # STEP 5 — Default
    # ==========================================================
    logger.warning(f"No timing rule for {rule_key} → default")
    return DEFAULT_WHEN, 'default'


def decide_when_batch(df_predictions) -> list:
    """
    Runs decide_when for all rows

    Args:
        df_predictions : dataframe with columns:
                         time_of_day, predicted_intensity,
                         what_to_do, stress_level

    Returns:
        list of timing strings
    """
    results = []

    for _, row in df_predictions.iterrows():
        timing, reason = decide_when(
            time_of_day         = row['time_of_day'],
            predicted_intensity = row['predicted_intensity'],
            what_to_do          = row['what_to_do'],
            stress_level        = row['stress_level']
        )
        results.append(timing)

    return results


# =============================================================
# QUICK TEST
# =============================================================

if __name__ == '__main__':
    print('\nTesting when_engine.py...\n')

    test_cases = [
        # time_of_day, intensity, what_to_do, stress
        ('morning',   4, 'box_breathing', 5),
        ('afternoon', 2, 'deep_work',     2),
        ('evening',   3, 'journaling',    3),
        ('night',     4, 'deep_work',     3),  # night override
        ('morning',   1, 'rest',          4),  # urgent rest
        ('night',     2, 'rest',          2),
    ]

    print(f'{"Time":<15} {"Intensity":<10} {"Action":<15} '
          f'{"Stress":<8} → {"When":<18} Reason')
    print('─' * 80)

    for time, intensity, action, stress in test_cases:
        timing, reason = decide_when(time, intensity, action, stress)
        print(f'{time:<15} {intensity:<10} {action:<15} '
              f'{stress:<8} → {timing:<18} {reason}')