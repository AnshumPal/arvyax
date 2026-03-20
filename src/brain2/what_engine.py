# =============================================================
# WHY what_engine.py?
# =============================================================
# Brain 2 — Part A
# Decides WHAT action to recommend
#
# Uses:
#   → predicted_state from Brain 1
#   → stress_level from raw metadata (not Brain 1's output)
#   → energy_level from raw metadata
#   → override rules from rules.py
#
# Why use RAW metadata and not just Brain 1 output?
#   Brain 1 might predict "calm" but stress=5 and sleep=3
#   Raw signals catch what text might hide
#   Brain 2 cross-checks Brain 1 with reality
# =============================================================

import os
import sys

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..')
)
sys.path.append(ROOT)
from src.utils.logger import get_logger
from src.brain2.rules import (
    WHAT_RULES, DEFAULT_WHAT,
    get_stress_bucket, get_energy_bucket,
    check_override
)

logger = get_logger(__name__)

# valid actions list
VALID_ACTIONS = [
    'box_breathing', 'journaling', 'grounding',
    'deep_work', 'yoga', 'sound_therapy',
    'light_planning', 'rest', 'movement', 'pause'
]


def decide_what(
    predicted_emotion : str,
    stress_level      : float,
    energy_level      : float,
    sleep_hours       : float,
    predicted_intensity: int
) -> tuple:
    """
    Decides what action to recommend

    Args:
        predicted_emotion  : from Brain 1 (calm/restless/etc)
        stress_level       : raw metadata signal (1-5)
        energy_level       : raw metadata signal (1-5)
        sleep_hours        : raw metadata signal
        predicted_intensity: from Brain 1 (1-5)

    Returns:
        tuple: (action, reason)
    """

    # ==========================================================
    # STEP 1 — Check for override conditions first
    # These are stronger signals than emotion prediction
    # ==========================================================
    override = check_override(
        emotion      = predicted_emotion,
        stress_level = stress_level,
        sleep_hours  = sleep_hours,
        energy_level = energy_level
    )

    if override:
        logger.info(f"Override applied → {override}")
        return override, 'override_rule'

    # ==========================================================
    # STEP 2 — Get stress bucket
    # ==========================================================
    stress_bucket = get_stress_bucket(stress_level)

    # ==========================================================
    # STEP 3 — Look up rule from WHAT_RULES table
    # ==========================================================
    rule_key = (predicted_emotion, stress_bucket)
    action   = WHAT_RULES.get(rule_key)

    if action:
        logger.info(f"Rule matched: {rule_key} → {action}")
        return action, f'rule:{rule_key}'

    # ==========================================================
    # STEP 4 — Fallback to energy-based rule
    # ==========================================================
    energy_bucket = get_energy_bucket(energy_level)
    rule_key2     = (predicted_emotion, energy_bucket)
    action        = WHAT_RULES.get(rule_key2)

    if action:
        logger.info(f"Energy fallback: {rule_key2} → {action}")
        return action, f'energy_fallback:{rule_key2}'

    # ==========================================================
    # STEP 5 — Default action
    # ==========================================================
    logger.warning(f"No rule matched for {predicted_emotion} → using default")
    return DEFAULT_WHAT, 'default'


def decide_what_batch(df_predictions) -> list:
    """
    Runs decide_what for all rows in predictions dataframe

    Args:
        df_predictions : dataframe with columns:
                         predicted_emotion, stress_level,
                         energy_level, sleep_hours, predicted_intensity

    Returns:
        list of (action, reason) tuples
    """
    results = []

    for _, row in df_predictions.iterrows():
        action, reason = decide_what(
            predicted_emotion  = row['predicted_state'],
            stress_level       = row['stress_level'],
            energy_level       = row['energy_level'],
            sleep_hours        = row['sleep_hours'],
            predicted_intensity= row['predicted_intensity']
        )
        results.append(action)

    return results


# =============================================================
# QUICK TEST
# =============================================================

if __name__ == '__main__':
    print('\nTesting what_engine.py...\n')

    test_cases = [
        # emotion, stress, energy, sleep, intensity
        ('overwhelmed', 5, 2, 4.0, 4),
        ('calm',        2, 4, 7.0, 2),
        ('restless',    4, 3, 5.5, 3),
        ('focused',     2, 5, 7.0, 3),
        ('calm',        2, 3, 3.5, 2),  # low sleep → override
        ('mixed',       5, 2, 6.0, 4),  # high stress → override
    ]

    print(f'{"Emotion":<12} {"Stress":<8} {"Energy":<8} '
          f'{"Sleep":<8} → {"Action":<15} Reason')
    print('─' * 70)

    for emotion, stress, energy, sleep, intensity in test_cases:
        action, reason = decide_what(
            emotion, stress, energy, sleep, intensity
        )
        print(f'{emotion:<12} {stress:<8} {energy:<8} '
              f'{sleep:<8} → {action:<15} {reason}')