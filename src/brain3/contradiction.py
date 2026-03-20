# =============================================================
# WHY contradiction.py?
# =============================================================
# Brain 3 — Part B
# Detects when text signals conflict with body signals
#
# Example contradiction:
#   Text    : "I feel calm and relaxed after the session"
#   Stress  : 5 (very high)
#   Sleep   : 3.5 (very low)
#
# This person WROTE calm but their body says otherwise
# Model might predict calm → but reality is stressed
#
# Contradiction flag → Brain 3 lowers confidence
# Brain 2 cross-checks raw metadata to override if needed
# =============================================================

import os
import sys

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..')
)
sys.path.append(ROOT)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# =============================================================
# POSITIVE WORDS — indicates calm/positive text
# =============================================================

POSITIVE_WORDS = [
    'calm', 'relaxed', 'good', 'settled', 'peaceful',
    'happy', 'focused', 'clear', 'better', 'great',
    'lighter', 'easy', 'free', 'okay', 'fine',
    'refreshed', 'energized', 'positive', 'bright'
]

# =============================================================
# NEGATIVE WORDS — indicates stressed/negative text
# =============================================================

NEGATIVE_WORDS = [
    'tired', 'exhausted', 'stressed', 'anxious', 'worried',
    'overwhelmed', 'heavy', 'dark', 'lost', 'confused',
    'restless', 'racing', 'scattered', 'drained', 'stuck'
]


# =============================================================
# DETECT CONTRADICTION — Single Row
# =============================================================

def detect_contradiction(
    journal_text : str,
    stress_level : float,
    sleep_hours  : float,
    energy_level : float
) -> tuple:
    """
    Detects if text signal contradicts body signals

    Args:
        journal_text : raw text from user
        stress_level : 1-5
        sleep_hours  : actual sleep
        energy_level : 1-5

    Returns:
        tuple: (contradiction_flag, contradiction_score, reason)
            contradiction_flag  : 0 or 1
            contradiction_score : 0.0 to 1.0
            reason              : explanation string
    """
    text_lower = str(journal_text).lower()

    # check text sentiment
    has_positive = any(w in text_lower for w in POSITIVE_WORDS)
    has_negative = any(w in text_lower for w in NEGATIVE_WORDS)

    contradiction_score = 0.0
    reasons = []

    # ==========================================================
    # Case 1: Positive text + High stress
    # Person writes positive but body is stressed
    # ==========================================================
    if has_positive and not has_negative and stress_level >= 4:
        contradiction_score += 0.5
        reasons.append('positive_text+high_stress')

    # ==========================================================
    # Case 2: Positive text + Very low sleep
    # Person writes positive but severely sleep deprived
    # ==========================================================
    if has_positive and not has_negative and sleep_hours < 5:
        contradiction_score += 0.3
        reasons.append('positive_text+low_sleep')

    # ==========================================================
    # Case 3: Negative text + High energy
    # Person writes negative but energy is high
    # (less common but happens)
    # ==========================================================
    if has_negative and not has_positive and energy_level >= 4:
        contradiction_score += 0.2
        reasons.append('negative_text+high_energy')

    # ==========================================================
    # Case 4: Very short text — cannot determine sentiment
    # ==========================================================
    words = text_lower.split()
    if len(words) < 5:
        contradiction_score += 0.1
        reasons.append('too_short_to_determine')

    # clip score
    contradiction_score = round(min(contradiction_score, 1.0), 4)

    # flag if score above threshold
    import yaml
    config_path = os.path.join(ROOT, 'configs', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    threshold          = config['thresholds']['contradiction_score']
    contradiction_flag = 1 if contradiction_score >= threshold else 0

    if contradiction_flag:
        logger.debug(
            f"Contradiction detected | score={contradiction_score} "
            f"| reasons={reasons}"
        )

    return (
        contradiction_flag,
        contradiction_score,
        ', '.join(reasons) if reasons else 'none'
    )


# =============================================================
# DETECT CONTRADICTION — Batch
# =============================================================

def detect_contradiction_batch(df) -> tuple:
    """
    Runs contradiction detection on all rows

    Args:
        df : dataframe with columns:
             journal_text, stress_level,
             sleep_hours, energy_level

    Returns:
        tuple: (flags list, scores list, reasons list)
    """
    flags, scores, reasons = [], [], []

    for _, row in df.iterrows():
        flag, score, reason = detect_contradiction(
            journal_text = row['journal_text'],
            stress_level = row['stress_level'],
            sleep_hours  = row['sleep_hours'],
            energy_level = row['energy_level']
        )
        flags.append(flag)
        scores.append(score)
        reasons.append(reason)

    logger.info(
        f"Contradictions detected: {sum(flags)} / {len(flags)} rows"
    )

    return flags, scores, reasons


# =============================================================
# QUICK TEST
# =============================================================

if __name__ == '__main__':
    print('\nTesting contradiction.py...\n')

    test_cases = [
        # text, stress, sleep, energy
        ("I feel calm and relaxed after the session", 5, 4.0, 3),
        ("feeling overwhelmed and tired today",       2, 7.0, 4),
        ("okay fine",                                 4, 3.5, 2),
        ("The forest helped me feel settled and good",5, 3.0, 2),
        ("I felt better after a bit",                 2, 7.0, 5),
    ]

    print(f'{"Text":<45} {"S":<4} {"Sl":<5} → '
          f'{"Flag":<6} {"Score":<7} Reason')
    print('─' * 85)

    for text, stress, sleep, energy in test_cases:
        flag, score, reason = detect_contradiction(
            text, stress, sleep, energy
        )
        short_text = text[:42] + '...' if len(text) > 42 else text
        print(f'{short_text:<45} {stress:<4} {sleep:<5} → '
              f'{flag:<6} {score:<7} {reason}')