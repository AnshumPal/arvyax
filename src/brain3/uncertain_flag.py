# =============================================================
# WHY uncertain_flag.py?
# =============================================================
# Brain 3 — Part C
# Sets the final uncertain_flag (0 or 1)
#
# uncertain_flag = 1 means:
#   "System is not confident about this prediction
#    Human review recommended"
#
# Triggered by:
#   1. Final confidence < threshold (0.5)
#   2. Contradiction detected
#   3. Very short text (< 5 words)
#   4. Missing critical signals
#
# This is the most important output of Brain 3
# A good system KNOWS when it doesn't know
# =============================================================

import os
import sys
import yaml

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..')
)
sys.path.append(ROOT)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# =============================================================
# LOAD THRESHOLD FROM CONFIG
# =============================================================

def load_threshold() -> float:
    config_path = os.path.join(ROOT, 'configs', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config['thresholds']['uncertain_flag']


# =============================================================
# COMPUTE UNCERTAIN FLAG — Single Row
# =============================================================

def compute_uncertain_flag(
    final_confidence   : float,
    contradiction_flag : int,
    text_length        : int,
    reflection_quality : str
) -> tuple:
    """
    Computes final uncertain_flag

    Args:
        final_confidence   : after all Brain 3 penalties
        contradiction_flag : from contradiction.py
        text_length        : word count of journal_text
        reflection_quality : clear / vague / conflicted

    Returns:
        tuple: (uncertain_flag, reasons)
            uncertain_flag : 0 or 1
            reasons        : list of reasons why flagged
    """
    threshold = load_threshold()
    reasons   = []

    # ==========================================================
    # Rule 1 — Low confidence
    # ==========================================================
    if final_confidence < threshold:
        reasons.append(f'low_confidence({final_confidence:.2f}<{threshold})')

    # ==========================================================
    # Rule 2 — Contradiction detected
    # ==========================================================
    if contradiction_flag == 1:
        reasons.append('contradiction_detected')

    # ==========================================================
    # Rule 3 — Very short text
    # ==========================================================
    if text_length < 5:
        reasons.append(f'very_short_text({text_length}_words)')

    # ==========================================================
    # Rule 4 — Vague reflection with low confidence
    # ==========================================================
    if reflection_quality == 'vague' and final_confidence < 0.6:
        reasons.append('vague_reflection+low_confidence')

    # set flag
    uncertain_flag = 1 if reasons else 0

    if uncertain_flag:
        logger.debug(f"Uncertain flag set | reasons={reasons}")
    else:
        logger.debug(f"Confident prediction | conf={final_confidence:.4f}")

    return uncertain_flag, reasons


# =============================================================
# COMPUTE UNCERTAIN FLAG — Batch
# =============================================================

def compute_uncertain_flag_batch(df) -> tuple:
    """
    Computes uncertain flags for all rows

    Args:
        df : dataframe with columns:
             final_confidence, contradiction_flag,
             text_length, reflection_quality

    Returns:
        tuple: (flags list, reasons list)
    """
    flags, all_reasons = [], []

    for _, row in df.iterrows():
        flag, reasons = compute_uncertain_flag(
            final_confidence   = row['final_confidence'],
            contradiction_flag = row['contradiction_flag'],
            text_length        = row['text_length'],
            reflection_quality = row['reflection_quality']
        )
        flags.append(flag)
        all_reasons.append(reasons)

    uncertain_count = sum(flags)
    logger.info(
        f"Uncertain flags: {uncertain_count}/{len(flags)} rows "
        f"({uncertain_count/len(flags)*100:.1f}%)"
    )

    return flags, all_reasons


# =============================================================
# GENERATE SUPPORTIVE MESSAGE (Bonus)
# =============================================================

def generate_message(
    predicted_emotion : str,
    what_to_do        : str,
    when_to_do        : str,
    uncertain_flag    : int
) -> str:
    """
    Generates a short human-like supportive message

    Returns:
        str: supportive message
    """
    # uncertainty disclaimer
    if uncertain_flag == 1:
        prefix = "We're not entirely sure, but "
    else:
        prefix = ""

    # emotion-specific messages
    emotion_messages = {
        'overwhelmed': "You seem to be carrying a lot right now.",
        'restless'   : "Your mind seems a bit scattered right now.",
        'calm'       : "You seem in a good place.",
        'focused'    : "You seem ready to get things done.",
        'mixed'      : "Your feelings seem a bit mixed right now.",
        'neutral'    : "You seem in a neutral, steady state.",
    }

    # timing messages
    timing_messages = {
        'now'             : "Let's take care of this right now.",
        'within_15_min'   : "Try this in the next 15 minutes.",
        'later_today'     : "Plan to do this later today.",
        'tonight'         : "Set aside some time tonight for this.",
        'tomorrow_morning': "Start tomorrow morning with this."
    }

    # action messages
    action_messages = {
        'box_breathing': "A short breathing exercise can help calm your nervous system.",
        'journaling'   : "Writing your thoughts can bring clarity.",
        'grounding'    : "A grounding exercise can help you feel present.",
        'deep_work'    : "This is a great time for focused deep work.",
        'sound_therapy': "Some calming sounds might help shift your state.",
        'light_planning': "Light planning can help bring structure to your day.",
        'rest'         : "Your body and mind need rest right now.",
        'movement'     : "Some physical movement can help reset your energy.",
        'pause'        : "Take a moment to pause and breathe."
    }

    emotion_msg = emotion_messages.get(
        predicted_emotion, "We sense something in your reflection."
    )
    timing_msg = timing_messages.get(when_to_do, "")
    action_msg = action_messages.get(what_to_do, "")

    message = f"{prefix}{emotion_msg} {action_msg} {timing_msg}".strip()

    return message


# =============================================================
# QUICK TEST
# =============================================================

if __name__ == '__main__':
    print('\nTesting uncertain_flag.py...\n')

    test_cases = [
        # conf, contradiction, text_len, quality
        (0.85, 0, 15, 'clear'),
        (0.45, 0, 7,  'vague'),
        (0.28, 1, 2,  'vague'),
        (0.92, 0, 20, 'clear'),
        (0.55, 1, 10, 'conflicted'),
    ]

    print(f'{"Conf":<8} {"Contra":<8} {"Len":<6} '
          f'{"Quality":<12} → {"Flag":<6} Reasons')
    print('─' * 70)

    for conf, contra, length, quality in test_cases:
        flag, reasons = compute_uncertain_flag(
            conf, contra, length, quality
        )
        print(f'{conf:<8} {contra:<8} {length:<6} '
              f'{quality:<12} → {flag:<6} {reasons}')

    print('\n--- Supportive Messages ---')
    messages = [
        ('overwhelmed', 'box_breathing', 'now',          0),
        ('calm',        'deep_work',     'later_today',  0),
        ('restless',    'grounding',     'within_15_min',1),
    ]

    for emotion, action, timing, uncertain in messages:
        msg = generate_message(emotion, action, timing, uncertain)
        print(f'\n[{emotion}] → {action} → {timing}')
        print(f'Message: "{msg}"')