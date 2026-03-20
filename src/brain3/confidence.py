# =============================================================
# WHY confidence.py?
# =============================================================
# Brain 3 — Part A
# Computes the final confidence score for each prediction
#
# Brain 1 gives us a raw confidence from predict_proba
# Brain 3 ADJUSTS this based on:
#   1. Text length    → short text = less reliable
#   2. Reflection quality → vague/conflicted = less reliable
#   3. Missing signals → no face hint = less reliable
#   4. Contradiction  → text vs body conflict = less reliable
#
# Final confidence = raw × all penalty factors combined
# Clipped between 0.0 and 1.0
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
# PENALTY FACTORS
# Each condition reduces confidence by this factor
# =============================================================

PENALTIES = {
    'short_text'          : 0.70,  # text < 10 words
    'very_short_text'     : 0.50,  # text < 5 words
    'vague_reflection'    : 0.80,  # reflection_quality = vague
    'conflicted_reflection': 0.85, # reflection_quality = conflicted
    'missing_face_hint'   : 0.95,  # face_emotion_hint = none/nan
    'contradiction'       : 0.60,  # text vs metadata conflict
}


# =============================================================
# COMPUTE CONFIDENCE — Single Row
# =============================================================

def compute_confidence(
    base_confidence     : float,
    text_length         : int,
    reflection_quality  : str,
    face_emotion_hint   : str,
    contradiction_flag  : int
) -> float:
    """
    Adjusts base confidence from Brain 1 using signal quality

    Args:
        base_confidence    : from Brain 1 predict_proba max
        text_length        : number of words in journal_text
        reflection_quality : clear / vague / conflicted
        face_emotion_hint  : calm_face / none / nan etc.
        contradiction_flag : 1 if contradiction detected

    Returns:
        float: adjusted confidence 0.0 to 1.0
    """
    confidence = base_confidence
    penalties_applied = []

    # ==========================================================
    # Penalty 1 — Short text
    # ==========================================================
    if text_length < 5:
        confidence *= PENALTIES['very_short_text']
        penalties_applied.append('very_short_text')

    elif text_length < 10:
        confidence *= PENALTIES['short_text']
        penalties_applied.append('short_text')

    # ==========================================================
    # Penalty 2 — Reflection quality
    # ==========================================================
    if reflection_quality == 'vague':
        confidence *= PENALTIES['vague_reflection']
        penalties_applied.append('vague_reflection')

    elif reflection_quality == 'conflicted':
        confidence *= PENALTIES['conflicted_reflection']
        penalties_applied.append('conflicted_reflection')

    # ==========================================================
    # Penalty 3 — Missing face hint
    # ==========================================================
    if str(face_emotion_hint).lower() in ['none', 'nan', '']:
        confidence *= PENALTIES['missing_face_hint']
        penalties_applied.append('missing_face_hint')

    # ==========================================================
    # Penalty 4 — Contradiction detected
    # ==========================================================
    if contradiction_flag == 1:
        confidence *= PENALTIES['contradiction']
        penalties_applied.append('contradiction')

    # clip between 0 and 1
    confidence = round(float(min(max(confidence, 0.0), 1.0)), 4)

    if penalties_applied:
        logger.debug(f"Penalties: {penalties_applied} → conf={confidence}")

    return confidence


# =============================================================
# COMPUTE CONFIDENCE — Batch
# =============================================================

def compute_confidence_batch(df) -> list:
    """
    Computes confidence for all rows

    Args:
        df : dataframe with columns:
             base_confidence, text_length, reflection_quality,
             face_emotion_hint, contradiction_flag

    Returns:
        list of confidence scores
    """
    confidences = []

    for _, row in df.iterrows():
        conf = compute_confidence(
            base_confidence    = row['base_confidence'],
            text_length        = row['text_length'],
            reflection_quality = row['reflection_quality'],
            face_emotion_hint  = row['face_emotion_hint'],
            contradiction_flag = row.get('contradiction_flag', 0)
        )
        confidences.append(conf)

    return confidences


# =============================================================
# QUICK TEST
# =============================================================

if __name__ == '__main__':
    print('\nTesting confidence.py...\n')

    test_cases = [
        # base_conf, text_len, quality, face, contradiction
        (0.85, 15, 'clear',     'calm_face',  0),
        (0.85, 7,  'vague',     'none',       0),
        (0.65, 2,  'vague',     'none',       1),
        (0.90, 20, 'clear',     'happy_face', 0),
        (0.70, 4,  'conflicted','none',       1),
    ]

    print(f'{"Base":<8} {"Len":<6} {"Quality":<12} '
          f'{"Face":<14} {"Contra":<8} → {"Final":<8}')
    print('─' * 65)

    for base, length, quality, face, contra in test_cases:
        final = compute_confidence(base, length, quality, face, contra)
        print(f'{base:<8} {length:<6} {quality:<12} '
              f'{face:<14} {contra:<8} → {final:<8}')