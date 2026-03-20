# =============================================================
# WHY rules.py?
# =============================================================
# Brain 2 — The Decision Logic Table
#
# This file defines ALL the rules for what to recommend
# and when to recommend it.
#
# Why separate rules.py?
#   → rules change without retraining the model
#   → easy to update for new use cases
#   → transparent and explainable logic
#   → interviewers can read and understand it
#
# Rule priority:
#   1. High stress + low sleep → recovery actions
#   2. Low stress + high energy → productive actions
#   3. Time of day gates the "when"
#   4. Emotion + intensity modulates urgency
# =============================================================

# =============================================================
# WHAT TO DO — Action Map
# Based on emotion + stress + energy combination
# =============================================================

WHAT_RULES = {

    # ANXIOUS / OVERWHELMED states → calming actions
    ('overwhelmed', 'high_stress')  : 'box_breathing',
    ('overwhelmed', 'low_energy')   : 'rest',
    ('overwhelmed', 'medium_stress'): 'journaling',

    # RESTLESS states → grounding actions
    ('restless', 'high_stress')     : 'grounding',
    ('restless', 'medium_stress')   : 'movement',
    ('restless', 'low_stress')      : 'light_planning',

    # CALM states → productive actions
    ('calm', 'high_energy')         : 'deep_work',
    ('calm', 'medium_energy')       : 'light_planning',
    ('calm', 'low_energy')          : 'rest',

    # FOCUSED states → maintain focus
    ('focused', 'high_energy')      : 'deep_work',
    ('focused', 'medium_energy')    : 'deep_work',
    ('focused', 'low_energy')       : 'light_planning',

    # MIXED states → gentle transition
    ('mixed', 'high_stress')        : 'journaling',
    ('mixed', 'medium_stress')      : 'sound_therapy',
    ('mixed', 'low_stress')         : 'light_planning',

    # NEUTRAL states → based on energy
    ('neutral', 'high_energy')      : 'light_planning',
    ('neutral', 'medium_energy')    : 'sound_therapy',
    ('neutral', 'low_energy')       : 'rest',
}

# Default action if no rule matches
DEFAULT_WHAT = 'pause'


# =============================================================
# WHEN TO DO IT — Timing Map
# Based on time of day + intensity
# =============================================================

WHEN_RULES = {

    # Morning → act now or soon
    ('early_morning', 'high_intensity')  : 'now',
    ('early_morning', 'medium_intensity'): 'within_15_min',
    ('early_morning', 'low_intensity')   : 'later_today',

    ('morning', 'high_intensity')        : 'now',
    ('morning', 'medium_intensity')      : 'within_15_min',
    ('morning', 'low_intensity')         : 'later_today',

    # Afternoon → act now or later today
    ('afternoon', 'high_intensity')      : 'now',
    ('afternoon', 'medium_intensity')    : 'within_15_min',
    ('afternoon', 'low_intensity')       : 'later_today',

    # Evening → tonight or tomorrow
    ('evening', 'high_intensity')        : 'now',
    ('evening', 'medium_intensity')      : 'tonight',
    ('evening', 'low_intensity')         : 'tonight',

    # Night → tonight or tomorrow morning
    ('night', 'high_intensity')          : 'tonight',
    ('night', 'medium_intensity')        : 'tonight',
    ('night', 'low_intensity')           : 'tomorrow_morning',
}

# Default timing if no rule matches
DEFAULT_WHEN = 'later_today'


# =============================================================
# STRESS LEVEL BUCKETS
# converts numeric stress (1-5) to category
# =============================================================

def get_stress_bucket(stress_level: float) -> str:
    """
    Converts numeric stress to category

    Args:
        stress_level : float 1-5

    Returns:
        'high_stress', 'medium_stress', 'low_stress'
    """
    if stress_level >= 4:
        return 'high_stress'
    elif stress_level >= 2:
        return 'medium_stress'
    else:
        return 'low_stress'


# =============================================================
# ENERGY LEVEL BUCKETS
# converts numeric energy (1-5) to category
# =============================================================

def get_energy_bucket(energy_level: float) -> str:
    """
    Converts numeric energy to category

    Args:
        energy_level : float 1-5

    Returns:
        'high_energy', 'medium_energy', 'low_energy'
    """
    if energy_level >= 4:
        return 'high_energy'
    elif energy_level >= 2:
        return 'medium_energy'
    else:
        return 'low_energy'


# =============================================================
# INTENSITY BUCKETS
# converts numeric intensity (1-5) to category
# =============================================================

def get_intensity_bucket(intensity: int) -> str:
    """
    Converts numeric intensity to category

    Args:
        intensity : int 1-5

    Returns:
        'high_intensity', 'medium_intensity', 'low_intensity'
    """
    if intensity >= 4:
        return 'high_intensity'
    elif intensity >= 2:
        return 'medium_intensity'
    else:
        return 'low_intensity'


# =============================================================
# OVERRIDE RULES
# Special cases that override normal rules
# =============================================================

def check_override(
    emotion: str,
    stress_level: float,
    sleep_hours: float,
    energy_level: float
) -> str:
    """
    Checks for special override conditions
    These override normal emotion-based rules

    Returns:
        action string if override applies, None otherwise
    """

    # Very low sleep → always rest first
    if sleep_hours < 5:
        return 'rest'

    # Very high stress regardless of emotion → breathing first
    if stress_level >= 5:
        return 'box_breathing'

    # Low energy + any negative emotion → rest
    if energy_level <= 1 and emotion in ['overwhelmed', 'restless', 'mixed']:
        return 'rest'

    return None  # no override