# Model Card — ArvyaX Emotional Understanding System

## Model Overview

| Field | Detail |
|-------|--------|
| Name | ArvyaX Emotion + Decision System |
| Version | 1.0.0 |
| Type | Multimodal classification + rule-based decision engine |
| Task | Emotional state prediction + guided action recommendation |

---

## What It Does

Takes a user's short journal reflection written after an immersive session
(forest, ocean, rain, mountain, café) combined with physiological signals
and predicts:

- Emotional state (multiclass)
- Intensity of that emotion (1–5)
- Recommended action (what to do)
- Timing of that action (when to do it)
- Confidence score + uncertainty flag

---

## Training Data

| Property | Value |
|----------|-------|
| Source | ArvyaX × RevoltronX internship dataset |
| Format | CSV with text + numeric + categorical features |
| Labels | emotional_state (multiclass), intensity (1–5) |
| Label quality | Imperfect — real-world noisy labels |

---

## Model Performance

*(Fill after training)*

| Model | Metric | Score |
|-------|--------|-------|
| Emotion classifier | F1 weighted | — |
| Emotion classifier | Accuracy | — |
| Intensity predictor | RMSE | — |
| Intensity predictor | MAE | — |

---

## Features Used

| Feature | Type | Importance |
|---------|------|------------|
| journal_text (TF-IDF) | text | High |
| stress_level | numeric | High |
| sleep_hours | numeric | High |
| energy_level | numeric | Medium |
| time_of_day | categorical | Medium |
| ambience_type | categorical | Medium |
| previous_day_mood | categorical | Medium |
| duration_min | numeric | Medium |
| reflection_quality | categorical | Low (used in Brain 3) |
| face_emotion_hint | categorical | Low (noisy) |

---

## Known Limitations

- Short texts under 10 words produce unreliable predictions
- face_emotion_hint is treated as weak signal — intentionally low weight
- Contradictory signals (calm text + high stress metadata) are flagged
  but not perfectly resolved
- Model trained on limited samples — may not generalise to all demographics
- Intensity prediction has higher error at extremes (1 and 5)

---

## Ethical Considerations

- This system is a **wellness guidance tool**, not a clinical diagnosis
- Predictions should never replace professional mental health support
- Uncertain predictions (uncertain_flag=1) should always defer to human judgment
- User journal data is sensitive — must never be logged or stored in production

---

## Decision Engine Logic Summary

| Emotional State | Intensity | Stress | Energy | Recommended Action |
|----------------|-----------|--------|--------|--------------------|
| anxious | ≥4 | high | any | box_breathing → now |
| anxious | ≤3 | medium | any | journaling → within_15_min |
| calm | any | low | high | deep_work → now |
| calm | any | low | low | light_planning → later_today |
| restless | any | high | low | rest → tonight |
| restless | any | medium | medium | movement → within_15_min |
| sad | ≥3 | any | low | sound_therapy → now |
| focused | any | low | high | deep_work → now |

*(Full logic in src/brain2/rules.py)*

---

## Uncertainty Rules

| Condition | Effect |
|-----------|--------|
| max predict_proba < 0.5 | uncertain_flag = 1 |
| text length < 10 words | confidence × 0.7 |
| reflection_quality = low | confidence × 0.8 |
| contradiction detected | confidence × 0.6, uncertain_flag = 1 |

---

*Model card follows Google Model Cards standard (Mitchell et al., 2019)*
