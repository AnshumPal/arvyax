# ArvyaX ML — Emotional Understanding & Guidance System

> Built for ArvyaX × RevoltronX Internship Assignment  
> Theme: From Understanding Humans → To Guiding Them

---

## What This System Does

Takes a user's short journal reflection + physiological signals and produces:

1. **Emotional state** — what emotion is the user in?
2. **Intensity** — how strong is that emotion? (1–5)
3. **Decision** — what should they do + when?
4. **Confidence** — how sure is the system about all of this?

---

## Project Structure

```
arvyax-ml/
├── data/
│   ├── raw/              ← original dataset (never modified)
│   └── processed/        ← cleaned + feature-engineered output
│
├── notebooks/
│   ├── 01_eda.ipynb                  ← explore data, distributions
│   ├── 02_feature_engineering.ipynb  ← build + test features
│   ├── 03_model_experiments.ipynb    ← train, ablation, tuning
│   └── 04_error_analysis.ipynb       ← failure case deep dive
│
├── src/
│   ├── data/
│   │   ├── loader.py       ← loads CSV safely
│   │   └── validator.py    ← checks schema on load
│   ├── features/
│   │   ├── text_features.py   ← TF-IDF from journal_text
│   │   └── meta_features.py   ← encode sleep, stress, energy etc.
│   ├── brain1/
│   │   ├── emotion_model.py   ← predicts emotional_state
│   │   └── intensity_model.py ← predicts intensity (1–5)
│   ├── brain2/
│   │   ├── rules.py           ← decision logic table
│   │   ├── what_engine.py     ← what action to recommend
│   │   └── when_engine.py     ← when to do it
│   ├── brain3/
│   │   ├── confidence.py      ← confidence from predict_proba
│   │   ├── contradiction.py   ← detect signal conflicts
│   │   └── uncertain_flag.py  ← final 0/1 flag
│   └── utils/
│       ├── logger.py      ← central logging (no print statements)
│       └── helpers.py     ← small reusable functions
│
├── models/
│   ├── emotion_model.pkl       ← saved after training
│   ├── intensity_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── model_metadata.json     ← F1, accuracy, train date
│
├── configs/
│   └── config.yaml    ← ALL settings live here, nothing hardcoded
│
├── tests/             ← unit tests for each module
├── reports/
│   ├── figures/       ← confusion matrix, feature importance plots
│   └── model_card.md  ← what the model does + limitations
│
├── train.py      ← trains + saves models
├── predict.py    ← loads models + outputs predictions.csv
├── pipeline.py   ← connects brain1 → brain2 → brain3
├── api.py        ← (bonus) FastAPI endpoint
│
├── predictions.csv    ← DELIVERABLE
├── README.md          ← DELIVERABLE
├── ERROR_ANALYSIS.md  ← DELIVERABLE
└── EDGE_PLAN.md       ← DELIVERABLE
```

---

## The 3-Brain Architecture

```
Raw Input (journal_text + metadata)
        │
        ▼
┌─────────────────┐
│     BRAIN 1     │  → predicted_state + predicted_intensity + confidence
│  Understand     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌─────────────────┐
│     BRAIN 2     │     │     BRAIN 3     │
│  Decide         │     │  How sure?      │
│  what + when    │     │  confidence     │
└────────┬────────┘     └────────┬────────┘
         │                       │
         └──────────┬────────────┘
                    ▼
             predictions.csv
```

**Brain 1** predicts emotion and intensity from text + metadata.  
**Brain 2** decides what action + when using Brain 1 output + raw signals.  
**Brain 3** computes confidence and uncertain_flag by checking signal quality.

---

## Dataset Columns

| Column | Type | Role |
|--------|------|------|
| id | int | row identifier |
| journal_text | text | primary signal — richest but messiest |
| ambience_type | categorical | session context (forest/ocean/rain/mountain/café) |
| duration_min | numeric | session length |
| sleep_hours | numeric | physiological signal |
| energy_level | numeric | physiological signal |
| stress_level | numeric | physiological signal |
| time_of_day | categorical | gates the "when" decision |
| previous_day_mood | categorical | temporal context |
| face_emotion_hint | categorical | noisy — use carefully |
| reflection_quality | categorical | text coherence — used in Brain 3 |
| emotional_state | categorical | TARGET — multiclass |
| intensity | int | TARGET — 1 to 5 |

---

## Setup Instructions

```bash
# 1. Clone / extract project
cd arvyax-ml

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place dataset
# Copy your dataset.csv into data/raw/dataset.csv

# 5. Train models
python train.py

# 6. Generate predictions
python predict.py

# Output: predictions.csv
```

---

## How to Run Each Part

| Task | Command |
|------|---------|
| Train all models | `python train.py` |
| Generate predictions | `python predict.py` |
| Run tests | `pytest tests/` |
| Start API (bonus) | `uvicorn api:app --reload` |
| Open notebooks | `jupyter notebook` |

---

## Output Format — predictions.csv

| Column | Description |
|--------|-------------|
| id | row identifier |
| predicted_state | e.g. anxious, calm, restless |
| predicted_intensity | 1–5 |
| confidence | 0.0 to 1.0 |
| uncertain_flag | 0 or 1 |
| what_to_do | e.g. box_breathing, deep_work, rest |
| when_to_do | now / within_15_min / later_today / tonight / tomorrow_morning |

---

## Assignment Parts Mapping

| Part | What | Where in code |
|------|------|---------------|
| 1 | Emotional state prediction | src/brain1/emotion_model.py |
| 2 | Intensity prediction | src/brain1/intensity_model.py |
| 3 | Decision engine | src/brain2/ |
| 4 | Uncertainty modeling | src/brain3/ |
| 5 | Feature understanding | notebooks/03_model_experiments.ipynb |
| 6 | Ablation study | notebooks/03_model_experiments.ipynb |
| 7 | Error analysis | notebooks/04_error_analysis.ipynb + ERROR_ANALYSIS.md |
| 8 | Edge/offline thinking | EDGE_PLAN.md |
| 9 | Robustness | src/brain3/contradiction.py + uncertain_flag.py |

---

## Key Design Decisions

### Why XGBoost for emotion classification?
- Handles mixed features (text + numeric) well
- Works on small datasets without overfitting easily
- Outputs predict_proba → needed for confidence scores
- Fast to train and tune

### Why treat intensity as regression?
- Ordinal nature (3 is closer to 4 than to 1) is naturally captured
- Regression gives continuous output → round to nearest int for final label
- Compare with classification in ablation study

### Why separate Brain 2 from Brain 1?
- Brain 2 cross-checks Brain 1 output against raw signals
- If text says "calm" but sleep=3, stress=9 → Brain 2 overrides
- Keeps decision logic transparent and editable without retraining

### Why config.yaml?
- Zero hardcoded values in any .py file
- Change thresholds, model params, paths — all in one place
- Industry standard for maintainable ML systems

---

## Robustness Handling

| Scenario | How it's handled |
|----------|-----------------|
| Very short text ("ok", "fine") | Detected by length check → uncertain_flag=1, confidence penalized |
| Missing values | Imputed with median (numeric) / mode (categorical) in preprocess |
| Contradictory signals | contradiction.py detects text-vs-metadata conflict → lowers confidence |
| Low reflection_quality | Treated as weak text signal → Brain 3 reduces confidence |

---

## Constraints Followed

- No OpenAI / Gemini / Claude APIs used
- No hosted LLMs
- Fully local — scikit-learn + XGBoost + PyTorch compatible
- All models saveable and loadable offline

---

*Built by [Your Name] | ArvyaX × RevoltronX ML Internship 2024*
