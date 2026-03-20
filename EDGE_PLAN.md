# Edge & Offline Deployment Plan

> Part 8 of the assignment — how this system runs on mobile / on-device

---

## The Core Challenge

Standard ML models assume:
- Stable internet connection
- Powerful server hardware
- Large memory available

Mobile/edge devices have:
- No guaranteed internet
- Limited CPU (no GPU)
- 4–8GB RAM shared across all apps
- Battery constraints

---

## Our Stack — Why It's Already Edge-Friendly

| Component | Size | Edge Status |
|-----------|------|-------------|
| XGBoost model | ~2–5 MB | ✅ Naturally small |
| TF-IDF vectorizer | ~1–3 MB | ✅ Lightweight |
| Brain 2 (rules) | 0 MB extra | ✅ Pure Python logic |
| Brain 3 (uncertainty) | 0 MB extra | ✅ Pure Python logic |
| Total system | ~10–15 MB | ✅ Fits on any phone |

---

## Deployment Approach

### Option 1 — ONNX Export (Recommended)
```
XGBoost model → export to ONNX → run via onnxruntime-mobile
TF-IDF → serialize with joblib → load on device
```

- ONNX Runtime Mobile: 5MB runtime
- Works on Android (Java/Kotlin) and iOS (Swift)
- Inference time: ~50–100ms per prediction
- No internet required after first install

### Option 2 — Python on Mobile (Kivy / BeeWare)
```
Full Python pipeline → packaged as Android APK
Runs entirely offline
Heavier but faster to develop
```

### Option 3 — Tiny Local Server
```
FastAPI running on localhost on the device
Flutter/React Native frontend calls it
Good for demo purposes
```

---

## Model Size Optimizations

| Technique | Size Reduction | Impact on Accuracy |
|-----------|---------------|-------------------|
| Reduce TF-IDF vocab (5000 → 1000 features) | 60% smaller | ~2–3% F1 drop |
| XGBoost: reduce n_estimators (200 → 50) | 75% smaller | ~3–5% F1 drop |
| Quantize ONNX model (float32 → int8) | 50% smaller | <1% F1 drop |

Recommended: quantized ONNX + 1000 TF-IDF features = ~3–4 MB total

---

## Latency Budget

| Step | Estimated Time |
|------|---------------|
| Text preprocessing | ~5ms |
| TF-IDF transform | ~10ms |
| Emotion model inference | ~30ms |
| Intensity model inference | ~20ms |
| Brain 2 decision logic | ~2ms |
| Brain 3 confidence | ~1ms |
| **Total** | **~70ms** |

Target: under 200ms end-to-end. We're well within budget.

---

## Handling Offline Edge Cases

| Scenario | Handling |
|----------|----------|
| No internet on first launch | Models bundled in APK — no download needed |
| Very old Android (API 21+) | ONNX Runtime supports Android 5.0+ |
| Low memory device | TF-IDF sparse matrix keeps memory low |
| App killed mid-inference | Stateless design — restart cleanly |

---

## Tradeoffs Summary

| What we gain | What we give up |
|-------------|----------------|
| Full offline capability | Slightly lower accuracy vs cloud model |
| <200ms latency | Cannot use large LLMs for text understanding |
| 10–15MB install size | No real-time model updates |
| Privacy — data never leaves device | Cannot log for retraining |

---

## Privacy Advantage

Because everything runs on-device:
- Journal text never sent to any server
- Sleep/stress data stays on phone
- No GDPR/data compliance issues
- Users trust the app more

This is not just a technical decision — it is a product decision.

---

## Future Improvements (Post v1.0)

- Federated learning: improve model using on-device data without
  sending raw data to server
- Periodic model updates via delta files (<1MB patches)
- TFLite version for ultra-low-end devices
