# Evaluation Report: sal-river-ml

**Target Location:** River Sal Mouth (Cutbona - Betul, Goa) (`15.145°N, 73.945°E`)
**AOI Bounding Box:** `[73.93, 15.13, 73.96, 15.16]` | **Metric CRS:** `EPSG:32643`

> [!IMPORTANT]
> ADVISORY ONLY: Neither model predicts safe navigation paths or certifies a passage as safe. Satellite trends track historical sandbar morphology, and siltation risk alerts prompt harbour coordinators to inspect the channel.

---

## Model 1: Satellite Sandbar Segmentation (Sentinel-2 L2A)

- **Scene-Grouped Chronological Split:** 73 train scenes, 15 val scenes, 17 held-out test scenes (25500 test pixels).

| Model | Test Macro-F1 | Test Accuracy | Sandbar IoU | Sandbar Precision | Sandbar Recall |
|---|---:|---:|---:|---:|---:|
| Spectral Rule Baseline | 0.9317 | 0.9307 | 0.8285 | 0.8285 | 1.0 |
| **Pixel Random Forest (Production)** | **0.9658** | **0.9659** | **0.9107** | **0.9183** | **0.9909** |

### Observed Mouth Morphology Summary (105 Clear Scenes)
- **Date Range:** `2019-01-05` to `2026-12-09`
- **Latest Sandbar Area:** `120100.0` m²
- **Latest Est. Min Channel Width:** `60.0` m
- **Historical Min / Max Sandbar Area:** `9100.0` – `326300.0` m²

---

## Model 2: Siltation Risk Classifier (XGBoost + Optuna)

- **Chronological Holdout:** Train `2021-10-01` → `2025-11-22` (1514 rows) | Test `2025-11-23` → `2026-12-06` (379 rows)
- **CV Protocol:** `TimeSeriesSplit(n_splits=5, gap=14d)` | Optuna trials: 40 (Best CV Macro-F1: `0.6936`)

| Model | Test Macro-F1 (95% CI) | Test Accuracy | High-Risk Recall | ROC-AUC (OvR) |
|---|---:|---:|---:|---:|
| Majority Class Dummy | 0.2518 (0.2398–0.2637) | 0.6069 | 0.0 | — |
| Logistic Regression Baseline | 0.6594 (0.6083–0.7102) | 0.6966 | 0.7447 | 0.8674 |
| **Optuna-Tuned XGBoost (Production)** | **0.7351 (0.678–0.7767)** | **0.7995** | **0.6383** | **0.912** |

### Holdout Slice Performance

| Slice | Samples | Macro-F1 | Accuracy |
|---|---:|---:|---:|
| `source_satellite_observed` | 97 | 0.3429 | 0.5773 |
| `source_physics_proxy` | 282 | 0.8413 | 0.8759 |
| `monsoon_jun_sep` | 122 | 0.854 | 0.877 |
| `non_monsoon` | 257 | 0.3643 | 0.7626 |
