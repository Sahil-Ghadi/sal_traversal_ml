# `sal-river-ml` — River Sal Mouth Environmental ML Platform

Modular training, tuning, evaluation, and FastAPI serving repository for the **Channel Safety Board** maritime safety platform covering the **River Sal mouth near Cutbona and Betul, Goa** (`center: 15.145°N, 73.945°E`, `bbox: [73.930, 15.130, 73.960, 15.160]`).

> [!IMPORTANT]
> **Operational & Safety Boundary**
> Neither model predicts "safe navigation paths" or certifies a passage as safe.
> - **Model 1 (Satellite Sandbar Segmentation)** extracts historical sandbar polygons, surface area ($\text{m}^2$), and estimated minimum channel mouth width ($\text{m}$) from Sentinel-2 L2A imagery to track accretion and erosion trends.
> - **Model 2 (Siltation Risk Classifier)** forecasts `Low`, `Moderate`, or `High` sandbar-shifting / siltation risk with SHAP driver explanations to prompt harbour coordinators to inspect the channel.

---

## Repository Structure

```text
sal-river-ml/
├── configs/
│   └── config.yaml              # AOI bbox, CRS, thresholds, model & Optuna hyperparams
├── data/
│   ├── raw/                     # Sentinel-2 AOI bands & Open-Meteo JSON/CSV caches
│   └── processed/               # Spectral feature stacks, masks, sandbar_metrics.csv, dataset
├── src/
│   ├── common/
│   │   └── config_loader.py     # Pydantic config validation & path/logging utilities
│   ├── satellite/
│   │   ├── fetch_sentinel.py    # AOI-clipped Sentinel-2 L2A download via Planetary Computer STAC
│   │   ├── features.py          # 20m->10m B11/SCL resampling, NDWI/MNDWI/NDVI/BSI, weak masks
│   │   ├── train_sandbar.py     # Scene-grouped Pixel Random Forest + optional MobileNetV2 U-Net
│   │   └── extract_trends.py    # Sandbar GeoJSON overlays + minimum channel width (sandbar_metrics.csv)
│   └── siltation/
│       ├── fetch_metocean.py    # Open-Meteo Marine & Weather Archive + live forecast fetcher
│       ├── build_dataset.py     # Shared causal rolling features + satellite-anchored & proxy labels
│       ├── train_siltation.py   # Chronological split + TimeSeriesSplit Optuna XGBoost + eval report
│       └── explain.py           # SHAP global importance & per-prediction top-3 driver payloads
├── artifacts/                   # Production models, GeoJSON overlays, schemas, evaluation_report.md
├── inference_api/
│   └── main.py                  # FastAPI microservice for Channel Safety Board consumption
├── tests/                       # Unit & FastAPI integration tests
├── requirements.txt
└── README.md
```

---

## Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

_(Optional for `--model unet` in `train_sandbar.py`: install `torch` and `torchvision` into `.venv`.)_

---

## End-to-End Pipeline Runbook

### 1. Model 1 — Satellite Sandbar Segmentation & Trend Extraction
```powershell
.\.venv\Scripts\python.exe -m src.satellite.fetch_sentinel
.\.venv\Scripts\python.exe -m src.satellite.features
.\.venv\Scripts\python.exe -m src.satellite.train_sandbar --model rf
.\.venv\Scripts\python.exe -m src.satellite.extract_trends
```

### 2. Model 2 — Metocean Siltation Risk Classifier & SHAP
```powershell
.\.venv\Scripts\python.exe -m src.siltation.fetch_metocean
.\.venv\Scripts\python.exe -m src.siltation.build_dataset
.\.venv\Scripts\python.exe -m src.siltation.train_siltation
.\.venv\Scripts\python.exe -m src.siltation.explain
```

### 3. Run Automated Tests
```powershell
.\.venv\Scripts\pytest.exe -v tests/
```

### 4. Serve FastAPI Microservice
```powershell
.\.venv\Scripts\uvicorn.exe inference_api.main:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

---

## Microservice Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Readiness check, loaded model metadata, latest satellite pass date, safety notice |
| `GET` | `/api/v1/sandbar/trends` | Time series of sandbar area ($\text{m}^2$) and estimated min channel width ($\text{m}$) |
| `GET` | `/api/v1/sandbar/overlay` | Latest (or `?date=YYYY-MM-DD`) GeoJSON sandbar polygon overlay |
| `POST` | `/api/v1/siltation/predict` | `Low` / `Moderate` / `High` risk prediction + class probabilities + top-3 SHAP drivers |
| `GET` | `/api/v1/siltation/forecast` | 7-day daily siltation risk forecast with per-day SHAP explanations |
| `GET` / `POST` | `/api/v1/advisory/decision-context` | Combined historical trends (satellite + older reports), current forecast, and "yesterday's info may be misleading today" staleness/shift alert |
| `GET` | `/api/v1/model-card` | Evaluation metrics, baselines, feature metadata, and operational boundaries |
