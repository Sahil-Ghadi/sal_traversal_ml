"""Integration tests for the FastAPI Channel Safety Board microservice."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

from inference_api.main import ServiceState, create_app
from src.siltation.build_dataset import SILTATION_FEATURES, engineer_features
from tests.test_siltation_pipeline import _synthetic_metocean_daily


def _build_mock_service_state(tmp_path: Path) -> ServiceState:
    app = create_app()
    state = ServiceState(app.state.service.cfg if hasattr(app.state, "service") else __import__("src.common.config_loader", fromlist=["load_config"]).load_config())

    # Train lightweight in-memory XGBoost classifier
    feat_df = engineer_features(_synthetic_metocean_daily(30))
    X = feat_df[SILTATION_FEATURES].to_numpy(dtype=np.float32)
    y = np.tile([0, 1, 2], 10)
    clf = XGBClassifier(n_estimators=10, max_depth=3, objective="multi:softprob", num_class=3, random_state=42)
    clf.fit(X, y)

    model_path = tmp_path / "xgb.joblib"
    joblib.dump(clf, model_path)

    state.siltation_model = joblib.load(model_path)
    state.siltation_explainer = shap.TreeExplainer(state.siltation_model)
    state.siltation_schema = {"features": SILTATION_FEATURES}
    state.sandbar_metrics = pd.DataFrame(
        [
            {"scene_id": "S2A_TEST_1", "date": "2025-01-15", "sandbar_area_m2": 24000.0, "water_area_m2": 80000.0, "min_channel_width_m": 80.0},
            {"scene_id": "S2A_TEST_2", "date": "2025-02-15", "sandbar_area_m2": 26500.0, "water_area_m2": 77500.0, "min_channel_width_m": 72.0},
        ]
    )
    feat_overlay = {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[[73.94, 15.14], [73.945, 15.14], [73.945, 15.145], [73.94, 15.145], [73.94, 15.14]]]},
        "properties": {"scene_id": "S2A_TEST_2", "date": "2025-02-15", "area_m2": 26500.0},
    }
    state.sandbar_overlays = {"type": "FeatureCollection", "features": [feat_overlay]}
    state.sandbar_latest = {"type": "FeatureCollection", "features": [feat_overlay]}
    return state


def test_api_endpoints(tmp_path: Path) -> None:
    app = create_app()
    with TestClient(app) as client:
        app.state.service = _build_mock_service_state(tmp_path)

        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["advisory_only"] is True
        assert body["models"]["siltation_classifier_loaded"] is True

        r_trends = client.get("/api/v1/sandbar/trends")
        assert r_trends.status_code == 200
        assert r_trends.json()["summary"]["net_area_change_m2"] == 2500.0

        r_overlay = client.get("/api/v1/sandbar/overlay?date=2025-02-15")
        assert r_overlay.status_code == 200
        assert len(r_overlay.json()["features"]) == 1

        payload = {
            "use_live_forecast": False,
            "metocean_history": [
                {
                    "date": "2025-07-10",
                    "wave_height_mean": 2.4,
                    "wave_height_max": 3.2,
                    "wave_period_mean": 10.0,
                    "wave_direction_deg": 255.0,
                    "swell_height_mean": 1.8,
                    "swell_period_mean": 11.0,
                    "precip_sum_mm": 65.0,
                    "wind_speed_mean": 22.0,
                    "wind_speed_max": 34.0,
                    "wind_gusts_max": 48.0,
                    "wind_direction_deg": 250.0,
                    "surface_pressure_mean": 1004.0,
                }
            ],
        }
        r_pred = client.post("/api/v1/siltation/predict", json=payload)
        assert r_pred.status_code == 200
        pred = r_pred.json()
        assert pred["predicted_risk"] in ("Low", "Moderate", "High")
        assert len(pred["top_drivers"]) == 3
        assert abs(sum(pred["probabilities"].values()) - 1.0) < 0.02
        assert pred["advisory_only"] is True

        # Root endpoint check
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "/api/v1/advisory/decision-context" in r_root.json()["endpoints"]

        # Decision context endpoint: overnight storm jump should flag yesterday's report as potentially misleading
        dc_payload = {
            "use_live_forecast": False,
            "forecast_days": 2,
            "latest_report_date": "2025-07-09",
            "older_channel_reports": [
                {"date": "2025-07-01", "reported_min_depth_m": 2.8, "reported_min_width_m": 55.0, "status": "clear"},
                {"date": "2025-07-09", "reported_min_depth_m": 2.4, "reported_min_width_m": 48.0, "status": "shoaling"},
            ],
            "metocean_history": [
                {
                    "date": "2025-07-09",
                    "wave_height_mean": 0.6,
                    "wave_height_max": 0.8,
                    "wave_period_mean": 7.0,
                    "wave_direction_deg": 255.0,
                    "swell_height_mean": 0.4,
                    "swell_period_mean": 8.0,
                    "precip_sum_mm": 0.0,
                    "wind_speed_mean": 8.0,
                    "wind_speed_max": 12.0,
                    "wind_gusts_max": 16.0,
                    "wind_direction_deg": 250.0,
                    "surface_pressure_mean": 1012.0,
                },
                {
                    "date": "2025-07-10",
                    "wave_height_mean": 2.5,
                    "wave_height_max": 3.4,
                    "wave_period_mean": 10.5,
                    "wave_direction_deg": 255.0,
                    "swell_height_mean": 2.0,
                    "swell_period_mean": 11.5,
                    "precip_sum_mm": 90.0,
                    "wind_speed_mean": 25.0,
                    "wind_speed_max": 38.0,
                    "wind_gusts_max": 54.0,
                    "wind_direction_deg": 250.0,
                    "surface_pressure_mean": 1003.0,
                },
            ],
        }
        r_dc = client.post("/api/v1/advisory/decision-context", json=dc_payload)
        assert r_dc.status_code == 200
        dc = r_dc.json()
        assert dc["stream_3_historical_trends"]["older_channel_reports_summary"]["depth_trend_m"] == -0.4
        assert dc["freshness_and_shift_alert"]["may_be_misleading_today"] is True
        assert dc["freshness_and_shift_alert"]["validity_status"] == "potentially_misleading_inspect"
        assert dc["advisory_only"] is True
