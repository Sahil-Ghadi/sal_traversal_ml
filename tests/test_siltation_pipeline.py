"""Unit tests for Model 2 metocean aggregation, causal feature causality, and SHAP payloads."""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
import shap

from src.siltation.build_dataset import SILTATION_FEATURES, engineer_features
from src.siltation.explain import explain_single_prediction
from src.siltation.fetch_metocean import aggregate_hourly_to_daily
from src.siltation.train_siltation import chronological_train_test_split


def _synthetic_metocean_daily(n_days: int = 45) -> pd.DataFrame:
    dates = pd.date_range("2025-05-01", periods=n_days, freq="D").strftime("%Y-%m-%d")
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "date": dates,
            "wave_height_mean": rng.uniform(0.5, 2.5, n_days),
            "wave_height_max": rng.uniform(1.0, 3.5, n_days),
            "wave_period_mean": rng.uniform(6.0, 12.0, n_days),
            "wave_period_max": rng.uniform(8.0, 14.0, n_days),
            "wave_direction_deg": rng.uniform(220.0, 280.0, n_days),
            "swell_height_mean": rng.uniform(0.4, 2.0, n_days),
            "swell_height_max": rng.uniform(0.8, 2.5, n_days),
            "swell_period_mean": rng.uniform(7.0, 13.0, n_days),
            "swell_direction_deg": rng.uniform(230.0, 270.0, n_days),
            "precip_sum_mm": rng.uniform(0.0, 45.0, n_days),
            "rain_sum_mm": rng.uniform(0.0, 45.0, n_days),
            "wind_speed_mean": rng.uniform(8.0, 25.0, n_days),
            "wind_speed_max": rng.uniform(12.0, 40.0, n_days),
            "wind_gusts_max": rng.uniform(18.0, 55.0, n_days),
            "wind_direction_deg": rng.uniform(210.0, 290.0, n_days),
            "surface_pressure_mean": rng.uniform(1004.0, 1013.0, n_days),
            "surface_pressure_min": rng.uniform(1001.0, 1011.0, n_days),
        }
    )


def test_circular_mean_wraps_across_north() -> None:
    times = ["2025-01-01T00:00", "2025-01-01T12:00"]
    m_hr = pd.DataFrame(
        {
            "time": times,
            "wave_height": [1.0, 1.0],
            "wave_period": [8.0, 8.0],
            "wave_direction": [350.0, 10.0],
            "swell_wave_height": [0.5, 0.5],
            "swell_wave_period": [9.0, 9.0],
            "swell_wave_direction": [355.0, 5.0],
        }
    )
    w_hr = pd.DataFrame(
        {
            "time": times,
            "precipitation": [0.0, 2.0],
            "rain": [0.0, 2.0],
            "wind_speed_10m": [10.0, 14.0],
            "wind_gusts_10m": [15.0, 20.0],
            "wind_direction_10m": [350.0, 10.0],
            "surface_pressure": [1010.0, 1012.0],
        }
    )
    daily = aggregate_hourly_to_daily(m_hr, w_hr)
    assert len(daily) == 1
    deg = float(daily["wave_direction_deg"].iloc[0])
    assert deg < 1.0 or deg > 359.0


def test_engineer_features_is_strictly_causal() -> None:
    df1 = _synthetic_metocean_daily(30)
    df2 = df1.copy()
    # Mutate final day strongly; earlier days must remain bit-for-bit identical
    df2.loc[29, "precip_sum_mm"] = 500.0
    df2.loc[29, "wave_height_max"] = 8.0

    f1 = engineer_features(df1)
    f2 = engineer_features(df2)

    for col in SILTATION_FEATURES:
        assert np.allclose(f1.loc[:28, col], f2.loc[:28, col]), f"Future leakage detected in {col}"


def test_chronological_split_and_shap_top3() -> None:
    df_raw = _synthetic_metocean_daily(60)
    feat_df = engineer_features(df_raw)
    feat_df["siltation_risk_code"] = np.tile([0, 1, 2], 20)

    train_df, test_df = chronological_train_test_split(feat_df, test_frac=0.2)
    assert train_df["date"].max() < test_df["date"].min()

    X = train_df[SILTATION_FEATURES].to_numpy(dtype=np.float32)
    y = train_df["siltation_risk_code"].to_numpy(dtype=np.int64)
    model = XGBClassifier(n_estimators=15, max_depth=3, objective="multi:softprob", num_class=3, random_state=42)
    model.fit(X, y)

    explainer = shap.TreeExplainer(model)
    drivers = explain_single_prediction(explainer, test_df[SILTATION_FEATURES].iloc[[0]], 2, SILTATION_FEATURES, top_k=3)
    assert len(drivers) == 3
    for d in drivers:
        assert set(["feature", "label", "value", "shap_value", "direction", "summary"]).issubset(d.keys())
        assert np.isfinite(d["shap_value"])
