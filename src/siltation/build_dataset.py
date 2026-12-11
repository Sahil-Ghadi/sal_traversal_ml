"""Causal metocean feature engineering and satellite-anchored + physics-proxy siltation labeling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config_loader import AppConfig, ensure_project_dirs, get_logger, load_config

logger = get_logger(__name__)

# Ordered model feature list + human-readable labels/units for SHAP & API payloads
FEATURE_METADATA: list[dict[str, str]] = [
    {"name": "wave_height_mean", "label": "Daily Mean Significant Wave Height", "unit": "m"},
    {"name": "wave_height_max", "label": "Daily Peak Wave Height", "unit": "m"},
    {"name": "wave_period_mean", "label": "Daily Mean Wave Period", "unit": "s"},
    {"name": "swell_height_mean", "label": "Daily Mean Swell Wave Height", "unit": "m"},
    {"name": "swell_height_max", "label": "Daily Peak Swell Wave Height", "unit": "m"},
    {"name": "wave_energy_flux", "label": "Daily Wave Energy Flux (Hs^2 * Tp)", "unit": "m^2*s"},
    {"name": "swell_energy_flux", "label": "Daily Swell Energy Flux", "unit": "m^2*s"},
    {"name": "onshore_wave_alignment", "label": "Onshore Wave Incidence Alignment (cos)", "unit": "index"},
    {"name": "onshore_wave_power", "label": "Onshore-Directed Wave Power", "unit": "m^2*s"},
    {"name": "wave_height_mean_3d", "label": "3-Day Mean Wave Height", "unit": "m"},
    {"name": "wave_height_max_7d", "label": "7-Day Max Wave Height", "unit": "m"},
    {"name": "wave_energy_mean_3d", "label": "3-Day Mean Wave Energy Flux", "unit": "m^2*s"},
    {"name": "wave_energy_mean_7d", "label": "7-Day Mean Wave Energy Flux", "unit": "m^2*s"},
    {"name": "wave_energy_max_14d", "label": "14-Day Peak Wave Energy Flux", "unit": "m^2*s"},
    {"name": "onshore_wave_power_7d", "label": "7-Day Mean Onshore Wave Power", "unit": "m^2*s"},
    {"name": "swell_height_mean_7d", "label": "7-Day Mean Swell Height", "unit": "m"},
    {"name": "precip_sum_mm", "label": "Daily Rainfall", "unit": "mm"},
    {"name": "precip_sum_3d", "label": "3-Day Cumulative Rainfall (Runoff Proxy)", "unit": "mm"},
    {"name": "precip_sum_7d", "label": "7-Day Cumulative Rainfall (Runoff Proxy)", "unit": "mm"},
    {"name": "precip_sum_14d", "label": "14-Day Cumulative Rainfall (Watershed Load)", "unit": "mm"},
    {"name": "precip_sum_30d", "label": "30-Day Cumulative Rainfall (Monsoon Saturation)", "unit": "mm"},
    {"name": "wind_speed_max", "label": "Daily Peak Wind Speed (10m)", "unit": "km/h"},
    {"name": "wind_gusts_max_7d", "label": "7-Day Peak Wind Gusts", "unit": "km/h"},
    {"name": "wind_onshore_stress_3d", "label": "3-Day Onshore Wind Stress Proxy", "unit": "km^2/h^2"},
    {"name": "pressure_drop_3d", "label": "3-Day Surface Pressure Drop", "unit": "hPa"},
    {"name": "tidal_spring_index", "label": "Spring-Neap Lunar Tidal Cycle Index", "unit": "0-1"},
    {"name": "sin_doy", "label": "Seasonal Cycle (sin day-of-year)", "unit": "index"},
    {"name": "cos_doy", "label": "Seasonal Cycle (cos day-of-year)", "unit": "index"},
    {"name": "latest_sandbar_area_m2", "label": "Latest Observed Sandbar Area", "unit": "m^2"},
    {"name": "latest_min_width_m", "label": "Latest Observed Min Channel Width", "unit": "m"},
    {"name": "days_since_last_sat_obs", "label": "Days Since Last Clear Sentinel-2 Pass", "unit": "days"},
]

SILTATION_FEATURES: list[str] = [item["name"] for item in FEATURE_METADATA]


def engineer_features(
    metocean_daily: pd.DataFrame,
    sandbar_metrics: pd.DataFrame | None = None,
    coast_normal_deg: float = 255.0,
    lunar_reference_date: str = "2021-01-13",
) -> pd.DataFrame:
    """
    Transform daily metocean observations into strictly causal ML features.

    Shared by both offline dataset construction and live FastAPI inference to eliminate
    train-serve skew. All rolling windows are strictly backward-looking.
    """
    df = metocean_daily.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values("date_dt").reset_index(drop=True)

    # Physical wave & wind projections onto Goa coast normal (~255 deg WSW)
    wave_dir_rad = np.deg2rad(df["wave_direction_deg"].fillna(coast_normal_deg) - coast_normal_deg)
    wind_dir_rad = np.deg2rad(df["wind_direction_deg"].fillna(coast_normal_deg) - coast_normal_deg)

    df["wave_energy_flux"] = (df["wave_height_mean"].clip(lower=0) ** 2) * df["wave_period_mean"].clip(lower=1.0)
    df["swell_energy_flux"] = (df["swell_height_mean"].clip(lower=0) ** 2) * df["swell_period_mean"].clip(lower=1.0)
    df["onshore_wave_alignment"] = np.cos(wave_dir_rad)
    df["onshore_wave_power"] = df["wave_energy_flux"] * np.maximum(0.0, df["onshore_wave_alignment"])

    wind_onshore_daily = (df["wind_speed_max"].clip(lower=0) ** 2) * np.maximum(0.0, np.cos(wind_dir_rad))

    # Strictly backward-looking rolling windows
    df["wave_height_mean_3d"] = df["wave_height_mean"].rolling(3, min_periods=1).mean()
    df["wave_height_max_7d"] = df["wave_height_max"].rolling(7, min_periods=1).max()
    df["wave_energy_mean_3d"] = df["wave_energy_flux"].rolling(3, min_periods=1).mean()
    df["wave_energy_mean_7d"] = df["wave_energy_flux"].rolling(7, min_periods=1).mean()
    df["wave_energy_max_14d"] = df["wave_energy_flux"].rolling(14, min_periods=1).max()
    df["onshore_wave_power_7d"] = df["onshore_wave_power"].rolling(7, min_periods=1).mean()
    df["swell_height_mean_7d"] = df["swell_height_mean"].rolling(7, min_periods=1).mean()

    df["precip_sum_3d"] = df["precip_sum_mm"].rolling(3, min_periods=1).sum()
    df["precip_sum_7d"] = df["precip_sum_mm"].rolling(7, min_periods=1).sum()
    df["precip_sum_14d"] = df["precip_sum_mm"].rolling(14, min_periods=1).sum()
    df["precip_sum_30d"] = df["precip_sum_mm"].rolling(30, min_periods=1).sum()

    df["wind_gusts_max_7d"] = df["wind_gusts_max"].rolling(7, min_periods=1).max()
    df["wind_onshore_stress_3d"] = wind_onshore_daily.rolling(3, min_periods=1).mean()
    df["pressure_drop_3d"] = (
        df["surface_pressure_mean"].rolling(3, min_periods=1).max() - df["surface_pressure_mean"]
    ).clip(lower=0.0)

    # Astronomical spring-neap cycle (~14.765294 days half-synodic period)
    ref_dt = pd.Timestamp(lunar_reference_date)
    days_since_new = (df["date_dt"] - ref_dt).dt.total_seconds() / 86400.0
    df["tidal_spring_index"] = 0.5 * (1.0 + np.cos(2.0 * np.pi * days_since_new / 14.765294))

    doy = df["date_dt"].dt.day_of_year
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    # Strictly backward as-of merge with Sentinel-2 morphological observations (no future leakage)
    default_area = 25000.0
    default_width = 75.0
    if sandbar_metrics is not None and not sandbar_metrics.empty:
        sat = sandbar_metrics.copy()
        sat["sat_dt"] = pd.to_datetime(sat["date"])
        sat = sat.sort_values("sat_dt").drop_duplicates("sat_dt")
        sat_area_med = float(sat["sandbar_area_m2"].median()) if sat["sandbar_area_m2"].notna().any() else default_area
        sat_width_med = float(sat["min_channel_width_m"].median()) if sat["min_channel_width_m"].notna().any() else default_width

        merged = pd.merge_asof(
            df[["date_dt"]],
            sat[["sat_dt", "sandbar_area_m2", "min_channel_width_m"]],
            left_on="date_dt",
            right_on="sat_dt",
            direction="backward",
        )
        df["latest_sandbar_area_m2"] = merged["sandbar_area_m2"].fillna(sat_area_med)
        df["latest_min_width_m"] = merged["min_channel_width_m"].fillna(sat_width_med)
        days_gap = (merged["date_dt"] - merged["sat_dt"]).dt.days
        df["days_since_last_sat_obs"] = days_gap.fillna(60.0).clip(lower=0.0, upper=180.0)
    else:
        df["latest_sandbar_area_m2"] = default_area
        df["latest_min_width_m"] = default_width
        df["days_since_last_sat_obs"] = 30.0

    # Ensure finite float32/float64 values
    for col in SILTATION_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").ffill().bfill().fillna(0.0)

    return df


def compute_physics_mobility_index(df: pd.DataFrame) -> np.ndarray:
    """
    Compute continuous [0, ~1.4] estuarine sediment-mobility proxy for River Sal bar.

    Combines littoral wave power (onshore wave energy flux), SW monsoon river runoff
    (14-day rainfall), storm gusts, and spring-tide current amplification.
    """
    wave_term = np.clip(df["onshore_wave_power_7d"] / 45.0, 0.0, 1.5)
    swell_term = np.clip(df["wave_height_max_7d"] / 3.0, 0.0, 1.5)
    runoff_term = np.clip(df["precip_sum_14d"] / 250.0, 0.0, 1.5)
    wind_term = np.clip(df["wind_gusts_max_7d"] / 55.0, 0.0, 1.2)
    tide_amp = 0.85 + 0.30 * df["tidal_spring_index"]

    raw_index = (0.36 * wave_term + 0.24 * swell_term + 0.26 * runoff_term + 0.14 * wind_term) * tide_amp
    return np.clip(raw_index, 0.0, 1.5).astype(np.float64)


def assign_siltation_labels(
    feat_df: pd.DataFrame,
    sandbar_metrics: pd.DataFrame | None,
    cfg: AppConfig,
) -> pd.DataFrame:
    """Assign Low (0), Moderate (1), High (2) risk labels with satellite anchors + physics proxy."""
    out = feat_df.copy()
    lbl_cfg = cfg.siltation_model["labeling"]
    mod_th = float(lbl_cfg["moderate_index_threshold"])
    high_th = float(lbl_cfg["high_index_threshold"])
    half_win = int(lbl_cfg["satellite_anchor_half_window_days"])
    sat_w = float(lbl_cfg["satellite_sample_weight"])
    proxy_w = float(lbl_cfg["proxy_sample_weight"])

    phys_idx = compute_physics_mobility_index(out)
    out["physics_mobility_index"] = np.round(phys_idx, 4)

    # Default physics-proxy classes
    labels = np.where(phys_idx >= high_th, 2, np.where(phys_idx >= mod_th, 1, 0)).astype(np.int64)
    sources = np.array(["physics_proxy"] * len(out), dtype=object)
    weights = np.full(len(out), proxy_w, dtype=np.float32)

    # Override around real Sentinel-2 morphological transitions
    if sandbar_metrics is not None and len(sandbar_metrics) >= 2:
        sat = sandbar_metrics.copy()
        sat["sat_dt"] = pd.to_datetime(sat["date"])
        sat = sat.sort_values("sat_dt").reset_index(drop=True)

        # Compute daily morphological change rate between consecutive clear scenes (<= 45 days apart)
        sat["dt_days"] = sat["sat_dt"].diff().dt.days
        sat["abs_area_rate"] = sat["sandbar_area_m2"].diff().abs() / sat["dt_days"].replace(0, np.nan)
        sat["width_narrowing"] = (-sat["min_channel_width_m"].diff()).clip(lower=0.0) / sat["dt_days"].replace(0, np.nan)

        valid_trans = sat[(sat["dt_days"] > 0) & (sat["dt_days"] <= 45) & sat["abs_area_rate"].notna()].copy()
        if not valid_trans.empty:
            area_scale = max(float(valid_trans["abs_area_rate"].quantile(0.75)), 50.0)
            width_scale = max(float(valid_trans["width_narrowing"].quantile(0.75)), 0.25)
            valid_trans["morph_score"] = (
                0.60 * (valid_trans["abs_area_rate"] / area_scale)
                + 0.40 * (valid_trans["width_narrowing"] / width_scale)
            )
            q_mod = float(valid_trans["morph_score"].quantile(0.45))
            q_high = float(valid_trans["morph_score"].quantile(0.80))

            for _, srow in valid_trans.iterrows():
                score = float(srow["morph_score"])
                cls_sat = 2 if score >= max(q_high, 0.90) else (1 if score >= max(q_mod, 0.45) else 0)
                anchor_dt = srow["sat_dt"]
                mask_win = (out["date_dt"] >= anchor_dt - pd.Timedelta(days=half_win)) & (
                    out["date_dt"] <= anchor_dt + pd.Timedelta(days=half_win)
                )
                labels[mask_win.to_numpy()] = cls_sat
                sources[mask_win.to_numpy()] = "satellite_observed"
                weights[mask_win.to_numpy()] = sat_w

    class_names = cfg.siltation_model["classes"]
    out["siltation_risk_code"] = labels
    out["siltation_risk"] = [class_names[int(c)] for c in labels]
    out["label_source"] = sources
    out["sample_weight"] = weights
    return out


def build_siltation_dataset(cfg: AppConfig) -> pd.DataFrame:
    """Build and save the full daily siltation training dataset and feature schema."""
    dirs = ensure_project_dirs(cfg)
    metocean_path = dirs["raw_metocean_dir"] / "metocean_daily.csv"
    if not metocean_path.exists():
        raise FileNotFoundError(f"Metocean daily file missing at {metocean_path}. Run fetch_metocean.py first.")

    metocean_df = pd.read_csv(metocean_path)
    sat_path = dirs["processed_dir"] / "sandbar_metrics.csv"
    sat_df = pd.read_csv(sat_path) if sat_path.exists() else None

    feat_df = engineer_features(
        metocean_df,
        sandbar_metrics=sat_df,
        coast_normal_deg=float(cfg.aoi.coast_normal_deg),
        lunar_reference_date=str(cfg.siltation_model["lunar_reference_date"]),
    )
    dataset = assign_siltation_labels(feat_df, sat_df, cfg)

    out_csv = dirs["processed_dir"] / "siltation_dataset.csv"
    dataset.drop(columns=["date_dt"]).to_csv(out_csv, index=False)

    schema_path = dirs["artifacts_dir"] / "siltation_feature_schema.json"
    schema_payload = {
        "features": SILTATION_FEATURES,
        "feature_metadata": FEATURE_METADATA,
        "classes": {str(i): name for i, name in enumerate(cfg.siltation_model["classes"])},
        "coast_normal_deg": cfg.aoi.coast_normal_deg,
        "lunar_reference_date": cfg.siltation_model["lunar_reference_date"],
        "safety_disclaimer": cfg.project.safety_disclaimer,
    }
    schema_path.write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")

    counts = dataset["siltation_risk"].value_counts().to_dict()
    src_counts = dataset["label_source"].value_counts().to_dict()
    logger.info("Built siltation dataset (%d rows) -> %s | classes=%s | sources=%s", len(dataset), out_csv, counts, src_counts)
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Build causal rolling metocean + satellite dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    build_siltation_dataset(cfg)


if __name__ == "__main__":
    main()
