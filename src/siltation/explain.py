"""SHAP global summaries and per-prediction top-3 driver payloads for Model 2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common.config_loader import AppConfig, ensure_project_dirs, get_logger, load_config
from src.siltation.build_dataset import FEATURE_METADATA, SILTATION_FEATURES

logger = get_logger(__name__)

FEATURE_META_BY_NAME: dict[str, dict[str, str]] = {item["name"]: item for item in FEATURE_METADATA}


def _normalize_shap_array(raw_shap: Any, n_classes: int = 3) -> np.ndarray:
    """Normalize SHAP output across versions into shape (n_samples, n_features, n_classes)."""
    if isinstance(raw_shap, list):
        # Older SHAP returns list of [ (N, F), ... ] length C
        return np.stack([np.asarray(arr) for arr in raw_shap], axis=-1)
    arr = np.asarray(raw_shap)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim == 3 and arr.shape[-1] == n_classes:
        return arr
    if arr.ndim == 3 and arr.shape[0] == n_classes:
        return np.transpose(arr, (1, 2, 0))
    return arr


def explain_single_prediction(
    explainer: shap.TreeExplainer,
    X_row: pd.DataFrame | np.ndarray,
    predicted_class_idx: int,
    feature_names: list[str] | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Return the top-k SHAP driver payloads explaining a single siltation risk prediction."""
    feat_names = feature_names or SILTATION_FEATURES
    if isinstance(X_row, pd.DataFrame):
        values = X_row[feat_names].iloc[0].to_numpy(dtype=np.float32)
        X_arr = values[np.newaxis, :]
    else:
        arr = np.asarray(X_row, dtype=np.float32)
        X_arr = arr.reshape(1, -1)
        values = X_arr[0]

    raw_shap = explainer.shap_values(X_arr)
    shap_3d = _normalize_shap_array(raw_shap, n_classes=3)
    cls_idx = min(max(int(predicted_class_idx), 0), shap_3d.shape[-1] - 1)
    cls_shap = shap_3d[0, :, cls_idx]

    ranked_indices = np.argsort(np.abs(cls_shap))[::-1][:top_k]
    drivers: list[dict[str, Any]] = []
    for idx in ranked_indices:
        fname = feat_names[int(idx)]
        meta = FEATURE_META_BY_NAME.get(fname, {"label": fname, "unit": ""})
        val = float(values[int(idx)])
        s_val = float(cls_shap[int(idx)])
        direction = "increases_likelihood" if s_val >= 0 else "decreases_likelihood"
        unit_str = f" {meta['unit']}" if meta.get("unit") and meta["unit"] != "index" else ""
        drivers.append(
            {
                "feature": fname,
                "label": meta["label"],
                "value": round(val, 3),
                "unit": meta.get("unit", ""),
                "shap_value": round(s_val, 4),
                "direction": direction,
                "summary": f"{meta['label']} ({val:.2f}{unit_str}) {direction.replace('_', ' ')} (SHAP {s_val:+.3f})",
            }
        )
    return drivers


def generate_global_shap(cfg: AppConfig) -> dict[str, Any]:
    """Compute global SHAP feature importance and export JSON + summary plot artifacts."""
    dirs = ensure_project_dirs(cfg)
    artifacts_dir = dirs["artifacts_dir"]
    model_path = artifacts_dir / "siltation_xgb_model.joblib"
    dataset_path = dirs["processed_dir"] / "siltation_dataset.csv"

    if not model_path.exists():
        raise FileNotFoundError(f"Trained XGBoost model missing at {model_path}. Run train_siltation.py first.")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Siltation dataset missing at {dataset_path}. Run build_dataset.py first.")

    model = joblib.load(model_path)
    df = pd.read_csv(dataset_path)
    bg_n = min(int(cfg.siltation_model["shap"]["background_samples"]), len(df))
    sample_df = df.tail(bg_n).reset_index(drop=True)
    X_sample = sample_df[SILTATION_FEATURES].to_numpy(dtype=np.float32)

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_sample)
    shap_3d = _normalize_shap_array(raw_shap, n_classes=len(cfg.siltation_model["classes"]))

    # Mean |SHAP| per feature averaged across classes & per class
    mean_abs_per_class = np.mean(np.abs(shap_3d), axis=0)  # (F, C)
    overall_mean_abs = np.mean(mean_abs_per_class, axis=1)  # (F,)

    class_names = list(cfg.siltation_model["classes"])
    ranking: list[dict[str, Any]] = []
    for idx in np.argsort(overall_mean_abs)[::-1]:
        fname = SILTATION_FEATURES[int(idx)]
        meta = FEATURE_META_BY_NAME.get(fname, {"label": fname, "unit": ""})
        ranking.append(
            {
                "feature": fname,
                "label": meta["label"],
                "mean_abs_shap": round(float(overall_mean_abs[int(idx)]), 5),
                "per_class_mean_abs_shap": {
                    class_names[c]: round(float(mean_abs_per_class[int(idx), c]), 5)
                    for c in range(len(class_names))
                },
            }
        )

    # Example top-3 driver payload on the latest observation
    latest_pred = int(model.predict(X_sample[-1:])[0])
    latest_drivers = explain_single_prediction(
        explainer,
        X_sample[-1:],
        latest_pred,
        SILTATION_FEATURES,
        top_k=int(cfg.siltation_model["shap"]["top_k_drivers"]),
    )

    summary_payload = {
        "n_evaluated_samples": int(len(X_sample)),
        "global_feature_importance": ranking,
        "latest_observation_example": {
            "date": str(sample_df["date"].iloc[-1]),
            "predicted_risk": class_names[latest_pred],
            "top_drivers": latest_drivers,
        },
        "safety_disclaimer": cfg.project.safety_disclaimer,
    }
    summary_json = artifacts_dir / "shap_global_summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Plot top 12 global SHAP features
    top_n = ranking[:12][::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh([item["label"] for item in top_n], [item["mean_abs_shap"] for item in top_n], color="#1f6feb")
    ax.set_xlabel("Mean |SHAP value| across Low / Moderate / High classes")
    ax.set_title("River Sal Siltation Risk Classifier — Global SHAP Feature Drivers")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plot_path = artifacts_dir / "shap_summary.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    logger.info("Generated global SHAP summary -> %s & %s", summary_json, plot_path)
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SHAP global summary and sample driver payloads.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    generate_global_shap(cfg)


if __name__ == "__main__":
    main()
