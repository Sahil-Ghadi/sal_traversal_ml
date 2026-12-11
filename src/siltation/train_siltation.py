"""Train & Optuna-tune Model 2: XGBoost Siltation Risk Classifier with chronological TimeSeriesSplit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.common.config_loader import AppConfig, ensure_project_dirs, get_logger, load_config
from src.siltation.build_dataset import SILTATION_FEATURES

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def chronological_train_test_split(
    df: pd.DataFrame,
    test_frac: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-sorted dataframe chronologically without shuffling."""
    ordered = df.sort_values("date").reset_index(drop=True)
    split_idx = max(10, int(np.floor(len(ordered) * (1.0 - test_frac))))
    split_idx = min(split_idx, len(ordered) - 1)
    return ordered.iloc[:split_idx].reset_index(drop=True), ordered.iloc[split_idx:].reset_index(drop=True)


def _bootstrap_macro_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 400,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% bootstrap confidence interval for Macro-F1."""
    if len(y_true) < 5:
        val = float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0))
        return round(val, 4), round(val, 4)
    rng = np.random.default_rng(seed)
    scores = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(f1_score(y_true[idx], y_pred[idx], labels=[0, 1, 2], average="macro", zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _evaluate_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute comprehensive multi-class metrics including High-risk recall & ROC-AUC."""
    labels = [0, 1, 2]
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    ci_lo, ci_hi = _bootstrap_macro_f1_ci(y_true, y_pred)

    roc_auc = None
    if y_prob is not None and len(np.unique(y_true)) == len(labels):
        try:
            roc_auc = round(float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")), 4)
        except Exception:
            roc_auc = None

    high_recall = float(report.get("High", {}).get("recall", 0.0))
    return {
        "macro_f1": round(macro_f1, 4),
        "macro_f1_ci95": [ci_lo, ci_hi],
        "weighted_f1": round(weighted_f1, 4),
        "accuracy": round(acc, 4),
        "roc_auc_ovr": roc_auc,
        "high_risk_recall": round(high_recall, 4),
        "confusion_matrix": cm,
        "classification_report": report,
    }


def _slice_evaluation(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Evaluate performance on critical domain slices (satellite-anchored vs proxy, monsoon vs dry)."""
    slices: dict[str, Any] = {}
    if "label_source" in df_test.columns:
        for src in ("satellite_observed", "physics_proxy"):
            mask = (df_test["label_source"] == src).to_numpy()
            if np.sum(mask) >= 3:
                slices[f"source_{src}"] = {
                    "n_samples": int(np.sum(mask)),
                    "macro_f1": round(float(f1_score(y_true[mask], y_pred[mask], labels=[0, 1, 2], average="macro", zero_division=0)), 4),
                    "accuracy": round(float(accuracy_score(y_true[mask], y_pred[mask])), 4),
                }

    months = pd.to_datetime(df_test["date"]).dt.month
    monsoon_mask = months.isin([6, 7, 8, 9]).to_numpy()
    for name, m in (("monsoon_jun_sep", monsoon_mask), ("non_monsoon", ~monsoon_mask)):
        if np.sum(m) >= 5:
            slices[name] = {
                "n_samples": int(np.sum(m)),
                "macro_f1": round(float(f1_score(y_true[m], y_pred[m], labels=[0, 1, 2], average="macro", zero_division=0)), 4),
                "accuracy": round(float(accuracy_score(y_true[m], y_pred[m])), 4),
            }
    return slices


def train_siltation_classifier(cfg: AppConfig) -> dict[str, Any]:
    """Run chronological split, TimeSeriesSplit + Optuna XGBoost tuning, and baseline comparison."""
    dirs = ensure_project_dirs(cfg)
    dataset_path = dirs["processed_dir"] / "siltation_dataset.csv"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Siltation dataset not found at {dataset_path}. Run build_dataset.py first.")

    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=SILTATION_FEATURES + ["siltation_risk_code"]).reset_index(drop=True)
    class_names = list(cfg.siltation_model["classes"])

    split_cfg = cfg.siltation_model["split"]
    df_train, df_test = chronological_train_test_split(df, test_frac=float(split_cfg["test_frac"]))

    X_train = df_train[SILTATION_FEATURES].to_numpy(dtype=np.float32)
    y_train = df_train["siltation_risk_code"].to_numpy(dtype=np.int64)
    w_train_base = df_train["sample_weight"].to_numpy(dtype=np.float32) if "sample_weight" in df_train else np.ones(len(df_train))

    X_test = df_test[SILTATION_FEATURES].to_numpy(dtype=np.float32)
    y_test = df_test["siltation_risk_code"].to_numpy(dtype=np.int64)

    # 1. Baselines on identical chronological test set
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_metrics = _evaluate_classifier(y_test, dummy.predict(X_test), None, class_names)

    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
        ]
    )
    logreg.fit(X_train, y_train)
    logreg_metrics = _evaluate_classifier(y_test, logreg.predict(X_test), logreg.predict_proba(X_test), class_names)

    # 2. Optuna + TimeSeriesSplit with gap/embargo
    n_splits = min(int(split_cfg["cv_splits"]), max(2, len(df_train) // 40))
    gap = min(int(split_cfg["cv_gap_days"]), max(0, len(df_train) // (n_splits + 2)))
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    opt_cfg = cfg.siltation_model["optuna"]
    seed = int(opt_cfg["random_state"])

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 450),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
        fold_scores: list[float] = []
        for tr_idx, va_idx in tscv.split(X_train):
            y_tr = y_train[tr_idx]
            y_va = y_train[va_idx]
            if len(np.unique(y_tr)) < 3:
                continue
            cls_weights = compute_sample_weight("balanced", y_tr)
            fold_w = cls_weights * w_train_base[tr_idx]

            clf = XGBClassifier(
                **params,
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=seed,
                n_jobs=4,
            )
            clf.fit(X_train[tr_idx], y_tr, sample_weight=fold_w)
            pred_va = clf.predict(X_train[va_idx])
            fold_scores.append(f1_score(y_va, pred_va, labels=[0, 1, 2], average="macro", zero_division=0))

        return float(np.mean(fold_scores)) if fold_scores else 0.0

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=int(opt_cfg["n_trials"]), show_progress_bar=False)

    best_params = study.best_params
    final_weights = compute_sample_weight("balanced", y_train) * w_train_base
    best_model = XGBClassifier(
        **best_params,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=seed,
        n_jobs=4,
    )
    best_model.fit(X_train, y_train, sample_weight=final_weights)

    y_pred_test = best_model.predict(X_test)
    y_prob_test = best_model.predict_proba(X_test)
    xgb_metrics = _evaluate_classifier(y_test, y_pred_test, y_prob_test, class_names)
    slice_metrics = _slice_evaluation(df_test, y_test, y_pred_test, class_names)

    artifacts_dir = dirs["artifacts_dir"]
    model_path = artifacts_dir / "siltation_xgb_model.joblib"
    joblib.dump(best_model, model_path)

    eval_payload = {
        "split_summary": {
            "train_start": str(df_train["date"].iloc[0]),
            "train_end": str(df_train["date"].iloc[-1]),
            "train_rows": int(len(df_train)),
            "test_start": str(df_test["date"].iloc[0]),
            "test_end": str(df_test["date"].iloc[-1]),
            "test_rows": int(len(df_test)),
            "cv_splits": n_splits,
            "cv_gap_days": gap,
        },
        "optuna": {
            "n_trials": int(opt_cfg["n_trials"]),
            "best_cv_macro_f1": round(float(study.best_value), 4),
            "best_params": best_params,
        },
        "baselines": {
            "majority_dummy": dummy_metrics,
            "logistic_regression": logreg_metrics,
        },
        "xgboost_tuned": {
            "test_metrics": xgb_metrics,
            "slice_metrics": slice_metrics,
            "artifact_path": str(model_path),
        },
    }
    eval_path = artifacts_dir / "siltation_eval.json"
    eval_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    write_evaluation_report(cfg, dirs, siltation_eval=eval_payload)
    logger.info(
        "Siltation XGBoost trained | Test Macro-F1=%.4f (LogReg=%.4f, Dummy=%.4f) | High Recall=%.4f",
        xgb_metrics["macro_f1"],
        logreg_metrics["macro_f1"],
        dummy_metrics["macro_f1"],
        xgb_metrics["high_risk_recall"],
    )
    return eval_payload


def write_evaluation_report(
    cfg: AppConfig,
    dirs: dict[str, Path],
    siltation_eval: dict[str, Any] | None = None,
) -> Path:
    """Compile a unified Markdown evaluation report across Model 1 and Model 2."""
    artifacts_dir = dirs["artifacts_dir"]
    processed_dir = dirs["processed_dir"]

    sandbar_eval_path = artifacts_dir / "sandbar_eval.json"
    sandbar_eval = json.loads(sandbar_eval_path.read_text(encoding="utf-8")) if sandbar_eval_path.exists() else None
    if siltation_eval is None:
        silt_path = artifacts_dir / "siltation_eval.json"
        siltation_eval = json.loads(silt_path.read_text(encoding="utf-8")) if silt_path.exists() else None

    metrics_csv = processed_dir / "sandbar_metrics.csv"
    sat_trends_df = pd.read_csv(metrics_csv) if metrics_csv.exists() else None

    lines: list[str] = [
        f"# Evaluation Report: {cfg.project.name}",
        "",
        f"**Target Location:** {cfg.project.location_name} (`{cfg.aoi.center.lat}°N, {cfg.aoi.center.lon}°E`)",
        f"**AOI Bounding Box:** `{cfg.aoi.bbox}` | **Metric CRS:** `{cfg.aoi.target_crs}`",
        "",
        "> [!IMPORTANT]",
        f"> {cfg.project.safety_disclaimer}",
        "",
        "---",
        "",
        "## Model 1: Satellite Sandbar Segmentation (Sentinel-2 L2A)",
        "",
    ]

    if sandbar_eval:
        sp = sandbar_eval["split_summary"]
        rf_m = sandbar_eval["random_forest"]["test_metrics"]
        bl_m = sandbar_eval["spectral_baseline"]["test_metrics"]
        lines.extend(
            [
                f"- **Scene-Grouped Chronological Split:** {sp['train_scenes']} train scenes, {sp['val_scenes']} val scenes, {sp['test_scenes']} held-out test scenes ({sp['test_pixels']} test pixels).",
                "",
                "| Model | Test Macro-F1 | Test Accuracy | Sandbar IoU | Sandbar Precision | Sandbar Recall |",
                "|---|---:|---:|---:|---:|---:|",
                f"| Spectral Rule Baseline | {bl_m['macro_f1']} | {bl_m['accuracy']} | {bl_m['sandbar_iou']} | {bl_m['sandbar_precision']} | {bl_m['sandbar_recall']} |",
                f"| **Pixel Random Forest (Production)** | **{rf_m['macro_f1']}** | **{rf_m['accuracy']}** | **{rf_m['sandbar_iou']}** | **{rf_m['sandbar_precision']}** | **{rf_m['sandbar_recall']}** |",
                "",
            ]
        )
        if "mobilenet_unet" in sandbar_eval:
            um = sandbar_eval["mobilenet_unet"]["test_metrics"]
            lines.append(
                f"- **Optional MobileNetV2 U-Net:** Macro-F1={um['macro_f1']}, Sandbar IoU={um['sandbar_iou']}"
            )
            lines.append("")
    else:
        lines.append("_Model 1 evaluation pending (`sandbar_eval.json` not yet generated)._")
        lines.append("")

    if sat_trends_df is not None and not sat_trends_df.empty:
        latest = sat_trends_df.iloc[-1]
        lines.extend(
            [
                f"### Observed Mouth Morphology Summary ({len(sat_trends_df)} Clear Scenes)",
                f"- **Date Range:** `{sat_trends_df['date'].iloc[0]}` to `{sat_trends_df['date'].iloc[-1]}`",
                f"- **Latest Sandbar Area:** `{latest['sandbar_area_m2']}` m²",
                f"- **Latest Est. Min Channel Width:** `{latest['min_channel_width_m']}` m",
                f"- **Historical Min / Max Sandbar Area:** `{sat_trends_df['sandbar_area_m2'].min()}` – `{sat_trends_df['sandbar_area_m2'].max()}` m²",
                "",
            ]
        )

    lines.extend(["---", "", "## Model 2: Siltation Risk Classifier (XGBoost + Optuna)", ""])

    if siltation_eval:
        sp = siltation_eval["split_summary"]
        dum = siltation_eval["baselines"]["majority_dummy"]
        lr = siltation_eval["baselines"]["logistic_regression"]
        xgb = siltation_eval["xgboost_tuned"]["test_metrics"]
        slices = siltation_eval["xgboost_tuned"]["slice_metrics"]
        lines.extend(
            [
                f"- **Chronological Holdout:** Train `{sp['train_start']}` → `{sp['train_end']}` ({sp['train_rows']} rows) | Test `{sp['test_start']}` → `{sp['test_end']}` ({sp['test_rows']} rows)",
                f"- **CV Protocol:** `TimeSeriesSplit(n_splits={sp['cv_splits']}, gap={sp['cv_gap_days']}d)` | Optuna trials: {siltation_eval['optuna']['n_trials']} (Best CV Macro-F1: `{siltation_eval['optuna']['best_cv_macro_f1']}`)",
                "",
                "| Model | Test Macro-F1 (95% CI) | Test Accuracy | High-Risk Recall | ROC-AUC (OvR) |",
                "|---|---:|---:|---:|---:|",
                f"| Majority Class Dummy | {dum['macro_f1']} ({dum['macro_f1_ci95'][0]}–{dum['macro_f1_ci95'][1]}) | {dum['accuracy']} | {dum['high_risk_recall']} | — |",
                f"| Logistic Regression Baseline | {lr['macro_f1']} ({lr['macro_f1_ci95'][0]}–{lr['macro_f1_ci95'][1]}) | {lr['accuracy']} | {lr['high_risk_recall']} | {lr['roc_auc_ovr']} |",
                f"| **Optuna-Tuned XGBoost (Production)** | **{xgb['macro_f1']} ({xgb['macro_f1_ci95'][0]}–{xgb['macro_f1_ci95'][1]})** | **{xgb['accuracy']}** | **{xgb['high_risk_recall']}** | **{xgb['roc_auc_ovr']}** |",
                "",
                "### Holdout Slice Performance",
                "",
                "| Slice | Samples | Macro-F1 | Accuracy |",
                "|---|---:|---:|---:|",
            ]
        )
        for s_name, s_vals in slices.items():
            lines.append(f"| `{s_name}` | {s_vals['n_samples']} | {s_vals['macro_f1']} | {s_vals['accuracy']} |")
        lines.append("")
    else:
        lines.append("_Model 2 evaluation pending (`siltation_eval.json` not yet generated)._")
        lines.append("")

    report_path = artifacts_dir / "evaluation_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote evaluation report -> %s", report_path)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & Optuna-tune Model 2 (XGBoost Siltation Classifier).")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_siltation_classifier(cfg)


if __name__ == "__main__":
    main()
