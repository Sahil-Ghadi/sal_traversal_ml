"""Train and tune Model 1: Satellite Sandbar Segmentation (Pixel Random Forest + optional MobileNetV2 U-Net)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

from src.common.config_loader import AppConfig, ensure_project_dirs, get_logger, load_config
from src.satellite.features import FEATURE_NAMES

logger = get_logger(__name__)

CLASS_NAMES = ["water", "sandbar", "land_veg"]


def split_scenes_chronologically(
    scene_dates_df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[list[str], list[str], list[str]]:
    """Split unique scene_ids chronologically into train, val, and test scene lists."""
    ordered = (
        scene_dates_df[["scene_id", "date"]]
        .drop_duplicates("scene_id")
        .sort_values("date")
        .reset_index(drop=True)
    )
    n = len(ordered)
    if n < 3:
        scenes = ordered["scene_id"].tolist()
        return scenes, scenes, scenes

    n_train = max(1, int(np.floor(n * train_frac)))
    n_val = max(1, int(np.floor(n * val_frac)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_ids = ordered.iloc[:n_train]["scene_id"].tolist()
    val_ids = ordered.iloc[n_train : n_train + n_val]["scene_id"].tolist()
    test_ids = ordered.iloc[n_train + n_val :]["scene_id"].tolist()
    return train_ids, val_ids, test_ids


def _load_pixel_table(processed_dir: Path) -> pd.DataFrame:
    parquet_path = processed_dir / "sandbar_pixels.parquet"
    csv_path = processed_dir / "sandbar_pixels.csv"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(
        f"Neither {parquet_path} nor {csv_path} exists. Run `python -m src.satellite.features` first."
    )


def _compute_segmentation_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute multi-class and sandbar-specific segmentation metrics."""
    labels = [0, 1, 2]
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    ious = jaccard_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    sandbar_iou = float(ious[1]) if len(ious) > 1 else 0.0
    sandbar_prec = float(precision_score(y_true == 1, y_pred == 1, zero_division=0))
    sandbar_rec = float(recall_score(y_true == 1, y_pred == 1, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "sandbar_iou": round(sandbar_iou, 4),
        "sandbar_precision": round(sandbar_prec, 4),
        "sandbar_recall": round(sandbar_rec, 4),
        "class_iou": {name: round(float(ious[i]), 4) for i, name in enumerate(CLASS_NAMES)},
        "confusion_matrix": cm,
        "classification_report": report,
    }


def _spectral_rule_baseline(df: pd.DataFrame, thresholds: dict[str, Any]) -> np.ndarray:
    """Simple non-spatial spectral threshold baseline for benchmarking."""
    mndwi = df["MNDWI"].to_numpy()
    ndwi = df["NDWI"].to_numpy()
    ndvi = df["NDVI"].to_numpy()
    bsi = df["BSI"].to_numpy()

    pred = np.full(len(df), 2, dtype=np.int64)
    is_water = (mndwi > float(thresholds["mndwi_water_min"])) & (ndwi > float(thresholds["ndwi_water_min"])) & (ndvi < 0.15)
    is_sand = (~is_water) & (ndvi < float(thresholds["ndvi_veg_min"])) & (bsi >= float(thresholds["bsi_sand_min"]))
    pred[is_water] = 0
    pred[is_sand] = 1
    return pred


def train_random_forest(cfg: AppConfig) -> dict[str, Any]:
    """Train & GroupKFold-tune Pixel Random Forest without same-scene leakage."""
    dirs = ensure_project_dirs(cfg)
    df = _load_pixel_table(dirs["processed_dir"])
    df = df.dropna(subset=FEATURE_NAMES + ["label"]).reset_index(drop=True)

    split_cfg = cfg.satellite_model["split"]
    train_ids, val_ids, test_ids = split_scenes_chronologically(
        df,
        train_frac=float(split_cfg["train_frac"]),
        val_frac=float(split_cfg["val_frac"]),
    )

    trainval_ids = train_ids + val_ids
    df_trainval = df[df["scene_id"].isin(trainval_ids)].reset_index(drop=True)
    df_test = df[df["scene_id"].isin(test_ids)].reset_index(drop=True)

    rf_cfg = cfg.satellite_model["random_forest"]
    max_per_scene = int(rf_cfg.get("max_pixels_per_scene", 2500))
    if len(df_trainval) > max_per_scene * max(1, len(trainval_ids)):
        df_trainval = (
            df_trainval.sample(frac=1.0, random_state=int(rf_cfg["random_state"]))
            .groupby("scene_id", sort=False)
            .head(max_per_scene)
            .reset_index(drop=True)
        )

    X_trainval = df_trainval[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_trainval = df_trainval["label"].to_numpy(dtype=np.int64)
    groups_trainval = df_trainval["scene_id"].to_numpy()

    X_test = df_test[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_test = df_test["label"].to_numpy(dtype=np.int64)

    n_unique_groups = int(df_trainval["scene_id"].nunique())
    n_splits = min(int(rf_cfg["cv_splits"]), max(2, n_unique_groups))

    base_rf = RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=int(rf_cfg["random_state"]),
        n_jobs=-1,
    )

    if n_unique_groups >= 2:
        cv = GroupKFold(n_splits=n_splits)
        search = RandomizedSearchCV(
            estimator=base_rf,
            param_distributions=rf_cfg["param_grid"],
            n_iter=int(rf_cfg["n_iter_search"]),
            scoring="f1_macro",
            cv=cv,
            random_state=int(rf_cfg["random_state"]),
            n_jobs=1,
            refit=True,
        )
        search.fit(X_trainval, y_trainval, groups=groups_trainval)
        best_model = search.best_estimator_
        best_params = search.best_params_
        best_cv_score = float(search.best_score_)
    else:
        best_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=int(rf_cfg["random_state"]),
            n_jobs=-1,
        )
        best_model.fit(X_trainval, y_trainval)
        best_params = best_model.get_params()
        best_cv_score = float("nan")

    y_pred_test = best_model.predict(X_test)
    rf_metrics = _compute_segmentation_metrics(y_test, y_pred_test)

    y_pred_baseline = _spectral_rule_baseline(df_test, cfg.satellite_model["spectral_thresholds"])
    baseline_metrics = _compute_segmentation_metrics(y_test, y_pred_baseline)

    importances = {
        name: round(float(val), 4)
        for name, val in sorted(
            zip(FEATURE_NAMES, best_model.feature_importances_),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    artifacts_dir = dirs["artifacts_dir"]
    model_path = artifacts_dir / "sandbar_rf_model.joblib"
    joblib.dump(best_model, model_path)

    schema_payload = {
        "model_type": "RandomForestClassifier",
        "features": FEATURE_NAMES,
        "classes": {str(i): name for i, name in enumerate(CLASS_NAMES)},
        "ignore_label": int(cfg.satellite_model["ignore_label"]),
        "target_crs": cfg.aoi.target_crs,
        "resolution_m": cfg.aoi.resolution_m,
    }
    with (artifacts_dir / "sandbar_feature_schema.json").open("w", encoding="utf-8") as f:
        json.dump(schema_payload, f, indent=2)

    eval_payload = {
        "primary_model": "random_forest",
        "split_summary": {
            "train_scenes": len(train_ids),
            "val_scenes": len(val_ids),
            "test_scenes": len(test_ids),
            "trainval_pixels": int(len(df_trainval)),
            "test_pixels": int(len(df_test)),
        },
        "random_forest": {
            "best_params": best_params,
            "cv_macro_f1": round(best_cv_score, 4) if np.isfinite(best_cv_score) else None,
            "test_metrics": rf_metrics,
            "feature_importances": importances,
            "artifact_path": str(model_path),
        },
        "spectral_baseline": {
            "test_metrics": baseline_metrics,
        },
    }

    with (artifacts_dir / "sandbar_eval.json").open("w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    logger.info(
        "Sandbar RF trained | Test Macro-F1=%.4f (Baseline=%.4f) | Sandbar IoU=%.4f",
        rf_metrics["macro_f1"],
        baseline_metrics["macro_f1"],
        rf_metrics["sandbar_iou"],
    )
    return eval_payload


def train_mobilenet_unet(cfg: AppConfig) -> dict[str, Any]:
    """Train an optional lightweight MobileNetV2-encoder U-Net segmentation model (requires PyTorch)."""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, Dataset
        from torchvision.models import mobilenet_v2
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch & torchvision are required for `--model unet`. "
            "Install them with: .\\.venv\\Scripts\\pip.exe install torch torchvision"
        ) from exc

    class MobileNetV2UNet(nn.Module):
        def __init__(self, in_channels: int, num_classes: int = 3) -> None:
            super().__init__()
            backbone = mobilenet_v2(weights=None)
            first_conv = backbone.features[0][0]
            backbone.features[0][0] = nn.Conv2d(
                in_channels,
                first_conv.out_channels,
                kernel_size=first_conv.kernel_size,
                stride=first_conv.stride,
                padding=first_conv.padding,
                bias=False,
            )
            self.enc = backbone.features

            self.up4 = nn.ConvTranspose2d(1280, 96, kernel_size=2, stride=2)
            self.dec4 = self._block(96 + 96, 96)
            self.up3 = nn.ConvTranspose2d(96, 32, kernel_size=2, stride=2)
            self.dec3 = self._block(32 + 32, 48)
            self.up2 = nn.ConvTranspose2d(48, 24, kernel_size=2, stride=2)
            self.dec2 = self._block(24 + 24, 32)
            self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
            self.dec1 = self._block(16 + 16, 24)
            self.head = nn.Conv2d(24, num_classes, kernel_size=1)

        @staticmethod
        def _block(in_c: int, out_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            skips = []
            h = x
            for i, layer in enumerate(self.enc):
                h = layer(h)
                if i in (1, 3, 6, 13):
                    skips.append(h)

            d4 = self.up4(h)
            d4 = F.interpolate(d4, size=skips[3].shape[2:], mode="bilinear", align_corners=False)
            d4 = self.dec4(torch.cat([d4, skips[3]], dim=1))

            d3 = self.up3(d4)
            d3 = F.interpolate(d3, size=skips[2].shape[2:], mode="bilinear", align_corners=False)
            d3 = self.dec3(torch.cat([d3, skips[2]], dim=1))

            d2 = self.up2(d3)
            d2 = F.interpolate(d2, size=skips[1].shape[2:], mode="bilinear", align_corners=False)
            d2 = self.dec2(torch.cat([d2, skips[1]], dim=1))

            d1 = self.up1(d2)
            d1 = F.interpolate(d1, size=skips[0].shape[2:], mode="bilinear", align_corners=False)
            d1 = self.dec1(torch.cat([d1, skips[0]], dim=1))

            out = F.interpolate(self.head(d1), size=x.shape[2:], mode="bilinear", align_corners=False)
            return out

    class ScenePatchDataset(Dataset):
        def __init__(self, npz_paths: list[Path], patch_size: int = 128, patches_per_scene: int = 8) -> None:
            self.samples: list[tuple[np.ndarray, np.ndarray]] = []
            rng = np.random.default_rng(42)
            for p in npz_paths:
                data = np.load(p)
                feat = np.nan_to_num(data["features"], nan=0.0).astype(np.float32)
                mask = data["mask"].astype(np.int64)
                _, h, w = feat.shape
                ps = min(patch_size, h, w)
                for _ in range(patches_per_scene):
                    y0 = int(rng.integers(0, max(1, h - ps + 1)))
                    x0 = int(rng.integers(0, max(1, w - ps + 1)))
                    self.samples.append((feat[:, y0 : y0 + ps, x0 : x0 + ps], mask[y0 : y0 + ps, x0 : x0 + ps]))

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            x, y = self.samples[idx]
            return torch.from_numpy(x), torch.from_numpy(y)

    dirs = ensure_project_dirs(cfg)
    manifest_path = dirs["processed_dir"] / "sentinel_processed_manifest.csv"
    manifest = pd.read_csv(manifest_path).sort_values("date").reset_index(drop=True)
    split_cfg = cfg.satellite_model["split"]
    train_ids, val_ids, test_ids = split_scenes_chronologically(
        manifest,
        train_frac=float(split_cfg["train_frac"]),
        val_frac=float(split_cfg["val_frac"]),
    )

    unet_cfg = cfg.satellite_model["unet"]
    train_paths = [Path(p) for p in manifest[manifest["scene_id"].isin(train_ids + val_ids)]["npz_path"]]
    test_paths = [Path(p) for p in manifest[manifest["scene_id"].isin(test_ids)]["npz_path"]]

    ds_train = ScenePatchDataset(train_paths, patch_size=int(unet_cfg["patch_size"]), patches_per_scene=8)
    dl_train = DataLoader(ds_train, batch_size=int(unet_cfg["batch_size"]), shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MobileNetV2UNet(in_channels=len(FEATURE_NAMES), num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(unet_cfg["learning_rate"]))
    criterion = nn.CrossEntropyLoss(ignore_index=int(cfg.satellite_model["ignore_label"]))

    model.train()
    for epoch in range(int(unet_cfg["epochs"])):
        epoch_loss = 0.0
        for xb, yb in dl_train:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        logger.info("U-Net Epoch %d/%d | loss=%.4f", epoch + 1, int(unet_cfg["epochs"]), epoch_loss / max(1, len(dl_train)))

    model.eval()
    y_trues, y_preds = [], []
    with torch.no_grad():
        for p in test_paths:
            data = np.load(p)
            feat = np.nan_to_num(data["features"], nan=0.0).astype(np.float32)
            mask = data["mask"].astype(np.int64)
            xt = torch.from_numpy(feat[None, ...]).to(device)
            pred = model(xt).argmax(dim=1).squeeze(0).cpu().numpy()
            valid = mask >= 0
            y_trues.append(mask[valid])
            y_preds.append(pred[valid])

    metrics = _compute_segmentation_metrics(np.concatenate(y_trues), np.concatenate(y_preds))
    unet_path = dirs["artifacts_dir"] / "sandbar_unet.pt"
    torch.save({"state_dict": model.state_dict(), "features": FEATURE_NAMES}, unet_path)

    eval_path = dirs["artifacts_dir"] / "sandbar_eval.json"
    eval_data: dict[str, Any] = {}
    if eval_path.exists():
        with eval_path.open("r", encoding="utf-8") as f:
            eval_data = json.load(f)
    eval_data["mobilenet_unet"] = {
        "test_metrics": metrics,
        "artifact_path": str(unet_path),
    }
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2)

    logger.info("MobileNetV2 U-Net trained | Test Macro-F1=%.4f | Sandbar IoU=%.4f", metrics["macro_f1"], metrics["sandbar_iou"])
    return eval_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model 1 (Sentinel-2 Sandbar Segmentation).")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--model", choices=["rf", "unet", "both"], default="rf", help="Segmentation backend to train")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model in ("rf", "both"):
        train_random_forest(cfg)
    if args.model in ("unet", "both"):
        train_mobilenet_unet(cfg)


if __name__ == "__main__":
    main()
