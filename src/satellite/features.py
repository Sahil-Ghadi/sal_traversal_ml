"""Resample 20m Sentinel-2 bands to 10m, compute spectral indices, textures, and weak sandbar labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from scipy.ndimage import binary_dilation, uniform_filter

from src.common.config_loader import AppConfig, ensure_project_dirs, get_logger, load_config

logger = get_logger(__name__)

FEATURE_NAMES: list[str] = [
    "B02",
    "B03",
    "B04",
    "B08",
    "B11",
    "NDWI",
    "MNDWI",
    "NDVI",
    "BSI",
    "AWEI_sh",
    "Red_Green_Ratio",
    "MNDWI_mean3",
    "MNDWI_std3",
    "NDVI_mean3",
    "BSI_mean3",
    "BSI_std3",
]

SCL_IGNORE_CODES = (0, 1, 3, 8, 9, 10)


def dn_to_reflectance(dn: np.ndarray, processing_baseline: str = "04.00") -> np.ndarray:
    """Convert Sentinel-2 L2A uint16 DN to surface reflectance [0, 1.5], handling PB >= 04.00 offset."""
    arr = dn.astype(np.float32)
    valid = dn > 0
    try:
        pb_val = float(processing_baseline)
    except ValueError:
        pb_val = 4.0

    out = np.full_like(arr, np.nan, dtype=np.float32)
    if pb_val >= 4.0:
        out[valid] = np.clip((arr[valid] - 1000.0) / 10000.0, 0.0, 1.5)
    else:
        out[valid] = np.clip(arr[valid] / 10000.0, 0.0, 1.5)
    return out


def resample_to_reference(
    src_array: np.ndarray,
    src_transform: Affine,
    src_crs: Any,
    ref_shape: tuple[int, int],
    ref_transform: Affine,
    ref_crs: Any,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    """Resample a 20m band (e.g. B11 or SCL) onto the 10m reference grid."""
    dst = np.zeros(ref_shape, dtype=src_array.dtype)
    reproject(
        source=src_array,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=ref_transform,
        dst_crs=ref_crs,
        resampling=resampling,
    )
    return dst


def _safe_norm_diff(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    denom = a + b
    out = np.where(np.abs(denom) > eps, (a - b) / (denom + eps), 0.0)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _local_mean_and_std(arr: np.ndarray, size: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Compute local 3x3 mean and std safely handling NaNs via filled mean."""
    valid = np.isfinite(arr)
    filled = np.where(valid, arr, 0.0).astype(np.float32)
    counts = uniform_filter(valid.astype(np.float32), size=size, mode="nearest")
    counts_safe = np.maximum(counts, 1e-6)

    mean = uniform_filter(filled, size=size, mode="nearest") / counts_safe
    mean_sq = uniform_filter(filled * filled, size=size, mode="nearest") / counts_safe
    var = np.maximum(mean_sq - mean * mean, 0.0)
    std = np.sqrt(var)
    mean = np.where(valid, mean, np.nan)
    std = np.where(valid, std, np.nan)
    return mean.astype(np.float32), std.astype(np.float32)


def compute_spectral_feature_stack(
    b02: np.ndarray,
    b03: np.ndarray,
    b04: np.ndarray,
    b08: np.ndarray,
    b11: np.ndarray,
) -> np.ndarray:
    """Compute (C, H, W) feature tensor from 10m-aligned reflectance bands."""
    eps = 1e-6
    ndwi = _safe_norm_diff(b03, b08, eps)
    mndwi = _safe_norm_diff(b03, b11, eps)
    ndvi = _safe_norm_diff(b08, b04, eps)

    bsi_num = (b11 + b04) - (b08 + b02)
    bsi_den = (b11 + b04) + (b08 + b02)
    bsi = np.clip(np.where(np.abs(bsi_den) > eps, bsi_num / (bsi_den + eps), 0.0), -1.0, 1.0).astype(np.float32)

    awei_sh = np.clip(b02 + 2.5 * b03 - 1.5 * (b08 + b11) - 0.25 * b11, -2.0, 2.0).astype(np.float32)
    red_green = np.clip(b04 / np.maximum(b03, 0.005), 0.0, 5.0).astype(np.float32)

    mndwi_mean3, mndwi_std3 = _local_mean_and_std(mndwi, size=3)
    ndvi_mean3, _ = _local_mean_and_std(ndvi, size=3)
    bsi_mean3, bsi_std3 = _local_mean_and_std(bsi, size=3)

    stack = np.stack(
        [
            b02,
            b03,
            b04,
            b08,
            b11,
            ndwi,
            mndwi,
            ndvi,
            bsi,
            awei_sh,
            red_green,
            mndwi_mean3,
            mndwi_std3,
            ndvi_mean3,
            bsi_mean3,
            bsi_std3,
        ],
        axis=0,
    ).astype(np.float32)
    return stack


def generate_weak_mask(
    feature_stack: np.ndarray,
    scl_10m: np.ndarray,
    thresholds: dict[str, Any],
    ignore_label: int = -1,
) -> np.ndarray:
    """Generate 3-class weak segmentation labels: 0=water, 1=sandbar, 2=land_veg, -1=ignore."""
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    ndwi = feature_stack[idx["NDWI"]]
    mndwi = feature_stack[idx["MNDWI"]]
    ndvi = feature_stack[idx["NDVI"]]
    bsi = feature_stack[idx["BSI"]]
    b03 = feature_stack[idx["B03"]]
    b08 = feature_stack[idx["B08"]]
    b11 = feature_stack[idx["B11"]]

    cloud_pixels = np.isin(scl_10m, (3, 8, 9, 10))
    halo_px = int(thresholds.get("cloud_halo_dilation_px", 0))
    if halo_px > 0 and np.any(cloud_pixels):
        cloud_pixels = binary_dilation(cloud_pixels, iterations=halo_px)

    valid = np.all(np.isfinite(feature_stack), axis=0) & (~np.isin(scl_10m, SCL_IGNORE_CODES)) & (~cloud_pixels)
    mask = np.full(scl_10m.shape, ignore_label, dtype=np.int16)

    # 1. Water pixels (spectral confirmation + SCL water class 6 + sunglint guard)
    water_cond = (
        valid
        & (
            ((mndwi > float(thresholds["mndwi_water_min"])) & (ndwi > float(thresholds["ndwi_water_min"])) & (ndvi < 0.15))
            | ((scl_10m == 6) & (ndvi < 0.10) & (mndwi > -0.15))
            | ((ndwi > -0.05) & (mndwi > -0.15) & (b11 < 0.15) & (b08 < 0.14))
        )
    )
    mask[water_cond] = 0

    # 2. Vegetated / inland green cover
    veg_cond = valid & (~water_cond) & (ndvi >= float(thresholds["ndvi_veg_min"]))
    mask[veg_cond] = 2

    # 3. Coastal/estuarine sandbar & exposed sediment within buffer of detected water
    buffer_px = int(thresholds.get("water_buffer_px", 35))
    coastal_zone = binary_dilation(water_cond, iterations=buffer_px) if np.any(water_cond) else valid

    sandbar_cond = (
        valid
        & (~water_cond)
        & (~veg_cond)
        & coastal_zone
        & (ndvi < float(thresholds["ndvi_veg_min"]))
        & (mndwi < -0.12)
        & (b11 >= 0.14)
        & (bsi >= float(thresholds["bsi_sand_min"]))
        & (b03 >= 0.05)
    )
    mask[sandbar_cond] = 1

    # Remaining non-water bare upland outside coastal buffer -> land/built (class 2)
    other_land = valid & (mask == ignore_label)
    mask[other_land] = 2
    return mask


def process_single_scene(
    scene_dir: Path,
    meta: dict[str, Any],
    cfg: AppConfig,
    manual_masks_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load bands for one scene, resample 20m->10m, compute features and label mask."""
    with rasterio.open(scene_dir / "B03.tif") as ref:
        ref_shape = (ref.height, ref.width)
        ref_transform = ref.transform
        ref_crs = ref.crs
        b03_dn = ref.read(1)

    pb = str(meta.get("processing_baseline", "04.00"))
    bands_refl: dict[str, np.ndarray] = {"B03": dn_to_reflectance(b03_dn, pb)}

    for b in ("B02", "B04", "B08"):
        with rasterio.open(scene_dir / f"{b}.tif") as src:
            bands_refl[b] = dn_to_reflectance(src.read(1), pb)

    # Explicitly resample 20m B11 and SCL onto the 10m reference grid
    with rasterio.open(scene_dir / "B11.tif") as src_b11:
        b11_20m = src_b11.read(1)
        b11_10m = resample_to_reference(
            b11_20m,
            src_b11.transform,
            src_b11.crs,
            ref_shape,
            ref_transform,
            ref_crs,
            Resampling.bilinear,
        )
    bands_refl["B11"] = dn_to_reflectance(b11_10m, pb)

    with rasterio.open(scene_dir / "SCL.tif") as src_scl:
        scl_20m = src_scl.read(1)
        scl_10m = resample_to_reference(
            scl_20m,
            src_scl.transform,
            src_scl.crs,
            ref_shape,
            ref_transform,
            ref_crs,
            Resampling.nearest,
        )

    stack = compute_spectral_feature_stack(
        bands_refl["B02"],
        bands_refl["B03"],
        bands_refl["B04"],
        bands_refl["B08"],
        bands_refl["B11"],
    )

    # Prefer manually curated mask if supplied, otherwise generate multi-index weak mask
    manual_mask_path = manual_masks_dir / f"{meta['scene_id']}.tif"
    if manual_mask_path.exists():
        with rasterio.open(manual_mask_path) as msrc:
            mask = resample_to_reference(
                msrc.read(1),
                msrc.transform,
                msrc.crs,
                ref_shape,
                ref_transform,
                ref_crs,
                Resampling.nearest,
            ).astype(np.int16)
        label_type = "manual"
    else:
        mask = generate_weak_mask(
            stack,
            scl_10m,
            cfg.satellite_model["spectral_thresholds"],
            ignore_label=int(cfg.satellite_model["ignore_label"]),
        )
        label_type = "weak_spectral"

    geo_meta = {
        "scene_id": meta["scene_id"],
        "date": meta["date"],
        "crs": str(ref_crs),
        "transform": list(ref_transform)[:6],
        "height": ref_shape[0],
        "width": ref_shape[1],
        "label_type": label_type,
        "aoi_cloud_fraction": float(meta.get("aoi_cloud_fraction", 0.0)),
    }
    return stack, mask, geo_meta


def build_satellite_features(cfg: AppConfig) -> pd.DataFrame:
    """Process all downloaded Sentinel-2 scenes into .npz feature stacks and a pixel sample table."""
    dirs = ensure_project_dirs(cfg)
    raw_dir = dirs["raw_sentinel_dir"]
    proc_sentinel_dir = dirs["processed_sentinel_dir"]
    manual_masks_dir = dirs["manual_masks_dir"]
    catalog_path = raw_dir / "catalog.csv"

    if not catalog_path.exists():
        raise FileNotFoundError(f"Sentinel catalog not found at {catalog_path}. Run fetch_sentinel.py first.")

    catalog = pd.read_csv(catalog_path).sort_values("date").reset_index(drop=True)
    max_px = int(cfg.satellite_model["random_forest"]["max_pixels_per_scene"])
    rng = np.random.default_rng(int(cfg.satellite_model["random_forest"]["random_state"]))

    pixel_frames: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, Any]] = []

    for _, row in catalog.iterrows():
        meta = row.to_dict()
        scene_dir = Path(meta["scene_dir"])
        if not scene_dir.exists():
            scene_dir = raw_dir / meta["scene_id"]
        if not scene_dir.exists():
            logger.warning("Missing scene directory %s; skipping", scene_dir)
            continue

        stack, mask, geo_meta = process_single_scene(scene_dir, meta, cfg, manual_masks_dir)
        out_npz = proc_sentinel_dir / f"{meta['scene_id']}.npz"
        np.savez_compressed(
            out_npz,
            features=stack,
            mask=mask,
            transform=np.array(geo_meta["transform"], dtype=np.float64),
        )
        geo_meta["npz_path"] = str(out_npz)
        manifest_rows.append(geo_meta)

        # Stratified pixel sampling per scene for memory-safe Random Forest training
        valid_ys, valid_xs = np.where(mask >= 0)
        if len(valid_ys) == 0:
            continue

        labels = mask[valid_ys, valid_xs]
        sampled_indices: list[np.ndarray] = []
        per_class_cap = max(1, max_px // 3)
        for cls_id in (0, 1, 2):
            cls_idx = np.where(labels == cls_id)[0]
            if len(cls_idx) == 0:
                continue
            take = min(len(cls_idx), per_class_cap)
            chosen = rng.choice(cls_idx, size=take, replace=False)
            sampled_indices.append(chosen)

        if not sampled_indices:
            continue
        sel = np.concatenate(sampled_indices)
        ys = valid_ys[sel]
        xs = valid_xs[sel]
        feat_matrix = stack[:, ys, xs].T  # (N, C)

        df_scene = pd.DataFrame(feat_matrix, columns=FEATURE_NAMES)
        df_scene["label"] = mask[ys, xs].astype(np.int64)
        df_scene["scene_id"] = meta["scene_id"]
        df_scene["date"] = meta["date"]
        pixel_frames.append(df_scene)

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = dirs["processed_dir"] / "sentinel_processed_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    if pixel_frames:
        pixels_df = pd.concat(pixel_frames, ignore_index=True)
        pixels_path = dirs["processed_dir"] / "sandbar_pixels.parquet"
        try:
            pixels_df.to_parquet(pixels_path, index=False)
        except Exception:
            pixels_path = dirs["processed_dir"] / "sandbar_pixels.csv"
            pixels_df.to_csv(pixels_path, index=False)
        logger.info("Processed %d scenes (%d sampled pixels) -> %s", len(manifest_df), len(pixels_df), pixels_path)
    else:
        logger.warning("No valid pixels extracted from processed Sentinel-2 scenes.")
    return manifest_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute 10m spectral features and weak masks for Sentinel-2 scenes.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    build_satellite_features(cfg)


if __name__ == "__main__":
    main()
