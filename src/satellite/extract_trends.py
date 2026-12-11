"""Extract sandbar polygons (GeoJSON) and morphological trend metrics (sandbar_metrics.csv)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import rasterio.features
from pyproj import Transformer
from rasterio.transform import Affine
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, distance_transform_edt
from shapely.geometry import mapping, shape
from shapely.ops import transform as shapely_transform

from src.common.config_loader import AppConfig, ensure_project_dirs, get_logger, load_config
from src.satellite.features import FEATURE_NAMES

logger = get_logger(__name__)


def _bbox_to_pixel_window(
    bbox_wgs84: list[float],
    target_crs: str,
    transform: Affine,
    height: int,
    width: int,
) -> tuple[int, int, int, int]:
    """Convert an EPSG:4326 bbox [minx, miny, maxx, maxy] into clipped raster (r0, r1, c0, c1) indices."""
    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    minx, miny = transformer.transform(bbox_wgs84[0], bbox_wgs84[1])
    maxx, maxy = transformer.transform(bbox_wgs84[2], bbox_wgs84[3])

    inv = ~transform
    c0_f, r1_f = inv * (minx, miny)
    c1_f, r0_f = inv * (maxx, maxy)

    r0 = max(0, int(np.floor(min(r0_f, r1_f))))
    r1 = min(height, int(np.ceil(max(r0_f, r1_f))))
    c0 = max(0, int(np.floor(min(c0_f, c1_f))))
    c1 = min(width, int(np.ceil(max(c0_f, c1_f))))
    return r0, r1, c0, c1


def clean_sandbar_mask(
    sandbar_bool: np.ndarray,
    opening_px: int = 2,
    closing_px: int = 3,
) -> np.ndarray:
    """Apply morphological closing then opening to remove single-pixel noise and bridge gaps."""
    cleaned = sandbar_bool.astype(bool)
    if closing_px > 1:
        cleaned = binary_closing(cleaned, structure=np.ones((closing_px, closing_px), dtype=bool))
    if opening_px > 1:
        cleaned = binary_opening(cleaned, structure=np.ones((opening_px, opening_px), dtype=bool))
    return cleaned


def estimate_channel_mouth_width(
    class_grid: np.ndarray,
    valid_mask: np.ndarray,
    corridor_slice: tuple[int, int, int, int],
    throat_rows: tuple[int, int],
    resolution_m: float = 10.0,
    min_run_px: int = 2,
) -> tuple[float | None, float | None]:
    """
    Estimate minimum and mean channel mouth width (meters) in the mouth throat band.

    Combines bounded water-run transect widths with 2x Euclidean Distance Transform (EDT)
    inscribed channel diameter so angled channel bends are measured accurately.
    """
    r0, r1, c0, c1 = corridor_slice
    sub_cls = class_grid[r0:r1, c0:c1]
    sub_valid = valid_mask[r0:r1, c0:c1]
    if sub_cls.size == 0:
        return None, None

    water = (sub_cls == 0) & sub_valid
    if not np.any(water):
        return 0.0, 0.0

    # Distance from each water pixel to nearest non-water (sandbar/land) pixel
    # Pad edges by 1 False pixel only where non-water bounds exist? No, use bounded transect logic first:
    edt_m = distance_transform_edt(water) * resolution_m

    tr_start = max(0, throat_rows[0] - r0)
    tr_end = min(sub_cls.shape[0], throat_rows[1] - r0)
    if tr_end <= tr_start:
        tr_start, tr_end = 0, sub_cls.shape[0]

    transect_widths: list[float] = []
    for r in range(tr_start, tr_end):
        row_valid = sub_valid[r, :]
        if np.mean(row_valid) < 0.70:
            continue

        row_water = water[r, :]
        # Find contiguous runs of water bounded on BOTH left and right by non-water (true channel cross-section)
        # If a run touches the outer Arabian Sea edge (col 0) and is huge, ignore open-sea expanse
        padded = np.concatenate([[False], row_water, [False]])
        edges = np.diff(padded.astype(np.int8))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]

        bounded_widths: list[float] = []
        for s, e in zip(starts, ends):
            run_len = int(e - s)
            if run_len < min_run_px:
                continue
            touches_left_edge = s == 0
            touches_right_edge = e == len(row_water)
            # Bounded channel run between opposing banks/sandbars
            if not touches_left_edge and not touches_right_edge:
                # Use min of horizontal run width and local 2*EDT inscribed width to prevent oblique inflation
                horiz_m = run_len * resolution_m
                inscribed_m = float(2.0 * np.max(edt_m[r, s:e]))
                bounded_widths.append(min(horiz_m, max(resolution_m, inscribed_m)))

        if bounded_widths:
            # Dominant navigable channel width on this transect is the widest bounded channel thread
            transect_widths.append(max(bounded_widths))

    if not transect_widths:
        return None, None

    arr_w = np.array(transect_widths, dtype=np.float64)
    # 5th percentile avoids single-row 1-pixel outlier artifacts while tracking true constriction
    min_width = float(np.percentile(arr_w, 5))
    mean_width = float(np.mean(arr_w))
    return round(min_width, 2), round(mean_width, 2)


def polygonize_sandbars(
    sandbar_mask: np.ndarray,
    transform: Affine,
    source_crs: str,
    min_area_m2: float,
) -> tuple[list[dict[str, Any]], float]:
    """Vectorize cleaned sandbar mask to WGS84 GeoJSON geometries + total area in m^2."""
    to_wgs84 = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True).transform
    polygons: list[dict[str, Any]] = []
    total_area_m2 = 0.0

    for geom_dict, value in rasterio.features.shapes(
        sandbar_mask.astype(np.uint8),
        mask=sandbar_mask,
        transform=transform,
    ):
        if int(value) != 1:
            continue
        geom_utm = shape(geom_dict)
        if not geom_utm.is_valid:
            geom_utm = geom_utm.buffer(0)
        area_m2 = float(geom_utm.area)
        if area_m2 < min_area_m2:
            continue

        total_area_m2 += area_m2
        geom_wgs = shapely_transform(to_wgs84, geom_utm)
        polygons.append(
            {
                "geometry": mapping(geom_wgs),
                "area_m2": round(area_m2, 2),
                "perimeter_m": round(float(geom_utm.length), 2),
            }
        )

    return polygons, round(total_area_m2, 2)


def _build_active_channel_mask(
    manifest: pd.DataFrame,
    persistent_veg_fraction_max: float = 0.35,
    channel_buffer_px: int = 8,
) -> np.ndarray | None:
    """
    Build a multi-scene active channel/sandbar envelope excluding permanent upland/hills.

    Pixels that are vegetated in >= `persistent_veg_fraction_max` of clear scenes (and never water)
    or lie > `channel_buffer_px` away from recurring water are excluded from sandbar counts.
    """
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    valid_cnt: np.ndarray | None = None
    veg_cnt: np.ndarray | None = None
    water_cnt: np.ndarray | None = None

    for _, row in manifest.iterrows():
        npz_path = Path(row["npz_path"])
        if not npz_path.exists():
            continue
        data = np.load(npz_path)
        features = data["features"]
        orig_mask = data["mask"]
        valid = np.all(np.isfinite(features), axis=0) & (orig_mask >= 0)
        if valid_cnt is None:
            valid_cnt = np.zeros(valid.shape, dtype=np.int32)
            veg_cnt = np.zeros(valid.shape, dtype=np.int32)
            water_cnt = np.zeros(valid.shape, dtype=np.int32)

        ndvi = features[idx["NDVI"]]
        mndwi = features[idx["MNDWI"]]
        ndwi = features[idx["NDWI"]]
        valid_cnt += valid.astype(np.int32)
        veg_cnt += (valid & (ndvi >= 0.22)).astype(np.int32)
        water_cnt += (valid & (mndwi > 0.05) & (ndwi > 0.05)).astype(np.int32)

    if valid_cnt is None or veg_cnt is None or water_cnt is None:
        return None

    veg_frac = veg_cnt / np.maximum(valid_cnt, 1)
    recurring_water = water_cnt >= min(2, int(np.max(water_cnt)))
    near_water = binary_dilation(recurring_water, iterations=channel_buffer_px) if np.any(recurring_water) else np.ones_like(valid_cnt, dtype=bool)
    persistent_upland = (veg_frac >= persistent_veg_fraction_max) & (water_cnt == 0)
    return near_water & (~persistent_upland)


def _predict_scene_classes(
    features: np.ndarray,
    valid_mask: np.ndarray,
    model: Any,
) -> np.ndarray:
    """Run pixel Random Forest prediction over a (C, H, W) feature cube."""
    c, h, w = features.shape
    pred_grid = np.full((h, w), -1, dtype=np.int16)
    ys, xs = np.where(valid_mask)
    if len(ys) == 0:
        return pred_grid
    X = features[:, ys, xs].T
    preds = model.predict(X).astype(np.int16)
    pred_grid[ys, xs] = preds
    return pred_grid


def extract_all_trends(cfg: AppConfig, model_path: Path | None = None) -> pd.DataFrame:
    """Run Model 1 inference across all scenes and export GeoJSON overlays + sandbar_metrics.csv."""
    dirs = ensure_project_dirs(cfg)
    artifacts_dir = dirs["artifacts_dir"]
    processed_dir = dirs["processed_dir"]

    rf_path = model_path or (artifacts_dir / "sandbar_rf_model.joblib")
    if not rf_path.exists():
        raise FileNotFoundError(f"Trained sandbar model not found at {rf_path}. Run train_sandbar.py first.")
    model = joblib.load(rf_path)

    manifest_path = processed_dir / "sentinel_processed_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}. Run features.py first.")
    manifest = pd.read_csv(manifest_path).sort_values("date").reset_index(drop=True)

    morph_cfg = cfg.satellite_model["morphology"]
    min_area_m2 = float(morph_cfg["min_sandbar_area_m2"])
    opening_px = int(morph_cfg["opening_kernel_px"])
    closing_px = int(morph_cfg["closing_kernel_px"])
    min_run_px = int(morph_cfg.get("min_channel_run_px", 2))
    lat_band = morph_cfg["mouth_transect_lat_band"]
    veg_frac_max = float(morph_cfg.get("persistent_veg_fraction_max", 0.35))
    buffer_px = int(cfg.satellite_model["spectral_thresholds"].get("water_buffer_px", 8))

    active_channel_mask = _build_active_channel_mask(
        manifest,
        persistent_veg_fraction_max=veg_frac_max,
        channel_buffer_px=buffer_px,
    )
    if active_channel_mask is not None:
        np.save(artifacts_dir / "active_channel_mask.npy", active_channel_mask)

    metric_rows: list[dict[str, Any]] = []
    all_geojson_features: list[dict[str, Any]] = []
    latest_scene_features: list[dict[str, Any]] = []
    latest_date: str | None = None

    pixel_area_m2 = float(cfg.aoi.resolution_m) ** 2

    for _, row in manifest.iterrows():
        npz_path = Path(row["npz_path"])
        if not npz_path.exists():
            continue
        data = np.load(npz_path)
        features = data["features"]
        orig_mask = data["mask"]
        t_vals = data["transform"]
        transform = Affine(*t_vals)
        _, h, w = features.shape

        valid_mask = np.all(np.isfinite(features), axis=0) & (orig_mask >= 0)
        pred_cls = _predict_scene_classes(features, valid_mask, model)

        # Restrict trend quantification to the River Sal mouth corridor
        r0, r1, c0, c1 = _bbox_to_pixel_window(
            cfg.aoi.mouth_corridor_bbox,
            cfg.aoi.target_crs,
            transform,
            h,
            w,
        )
        tr0, tr1, _, _ = _bbox_to_pixel_window(
            [cfg.aoi.mouth_corridor_bbox[0], lat_band[0], cfg.aoi.mouth_corridor_bbox[2], lat_band[1]],
            cfg.aoi.target_crs,
            transform,
            h,
            w,
        )

        corridor_mask = np.zeros((h, w), dtype=bool)
        corridor_mask[r0:r1, c0:c1] = True
        if active_channel_mask is not None and active_channel_mask.shape == corridor_mask.shape:
            corridor_mask &= active_channel_mask

        sandbar_raw = (pred_cls == 1) & corridor_mask & valid_mask
        sandbar_clean = clean_sandbar_mask(sandbar_raw, opening_px=opening_px, closing_px=closing_px)

        # Reconcile cleaned sandbar mask into class grid before width calculation
        reconciled_cls = pred_cls.copy()
        reconciled_cls[corridor_mask & (pred_cls == 1) & (~sandbar_clean)] = 2
        reconciled_cls[sandbar_clean] = 1

        polygons, sandbar_area_m2 = polygonize_sandbars(
            sandbar_clean,
            transform=transform,
            source_crs=cfg.aoi.target_crs,
            min_area_m2=min_area_m2,
        )

        water_corridor_px = int(np.sum((reconciled_cls[r0:r1, c0:c1] == 0) & valid_mask[r0:r1, c0:c1]))
        water_area_m2 = round(water_corridor_px * pixel_area_m2, 2)

        min_width_m, mean_width_m = estimate_channel_mouth_width(
            reconciled_cls,
            valid_mask,
            corridor_slice=(r0, r1, c0, c1),
            throat_rows=(tr0, tr1),
            resolution_m=float(cfg.aoi.resolution_m),
            min_run_px=min_run_px,
        )

        scene_date = str(row["date"])
        scene_id = str(row["scene_id"])

        metric_rows.append(
            {
                "scene_id": scene_id,
                "date": scene_date,
                "sandbar_area_m2": sandbar_area_m2,
                "water_area_m2": water_area_m2,
                "min_channel_width_m": min_width_m,
                "mean_channel_width_m": mean_width_m,
                "num_sandbar_polygons": len(polygons),
                "aoi_cloud_fraction": float(row.get("aoi_cloud_fraction", 0.0)),
            }
        )

        scene_geo_feats: list[dict[str, Any]] = []
        for idx_poly, poly in enumerate(polygons):
            feat = {
                "type": "Feature",
                "geometry": poly["geometry"],
                "properties": {
                    "scene_id": scene_id,
                    "date": scene_date,
                    "polygon_index": idx_poly,
                    "area_m2": poly["area_m2"],
                    "perimeter_m": poly["perimeter_m"],
                    "min_channel_width_m": min_width_m,
                    "advisory_only": True,
                },
            }
            all_geojson_features.append(feat)
            scene_geo_feats.append(feat)

        if latest_date is None or scene_date >= latest_date:
            latest_date = scene_date
            latest_scene_features = scene_geo_feats

    metrics_df = pd.DataFrame(metric_rows)
    if not metrics_df.empty:
        metrics_df = metrics_df.sort_values("date").reset_index(drop=True)
        metrics_df["delta_sandbar_area_m2"] = metrics_df["sandbar_area_m2"].diff()
        metrics_df["delta_min_width_m"] = metrics_df["min_channel_width_m"].diff()
        metrics_df["days_since_prev"] = pd.to_datetime(metrics_df["date"]).diff().dt.days
        metrics_df["accretion_rate_m2_per_day"] = np.where(
            metrics_df["days_since_prev"] > 0,
            metrics_df["delta_sandbar_area_m2"] / metrics_df["days_since_prev"],
            np.nan,
        ).round(2)

    metrics_path = processed_dir / "sandbar_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    overlay_collection = {
        "type": "FeatureCollection",
        "metadata": {
            "location": cfg.project.location_name,
            "aoi_bbox": cfg.aoi.bbox,
            "mouth_corridor_bbox": cfg.aoi.mouth_corridor_bbox,
            "safety_disclaimer": cfg.project.safety_disclaimer,
            "advisory_only": True,
            "scene_count": len(metrics_df),
        },
        "features": all_geojson_features,
    }
    with (artifacts_dir / "sandbar_overlays.geojson").open("w", encoding="utf-8") as f:
        json.dump(overlay_collection, f, indent=2)

    latest_collection = {
        "type": "FeatureCollection",
        "metadata": {
            "location": cfg.project.location_name,
            "date": latest_date,
            "safety_disclaimer": cfg.project.safety_disclaimer,
            "advisory_only": True,
        },
        "features": latest_scene_features,
    }
    with (artifacts_dir / "sandbar_latest.geojson").open("w", encoding="utf-8") as f:
        json.dump(latest_collection, f, indent=2)

    logger.info(
        "Extracted sandbar trends for %d scenes -> %s (%d polygons total)",
        len(metrics_df),
        metrics_path,
        len(all_geojson_features),
    )
    return metrics_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract sandbar GeoJSON polygons and trend metrics.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--model-path", type=str, default=None, help="Optional path to trained joblib model")
    args = parser.parse_args()

    cfg = load_config(args.config)
    extract_all_trends(cfg, model_path=Path(args.model_path) if args.model_path else None)


if __name__ == "__main__":
    main()
