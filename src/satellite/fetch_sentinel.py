"""Query and download AOI-cropped Sentinel-2 L2A bands from Microsoft Planetary Computer STAC."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
from pyproj import Transformer
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds

from src.common.config_loader import AppConfig, ensure_project_dirs, get_logger, load_config

logger = get_logger(__name__)

# Sentinel-2 Scene Classification Layer (SCL) codes indicating cloud/shadow/invalid pixels
SCL_INVALID_OR_CLOUD = (0, 1, 3, 8, 9, 10)
BANDS_20M = {"B11", "SCL"}


@dataclass(frozen=True)
class GridSpec:
    """Canonical projected AOI raster grid specification."""

    crs: str
    transform: Affine
    width: int
    height: int
    resolution_m: float


def compute_aoi_grid(bbox: list[float], target_crs: str, resolution_m: float) -> GridSpec:
    """Compute a snapped metric raster grid covering an EPSG:4326 [minx, miny, maxx, maxy] bbox."""
    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    min_lon, min_lat, max_lon, max_lat = bbox
    xmin, ymin = transformer.transform(min_lon, min_lat)
    xmax, ymax = transformer.transform(max_lon, max_lat)

    # Snap origin outward to exact multiples of resolution_m
    xmin_s = np.floor(xmin / resolution_m) * resolution_m
    ymin_s = np.floor(ymin / resolution_m) * resolution_m
    xmax_s = np.ceil(xmax / resolution_m) * resolution_m
    ymax_s = np.ceil(ymax / resolution_m) * resolution_m

    width = max(1, int(round((xmax_s - xmin_s) / resolution_m)))
    height = max(1, int(round((ymax_s - ymin_s) / resolution_m)))
    transform = from_origin(float(xmin_s), float(ymax_s), resolution_m, resolution_m)
    return GridSpec(
        crs=target_crs,
        transform=transform,
        width=width,
        height=height,
        resolution_m=resolution_m,
    )


def _read_and_reproject_band(
    href: str,
    grid: GridSpec,
    resampling: Resampling,
    dtype: np.dtype,
) -> np.ndarray:
    """Stream only the padded AOI window from a remote COG into memory, then reproject onto `grid`."""
    dst = np.zeros((grid.height, grid.width), dtype=dtype)
    dst_left = grid.transform.c
    dst_top = grid.transform.f
    dst_right = dst_left + grid.width * grid.transform.a
    dst_bottom = dst_top + grid.height * grid.transform.e

    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_MULTIRANGE="YES",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        GDAL_HTTP_TIMEOUT="25",
        GDAL_HTTP_CONNECTTIMEOUT="10",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_RETRY_DELAY="1",
    ):
        with rasterio.open(href) as src:
            src_bounds = transform_bounds(grid.crs, src.crs, dst_left, dst_bottom, dst_right, dst_top)
            win = from_bounds(*src_bounds, transform=src.transform)
            # Pad window by 4 pixels for clean edge resampling and clamp to dataset bounds
            win = rasterio.windows.Window(
                col_off=max(0, int(np.floor(win.col_off)) - 4),
                row_off=max(0, int(np.floor(win.row_off)) - 4),
                width=min(src.width, int(np.ceil(win.width)) + 8),
                height=min(src.height, int(np.ceil(win.height)) + 8),
            ).intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            src_arr = src.read(1, window=win)
            src_win_transform = src.window_transform(win)
            reproject(
                source=src_arr,
                destination=dst,
                src_transform=src_win_transform,
                src_crs=src.crs,
                dst_transform=grid.transform,
                dst_crs=grid.crs,
                resampling=resampling,
                src_nodata=src.nodata if src.nodata is not None else 0,
                dst_nodata=0,
            )
    return dst


def _write_geotiff(path: Path, array: np.ndarray, grid: GridSpec) -> None:
    """Write a single-band GeoTIFF to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=grid.height,
        width=grid.width,
        count=1,
        dtype=array.dtype,
        crs=grid.crs,
        transform=grid.transform,
        nodata=0,
        compress="deflate",
    ) as dst:
        dst.write(array, 1)


def _select_evenly_spaced_items(items: list[Any], max_scenes: int) -> list[Any]:
    """Deduplicate by acquisition date (lowest cloud cover) and subsample evenly if needed."""
    by_date: dict[str, Any] = {}
    for item in items:
        dt_str = item.datetime.date().isoformat() if item.datetime else item.properties["datetime"][:10]
        cloud = float(item.properties.get("eo:cloud_cover", 100.0))
        existing = by_date.get(dt_str)
        if existing is None or cloud < float(existing.properties.get("eo:cloud_cover", 100.0)):
            by_date[dt_str] = item

    ordered = [by_date[k] for k in sorted(by_date.keys())]
    if len(ordered) <= max_scenes:
        return ordered

    indices = np.linspace(0, len(ordered) - 1, num=max_scenes, dtype=int)
    return [ordered[int(i)] for i in np.unique(indices)]


def evaluate_scl_quality(scl: np.ndarray) -> tuple[float, float]:
    """Return (valid_pixel_fraction, cloud_fraction_among_valid) from an SCL array."""
    total = scl.size
    if total == 0:
        return 0.0, 1.0
    valid_mask = scl > 0
    valid_fraction = float(np.mean(valid_mask))
    if valid_fraction == 0.0:
        return 0.0, 1.0
    cloud_mask = np.isin(scl[valid_mask], (3, 8, 9, 10))
    cloud_fraction = float(np.mean(cloud_mask))
    return valid_fraction, cloud_fraction


def _process_stac_item(
    item: Any,
    cfg: AppConfig,
    raw_dir: Path,
    grid_10m: GridSpec,
    grid_20m: GridSpec,
    force: bool,
) -> dict[str, Any] | None:
    """Screen and download one Sentinel-2 item."""
    scene_id = item.id
    acq_date = item.datetime.date().isoformat() if item.datetime else item.properties["datetime"][:10]
    scene_dir = raw_dir / scene_id
    meta_path = scene_dir / "metadata.json"

    if not force and meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("status") == "downloaded":
            return meta

    if "SCL" not in item.assets:
        logger.warning("Scene %s missing SCL asset; skipping", scene_id)
        return None

    try:
        scl_20m = _read_and_reproject_band(
            item.assets["SCL"].href,
            grid_20m,
            Resampling.nearest,
            np.uint8,
        )
        valid_frac, cloud_frac = evaluate_scl_quality(scl_20m)
    except Exception as exc:
        logger.warning("Failed reading SCL for %s: %s", scene_id, exc)
        return None

    if valid_frac < cfg.sentinel.min_valid_pixel_fraction:
        logger.info("Skipping %s (%s): low AOI valid fraction %.2f", scene_id, acq_date, valid_frac)
        return None
    if cloud_frac > cfg.sentinel.max_aoi_cloud_fraction:
        logger.info("Skipping %s (%s): AOI cloud fraction %.2f > %.2f", scene_id, acq_date, cloud_frac, cfg.sentinel.max_aoi_cloud_fraction)
        return None

    scene_dir.mkdir(parents=True, exist_ok=True)
    _write_geotiff(scene_dir / "SCL.tif", scl_20m, grid_20m)

    for band in cfg.sentinel.bands:
        if band == "SCL":
            continue
        if band not in item.assets:
            logger.warning("Scene %s missing band %s", scene_id, band)
            return None
        target_grid = grid_20m if band in BANDS_20M else grid_10m
        resamp = Resampling.nearest if band == "SCL" else Resampling.bilinear
        try:
            arr = _read_and_reproject_band(
                item.assets[band].href,
                target_grid,
                resamp,
                np.uint16,
            )
            _write_geotiff(scene_dir / f"{band}.tif", arr, target_grid)
        except Exception as exc:
            logger.warning("Failed downloading %s/%s: %s", scene_id, band, exc)
            return None

    meta = {
        "scene_id": scene_id,
        "date": acq_date,
        "datetime_utc": item.properties.get("datetime"),
        "processing_baseline": str(item.properties.get("s2:processing_baseline", "03.00")),
        "scene_cloud_cover": float(item.properties.get("eo:cloud_cover", 0.0)),
        "aoi_valid_fraction": round(valid_frac, 4),
        "aoi_cloud_fraction": round(cloud_frac, 4),
        "scene_dir": str(scene_dir),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "downloaded",
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logger.info("Saved scene %s (%s) | AOI cloud=%.1f%%", scene_id, acq_date, cloud_frac * 100.0)
    return meta


def fetch_sentinel_scenes(
    cfg: AppConfig,
    max_scenes: int | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Query Planetary Computer STAC and download AOI-cropped Sentinel-2 L2A bands."""
    dirs = ensure_project_dirs(cfg)
    raw_dir = dirs["raw_sentinel_dir"]
    catalog_path = raw_dir / "catalog.csv"

    start_date = cfg.sentinel.date_range.start
    end_date = cfg.sentinel.date_range.resolved_end(lag_days=0)
    limit_scenes = max_scenes or cfg.sentinel.max_scenes

    grid_10m = compute_aoi_grid(cfg.aoi.bbox, cfg.aoi.target_crs, cfg.aoi.resolution_m)
    grid_20m = compute_aoi_grid(cfg.aoi.bbox, cfg.aoi.target_crs, cfg.aoi.resolution_m * 2.0)

    logger.info(
        "Querying Planetary Computer STAC (%s to %s) for AOI %s",
        start_date,
        end_date,
        cfg.aoi.bbox,
    )
    catalog = pystac_client.Client.open(
        cfg.sentinel.stac_url,
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=[cfg.sentinel.collection],
        bbox=cfg.aoi.bbox,
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": cfg.sentinel.max_scene_cloud_cover}},
        max_items=500,
    )
    items = list(search.items())
    logger.info("Found %d candidate Sentinel-2 L2A items matching scene cloud filter", len(items))

    selected_items = _select_evenly_spaced_items(items, limit_scenes)
    logger.info("Selected %d unique-date scenes for AOI screening & download", len(selected_items))

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(_process_stac_item, item, cfg, raw_dir, grid_10m, grid_20m, force)
            for item in selected_items
        ]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                records.append(res)

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("date").reset_index(drop=True)
        df.to_csv(catalog_path, index=False)
        logger.info("Saved %d clean Sentinel-2 scenes to %s", len(df), catalog_path)
    else:
        logger.warning("No Sentinel-2 scenes passed screening; catalog is empty.")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch cloud-filtered Sentinel-2 L2A scenes for River Sal AOI.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--max-scenes", type=int, default=None, help="Override max scenes to fetch")
    parser.add_argument("--force", action="store_true", help="Re-download existing scenes")
    args = parser.parse_args()

    cfg = load_config(args.config)
    fetch_sentinel_scenes(cfg, max_scenes=args.max_scenes, force=args.force)


if __name__ == "__main__":
    main()
