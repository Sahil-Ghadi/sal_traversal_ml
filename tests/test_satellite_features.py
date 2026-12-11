"""Unit tests for Model 1 satellite resampling, spectral features, weak masks, and mouth width geometry."""

from __future__ import annotations

import numpy as np
from rasterio.transform import from_origin
from rasterio.warp import Resampling

from src.common.config_loader import load_config
from src.satellite.extract_trends import estimate_channel_mouth_width, polygonize_sandbars
from src.satellite.features import (
    FEATURE_NAMES,
    compute_spectral_feature_stack,
    dn_to_reflectance,
    generate_weak_mask,
    resample_to_reference,
)
from src.satellite.fetch_sentinel import compute_aoi_grid


def test_compute_aoi_grid_metric_dimensions() -> None:
    cfg = load_config()
    grid = compute_aoi_grid(cfg.aoi.bbox, cfg.aoi.target_crs, cfg.aoi.resolution_m)
    assert grid.crs == "EPSG:32643"
    assert 250 <= grid.width <= 400
    assert 250 <= grid.height <= 400


def test_resample_20m_to_10m_and_weak_mask() -> None:
    cfg = load_config()
    h10, w10 = 60, 60
    t10 = from_origin(386000.0, 1675000.0, 10.0, 10.0)
    t20 = from_origin(386000.0, 1675000.0, 20.0, 20.0)

    # Create synthetic reflectance bands with water (left), sandbar (center), veg (right)
    b02 = np.full((h10, w10), 0.05, dtype=np.float32)
    b03 = np.full((h10, w10), 0.08, dtype=np.float32)
    b04 = np.full((h10, w10), 0.04, dtype=np.float32)
    b08 = np.full((h10, w10), 0.03, dtype=np.float32)
    b11_20 = np.full((h10 // 2, w10 // 2), 0.02, dtype=np.float32)
    scl_20 = np.full((h10 // 2, w10 // 2), 6, dtype=np.uint8)  # water default

    # Sandbar strip cols 20:35
    b02[:, 20:35] = 0.16
    b03[:, 20:35] = 0.22
    b04[:, 20:35] = 0.26
    b08[:, 20:35] = 0.24
    b11_20[:, 10:18] = 0.32
    scl_20[:, 10:18] = 5  # bare soil

    # Vegetation strip cols 40:60
    b03[:, 40:60] = 0.07
    b04[:, 40:60] = 0.05
    b08[:, 40:60] = 0.40
    b11_20[:, 20:30] = 0.16
    scl_20[:, 20:30] = 4  # veg

    # Cloud patch in top-left 10x10 (5x5 at 20m)
    scl_20[0:5, 0:5] = 9

    b11_10 = resample_to_reference(b11_20, t20, "EPSG:32643", (h10, w10), t10, "EPSG:32643", Resampling.bilinear)
    scl_10 = resample_to_reference(scl_20, t20, "EPSG:32643", (h10, w10), t10, "EPSG:32643", Resampling.nearest)

    assert b11_10.shape == (h10, w10)
    assert scl_10.shape == (h10, w10)

    stack = compute_spectral_feature_stack(b02, b03, b04, b08, b11_10)
    assert stack.shape == (len(FEATURE_NAMES), h10, w10)

    mask = generate_weak_mask(stack, scl_10, cfg.satellite_model["spectral_thresholds"])
    # Cloud block should be ignored (-1)
    assert np.all(mask[0:10, 0:10] == -1)
    # Clear water, sandbar, vegetation regions
    assert np.mean(mask[20:50, 5:15] == 0) > 0.9
    assert np.mean(mask[20:50, 22:33] == 1) > 0.8
    assert np.mean(mask[20:50, 42:58] == 2) > 0.9


def test_dn_to_reflectance_baseline_offset() -> None:
    dn = np.array([[0, 1500, 3000]], dtype=np.uint16)
    r_new = dn_to_reflectance(dn, "04.00")
    r_old = dn_to_reflectance(dn, "03.00")
    assert np.isnan(r_new[0, 0])
    assert np.isclose(r_new[0, 1], 0.05)
    assert np.isclose(r_old[0, 1], 0.15)


def test_channel_width_and_polygonize() -> None:
    # Construct 40x40 class grid (10m px) with a 5-pixel (50m) wide water channel bounded by sandbars
    cls = np.full((40, 40), 2, dtype=np.int16)
    cls[:, 10:15] = 1  # left sandbar (5px wide -> 50m x 400m = 20,000 m^2)
    cls[:, 15:20] = 0  # 50m water channel
    cls[:, 20:25] = 1  # right sandbar

    valid = np.ones_like(cls, dtype=bool)
    min_w, mean_w = estimate_channel_mouth_width(
        cls,
        valid,
        corridor_slice=(0, 40, 0, 40),
        throat_rows=(10, 30),
        resolution_m=10.0,
        min_run_px=2,
    )
    assert min_w is not None and 40.0 <= min_w <= 60.0
    assert mean_w is not None and 40.0 <= mean_w <= 60.0

    transform = from_origin(386000.0, 1675000.0, 10.0, 10.0)
    polys, total_area = polygonize_sandbars(cls == 1, transform, "EPSG:32643", min_area_m2=400.0)
    assert len(polys) == 2
    assert np.isclose(total_area, 40000.0, atol=10.0)
