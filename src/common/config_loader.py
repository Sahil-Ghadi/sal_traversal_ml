"""Configuration loader, path resolution, and structured logging for sal-river-ml."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class ProjectInfo(BaseModel):
    name: str
    version: str
    location_name: str
    safety_disclaimer: str


class CenterCoords(BaseModel):
    lat: float
    lon: float


class AOIConfig(BaseModel):
    center: CenterCoords
    bbox: list[float] = Field(min_length=4, max_length=4)
    target_crs: str = "EPSG:32643"
    resolution_m: float = 10.0
    mouth_corridor_bbox: list[float] = Field(min_length=4, max_length=4)
    coast_normal_deg: float = 255.0


class DateRangeConfig(BaseModel):
    start: str
    end: str = "auto"

    def resolved_end(self, lag_days: int = 0) -> str:
        """Resolve 'auto' to today (minus optional lag_days)."""
        if self.end.lower() == "auto":
            return (date.today() - timedelta(days=lag_days)).isoformat()
        return self.end


class SentinelConfig(BaseModel):
    stac_url: str
    collection: str
    date_range: DateRangeConfig
    max_scene_cloud_cover: float = 20.0
    max_aoi_cloud_fraction: float = 0.15
    min_valid_pixel_fraction: float = 0.85
    bands: list[str]
    max_scenes: int = 40


class PathsConfig(BaseModel):
    raw_sentinel_dir: str = "data/raw/sentinel"
    raw_metocean_dir: str = "data/raw/metocean"
    processed_dir: str = "data/processed"
    processed_sentinel_dir: str = "data/processed/sentinel"
    manual_masks_dir: str = "data/processed/manual_masks"
    artifacts_dir: str = "artifacts"

    def resolve(self, attr: str, root: Path = PROJECT_ROOT) -> Path:
        """Resolve a configured relative path against the repository root."""
        return (root / getattr(self, attr)).resolve()


class AppConfig(BaseModel):
    project: ProjectInfo
    aoi: AOIConfig
    sentinel: SentinelConfig
    satellite_model: dict[str, Any]
    metocean: dict[str, Any]
    siltation_model: dict[str, Any]
    paths: PathsConfig


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load and validate configs/config.yaml."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return AppConfig.model_validate(raw)


def ensure_project_dirs(cfg: AppConfig, root: Path = PROJECT_ROOT) -> dict[str, Path]:
    """Create all configured data and artifact directories if missing."""
    resolved: dict[str, Path] = {}
    for field_name in PathsConfig.model_fields:
        p = cfg.paths.resolve(field_name, root=root)
        p.mkdir(parents=True, exist_ok=True)
        resolved[field_name] = p
    return resolved


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted module logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
