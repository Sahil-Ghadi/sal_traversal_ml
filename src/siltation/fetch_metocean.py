"""Fetch historical and forecast marine & weather variables from Open-Meteo APIs for River Sal mouth."""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.common.config_loader import AppConfig, ensure_project_dirs, get_logger, load_config

logger = get_logger(__name__)


def _request_with_retry(
    url: str,
    params: dict[str, Any],
    retries: int = 3,
    timeout: int = 30,
) -> dict[str, Any]:
    """Perform GET request with exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            wait_s = 1.5 * (2**attempt)
            logger.warning("Open-Meteo request failed (attempt %d/%d): %s", attempt + 1, retries, exc)
            if attempt < retries - 1:
                time.sleep(wait_s)
    raise RuntimeError(f"Open-Meteo API failed after {retries} attempts for {url}: {last_err}")


def _circular_mean_deg(angles_deg: pd.Series) -> float:
    """Compute circular mean angle in degrees [0, 360)."""
    vals = angles_deg.dropna().to_numpy(dtype=np.float64)
    if len(vals) == 0:
        return float("nan")
    rads = np.deg2rad(vals)
    s = float(np.mean(np.sin(rads)))
    c = float(np.mean(np.cos(rads)))
    deg = float(np.rad2deg(np.arctan2(s, c))) % 360.0
    return deg


def aggregate_hourly_to_daily(
    marine_hourly: pd.DataFrame,
    weather_hourly: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate hourly Open-Meteo marine and weather frames into daily coastal summaries."""
    m = marine_hourly.copy()
    w = weather_hourly.copy()

    m["date"] = pd.to_datetime(m["time"]).dt.strftime("%Y-%m-%d")
    w["date"] = pd.to_datetime(w["time"]).dt.strftime("%Y-%m-%d")

    m_daily = m.groupby("date", as_index=False).agg(
        wave_height_mean=("wave_height", "mean"),
        wave_height_max=("wave_height", "max"),
        wave_period_mean=("wave_period", "mean"),
        wave_period_max=("wave_period", "max"),
        wave_direction_deg=("wave_direction", _circular_mean_deg),
        swell_height_mean=("swell_wave_height", "mean"),
        swell_height_max=("swell_wave_height", "max"),
        swell_period_mean=("swell_wave_period", "mean"),
        swell_direction_deg=("swell_wave_direction", _circular_mean_deg),
    )

    w_daily = w.groupby("date", as_index=False).agg(
        precip_sum_mm=("precipitation", "sum"),
        rain_sum_mm=("rain", "sum"),
        wind_speed_mean=("wind_speed_10m", "mean"),
        wind_speed_max=("wind_speed_10m", "max"),
        wind_gusts_max=("wind_gusts_10m", "max"),
        wind_direction_deg=("wind_direction_10m", _circular_mean_deg),
        surface_pressure_mean=("surface_pressure", "mean"),
        surface_pressure_min=("surface_pressure", "min"),
    )

    daily = pd.merge(m_daily, w_daily, on="date", how="inner").sort_values("date").reset_index(drop=True)
    return daily


def _year_chunks(start_str: str, end_str: str) -> list[tuple[str, str]]:
    """Split [start_str, end_str] into <= 365-day inclusive chunks."""
    start_d = date.fromisoformat(start_str)
    end_d = date.fromisoformat(end_str)
    if end_d < start_d:
        return []
    chunks: list[tuple[str, str]] = []
    cur = start_d
    while cur <= end_d:
        nxt = min(end_d, date(cur.year, 12, 31))
        chunks.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt + timedelta(days=1)
    return chunks


def _discover_latest_archive_date(weather_forecast_url: str, lat: float, lon: float, tz: str) -> date:
    """Query forecast API (today) to determine real wall-clock upper bound on the API server."""
    try:
        payload = _request_with_retry(
            weather_forecast_url,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "precipitation",
                "past_days": 7,
                "forecast_days": 1,
                "timezone": tz,
            },
            retries=2,
            timeout=15,
        )
        times = payload.get("hourly", {}).get("time", [])
        if times:
            latest_str = times[-1][:10]
            return date.fromisoformat(latest_str) - timedelta(days=5)
    except Exception:
        pass
    return date.today() - timedelta(days=5)


def fetch_historical_metocean(cfg: AppConfig, force: bool = False) -> pd.DataFrame:
    """Fetch multi-year historical Open-Meteo marine & weather data and cache daily summaries."""
    dirs = ensure_project_dirs(cfg)
    raw_dir = dirs["raw_metocean_dir"]
    chunks_dir = raw_dir / "raw"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    out_csv = raw_dir / "metocean_daily.csv"

    if out_csv.exists() and not force:
        existing = pd.read_csv(out_csv)
        if not existing.empty:
            logger.info("Using cached metocean daily data (%d rows) at %s", len(existing), out_csv)
            return existing

    lat = cfg.aoi.center.lat
    lon = cfg.aoi.center.lon
    m_cfg = cfg.metocean
    tz = m_cfg["timezone"]
    start_str = m_cfg["date_range"]["start"]
    end_cfg = m_cfg["date_range"]["end"]

    if str(end_cfg).lower() == "auto":
        # Anchor archive end date to the actual Open-Meteo server date minus 5-day archive lag
        end_d = min(date.today() - timedelta(days=5), _discover_latest_archive_date(m_cfg["weather_forecast_url"], lat, lon, tz))
        end_str = end_d.isoformat()
    else:
        end_str = str(end_cfg)

    logger.info("Fetching Open-Meteo Marine & Weather Archive (%s to %s) at (%.3f, %.3f)", start_str, end_str, lat, lon)
    marine_frames: list[pd.DataFrame] = []
    weather_frames: list[pd.DataFrame] = []

    for c_start, c_end in _year_chunks(start_str, end_str):
        m_cache = chunks_dir / f"marine_{c_start}_{c_end}.json"
        w_cache = chunks_dir / f"weather_{c_start}_{c_end}.json"

        if m_cache.exists() and not force:
            m_json = json.loads(m_cache.read_text(encoding="utf-8"))
        else:
            m_json = _request_with_retry(
                m_cfg["marine_api_url"],
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": c_start,
                    "end_date": c_end,
                    "hourly": ",".join(m_cfg["marine_hourly_vars"]),
                    "cell_selection": "sea",
                    "timezone": tz,
                },
            )
            m_cache.write_text(json.dumps(m_json), encoding="utf-8")

        if w_cache.exists() and not force:
            w_json = json.loads(w_cache.read_text(encoding="utf-8"))
        else:
            w_json = _request_with_retry(
                m_cfg["weather_archive_url"],
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": c_start,
                    "end_date": c_end,
                    "hourly": ",".join(m_cfg["weather_hourly_vars"]),
                    "timezone": tz,
                },
            )
            w_cache.write_text(json.dumps(w_json), encoding="utf-8")

        if "hourly" in m_json:
            marine_frames.append(pd.DataFrame(m_json["hourly"]))
        if "hourly" in w_json:
            weather_frames.append(pd.DataFrame(w_json["hourly"]))

    if not marine_frames or not weather_frames:
        raise RuntimeError("Failed to collect Open-Meteo marine and weather chunks.")

    marine_all = pd.concat(marine_frames, ignore_index=True)
    weather_all = pd.concat(weather_frames, ignore_index=True)
    daily = aggregate_hourly_to_daily(marine_all, weather_all)

    # Drop days where marine observations are completely absent (before archive start)
    daily = daily[daily["wave_height_mean"].notna()].reset_index(drop=True)

    # Interpolate occasional short gaps if any
    numeric_cols = [c for c in daily.columns if c != "date"]
    daily[numeric_cols] = daily[numeric_cols].interpolate(method="linear", limit=3).ffill().bfill()

    daily.to_csv(out_csv, index=False)
    logger.info("Saved %d daily metocean rows (%s -> %s) to %s", len(daily), daily["date"].iloc[0], daily["date"].iloc[-1], out_csv)
    return daily


def fetch_live_history_and_forecast(
    cfg: AppConfig,
    past_days: int = 35,
    forecast_days: int = 7,
) -> pd.DataFrame:
    """Fetch recent past + 7-day forecast daily metocean data for live inference."""
    lat = cfg.aoi.center.lat
    lon = cfg.aoi.center.lon
    m_cfg = cfg.metocean
    tz = m_cfg["timezone"]

    m_json = _request_with_retry(
        m_cfg["marine_api_url"],
        params={
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(m_cfg["marine_hourly_vars"]),
            "past_days": past_days,
            "forecast_days": forecast_days,
            "cell_selection": "sea",
            "timezone": tz,
        },
        retries=2,
        timeout=20,
    )
    w_json = _request_with_retry(
        m_cfg["weather_forecast_url"],
        params={
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(m_cfg["weather_hourly_vars"]),
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": tz,
        },
        retries=2,
        timeout=20,
    )
    daily = aggregate_hourly_to_daily(
        pd.DataFrame(m_json["hourly"]),
        pd.DataFrame(w_json["hourly"]),
    )
    numeric_cols = [c for c in daily.columns if c != "date"]
    daily[numeric_cols] = daily[numeric_cols].interpolate(method="linear", limit=3).ffill().bfill()
    daily["fetched_at_utc"] = datetime.now(timezone.utc).isoformat()
    return daily


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch historical Open-Meteo marine & weather data.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--force", action="store_true", help="Ignore cache and re-download")
    args = parser.parse_args()

    cfg = load_config(args.config)
    fetch_historical_metocean(cfg, force=args.force)


if __name__ == "__main__":
    main()
