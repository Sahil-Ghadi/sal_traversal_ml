"""Historical trend synthesis and stale-information ("misleading today") assessment for decision support."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd


def compute_historical_trend_summary(
    sandbar_metrics_df: pd.DataFrame,
    older_channel_reports: list[dict[str, Any]] | None = None,
    lookback_scenes: int = 5,
) -> dict[str, Any]:
    """
    Summarize historical sandbar & older channel report trends (Stream 3).

    Projects near-term morphological tendency (accretion/narrowing vs erosion/widening)
    from recent clear Sentinel-2 passes and optional historical channel reports.
    """
    sat_summary: dict[str, Any] = {
        "available": False,
        "scene_count": 0,
        "trend_direction": "insufficient_data",
    }

    if sandbar_metrics_df is not None and not sandbar_metrics_df.empty:
        df = sandbar_metrics_df.sort_values("date").reset_index(drop=True)
        recent = df.tail(max(2, lookback_scenes)).reset_index(drop=True)
        first_r = recent.iloc[0]
        last_r = recent.iloc[-1]

        area_change = float(last_r["sandbar_area_m2"]) - float(first_r["sandbar_area_m2"])
        dt_days = max(1, (pd.Timestamp(last_r["date"]) - pd.Timestamp(first_r["date"])).days)
        area_rate = area_change / dt_days

        w_start = first_r.get("min_channel_width_m")
        w_end = last_r.get("min_channel_width_m")
        width_change = (
            round(float(w_end) - float(w_start), 2)
            if pd.notna(w_start) and pd.notna(w_end)
            else None
        )

        if area_rate > 150.0 or (width_change is not None and width_change <= -5.0):
            direction = "accreting_and_narrowing"
            outlook = (
                "Recent satellite passes show sandbar growth / channel throat narrowing; "
                "bar crest shoaling may continue if dry-season onshore wave transport persists."
            )
        elif area_rate < -150.0 or (width_change is not None and width_change >= 5.0):
            direction = "eroding_and_widening"
            outlook = (
                "Recent satellite passes show net sandbar erosion / throat widening, "
                "consistent with stronger flushing flow or wave scour."
            )
        else:
            direction = "relatively_stable"
            outlook = (
                "Recent clear satellite passes show minor net sandbar area variation; "
                "continue routine monitoring for sudden swell or runoff shifts."
            )

        sat_summary = {
            "available": True,
            "scene_count": int(len(df)),
            "window_start_date": str(first_r["date"]),
            "window_end_date": str(last_r["date"]),
            "latest_sandbar_area_m2": round(float(last_r["sandbar_area_m2"]), 2),
            "latest_min_channel_width_m": round(float(w_end), 2) if pd.notna(w_end) else None,
            "recent_area_change_m2": round(area_change, 2),
            "recent_area_rate_m2_per_day": round(area_rate, 2),
            "recent_min_width_change_m": width_change,
            "trend_direction": direction,
            "morphological_trend_outlook": outlook,
        }

    report_summary: dict[str, Any] = {
        "provided_count": 0,
        "latest_report_date": None,
        "depth_trend_m": None,
        "width_trend_m": None,
        "historical_caution_rate": None,
    }

    if older_channel_reports:
        rep_df = pd.DataFrame(older_channel_reports)
        rep_df["date_dt"] = pd.to_datetime(rep_df["date"])
        rep_df = rep_df.sort_values("date_dt").reset_index(drop=True)

        depth_trend = None
        if "reported_min_depth_m" in rep_df.columns and rep_df["reported_min_depth_m"].notna().sum() >= 2:
            valid_d = rep_df["reported_min_depth_m"].dropna()
            depth_trend = round(float(valid_d.iloc[-1]) - float(valid_d.iloc[0]), 2)

        width_trend = None
        if "reported_min_width_m" in rep_df.columns and rep_df["reported_min_width_m"].notna().sum() >= 2:
            valid_w = rep_df["reported_min_width_m"].dropna()
            width_trend = round(float(valid_w.iloc[-1]) - float(valid_w.iloc[0]), 2)

        caution_rate = None
        if "status" in rep_df.columns:
            statuses = rep_df["status"].astype(str).str.lower()
            caution_rate = round(float(statuses.isin(["shoaling", "narrow", "caution", "restricted", "shifted"]).mean()), 3)

        report_summary = {
            "provided_count": int(len(rep_df)),
            "earliest_report_date": str(rep_df["date_dt"].iloc[0].date().isoformat()),
            "latest_report_date": str(rep_df["date_dt"].iloc[-1].date().isoformat()),
            "latest_reported_min_depth_m": (
                round(float(rep_df["reported_min_depth_m"].dropna().iloc[-1]), 2)
                if "reported_min_depth_m" in rep_df.columns and rep_df["reported_min_depth_m"].notna().any()
                else None
            ),
            "latest_reported_min_width_m": (
                round(float(rep_df["reported_min_width_m"].dropna().iloc[-1]), 2)
                if "reported_min_width_m" in rep_df.columns and rep_df["reported_min_width_m"].notna().any()
                else None
            ),
            "depth_trend_m": depth_trend,
            "width_trend_m": width_trend,
            "historical_caution_rate": caution_rate,
        }

    return {
        "satellite_morphology_trend": sat_summary,
        "older_channel_reports_summary": report_summary,
    }


def assess_staleness_and_shift_risk(
    today_date: str,
    today_risk: str,
    today_probs: dict[str, float],
    feature_history_df: pd.DataFrame,
    latest_satellite_date: str | None,
    latest_report_date: str | None = None,
) -> dict[str, Any]:
    """
    Evaluate whether yesterday's or older channel observations may now be misleading today.

    Detects:
      1. Elevated siltation-shift risk today or since the last channel report.
      2. Overnight / recent spikes in wave energy or monsoon rainfall since the reference report.
      3. High spring-tide current amplification paired with active wave energy.
      4. Aged satellite imagery (> 10 days since last clear pass).
    """
    today_dt = pd.Timestamp(today_date)
    reasons: list[str] = []
    shift_severity = 0  # 0=consistent, 1=caution, 2=likely misleading

    days_since_sat: int | None = None
    if latest_satellite_date:
        days_since_sat = max(0, int((today_dt - pd.Timestamp(latest_satellite_date)).days))
        if days_since_sat > 14:
            shift_severity = max(shift_severity, 1)
            reasons.append(
                f"Latest clear Sentinel-2 scan is {days_since_sat} days old ({latest_satellite_date}); "
                "recent bar geometry has not been visually confirmed from orbit."
            )

    days_since_report: int | None = None
    ref_dt = today_dt - pd.Timedelta(days=1)
    if latest_report_date:
        ref_dt = pd.Timestamp(latest_report_date)
        days_since_report = max(0, int((today_dt - ref_dt).days))

    # Compare today's conditions vs conditions on the reference/yesterday date
    df_hist = feature_history_df.copy()
    if "date_dt" not in df_hist.columns:
        df_hist["date_dt"] = pd.to_datetime(df_hist["date"])
    df_hist = df_hist.sort_values("date_dt").reset_index(drop=True)

    today_row = df_hist[df_hist["date_dt"] <= today_dt].tail(1)
    since_ref = df_hist[(df_hist["date_dt"] > ref_dt) & (df_hist["date_dt"] <= today_dt)]
    ref_row = df_hist[df_hist["date_dt"] <= ref_dt].tail(1)

    if today_risk == "High":
        shift_severity = 2
        reasons.append(
            f"Current siltation-shift risk is High ({today_probs.get('High', 0.0):.0%}); "
            "information that was accurate yesterday or earlier may be misleading today."
        )
    elif today_risk == "Moderate":
        shift_severity = max(shift_severity, 1)
        reasons.append(
            f"Current siltation-shift risk is Moderate ({today_probs.get('Moderate', 0.0):.0%}); "
            "bar depth and shoaling contours may shift between daily tides."
        )

    if not since_ref.empty and not ref_row.empty:
        ref_wave_e = float(ref_row["wave_energy_flux"].iloc[0])
        peak_wave_e = float(since_ref["wave_energy_flux"].max())
        peak_wave_h = float(since_ref["wave_height_max"].max())
        rain_since = float(since_ref["precip_sum_mm"].sum())

        if peak_wave_h >= 1.8 and peak_wave_e >= max(ref_wave_e * 1.4, 15.0):
            shift_severity = 2
            reasons.append(
                f"Wave energy spiked since {ref_dt.date().isoformat()} (peak wave height {peak_wave_h:.2f} m, "
                f"energy flux {peak_wave_e:.1f} vs {ref_wave_e:.1f} m^2*s), capable of overnight bar redistribution."
            )
        if rain_since >= 40.0:
            shift_severity = max(shift_severity, 2 if rain_since >= 80.0 else 1)
            reasons.append(
                f"{rain_since:.1f} mm of catchment rainfall accumulated since {ref_dt.date().isoformat()}, "
                "increasing River Sal discharge and sediment transport."
            )

    if not today_row.empty:
        spring_idx = float(today_row["tidal_spring_index"].iloc[0])
        wave_7d = float(today_row["wave_height_max_7d"].iloc[0])
        if spring_idx >= 0.80 and wave_7d >= 1.5:
            shift_severity = max(shift_severity, 1)
            reasons.append(
                f"Near spring-tide peak (tidal index {spring_idx:.2f}) combined with {wave_7d:.2f} m max waves "
                "amplifies tidal bar scouring/migration."
            )

    if days_since_report is not None and days_since_report >= 3 and today_risk != "Low":
        shift_severity = max(shift_severity, 2)
        reasons.append(
            f"Latest channel report is {days_since_report} days old during {today_risk} siltation-shift conditions."
        )

    if not reasons:
        reasons.append(
            "Low wave/runoff forcing since the previous day/report; bar morphology is less likely to have shifted abruptly, though routine verification still applies."
        )

    if shift_severity >= 2:
        status = "potentially_misleading_inspect"
        action = "Treat prior channel reports/notices as potentially outdated; trigger coordinator sounding/visual inspection before relying on older depths."
    elif shift_severity == 1:
        status = "use_caution_conditions_changing"
        action = "Cross-check older channel reports against recent fishermen GPS/photo observations and schedule verification."
    else:
        status = "likely_consistent"
        action = "Conditions remain calm relative to recent observations; continue routine multi-source monitoring."

    return {
        "may_be_misleading_today": shift_severity >= 2,
        "validity_status": status,
        "reference_report_date": ref_dt.date().isoformat() if latest_report_date else None,
        "days_since_last_report": days_since_report,
        "days_since_last_satellite_scan": days_since_sat,
        "reasons": reasons,
        "recommended_coordinator_action": action,
    }
