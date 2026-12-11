"""Lightweight FastAPI microservice for Channel Safety Board (River Sal mouth, Cutbona-Betul)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.common.config_loader import AppConfig, ensure_project_dirs, load_config
from src.siltation.advisory import assess_staleness_and_shift_risk, compute_historical_trend_summary
from src.siltation.build_dataset import SILTATION_FEATURES, engineer_features
from src.siltation.explain import explain_single_prediction
from src.siltation.fetch_metocean import fetch_live_history_and_forecast


class DailyMetoceanInput(BaseModel):
    date: str = Field(..., description="YYYY-MM-DD date")
    wave_height_mean: float = Field(..., ge=0.0)
    wave_height_max: float = Field(..., ge=0.0)
    wave_period_mean: float = Field(..., ge=1.0)
    wave_period_max: float | None = None
    wave_direction_deg: float = Field(255.0, ge=0.0, le=360.0)
    swell_height_mean: float = Field(0.5, ge=0.0)
    swell_height_max: float | None = None
    swell_period_mean: float = Field(8.0, ge=1.0)
    swell_direction_deg: float = Field(255.0, ge=0.0, le=360.0)
    precip_sum_mm: float = Field(0.0, ge=0.0)
    rain_sum_mm: float | None = None
    wind_speed_mean: float = Field(10.0, ge=0.0)
    wind_speed_max: float = Field(15.0, ge=0.0)
    wind_gusts_max: float = Field(20.0, ge=0.0)
    wind_direction_deg: float = Field(255.0, ge=0.0, le=360.0)
    surface_pressure_mean: float = Field(1010.0, ge=900.0, le=1060.0)
    surface_pressure_min: float | None = None


class PredictSiltationRequest(BaseModel):
    use_live_forecast: bool = Field(
        default=True,
        description="If true and metocean_history is omitted, fetch recent + forecast data from Open-Meteo.",
    )
    target_date: str | None = Field(
        default=None,
        description="Target YYYY-MM-DD date when using live forecast (defaults to today / latest available).",
    )
    metocean_history: list[DailyMetoceanInput] | None = Field(
        default=None,
        description="Optional chronological daily metocean observations (last 7-30 days recommended).",
    )
    feature_overrides: dict[str, float] | None = Field(
        default=None,
        description="Optional direct pre-engineered feature overrides for deterministic simulation.",
    )


class OlderChannelReportInput(BaseModel):
    date: str = Field(..., description="YYYY-MM-DD date of older channel report / sounding")
    reported_min_depth_m: float | None = Field(default=None, ge=0.0)
    reported_min_width_m: float | None = Field(default=None, ge=0.0)
    status: str | None = Field(default=None, description="e.g. clear, shoaling, narrow, shifted, caution")
    notes: str | None = None


class DecisionContextRequest(BaseModel):
    use_live_forecast: bool = True
    forecast_days: int = Field(default=3, ge=1, le=7)
    latest_report_date: str | None = Field(
        default=None,
        description="Date of the most recent channel/fishermen report to check if overnight shifts make it misleading today.",
    )
    older_channel_reports: list[OlderChannelReportInput] | None = Field(
        default=None,
        description="Optional older channel reports to fuse with Model 1 satellite morphology trends.",
    )
    metocean_history: list[DailyMetoceanInput] | None = Field(
        default=None,
        description="Optional custom daily metocean series instead of live Open-Meteo.",
    )


class DriverPayload(BaseModel):
    feature: str
    label: str
    value: float
    unit: str
    shap_value: float
    direction: str
    summary: str


class SiltationPredictionResponse(BaseModel):
    location: str
    date: str
    predicted_risk: Literal["Low", "Moderate", "High"]
    probabilities: dict[str, float]
    inspection_recommended: bool
    advisory_action: str
    top_drivers: list[DriverPayload]
    advisory_only: bool = True
    safety_notice: str


class ServiceState:
    """Container for loaded artifacts and configuration."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.dirs = ensure_project_dirs(cfg)
        self.siltation_model: Any = None
        self.siltation_explainer: shap.TreeExplainer | None = None
        self.siltation_schema: dict[str, Any] = {}
        self.sandbar_metrics: pd.DataFrame = pd.DataFrame()
        self.sandbar_overlays: dict[str, Any] = {}
        self.sandbar_latest: dict[str, Any] = {}
        self.sandbar_eval: dict[str, Any] = {}
        self.siltation_eval: dict[str, Any] = {}
        self.reload()

    def reload(self) -> None:
        art = self.dirs["artifacts_dir"]
        proc = self.dirs["processed_dir"]

        xgb_path = art / "siltation_xgb_model.joblib"
        if xgb_path.exists():
            self.siltation_model = joblib.load(xgb_path)
            self.siltation_explainer = shap.TreeExplainer(self.siltation_model)

        schema_path = art / "siltation_feature_schema.json"
        if schema_path.exists():
            self.siltation_schema = json.loads(schema_path.read_text(encoding="utf-8"))

        metrics_path = proc / "sandbar_metrics.csv"
        if metrics_path.exists():
            self.sandbar_metrics = pd.read_csv(metrics_path)

        overlays_path = art / "sandbar_overlays.geojson"
        if overlays_path.exists():
            self.sandbar_overlays = json.loads(overlays_path.read_text(encoding="utf-8"))

        latest_path = art / "sandbar_latest.geojson"
        if latest_path.exists():
            self.sandbar_latest = json.loads(latest_path.read_text(encoding="utf-8"))

        s_eval_path = art / "sandbar_eval.json"
        if s_eval_path.exists():
            self.sandbar_eval = json.loads(s_eval_path.read_text(encoding="utf-8"))

        m2_eval_path = art / "siltation_eval.json"
        if m2_eval_path.exists():
            self.siltation_eval = json.loads(m2_eval_path.read_text(encoding="utf-8"))


def _advisory_action_for_risk(risk: str) -> tuple[bool, str]:
    if risk == "High":
        return True, "Priority harbour coordinator channel inspection & bathymetric check advised."
    if risk == "Moderate":
        return True, "Schedule routine visual/sounding check of the Cutbona-Betul bar throat."
    return False, "Low sediment-mobility conditions; continue routine monitoring."


def _score_feature_row(state: ServiceState, row_df: pd.DataFrame, row_date: str) -> SiltationPredictionResponse:
    if state.siltation_model is None or state.siltation_explainer is None:
        raise HTTPException(status_code=503, detail="Siltation XGBoost model artifact not loaded.")

    feature_names = state.siltation_schema.get("features", SILTATION_FEATURES)
    class_names = list(state.cfg.siltation_model["classes"])

    X = row_df[feature_names].to_numpy(dtype=np.float32)
    probs = state.siltation_model.predict_proba(X)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = class_names[pred_idx]

    drivers = explain_single_prediction(
        state.siltation_explainer,
        X,
        pred_idx,
        feature_names=feature_names,
        top_k=int(state.cfg.siltation_model["shap"]["top_k_drivers"]),
    )
    inspect_flag, action_text = _advisory_action_for_risk(pred_label)

    return SiltationPredictionResponse(
        location=state.cfg.project.location_name,
        date=row_date,
        predicted_risk=pred_label,  # type: ignore[arg-type]
        probabilities={class_names[i]: round(float(probs[i]), 4) for i in range(len(class_names))},
        inspection_recommended=inspect_flag,
        advisory_action=action_text,
        top_drivers=[DriverPayload(**d) for d in drivers],
        advisory_only=True,
        safety_notice=state.cfg.project.safety_disclaimer,
    )


def create_app(config_path: str | Path | None = None) -> FastAPI:
    cfg = load_config(config_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = ServiceState(cfg)
        yield

    app = FastAPI(
        title="Sal River Channel Safety Board ML API",
        version=cfg.project.version,
        description=(
            "Advisory environmental ML service for the River Sal mouth (Cutbona-Betul, Goa). "
            "Provides historical sandbar morphology trends and siltation-shift risk alerts. "
            "Does NOT predict safe navigation paths or certify passage safety."
        ),
        lifespan=lifespan,
    )

    def _svc() -> ServiceState:
        if not hasattr(app.state, "service"):
            app.state.service = ServiceState(cfg)
        return app.state.service

    def _metocean_inputs_to_df(items: list[DailyMetoceanInput]) -> pd.DataFrame:
        rows = []
        for item in items:
            d = item.model_dump()
            d["wave_period_max"] = d["wave_period_max"] or d["wave_period_mean"]
            d["swell_height_max"] = d["swell_height_max"] or d["swell_height_mean"]
            d["rain_sum_mm"] = d["rain_sum_mm"] if d["rain_sum_mm"] is not None else d["precip_sum_mm"]
            d["surface_pressure_min"] = d["surface_pressure_min"] or d["surface_pressure_mean"]
            rows.append(d)
        return pd.DataFrame(rows)

    @app.get("/")
    def root() -> dict[str, Any]:
        svc = _svc()
        return {
            "service": svc.cfg.project.name,
            "location": svc.cfg.project.location_name,
            "docs_url": "/docs",
            "endpoints": [
                "/health",
                "/api/v1/sandbar/trends",
                "/api/v1/sandbar/overlay",
                "/api/v1/siltation/forecast",
                "/api/v1/siltation/predict",
                "/api/v1/advisory/decision-context",
                "/api/v1/model-card",
            ],
            "advisory_only": True,
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        svc = _svc()
        latest_sat_date = (
            str(svc.sandbar_metrics["date"].iloc[-1])
            if not svc.sandbar_metrics.empty
            else None
        )
        return {
            "status": "ok",
            "service": svc.cfg.project.name,
            "location": svc.cfg.project.location_name,
            "aoi_center": svc.cfg.aoi.center.model_dump(),
            "models": {
                "sandbar_overlays_loaded": bool(svc.sandbar_overlays),
                "sandbar_metrics_rows": int(len(svc.sandbar_metrics)),
                "latest_satellite_date": latest_sat_date,
                "siltation_classifier_loaded": svc.siltation_model is not None,
            },
            "advisory_only": True,
            "safety_notice": svc.cfg.project.safety_disclaimer,
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/api/v1/sandbar/trends")
    def get_sandbar_trends(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        svc = _svc()
        if svc.sandbar_metrics.empty:
            raise HTTPException(status_code=404, detail="sandbar_metrics.csv not found or empty.")

        df = svc.sandbar_metrics.tail(limit).copy()
        records = json.loads(df.to_json(orient="records"))
        latest = records[-1]
        first = records[0]
        return {
            "location": svc.cfg.project.location_name,
            "aoi_bbox": svc.cfg.aoi.bbox,
            "count": len(records),
            "summary": {
                "earliest_date": first["date"],
                "latest_date": latest["date"],
                "latest_sandbar_area_m2": latest["sandbar_area_m2"],
                "latest_min_channel_width_m": latest["min_channel_width_m"],
                "net_area_change_m2": round(float(latest["sandbar_area_m2"]) - float(first["sandbar_area_m2"]), 2),
            },
            "observations": records,
            "advisory_only": True,
            "safety_notice": svc.cfg.project.safety_disclaimer,
        }

    @app.get("/api/v1/sandbar/overlay")
    def get_sandbar_overlay(date_str: str | None = Query(default=None, alias="date")) -> dict[str, Any]:
        svc = _svc()
        if not date_str:
            if not svc.sandbar_latest:
                raise HTTPException(status_code=404, detail="sandbar_latest.geojson not found.")
            return svc.sandbar_latest

        if not svc.sandbar_overlays:
            raise HTTPException(status_code=404, detail="sandbar_overlays.geojson not found.")

        matching = [
            f
            for f in svc.sandbar_overlays.get("features", [])
            if f.get("properties", {}).get("date") == date_str
        ]
        if not matching:
            raise HTTPException(status_code=404, detail=f"No sandbar overlay polygons found for date {date_str}.")

        return {
            "type": "FeatureCollection",
            "metadata": {
                "location": svc.cfg.project.location_name,
                "date": date_str,
                "advisory_only": True,
                "safety_disclaimer": svc.cfg.project.safety_disclaimer,
            },
            "features": matching,
        }

    @app.post("/api/v1/siltation/predict", response_model=SiltationPredictionResponse)
    def predict_siltation(req: PredictSiltationRequest) -> SiltationPredictionResponse:
        svc = _svc()
        feature_names = svc.siltation_schema.get("features", SILTATION_FEATURES)

        if req.metocean_history:
            raw_df = _metocean_inputs_to_df(req.metocean_history)
            feat_df = engineer_features(
                raw_df,
                sandbar_metrics=svc.sandbar_metrics if not svc.sandbar_metrics.empty else None,
                coast_normal_deg=svc.cfg.aoi.coast_normal_deg,
                lunar_reference_date=svc.cfg.siltation_model["lunar_reference_date"],
            )
            target_row = feat_df.tail(1).copy()
            pred_date = str(target_row["date"].iloc[0])
        elif req.feature_overrides and not req.use_live_forecast:
            row_dict = {f: float(req.feature_overrides.get(f, 0.0)) for f in feature_names}
            target_row = pd.DataFrame([row_dict])
            pred_date = req.target_date or date.today().isoformat()
        elif req.use_live_forecast:
            try:
                live_df = fetch_live_history_and_forecast(svc.cfg, past_days=35, forecast_days=7)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Failed fetching live Open-Meteo data: {exc}") from exc

            feat_df = engineer_features(
                live_df,
                sandbar_metrics=svc.sandbar_metrics if not svc.sandbar_metrics.empty else None,
                coast_normal_deg=svc.cfg.aoi.coast_normal_deg,
                lunar_reference_date=svc.cfg.siltation_model["lunar_reference_date"],
            )
            desired_date = req.target_date or date.today().isoformat()
            matched = feat_df[feat_df["date"] == desired_date]
            target_row = (matched.head(1) if not matched.empty else feat_df.tail(1)).copy()
            pred_date = str(target_row["date"].iloc[0])
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide `metocean_history`, set `use_live_forecast=true`, or provide `feature_overrides`.",
            )

        if req.feature_overrides:
            for k, v in req.feature_overrides.items():
                if k in target_row.columns:
                    target_row[k] = float(v)

        return _score_feature_row(svc, target_row, pred_date)

    @app.get("/api/v1/siltation/forecast")
    def forecast_siltation(days: int = Query(default=7, ge=1, le=7)) -> dict[str, Any]:
        svc = _svc()
        try:
            live_df = fetch_live_history_and_forecast(svc.cfg, past_days=35, forecast_days=days)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed fetching live Open-Meteo forecast: {exc}") from exc

        feat_df = engineer_features(
            live_df,
            sandbar_metrics=svc.sandbar_metrics if not svc.sandbar_metrics.empty else None,
            coast_normal_deg=svc.cfg.aoi.coast_normal_deg,
            lunar_reference_date=svc.cfg.siltation_model["lunar_reference_date"],
        )
        horizon_df = feat_df.tail(days).reset_index(drop=True)
        forecasts = [
            _score_feature_row(svc, horizon_df.iloc[[i]], str(horizon_df["date"].iloc[i])).model_dump()
            for i in range(len(horizon_df))
        ]
        return {
            "location": svc.cfg.project.location_name,
            "horizon_days": len(forecasts),
            "forecasts": forecasts,
            "advisory_only": True,
            "safety_notice": svc.cfg.project.safety_disclaimer,
        }

    def _build_decision_context(req: DecisionContextRequest) -> dict[str, Any]:
        svc = _svc()
        if req.metocean_history:
            raw_df = _metocean_inputs_to_df(req.metocean_history)
        elif req.use_live_forecast:
            try:
                raw_df = fetch_live_history_and_forecast(svc.cfg, past_days=35, forecast_days=req.forecast_days)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Failed fetching live Open-Meteo data: {exc}") from exc
        else:
            raise HTTPException(status_code=400, detail="Provide `metocean_history` or set `use_live_forecast=true`.")

        feat_df = engineer_features(
            raw_df,
            sandbar_metrics=svc.sandbar_metrics if not svc.sandbar_metrics.empty else None,
            coast_normal_deg=svc.cfg.aoi.coast_normal_deg,
            lunar_reference_date=svc.cfg.siltation_model["lunar_reference_date"],
        )

        # Anchor "today" to today's date if present in live window, else latest history row
        today_iso = date.today().isoformat()
        if req.metocean_history:
            horizon_df = feat_df.tail(min(req.forecast_days, len(feat_df))).reset_index(drop=True)
            today_row = feat_df.tail(1)
        else:
            future_slice = feat_df[feat_df["date"] >= today_iso]
            horizon_df = (future_slice.head(req.forecast_days) if not future_slice.empty else feat_df.tail(req.forecast_days)).reset_index(drop=True)
            today_row = horizon_df.iloc[[0]]

        today_date = str(today_row["date"].iloc[0])
        today_pred = _score_feature_row(svc, today_row, today_date)
        outlook = [
            _score_feature_row(svc, horizon_df.iloc[[i]], str(horizon_df["date"].iloc[i])).model_dump()
            for i in range(len(horizon_df))
        ]

        reports_list = [r.model_dump() for r in req.older_channel_reports] if req.older_channel_reports else None
        ref_report_date = req.latest_report_date
        if not ref_report_date and reports_list:
            ref_report_date = max(r["date"] for r in reports_list)

        trend_summary = compute_historical_trend_summary(
            svc.sandbar_metrics,
            older_channel_reports=reports_list,
        )
        latest_sat_date = (
            str(svc.sandbar_metrics["date"].sort_values().iloc[-1])
            if not svc.sandbar_metrics.empty
            else None
        )
        staleness = assess_staleness_and_shift_risk(
            today_date=today_date,
            today_risk=today_pred.predicted_risk,
            today_probs=today_pred.probabilities,
            feature_history_df=feat_df,
            latest_satellite_date=latest_sat_date,
            latest_report_date=ref_report_date,
        )

        return {
            "location": svc.cfg.project.location_name,
            "evaluated_date": today_date,
            "stream_3_historical_trends": trend_summary,
            "stream_4_current_forecast": {
                "today": today_pred.model_dump(),
                "multi_day_outlook": outlook,
            },
            "freshness_and_shift_alert": staleness,
            "advisory_only": True,
            "safety_notice": svc.cfg.project.safety_disclaimer,
        }

    @app.get("/api/v1/advisory/decision-context")
    def get_decision_context(
        forecast_days: int = Query(default=3, ge=1, le=7),
        latest_report_date: str | None = Query(default=None, description="YYYY-MM-DD date of last channel/fishermen report"),
    ) -> dict[str, Any]:
        return _build_decision_context(
            DecisionContextRequest(
                use_live_forecast=True,
                forecast_days=forecast_days,
                latest_report_date=latest_report_date,
            )
        )

    @app.post("/api/v1/advisory/decision-context")
    def post_decision_context(req: DecisionContextRequest) -> dict[str, Any]:
        return _build_decision_context(req)

    @app.get("/api/v1/model-card")
    def get_model_card() -> dict[str, Any]:
        svc = _svc()
        return {
            "project": svc.cfg.project.model_dump(),
            "aoi": svc.cfg.aoi.model_dump(),
            "sandbar_evaluation": svc.sandbar_eval,
            "siltation_evaluation": svc.siltation_eval,
            "siltation_features": svc.siltation_schema.get("feature_metadata", []),
            "advisory_only": True,
        }

    return app


app = create_app()
