"""Predictive analytics routes for forecasting telemetry parameters."""

from typing import Dict, List, Optional
from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel

from backend.schemas.spacecraft_ontology import SPACECRAFT_ONTOLOGY
from backend.app import main as _main
from backend.config.logging import get_logger

logger = get_logger("routes.predictive")
router = APIRouter(prefix="/api/predictive", tags=["Predictive Analytics"])


class BatchForecastRequest(BaseModel):
    parameters: Dict[str, List[float]]
    steps: Optional[int] = None


# ---------------------------------------------------------------------------
# Forecast endpoints
# ---------------------------------------------------------------------------


@router.get("/forecast/{param_name}")
async def forecast_parameter(
    param_name: str,
    steps: int = Query(default=10, ge=1, le=50, description="Number of steps to forecast"),
    alpha: float = Query(default=0.3, ge=0.01, le=0.99, description="Level smoothing factor"),
    beta: float = Query(default=0.1, ge=0.01, le=0.99, description="Trend smoothing factor"),
):
    """Forecast a single telemetry parameter."""
    key = param_name.upper()
    if key not in SPACECRAFT_ONTOLOGY:
        raise HTTPException(status_code=404, detail=f"Parameter '{param_name}' not found")

    tp = _main.get_telemetry_processor()
    if not tp.recent_packets:
        raise HTTPException(status_code=404, detail="No telemetry data available for forecasting")

    packets = list(tp.recent_packets)
    values = []
    for pkt in packets:
        params = pkt.get("parameters", {})
        if key in params:
            raw = params[key]
            val = raw.get("value", raw) if isinstance(raw, dict) else raw
            try:
                values.append(float(val))
            except (TypeError, ValueError):
                pass

    if len(values) < 5:
        raise HTTPException(
            status_code=400,
            detail=f"Insufficient history for '{param_name}'. Need at least 5 data points, got {len(values)}.",
        )

    pred = _main.get_predictive()
    result = pred.forecast_parameter(
        values=values,
        steps=steps,
        alpha=alpha,
        beta=beta,
    )

    param_def = SPACECRAFT_ONTOLOGY[key]
    result["parameter"] = key
    result["unit"] = param_def.unit
    result["subsystem"] = param_def.subsystem.value if hasattr(param_def.subsystem, "value") else str(param_def.subsystem)
    result["nominal_value"] = param_def.nominal_value

    return result


@router.post("/forecast/batch")
async def forecast_batch(req: BatchForecastRequest):
    """Forecast multiple parameters at once."""
    pred = _main.get_predictive()
    results = pred.forecast_multi_parameter(
        parameter_histories=req.parameters,
        steps=req.steps,
    )
    return {
        "forecasts": results,
        "count": len(results),
    }


@router.get("/trend-alerts")
async def get_trend_alerts(
    sensitivity: float = Query(default=2.0, ge=0.5, le=5.0, description="Z-score sensitivity threshold"),
):
    """Detect parameters with concerning trends."""
    tp = _main.get_telemetry_processor()
    pred = _main.get_predictive()

    if not tp.recent_packets:
        return {"alerts": [], "message": "No telemetry data available"}

    packets = list(tp.recent_packets)
    alerts = []

    for key, param_def in SPACECRAFT_ONTOLOGY.items():
        values = []
        for pkt in packets:
            params = pkt.get("parameters", {})
            if key in params:
                raw = params[key]
                val = raw.get("value", raw) if isinstance(raw, dict) else raw
                try:
                    values.append(float(val))
                except (TypeError, ValueError):
                    pass

        if len(values) < 5:
            continue

        try:
            forecast_result = pred.forecast_parameter(values, steps=5)
            trend = forecast_result.get("trend", "stable")

            if trend in ("increasing", "decreasing"):
                last_val = values[-1]
                next_val = forecast_result["next_forecast"]
                change_pct = forecast_result.get("trend", {}).get("projected_change_pct", 0)

                near_critical = False
                if trend == "increasing" and last_val > param_def.max_value * 0.9:
                    near_critical = True
                if trend == "decreasing" and last_val < param_def.min_value * 1.1:
                    near_critical = True

                alerts.append({
                    "parameter": key,
                    "trend": trend,
                    "current_value": last_val,
                    "forecasted_value": round(next_val, 4),
                    "change_pct": round(change_pct, 2),
                    "unit": param_def.unit,
                    "subsystem": param_def.subsystem.value if hasattr(param_def.subsystem, "value") else str(param_def.subsystem),
                    "near_critical": near_critical,
                    "nominal_min": param_def.min_value,
                    "nominal_max": param_def.max_value,
                    "critical_min": param_def.critical_min,
                    "critical_max": param_def.critical_max,
                })
        except Exception as e:
            logger.warning("Trend analysis failed for param", extra={"param": key, "error": str(e)})
            continue

    alerts.sort(key=lambda a: a.get("change_pct", 0), reverse=True)

    return {
        "alerts": alerts,
        "count": len(alerts),
        "sensitivity": sensitivity,
    }
