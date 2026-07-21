"""Telemetry routes for Astra AI."""
import logging
from typing import Optional
from fastapi import APIRouter, Query, HTTPException
from backend.app import main as _main
from backend.schemas.spacecraft_ontology import SPACECRAFT_ONTOLOGY

logger = logging.getLogger(__name__)
router = APIRouter(tags=["telemetry"])


@router.get("/api/ontology")
async def get_ontology():
    """Return the full spacecraft telemetry ontology."""
    return {
        "total_parameters": len(SPACECRAFT_ONTOLOGY),
        "parameters": [
            {
                "name": p.name,
                "subsystem": p.subsystem.value,
                "unit": p.unit,
                "min": p.min_value,
                "max": p.max_value,
                "critical_min": p.critical_min,
                "critical_max": p.critical_max,
                "description": p.description,
                "sample_rate_hz": p.sample_rate,
            }
            for p in SPACECRAFT_ONTOLOGY.values()
        ],
    }


@router.get("/api/ontology/{param_name}")
async def get_ontology_param(param_name: str):
    """Return details for a specific telemetry parameter."""
    param = SPACECRAFT_ONTOLOGY.get(param_name.upper())
    if not param:
        raise HTTPException(status_code=404, detail=f"Parameter '{param_name}' not found")
    return {
        "name": param.name,
        "subsystem": param.subsystem.value,
        "unit": param.unit,
        "min": param.min_value,
        "max": param.max_value,
        "critical_min": param.critical_min,
        "critical_max": param.critical_max,
        "description": param.description,
        "sample_rate_hz": param.sample_rate,
        "nominal_value": param.nominal_value,
    }


@router.get("/api/telemetry/latest")
async def get_latest_telemetry():
    """Get the latest telemetry packet."""
    tp = _main.get_telemetry_processor()
    if not tp.recent_packets:
        raise HTTPException(status_code=404, detail="No telemetry data available")
    return tp.recent_packets[-1]


@router.get("/api/telemetry/parameters")
async def get_telemetry_parameters():
    """Get current parameter values with status."""
    tp = _main.get_telemetry_processor()
    if not tp.recent_packets:
        raise HTTPException(status_code=404, detail="No telemetry data available")
    latest = tp.recent_packets[-1]
    params_data = latest.get("parameters", latest)  # Handle both nested and flat formats
    result = []
    for param_name, param_obj in SPACECRAFT_ONTOLOGY.items():
        raw = params_data.get(param_name)
        if raw is None:
            continue
        # Handle both scalar and dict-wrapped values
        if isinstance(raw, dict):
            v = float(raw.get("value", raw.get("val", 0)))
            status_from_pkt = raw.get("status", "")
        else:
            v = float(raw)
            status_from_pkt = ""
        if status_from_pkt == "CRITICAL":
            status = "CRITICAL"
        elif status_from_pkt == "WARNING":
            status = "WARNING"
        elif v <= param_obj.critical_min or v >= param_obj.critical_max:
            status = "CRITICAL"
        elif v < param_obj.min_value or v > param_obj.max_value:
            status = "WARNING"
        else:
            status = "NOMINAL"
        result.append({
            "name": param_name,
            "value": v,
            "unit": param_obj.unit,
            "subsystem": param_obj.subsystem.value,
            "status": status,
            "nominal": param_obj.nominal_value,
            "min": param_obj.min_value,
            "max": param_obj.max_value,
        })
    return {"parameters": result, "timestamp": latest.get("timestamp")}


@router.get("/api/telemetry/search")
async def search_telemetry(
    param: Optional[str] = Query(None),
    subsystem: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(50, le=200),
):
    """Search telemetry data by parameter, subsystem, or status."""
    tp = _main.get_telemetry_processor()
    if not tp.recent_packets:
        raise HTTPException(status_code=404, detail="No telemetry data available")
    latest = tp.recent_packets[-1]
    params_data = latest.get("parameters", latest)  # Handle both nested and flat formats
    results = []
    for param_name, param_obj in SPACECRAFT_ONTOLOGY.items():
        if param and param.upper() not in param_name:
            continue
        if subsystem and subsystem.upper() != param_obj.subsystem.value:
            continue
        raw = params_data.get(param_name)
        if raw is None:
            continue
        # Handle both scalar and dict-wrapped values
        if isinstance(raw, dict):
            v = float(raw.get("value", raw.get("val", 0)))
            status_from_pkt = raw.get("status", "")
        else:
            v = float(raw)
            status_from_pkt = ""
        if status_from_pkt == "CRITICAL":
            param_status = "CRITICAL"
        elif status_from_pkt == "WARNING":
            param_status = "WARNING"
        elif v <= param_obj.critical_min or v >= param_obj.critical_max:
            param_status = "CRITICAL"
        elif v < param_obj.min_value or v > param_obj.max_value:
            param_status = "WARNING"
        else:
            param_status = "NOMINAL"
        if status and param_status != status.upper():
            continue
        results.append({
            "name": param_name,
            "value": v,
            "unit": param_obj.unit,
            "subsystem": param_obj.subsystem.value,
            "status": param_status,
        })
        if len(results) >= limit:
            break
    return {"results": results, "total": len(results), "timestamp": latest.get("timestamp")}


@router.get("/api/telemetry/trend/{param_name}")
async def get_parameter_trend(param_name: str, lookback: int = Query(50, le=500)):
    """Get trend data for a specific parameter."""
    param_obj = SPACECRAFT_ONTOLOGY.get(param_name.upper())
    if not param_obj:
        raise HTTPException(status_code=404, detail=f"Parameter '{param_name}' not found")
    tp = _main.get_telemetry_processor()
    trend = await tp.get_parameter_trend(param_name.upper(), lookback)
    return {
        "parameter": param_name.upper(),
        "unit": param_obj.unit,
        "subsystem": param_obj.subsystem.value,
        **trend,
    }


@router.get("/api/telemetry/history/{param_name}")
async def get_parameter_history(param_name: str, limit: int = Query(100, le=500)):
    """Get raw history for a specific parameter."""
    param_obj = SPACECRAFT_ONTOLOGY.get(param_name.upper())
    if not param_obj:
        raise HTTPException(status_code=404, detail=f"Parameter '{param_name}' not found")
    tp = _main.get_telemetry_processor()
    history = []
    for pkt in list(tp.recent_packets)[-limit:]:
        params_data = pkt.get("parameters", {})
        if param_name.upper() in params_data:
            raw = params_data[param_name.upper()]
            if isinstance(raw, dict):
                val = raw.get("value", raw.get("val", 0))
            else:
                val = raw
            history.append({"timestamp": pkt.get("timestamp"), "value": val})
    return {
        "parameter": param_name.upper(),
        "unit": param_obj.unit,
        "subsystem": param_obj.subsystem.value,
        "data_points": len(history),
        "history": history,
    }
