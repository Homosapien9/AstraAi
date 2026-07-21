"""Anomaly detection and failure mode routes for Astra AI."""

from typing import Optional, List
from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel

from backend.schemas.spacecraft_ontology import (
    SPACECRAFT_ONTOLOGY,
    FAILURE_MODES,
    AnomalyType,
)
from backend.app import main as _main
from backend.config.logging import get_logger

logger = get_logger("routes.anomaly")
router = APIRouter(prefix="/api", tags=["Anomalies"])


class DetectRequest(BaseModel):
    packet: Optional[dict] = None
    use_ml: bool = True


# ---------------------------------------------------------------------------
# Failure mode catalog
# ---------------------------------------------------------------------------


@router.get("/failure-modes")
async def get_failure_modes(subsystem: Optional[str] = None):
    """List all known failure modes, optionally filtered by subsystem."""
    result = []
    for fm_id, fm in FAILURE_MODES.items():
        if subsystem and fm.subsystem.lower() != subsystem.lower():
            continue
        result.append({
            "id": fm.id,
            "name": fm.name,
            "subsystem": fm.subsystem,
            "severity": fm.severity,
            "symptoms": fm.symptoms,
            "typical_cause": fm.typical_cause,
            "mitigation_steps": fm.mitigation_steps,
            "description": fm.description,
            "related_failures": fm.related_failures,
        })
    return {"failure_modes": result, "count": len(result)}


@router.get("/failure-modes/{fm_id}")
async def get_failure_mode_detail(fm_id: str):
    """Get details for a specific failure mode."""
    fm_id_upper = fm_id.upper()
    if fm_id_upper not in FAILURE_MODES:
        raise HTTPException(status_code=404, detail=f"Failure mode '{fm_id}' not found")
    fm = FAILURE_MODES[fm_id_upper]
    return {
        "id": fm.id,
        "name": fm.name,
        "subsystem": fm.subsystem,
        "severity": fm.severity,
        "symptoms": fm.symptoms,
        "typical_cause": fm.typical_cause,
        "mitigation_steps": fm.mitigation_steps,
        "description": fm.description,
        "related_failures": fm.related_failures,
    }


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------


@router.post("/anomalies/detect")
async def detect_anomalies(req: DetectRequest):
    """Run anomaly detection on a telemetry packet (or latest if not provided)."""
    ae = _main.get_anomaly_engine()
    tp = _main.get_telemetry_processor()

    if req.packet:
        packet = req.packet
    else:
        if not tp.recent_packets:
            raise HTTPException(status_code=404, detail="No telemetry data available")
        packet = list(tp.recent_packets)[-1]

    result = await ae.analyze_packet(packet)

    return {
        "statistical_detections": result.get("statistical_detections", []),
        "ml_detection": result.get("ml_detection", {}),
        "failure_mode_matches": result.get("failure_mode_matches", []),
        "cascading_risks": result.get("cascading_risks", []),
        "correlated_anomalies": result.get("correlated_anomalies", []),
        "packet_timestamp": packet.get("timestamp", ""),
    }


@router.get("/anomalies/history")
async def get_anomaly_history(limit: int = Query(default=50, ge=1, le=500)):
    """Get recent anomaly detection history."""
    ae = _main.get_anomaly_engine()
    stats = ae.get_stats()

    correlated = []
    if hasattr(ae, "correlation_engine"):
        try:
            correlated = ae.correlation_engine.find_correlated_anomalies(
                window_seconds=300
            )
        except Exception:
            pass

    return {
        "stats": stats,
        "correlated_anomalies": correlated,
        "total_detected": stats.get("total_anomalies", 0),
    }


@router.get("/anomalies/stats")
async def get_anomaly_stats():
    """Get anomaly detection engine statistics."""
    ae = _main.get_anomaly_engine()
    stats = ae.get_stats()

    stat_detections = stats.get("statistical_detections", 0)
    ml_detections = stats.get("ml_detections", 0)
    failure_matches = stats.get("failure_mode_matches", 0)

    return {
        **stats,
        "breakdown": {
            "statistical": stat_detections,
            "ml": ml_detections,
            "failure_mode": failure_matches,
        },
        "total": stat_detections + ml_detections + failure_matches,
    }


@router.get("/anomalies/correlations")
async def get_anomaly_correlations(window: int = Query(default=300, ge=10, le=3600)):
    """Find correlated anomalies within a time window (seconds)."""
    ae = _main.get_anomaly_engine()
    if not hasattr(ae, "correlation_engine"):
        return {"correlations": [], "message": "Correlation engine not available"}

    try:
        correlations = ae.correlation_engine.find_correlated_anomalies(
            window_seconds=window
        )
        return {"correlations": correlations, "count": len(correlations)}
    except Exception as e:
        return {"correlations": [], "error": str(e)}


@router.get("/anomalies/timeline")
async def get_anomaly_timeline(limit: int = Query(default=100, ge=1, le=500)):
    """Get a timeline of all recent anomalies."""
    ae = _main.get_anomaly_engine()

    anomalies = []
    if hasattr(ae, "correlation_engine"):
        try:
            anomalies = ae.correlation_engine.anomaly_history[-limit:]
        except (AttributeError, TypeError):
            pass

    return {
        "anomalies": anomalies,
        "count": len(anomalies),
    }
