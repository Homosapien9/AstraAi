"""Scenario injection routes for testing and simulation."""

from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.schemas.spacecraft_ontology import FAILURE_MODES
from backend.app import main as _main
from backend.config.logging import get_logger

logger = get_logger("routes.scenario")
router = APIRouter(prefix="/api/scenario", tags=["Scenarios"])


class AnomalyInjectRequest(BaseModel):
    anomaly_type: str


# ---------------------------------------------------------------------------
# Scenario endpoints
# ---------------------------------------------------------------------------


@router.get("/types")
async def get_anomaly_types():
    """Return available anomaly/failure types that can be injected."""
    return {
        "anomaly_types": list(FAILURE_MODES.keys()),
        "count": len(FAILURE_MODES),
    }


@router.post("/anomaly")
async def inject_anomaly(req: AnomalyInjectRequest):
    """Inject an anomaly into the telemetry stream."""
    valid_types = list(FAILURE_MODES.keys())
    if req.anomaly_type not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown anomaly type '{req.anomaly_type}'. Valid types: {valid_types}",
        )

    mg = _main.get_mock_generator()
    mg.start_anomaly(req.anomaly_type)

    logger.info("Anomaly injected", extra={"type": req.anomaly_type})
    return {
        "status": "injected",
        "anomaly_type": req.anomaly_type,
        "message": f"Anomaly '{req.anomaly_type}' injected into telemetry stream",
    }


@router.post("/reset")
async def reset_scenario():
    """Reset the telemetry generator to healthy state."""
    mg = _main.get_mock_generator()
    mg.stop_anomaly()

    healthy = mg.get_healthy_packet()
    tp = _main.get_telemetry_processor()
    await tp.ingest_packet(healthy)

    logger.info("Scenario reset to healthy state")
    return {
        "status": "reset",
        "message": "Telemetry generator reset to healthy state",
    }
