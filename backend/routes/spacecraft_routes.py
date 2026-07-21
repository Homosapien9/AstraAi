"""Multi-spacecraft management routes for Astra AI."""

from typing import List, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.app import main as _main
from backend.services.multi_spacecraft import SpacecraftStatus, OperatorActionType
from backend.config.logging import get_logger

logger = get_logger("routes.spacecraft")
router = APIRouter(prefix="/api/spacecraft", tags=["Spacecraft"])


class CreateSpacecraftRequest(BaseModel):
    id: str
    name: Optional[str] = None


class UpdateStatusRequest(BaseModel):
    status: SpacecraftStatus


class UpdatePhaseRequest(BaseModel):
    phase: str


class AddNoteRequest(BaseModel):
    action_type: OperatorActionType = OperatorActionType.NOTE
    message: str
    operator: str = "operator"


class CompareRequest(BaseModel):
    spacecraft_ids: List[str]


# ---------------------------------------------------------------------------
# CRUD endpoints
# ---------------------------------------------------------------------------


@router.get("/")
async def list_spacecraft():
    """List all spacecraft with summary statistics."""
    mgr = _main.get_spacecraft_manager_instance()
    return mgr.get_summary()


@router.post("/")
async def create_spacecraft(req: CreateSpacecraftRequest):
    """Register a new spacecraft."""
    mgr = _main.get_spacecraft_manager_instance()
    sc = mgr.get_or_create(spacecraft_id=req.id.upper(), name=req.name)
    return sc.to_dict()


@router.get("/{spacecraft_id}")
async def get_spacecraft(spacecraft_id: str):
    """Get details for a specific spacecraft."""
    mgr = _main.get_spacecraft_manager_instance()
    sc = mgr.get(spacecraft_id.upper())
    if not sc:
        raise HTTPException(status_code=404, detail=f"Spacecraft '{spacecraft_id}' not found")
    return sc.to_dict()


@router.delete("/{spacecraft_id}")
async def delete_spacecraft(spacecraft_id: str):
    """Remove a spacecraft from management."""
    mgr = _main.get_spacecraft_manager_instance()
    if mgr.remove(spacecraft_id.upper()):
        return {"status": "deleted", "spacecraft_id": spacecraft_id.upper()}
    raise HTTPException(status_code=404, detail=f"Spacecraft '{spacecraft_id}' not found")


# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------


@router.post("/{spacecraft_id}/activate")
async def activate_spacecraft(spacecraft_id: str):
    """Set a spacecraft as the active/default spacecraft."""
    mgr = _main.get_spacecraft_manager_instance()
    sc = mgr.set_active(spacecraft_id.upper())
    if not sc:
        raise HTTPException(status_code=404, detail=f"Spacecraft '{spacecraft_id}' not found")
    return sc.to_dict()


@router.post("/{spacecraft_id}/status")
async def update_spacecraft_status(spacecraft_id: str, req: UpdateStatusRequest):
    """Update spacecraft operational status."""
    mgr = _main.get_spacecraft_manager_instance()
    sc = mgr.update_status(spacecraft_id.upper(), req.status)
    if not sc:
        raise HTTPException(status_code=404, detail=f"Spacecraft '{spacecraft_id}' not found")
    return sc.to_dict()


@router.post("/{spacecraft_id}/phase")
async def update_spacecraft_phase(spacecraft_id: str, req: UpdatePhaseRequest):
    """Update spacecraft mission phase."""
    mgr = _main.get_spacecraft_manager_instance()
    sc = mgr.update_phase(spacecraft_id.upper(), req.phase)
    if not sc:
        raise HTTPException(status_code=404, detail=f"Spacecraft '{spacecraft_id}' not found")
    return sc.to_dict()


# ---------------------------------------------------------------------------
# Operator notes
# ---------------------------------------------------------------------------


@router.get("/{spacecraft_id}/notes")
async def get_operator_notes(spacecraft_id: str):
    """Get operator notes for a spacecraft."""
    mgr = _main.get_spacecraft_manager_instance()
    sc = mgr.get(spacecraft_id.upper())
    if not sc:
        raise HTTPException(status_code=404, detail=f"Spacecraft '{spacecraft_id}' not found")
    return {
        "spacecraft_id": spacecraft_id.upper(),
        "notes": [
            {
                "id": n.id,
                "action_type": n.action_type.value,
                "message": n.message,
                "operator": n.operator,
                "timestamp": n.timestamp,
            }
            for n in sc.operator_notes
        ],
        "count": len(sc.operator_notes),
    }


@router.post("/{spacecraft_id}/notes")
async def add_operator_note(spacecraft_id: str, req: AddNoteRequest):
    """Add an operator note to a spacecraft."""
    mgr = _main.get_spacecraft_manager_instance()
    note = mgr.add_operator_note(
        spacecraft_id=spacecraft_id.upper(),
        action_type=req.action_type,
        message=req.message,
        operator=req.operator,
    )
    if not note:
        raise HTTPException(status_code=404, detail=f"Spacecraft '{spacecraft_id}' not found")
    return {
        "id": note.id,
        "action_type": note.action_type.value,
        "message": note.message,
        "operator": note.operator,
        "timestamp": note.timestamp,
    }


# ---------------------------------------------------------------------------
# Comparison & Health
# ---------------------------------------------------------------------------


@router.post("/compare")
async def compare_spacecraft(req: CompareRequest):
    """Compare multiple spacecraft side by side."""
    mgr = _main.get_spacecraft_manager_instance()
    comparison = mgr.compare_spacecraft([sid.upper() for sid in req.spacecraft_ids])
    return comparison


@router.get("/{spacecraft_id}/health")
async def get_spacecraft_health(spacecraft_id: str):
    """Get health assessment for a spacecraft."""
    mgr = _main.get_spacecraft_manager_instance()
    sc = mgr.get(spacecraft_id.upper())
    if not sc:
        raise HTTPException(status_code=404, detail=f"Spacecraft '{spacecraft_id}' not found")

    tp = _main.get_telemetry_processor()
    hs = _main.get_health_scorer()

    if not tp.recent_packets:
        return {
            "spacecraft_id": spacecraft_id.upper(),
            "message": "No telemetry data available for health assessment",
        }

    latest = list(tp.recent_packets)[-1]
    ae_stats = _main.get_anomaly_engine().get_stats()
    anomaly_count = ae_stats.get("total_anomalies", 0)

    health = hs.calculate_overall_health(
        packet=latest,
        anomaly_count=anomaly_count,
        phase=sc.mission_phase,
    )

    trend = hs.calculate_health_trend()

    return {
        "spacecraft_id": spacecraft_id.upper(),
        "mission_phase": sc.mission_phase,
        "health": health,
        "trend": trend,
    }
