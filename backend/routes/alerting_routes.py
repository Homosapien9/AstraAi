"""Alert management routes for Astra AI."""

from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.config.logging import get_logger

logger = get_logger("backend.routes.alerting")

router = APIRouter(prefix="/api/alerts", tags=["Alerting"])


class AcknowledgeRequest(BaseModel):
    alert_id: str
    operator: str
    note: Optional[str] = None


class WebhookConfig(BaseModel):
    url: str


# ── Alert Routes ─────────────────────────────────────────────────────
@router.get("/")
async def get_active_alerts():
    """Get all currently active (open or acknowledged) alerts."""
    from backend.app.main import get_alert_engine_instance

    alert_engine = get_alert_engine_instance()
    alerts = alert_engine.get_active_alerts()
    return {
        "alerts": [a._asdict() for a in alerts],
        "count": len(alerts),
    }


@router.get("/history")
async def get_alert_history(limit: int = 100):
    """Get historical alerts (all statuses)."""
    from backend.app.main import get_alert_engine_instance

    alert_engine = get_alert_engine_instance()
    alerts = alert_engine.get_alert_history(limit=min(limit, 500))
    return {
        "alerts": [a._asdict() for a in alerts],
        "count": len(alerts),
    }


@router.post("/acknowledge")
async def acknowledge_alert(request: AcknowledgeRequest):
    """Acknowledge an alert by ID."""
    from backend.app.main import get_alert_engine_instance

    alert_engine = get_alert_engine_instance()
    success = alert_engine.acknowledge(request.alert_id, request.operator, request.note)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Alert '{request.alert_id}' not found or not in OPEN status",
        )
    return {"status": "acknowledged", "alert_id": request.alert_id}


@router.post("/resolve/{alert_id}")
async def resolve_alert(alert_id: str, operator: str = "system"):
    """Resolve an alert by ID."""
    from backend.app.main import get_alert_engine_instance

    alert_engine = get_alert_engine_instance()
    success = alert_engine.resolve(alert_id, operator)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Alert '{alert_id}' not found or already resolved",
        )
    return {"status": "resolved", "alert_id": alert_id}


@router.post("/dismiss/{alert_id}")
async def dismiss_alert(alert_id: str, operator: str = "system"):
    """Dismiss an alert by ID."""
    from backend.app.main import get_alert_engine_instance

    alert_engine = get_alert_engine_instance()
    success = alert_engine.dismiss(alert_id, operator)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Alert '{alert_id}' not found or already dismissed",
        )
    return {"status": "dismissed", "alert_id": alert_id}


@router.get("/stats")
async def get_alert_stats():
    """Get alert engine statistics."""
    from backend.app.main import get_alert_engine_instance

    alert_engine = get_alert_engine_instance()
    stats = alert_engine.get_stats()
    return stats


@router.post("/webhook")
async def configure_webhook(config: WebhookConfig):
    """Configure or update the alert webhook URL."""
    from backend.app.main import get_alert_engine_instance

    alert_engine = get_alert_engine_instance()
    alert_engine.register_callback(config.url)
    logger.info("Alert webhook configured", extra={"url": config.url})
    return {"status": "configured", "webhook_url": config.url}
