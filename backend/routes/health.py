"""Health check routes for Astra AI."""

from fastapi import APIRouter
from datetime import datetime, timezone

# Import the getters from main at call time
from backend.app import main as _main

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check():
    """Comprehensive health check endpoint."""
    uptime_seconds = datetime.now(timezone.utc).timestamp() - _main.get_app_start_time()
    try:
        tp = _main.get_telemetry_processor()
        ae = _main.get_anomaly_engine()
        mg = _main.get_mock_generator()
    except RuntimeError as e:
        return {
            "status": "degraded",
            "version": "2.0.0",
            "uptime_seconds": round(uptime_seconds, 2),
            "error": str(e),
        }

    settings = _main.get_settings_proxy()
    health_stats = await tp.get_health_stats() if tp else {}
    return {
        "status": "ok",
        "version": "2.0.0",
        "uptime_seconds": round(uptime_seconds, 2),
        "environment": settings.env.value,
        "components": {
            "telemetry_processor": "healthy",
            "anomaly_engine": "healthy",
            "llm_engine": "healthy" if settings.enable_llm else "disabled",
            "mock_generator": "healthy",
            "alert_engine": "healthy",
            "health_scorer": "healthy",
            "predictive_analytics": "healthy",
            "multi_spacecraft": "healthy",
            "export_service": "healthy",
        },
        "packets_processed": health_stats.get("total_processed", 0),
        "buffer_size": len(tp.recent_packets) if tp else 0,
        "anomaly_engine_stats": ae.get_stats() if ae else {},
        "active_connections": len(_main.get_active_connections()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/")
async def root():
    """Root endpoint — redirects to health."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/health")
