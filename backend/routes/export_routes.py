"""Export routes for downloading telemetry data in CSV/JSON format."""

from typing import Optional
from fastapi import APIRouter, Query, HTTPException
from fastapi.responses import StreamingResponse, PlainTextResponse

from backend.app import main as _main
from backend.services.export_service import ExportFormat, ExportDataType
from backend.config.logging import get_logger

logger = get_logger("routes.export")
router = APIRouter(prefix="/api/export", tags=["Export"])


@router.get("/telemetry")
async def export_telemetry(
    format: str = Query(default="json", alias="format", description="Export format: 'json' or 'csv'"),
    param_name: Optional[str] = Query(default=None, description="Filter by parameter name"),
    limit: int = Query(default=100, ge=1, le=1000, description="Number of packets to export"),
):
    """Export telemetry data as CSV or JSON."""
    fmt = ExportFormat.CSV if format.lower() == "csv" else ExportFormat.JSON
    export_svc = _main.get_export_service()

    content = export_svc.export_telemetry(
        fmt=fmt,
        param_name=param_name,
        limit=limit,
    )

    filename = export_svc.get_filename(ExportDataType.TELEMETRY, fmt)

    if fmt == ExportFormat.CSV:
        return PlainTextResponse(
            content=content,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    from fastapi.responses import JSONResponse
    import json as json_lib
    return JSONResponse(
        content=json_lib.loads(content),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/anomalies")
async def export_anomalies(
    format: str = Query(default="json", alias="format", description="Export format: 'json' or 'csv'"),
    severity: Optional[str] = Query(default=None, description="Filter by severity level"),
    limit: int = Query(default=100, ge=1, le=1000, description="Number of anomaly records"),
):
    """Export anomaly detection data as CSV or JSON."""
    fmt = ExportFormat.CSV if format.lower() == "csv" else ExportFormat.JSON
    export_svc = _main.get_export_service()

    content = export_svc.export_anomalies(
        fmt=fmt,
        severity=severity,
        limit=limit,
    )

    filename = export_svc.get_filename(ExportDataType.ANOMALIES, fmt)

    if fmt == ExportFormat.CSV:
        return PlainTextResponse(
            content=content,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    import json as json_lib
    from fastapi.responses import JSONResponse
    return JSONResponse(
        content=json_lib.loads(content),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/health-report")
async def export_health_report(
    format: str = Query(default="json", alias="format", description="Export format: 'json' or 'csv'"),
):
    """Export spacecraft health report as CSV or JSON."""
    fmt = ExportFormat.CSV if format.lower() == "csv" else ExportFormat.JSON
    export_svc = _main.get_export_service()

    content = export_svc.export_health_report(fmt=fmt)
    filename = export_svc.get_filename(ExportDataType.HEALTH_REPORT, fmt)

    if fmt == ExportFormat.CSV:
        return PlainTextResponse(
            content=content,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    import json as json_lib
    from fastapi.responses import JSONResponse
    return JSONResponse(
        content=json_lib.loads(content),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
