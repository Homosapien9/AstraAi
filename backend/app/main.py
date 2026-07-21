"""
Astra AI - Main Application Entry Point

FastAPI application with modular route registration,
lazy singleton initialization, WebSocket streaming, and
background telemetry simulation.
"""

from __future__ import annotations

import asyncio
import time
import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from backend.config.settings import get_settings
from backend.config.logging import setup_logging, get_logger
from backend.schemas.spacecraft_ontology import SPACECRAFT_ONTOLOGY

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = get_logger("astra.app")

# ---------------------------------------------------------------------------
# Lazy Singletons (initialized at startup inside lifespan handler)
# ---------------------------------------------------------------------------
_telemetry_processor: Any = None
_anomaly_engine: Any = None
_llm_engine: Any = None
_mock_generator: Any = None
_alert_engine: Any = None
_health_scorer: Any = None
_predictive: Any = None
_spacecraft_manager: Any = None
_export_service: Any = None
_app_start_time: float = 0.0
_active_connections: Set[WebSocket] = set()
_settings = get_settings()


def get_telemetry_processor():
    if _telemetry_processor is None:
        raise RuntimeError("TelemetryProcessor not initialized")
    return _telemetry_processor


def get_anomaly_engine():
    if _anomaly_engine is None:
        raise RuntimeError("AnomalyDetectionEngine not initialized")
    return _anomaly_engine


def get_llm_engine():
    if _llm_engine is None:
        raise RuntimeError("LLMEngine not initialized")
    return _llm_engine


def get_mock_generator():
    if _mock_generator is None:
        raise RuntimeError("MockTelemetryGenerator not initialized")
    return _mock_generator


def get_alert_engine_instance():
    global _alert_engine
    if _alert_engine is None:
        from backend.services.alerting.alert_engine import get_alert_engine as _get_ae
        _alert_engine = _get_ae()
    return _alert_engine


def get_health_scorer():
    if _health_scorer is None:
        raise RuntimeError("HealthScorer not initialized")
    return _health_scorer


def get_predictive():
    if _predictive is None:
        raise RuntimeError("PredictiveAnalytics not initialized")
    return _predictive


def get_spacecraft_manager_instance():
    global _spacecraft_manager
    if _spacecraft_manager is None:
        from backend.services.multi_spacecraft import get_spacecraft_manager as _get_sm
        _spacecraft_manager = _get_sm(default_id=_settings.default_spacecraft_id)
    return _spacecraft_manager


def get_export_service():
    if _export_service is None:
        raise RuntimeError("ExportService not initialized")
    return _export_service


def get_settings_proxy():
    """Return the module-level settings (avoids circular import in route files)."""
    return _settings


def get_app_start_time() -> float:
    return _app_start_time


def get_active_connections():
    """Return the set of active WebSocket connections."""
    return _active_connections


# ---------------------------------------------------------------------------
# Dashboard data builder (inline helper)
# ---------------------------------------------------------------------------
def _build_dashboard(tp, ae, hs, pman, packets):
    """Build the dashboard summary dict from current services."""
    now = datetime.now(timezone.utc).isoformat()
    latest = packets[-1] if packets else {}
    raw = latest.get("parameters") if latest else {}

    astats = ae.get_stats() if hasattr(ae, "get_stats") else {}
    anomaly_count = astats.get("total_anomalies", 0) if isinstance(astats, dict) else 0
    health = hs.calculate_overall_health(packet=latest, anomaly_count=anomaly_count, phase=latest.get("mission_phase")) if raw else {"overall_score": 100.0}

    subsystems = sorted({v.subsystem.value for v in SPACECRAFT_ONTOLOGY.values()})
    sub_status = []
    for ss in subsystems:
        pnames = [k for k, v in SPACECRAFT_ONTOLOGY.items() if v.subsystem.value == ss]
        n = c = w = 0
        for p in pnames:
            val = raw.get(p)
            if val is not None:
                po = SPACECRAFT_ONTOLOGY[p]
                # Handle both scalar and dict-wrapped values
                if isinstance(val, dict):
                    v = float(val.get("value", 0))
                else:
                    v = float(val)
                if v <= po.critical_min or v >= po.critical_max:
                    c += 1
                elif v < po.min_value or v > po.max_value:
                    w += 1
                else:
                    n += 1
        sub_status.append({
            "name": ss, "total_params": len(pnames),
            "nominal": n, "warning": w, "critical": c,
            "health": round((n / max(len(pnames), 1)) * 100, 1),
        })

    ae_inst = get_alert_engine_instance()
    active = ae_inst.get_active_alerts() if hasattr(ae_inst, "get_active_alerts") else []

    return {
        "spacecraft_id": latest.get("spacecraft_id", "CHILD-01"),
        "mission_phase": latest.get("mission_phase", "cruise"),
        "timestamp": now,
        "health_score": round(health.get("overall_score", 100.0), 1),
        "total_parameters": len(SPACECRAFT_ONTOLOGY),
        "active_parameters": sum(1 for k in SPACECRAFT_ONTOLOGY if k in raw),
        "anomaly_count": anomaly_count,
        "active_alerts": len(active),
        "subsystem_status": sub_status,
        "uptime_seconds": round(time.time() - _app_start_time) if _app_start_time else 0,
    }


async def _ingest_one(tp, ae, hs, pman):
    """Generate, ingest, and anomaly-check one mock packet."""
    mg = get_mock_generator()
    packet = mg.generate_packet()
    await tp.ingest_packet(packet)
    params = packet.get("parameters", packet)
    await ae.analyze_packet(params)
    return packet


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def _lifespan(app: FastAPI):
    # pylint: disable=global-statement
    global _telemetry_processor, _anomaly_engine, _llm_engine
    global _mock_generator, _alert_engine, _health_scorer
    global _predictive, _spacecraft_manager, _export_service
    global _app_start_time

    _app_start_time = time.time()

    from backend.services.llm_service import AstraLLMEngine
    from backend.services.telemetry_processor import TelemetryProcessor
    from backend.services.anomaly_detector import AnomalyDetectionEngine
    from backend.utils.mock_telemetry import MockTelemetryGenerator
    from backend.services.health_scorer import HealthScorer
    from backend.services.predictive_analytics import PredictiveAnalytics
    from backend.services.export_service import ExportService

    raw_key = _settings.openai_api_key
    if raw_key and not isinstance(raw_key, str):
        raw_key = raw_key.get_secret_value() if hasattr(raw_key, 'get_secret_value') else str(raw_key)
    api_key = raw_key if raw_key else None
    _llm_engine = AstraLLMEngine(api_key=api_key)
    _telemetry_processor = TelemetryProcessor(llm_engine=_llm_engine)
    _anomaly_engine = AnomalyDetectionEngine()
    _mock_generator = MockTelemetryGenerator(seed=42)
    _health_scorer = HealthScorer(ontology=SPACECRAFT_ONTOLOGY)
    _predictive = PredictiveAnalytics()
    _export_service = ExportService(
        telemetry_processor=_telemetry_processor,
        anomaly_engine=_anomaly_engine,
        health_scorer=_health_scorer,
    )
    _alert_engine = get_alert_engine_instance()
    _spacecraft_manager = get_spacecraft_manager_instance()

    logger.info("Services initialised", extra={"uptime": _app_start_time})

    # Seed 50 packets
    tp = _telemetry_processor
    ae = _anomaly_engine
    hs = _health_scorer
    pman = _spacecraft_manager
    for _ in range(50):
        await _ingest_one(tp, ae, hs, pman)

    logger.info("Seeded 50 telemetry packets")

    # Background streaming task
    _count = [0]
    _anomaly_on = [False]

    async def _stream():
        while True:
            try:
                await asyncio.sleep(1.0)
                _count[0] += 1
                if _count[0] % 30 == 0 and not _anomaly_on[0]:
                    import random
                    from backend.schemas.spacecraft_ontology import FAILURE_MODES
                    keys = list(FAILURE_MODES)
                    if keys:
                        mg = get_mock_generator()
                        mg.start_anomaly(random.choice(keys))
                        _anomaly_on[0] = True

                pkt = await _ingest_one(
                    get_telemetry_processor(),
                    get_anomaly_engine(),
                    get_health_scorer(),
                    get_spacecraft_manager_instance(),
                )

                if _anomaly_on[0] and _count[0] % 10 == 0:
                    get_mock_generator().stop_anomaly()
                    _anomaly_on[0] = False

                dead = []
                for ws in _active_connections:
                    try:
                        await ws.send_json(pkt)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    _active_connections.discard(ws)

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("stream error")
                await asyncio.sleep(1)

    task = asyncio.create_task(_stream())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    _active_connections.clear()
    logger.info("Shutdown complete")


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------
def create_app() -> FastAPI:
    app = FastAPI(
        title="Astra AI – Spacecraft Telemetry Analysis",
        version="2.0.0",
        lifespan=_lifespan,
        docs_url="/docs" if _settings.enable_docs else None,
        redoc_url="/redoc" if _settings.enable_docs else None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Register route modules ────────────────────────────────────────
    from backend.routes import (
        health,
        telemetry_routes,
        anomaly_routes,
        analysis_routes,
        scenario_routes,
        alerting_routes,
        export_routes,
        spacecraft_routes,
        predictive_routes,
    )

    app.include_router(health.router)
    app.include_router(telemetry_routes.router)
    app.include_router(anomaly_routes.router)
    app.include_router(analysis_routes.router)
    app.include_router(scenario_routes.router)
    app.include_router(alerting_routes.router)
    app.include_router(export_routes.router)
    app.include_router(spacecraft_routes.router)
    app.include_router(predictive_routes.router)

    # ── Inline endpoints ──────────────────────────────────────────────
    @app.get("/")
    async def _root():
        return RedirectResponse(url="/health")

    @app.get("/health")
    async def _health():
        from backend.services.alerting.alert_engine import get_alert_engine as _gae
        ae_inst = _gae()
        return {
            "status": "healthy",
            "version": "2.0.0",
            "uptime_seconds": round(time.time() - _app_start_time) if _app_start_time else 0,
            "active_alerts": len(ae_inst.get_active_alerts()),
            "telemetry_buffer": len(_telemetry_processor.recent_packets) if _telemetry_processor else 0,
            "websocket_connections": len(_active_connections),
            "services": {
                "telemetry_processor": _telemetry_processor is not None,
                "anomaly_engine": _anomaly_engine is not None,
                "llm_engine": _llm_engine is not None,
                "mock_generator": _mock_generator is not None,
                "alert_engine": _alert_engine is not None,
                "health_scorer": _health_scorer is not None,
                "predictive": _predictive is not None,
                "spacecraft_manager": _spacecraft_manager is not None,
                "export_service": _export_service is not None,
            },
            "all_initialized": all([
                _telemetry_processor, _anomaly_engine, _llm_engine,
                _mock_generator, _alert_engine, _health_scorer,
                _predictive, _spacecraft_manager, _export_service,
            ]),
        }

    @app.get("/api/config")
    async def _config():
        return _settings.model_dump()

    @app.get("/api/dashboard")
    async def _dashboard():
        tp = get_telemetry_processor()
        ae = get_anomaly_engine()
        hs = get_health_scorer()
        pman = get_spacecraft_manager_instance()
        pkts = list(tp.recent_packets) if tp.recent_packets else []
        return _build_dashboard(tp, ae, hs, pman, pkts)

    @app.websocket("/ws")
    async def _ws(ws: WebSocket):
        await ws.accept()
        _active_connections.add(ws)
        try:
            while True:
                d = await ws.receive_text()
                if d == "ping":
                    await ws.send_text("pong")
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("ws error")
        finally:
            _active_connections.discard(ws)

    return app


# ── Module-level app instance ──────────────────────────────────────────
app = create_app()
