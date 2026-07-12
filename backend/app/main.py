"""
Astra AI - Spacecraft Telemetry LLM
FastAPI Application Entry Point
"""

import os
import json
import asyncio
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

# Load .env file from backend directory
env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
load_dotenv(env_path, override=False)

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.schemas.spacecraft_ontology import SPACECRAFT_ONTOLOGY, FAILURE_MODES, Subsystem
from backend.services.llm_service import AstraLLMEngine, get_llm_engine
from backend.services.telemetry_processor import TelemetryProcessor
from backend.services.telemetry_query import TelemetryQueryService
from backend.services.anomaly_detector import (
    AnomalyDetectionEngine,
    StatisticalAnomalyDetector,
    IsolationForestDetector,
    FailureModeAnalyzer,
    AnomalyCorrelationEngine,
)
from backend.utils.mock_telemetry import MockTelemetryGenerator
from backend.models.database import init_db, get_db, async_session


# Global instances
llm_engine: Optional[AstraLLMEngine] = None
telemetry_processor: Optional[TelemetryProcessor] = None
anomaly_engine: Optional[AnomalyDetectionEngine] = None
mock_generator: Optional[MockTelemetryGenerator] = None
start_time: datetime = datetime.utcnow()

# WebSocket connections
active_connections: List[WebSocket] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - startup and shutdown."""
    global llm_engine, telemetry_processor, anomaly_engine, mock_generator

    print("🚀 Astra AI - Spacecraft Telemetry LLM starting up...")

    # Initialize LLM engine
    try:
        llm_engine = get_llm_engine()
        print("✓ LLM Engine initialized")
    except Exception as e:
        print(f"⚠ LLM Engine initialization skipped: {e}")
        llm_engine = None

    # Initialize telemetry processor
    telemetry_processor = TelemetryProcessor(llm_engine) if llm_engine else TelemetryProcessor(None)

    # Initialize anomaly detection engine
    anomaly_engine = AnomalyDetectionEngine()
    print("✓ Anomaly Detection Engine initialized")

    # Initialize mock data generator
    mock_generator = MockTelemetryGenerator()
    print("✓ Mock Telemetry Generator initialized")

    # Start background telemetry stream
    asyncio.create_task(_background_telemetry_stream())

    print("✓ Astra AI ready")
    yield

    print("🛑 Astra AI shutting down...")


app = FastAPI(
    title="Astra AI - Spacecraft Telemetry LLM",
    description="Autonomous spacecraft operational assistant that understands, explains, and reasons over telemetry",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _broadcast_to_websockets(data: Dict[str, Any]):
    """Broadcast data to all connected WebSocket clients."""
    dead_connections = []
    for connection in active_connections:
        try:
            await connection.send_json(data)
        except Exception:
            dead_connections.append(connection)

    for conn in dead_connections:
        active_connections.remove(conn)


async def _background_telemetry_stream():
    """Generate mock telemetry in the background and broadcast."""
    global mock_generator, telemetry_processor

    if not mock_generator:
        return

    while True:
        try:
            # Generate normal packet
            packet = mock_generator.generate_packet()

            # Process through telemetry processor
            if telemetry_processor:
                proc_result = await telemetry_processor.ingest_packet(packet)

            # Run anomaly detection
            anomaly_result = None
            if anomaly_engine:
                anomaly_result = await anomaly_engine.analyze_packet(packet)

            # Run LLM analysis periodically
            llm_result = None
            if llm_engine and telemetry_processor and telemetry_processor.processed_count % 10 == 0:
                history = list(telemetry_processor.recent_packets)
                llm_result = await llm_engine.analyze_telemetry(
                    packet,
                    historical_packets=history[-20:] if len(history) > 20 else None,
                    mission_context=packet.get("mission_phase"),
                )

            # Broadcast to WebSocket clients
            broadcast_data = {
                "type": "telemetry",
                "telemetry": packet,
                "anomaly": anomaly_result,
                "llm_analysis": llm_result,
            }
            await _broadcast_to_websockets(broadcast_data)

            await asyncio.sleep(1)  # 1 Hz stream

        except Exception as e:
            print(f"Background stream error: {e}")
            await asyncio.sleep(5)


# ============================================================
# HEALTH
# ============================================================
@app.get("/health")
async def health():
    """Health check endpoint."""
    uptime = (datetime.utcnow() - start_time).total_seconds()
    return {
        "status": "operational",
        "system": "Astra AI",
        "version": "1.0.0",
        "uptime_seconds": uptime,
        "llm_engine": llm_engine is not None,
        "anomaly_engine": anomaly_engine is not None,
        "websocket_connections": len(active_connections),
    }


# ============================================================
# TELEMETRY ANALYSIS ENDPOINTS
# ============================================================
@app.post("/api/analyze")
async def analyze_telemetry(packet: Dict[str, Any]):
    """Analyze a telemetry packet using LLM reasoning."""
    if not llm_engine:
        raise HTTPException(status_code=503, detail="LLM engine not available")

    try:
        analysis = await llm_engine.analyze_telemetry(packet)
        return analysis
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/parameter/{param_name}/explain")
async def explain_parameter(param_name: str, value: float = Query(...)):
    """Get natural language explanation of a telemetry parameter."""
    if param_name not in SPACECRAFT_ONTOLOGY:
        raise HTTPException(status_code=404, detail=f"Unknown parameter: {param_name}")

    param = SPACECRAFT_ONTOLOGY[param_name]

    if llm_engine:
        explanation = await llm_engine.explain_parameter(param_name, value, param.unit)
    else:
        explanation = {
            "explanation": f"{param_name} measures {param.description}. Current value: {value} {param.unit}.",
            "context": f"Range: {param.min_value}-{param.max_value} {param.unit}",
            "status_assessment": "NOMINAL" if param.min_value <= value <= param.max_value else "WARNING",
            "confidence": 0.5,
        }

    return {
        "parameter": param_name,
        "value": value,
        "unit": param.unit,
        "subsystem": param.subsystem.value,
        "description": param.description,
        "range": {"min": param.min_value, "max": param.max_value},
        "critical_range": {"min": param.critical_min, "max": param.critical_max},
        "llm_explanation": explanation,
    }


@app.get("/api/mission-brief")
async def mission_brief():
    """Generate an executive mission health brief."""
    if not llm_engine or not telemetry_processor:
        raise HTTPException(status_code=503, detail="Analysis engines not available")

    history = list(telemetry_processor.recent_packets)
    recent_anomalies = anomaly_engine.correlation_engine.anomaly_history[-20:] if anomaly_engine else []
    phase = history[-1].get("mission_phase", "UNKNOWN") if history else "UNKNOWN"

    brief = await llm_engine.generate_mission_brief(history, phase, recent_anomalies)
    return brief


# ============================================================
# ANOMALY DETECTION ENDPOINTS
# ============================================================
@app.post("/api/anomalies/detect")
async def detect_anomalies(packet: Dict[str, Any]):
    """Run full anomaly detection pipeline on a telemetry packet."""
    if not anomaly_engine:
        raise HTTPException(status_code=503, detail="Anomaly engine not available")

    result = await anomaly_engine.analyze_packet(packet)
    return result


@app.get("/api/anomalies/history")
async def get_anomaly_history(limit: int = Query(50, ge=1, le=500)):
    """Get recent anomaly detection history."""
    if not anomaly_engine:
        return {"recent_anomalies": [], "total_recorded": 0}

    history = anomaly_engine.correlation_engine.anomaly_history[-limit:]
    return {
        "recent_anomalies": history,
        "total_recorded": len(anomaly_engine.correlation_engine.anomaly_history),
    }


@app.get("/api/anomalies/correlations")
async def get_correlations(window_seconds: int = Query(300, ge=10, le=3600)):
    """Get correlated anomalies across subsystems."""
    if not anomaly_engine:
        return {"correlations": [], "count": 0}

    correlations = anomaly_engine.correlation_engine.find_correlated_anomalies(window_seconds)
    return {"correlations": correlations, "count": len(correlations)}


@app.get("/api/anomalies/stats")
async def get_anomaly_stats():
    """Get anomaly detection engine statistics."""
    if not anomaly_engine:
        return {"total_detections": 0}

    return anomaly_engine.get_stats()


# ============================================================
# FAILURE MODE ENDPOINTS
# ============================================================
@app.get("/api/failure-modes")
async def list_failure_modes():
    """List all known failure modes."""
    return {
        "failure_modes": [
            {
                "id": fm.id,
                "name": fm.name,
                "subsystem": fm.subsystem.value,
                "severity": fm.severity,
                "symptoms": fm.symptoms[:3],
                "cause": fm.typical_cause[:200],
            }
            for fm in FAILURE_MODES.values()
        ],
        "total": len(FAILURE_MODES),
    }


@app.get("/api/failure-modes/{fm_id}")
async def get_failure_mode(fm_id: str):
    """Get detailed information about a specific failure mode."""
    if fm_id not in FAILURE_MODES:
        raise HTTPException(status_code=404, detail=f"Unknown failure mode: {fm_id}")

    fm = FAILURE_MODES[fm_id]

    # Get related failure modes
    related = []
    for rel_id in fm.related_failures:
        if rel_id in FAILURE_MODES:
            related.append({
                "id": rel_id,
                "name": FAILURE_MODES[rel_id].name,
                "severity": FAILURE_MODES[rel_id].severity,
            })

    return {
        "id": fm.id,
        "name": fm.name,
        "subsystem": fm.subsystem.value,
        "severity": fm.severity,
        "symptoms": fm.symptoms,
        "cause": fm.typical_cause,
        "mitigation_steps": fm.mitigation_steps,
        "related_failures": related,
    }


# ============================================================
# TELEMETRY DATA ENDPOINTS
# ============================================================
@app.get("/api/telemetry/latest")
async def get_latest_telemetry(spacecraft_id: str = Query("CHANDRAYAAN-3")):
    """Get the latest telemetry snapshot."""
    if not telemetry_processor:
        raise HTTPException(status_code=503, detail="Telemetry processor not available")

    packets = list(telemetry_processor.recent_packets)
    if not packets:
        return {"spacecraft_id": spacecraft_id, "timestamp": None, "parameters": {}}

    latest = packets[-1]
    return {
        "spacecraft_id": latest.get("spacecraft_id"),
        "timestamp": latest.get("timestamp"),
        "mission_phase": latest.get("mission_phase"),
        "parameters": latest.get("parameters", {}),
        "parameter_count": len(latest.get("parameters", {})),
    }


@app.get("/api/telemetry/trend/{param_name}")
async def get_parameter_trend(
    param_name: str,
    lookback: int = Query(60, ge=10, le=500),
):
    """Get recent trend data for a specific parameter."""
    if not telemetry_processor:
        raise HTTPException(status_code=503, detail="Telemetry processor not available")

    if param_name not in SPACECRAFT_ONTOLOGY:
        raise HTTPException(status_code=404, detail=f"Unknown parameter: {param_name}")

    trend = await telemetry_processor.get_parameter_trend(param_name, lookback)
    return trend


@app.get("/api/telemetry/history/{param_name}")
async def get_parameter_history(
    param_name: str,
    count: int = Query(100, ge=10, le=500),
):
    """Get raw parameter value history."""
    if not telemetry_processor:
        raise HTTPException(status_code=503, detail="Telemetry processor not available")

    if param_name not in SPACECRAFT_ONTOLOGY:
        raise HTTPException(status_code=404, detail=f"Unknown parameter: {param_name}")

    # Extract from recent packets
    packets = list(telemetry_processor.recent_packets)
    values = []
    for packet in packets[-count:]:
        if param_name in packet.get("parameters", {}):
            values.append({
                "timestamp": packet["timestamp"],
                "value": packet["parameters"][param_name]["value"],
                "status": packet["parameters"][param_name].get("status", "NOMINAL"),
            })

    return {
        "parameter": param_name,
        "unit": SPACECRAFT_ONTOLOGY[param_name].unit,
        "count": len(values),
        "data": values,
    }


# ============================================================
# ONTOLOGY ENDPOINTS
# ============================================================
@app.get("/api/ontology")
async def get_ontology():
    """Get the complete spacecraft parameter ontology."""
    return {
        "parameters": [
            {
                "name": p.name,
                "subsystem": p.subsystem.value,
                "unit": p.unit,
                "range": {"min": p.min_value, "max": p.max_value},
                "critical_range": {"min": p.critical_min, "max": p.critical_max},
                "description": p.description,
            }
            for p in SPACECRAFT_ONTOLOGY.values()
        ],
        "total": len(SPACECRAFT_ONTOLOGY),
        "subsystems": [s.value for s in Subsystem],
    }


@app.get("/api/ontology/{param_name}")
async def get_parameter_ontology(param_name: str):
    """Get ontology definition for a specific parameter."""
    if param_name not in SPACECRAFT_ONTOLOGY:
        raise HTTPException(status_code=404, detail=f"Unknown parameter: {param_name}")

    p = SPACECRAFT_ONTOLOGY[param_name]
    return {
        "name": p.name,
        "subsystem": p.subsystem.value,
        "unit": p.unit,
        "range": {"min": p.min_value, "max": p.max_value},
        "critical_range": {"min": p.critical_min, "max": p.critical_max},
        "sample_rate_hz": p.sample_rate,
        "description": p.description,
        "nominal_value": p.nominal_value,
    }


# ============================================================
# MOCK DATA GENERATION ENDPOINTS
# ============================================================
@app.post("/api/scenario/anomaly")
async def inject_anomaly(anomaly_type: str = Query(...)):
    """Inject an anomaly scenario into the telemetry stream."""
    if not mock_generator or not telemetry_processor:
        raise HTTPException(status_code=503, detail="Generators not available")

    valid_types = ["thermal_runaway", "power_loss", "comm_loss",
                   "propellant_leak", "sensor_drift", "battery_degradation"]
    if anomaly_type not in valid_types:
        raise HTTPException(status_code=400, detail=f"Invalid anomaly type. Valid: {valid_types}")

    mock_generator.start_anomaly(anomaly_type)

    # Generate a few anomalous packets
    packets = []
    for _ in range(5):
        packet = mock_generator.generate_packet()
        await telemetry_processor.ingest_packet(packet)
        packets.append(packet)

    mock_generator.stop_anomaly()

    return {
        "message": f"Anomaly '{anomaly_type}' injected",
        "packets_generated": len(packets),
        "sample_packet": packets[0] if packets else None,
    }


@app.post("/api/scenario/reset")
async def reset_scenario():
    """Reset mock generator to normal state."""
    if mock_generator:
        mock_generator.stop_anomaly()
        mock_generator = MockTelemetryGenerator()
    return {"message": "Scenario reset to normal operations"}


# ============================================================
# WEBSOCKET ENDPOINT
# ============================================================
@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    """WebSocket endpoint for real-time telemetry streaming."""
    await websocket.accept()
    active_connections.append(websocket)

    try:
        # Send initial connection confirmation
        await websocket.send_json({
            "type": "connection",
            "status": "connected",
            "message": "Connected to Astra AI telemetry stream",
        })

        # Keep connection alive, handle incoming messages
        while True:
            try:
                data = await websocket.receive_text()
                # Handle incoming commands
                try:
                    command = json.loads(data)
                    if command.get("action") == "ping":
                        await websocket.send_json({"type": "pong"})
                    elif command.get("action") == "inject_anomaly":
                        anomaly_type = command.get("anomaly_type", "thermal_runaway")
                        if mock_generator:
                            mock_generator.start_anomaly(anomaly_type)
                            await websocket.send_json({
                                "type": "command_ack",
                                "action": f"Anomaly '{anomaly_type}' started",
                            })
                    elif command.get("action") == "stop_anomaly":
                        if mock_generator:
                            mock_generator.stop_anomaly()
                            await websocket.send_json({
                                "type": "command_ack",
                                "action": "Anomaly stopped",
                            })
                except json.JSONDecodeError:
                    pass

            except WebSocketDisconnect:
                break
            except Exception:
                break

    finally:
        if websocket in active_connections:
            active_connections.remove(websocket)


# ============================================================
# PROCESSING STATS ENDPOINT
# ============================================================
@app.get("/api/stats")
async def get_stats():
    """Get system statistics and processing metrics."""
    stats = {
        "uptime_seconds": (datetime.utcnow() - start_time).total_seconds(),
        "websocket_connections": len(active_connections),
    }

    if telemetry_processor:
        proc_stats = await telemetry_processor.get_health_stats()
        stats["telemetry"] = proc_stats

    if anomaly_engine:
        stats["anomaly_detection"] = anomaly_engine.get_stats()

    return stats


# ============================================================
# CHAT ENDPOINT (Natural Language Interface)
# ============================================================
@app.post("/api/chat")
async def chat_endpoint(message: Dict[str, Any]):
    """
    Natural language chat endpoint for querying spacecraft state.
    Uses LLM to interpret questions and respond with telemetry insights.
    """
    if not llm_engine or not telemetry_processor:
        raise HTTPException(status_code=503, detail="LLM engine not available")

    user_message = message.get("message", "")
    if not user_message:
        raise HTTPException(status_code=400, detail="Message required")

    # Get current telemetry context
    packets = list(telemetry_processor.recent_packets)
    latest = packets[-1] if packets else {}

    # Get anomaly context
    anomaly_history = []
    if anomaly_engine:
        anomaly_history = anomaly_engine.correlation_engine.anomaly_history[-5:]

    # Build context for LLM
    context = f"""
Current Telemetry: {json.dumps(latest.get('parameters', {}), default=str)[:1000]}
Recent Anomalies: {json.dumps(anomaly_history, default=str)[:500]}

User Question: {user_message}

Answer the user's question about spacecraft telemetry clearly and concisely.
"""

    try:
        response = await llm_engine.client.chat.completions.create(
            model=llm_engine.model,
            max_tokens=512,
            temperature=0.3,
            messages=[
                {
                    "role": "system",
                    "content": "You are Astra AI, a spacecraft telemetry assistant for ISRO. "
                               "Answer questions about spacecraft state, telemetry, and anomalies. "
                               "Be concise and technically accurate. Use natural language.",
                },
                {"role": "user", "content": context},
            ],
        )

        response_text = response.choices[0].message.content
        return {"response": response_text, "model": llm_engine.model}

    except Exception as e:
        return {"response": f"I encountered an error processing your request: {str(e)}", "error": True}


# ============================================================
# ROOT ENDPOINT
# ============================================================
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Astra AI - Spacecraft Telemetry LLM",
        "version": "1.0.0",
        "description": "Autonomous spacecraft operational assistant for ISRO",
        "docs": "/docs",
        "openapi": "/openapi.json",
        "endpoints": {
            "health": "GET /health",
            "analyze": "POST /api/analyze",
            "telemetry_latest": "GET /api/telemetry/latest",
            "parameter_explain": "GET /api/parameter/{name}/explain",
            "anomaly_detect": "POST /api/anomalies/detect",
            "mission_brief": "GET /api/mission-brief",
            "chat": "POST /api/chat",
            "websocket": "WS /ws/telemetry",
            "ontology": "GET /api/ontology",
            "failure_modes": "GET /api/failure-modes",
        },
    }
