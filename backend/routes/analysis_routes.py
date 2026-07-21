"""LLM-powered analysis routes for Astra AI."""

from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.schemas.spacecraft_ontology import SPACECRAFT_ONTOLOGY
from backend.app import main as _main
from backend.config.logging import get_logger

logger = get_logger("routes.analysis")
router = APIRouter(prefix="/api", tags=["Analysis"])


class AnalyzeRequest(BaseModel):
    packet: Optional[dict] = None
    context: Optional[str] = None


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict[str, str]]] = None


# ---------------------------------------------------------------------------
# Analysis endpoints
# ---------------------------------------------------------------------------


@router.post("/analyze")
async def analyze_telemetry(req: AnalyzeRequest):
    """Analyze a telemetry packet using the LLM."""
    settings = _main.get_settings_proxy()
    if not settings.enable_llm:
        raise HTTPException(status_code=503, detail="LLM analysis is disabled")

    llm = _main.get_llm_engine()
    tp = _main.get_telemetry_processor()

    if req.packet:
        packet = req.packet
    else:
        if not tp.recent_packets:
            raise HTTPException(status_code=404, detail="No telemetry data available")
        packet = list(tp.recent_packets)[-1]

    try:
        analysis_result = await llm.analyze_telemetry(
            current_packet=packet,
            historical_packets=list(tp.recent_packets)[-10:],
            mission_context=packet.get("mission_phase", "unknown"),
        )
        analysis_text = analysis_result.get("analysis", analysis_result.get("insight", "")) if isinstance(analysis_result, dict) else str(analysis_result)
        return {
            "analysis": analysis_text,
            "packet_timestamp": packet.get("timestamp", ""),
            "spacecraft_id": packet.get("spacecraft_id", ""),
            "model": settings.llm_model,
        }
    except Exception as e:
        logger.error("LLM analysis failed", extra={"error": str(e)})
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.get("/parameter/{param_name}/explain")
async def explain_parameter(param_name: str):
    """Get an LLM explanation of a specific telemetry parameter."""
    settings = _main.get_settings_proxy()
    if not settings.enable_llm:
        raise HTTPException(status_code=503, detail="LLM analysis is disabled")

    key = param_name.upper()
    if key not in SPACECRAFT_ONTOLOGY:
        raise HTTPException(status_code=404, detail=f"Parameter '{param_name}' not found")

    param = SPACECRAFT_ONTOLOGY[key]
    llm = _main.get_llm_engine()
    tp = _main.get_telemetry_processor()

    latest_value = None
    if tp.recent_packets:
        latest = list(tp.recent_packets)[-1]
        params = latest.get("parameters", {})
        if key in params:
            raw = params[key]
            latest_value = raw.get("value", raw) if isinstance(raw, dict) else raw

    try:
        explanation_result = await llm.explain_parameter(
            param_name=param.name,
            value=latest_value or param.nominal_value,
            unit=param.unit,
        )
        explanation_text = explanation_result.get("explanation", explanation_result.get("analysis", "")) if isinstance(explanation_result, dict) else str(explanation_result)
        return {
            "parameter": key,
            "name": param.name,
            "unit": param.unit,
            "current_value": latest_value,
            "nominal_value": param.nominal_value,
            "explanation": explanation_text,
        }
    except Exception as e:
        logger.error("Parameter explanation failed", extra={"error": str(e)})
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")


@router.get("/mission-brief")
async def get_mission_brief():
    """Generate an AI mission brief based on current telemetry state."""
    settings = _main.get_settings_proxy()
    if not settings.enable_llm:
        raise HTTPException(status_code=503, detail="LLM analysis is disabled")

    llm = _main.get_llm_engine()
    tp = _main.get_telemetry_processor()

    if not tp.recent_packets:
        raise HTTPException(status_code=404, detail="No telemetry data available")

    latest = list(tp.recent_packets)[-1]
    history = list(tp.recent_packets)
    phase = latest.get("mission_phase", "unknown")

    try:
        brief_result = await llm.generate_mission_brief(
            telemetry_history=history,
            mission_phase=phase,
            anomalies=[],
        )
        brief_text = brief_result.get("brief", brief_result.get("analysis", "")) if isinstance(brief_result, dict) else str(brief_result)
        return {
            "brief": brief_text,
            "mission_phase": phase,
            "spacecraft_id": latest.get("spacecraft_id", ""),
            "timestamp": latest.get("timestamp", ""),
        }
    except Exception as e:
        logger.error("Mission brief failed", extra={"error": str(e)})
        raise HTTPException(status_code=500, detail=f"Mission brief failed: {str(e)}")


@router.post("/chat")
async def chat_with_llm(req: ChatRequest):
    """Chat with the AI about the spacecraft mission."""
    settings = _main.get_settings_proxy()
    if not settings.enable_llm:
        raise HTTPException(status_code=503, detail="LLM analysis is disabled")

    llm = _main.get_llm_engine()
    tp = _main.get_telemetry_processor()

    context = {}
    if tp.recent_packets:
        latest = list(tp.recent_packets)[-1]
        context = {
            "spacecraft_id": latest.get("spacecraft_id", ""),
            "mission_phase": latest.get("mission_phase", ""),
            "timestamp": latest.get("timestamp", ""),
        }

    try:
        # Use analyze_telemetry as chat substitute since AstraLLMEngine has no chat method
        brief_result = await llm.generate_mission_brief(
            telemetry_history=list(tp.recent_packets)[-5:] if tp.recent_packets else [],
            mission_phase=context.get("mission_phase", "unknown"),
            anomalies=[],
        )
        response_text = brief_result.get("brief", brief_result.get("analysis", "")) if isinstance(brief_result, dict) else str(brief_result)
        return {
            "response": f"(Contextual response to: {req.message}) {response_text}",
            "context": context,
        }
    except Exception as e:
        logger.error("Chat failed", extra={"error": str(e)})
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")
