"""
Astra AI - Core LLM Reasoning Engine

Uses OpenAI-compatible API (GenSpark proxy) for spacecraft telemetry analysis.
Supports gpt-5, gpt-5-codex, gpt-5-mini, etc.
"""

import json
import os
import hashlib
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from openai import AsyncOpenAI

from backend.schemas.spacecraft_ontology import (
    SPACECRAFT_ONTOLOGY, FAILURE_MODES, Subsystem, AnomalyType, MISSION_PHASES
)


def get_openai_client() -> AsyncOpenAI:
    """Initialize OpenAI-compatible client from environment."""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GENSPARK_TOKEN", "")
    base_url = os.getenv("OPENAI_BASE_URL", "https://www.genspark.ai/api/llm_proxy/v1")
    if not api_key:
        raise ValueError("OPENAI_API_KEY or GENSPARK_TOKEN must be set")
    return AsyncOpenAI(api_key=api_key, base_url=base_url)


class AstraLLMEngine:
    """Core LLM reasoning engine for Astra AI using OpenAI-compatible API."""

    def __init__(self, api_key: Optional[str] = None):
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        self.client = get_openai_client()
        self.model = os.getenv("LLM_MODEL", "gpt-5-codex")
        self.system_prompt = self._build_system_prompt()
        self.cache: Dict[str, Any] = {}
        self.max_cache_size = 100

    def _build_system_prompt(self) -> str:
        """Build comprehensive system prompt with spacecraft domain knowledge."""

        # Build parameter ontology text (abbreviated for prompt length)
        ontology_lines = []
        for i, (param_name, param) in enumerate(SPACECRAFT_ONTOLOGY.items()):
            if i >= 30:
                break  # Limit to 30 params in prompt to keep context manageable
            ontology_lines.append(
                f"- {param_name}: {param.unit}, range [{param.min_value}, {param.max_value}], "
                f"critical [{param.critical_min}, {param.critical_max}], "
                f"subsystem={param.subsystem.value}, {param.description}"
            )

        # Build failure modes text
        failure_lines = []
        for fm_id, fm in FAILURE_MODES.items():
            failure_lines.append(
                f"{fm_id}: {fm.name} [{fm.severity}] - {fm.typical_cause[:100]}"
            )

        return f"""You are Astra AI, an autonomous spacecraft telemetry analysis system for the Indian Space Research Organisation (ISRO).

CORE CAPABILITIES:
1. Understand spacecraft state semantically (not just numbers)
2. Detect anomalies using statistical reasoning + domain knowledge
3. Explain complex telemetry in natural language
4. Reason about cascading failures and mission risk
5. Recommend corrective actions for operations teams
6. Provide executive mission health summaries

OPERATING CONSTRAINTS:
- All times are in UTC (ISO 8601)
- All temperatures in Celsius, pressures in bar, angles in degrees
- Critical alerts require immediate operator intervention
- Always preserve telemetry precision
- Reference specific parameter names and values in explanations

SPACECRAFT PARAMETERS:
{chr(10).join(ontology_lines)}

KNOWN FAILURE MODES:
{chr(10).join(failure_lines)}

MISSION PHASES: {', '.join(MISSION_PHASES)}
SUBSYSTEMS: {', '.join(s.value for s in Subsystem)}

You MUST respond in valid JSON format ONLY (no markdown, no code fences).

For anomaly analysis, respond with:
{{
  "analysis": {{
    "anomaly_detected": boolean,
    "anomaly_type": "string",
    "severity": "CRITICAL|HIGH|MEDIUM|LOW|NONE",
    "affected_subsystems": ["string"],
    "description": "Natural language explanation (2-3 sentences)",
    "root_cause": "Most likely cause",
    "cascading_risks": ["risk1", "risk2"],
    "recommended_actions": ["action1", "action2"],
    "confidence": 0.0-1.0
  }},
  "health_summary": "One-line mission health assessment"
}}

For parameter explanation, respond with:
{{
  "explanation": "1-2 sentence natural language explanation",
  "context": "What this means for operations",
  "status_assessment": "NOMINAL|WARNING|CRITICAL",
  "confidence": 0.0-1.0
}}

For mission brief, respond with:
{{
  "brief": "3-5 sentence executive summary",
  "health_status": "HEALTHY|CAUTION|CRITICAL",
  "key_metrics": {{"metric_name": "value"}},
  "priorities": ["priority1", "priority2"]
}}

Be concise, specific, and always justify recommendations with reference to spacecraft parameters.
Prioritize operator safety and mission success."""

    def _make_cache_key(self, request_type: str, data: Any) -> str:
        """Create a cache key from request type and data."""
        raw = f"{request_type}:{json.dumps(data, sort_keys=True, default=str)}"
        return hashlib.md5(raw.encode()).hexdigest()

    def _get_from_cache(self, cache_key: str) -> Optional[Any]:
        """Try to get cached response."""
        return self.cache.get(cache_key)

    def _set_cache(self, cache_key: str, data: Any):
        """Cache a response."""
        if len(self.cache) >= self.max_cache_size:
            # Remove oldest item
            self.cache.pop(next(iter(self.cache)))
        self.cache[cache_key] = data

    async def analyze_telemetry(
        self,
        current_packet: Dict[str, Any],
        historical_packets: Optional[List[Dict]] = None,
        mission_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Analyze current telemetry packet with LLM.

        Args:
            current_packet: Latest telemetry packet with parameters
            historical_packets: Last N packets for trend analysis
            mission_context: Current mission phase, upcoming events, etc.

        Returns:
            Structured JSON analysis from LLM
        """
        # Check cache
        cache_data = {"packet": current_packet, "context": mission_context}
        cache_key = self._make_cache_key("analyze", cache_data)
        cached = self._get_from_cache(cache_key)
        if cached:
            return cached

        # Build user message
        context_lines = []

        if mission_context:
            context_lines.append(f"MISSION CONTEXT: {mission_context}")

        # Spacecraft info
        context_lines.append(
            f"SPACECRAFT: {current_packet.get('spacecraft_id', 'UNKNOWN')} | "
            f"Phase: {current_packet.get('mission_phase', 'UNKNOWN')} | "
            f"Time: {current_packet.get('timestamp', 'UNKNOWN')}"
        )

        # Current telemetry - top 20 most important parameters
        important_params = [
            "BATTERY_SOC", "BATTERY_VOLTAGE", "BATTERY_CURRENT",
            "SPACECRAFT_TEMP", "ELECTRONICS_TEMP", "BATTERY_TEMP",
            "SOLAR_PANEL_ANGLE", "SOLAR_ARRAY_CURRENT",
            "ANTENNA_SIGNAL_STRENGTH", "DOWNLINK_SNR", "DATA_RATE",
            "THRUSTER_PRESSURE", "FUEL_LEVEL",
            "ATTITUDE_ROLL", "ATTITUDE_PITCH", "ATTITUDE_YAW",
            "CPU_USAGE", "MEMORY_USAGE", "FAULT_COUNTER",
            "REACTION_WHEEL_SPEED_1", "REACTION_WHEEL_SPEED_2",
        ]

        params = current_packet.get("parameters", {})
        context_lines.append("\nCURRENT TELEMETRY:")
        for pname in important_params:
            if pname in params:
                pd = params[pname]
                context_lines.append(
                    f"  {pname}: {pd['value']} {pd.get('unit', '')} [{pd.get('status', 'NOMINAL')}]"
                )

        # Add any non-nominal parameters not already listed
        extra_non_nominal = []
        for pname, pd in params.items():
            if pname not in important_params and pd.get("status") != "NOMINAL":
                extra_non_nominal.append(
                    f"  {pname}: {pd['value']} {pd.get('unit', '')} [{pd.get('status')}]"
                )
        if extra_non_nominal:
            context_lines.append("\nNON-NOMINAL PARAMETERS:")
            context_lines.extend(extra_non_nominal)

        # Trends
        if historical_packets and len(historical_packets) >= 2:
            context_lines.append("\nTRENDS (last {} samples):".format(len(historical_packets)))
            for pname in ["BATTERY_SOC", "SPACECRAFT_TEMP", "ANTENNA_SIGNAL_STRENGTH",
                           "THRUSTER_PRESSURE", "ATTITUDE_ROLL"]:
                values = []
                for hp in historical_packets[-10:]:
                    if pname in hp.get("parameters", {}):
                        values.append(hp["parameters"][pname]["value"])
                if len(values) >= 2:
                    delta = values[-1] - values[0]
                    direction = "stable"
                    if abs(delta) > 0.5:
                        direction = f"{'increasing' if delta > 0 else 'decreasing'} by {abs(delta):.2f}"
                    context_lines.append(f"  {pname}: {direction}")

        user_message = "\n".join(context_lines)

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                max_tokens=1024,
                temperature=0.1,  # Low temperature for consistent analysis
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_message},
                ],
            )

            response_text = response.choices[0].message.content.strip()

            # Try to parse JSON from response
            # Handle case where LLM wraps in markdown code fences
            if response_text.startswith("```"):
                # Extract JSON from code fence
                lines = response_text.split("\n")
                json_lines = []
                in_code = False
                for line in lines:
                    if line.strip().startswith("```"):
                        in_code = not in_code
                        continue
                    if in_code:
                        json_lines.append(line)
                response_text = "\n".join(json_lines)

            response_text = response_text.strip()

            try:
                analysis = json.loads(response_text)
            except json.JSONDecodeError:
                # Try to find JSON within the text
                start = response_text.find("{")
                end = response_text.rfind("}") + 1
                if start >= 0 and end > start:
                    try:
                        analysis = json.loads(response_text[start:end])
                    except json.JSONDecodeError:
                        analysis = {
                            "analysis": {
                                "anomaly_detected": False,
                                "description": response_text[:500],
                                "confidence": 0.5,
                            }
                        }
                else:
                    analysis = {
                        "analysis": {
                            "anomaly_detected": False,
                            "description": response_text[:500],
                            "confidence": 0.5,
                        }
                    }

            self._set_cache(cache_key, analysis)
            return analysis

        except Exception as e:
            return {
                "analysis": {
                    "anomaly_detected": False,
                    "description": f"LLM analysis unavailable: {str(e)}",
                    "confidence": 0.0,
                },
                "health_summary": "LLM engine error - check API connectivity.",
            }

    async def explain_parameter(
        self, param_name: str, value: float, unit: str
    ) -> Dict[str, Any]:
        """Get natural language explanation of a specific parameter."""
        # Check cache
        cache_key = self._make_cache_key("explain", {"param": param_name, "value": value})
        cached = self._get_from_cache(cache_key)
        if cached:
            return cached

        param = SPACECRAFT_ONTOLOGY.get(param_name)
        if not param:
            return {
                "explanation": f"Unknown parameter: {param_name}",
                "context": "Parameter not found in ontology",
                "status_assessment": "UNKNOWN",
                "confidence": 0.0,
            }

        user_message = f"""Parameter: {param_name}
Value: {value} {unit}
Expected Range: {param.min_value} to {param.max_value} {param.unit}
Critical Range: {param.critical_min} to {param.critical_max} {param.unit}
Subsystem: {param.subsystem.value}
Description: {param.description}

Explain this parameter's current value and what it means for spacecraft operations."""

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                max_tokens=256,
                temperature=0.2,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a spacecraft telemetry expert. Respond in JSON format only.",
                    },
                    {"role": "user", "content": user_message},
                ],
            )

            response_text = response.choices[0].message.content.strip()
            try:
                result = json.loads(response_text)
            except json.JSONDecodeError:
                result = {
                    "explanation": response_text[:300],
                    "context": "Parameter explanation",
                    "status_assessment": self._assess_status(value, param),
                    "confidence": 0.7,
                }

            self._set_cache(cache_key, result)
            return result

        except Exception as e:
            return {
                "explanation": f"Could not generate explanation: {str(e)}",
                "context": f"Value {value} {unit} for {param_name}",
                "status_assessment": self._assess_status(value, param),
                "confidence": 0.5,
            }

    def _assess_status(self, value: float, param) -> str:
        """Quick status assessment without LLM."""
        if value < param.critical_min or value > param.critical_max:
            return "CRITICAL"
        elif value < param.min_value or value > param.max_value:
            return "WARNING"
        return "NOMINAL"

    async def generate_mission_brief(
        self,
        telemetry_history: List[Dict],
        mission_phase: str,
        anomalies: List[Dict],
    ) -> Dict[str, Any]:
        """Generate executive mission health brief."""

        # Count stats
        total_anomalies = len(anomalies)
        critical_count = sum(1 for a in anomalies if a.get("severity") == "CRITICAL")
        warning_count = sum(1 for a in anomalies if a.get("severity") in ("HIGH", "MEDIUM"))

        # Get latest telemetry
        latest = telemetry_history[-1] if telemetry_history else {}
        params = latest.get("parameters", {})

        # Key metrics
        battery = params.get("BATTERY_SOC", {}).get("value", "N/A")
        temp = params.get("SPACECRAFT_TEMP", {}).get("value", "N/A")
        signal = params.get("ANTENNA_SIGNAL_STRENGTH", {}).get("value", "N/A")

        user_message = f"""Generate a 3-5 sentence mission health brief for spacecraft operations leadership.

Mission Phase: {mission_phase}
Analysis Period: {len(telemetry_history)} telemetry samples

Current Key Metrics:
- Battery SOC: {battery}%
- Spacecraft Temp: {temp}°C
- Signal Strength: {signal} dBm
- Total Anomalies: {total_anomalies}
- Critical Alerts: {critical_count}
- Warning Alerts: {warning_count}

Include:
1. Overall spacecraft health
2. Critical issues (if any)
3. Key performance metrics
4. Recommended priorities for next 6 hours"""

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                max_tokens=512,
                temperature=0.3,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a mission operations chief briefing leadership. Respond in JSON format only.",
                    },
                    {"role": "user", "content": user_message},
                ],
            )

            response_text = response.choices[0].message.content.strip()
            try:
                result = json.loads(response_text)
            except json.JSONDecodeError:
                result = {
                    "brief": response_text[:500],
                    "health_status": "CRITICAL" if critical_count > 0 else "HEALTHY",
                    "key_metrics": {"battery_soc": battery, "temperature": temp},
                    "priorities": ["Monitor systems", "Maintain nominal operations"],
                }

            return result

        except Exception as e:
            return {
                "brief": f"Mission brief generation failed: {str(e)}",
                "health_status": "UNKNOWN",
                "key_metrics": {},
                "priorities": ["Restore LLM connectivity"],
            }


# Singleton instance
_engine_instance: Optional[AstraLLMEngine] = None


def get_llm_engine() -> AstraLLMEngine:
    """Get or create the singleton LLM engine."""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = AstraLLMEngine()
    return _engine_instance
