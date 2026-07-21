"""Health scoring system for Astra AI spacecraft telemetry analysis.

Evaluates subsystem and overall spacecraft health based on telemetry data,
with mission-phase-aware modifiers and anomaly penalties.
"""

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from statistics import mean, stdev
import math

from backend.schemas.spacecraft_ontology import (
    SPACECRAFT_ONTOLOGY,
    MISSION_PHASES,
    TelemetryParameter,
)
from backend.config.logging import get_logger, timed

logger = get_logger("health_scorer")

# Subsystem weights (must sum to 1.0)
SUBSYSTEM_WEIGHTS: Dict[str, float] = {
    "POWER": 0.20,
    "THERMAL": 0.15,
    "COMMUNICATION": 0.15,
    "ATTITUDE_DETERMINATION": 0.12,
    "PROPULSION": 0.12,
    "DATA_HANDLING": 0.10,
    "PAYLOAD": 0.08,
    "STRUCTURE": 0.05,
    "GUIDANCE_NAV": 0.03,
}

# Mission phase health score modifiers
PHASE_MODIFIERS: Dict[str, float] = {
    "PRE_LAUNCH": 1.1,
    "LAUNCH": 0.9,
    "ORBIT_INSERTION": 0.85,
    "CRUISE": 1.0,
    "SCIENCE_OPS": 1.0,
    "EXTENDED_MISSION": 0.95,
    "EMERGENCY": 0.5,
}

# Anomaly penalty per anomaly (subtracted from score)
ANOMALY_PENALTY = 0.05


class HealthStatus(str, Enum):
    CRITICAL = "CRITICAL"
    DEGRADED = "DEGRADED"
    NOMINAL = "NOMINAL"
    EXCELLENT = "EXCELLENT"


class HealthScorer:
    """Evaluates spacecraft health from telemetry data."""

    def __init__(self, ontology: Dict[str, TelemetryParameter]):
        self.ontology = ontology
        self._health_history: List[Dict[str, Any]] = []
        self._max_history = 1000

        # Build subsystem -> parameter mapping
        self._subsystem_params: Dict[str, List[str]] = {}
        for key, param in self.ontology.items():
            sub = param.subsystem.value if hasattr(param.subsystem, "value") else str(param.subsystem)
            if sub not in self._subsystem_params:
                self._subsystem_params[sub] = []
            self._subsystem_params[sub].append(key)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @timed("calculate_health")
    def calculate_overall_health(
        self,
        packet: Dict[str, Any],
        anomaly_count: int = 0,
        phase: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Calculate comprehensive health scores for a telemetry packet."""
        subsystem_scores = self.calculate_subsystem_health(packet, phase)
        weights = self._get_weights(phase)

        weighted_sum = 0.0
        total_weight = 0.0
        subsystem_results = {}

        for sub_name, score_info in subsystem_scores.items():
            w = weights.get(sub_name, 0.05)
            weighted_sum += score_info["score"] * w
            total_weight += w
            subsystem_results[sub_name] = {
                "score": round(score_info["score"], 2),
                "status": score_info["status"].value,
                "parameter_count": score_info.get("parameter_count", 0),
                "anomalous_params": score_info.get("anomalous_params", 0),
            }

        overall = (weighted_sum / total_weight) if total_weight > 0 else 0.0
        overall = max(0.0, min(1.0, overall))

        # Apply anomaly penalty
        penalty = anomaly_count * ANOMALY_PENALTY
        overall = max(0.0, overall - penalty)

        status = self._score_to_status(overall)

        result = {
            "overall_score": round(overall, 4),
            "overall_status": status.value,
            "subsystems": subsystem_results,
            "anomaly_penalty": round(penalty, 4),
            "anomaly_count": anomaly_count,
            "mission_phase": phase or "unknown",
        }

        # Store history
        self._health_history.append(result)
        if len(self._health_history) > self._max_history:
            self._health_history.pop(0)

        return result

    def calculate_subsystem_health(
        self,
        packet: Dict[str, Any],
        phase: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Calculate health scores per subsystem."""
        parameters = packet.get("parameters", {})
        phase_mod = PHASE_MODIFIERS.get(phase or "", 1.0)

        results: Dict[str, Dict[str, Any]] = {}

        for sub_name, param_keys in self._subsystem_params.items():
            scores: List[float] = []
            anomalous = 0

            for key in param_keys:
                if key not in parameters:
                    continue

                raw = parameters[key]
                value = raw.get("value", raw) if isinstance(raw, dict) else raw

                param_def = self.ontology.get(key)
                if param_def is None:
                    continue

                try:
                    val = float(value)
                except (TypeError, ValueError):
                    continue

                param_score, status = self._calculate_parameter_health(
                    value=val,
                    nominal_min=param_def.min_value,
                    nominal_max=param_def.max_value,
                    critical_min=param_def.critical_min,
                    critical_max=param_def.critical_max,
                )
                scores.append(param_score * phase_mod)
                if status != "nominal":
                    anomalous += 1

            if scores:
                avg = sum(scores) / len(scores)
            else:
                avg = 1.0

            avg = max(0.0, min(1.0, avg))
            results[sub_name] = {
                "score": avg,
                "status": self._score_to_status(avg),
                "parameter_count": len(scores),
                "anomalous_params": anomalous,
            }

        return results

    def calculate_health_trend(
        self,
        n_points: int = 20,
    ) -> Dict[str, Any]:
        """Analyze health score trend over recent history."""
        if len(self._health_history) < 2:
            return {"trend": "insufficient_data", "scores": [], "change_pct": 0.0}

        recent = self._health_history[-n_points:]
        scores = [h["overall_score"] for h in recent]

        trend_direction = "stable"
        if len(scores) >= 3:
            first_half = mean(scores[: len(scores) // 2])
            second_half = mean(scores[len(scores) // 2:])
            diff = second_half - first_half

            if diff > 0.02:
                trend_direction = "improving"
            elif diff < -0.02:
                trend_direction = "degrading"

        change_pct = ((scores[-1] - scores[0]) / scores[0] * 100) if scores[0] > 0 else 0.0

        return {
            "trend": trend_direction,
            "current_score": round(scores[-1], 4),
            "average": round(mean(scores), 4),
            "min": round(min(scores), 4),
            "max": round(max(scores), 4),
            "std_dev": round(stdev(scores), 4) if len(scores) > 1 else 0.0,
            "change_pct": round(change_pct, 2),
            "scores": [round(s, 4) for s in scores],
        }

    def get_history(self) -> List[Dict[str, Any]]:
        """Return health score history."""
        return list(self._health_history)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _calculate_parameter_health(
        self,
        value: float,
        nominal_min: float,
        nominal_max: float,
        critical_min: float,
        critical_max: float,
    ) -> Tuple[float, str]:
        """Score a single parameter (0.0 = critical, 1.0 = nominal)."""
        # Within nominal range -> perfect score
        if nominal_min <= value <= nominal_max:
            return 1.0, "nominal"

        # Within critical range (outside nominal) -> linear degradation
        if critical_min <= value <= critical_max:
            if value < nominal_min:
                # Below nominal, between critical_min and nominal_min
                if nominal_min != critical_min:
                    score = max(0.0, (value - critical_min) / (nominal_min - critical_min))
                else:
                    score = 0.0
            else:
                # Above nominal, between nominal_max and critical_max
                if critical_max != nominal_max:
                    score = max(0.0, (critical_max - value) / (critical_max - nominal_max))
                else:
                    score = 0.0
            return score, "degraded"

        # Outside critical range -> critical
        return 0.0, "critical"

    def _score_to_status(self, score: float) -> HealthStatus:
        if score >= 0.95:
            return HealthStatus.EXCELLENT
        elif score >= 0.80:
            return HealthStatus.NOMINAL
        elif score >= 0.50:
            return HealthStatus.DEGRADED
        else:
            return HealthStatus.CRITICAL

    def _get_weights(self, phase: Optional[str]) -> Dict[str, float]:
        """Get subsystem weights, optionally adjusted for mission phase."""
        weights = dict(SUBSYSTEM_WEIGHTS)
        if phase == "LAUNCH":
            weights["PROPULSION"] = 0.20
            weights["STRUCTURE"] = 0.15
            weights["GUIDANCE_NAV"] = 0.10
            weights["PAYLOAD"] = 0.03
        elif phase == "COMMUNICATION":
            weights["COMMUNICATION"] = 0.25
            weights["POWER"] = 0.15
        elif phase == "SCIENCE_OPS":
            weights["PAYLOAD"] = 0.20
            weights["DATA_HANDLING"] = 0.15
        return weights
