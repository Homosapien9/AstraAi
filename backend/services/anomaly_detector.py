"""
Astra AI - Anomaly Detection Engine

Multi-layered anomaly detection system combining:
1. Statistical methods (z-score, range checks, drift detection)
2. ML-based detection (Isolation Forest for multivariate outliers)
3. Failure mode correlation
4. Cascading failure analysis
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from collections import deque
from scipy import stats as sp_stats
from datetime import datetime

from backend.schemas.spacecraft_ontology import (
    SPACECRAFT_ONTOLOGY, FAILURE_MODES, AnomalyType, Subsystem
)


class StatisticalAnomalyDetector:
    """Detects anomalies using statistical methods (z-score, range checks)."""

    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.parameter_windows: Dict[str, deque] = {}
        self.baselines: Dict[str, Dict[str, float]] = {}

    def update(self, param_name: str, value: float) -> Tuple[bool, Dict[str, Any]]:
        """
        Update with a new value and detect if it's anomalous.

        Returns: (is_anomaly, analysis_dict)
        """
        # Initialize window for this parameter
        if param_name not in self.parameter_windows:
            self.parameter_windows[param_name] = deque(maxlen=self.window_size)

        window = self.parameter_windows[param_name]
        window.append(value)

        # Check against ontology valid ranges FIRST (before sample count check)
        # Values outside critical range are always anomalous regardless of history
        param = SPACECRAFT_ONTOLOGY.get(param_name)
        if param:
            if value < param.critical_min or value > param.critical_max:
                return True, {
                    "parameter": param_name,
                    "value": value,
                    "anomaly_type": "out_of_range_critical",
                    "severity": "CRITICAL",
                    "reason": f"Value {value} outside critical range [{param.critical_min}, {param.critical_max}]",
                }
            elif value < param.min_value or value > param.max_value:
                return True, {
                    "parameter": param_name,
                    "value": value,
                    "anomaly_type": "out_of_range_warning",
                    "severity": "WARNING",
                    "reason": f"Value {value} outside nominal range [{param.min_value}, {param.max_value}]",
                }

        # Need minimum samples before statistical detection
        if len(window) < 10:
            return False, {"reason": "insufficient_data", "samples": len(window)}

        # Calculate running statistics
        values = np.array(list(window))
        baseline_mean = float(np.mean(values))
        baseline_std = float(np.std(values))

        if baseline_std < 1e-10:
            baseline_std = 1e-10

        # Z-score
        z_score = float(abs((value - baseline_mean) / baseline_std))

        analysis = {
            "parameter": param_name,
            "value": value,
            "baseline_mean": round(baseline_mean, 4),
            "baseline_std": round(baseline_std, 4),
            "z_score": round(z_score, 4),
            "window_size": len(window),
        }

        # Check z-score threshold (3-sigma)
        if z_score > 3.0:
            analysis["anomaly_type"] = "statistical_outlier"
            analysis["severity"] = "HIGH" if z_score > 4.0 else "MEDIUM"
            return True, analysis

        return False, analysis

    def detect_drift(self, param_name: str, window: int = 30) -> Dict[str, Any]:
        """Detect slow sensor drift over a longer window using t-test."""
        if param_name not in self.parameter_windows:
            return {"drifting": False, "reason": "no_data"}

        window_data = list(self.parameter_windows[param_name])

        if len(window_data) < window:
            return {"drifting": False, "reason": "insufficient_data", "samples": len(window_data)}

        # Split into first and second half
        first_half = window_data[-window:-window // 2]
        second_half = window_data[-window // 2:]

        if len(first_half) < 2 or len(second_half) < 2:
            return {"drifting": False, "reason": "insufficient_samples"}

        # T-test for mean shift
        t_stat, p_value = sp_stats.ttest_ind(first_half, second_half)

        if p_value < 0.05:  # Statistically significant drift
            mean_shift = float(np.mean(second_half) - np.mean(first_half))
            return {
                "drifting": True,
                "mean_shift": round(mean_shift, 4),
                "direction": "increasing" if mean_shift > 0 else "decreasing",
                "p_value": round(float(p_value), 6),
                "magnitude": "gradual" if abs(mean_shift) < 1.0 else "rapid",
            }

        return {"drifting": False, "p_value": round(float(p_value), 6)}


class IsolationForestDetector:
    """ML-based multivariate anomaly detection using Isolation Forest."""

    def __init__(self):
        from sklearn.ensemble import IsolationForest

        self.model = IsolationForest(
            contamination=0.05,
            random_state=42,
            n_estimators=100,
            max_samples="auto",
        )
        self.training_data: List[np.ndarray] = []
        self.is_trained = False
        self.feature_names = [
            "battery_soc", "spacecraft_temp", "solar_panel_angle",
            "antenna_signal", "thruster_pressure", "electronics_temp",
            "battery_voltage", "attitude_roll",
        ]

    def _extract_features(self, telemetry_point: Dict[str, float]) -> np.ndarray:
        """Extract feature vector from telemetry point."""
        mapping = {
            "battery_soc": "BATTERY_SOC",
            "spacecraft_temp": "SPACECRAFT_TEMP",
            "solar_panel_angle": "SOLAR_PANEL_ANGLE",
            "antenna_signal": "ANTENNA_SIGNAL_STRENGTH",
            "thruster_pressure": "THRUSTER_PRESSURE",
            "electronics_temp": "ELECTRONICS_TEMP",
            "battery_voltage": "BATTERY_VOLTAGE",
            "attitude_roll": "ATTITUDE_ROLL",
        }

        features = []
        for fname in self.feature_names:
            param_name = mapping.get(fname, fname.upper())
            value = telemetry_point.get(param_name, 0)
            if isinstance(value, dict):
                value = value.get("value", 0)
            features.append(float(value))

        return np.array(features)

    def train(self, data: List[Dict[str, Any]]):
        """Train the isolation forest on nominal data."""
        features = []
        for point in data:
            try:
                fv = self._extract_features(point)
                features.append(fv)
            except (KeyError, ValueError, TypeError):
                continue

        if len(features) < 10:
            self.is_trained = False
            return

        self.training_data = features
        self.model.fit(features)
        self.is_trained = True

    def predict(self, telemetry_point: Dict[str, Any]) -> Tuple[bool, float]:
        """
        Predict if a telemetry point is anomalous.

        Returns: (is_anomaly, anomaly_score)
        """
        if not self.is_trained:
            return False, 0.0

        try:
            features = self._extract_features(telemetry_point).reshape(1, -1)
            prediction = self.model.predict(features)[0]
            score = float(abs(self.model.score_samples(features)[0]))
            return prediction == -1, score
        except Exception:
            return False, 0.0


class FailureModeAnalyzer:
    """Correlates detected anomalies with known failure modes."""

    def __init__(self):
        self.failure_modes = FAILURE_MODES

    def match_failure_mode(
        self,
        detected_symptoms: List[str],
        current_telemetry: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Match detected symptoms to known failure modes.

        Args:
            detected_symptoms: List of parameter names with anomalies
            current_telemetry: Current spacecraft state for context

        Returns:
            Ranked list of matching failure modes with scores
        """
        matches = []

        for fm_id, failure_mode in self.failure_modes.items():
            # Count matching symptoms
            matching_symptoms = []
            for symptom in failure_mode.symptoms:
                for detected in detected_symptoms:
                    if detected.lower() in symptom.lower() or symptom.lower() in detected.lower():
                        matching_symptoms.append(symptom)
                        break

            match_score = len(matching_symptoms) / max(len(failure_mode.symptoms), 1)

            if match_score > 0.3:  # At least 30% symptom match
                matches.append({
                    "failure_mode_id": fm_id,
                    "name": failure_mode.name,
                    "subsystem": failure_mode.subsystem.value,
                    "severity": failure_mode.severity,
                    "match_score": round(match_score, 3),
                    "matching_symptoms": matching_symptoms[:3],
                    "total_symptoms": len(failure_mode.symptoms),
                    "cause": failure_mode.typical_cause,
                    "mitigation": failure_mode.mitigation_steps[:3],
                })

        # Sort by match score descending
        matches.sort(key=lambda x: x["match_score"], reverse=True)

        return matches[:5]

    def analyze_cascading_failures(
        self, primary_failure_id: str, current_state: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Analyze potential cascading failures from a primary failure.

        Args:
            primary_failure_id: The ID of the primary failure mode
            current_state: Current spacecraft telemetry values

        Returns:
            Cascading failure analysis
        """
        if primary_failure_id not in self.failure_modes:
            return {"error": f"Unknown failure mode: {primary_failure_id}"}

        primary = self.failure_modes[primary_failure_id]

        cascades = []
        for related_id in primary.related_failures:
            if related_id in self.failure_modes:
                related = self.failure_modes[related_id]
                cascades.append({
                    "failure_mode_id": related_id,
                    "name": related.name,
                    "subsystem": related.subsystem.value,
                    "severity": related.severity,
                    "trigger_condition": f"Unmitigated {primary.name}",
                    "estimated_timeline": "hours" if related.severity == "CRITICAL" else "days",
                })

        return {
            "primary_failure": {
                "id": primary_failure_id,
                "name": primary.name,
                "severity": primary.severity,
            },
            "potential_cascades": cascades,
            "total_cascade_risk": len(cascades),
            "risk_level": "HIGH" if len(cascades) > 2 else "MEDIUM" if len(cascades) > 0 else "LOW",
            "recommendation": (
                "Immediate mitigation required to prevent cascading failures"
                if any(c["severity"] == "CRITICAL" for c in cascades)
                else "Monitor related subsystems for early signs"
            ),
        }


class AnomalyCorrelationEngine:
    """Correlates multiple anomalies across subsystems and time."""

    def __init__(self):
        self.anomaly_history: List[Dict] = []

    def record_anomaly(self, anomaly: Dict[str, Any]):
        """Add anomaly to history for correlation analysis."""
        self.anomaly_history.append(anomaly)
        # Keep only last 2000 anomalies
        if len(self.anomaly_history) > 2000:
            self.anomaly_history = self.anomaly_history[-2000:]

    def find_correlated_anomalies(
        self, window_seconds: int = 300
    ) -> List[Dict[str, Any]]:
        """Find anomalies that occurred close together in time."""
        if len(self.anomaly_history) < 2:
            return []

        correlations = []
        history = self.anomaly_history[-500:]  # Look at recent 500

        for i, anomaly1 in enumerate(history):
            ts1 = anomaly1.get("timestamp", anomaly1.get("detected_at"))
            if isinstance(ts1, str):
                try:
                    ts1 = datetime.fromisoformat(ts1.replace("Z", "+00:00"))
                except ValueError:
                    continue

            for anomaly2 in history[i + 1:]:
                ts2 = anomaly2.get("timestamp", anomaly2.get("detected_at"))
                if isinstance(ts2, str):
                    try:
                        ts2 = datetime.fromisoformat(ts2.replace("Z", "+00:00"))
                    except ValueError:
                        continue

                if isinstance(ts1, datetime) and isinstance(ts2, datetime):
                    time_diff = abs((ts2 - ts1).total_seconds())

                    if time_diff < window_seconds:
                        subsys1 = anomaly1.get("subsystem", anomaly1.get("parameter", ""))
                        subsys2 = anomaly2.get("subsystem", anomaly2.get("parameter", ""))

                        if subsys1 != subsys2:
                            correlations.append({
                                "anomaly_1": anomaly1.get("anomaly_type", anomaly1.get("type", "unknown")),
                                "anomaly_2": anomaly2.get("anomaly_type", anomaly2.get("type", "unknown")),
                                "parameter_1": anomaly1.get("parameter", ""),
                                "parameter_2": anomaly2.get("parameter", ""),
                                "time_separation_seconds": round(time_diff, 1),
                                "correlation_strength": "high" if time_diff < 30 else "medium",
                            })

        # Sort by time separation (closest first)
        correlations.sort(key=lambda x: x["time_separation_seconds"])
        return correlations[:20]


class AnomalyDetectionEngine:
    """Master anomaly detection engine combining all methods."""

    def __init__(self):
        self.stat_detector = StatisticalAnomalyDetector()
        self.ml_detector = IsolationForestDetector()
        self.failure_analyzer = FailureModeAnalyzer()
        self.correlation_engine = AnomalyCorrelationEngine()
        self.detection_count = 0

    async def analyze_packet(
        self, packet: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Run full anomaly detection pipeline on a telemetry packet.

        Args:
            packet: Full telemetry packet

        Returns:
            Complete analysis with all detection layers
        """
        result = {
            "timestamp": packet.get("timestamp"),
            "spacecraft_id": packet.get("spacecraft_id"),
            "statistical_detections": [],
            "ml_detection": {"is_anomaly": False, "score": 0.0},
            "failure_mode_matches": [],
            "cascading_risks": [],
            "correlated_anomalies": [],
        }

        params = packet.get("parameters", {})

        # Layer 1: Statistical detection on each parameter
        detected_params = []
        for param_name, param_data in params.items():
            value = param_data.get("value", 0) if isinstance(param_data, dict) else param_data

            is_anomaly, analysis = self.stat_detector.update(param_name, float(value))

            if is_anomaly:
                analysis["unit"] = param_data.get("unit", "") if isinstance(param_data, dict) else ""
                result["statistical_detections"].append(analysis)
                detected_params.append(param_name)

                # Record for correlation
                self.correlation_engine.record_anomaly({
                    "parameter": param_name,
                    "anomaly_type": analysis.get("anomaly_type", "unknown"),
                    "severity": analysis.get("severity", "MEDIUM"),
                    "timestamp": packet.get("timestamp"),
                    "subsystem": SPACECRAFT_ONTOLOGY.get(param_name, {}).subsystem.value
                    if hasattr(SPACECRAFT_ONTOLOGY.get(param_name, {}), "subsystem")
                    else "UNKNOWN",
                })

        # Layer 2: ML-based multivariate detection
        ml_is_anomaly, ml_score = self.ml_detector.predict(params)
        result["ml_detection"] = {
            "is_anomaly": ml_is_anomaly,
            "score": round(ml_score, 4),
            "model_trained": self.ml_detector.is_trained,
        }

        self.detection_count += 1

        # Only run higher-level analysis if anomalies detected
        if result["statistical_detections"] or ml_is_anomaly:
            # Layer 3: Failure mode correlation
            failure_matches = self.failure_analyzer.match_failure_mode(
                detected_params, params
            )
            result["failure_mode_matches"] = failure_matches

            # Layer 4: Cascading failure analysis
            if failure_matches and failure_matches[0]["match_score"] > 0.5:
                cascade = self.failure_analyzer.analyze_cascading_failures(
                    failure_matches[0]["failure_mode_id"], params
                )
                result["cascading_risks"] = cascade

            # Layer 5: Correlated anomalies
            correlations = self.correlation_engine.find_correlated_anomalies()
            result["correlated_anomalies"] = correlations

        return result

    def train_ml_model(self, training_data: List[Dict[str, Any]]):
        """Train the ML detection model on historical data."""
        self.ml_detector.train(training_data)
        return {"trained": self.ml_detector.is_trained, "samples": len(training_data)}

    def get_stats(self) -> Dict[str, Any]:
        """Get detection engine statistics."""
        return {
            "total_detections": self.detection_count,
            "stat_detector_windows": len(self.stat_detector.parameter_windows),
            "ml_model_trained": self.ml_detector.is_trained,
            "anomaly_history_size": len(self.correlation_engine.anomaly_history),
            "known_failure_modes": len(self.failure_analyzer.failure_modes),
        }
