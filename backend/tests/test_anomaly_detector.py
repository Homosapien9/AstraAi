"""Tests for anomaly detection pipeline."""

import pytest
import asyncio
from backend.utils.mock_telemetry import MockTelemetryGenerator
from backend.services.anomaly_detector import (
    StatisticalAnomalyDetector,
    FailureModeAnalyzer,
    IsolationForestDetector,
    AnomalyDetectionEngine,
)
from backend.schemas.spacecraft_ontology import SPACECRAFT_ONTOLOGY, FAILURE_MODES


class TestStatisticalAnomalyDetector:
    def test_sudden_spike(self):
        detector = StatisticalAnomalyDetector(window_size=30)
        # Establish baseline
        for _ in range(20):
            detector.update("BATTERY_SOC", 85.0)
        # Sudden drop — use a value within nominal range [20,100] so z-score fires
        is_anomaly, analysis = detector.update("BATTERY_SOC", 35.0)
        assert is_anomaly
        assert analysis["z_score"] > 3.0

    def test_out_of_range_critical(self):
        detector = StatisticalAnomalyDetector()
        is_anomaly, analysis = detector.update("BATTERY_SOC", -10.0)
        assert is_anomaly
        assert analysis["anomaly_type"] == "out_of_range_critical"

    def test_nominal_no_detection(self):
        detector = StatisticalAnomalyDetector()
        for _ in range(20):
            is_anomaly, _ = detector.update("BATTERY_SOC", 85.0)
            assert not is_anomaly


class TestFailureModeCorrelation:
    def test_cascade_analysis(self):
        analyzer = FailureModeAnalyzer()
        result = analyzer.analyze_cascading_failures("FM-THERMAL-001")
        assert result["primary_failure"]["id"] == "FM-THERMAL-001"
        assert "potential_cascades" in result

    def test_unknown_failure_mode(self):
        analyzer = FailureModeAnalyzer()
        result = analyzer.analyze_cascading_failures("UNKNOWN")
        assert "error" in result


class TestAnomalyEngine:
    def test_engine_initialization(self):
        engine = AnomalyDetectionEngine()
        stats = engine.get_stats()
        assert stats["known_failure_modes"] > 0

    def test_normal_packet_no_detection(self):
        engine = AnomalyDetectionEngine()
        gen = MockTelemetryGenerator()
        packet = gen.get_healthy_packet()
        result = asyncio.run(engine.analyze_packet(packet))
        assert "statistical_detections" in result
        assert "ml_detection" in result


class TestOntologyCompleteness:
    def test_minimum_parameters(self):
        assert len(SPACECRAFT_ONTOLOGY) >= 50

    def test_minimum_failure_modes(self):
        assert len(FAILURE_MODES) >= 10

    def test_all_subsystems(self):
        subsystems = {p.subsystem.value for p in SPACECRAFT_ONTOLOGY.values()}
        required = {"POWER", "THERMAL", "COMM", "PROP", "ADCS", "DH", "GNC"}
        assert required.issubset(subsystems)
