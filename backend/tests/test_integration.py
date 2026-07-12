"""Integration tests for Astra AI API."""

import pytest
import json
from datetime import datetime
from backend.utils.mock_telemetry import MockTelemetryGenerator
from backend.schemas.spacecraft_ontology import SPACECRAFT_ONTOLOGY, FAILURE_MODES


class TestTelemetryIngestion:
    """Test telemetry packet ingestion."""

    def setup_method(self):
        self.gen = MockTelemetryGenerator()

    def test_valid_packet_structure(self):
        packet = self.gen.generate_packet()
        assert isinstance(packet["timestamp"], str)
        assert isinstance(packet["spacecraft_id"], str)
        assert isinstance(packet["mission_phase"], str)
        assert isinstance(packet["parameters"], dict)

    def test_parameter_values_are_floats(self):
        packet = self.gen.generate_packet()
        for name, data in packet["parameters"].items():
            assert isinstance(data["value"], (int, float))
            assert isinstance(data["unit"], str)
            assert data["status"] in ("NOMINAL", "WARNING", "CRITICAL")

    def test_anomaly_injection_detects(self):
        packet = self.gen.generate_packet()
        self.gen.start_anomaly("comm_loss")
        for _ in range(5):
            packet = self.gen.generate_packet()
        self.gen.stop_anomaly()

        signal = packet["parameters"]["ANTENNA_SIGNAL_STRENGTH"]["value"]
        assert signal < -100  # Should be degraded


class TestSystemHealth:
    """Test system health metrics."""

    def test_mock_generator_reproducibility(self):
        gen1 = MockTelemetryGenerator(seed=42)
        gen2 = MockTelemetryGenerator(seed=42)
        p1 = gen1.generate_packet()
        p2 = gen2.generate_packet()
        assert p1["parameters"]["BATTERY_SOC"]["value"] == p2["parameters"]["BATTERY_SOC"]["value"]

    def test_packet_batch_generation(self):
        gen = MockTelemetryGenerator()
        packets = gen.generate_packet_batch(count=10, anomaly_prob=0.0)
        assert len(packets) == 10
        for p in packets:
            assert len(p["parameters"]) == len(SPACECRAFT_ONTOLOGY)
