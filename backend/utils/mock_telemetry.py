import random as _stdlib_random
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from backend.schemas.spacecraft_ontology import (
    SPACECRAFT_ONTOLOGY, Subsystem, MISSION_PHASES, SPACECRAFT_TYPES
)


class MockTelemetryGenerator:
    """Generate realistic spacecraft telemetry for testing and demo.

    Uses isolated RandomState and Random instances for reproducibility:
    generators created with the same seed always produce identical output,
    regardless of other random calls elsewhere in the process.
    """

    def __init__(self, seed: int = 42):
        # Use LOCAL generators — never touch the global np.random/random state
        self._rng = np.random.RandomState(seed)
        self._py_rng = _stdlib_random.Random(seed)
        # Use a fixed reference time derived from seed for reproducibility
        base = datetime(2025, 1, 1, 0, 0, 0)
        offset_seconds = (seed * 9973) % 86400  # deterministic offset within 1 day
        self.time = base + timedelta(seconds=offset_seconds)
        self.anomaly_active = False
        self.anomaly_type = None
        self.anomaly_start_time = None

    def generate_packet(self) -> Dict[str, Any]:
        """Generate one telemetry packet with ~50 parameters."""
        self.time += timedelta(milliseconds=100)  # 10 Hz nominal

        packet = {
            "timestamp": self.time.isoformat() + "Z",
            "spacecraft_id": self._py_rng.choice(SPACECRAFT_TYPES),
            "mission_phase": self._py_rng.choice(MISSION_PHASES),
            "parameters": {},
        }

        for param_name, param in SPACECRAFT_ONTOLOGY.items():
            # Start with nominal value or center of range
            if param.nominal_value is not None:
                center = param.nominal_value
            else:
                center = (param.min_value + param.max_value) / 2

            # Add Gaussian noise
            std = (param.max_value - param.min_value) / 30
            value = self._rng.normal(center, std)

            # Add slight drift over time (sinusoidal for realistic variation)
            drift = np.sin(self.time.timestamp() / 100) * (param.max_value - param.min_value) / 50
            value += drift

            # Clamp to valid range
            value = max(param.min_value, min(param.max_value, value))
            value = round(float(value), 4)

            packet["parameters"][param_name] = {
                "value": value,
                "unit": param.unit,
                "timestamp": self.time.isoformat() + "Z",
                "status": self._get_status(param_name, value, param),
            }

        # If anomaly is active, modify parameters
        if self.anomaly_active:
            self._apply_anomaly(packet)

        return packet

    def _get_status(self, param_name: str, value: float, param) -> str:
        """Determine if parameter is nominal/warning/critical."""
        if value < param.critical_min or value > param.critical_max:
            return "CRITICAL"
        elif value < param.min_value or value > param.max_value:
            return "WARNING"
        else:
            return "NOMINAL"

    def start_anomaly(self, anomaly_type: str):
        """Start injecting a specific anomaly type."""
        self.anomaly_active = True
        self.anomaly_type = anomaly_type
        self.anomaly_start_time = self.time

    def stop_anomaly(self):
        """Stop injecting anomalies."""
        self.anomaly_active = False
        self.anomaly_type = None
        self.anomaly_start_time = None

    def _apply_anomaly(self, packet: Dict[str, Any]):
        """Modify packet parameters to simulate anomaly."""
        params = packet["parameters"]
        elapsed = (self.time - self.anomaly_start_time).total_seconds()

        if self.anomaly_type == "thermal_runaway":
            # Temperature rising rapidly
            if "SPACECRAFT_TEMP" in params:
                params["SPACECRAFT_TEMP"]["value"] = min(
                    85, params["SPACECRAFT_TEMP"]["value"] + elapsed * 0.5
                )
                params["SPACECRAFT_TEMP"]["status"] = "CRITICAL"
            if "HEATER_POWER" in params:
                params["HEATER_POWER"]["value"] = 100
                params["HEATER_POWER"]["status"] = "CRITICAL"
            if "RADIATOR_TEMP" in params:
                params["RADIATOR_TEMP"]["value"] = min(60, 10 + elapsed * 0.3)
                params["RADIATOR_TEMP"]["status"] = "WARNING"
            if "ELECTRONICS_TEMP" in params:
                params["ELECTRONICS_TEMP"]["value"] = min(70, 28 + elapsed * 0.4)
                params["ELECTRONICS_TEMP"]["status"] = "WARNING"

        elif self.anomaly_type == "power_loss":
            # Battery draining
            if "BATTERY_SOC" in params:
                params["BATTERY_SOC"]["value"] = max(5, 85 - elapsed * 1.0)
                params["BATTERY_SOC"]["status"] = "WARNING" if params["BATTERY_SOC"]["value"] > 15 else "CRITICAL"
            if "BATTERY_CURRENT" in params:
                params["BATTERY_CURRENT"]["value"] = -abs(-3 - elapsed * 0.2)
                params["BATTERY_CURRENT"]["status"] = "WARNING"
            if "BATTERY_VOLTAGE" in params:
                params["BATTERY_VOLTAGE"]["value"] = max(20, 28 - elapsed * 0.05)
                params["BATTERY_VOLTAGE"]["status"] = "WARNING"

        elif self.anomaly_type == "comm_loss":
            # Communication degrading
            if "ANTENNA_SIGNAL_STRENGTH" in params:
                params["ANTENNA_SIGNAL_STRENGTH"]["value"] = max(-160, -100 - elapsed * 0.5)
                params["ANTENNA_SIGNAL_STRENGTH"]["status"] = "WARNING"
            if "DOWNLINK_SNR" in params:
                params["DOWNLINK_SNR"]["value"] = max(3, 28 - elapsed * 0.2)
                params["DOWNLINK_SNR"]["status"] = "WARNING"
            if "BIT_ERROR_RATE" in params:
                params["BIT_ERROR_RATE"]["value"] = min(0.01, 1e-6 * (1 + elapsed))
                params["BIT_ERROR_RATE"]["status"] = "WARNING"

        elif self.anomaly_type == "propellant_leak":
            # Pressure dropping
            if "THRUSTER_PRESSURE" in params:
                params["THRUSTER_PRESSURE"]["value"] = max(15, 40 - elapsed * 0.3)
                params["THRUSTER_PRESSURE"]["status"] = "WARNING"
            if "FUEL_LEVEL" in params:
                params["FUEL_LEVEL"]["value"] = max(5, 75 - elapsed * 0.2)
                params["FUEL_LEVEL"]["status"] = "WARNING"

        elif self.anomaly_type == "sensor_drift":
            # Specific sensor drifting
            if "GYRO_X_RATE" in params:
                params["GYRO_X_RATE"]["value"] += np.sin(elapsed * 0.1) * 2
                params["GYRO_X_RATE"]["status"] = "WARNING"
            if "ATTITUDE_ROLL" in params:
                params["ATTITUDE_ROLL"]["value"] += np.sin(elapsed * 0.05) * 5
                params["ATTITUDE_ROLL"]["status"] = "WARNING"

        elif self.anomaly_type == "battery_degradation":
            # Battery suddenly drops
            if "BATTERY_SOC" in params:
                params["BATTERY_SOC"]["value"] -= 25
                params["BATTERY_SOC"]["status"] = "WARNING"
            if "BATTERY_TEMP" in params:
                params["BATTERY_TEMP"]["value"] += 15
                params["BATTERY_TEMP"]["status"] = "WARNING"
            if "BATTERY_VOLTAGE" in params:
                params["BATTERY_VOLTAGE"]["value"] -= 4
                params["BATTERY_VOLTAGE"]["status"] = "WARNING"

    def get_healthy_packet(self) -> Dict[str, Any]:
        """Generate a packet that's guaranteed healthy (for baseline training)."""
        packet = self.generate_packet()
        # Reset any anomaly
        self.anomaly_active = False
        self.anomaly_type = None
        return packet

    def generate_packet_batch(self, count: int = 100, anomaly_prob: float = 0.0) -> List[Dict[str, Any]]:
        """Generate a batch of packets, optionally with anomalies."""
        packets = []
        for i in range(count):
            if self._py_rng.random() < anomaly_prob:
                # Occasionally inject anomaly
                anomaly_types = ["thermal_runaway", "power_loss", "comm_loss",
                                 "propellant_leak", "sensor_drift", "battery_degradation"]
                self.start_anomaly(self._py_rng.choice(anomaly_types))
            packets.append(self.generate_packet())
            if self.anomaly_active and self._py_rng.random() < 0.3:
                self.stop_anomaly()
        return packets


if __name__ == "__main__":
    gen = MockTelemetryGenerator()

    print("=== Normal Telemetry Packet ===")
    packet = gen.generate_packet()
    print(f"Timestamp: {packet['timestamp']}")
    print(f"Spacecraft: {packet['spacecraft_id']}")
    print(f"Phase: {packet['mission_phase']}")
    print(f"Battery SOC: {packet['parameters']['BATTERY_SOC']['value']}%")
    print(f"Spacecraft Temp: {packet['parameters']['SPACECRAFT_TEMP']['value']}°C")
    print(f"Signal Strength: {packet['parameters']['ANTENNA_SIGNAL_STRENGTH']['value']} dBm")

    print("\n=== Thermal Runaway Anomaly ===")
    gen.start_anomaly("thermal_runaway")
    for _ in range(10):
        p = gen.generate_packet()
        print(f"Temp: {p['parameters']['SPACECRAFT_TEMP']['value']:.1f}°C "
              f"[{p['parameters']['SPACECRAFT_TEMP']['status']}]")
    gen.stop_anomaly()

    print("\n=== Parameter Count ===")
    print(f"Total parameters: {len(packet['parameters'])}")
