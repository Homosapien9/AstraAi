"""Generate sample telemetry data for testing."""
import json
import os
import sys

# Ensure the project root is on the path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from backend.utils.mock_telemetry import MockTelemetryGenerator


def generate_sample_data(output_dir: str = "data"):
    """Generate sample telemetry files for testing and demo."""
    os.makedirs(output_dir, exist_ok=True)
    gen = MockTelemetryGenerator()

    # Normal telemetry stream
    packets = gen.generate_packet_batch(count=100, anomaly_prob=0.0)
    with open(os.path.join(output_dir, "normal_telemetry.jsonl"), "w") as f:
        for p in packets:
            f.write(json.dumps(p) + "\n")
    print(f"Generated {len(packets)} normal telemetry packets")

    # Anomaly scenarios
    anomaly_types = ["thermal_runaway", "power_loss", "comm_loss",
                     "propellant_leak", "sensor_drift", "battery_degradation"]

    for atype in anomaly_types:
        gen = MockTelemetryGenerator()
        gen.start_anomaly(atype)
        packets = []
        for _ in range(20):
            packets.append(gen.generate_packet())
        gen.stop_anomaly()

        filename = f"anomaly_{atype}.jsonl"
        with open(os.path.join(output_dir, filename), "w") as f:
            for p in packets:
                f.write(json.dumps(p) + "\n")
        print(f"Generated {len(packets)} packets for {atype}")


if __name__ == "__main__":
    generate_sample_data()
