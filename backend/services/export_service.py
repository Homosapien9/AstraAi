"""Export service for Astra AI telemetry data.

Provides CSV and JSON export for telemetry, anomalies, and health reports.
"""

import csv
import json
import io
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from backend.config.logging import get_logger

logger = get_logger("export_service")


class ExportFormat(str, Enum):
    CSV = "csv"
    JSON = "json"


class ExportDataType(str, Enum):
    TELEMETRY = "telemetry"
    ANOMALIES = "anomalies"
    HEALTH_REPORT = "health_report"


class ExportService:
    """Provides export functionality for various Astra AI data types."""

    def __init__(
        self,
        telemetry_processor=None,
        anomaly_engine=None,
        health_scorer=None,
    ):
        self._tp = telemetry_processor
        self._ae = anomaly_engine
        self._hs = health_scorer

    # ------------------------------------------------------------------
    # Telemetry export
    # ------------------------------------------------------------------

    def export_telemetry(
        self,
        fmt: ExportFormat = ExportFormat.JSON,
        param_name: Optional[str] = None,
        limit: int = 100,
    ) -> str:
        """Export telemetry data in the requested format."""
        if self._tp is None or not self._tp.recent_packets:
            return self._empty_result(fmt, "telemetry")

        packets = list(self._tp.recent_packets)[-limit:]
        data = []

        for pkt in packets:
            params = pkt.get("parameters", {})
            if param_name:
                key = param_name.upper()
                if key in params:
                    raw = params[key]
                    val = raw.get("value", raw) if isinstance(raw, dict) else raw
                    data.append({
                        "timestamp": pkt.get("timestamp", ""),
                        "parameter": key,
                        "value": val,
                        "spacecraft_id": pkt.get("spacecraft_id", ""),
                        "mission_phase": pkt.get("mission_phase", ""),
                    })
            else:
                row = {
                    "timestamp": pkt.get("timestamp", ""),
                    "spacecraft_id": pkt.get("spacecraft_id", ""),
                    "mission_phase": pkt.get("mission_phase", ""),
                }
                for k, v in params.items():
                    val = v.get("value", v) if isinstance(v, dict) else v
                    row[k] = val
                data.append(row)

        if fmt == ExportFormat.CSV:
            return self._to_csv(data)
        return self._to_json(data, "telemetry")

    # ------------------------------------------------------------------
    # Anomalies export
    # ------------------------------------------------------------------

    def export_anomalies(
        self,
        fmt: ExportFormat = ExportFormat.JSON,
        severity: Optional[str] = None,
        limit: int = 100,
    ) -> str:
        """Export anomaly data in the requested format."""
        anomaly_data = []

        if self._ae is not None:
            stats = self._ae.get_stats()
            anomaly_data.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "type": "stats",
                "total_anomalies": stats.get("total_anomalies", 0),
                "statistical_detections": stats.get("statistical_detections", 0),
                "ml_detections": stats.get("ml_detections", 0),
                "failure_mode_matches": stats.get("failure_mode_matches", 0),
            })

        if severity:
            anomaly_data = [a for a in anomaly_data if a.get("severity", "").lower() == severity.lower()]

        if fmt == ExportFormat.CSV:
            return self._to_csv(anomaly_data)
        return self._to_json(anomaly_data, "anomalies")

    # ------------------------------------------------------------------
    # Health report export
    # ------------------------------------------------------------------

    def export_health_report(self, fmt: ExportFormat = ExportFormat.JSON) -> str:
        """Export health scoring report."""
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "health_history": [],
        }

        if self._hs is not None:
            report["health_history"] = self._hs.get_history()
            trend = self._hs.calculate_health_trend()
            report["trend"] = trend

        if fmt == ExportFormat.CSV:
            return self._to_csv(report.get("health_history", []))
        return self._to_json(report, "health_report")

    # ------------------------------------------------------------------
    # Format helpers
    # ------------------------------------------------------------------

    def get_mime_type(self, fmt: ExportFormat) -> str:
        return "text/csv" if fmt == ExportFormat.CSV else "application/json"

    def get_filename(self, data_type: ExportDataType, fmt: ExportFormat) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"astra_{data_type.value}_{timestamp}.{fmt.value}"

    def _to_csv(self, data: List[Dict[str, Any]]) -> str:
        if not data:
            return ""

        output = io.StringIO()
        # Flatten nested dicts and get consistent fieldnames
        flat_data = [self._flatten_dict(row) for row in data]
        fieldnames = list(dict.fromkeys(k for d in flat_data for k in d.keys()))

        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in flat_data:
            writer.writerow(self._serialize_values(row))
        return output.getvalue()

    def _to_json(self, data: Any, label: str) -> str:
        result = {
            "export_type": label,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "count": len(data) if isinstance(data, list) else 1,
            "data": data,
        }
        return json.dumps(result, indent=2, default=str)

    def _flatten_dict(self, d: Dict[str, Any], parent_key: str = "", sep: str = ".") -> Dict[str, Any]:
        items: Dict[str, Any] = {}
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.update(self._flatten_dict(v, new_key, sep=sep))
            else:
                items[new_key] = v
        return items

    def _serialize_values(self, row: Dict[str, Any]) -> Dict[str, str]:
        return {k: str(v) if not isinstance(v, (str, int, float)) else v for k, v in row.items()}

    def _empty_result(self, fmt: ExportFormat, label: str) -> str:
        if fmt == ExportFormat.CSV:
            return "timestamp,message\n,\"No data available\""
        return json.dumps({
            "export_type": label,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "count": 0,
            "data": [],
            "message": "No data available",
        })
