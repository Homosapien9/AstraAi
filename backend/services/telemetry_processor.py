"""
Astra AI - High-Performance Telemetry Processor

Handles real-time ingestion, validation, buffering, and database storage
of spacecraft telemetry data.
"""

import asyncio
import uuid
from typing import Dict, List, Any, Optional, Callable
from datetime import datetime
from collections import deque
import numpy as np

from backend.models.database import AsyncSession, TelemetryRecord
from backend.services.llm_service import AstraLLMEngine
from backend.schemas.spacecraft_ontology import SPACECRAFT_ONTOLOGY


class TelemetryProcessor:
    """High-performance telemetry ingestion and processing pipeline."""

    def __init__(self, llm_engine: AstraLLMEngine):
        self.llm = llm_engine
        self.buffer: List[TelemetryRecord] = []
        self.buffer_size = 200  # Batch commit size
        self.recent_packets: deque = deque(maxlen=1000)
        self.recent_raw: deque = deque(maxlen=1000)
        self.listeners: List[Callable] = []  # WebSocket broadcast listeners
        self.processed_count = 0
        self.error_count = 0
        self._lock = asyncio.Lock()

    async def ingest_packet(
        self,
        packet: Dict[str, Any],
        db_session: Optional[AsyncSession] = None,
    ) -> Dict[str, Any]:
        """
        Process an incoming telemetry packet.

        Steps:
        1. Validate schema
        2. Store raw telemetry to buffer
        3. Add to recent history
        4. Trigger LLM analysis
        5. Notify listeners (WebSocket)
        6. Batch commit to database
        """
        # 1. Validate
        validation = self._validate_packet(packet)
        if not validation["valid"]:
            self.error_count += 1
            return {"processed": False, "errors": validation["errors"]}

        # 2. Create DB records
        records = []
        timestamp = datetime.fromisoformat(packet["timestamp"].replace("Z", "+00:00"))
        spacecraft_id = packet["spacecraft_id"]
        mission_phase = packet.get("mission_phase", "UNKNOWN")

        for param_name, param_data in packet.get("parameters", {}).items():
            record = TelemetryRecord(
                id=str(uuid.uuid4()),
                spacecraft_id=spacecraft_id,
                timestamp=timestamp,
                parameter_name=param_name,
                value=float(param_data.get("value", 0)),
                unit=param_data.get("unit", ""),
                status=param_data.get("status", "UNKNOWN"),
                mission_phase=mission_phase,
                raw_data=param_data,
            )
            records.append(record)

        # 3. Add to buffer
        async with self._lock:
            self.buffer.extend(records)
            self.recent_packets.append(packet)
            self.recent_raw.append(records)

        # 4. Batch commit if buffer full
        if len(self.buffer) >= self.buffer_size and db_session:
            await self._commit_buffer(db_session)

        # 5. Trigger LLM analysis (non-blocking)
        asyncio.create_task(self._analyze_packet(packet))

        # 6. Notify listeners
        await self._notify_listeners(packet)

        self.processed_count += 1

        return {
            "processed": True,
            "spacecraft_id": spacecraft_id,
            "timestamp": packet["timestamp"],
            "parameters_received": len(records),
            "total_processed": self.processed_count,
        }

    def _validate_packet(self, packet: Dict) -> Dict[str, Any]:
        """Validate telemetry packet schema."""
        errors = []

        # Required fields
        for field in ["timestamp", "spacecraft_id", "parameters"]:
            if field not in packet:
                errors.append(f"Missing required field: {field}")

        if errors:
            return {"valid": False, "errors": errors}

        # Validate timestamp
        try:
            ts = packet["timestamp"].replace("Z", "+00:00")
            datetime.fromisoformat(ts)
        except (ValueError, AttributeError):
            errors.append("Invalid timestamp format (ISO 8601 required)")

        # Validate parameters
        params = packet.get("parameters", {})
        if not isinstance(params, dict):
            errors.append("'parameters' must be a dict")
        elif len(params) == 0:
            errors.append("At least one parameter required")

        for pname, pdata in params.items():
            if not isinstance(pdata, dict):
                errors.append(f"Parameter '{pname}' must be a dict")
                continue
            if "value" not in pdata:
                errors.append(f"Parameter '{pname}' missing 'value'")

        return {"valid": len(errors) == 0, "errors": errors}

    async def _commit_buffer(self, db_session: AsyncSession):
        """Batch commit all buffered records to database."""
        async with self._lock:
            if not self.buffer:
                return
            records = self.buffer[:]
            self.buffer.clear()

        try:
            db_session.add_all(records)
            await db_session.commit()
        except Exception as e:
            await db_session.rollback()
            # Put records back in buffer
            async with self._lock:
                self.buffer.extend(records)
            self.error_count += 1
            print(f"Buffer commit error: {e}")

    async def _analyze_packet(self, packet: Dict[str, Any]):
        """Run LLM analysis on packet (non-blocking)."""
        try:
            # Get recent history for trends
            history = list(self.recent_packets)

            # Only analyze every 5th packet to avoid API flooding
            if self.processed_count % 5 != 0:
                return

            await self.llm.analyze_telemetry(
                packet,
                historical_packets=history[-20:] if len(history) > 20 else None,
                mission_context=packet.get("mission_phase"),
            )
        except Exception as e:
            print(f"LLM analysis error: {e}")

    async def _notify_listeners(self, packet: Dict[str, Any]):
        """Notify all registered listeners (WebSocket connections)."""
        for listener in self.listeners:
            try:
                await listener(packet)
            except Exception:
                # Remove dead listeners
                self.listeners.remove(listener)

    def add_listener(self, callback: Callable):
        """Register a listener for telemetry events."""
        self.listeners.append(callback)

    def remove_listener(self, callback: Callable):
        """Remove a registered listener."""
        if callback in self.listeners:
            self.listeners.remove(callback)

    async def get_parameter_trend(
        self, param_name: str, lookback: int = 50
    ) -> Dict[str, Any]:
        """Get recent trend for a parameter from in-memory history."""
        values = []
        for packet in list(self.recent_packets)[-lookback:]:
            if param_name in packet.get("parameters", {}):
                values.append({
                    "timestamp": packet["timestamp"],
                    "value": packet["parameters"][param_name]["value"],
                })

        if len(values) < 2:
            return {
                "parameter": param_name,
                "count": len(values),
                "error": "Insufficient data for trend analysis",
            }

        numeric_values = [v["value"] for v in values]

        return {
            "parameter": param_name,
            "count": len(numeric_values),
            "current": numeric_values[-1],
            "min": float(np.min(numeric_values)),
            "max": float(np.max(numeric_values)),
            "mean": float(np.mean(numeric_values)),
            "std_dev": float(np.std(numeric_values)),
            "trend_direction": (
                "stable" if np.std(numeric_values) / (abs(np.mean(numeric_values)) + 1e-10) < 0.1
                else "increasing" if numeric_values[-1] > numeric_values[0]
                else "decreasing"
            ),
            "data": values[-20:],
        }

    async def get_health_stats(self) -> Dict[str, Any]:
        """Get telemetry processing health statistics."""
        return {
            "total_processed": self.processed_count,
            "total_errors": self.error_count,
            "buffer_size": len(self.buffer),
            "recent_packets_in_memory": len(self.recent_packets),
            "active_listeners": len(self.listeners),
            "uptime_seconds": 0,  # Calculated by caller
        }


class TelemetryIngestionAPI:
    """REST API layer for telemetry ingestion."""

    def __init__(self, processor: TelemetryProcessor):
        self.processor = processor

    async def ingest_json(self, payload: Dict) -> Dict[str, Any]:
        """Ingest a single JSON telemetry packet."""
        return await self.processor.ingest_packet(payload)

    async def ingest_batch(self, payloads: List[Dict]) -> List[Dict[str, Any]]:
        """Ingest multiple telemetry packets in batch."""
        results = []
        for payload in payloads:
            result = await self.processor.ingest_packet(payload)
            results.append(result)
        return results

    async def inject_anomaly_test(
        self, anomaly_type: str
    ) -> Dict[str, Any]:
        """Generate and ingest an anomaly scenario for testing."""
        from utils.mock_telemetry import MockTelemetryGenerator

        gen = MockTelemetryGenerator()
        gen.start_anomaly(anomaly_type)
        packet = gen.generate_packet()
        gen.stop_anomaly()

        return await self.processor.ingest_packet(packet)
