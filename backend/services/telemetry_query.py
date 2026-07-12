"""
Astra AI - Telemetry Query Service

Provides efficient queries for historical telemetry data.
Supports time-range lookups, aggregation, and statistical analyses.
"""

from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from sqlalchemy import select, func, and_, desc
from backend.models.database import AsyncSession, TelemetryRecord, AnomalyRecord, ParameterBaseline


class TelemetryQueryService:
    """Efficient telemetry data querying."""

    def __init__(self, db_session: AsyncSession):
        self.db = db_session

    async def get_latest_snapshot(
        self, spacecraft_id: str
    ) -> Dict[str, Any]:
        """Get the most recent telemetry snapshot for a spacecraft."""
        # Get the latest timestamp
        ts_query = select(func.max(TelemetryRecord.timestamp)).where(
            TelemetryRecord.spacecraft_id == spacecraft_id
        )
        result = await self.db.execute(ts_query)
        latest_ts = result.scalar()

        if not latest_ts:
            return {"spacecraft_id": spacecraft_id, "timestamp": None, "parameters": {}}

        # Get all parameters at latest timestamp (within 1 second window)
        param_query = select(TelemetryRecord).where(
            and_(
                TelemetryRecord.spacecraft_id == spacecraft_id,
                TelemetryRecord.timestamp == latest_ts,
            )
        )
        result = await self.db.execute(param_query)
        records = result.scalars().all()

        parameters = {}
        for r in records:
            parameters[r.parameter_name] = {
                "value": r.value,
                "unit": r.unit,
                "timestamp": r.timestamp.isoformat(),
                "status": r.status,
            }

        return {
            "spacecraft_id": spacecraft_id,
            "timestamp": latest_ts.isoformat(),
            "parameters": parameters,
            "parameter_count": len(parameters),
        }

    async def get_parameter_history(
        self,
        param_name: str,
        spacecraft_id: str = "CHANDRAYAAN-3",
        lookback_hours: int = 24,
        limit: int = 1000,
    ) -> List[Dict]:
        """Get historical values for a specific parameter."""
        since = datetime.utcnow() - timedelta(hours=lookback_hours)

        query = (
            select(TelemetryRecord)
            .where(
                and_(
                    TelemetryRecord.parameter_name == param_name,
                    TelemetryRecord.spacecraft_id == spacecraft_id,
                    TelemetryRecord.timestamp >= since,
                )
            )
            .order_by(TelemetryRecord.timestamp.asc())
            .limit(limit)
        )

        result = await self.db.execute(query)
        records = result.scalars().all()

        return [
            {
                "timestamp": r.timestamp.isoformat(),
                "value": r.value,
                "unit": r.unit,
                "status": r.status,
            }
            for r in records
        ]

    async def get_parameter_stats(
        self,
        param_name: str,
        spacecraft_id: str = "CHANDRAYAAN-3",
        lookback_hours: int = 24,
    ) -> Dict[str, Any]:
        """Get statistical summary for a parameter."""
        since = datetime.utcnow() - timedelta(hours=lookback_hours)

        # Use SQL aggregation
        query = select(
            func.count(TelemetryRecord.id).label("count"),
            func.avg(TelemetryRecord.value).label("mean"),
            func.min(TelemetryRecord.value).label("min"),
            func.max(TelemetryRecord.value).label("max"),
            func.stddev(TelemetryRecord.value).label("stddev"),
        ).where(
            and_(
                TelemetryRecord.parameter_name == param_name,
                TelemetryRecord.spacecraft_id == spacecraft_id,
                TelemetryRecord.timestamp >= since,
            )
        )

        result = await self.db.execute(query)
        row = result.one()

        # Get latest value
        latest_query = (
            select(TelemetryRecord.value, TelemetryRecord.timestamp, TelemetryRecord.status)
            .where(
                and_(
                    TelemetryRecord.parameter_name == param_name,
                    TelemetryRecord.spacecraft_id == spacecraft_id,
                )
            )
            .order_by(TelemetryRecord.timestamp.desc())
            .limit(1)
        )
        latest_result = await self.db.execute(latest_query)
        latest = latest_result.one_or_none()

        return {
            "parameter": param_name,
            "spacecraft_id": spacecraft_id,
            "period_hours": lookback_hours,
            "statistics": {
                "count": row.count or 0,
                "mean": round(float(row.mean), 4) if row.mean else None,
                "min": round(float(row.min), 4) if row.min else None,
                "max": round(float(row.max), 4) if row.max else None,
                "stddev": round(float(row.stddev), 4) if row.stddev else None,
            },
            "latest": {
                "value": latest[0] if latest else None,
                "timestamp": latest[1].isoformat() if latest and latest[1] else None,
                "status": latest[2] if latest else None,
            },
        }

    async def get_multi_parameter_snapshot(
        self,
        spacecraft_id: str,
        param_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Get latest values for multiple parameters at once."""
        # Get latest timestamp
        ts_query = select(func.max(TelemetryRecord.timestamp)).where(
            TelemetryRecord.spacecraft_id == spacecraft_id
        )
        result = await self.db.execute(ts_query)
        latest_ts = result.scalar()

        if not latest_ts:
            return {"error": "No telemetry data available"}

        # Build query
        conditions = [
            TelemetryRecord.spacecraft_id == spacecraft_id,
            TelemetryRecord.timestamp == latest_ts,
        ]
        if param_names:
            conditions.append(TelemetryRecord.parameter_name.in_(param_names))

        query = select(TelemetryRecord).where(and_(*conditions))
        result = await self.db.execute(query)
        records = result.scalars().all()

        return {
            "spacecraft_id": spacecraft_id,
            "timestamp": latest_ts.isoformat(),
            "parameters": {
                r.parameter_name: {
                    "value": r.value,
                    "unit": r.unit,
                    "status": r.status,
                }
                for r in records
            },
        }

    async def get_anomaly_history(
        self,
        spacecraft_id: str = "CHANDRAYAAN-3",
        lookback_hours: int = 48,
        severity: Optional[str] = None,
    ) -> List[Dict]:
        """Get history of detected anomalies."""
        since = datetime.utcnow() - timedelta(hours=lookback_hours)

        conditions = [
            AnomalyRecord.spacecraft_id == spacecraft_id,
            AnomalyRecord.detected_at >= since,
        ]
        if severity:
            conditions.append(AnomalyRecord.severity == severity)

        query = (
            select(AnomalyRecord)
            .where(and_(*conditions))
            .order_by(AnomalyRecord.detected_at.desc())
            .limit(100)
        )

        result = await self.db.execute(query)
        records = result.scalars().all()

        return [
            {
                "id": r.id,
                "detected_at": r.detected_at.isoformat(),
                "anomaly_type": r.anomaly_type,
                "severity": r.severity,
                "description": r.description,
                "root_cause": r.root_cause,
                "recommended_actions": r.recommended_actions,
                "affected_parameters": r.affected_parameters,
                "resolved": r.resolved,
            }
            for r in records
        ]

    async def get_spacecraft_summary(
        self, spacecraft_id: str
    ) -> Dict[str, Any]:
        """Get comprehensive summary for a spacecraft."""
        # Get latest snapshot
        latest = await self.get_latest_snapshot(spacecraft_id)

        # Count anomalies
        anomaly_query = select(func.count(AnomalyRecord.id)).where(
            and_(
                AnomalyRecord.spacecraft_id == spacecraft_id,
                AnomalyRecord.resolved == False,
            )
        )
        result = await self.db.execute(anomaly_query)
        active_anomalies = result.scalar() or 0

        # Count critical anomalies
        critical_query = select(func.count(AnomalyRecord.id)).where(
            and_(
                AnomalyRecord.spacecraft_id == spacecraft_id,
                AnomalyRecord.severity == "CRITICAL",
                AnomalyRecord.resolved == False,
            )
        )
        result = await self.db.execute(critical_query)
        critical_anomalies = result.scalar() or 0

        # Parameter health distribution
        snapshot = latest.get("parameters", {})
        status_counts = {"NOMINAL": 0, "WARNING": 0, "CRITICAL": 0}
        for p in snapshot.values():
            s = p.get("status", "NOMINAL")
            status_counts[s] = status_counts.get(s, 0) + 1

        return {
            "spacecraft_id": spacecraft_id,
            "last_updated": latest.get("timestamp"),
            "active_anomalies": active_anomalies,
            "critical_alerts": critical_anomalies,
            "parameter_health": status_counts,
            "total_parameters": sum(status_counts.values()),
            "health_score": max(
                0,
                100
                - status_counts.get("WARNING", 0) * 2
                - status_counts.get("CRITICAL", 0) * 10,
            ),
        }
