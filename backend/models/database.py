"""Database models for Astra AI - Spacecraft Telemetry LLM."""

from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import (
    Column, String, Float, DateTime, JSON, Integer, Text, Boolean, Index
)
from datetime import datetime
import os
import uuid


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:password@localhost:5432/astra_ai"
)

engine = create_async_engine(DATABASE_URL, echo=False, pool_size=20, max_overflow=10)
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class TelemetryRecord(Base):
    """Store raw telemetry data points in time-series fashion."""
    __tablename__ = "telemetry"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    spacecraft_id = Column(String(64), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    parameter_name = Column(String(128), nullable=False, index=True)
    value = Column(Float, nullable=False)
    unit = Column(String(32))
    status = Column(String(16))  # NOMINAL, WARNING, CRITICAL
    mission_phase = Column(String(64))
    raw_data = Column(JSON)

    __table_args__ = (
        Index("idx_telemetry_lookup", "spacecraft_id", "parameter_name", "timestamp"),
    )


class AnomalyRecord(Base):
    """Store detected anomalies with LLM analysis."""
    __tablename__ = "anomalies"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    spacecraft_id = Column(String(64), nullable=False, index=True)
    detected_at = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)
    anomaly_type = Column(String(64))
    severity = Column(String(16))
    description = Column(Text)
    affected_parameters = Column(JSON)
    root_cause = Column(Text)
    recommended_actions = Column(JSON)
    cascading_risks = Column(JSON)
    llm_analysis = Column(JSON)
    resolved = Column(Boolean, default=False)
    resolved_at = Column(DateTime, nullable=True)

    __table_args__ = (
        Index("idx_anomaly_lookup", "spacecraft_id", "detected_at"),
    )


class MissionEvent(Base):
    """Store planned and historical mission events."""
    __tablename__ = "mission_events"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    spacecraft_id = Column(String(64), nullable=False, index=True)
    event_type = Column(String(64))  # BURN, COMMUNICATION_WINDOW, MANEUVER, SCIENCE_OPS
    scheduled_at = Column(DateTime, nullable=False, index=True)
    completed_at = Column(DateTime, nullable=True)
    duration_seconds = Column(Float)
    description = Column(Text)
    expected_telemetry_changes = Column(JSON)
    status = Column(String(32))  # PLANNED, IN_PROGRESS, COMPLETED, FAILED
    notes = Column(Text)


class ParameterBaseline(Base):
    """Store statistical baselines for parameter anomaly detection."""
    __tablename__ = "parameter_baselines"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    spacecraft_id = Column(String(64), nullable=False)
    parameter_name = Column(String(128), nullable=False)
    mean = Column(Float)
    std_dev = Column(Float)
    min_value = Column(Float)
    max_value = Column(Float)
    sample_count = Column(Integer)
    last_updated = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_baseline", "spacecraft_id", "parameter_name", unique=True),
    )


class LLMAnalysisCache(Base):
    """Cache LLM analysis results to avoid redundant API calls."""
    __tablename__ = "llm_cache"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    cache_key = Column(String(256), unique=True, index=True)
    request_type = Column(String(32))  # analyze, explain, brief
    response = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    ttl_seconds = Column(Integer, default=300)


async def init_db():
    """Create all database tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("✓ Database tables created")


async def get_db():
    """Get database session (dependency injection)."""
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()
