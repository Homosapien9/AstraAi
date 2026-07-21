"""
Astra AI - Centralized Configuration Management

Uses Pydantic Settings for type-safe, env-aware configuration
with support for .env files and environment variable overrides.
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Optional, List, Literal

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator


# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
DATA_DIR = PROJECT_ROOT / "data"


# ── Enums ──────────────────────────────────────────────────────────────
class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class EnvMode(str, Enum):
    DEVELOPMENT = "development"
    PRODUCTION = "production"
    TESTING = "testing"


# ── Settings ───────────────────────────────────────────────────────────
class AstraSettings(BaseSettings):
    """Central configuration for the Astra AI system."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── Application ──────────────────────────────────────────────────
    app_name: str = "Astra AI - Spacecraft Telemetry LLM"
    app_version: str = "1.1.0"
    env: EnvMode = EnvMode.DEVELOPMENT
    debug: bool = True
    reload: bool = True
    auto_reload: bool = True
    enable_docs: bool = True
    log_level: LogLevel = LogLevel.INFO
    log_json: bool = False

    # ── LLM / AI ─────────────────────────────────────────────────────
    openai_api_key: str = Field("", alias="OPENAI_API_KEY")
    genspark_token: str = Field("", alias="GENSPARK_TOKEN")
    llm_model: str = "gpt-5-codex"
    llm_base_url: str = "https://www.genspark.ai/api/llm_proxy/v1"
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.1
    llm_cache_size: int = 100

    @property
    def effective_api_key(self) -> str:
        return self.openai_api_key or self.genspark_token

    # ── Server ───────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: List[str] = ["*"]
    rate_limit_per_minute: int = 120

    # ── Telemetry ────────────────────────────────────────────────────
    telemetry_buffer_size: int = 1000
    telemetry_batch_size: int = 200
    telemetry_stream_hz: float = 1.0
    mock_seed: int = 42
    mock_enabled: bool = True

    # ── Anomaly Detection ────────────────────────────────────────────
    stat_window_size: int = 50
    stat_min_samples: int = 10
    z_score_threshold: float = 3.0
    z_score_high_threshold: float = 4.0
    ml_contamination: float = 0.05
    ml_random_state: int = 42
    failure_match_threshold: float = 0.3
    cascade_match_threshold: float = 0.5

    # ── Alerting ─────────────────────────────────────────────────────
    alert_cooldown_seconds: int = 300
    webhook_enabled: bool = False
    webhook_url: str = ""
    max_alerts_in_memory: int = 500

    # ── Predictive Analytics ─────────────────────────────────────────
    forecast_horizon: int = 60
    forecast_min_history: int = 30
    trend_alert_threshold: float = 2.0  # std devs for trend alerts

    # ── Database ─────────────────────────────────────────────────────
    database_url: str = Field(
        "sqlite+aiosqlite:///./astra.db",
        alias="DATABASE_URL",
    )
    db_pool_size: int = 5
    db_max_overflow: int = 10
    db_echo: bool = False

    # ── Redis ────────────────────────────────────────────────────────
    redis_url: str = Field("redis://localhost:6379/0", alias="REDIS_URL")
    redis_enabled: bool = False

    # ── ISRO / Mission ───────────────────────────────────────────────
    default_spacecraft_id: str = "CHANDRAYAAN-3"
    supported_spacecraft: List[str] = [
        "CHANDRAYAAN-3", "MANGALYAAN", "ADITYA-L1",
        "RISAT-2B", "NAVIC", "INSAT-3DS",
    ]

    # ── Export ───────────────────────────────────────────────────────
    export_max_records: int = 10000
    export_temp_dir: str = str(DATA_DIR / "exports")

    # ── Feature Flags ────────────────────────────────────────────────
    enable_llm: bool = True
    enable_ml_detector: bool = True
    enable_forecasting: bool = True
    enable_alerting: bool = True
    enable_websocket: bool = True

    # ── Validators ───────────────────────────────────────────────────
    @field_validator("z_score_threshold")
    @classmethod
    def validate_z_score(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("z_score_threshold must be positive")
        return v

    @field_validator("rate_limit_per_minute")
    @classmethod
    def validate_rate_limit(cls, v: int) -> int:
        if v < 1:
            raise ValueError("rate_limit_per_minute must be >= 1")
        return v

    @property
    def is_production(self) -> bool:
        return self.env == EnvMode.PRODUCTION

    @property
    def is_testing(self) -> bool:
        return self.env == EnvMode.TESTING


# ── Singleton ──────────────────────────────────────────────────────────
_settings: Optional[AstraSettings] = None


def get_settings() -> AstraSettings:
    """Get or create the singleton settings instance."""
    global _settings
    if _settings is None:
        _settings = AstraSettings()
    return _settings
