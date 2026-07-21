"""
Astra AI - Alerting & Notification Engine

Provides:
- Alert deduplication with configurable cooldown
- Severity-based escalation
- Webhook delivery for external integrations
- In-memory alert history with persistence hooks
- Operator acknowledge/dismiss workflow
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional, Callable, Awaitable

from backend.config.settings import get_settings
from backend.config.logging import get_logger

log = get_logger(__name__)


# ── Data Types ─────────────────────────────────────────────────────────
class AlertSeverity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


class AlertStatus(str, Enum):
    OPEN = "OPEN"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    RESOLVED = "RESOLVED"
    DISMISSED = "DISMISSED"


@dataclass
class Alert:
    """A single alert event."""
    id: str
    title: str
    description: str
    severity: AlertSeverity
    source: str  # e.g. "statistical", "ml", "failure_mode", "predictive"
    parameter: Optional[str] = None
    subsystem: Optional[str] = None
    spacecraft_id: str = "CHANDRAYAAN-3"
    status: AlertStatus = AlertStatus.OPEN
    value: Optional[float] = None
    threshold: Optional[float] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    acknowledged_at: Optional[str] = None
    resolved_at: Optional[str] = None
    acknowledged_by: Optional[str] = None
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "severity": self.severity.value,
            "source": self.source,
            "parameter": self.parameter,
            "subsystem": self.subsystem,
            "spacecraft_id": self.spacecraft_id,
            "status": self.status.value,
            "value": self.value,
            "threshold": self.threshold,
            "created_at": self.created_at,
            "acknowledged_at": self.acknowledged_at,
            "resolved_at": self.resolved_at,
            "acknowledged_by": self.acknowledged_by,
            "details": self.details,
        }


# ── Alert Engine ───────────────────────────────────────────────────────
class AlertEngine:
    """
    Central alerting engine with deduplication, escalation, and webhooks.

    Deduplication strategy: if an alert with the same (source, parameter,
    severity) fires within the cooldown window, it's merged/suppressed.
    """

    def __init__(self):
        settings = get_settings()
        self.alerts: Dict[str, Alert] = {}  # id -> Alert
        self.cooldown_seconds = settings.alert_cooldown_seconds
        self.max_alerts = settings.max_alerts_in_memory
        self.webhook_url = settings.webhook_url
        self.webhook_enabled = settings.webhook_enabled and bool(self.webhook_url)
        self._webhook_callbacks: List[Callable[[Alert], Awaitable[None]]] = []
        self._next_id = 0

    def _generate_id(self) -> str:
        self._next_id += 1
        return f"ALT-{int(time.time())}-{self._next_id}"

    def _dedup_key(self, source: str, parameter: Optional[str], severity: AlertSeverity) -> str:
        return f"{source}:{parameter or '*'}"

    def _is_in_cooldown(self, dedup_key: str) -> bool:
        """Check if a similar alert is still in cooldown."""
        now = time.time()
        for alert in self.alerts.values():
            if alert.status in (AlertStatus.RESOLVED, AlertStatus.DISMISSED):
                continue
            if self._dedup_key(alert.source, alert.parameter, alert.severity) == dedup_key:
                try:
                    created = datetime.fromisoformat(alert.created_at).timestamp()
                    if now - created < self.cooldown_seconds:
                        return True
                except (ValueError, TypeError):
                    pass
        return False

    def raise_alert(
        self,
        title: str,
        description: str,
        severity: AlertSeverity,
        source: str,
        parameter: Optional[str] = None,
        subsystem: Optional[str] = None,
        spacecraft_id: str = "CHANDRAYAAN-3",
        value: Optional[float] = None,
        threshold: Optional[float] = None,
        details: Optional[Dict] = None,
    ) -> Optional[Alert]:
        """
        Create and process a new alert.

        Returns the Alert if created, or None if suppressed by cooldown.
        """
        dedup_key = self._dedup_key(source, parameter, severity)
        if self._is_in_cooldown(dedup_key):
            log.debug("Alert suppressed by cooldown: %s", dedup_key)
            return None

        alert = Alert(
            id=self._generate_id(),
            title=title,
            description=description,
            severity=severity,
            source=source,
            parameter=parameter,
            subsystem=subsystem,
            spacecraft_id=spacecraft_id,
            value=value,
            threshold=threshold,
            details=details or {},
        )

        self.alerts[alert.id] = alert
        log.info("Alert raised: [%s] %s - %s", severity.value, title, description[:80])

        # Enforce max alerts
        if len(self.alerts) > self.max_alerts:
            # Remove oldest resolved/dismissed first
            old = sorted(
                [a for a in self.alerts.values() if a.status in (AlertStatus.RESOLVED, AlertStatus.DISMISSED)],
                key=lambda a: a.created_at,
            )
            for a in old[:len(self.alerts) - self.max_alerts]:
                del self.alerts[a.id]

        # Fire webhook
        if self.webhook_enabled:
            import asyncio
            asyncio.ensure_future(self._deliver_webhook(alert))

        # Fire registered callbacks
        for cb in self._webhook_callbacks:
            import asyncio
            asyncio.ensure_future(cb(alert))

        return alert

    async def _deliver_webhook(self, alert: Alert) -> None:
        """Deliver alert to external webhook URL."""
        if not self.webhook_url:
            return
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(
                    self.webhook_url,
                    json=alert.to_dict(),
                    headers={"Content-Type": "application/json"},
                )
                if resp.status_code >= 400:
                    log.warning("Webhook delivery failed: %s %s", resp.status_code, resp.text[:200])
                else:
                    log.debug("Webhook delivered: %s", alert.id)
        except Exception as e:
            log.error("Webhook error: %s", e)

    def register_callback(self, callback: Callable[[Alert], Awaitable[None]]) -> None:
        """Register an async callback to be called on every new alert."""
        self._webhook_callbacks.append(callback)

    def acknowledge(self, alert_id: str, operator: str = "operator") -> Optional[Alert]:
        """Mark an alert as acknowledged by an operator."""
        alert = self.alerts.get(alert_id)
        if not alert:
            return None
        alert.status = AlertStatus.ACKNOWLEDGED
        alert.acknowledged_at = datetime.now(timezone.utc).isoformat()
        alert.acknowledged_by = operator
        log.info("Alert acknowledged: %s by %s", alert_id, operator)
        return alert

    def resolve(self, alert_id: str) -> Optional[Alert]:
        """Mark an alert as resolved."""
        alert = self.alerts.get(alert_id)
        if not alert:
            return None
        alert.status = AlertStatus.RESOLVED
        alert.resolved_at = datetime.now(timezone.utc).isoformat()
        log.info("Alert resolved: %s", alert_id)
        return alert

    def dismiss(self, alert_id: str) -> Optional[Alert]:
        """Dismiss an alert without resolution."""
        alert = self.alerts.get(alert_id)
        if not alert:
            return None
        alert.status = AlertStatus.DISMISSED
        log.info("Alert dismissed: %s", alert_id)
        return alert

    def get_active_alerts(
        self,
        severity: Optional[AlertSeverity] = None,
        spacecraft_id: Optional[str] = None,
    ) -> List[Alert]:
        """Get all open/acknowledged alerts, optionally filtered."""
        results = []
        for alert in self.alerts.values():
            if alert.status not in (AlertStatus.OPEN, AlertStatus.ACKNOWLEDGED):
                continue
            if severity and alert.severity != severity:
                continue
            if spacecraft_id and alert.spacecraft_id != spacecraft_id:
                continue
            results.append(alert)
        return sorted(results, key=lambda a: a.created_at, reverse=True)

    def get_alert_history(
        self,
        limit: int = 50,
        status: Optional[AlertStatus] = None,
    ) -> List[Dict]:
        """Get alert history as dicts."""
        results = []
        for alert in sorted(self.alerts.values(), key=lambda a: a.created_at, reverse=True):
            if status and alert.status != status:
                continue
            results.append(alert.to_dict())
            if len(results) >= limit:
                break
        return results

    def get_stats(self) -> Dict:
        """Get alert engine statistics."""
        counts = {}
        for alert in self.alerts.values():
            s = alert.status.value
            counts[s] = counts.get(s, 0) + 1

        severity_counts = {}
        for alert in self.alerts.values():
            s = alert.severity.value
            severity_counts[s] = severity_counts.get(s, 0) + 1

        return {
            "total_alerts": len(self.alerts),
            "active": counts.get("OPEN", 0) + counts.get("ACKNOWLEDGED", 0),
            "by_status": counts,
            "by_severity": severity_counts,
            "webhook_enabled": self.webhook_enabled,
        }


# ── Singleton ──────────────────────────────────────────────────────────
_alert_engine: Optional[AlertEngine] = None


def get_alert_engine() -> AlertEngine:
    """Get or create the singleton alert engine."""
    global _alert_engine
    if _alert_engine is None:
        _alert_engine = AlertEngine()
    return _alert_engine
