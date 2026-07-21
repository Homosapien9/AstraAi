"""Multi-spacecraft management for Astra AI.

Tracks state for multiple spacecraft, supports operator notes,
and cross-spacecraft comparison.
"""

from enum import Enum
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from backend.config.logging import get_logger

logger = get_logger("multi_spacecraft")


class SpacecraftStatus(str, Enum):
    ACTIVE = "ACTIVE"
    STANDBY = "STANDBY"
    MAINTENANCE = "MAINTENANCE"
    LOST = "LOST"
    COMPLETED = "COMPLETED"


class OperatorActionType(str, Enum):
    NOTE = "NOTE"
    COMMAND = "COMMAND"
    ALERT_ACKNOWLEDGE = "ALERT_ACKNOWLEDGE"
    PARAMETER_OVERRIDE = "PARAMETER_OVERRIDE"
    MODE_CHANGE = "MODE_CHANGE"
    SYSTEM_RESET = "SYSTEM_RESET"


@dataclass
class OperatorNote:
    id: str
    spacecraft_id: str
    action_type: OperatorActionType
    message: str
    operator: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SpacecraftState:
    id: str
    name: str
    status: SpacecraftStatus = SpacecraftStatus.ACTIVE
    mission_phase: str = "CRUISE"
    operator_notes: List[OperatorNote] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status.value,
            "mission_phase": self.mission_phase,
            "operator_notes": [
                {
                    "id": n.id,
                    "action_type": n.action_type.value,
                    "message": n.message,
                    "operator": n.operator,
                    "timestamp": n.timestamp,
                }
                for n in self.operator_notes[-20:]  # Last 20 notes
            ],
            "note_count": len(self.operator_notes),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class MultiSpacecraftManager:
    """Manages state across multiple spacecraft."""

    def __init__(self, default_id: str = "CHANDRAYAAN-3"):
        self._default_id = default_id
        self._spacecraft: Dict[str, SpacecraftState] = {}
        self._active_id: Optional[str] = None

        # Create default spacecraft
        self.get_or_create(default_id, name=default_id)

    def get_or_create(
        self,
        spacecraft_id: str,
        name: Optional[str] = None,
    ) -> SpacecraftState:
        """Get existing spacecraft or create a new one."""
        if spacecraft_id in self._spacecraft:
            return self._spacecraft[spacecraft_id]

        sc = SpacecraftState(
            id=spacecraft_id,
            name=name or spacecraft_id,
        )
        self._spacecraft[spacecraft_id] = sc
        if self._active_id is None:
            self._active_id = spacecraft_id
        logger.info("Spacecraft created", extra={"id": spacecraft_id, "sc_name": sc.name})
        return sc

    def get(self, spacecraft_id: str) -> Optional[SpacecraftState]:
        return self._spacecraft.get(spacecraft_id)

    def remove(self, spacecraft_id: str) -> bool:
        if spacecraft_id in self._spacecraft:
            del self._spacecraft[spacecraft_id]
            if self._active_id == spacecraft_id:
                self._active_id = next(iter(self._spacecraft.keys())) if self._spacecraft else None
            return True
        return False

    def set_active(self, spacecraft_id: str) -> Optional[SpacecraftState]:
        sc = self.get(spacecraft_id)
        if sc:
            self._active_id = spacecraft_id
        return sc

    def get_active(self) -> Optional[SpacecraftState]:
        if self._active_id:
            return self.get(self._active_id)
        return None

    def update_status(self, spacecraft_id: str, status: SpacecraftStatus) -> Optional[SpacecraftState]:
        sc = self.get(spacecraft_id)
        if sc:
            sc.status = status
            sc.updated_at = datetime.now(timezone.utc).isoformat()
        return sc

    def update_phase(self, spacecraft_id: str, phase: str) -> Optional[SpacecraftState]:
        sc = self.get(spacecraft_id)
        if sc:
            sc.mission_phase = phase
            sc.updated_at = datetime.now(timezone.utc).isoformat()
        return sc

    def add_operator_note(
        self,
        spacecraft_id: str,
        action_type: OperatorActionType,
        message: str,
        operator: str = "system",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[OperatorNote]:
        sc = self.get(spacecraft_id)
        if not sc:
            return None

        note = OperatorNote(
            id=f"note-{len(sc.operator_notes) + 1}-{datetime.now(timezone.utc).timestamp():.0f}",
            spacecraft_id=spacecraft_id,
            action_type=action_type,
            message=message,
            operator=operator,
            metadata=metadata or {},
        )
        sc.operator_notes.append(note)
        sc.updated_at = datetime.now(timezone.utc).isoformat()
        return note

    def compare_spacecraft(self, ids: List[str]) -> Dict[str, Any]:
        """Compare multiple spacecraft side by side."""
        result = {"spacecraft": {}, "common_metrics": {}}
        for sid in ids:
            sc = self.get(sid)
            if sc:
                result["spacecraft"][sid] = sc.to_dict()
        result["count"] = len(result["spacecraft"])
        return result

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all managed spacecraft."""
        spacecraft_list = [sc.to_dict() for sc in self._spacecraft.values()]
        active = sum(1 for sc in self._spacecraft.values() if sc.status == SpacecraftStatus.ACTIVE)

        return {
            "total": len(spacecraft_list),
            "active": active,
            "active_id": self._active_id,
            "spacecraft": spacecraft_list,
        }


# Module-level singleton
_SPACECRAFT_MANAGER: Optional[MultiSpacecraftManager] = None


def get_spacecraft_manager(default_id: str = "CHANDRAYAAN-3") -> MultiSpacecraftManager:
    """Get or create the singleton MultiSpacecraftManager."""
    global _SPACECRAFT_MANAGER
    if _SPACECRAFT_MANAGER is None:
        _SPACECRAFT_MANAGER = MultiSpacecraftManager(default_id=default_id)
    return _SPACECRAFT_MANAGER
