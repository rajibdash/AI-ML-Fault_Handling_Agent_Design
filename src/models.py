#!/usr/bin/env python3

"""
Module defining the core models for fault handling
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set
import time
import uuid


# --- ITU-T X.731 State Model (Section 5.7.2 & 5.7.3) ---
class OperationalState(Enum):
    ENABLED = "enabled"
    DISABLED = "disabled"

class AvailabilityStatus(Enum):
    DEGRADED = "degraded"
    DEPENDENT = "dependent"
    FAILED = "failed"

@dataclass
class ExternalState:
    operational_state: OperationalState = OperationalState.ENABLED
    availability_status: Set[AvailabilityStatus] = field(default_factory=set)

    def is_operational(self) -> bool:
        return self.operational_state == OperationalState.ENABLED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operational_state": self.operational_state.value,
            "availability_status": [s.value for s in self.availability_status]
        }

# --- Three Universe Entities: Fault, Error, Failure (Section 2.2 & 4.2) ---
class FaultState(Enum):
    DORMANT = "dormant"
    ACTIVE = "active"

@dataclass
class ObservationPoint:
    op_id: str
    resource_id: str
    metric_name: str
    current_value: Any = None
    fault_state: FaultState = FaultState.DORMANT
    is_external: bool = False  # True if observing a Dependee System

@dataclass
class AbnormalCondition:
    ac_id: str
    op_id: str
    resource_id: str
    condition_type: str
    is_active: bool
    timestamp: float = field(default_factory=time.time)
    is_permanent: bool = False

class ErrorPrevalence(Enum):
    PREVALENT = "prevalent"
    NOT_PREVALENT = "not_prevalent"

@dataclass
class Error:
    error_id: str
    error_type: str
    failed_entity: str
    state: ErrorPrevalence = ErrorPrevalence.PREVALENT
    time_of_appearance: float = field(default_factory=time.time)
    is_root_cause: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

class AlarmState(Enum):
    RAISED = "raised"
    CEASED = "ceased"
    ACKNOWLEDGED = "acknowledged"
    CLEARED = "cleared"

class Severity(Enum):
    WARNING = "warning"
    MINOR = "minor"
    MAJOR = "major"
    CRITICAL = "critical"

@dataclass
class SystemFailure:
    failure_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    failure_type: str = ""
    failed_entity: str = ""
    raise_time: float = field(default_factory=time.time)
    cease_time: Optional[float] = None
    is_service_failure: bool = False
    is_alarm: bool = False
    alarm_state: AlarmState = AlarmState.RAISED
    severity: Severity = Severity.MAJOR
    related_entities: List[str] = field(default_factory=list)
    assisted_recovery_info: Optional[Dict[str, Any]] = None  # Section 5.9.3

@dataclass
class FaultThread:
    thread_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    system_id: str = ""
    op_id: str = ""
    is_raise: bool = True
    steps_executed: List[str] = field(default_factory=list)
    resulting_error: Optional[Error] = None
    resulting_failure: Optional[SystemFailure] = None
    suppressed: bool = False
    recovered: bool = False
