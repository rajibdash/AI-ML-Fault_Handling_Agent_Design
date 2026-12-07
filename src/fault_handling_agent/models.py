#!/usr/bin/env python3

"""
Author: Rajib Dash
Core information entities of the fault handling domain.

This module defines the data that flows through a Fault Handling Agent (FH Agent). It
follows the terminology of "Fault Handling Agent Architecture and its Application"
(chapter 2.2) and the Three Universe Model (chapter 4.2):

* Resource universe  - a `Fault` shows at an `ObservationPoint` and is described by an
  `AbnormalCondition` (which a filter may turn into a Permanent Abnormal Condition).
* Logical universe   - the Fault is manifested inside the System as an `Error`.
* External universe  - an Error the System cannot recover from reaches the System's
  border as a `SystemFailure` (or one of its specializations, see `ReportClass`) and
  changes the System's `ExternalState`.

The chain of processing steps from the Observation Point to the System Failure is a
`FaultThread`.

All classes here are plain data holders; the behaviour lives in `stereotypes.py`
(the seven functional Stereotypes) and `agent_system.py` (the FH Agent and the System).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set
import time
import uuid


# --- ITU-T X.731 State Model (Section 5.7.2 & 5.7.3) ---
class OperationalState(Enum):
    """
    Operational state attribute of the External State (ITU-T X.731).

    ENABLED:  the System is partly or fully operable and available for use.
    DISABLED: the System is totally inoperable and cannot provide any of its Services.
    """
    ENABLED = "enabled"
    DISABLED = "disabled"


class AvailabilityStatus(Enum):
    """
    Availability status attribute of the External State (ITU-T X.731). It qualifies the
    operational state and is set-valued, i.e. several values can apply at once.

    DEGRADED:  the System is operable, but with lower capacity or functionality than specified.
    DEPENDENT: the System cannot perform because a System it depends on is disabled.
    FAILED:    the System itself has exhibited a Failure and is not operable.
    """
    DEGRADED = "degraded"
    DEPENDENT = "dependent"
    FAILED = "failed"


@dataclass
class ExternalState:
    """
    External State of a System: [operational state, availability status] (Section 5.7.3).

    It is the part of a System's state that tells other Systems whether the System can
    deliver its Services. A Depender observes the External State of its Dependees.

    Attributes:
        operational_state: whether the System is operable at all.
        availability_status: set of qualifications of the operational state.
    """
    operational_state: OperationalState = OperationalState.ENABLED
    availability_status: Set[AvailabilityStatus] = field(default_factory=set)

    def is_operational(self) -> bool:
        """Returns True if the System is enabled (possibly degraded)."""
        return self.operational_state == OperationalState.ENABLED

    def is_valid(self) -> bool:
        """
        Returns True if the value is one of the six External State values the
        specification allows (Section 5.7.3, Table 3):

            Enabled  {}                     Disabled {dependent}
            Enabled  {degraded}             Disabled {dependent, failed}
                                            Disabled {degraded, failed}
                                            Disabled {failed}
        """
        status = self.availability_status
        if self.operational_state == OperationalState.ENABLED:
            return status in (set(), {AvailabilityStatus.DEGRADED})
        return status in (
            {AvailabilityStatus.DEPENDENT},
            {AvailabilityStatus.DEPENDENT, AvailabilityStatus.FAILED},
            {AvailabilityStatus.DEGRADED, AvailabilityStatus.FAILED},
            {AvailabilityStatus.FAILED},
        )

    def to_dict(self) -> Dict[str, Any]:
        """Returns the state as plain values, e.g. for a State Notification or JSON."""
        return {
            "operational_state": self.operational_state.value,
            "availability_status": sorted(s.value for s in self.availability_status)
        }


# Error Types a Depender manifests from the External State of its Dependees (Appendix B)
LOWER_LAYER_SERVICE_FAULT = "LowerLayerServiceFault"        # the Dependees do not deliver their Service
LOWER_LAYER_SERVICE_DEGRADED = "LowerLayerServiceDegraded"  # some of several redundant Dependees do not


# --- Three Universe Entities: Fault, Error, Failure (Section 2.2 & 4.2) ---
class FaultState(Enum):
    """
    State of a Fault at an Observation Point (Section 2.2.16).

    DORMANT: the Observation Point behaves as expected.
    ACTIVE:  the Observation Point exposes a misbehaviour.
    """
    DORMANT = "dormant"
    ACTIVE = "active"


@dataclass
class ObservationPoint:
    """
    Source of information where an FH Agent may observe an Abnormal Condition
    (Section 2.2.29 and 5.4.1), e.g. a hardware register, a counter, a heartbeat
    interval, or the External State or an Alarm of another System.

    Attributes:
        op_id: identity of the Observation Point within its FH Agent.
        resource_id: the resource/function instance the Observation Point belongs to.
            An Error detected here names this instance as the failed entity.
        metric_name: what is observed, e.g. "los_bits" or "heartbeat_timeout".
        current_value: the latest observed value.
        fault_state: ACTIVE while any condition detection function judges the value
            as abnormal. It is maintained by the condition detection Stereotype.
        is_external: True if the Observation Point belongs to another System that
            this System depends on or supervises (Figure 18).
    """
    op_id: str
    resource_id: str
    metric_name: str
    current_value: Any = None
    fault_state: FaultState = FaultState.DORMANT
    is_external: bool = False  # True if observing a Dependee System


@dataclass
class AbnormalCondition:
    """
    A deviation from the normal behaviour of an Observation Point (Section 2.2.1).

    An Abnormal Condition is "set" when the Fault becomes active and "reset" when it
    becomes dormant again; a set followed by a reset is one Abnormal Condition Cycle
    (Section 2.2.2). A filter marks it as permanent when it is stable enough to act on
    (Permanent Abnormal Condition, Section 2.2.32).

    Attributes:
        ac_id: identity of this set or reset event.
        op_id: the Observation Point where the condition was detected.
        resource_id: the resource/function instance that is the home of the Observation Point.
        condition_type: what is abnormal, e.g. "LOS" or "SCTPTimeout".
        is_active: True for a set, False for a reset.
        timestamp: when the condition was set or reset (seconds since the epoch).
        is_permanent: True once a filter has declared the condition permanent.
    """
    ac_id: str
    op_id: str
    resource_id: str
    condition_type: str
    is_active: bool
    timestamp: float = field(default_factory=time.time)
    is_permanent: bool = False


class ErrorPrevalence(Enum):
    """State of an Error (Section 2.2.11): it is either at hand (PREVALENT) or not."""
    PREVALENT = "prevalent"
    NOT_PREVALENT = "not_prevalent"


@dataclass
class Error:
    """
    The System's internal manifestation of a Fault (Section 2.2.11 and 5.4.3).

    Attributes:
        error_id: identity of this Error instance.
        error_type: why a component has failed, independent of which instance it is
            (Section 2.2.12), e.g. "EthernetLinkFailure".
        failed_entity: the resource/component/function instance that failed.
        state: PREVALENT while the Error is at hand.
        time_of_appearance: when the Error became prevalent.
        is_root_cause: False if the Error is a consequence of another Error, e.g. after
            a correlation function replaced it by a Root Cause Error (Section 2.2.36).
        metadata: additional information, e.g. the correlation rule that generated the Error.
    """
    error_id: str
    error_type: str
    failed_entity: str
    state: ErrorPrevalence = ErrorPrevalence.PREVALENT
    time_of_appearance: float = field(default_factory=time.time)
    is_root_cause: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


class AlarmState(Enum):
    """
    Where an Alarm is in its life cycle (Section 2.2.5, Figure 2).

    The Managed System moves an Alarm between RAISED (disturbance present) and CEASED
    (disturbance gone). The Managing System additionally records that the operator has
    ACKNOWLEDGED the Alarm and CLEARED it after the Corrective Action.
    """
    RAISED = "raised"
    CEASED = "ceased"
    ACKNOWLEDGED = "acknowledged"
    CLEARED = "cleared"


class Severity(Enum):
    """Perceived severity of an Alarm (ITU-T X.733; Section 5.4.7, Table 2)."""
    WARNING = "warning"
    MINOR = "minor"
    MAJOR = "major"
    CRITICAL = "critical"


class ReportClass(Enum):
    """
    Class of report the reporting Stereotype creates (Section 5.4.7).

    SYSTEM_FAILURE:  general report of a Failure to depending Systems (the base class).
    SERVICE_FAILURE: a Service delivery has failed, reported to the consumers of the Service.
    SERVICE_ALARM:   a failed Service, reported to a Managing System for service management.
    RESOURCE_ALARM:  a faulty resource/function, reported to a Managing System to
                     trigger a Corrective Action.
    """
    SYSTEM_FAILURE = "system_failure"
    SERVICE_FAILURE = "service_failure"
    SERVICE_ALARM = "service_alarm"
    RESOURCE_ALARM = "resource_alarm"


class ServiceState(Enum):
    """State of a Service as conveyed by a Service Failure (Section 5.4.7, Table 2)."""
    OPERATIONAL = "operational"
    DEGRADED = "degraded"
    FAILED = "failed"


class RecoveryType(Enum):
    """
    The four main types of atomic recovery procedures (Section 5.9).

    DISABLE:     stop using a faulty resource/function (and activate a replacement if it is critical).
    RECONFIGURE: change how a partly faulty resource/function is configured or used.
    RESET:       force a defined state on a resource/function that is stuck.
    ADJUST:      correct the output of a faulty resource/function, e.g. by an error correcting code.
    """
    DISABLE = "disable"
    RECONFIGURE = "reconfigure"
    RESET = "reset"
    ADJUST = "adjust"


@dataclass
class SystemFailure:
    """
    Information entity that describes a Failure at the System's border (Section 2.2.46)
    and base class of all reports (Section 5.4.7, Table 2). `report_class` tells which
    specialization it is: System Failure, Service Failure, Service Alarm or Resource Alarm.

    Attributes:
        failure_id: identity of the report.
        failure_type: type of Failure as defined by the System's Information Model.
            For an Alarm this is the Alarm Type (Section 2.2.6).
        failed_entity: the failed resource/service/function instance. For an Alarm this
            is the Managed Object reference.
        raise_time: when the Failure occurred.
        cease_time: when the Failure ceased; None while it is raised.
        is_service_failure: True if a Service is affected (Service Failure/Service Alarm).
        is_alarm: True if the report is destined for a Managing System.
        alarm_state: position in the life cycle of Figure 2.
        severity: perceived severity.
        related_entities: instances related to the report, e.g. the resources whose
            Errors a Root Cause Error replaced.
        assisted_recovery_info: what a partial recovery achieved, to assist the next
            System in the recovery chain (Section 5.9.3).
        report_class: the class of report.
        error_type: the Error Type the report was created from. It differs from
            `failure_type` when the reporting Stereotype translates Error Types to the
            types of the external Information Model.
        service_state: state of the affected Service, for service reports.
        service_degradation_level: fraction of the Service that is lost (0..1), for
            Service Alarms; corresponds to SLA levels.
        corrective_action: the action that recovers from the Failure (Section 2.2.10).
    """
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
    report_class: ReportClass = ReportClass.SYSTEM_FAILURE
    error_type: str = ""
    service_state: Optional[ServiceState] = None
    service_degradation_level: Optional[float] = None
    corrective_action: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Returns the report as plain values, e.g. for a Notification, a log record or JSON."""
        return {
            "failure_id": self.failure_id,
            "failure_type": self.failure_type,
            "failed_entity": self.failed_entity,
            "report_class": self.report_class.value,
            "alarm_state": self.alarm_state.value,
            "severity": self.severity.value,
            "raise_time": self.raise_time,
            "cease_time": self.cease_time,
            "is_service_failure": self.is_service_failure,
            "is_alarm": self.is_alarm,
            "related_entities": list(self.related_entities),
            "assisted_recovery_info": self.assisted_recovery_info,
            "error_type": self.error_type,
            "service_state": self.service_state.value if self.service_state else None,
            "service_degradation_level": self.service_degradation_level,
            "corrective_action": self.corrective_action
        }


@dataclass
class FaultThread:
    """
    Record of the processing steps the FH Agent carried out after a Fault became active
    or dormant (Section 2.2.19 and 5.2). Fault Threads normally come in a raise/clear pair.

    Attributes:
        thread_id: identity of the Fault Thread.
        timestamp: time of the condition that started the thread.
        system_id: the System whose FH Agent executed the thread.
        op_id: the Observation Point where the thread started.
        is_raise: True for a raise thread (Fault activated), False for a clear thread.
        steps_executed: the Stereotypes that processed the thread, in order, with their outcome.
        resulting_error: the Error manifested or ceased by the thread.
        resulting_failure: the last System Failure raised or ceased by the thread, if any.
        suppressed: True if the suppression Stereotype stopped the thread.
        recovered: True if the recovery Stereotype removed the Error.
        recovery_actions: names of the recovery procedures tried, in order.
        recovery_action_used: the last recovery procedure tried (the successful one if `recovered`).
    """
    thread_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float = field(default_factory=time.time)  # time of the triggering condition
    system_id: str = ""
    op_id: str = ""
    is_raise: bool = True
    steps_executed: List[str] = field(default_factory=list)
    resulting_error: Optional[Error] = None
    resulting_failure: Optional[SystemFailure] = None
    suppressed: bool = False
    recovered: bool = False
    recovery_actions: List[str] = field(default_factory=list)  # procedures tried, in order
    recovery_action_used: Optional[str] = None  # last procedure tried
