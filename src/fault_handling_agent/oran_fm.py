#!/usr/bin/env python3

"""
Author: Rajib Dash
O-RAN fault management of an O-RU: alarm list and alarm notifications of the M-Plane.

Where this fits
---------------
Inside an O-RAN Radio Unit (O-RU) every system function (fan supervision, port
transceiver, synchronisation, ...) has its own Fault Handling Agent that detects its
faults, manifests Errors, suppresses, correlates, tries to recover (e.g. by a reset)
and reports what it could not solve. These reports are the Observation Points of the
O-RU's *Fault Management* function. Fault Management is itself an FH Agent with three
Stereotypes: fault detection (observing the reports), error manifestation (mapping
the report to an alarm) and reporting (the alarm list and the alarm notifications
towards the O-RU Controller over the M-Plane):

    system function FH Agent --System Failure--> O-RU Fault Management
        fault detection -> error manifestation ("mapping of alarm") -> reporting
        -> active-alarm-list / alarm-notif --O-RAN M-Plane--> O-RU Controller

(see docs/Alarm Raise-Cease and Reporting.pdf).

What is implemented
-------------------
The behaviour of the fault management function specified in O-RAN.WG4.TS.MP.0,
clause 11 "Fault management" and Annex A "Common alarm definition", with the
information of the YANG module o-ran-fm (Annex D.2.5):

* `OranAlarm`            one alarm with the leafs of o-ran-fm (fault-id, fault-source,
                         affected-objects, fault-severity, is-cleared, event-time, ...);
                         it is an entry of the alarm lists and the content of <alarm-notif>
* `AlarmDefinition`      a row of an alarm table: how a type of fault is reported
* `COMMON_ALARMS`        the common O-RU alarms of Annex A (fault-id 1 to 45) with their
                         name, possible sources, severities and alarm type
* `antenna_line_source`, `tx_array_carrier_source`, `FAULT_SOURCE_ELEMENTS`
                         how the fault-source of an alarm is named (11.4, Annex A.1)
* `OranFaultManagement`  the fault management function of one O-RU:
    - the active-alarm-list and the optional historical-alarm-list (11.1, 11.6);
    - <alarm-notif> to subscribers when an alarm is added to or removed from the
      active-alarm-list, with a filter on fault-severity (11.2, 11.3); any number of
      clients can subscribe and read the list, also on a shared O-RU (19.8);
    - an alarm is identified by fault-id, fault-source and fault-severity; a change of
      severity adds the new alarm and clears the previous one (11.4);
    - deleting a fault source clears its alarms (11.1, 11.2);
    - alarms of severity WARNING are not kept in the lists (11.1);
    - common and vendor specific fault-id ranges (11.4);
    - a filter per alarm against unreasonably fast toggling (Annex A.1).

Interpretation
--------------
Clause 11.1 excludes alarms of severity WARNING from both alarm lists, and the
subscription example of clause 11.3 filters on fault-severity. This module therefore
sends <alarm-notif> for a WARNING when it is raised and when it is cleared, but never
shows it in a list.

What is not implemented
-----------------------
The NETCONF protocol and the YANG/XML encoding. Alarms are Python objects and
`OranAlarm.to_dict()` gives the leafs under their YANG names; `subscribe`,
`unsubscribe`, `get_active_alarm_list` and `get_historical_alarm_list` stand for the
NETCONF operations create-subscription, close-session and get. Configured
subscriptions towards an Event-Collector (11.5, clause 18) are not included.

`COMMON_ALARMS` holds the identifying columns of the common alarm table only. The
meaning, the start and cancel conditions and the informative actions of each alarm
are in Annex A of the specification and are not reproduced here.
"""

from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Set, Tuple
import time

from .agent_system import SystemNode
from .information_model import FailureNotification, Notification
from .models import AlarmState, ObservationPoint, Severity
from .stereotypes import BaseFilter, ConditionDetection

# fault-id is a uint16; ids from 1000 on are vendor specific, lower ids are common (Annex A)
MAX_FAULT_ID = 65535
VENDOR_SPECIFIC_FAULT_ID_MIN = 1000


class FaultSeverity(Enum):
    """
    Severity of an alarm (o-ran-fm leaf fault-severity; ITU-T X.733).

    CRITICAL: the sub-unit the alarm is about does not work and cannot be used.
    MAJOR:    the sub-unit is degraded; it can be used but its performance may be reduced.
    MINOR:    the sub-unit is still working.
    WARNING:  information only; such alarms are not kept in the alarm lists.
    """
    CRITICAL = "CRITICAL"
    MAJOR = "MAJOR"
    MINOR = "MINOR"
    WARNING = "WARNING"


class AlarmType(Enum):
    """Type of an alarm (o-ran-fm leaf alarm-type), as used in the common alarm table of Annex A."""
    COMMUNICATIONS_ALARM = "COMMUNICATIONS-ALARM"
    PROCESSING_ERROR_ALARM = "PROCESSING-ERROR-ALARM"
    ENVIRONMENTAL_ALARM = "ENVIRONMENTAL-ALARM"
    QUALITY_OF_SERVICE_ALARM = "QUALITY-OF-SERVICE-ALARM"
    EQUIPMENT_ALARM = "EQUIPMENT-ALARM"
    SECURITY_SERVICE_OR_MECHANISM_VIOLATION = "SECURITY-SERVICE-OR-MECHANISM-VIOLATION"


# From the most to the least severe; used to choose the closest allowed severity
_SEVERITY_ORDER = [FaultSeverity.CRITICAL, FaultSeverity.MAJOR, FaultSeverity.MINOR, FaultSeverity.WARNING]

# Severity of the FH Agent's reports -> O-RAN fault-severity
_SEVERITY_MAP = {
    Severity.CRITICAL: FaultSeverity.CRITICAL,
    Severity.MAJOR: FaultSeverity.MAJOR,
    Severity.MINOR: FaultSeverity.MINOR,
    Severity.WARNING: FaultSeverity.WARNING,
}


@dataclass
class AffectedObject:
    """
    An element that does not function correctly because of the fault (o-ran-fm list
    affected-objects).

    Attributes:
        name: name of the affected element.
        identifier: optional reference to the element in the data model (an XPath).
    """
    name: str
    identifier: Optional[str] = None


@dataclass
class OranAlarm:
    """
    One alarm with the leafs of the YANG module o-ran-fm. It is used as an entry of the
    active-alarm-list and of the historical-alarm-list, and as the content of an
    <alarm-notif> notification.

    Attributes:
        fault_id: numerical identifier of the type of fault (uint16). Mandatory.
        fault_source: the origin of the alarm, e.g. the name of a fan, a port or a
            module, or an O-RU external resource such as an antenna line. Mandatory.
        fault_severity: severity of the alarm. Mandatory.
        is_cleared: False when the alarm is raised, True when it is cleared. Mandatory.
        event_time: when the alarm was raised or cleared (seconds since the epoch;
            `to_dict` gives it as a date-and-time string). Mandatory.
        affected_objects: elements other than the fault source that do not function
            correctly because of the fault.
        fault_text: textual description of the fault.
        probable_cause, specific_problem, proposed_repair_actions: further optional leafs.
        additional_information: further information as identifier -> information.
        alarm_type: the type of alarm.
        fault_name: name of the fault.
    """
    fault_id: int
    fault_source: str
    fault_severity: FaultSeverity
    is_cleared: bool = False
    event_time: float = field(default_factory=time.time)
    affected_objects: List[AffectedObject] = field(default_factory=list)
    fault_text: Optional[str] = None
    probable_cause: Optional[str] = None
    specific_problem: Optional[str] = None
    proposed_repair_actions: Optional[str] = None
    additional_information: Dict[str, str] = field(default_factory=dict)
    alarm_type: Optional[AlarmType] = None
    fault_name: Optional[str] = None

    @property
    def identity(self) -> Tuple[int, str, FaultSeverity]:
        """What identifies an alarm instance: fault-id, fault-source and fault-severity (11.4)."""
        return self.fault_id, self.fault_source, self.fault_severity

    def to_dict(self) -> Dict[str, Any]:
        """
        Returns the alarm with the leaf names of o-ran-fm. The five mandatory leafs
        are always present; optional leafs only if they have a value. `event-time` is
        a date-and-time string in UTC.
        """
        event_time = datetime.fromtimestamp(self.event_time, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        leafs: Dict[str, Any] = {
            "fault-id": self.fault_id,
            "fault-source": self.fault_source,
            "fault-severity": self.fault_severity.value,
            "is-cleared": self.is_cleared,
            "event-time": event_time
        }
        if self.affected_objects:
            leafs["affected-objects"] = [
                {"name": obj.name, **({"identifier": obj.identifier} if obj.identifier else {})}
                for obj in self.affected_objects
            ]
        optional = {
            "fault-text": self.fault_text,
            "probable-cause": self.probable_cause,
            "specific-problem": self.specific_problem,
            "proposed-repair-actions": self.proposed_repair_actions,
            "alarm-type": self.alarm_type.value if self.alarm_type else None,
            "fault-name": self.fault_name
        }
        leafs.update({name: value for name, value in optional.items() if value is not None})
        if self.additional_information:
            leafs["additional-information"] = [
                {"identifier": identifier, "information": information}
                for identifier, information in sorted(self.additional_information.items())
            ]
        return leafs


@dataclass(frozen=True)
class AlarmDefinition:
    """
    A row of an alarm table (Annex A): how one type of fault is reported as an alarm.

    Attributes:
        fault_id: numerical identifier of the fault type. Ids below 1000 are common
            alarms defined by the specification, ids from 1000 to 65535 are vendor specific.
        fault_name: name of the fault.
        fault_severity: a fixed severity for the alarm. If None, the severity comes
            from the System Failure that caused the alarm (see `severity_for`).
        alarm_type: the type of alarm.
        meaning: high level description of the alarm; reported as fault-text.
        proposed_repair_actions: what the operator can do about it.
        sources: the possible sources of the alarm, as described in the alarm table
            (e.g. "Module", "Antenna line"). Informative.
        severities: the severities the alarm may be reported with; empty if any
            severity is allowed.
    """
    fault_id: int
    fault_name: str
    fault_severity: Optional[FaultSeverity] = None
    alarm_type: Optional[AlarmType] = None
    meaning: Optional[str] = None
    proposed_repair_actions: Optional[str] = None
    sources: str = ""
    severities: Tuple[FaultSeverity, ...] = ()

    def __post_init__(self):
        """Checks that the fault-id is a uint16 and that a fixed severity is an allowed one."""
        if not 0 <= self.fault_id <= MAX_FAULT_ID:
            raise ValueError(f"fault-id {self.fault_id} is not in the range 0..{MAX_FAULT_ID}")
        if self.fault_severity and self.severities and self.fault_severity not in self.severities:
            raise ValueError(
                f"fault-id {self.fault_id} cannot be reported with severity {self.fault_severity.value}"
            )

    @property
    def is_vendor_specific(self) -> bool:
        """True if the fault-id is in the vendor specific range [1000 .. 65535]."""
        return self.fault_id >= VENDOR_SPECIFIC_FAULT_ID_MIN

    def severity_for(self, reported: Optional[FaultSeverity] = None) -> FaultSeverity:
        """
        Returns the severity to report the alarm with.

        * A fixed `fault_severity` always wins.
        * Otherwise the reported severity is used if the alarm table allows it.
        * If it is not allowed, the closest allowed severity is used; of two equally
          close ones the more severe.

        Args:
            reported: the severity of the System Failure that caused the alarm.

        Raises:
            ValueError: no severity was reported and the definition allows more than one.
        """
        if self.fault_severity is not None:
            return self.fault_severity
        if len(self.severities) == 1:
            return self.severities[0]
        if reported is None:
            raise ValueError(f"fault-id {self.fault_id} needs a severity")
        if not self.severities or reported in self.severities:
            return reported
        rank = _SEVERITY_ORDER.index(reported)
        return min(self.severities, key=lambda s: (abs(_SEVERITY_ORDER.index(s) - rank), _SEVERITY_ORDER.index(s)))


# The common O-RU alarms of Annex A: fault-id, name, possible sources, severities, alarm type.
# Only these identifying columns are held here; the meaning, the start and cancel
# conditions and the informative actions of each alarm are in the specification.
_COMMON_ALARM_ROWS: Tuple[Tuple[int, str, str, str, str], ...] = (
    (1, "Unit temperature is high", "Module", "MAJOR MINOR", "ENVIRONMENTAL-ALARM"),
    (2, "Unit dangerously overheating", "Module", "CRITICAL", "ENVIRONMENTAL-ALARM"),
    (3, "Ambient temperature violation", "Module", "MINOR", "ENVIRONMENTAL-ALARM"),
    (4, "Temperature too low", "Module", "CRITICAL MINOR", "ENVIRONMENTAL-ALARM"),
    (5, "Cooling fan broken", "Fan supervision", "CRITICAL MAJOR", "EQUIPMENT-ALARM"),
    (6, "No fan detected", "Fan supervision", "MINOR", "EQUIPMENT-ALARM"),
    (7, "Tuning failure", "Antenna line", "CRITICAL", "EQUIPMENT-ALARM"),
    (8, "Filter unit faulty", "Antenna line", "CRITICAL", "EQUIPMENT-ALARM"),
    (9, "Transmission quality deteriorated", "Antenna line", "MAJOR", "QUALITY-OF-SERVICE-ALARM"),
    (10, "RF Module overvoltage protection faulty", "Module", "MINOR", "EQUIPMENT-ALARM"),
    (11, "Configuring failed", "Module", "CRITICAL", "PROCESSING-ERROR-ALARM"),
    (12, "Critical file not found", "Module", "CRITICAL", "PROCESSING-ERROR-ALARM"),
    (13, "File not found", "Module", "MAJOR", "PROCESSING-ERROR-ALARM"),
    (14, "Configuration file corrupted", "Module or antenna line", "MAJOR", "PROCESSING-ERROR-ALARM"),
    (15, "Unit out of order", "Module", "CRITICAL", "EQUIPMENT-ALARM"),
    (16, "Unit unidentified", "Module", "MAJOR", "PROCESSING-ERROR-ALARM"),
    (17, "No external sync source", "Module", "MAJOR", "EQUIPMENT-ALARM"),
    (18, "Synchronisation Error", "Module", "CRITICAL", "EQUIPMENT-ALARM"),
    (19, "TX out of order", "Antenna line", "CRITICAL", "EQUIPMENT-ALARM"),
    (20, "RX out of order", "Antenna line", "CRITICAL", "EQUIPMENT-ALARM"),
    (21, "Increased BER detected on the optical connection", "Module", "MAJOR", "QUALITY-OF-SERVICE-ALARM"),
    (22, "Post-test failed", "Module", "CRITICAL", "PROCESSING-ERROR-ALARM"),
    (23, "FPGA SW update failed", "Module", "MAJOR", "PROCESSING-ERROR-ALARM"),
    (24, "Unit blocked", "Module", "CRITICAL", "EQUIPMENT-ALARM"),
    (25, "Reset Requested", "Module", "CRITICAL", "EQUIPMENT-ALARM"),
    (26, "Power Supply Faulty", "Module", "CRITICAL MAJOR MINOR", "EQUIPMENT-ALARM"),
    (27, "Power Amplifier faulty", "Tx-array and/or antenna line", "CRITICAL MAJOR", "EQUIPMENT-ALARM"),
    (28, "C/U-plane logical Connection faulty", "processing-element", "MAJOR", "COMMUNICATIONS-ALARM"),
    (29, "Transceiver Fault", "Module or port transceiver", "CRITICAL", "EQUIPMENT-ALARM"),
    (30, "Interface Fault", "Module", "CRITICAL MAJOR", "EQUIPMENT-ALARM"),
    (31, "Unexpected C/U-plane message content fault", "Low-level tx or rx endpoint", "MAJOR MINOR WARNING", "COMMUNICATIONS-ALARM"),
    (32, "Triggering failure of antenna calibration", "Module", "CRITICAL MAJOR", "PROCESSING-ERROR-ALARM"),
    (33, "Dying Gasp", "Module", "CRITICAL", "EQUIPMENT-ALARM"),
    (34, "Clock source failure", "Module", "CRITICAL", "EQUIPMENT-ALARM"),
    (35, "Lost O-DU ID based Supervision", "odu-id", "MAJOR", "COMMUNICATIONS-ALARM"),
    (36, "Rx Signal quality deteriorated", "Antenna line", "MAJOR", "QUALITY-OF-SERVICE-ALARM"),
    (37, "High IQ Power", "Tx-array-carrier per antenna line", "CRITICAL MAJOR", "COMMUNICATIONS-ALARM"),
    (38, "VSWR high", "Antenna line or Connector", "MAJOR MINOR", "EQUIPMENT-ALARM"),
    (39, "Certificate About to Expire", "Module", "CRITICAL MAJOR MINOR", "SECURITY-SERVICE-OR-MECHANISM-VIOLATION"),
    (40, "Certificate Expired", "Module", "CRITICAL", "SECURITY-SERVICE-OR-MECHANISM-VIOLATION"),
    (41, "Generic Hardware Failure", "Module or component", "CRITICAL MAJOR MINOR", "EQUIPMENT-ALARM"),
    (42, "Certificate Re-issuance Failed", "Module", "CRITICAL", "SECURITY-SERVICE-OR-MECHANISM-VIOLATION"),
    (43, "CRL connection failure", "Module", "CRITICAL", "SECURITY-SERVICE-OR-MECHANISM-VIOLATION"),
    (44, "CRL past nextUpdate", "Module", "CRITICAL", "SECURITY-SERVICE-OR-MECHANISM-VIOLATION"),
    (45, "Abnormally High Unit Temperature", "Module", "CRITICAL MAJOR MINOR", "EQUIPMENT-ALARM"),
)

COMMON_ALARMS: Dict[int, AlarmDefinition] = {
    fault_id: AlarmDefinition(
        fault_id, name, alarm_type=AlarmType(alarm_type), sources=sources,
        severities=tuple(FaultSeverity(severity) for severity in severities.split())
    )
    for fault_id, name, sources, severities, alarm_type in _COMMON_ALARM_ROWS
}


def common_alarm(fault_id: int) -> AlarmDefinition:
    """
    Returns the definition of a common O-RU alarm of Annex A.

    Raises:
        KeyError: `fault_id` is not a common alarm.
    """
    if fault_id not in COMMON_ALARMS:
        raise KeyError(f"fault-id {fault_id} is not a common O-RU alarm")
    return COMMON_ALARMS[fault_id]


# --- Naming of the fault-source (11.4, Annex A.1) ---
# A fault source inside the O-RU is named after the element of the data model it is.
# Kind of source -> the leaf that holds its name, as listed in Annex A.1.
FAULT_SOURCE_ELEMENTS: Dict[str, str] = {
    "Module": "hardware/component/o-ran-name",
    "Fan supervision": "fan-tray/fan-state/name",
    "GNSS": "sync/gnss-status/name",
    "External input": "external-io/input/name",
    "External output": "external-io/output/name",
    "ALD port": "ald-ports-io/ald-port/name",
    "Port transceiver": "port-transceivers/port-transceiver-data/name",
    "Ethernet interface": "interfaces/interface/name",
    "Processing element": "processing-elements/ru-elements/name",
    "Low level tx link": "o-ran-uplane-conf/low-level-tx-links/name",
    "Low level rx link": "o-ran-uplane-conf/low-level-rx-links/name",
    "Tx array": "o-ran-uplane-conf/tx-arrays/name",
    "Rx array": "o-ran-uplane-conf/rx-arrays/name",
    "Tx array carrier": "o-ran-uplane-conf/tx-array-carriers/name",
    "O-DU supervision": "o-ran-supervision/per-odu-monitoring/odu-id",
    "Connector": "hardware/component/name",
    "Component": "hardware/component/name",
}


def antenna_line_source(array_name: str, array_element: int) -> str:
    """
    Returns the fault-source of an antenna line, a resource outside the O-RU:
    "<array name>:<array element>", e.g. "tx-array-1:0".

    Args:
        array_name: name of the tx-array or rx-array.
        array_element: ordinal number of the element within the array (0, 1, ...).

    Raises:
        ValueError: `array_element` is negative.
    """
    if array_element < 0:
        raise ValueError("The array element is an ordinal number starting at 0")
    return f"{array_name}:{array_element}"


def tx_array_carrier_source(array_carrier_name: str, array_name: str, array_element: int) -> str:
    """
    Returns the fault-source of a tx-array-carrier on one antenna line:
    "<array carrier name>/<array name>:<array element>", e.g.
    "tx-array-carrier-1/tx-array-1:0".
    """
    return f"{array_carrier_name}/{antenna_line_source(array_name, array_element)}"


AlarmSubscriber = Callable[[OranAlarm], None]


class OranFaultManagement:
    """
    The fault management function of one O-RU (the NETCONF server side of clause 11).

    It can be driven in two ways:

    * by the FH Agents of the O-RU's system functions: `supervise` makes a type of
      System Failure of a system function an Observation Point of fault management and
      maps it to an alarm (`AlarmDefinition`);
    * directly, with `raise_alarm` and `clear_alarm`.

    Attributes:
        ru_id: identity of the O-RU.
        node: the System of the fault management function. The supervised system
            functions are its sub-Systems; its FH Agent turns their System Failures
            into Errors and reports them, which this class maps to alarms.
        alarm_definitions: the alarm table, by the Error Type the alarm is created from.
        active_alarms: the active-alarm-list.
        notification_log: every <alarm-notif> sent so far, in order.
    """
    def __init__(self, ru_id: str, historical_alarm_list: bool = True, max_historical_alarms: int = 1000):
        """
        Args:
            ru_id: identity of the O-RU.
            historical_alarm_list: True if the O-RU supports the optional
                historical-alarm-list.
            max_historical_alarms: number of cleared alarms kept in the
                historical-alarm-list; the oldest are aged out.
        """
        self.ru_id = ru_id
        self.node = SystemNode(ru_id, is_managed_boundary=True)
        self.alarm_definitions: Dict[str, AlarmDefinition] = {}
        self.active_alarms: List[OranAlarm] = []
        # Raised alarms of severity WARNING: notified, but not part of the alarm lists
        self._warnings: List[OranAlarm] = []
        self.notification_log: List[OranAlarm] = []
        self._historical: Optional[Deque[OranAlarm]] = (
            deque(maxlen=max_historical_alarms) if historical_alarm_list else None
        )
        # (system function id, failure type) -> fault-source reported for it
        self._fault_sources: Dict[Tuple[str, str], str] = {}
        self._subscriptions: Dict[int, Tuple[AlarmSubscriber, Optional[Set[FaultSeverity]]]] = {}
        self._next_subscription_id = 1
        # The reports of the fault management FH Agent are mapped to alarms
        self.node.information_model.subscribe(
            self._on_failure_notification, lambda notification: isinstance(notification, FailureNotification)
        )

    # --- Driven by the FH Agents of the system functions ---
    def supervise(
        self,
        system_function: SystemNode,
        failure_type: str,
        definition: AlarmDefinition,
        fault_source: Optional[str] = None,
        filter_obj: Optional[BaseFilter] = None,
        is_service_impact: bool = False,
        is_degrading: bool = False
    ) -> None:
        """
        Makes a type of System Failure of a system function an Observation Point of
        fault management and defines the alarm it is reported as.

        Args:
            system_function: the System of the system function; it becomes a
                sub-System of the fault management function.
            failure_type: the type of System Failure the system function reports.
            definition: the alarm to report for it.
            fault_source: the fault-source to report; by default the id of the system function.
            filter_obj: a filter that keeps the alarm from toggling unreasonably fast,
                e.g. a time filter (Annex A.1).
            is_service_impact: True if the failure means that the source cannot be
                used; it is then reported as CRITICAL.
            is_degrading: True if the source is still working; it is then reported as
                MINOR. Without either option the failure is reported as MAJOR. In all
                cases the alarm definition has the last word (`AlarmDefinition.severity_for`).

        Raises:
            ValueError: `failure_type` already has a different alarm definition.
        """
        existing = self.alarm_definitions.get(failure_type)
        if existing is not None and existing != definition:
            raise ValueError(f"{failure_type} is already defined as fault-id {existing.fault_id}")
        self.alarm_definitions[failure_type] = definition
        self._fault_sources[(system_function.system_id, failure_type)] = fault_source or system_function.system_id
        if system_function.system_id not in self.node.sub_systems:
            self.node.add_subsystem(system_function)
        self.node.observe_subsystem_failure(
            system_function.system_id, failure_type, error_type=failure_type, filter_obj=filter_obj,
            is_service_impact=is_service_impact, is_degrading=is_degrading
        )

    def poll(self, now: Optional[float] = None) -> None:
        """
        Lets time pass for the filters of the supervised failures, e.g. a time filter
        that keeps an alarm from toggling. Call it periodically.

        Args:
            now: the current time (defaults to now).
        """
        self.node.poll(now)

    def _on_failure_notification(self, notification: Notification) -> None:
        """
        Error manifestation of fault management ("mapping of alarm"): turns a raised or
        ceased report of the fault management FH Agent into an alarm of the alarm table.
        Reports without an alarm definition are not O-RAN alarms and are ignored.
        """
        if not isinstance(notification, FailureNotification):
            return
        failure = notification.failure
        definition = self.alarm_definitions.get(failure["error_type"])
        if definition is None:
            return
        failed_entity: str = failure["failed_entity"]
        fault_source = self._fault_sources.get((failed_entity, failure["error_type"]), failed_entity)
        if failure["alarm_state"] == AlarmState.CEASED.value:
            self.clear_alarm(definition.fault_id, fault_source, event_time=notification.event_time)
            return
        self.raise_alarm(
            fault_id=definition.fault_id,
            fault_source=fault_source,
            fault_severity=definition.severity_for(_SEVERITY_MAP[Severity(failure["severity"])]),
            event_time=notification.event_time,
            affected_objects=[AffectedObject(name) for name in failure["related_entities"]],
            fault_text=definition.meaning,
            proposed_repair_actions=definition.proposed_repair_actions or failure["corrective_action"],
            alarm_type=definition.alarm_type,
            fault_name=definition.fault_name
        )

    # --- Alarm list management (11.1, 11.4, 11.6) ---
    def raise_alarm(
        self,
        fault_id: int,
        fault_source: str,
        fault_severity: FaultSeverity,
        event_time: Optional[float] = None,
        **leafs: Any
    ) -> List[OranAlarm]:
        """
        Raises an alarm.

        * An alarm that is already active with the same fault-id, fault-source and
          fault-severity changes nothing.
        * If an alarm with the same fault-id and fault-source is active with another
          severity, the new alarm is added and the previous one is cleared at the same
          time; subscribers are notified of both.
        * An alarm of severity WARNING is notified but not kept in the alarm lists.
          It replaces and is replaced by other severities in the same way.

        Args:
            fault_id: identifier of the fault type (0..65535).
            fault_source: the origin of the alarm.
            fault_severity: severity of the alarm.
            event_time: when the alarm was raised (defaults to now).
            leafs: further fields of `OranAlarm`, e.g. `fault_text` or `affected_objects`.

        Returns:
            The <alarm-notif> notifications that were issued, the raised alarm first.

        Raises:
            ValueError: the fault-id is not a uint16.
        """
        if not 0 <= fault_id <= MAX_FAULT_ID:
            raise ValueError(f"fault-id {fault_id} is not in the range 0..{MAX_FAULT_ID}")
        event_time = time.time() if event_time is None else event_time
        same_fault = self._raised(fault_id, fault_source)
        if any(a.fault_severity == fault_severity for a in same_fault):
            return []

        alarm = OranAlarm(fault_id, fault_source, fault_severity, is_cleared=False, event_time=event_time, **leafs)
        issued = [alarm]
        (self._warnings if fault_severity == FaultSeverity.WARNING else self.active_alarms).append(alarm)
        # Only one severity of the same fault-id and fault-source can be active at a time
        issued.extend(self._clear(previous, event_time) for previous in same_fault)
        for notification in issued:
            self._notify(notification)
        return issued

    def clear_alarm(self, fault_id: int, fault_source: str, event_time: Optional[float] = None) -> List[OranAlarm]:
        """
        Clears the alarm with this fault-id and fault-source: it is removed from the
        active-alarm-list, added to the historical-alarm-list with is-cleared set, and
        subscribers are notified. A WARNING is only notified as cleared.

        Args:
            fault_id: identifier of the fault type.
            fault_source: the origin of the alarm.
            event_time: when the alarm was cleared (defaults to now).

        Returns:
            The <alarm-notif> notifications that were issued; empty if no such alarm was active.
        """
        event_time = time.time() if event_time is None else event_time
        issued = [self._clear(alarm, event_time) for alarm in self._raised(fault_id, fault_source)]
        for notification in issued:
            self._notify(notification)
        return issued

    def delete_fault_source(self, fault_source: str, event_time: Optional[float] = None) -> List[OranAlarm]:
        """
        Removes all alarms of an element that was deleted. The removal counts as
        clearing: subscribers are notified, so that all clients stay aligned.

        If the element is a supervised system function, its supervision ends as well:
        it reports no further alarms unless it is supervised again.

        Args:
            fault_source: the deleted element.
            event_time: when the element was deleted (defaults to now).

        Returns:
            The <alarm-notif> notifications that were issued.
        """
        event_time = time.time() if event_time is None else event_time
        first_notification = len(self.notification_log)
        # Ending the supervision ceases the reports of the element, which clears their alarms
        for (system_id, failure_type), source in list(self._fault_sources.items()):
            if source != fault_source:
                continue
            self.node.stop_observing_subsystem_failure(system_id, failure_type, event_time)
            del self._fault_sources[(system_id, failure_type)]
            if not any(supervised_id == system_id for supervised_id, _ in self._fault_sources):
                self.node.remove_subsystem(system_id, event_time)
        # Alarms of the element that were raised directly
        for alarm in self.active_alarms + self._warnings:
            if alarm.fault_source == fault_source:
                self._notify(self._clear(alarm, event_time))
        return self.notification_log[first_notification:]

    def _raised(self, fault_id: int, fault_source: str) -> List[OranAlarm]:
        """Returns the raised alarms (of any severity, WARNING included) with this fault-id and fault-source."""
        return [
            alarm for alarm in self.active_alarms + self._warnings
            if (alarm.fault_id, alarm.fault_source) == (fault_id, fault_source)
        ]

    def _clear(self, alarm: OranAlarm, event_time: float) -> OranAlarm:
        """
        Removes a raised alarm and returns it as cleared. An alarm of the
        active-alarm-list is also recorded in the historical-alarm-list; a WARNING is not.
        """
        cleared = replace(alarm, is_cleared=True, event_time=event_time)
        if alarm.fault_severity == FaultSeverity.WARNING:
            self._warnings.remove(alarm)
            return cleared
        self.active_alarms.remove(alarm)
        if self._historical is not None:
            self._historical.append(cleared)
        return cleared

    # --- Reading the lists (the NETCONF get operation) ---
    def get_active_alarm_list(self, severities: Optional[Iterable[FaultSeverity]] = None) -> List[Dict[str, Any]]:
        """
        Returns the active-alarm-list with the leaf names of o-ran-fm. A client should
        read it after it has subscribed, to learn the alarms that were raised before.

        Args:
            severities: return only the alarms of these severities (the filtered get
                of clause 9.1.1, e.g. all CRITICAL alarms); all if omitted.
        """
        wanted = None if severities is None else set(severities)
        return [alarm.to_dict() for alarm in self.active_alarms if wanted is None or alarm.fault_severity in wanted]

    def get_historical_alarm_list(self) -> List[Dict[str, Any]]:
        """
        Returns the historical-alarm-list: the cleared alarms, oldest first.

        Raises:
            RuntimeError: the O-RU does not support the historical-alarm-list.
        """
        if self._historical is None:
            raise RuntimeError("The feature HISTORICAL-ALARM-LIST is not supported")
        return [alarm.to_dict() for alarm in self._historical]

    # --- Alarm notification subscriptions (11.2, 11.3) ---
    def subscribe(
        self,
        callback: AlarmSubscriber,
        severities: Optional[Iterable[FaultSeverity]] = None
    ) -> int:
        """
        Subscribes to <alarm-notif> (the NETCONF operation create-subscription).

        Only changes are notified, not the alarms that are already active; read
        `get_active_alarm_list` after subscribing.

        Args:
            callback: called with every alarm notification that passes the filter.
            severities: the fault severities to receive; all if omitted.

        Returns:
            The subscription id, for `unsubscribe`.
        """
        subscription_id = self._next_subscription_id
        self._next_subscription_id += 1
        self._subscriptions[subscription_id] = (callback, set(severities) if severities is not None else None)
        return subscription_id

    def unsubscribe(self, subscription_id: int) -> None:
        """Terminates a subscription (the client closes its session). Unknown ids are ignored."""
        self._subscriptions.pop(subscription_id, None)

    def _notify(self, alarm: OranAlarm) -> None:
        """Sends an <alarm-notif> to the subscribers whose severity filter the alarm passes."""
        self.notification_log.append(alarm)
        for callback, severities in list(self._subscriptions.values()):
            if severities is None or alarm.fault_severity in severities:
                callback(alarm)

    # --- The O-RU Controller as a Managing System with its own FH Agent ---
    def attach_controller(
        self,
        controller: SystemNode,
        fault_id: int,
        fault_source: str,
        error_type: str,
        **options: Any
    ) -> str:
        """
        Makes an alarm of this O-RU an Observation Point of the FH Agent of an O-RU
        Controller (or any Managing System), so that the Controller can correlate it
        with alarms of other units and recover or report on its level.

        The Controller subscribes to the alarm notifications and then reads the
        active-alarm-list, so that an alarm that is already active is observed as well.

        Args:
            controller: the System of the O-RU Controller.
            fault_id: the fault-id to observe.
            fault_source: the fault-source to observe.
            error_type: the Error Type the Controller manifests while the alarm is active.
            options: further options for `FaultHandlingAgent.register_observation_point`,
                e.g. `filter_obj` or `is_service_impact`.

        Returns:
            The id of the Observation Point registered on the Controller.
        """
        op_id = f"oran_alarm_{self.ru_id}_{fault_id}_{fault_source}"
        controller.fh_agent.register_observation_point(
            ObservationPoint(op_id, f"{self.ru_id}/{fault_source}", "alarm_state",
                             current_value=AlarmState.CEASED.value, is_external=True),
            ConditionDetection(op_id, f"OranAlarm_{self.ru_id}_{fault_id}_{fault_source}",
                               lambda state: state == AlarmState.RAISED.value),
            error_type,
            **options
        )

        def is_active() -> bool:
            """True while an alarm with the observed fault-id and fault-source is in the active-alarm-list."""
            return any((a.fault_id, a.fault_source) == (fault_id, fault_source) for a in self.active_alarms)

        def forward(alarm: OranAlarm) -> None:
            """Feeds the state of the observed alarm to the Controller's FH Agent."""
            if (alarm.fault_id, alarm.fault_source) == (fault_id, fault_source):
                state = AlarmState.RAISED if is_active() else AlarmState.CEASED
                controller.inject_telemetry(op_id, state.value, alarm.event_time)

        self.subscribe(forward)
        if is_active():
            controller.inject_telemetry(op_id, AlarmState.RAISED.value)
        return op_id
