#!/usr/bin/env python3

"""
Author: Rajib Dash
Tests for the O-RAN fault management function of an O-RU (O-RAN.WG4.TS.MP.0, clause 11
"Fault management", Annex A "Common alarm definition" and the YANG module o-ran-fm).

The tests follow the structure of the specification:

* the alarm with its mandatory and optional leafs                     (Annex A.1, o-ran-fm)
* the active-alarm-list and the optional historical-alarm-list        (11.1, 11.6)
* alarm identity, change of severity, severity WARNING                (11.1, 11.4)
* deletion of a fault source                                          (11.1, 11.2)
* alarm notifications and subscriptions with a severity filter        (11.2, 11.3, 19.8)
* fault-id ranges, the common alarm table and fault source names      (11.4, Annex A)

and then check how the alarms are produced, as drawn in
docs/Alarm Raise-Cease and Reporting.pdf: the Fault Handling Agents of the O-RU's
system functions detect, suppress, recover and report; what they report is observed
by the fault management function, mapped to an alarm and sent to the O-RU Controller.

All tests use explicit event times (seconds), so the results do not depend on the clock.
"""

from typing import Any, Callable, List, Optional, Tuple

import pytest

from fault_handling_agent import (
    COMMON_ALARMS, AffectedObject, AlarmDefinition, AlarmType, ConditionDetection, FaultSeverity,
    ObservationPoint, OperationalState, OranAlarm, OranFaultManagement, SystemNode, TimeFilter,
    antenna_line_source, common_alarm, tx_array_carrier_source
)
from fault_handling_agent.oran_fm import FAULT_SOURCE_ELEMENTS, VENDOR_SPECIFIC_FAULT_ID_MIN

CRITICAL, MAJOR, MINOR, WARNING = (
    FaultSeverity.CRITICAL, FaultSeverity.MAJOR, FaultSeverity.MINOR, FaultSeverity.WARNING
)


def system_function(name: str, metric: str, guard: Callable[[Any], bool], error_type: str) -> SystemNode:
    """
    Builds the System of one O-RU system function with its own Fault Handling Agent.
    `guard(value)` is the guard criterion on the Observation Point `metric`: when it
    returns True the Error `error_type` is manifested.
    """
    node = SystemNode(name)
    node.fh_agent.register_observation_point(
        ObservationPoint(metric, name, metric, current_value=None),
        ConditionDetection(metric, f"{metric}:{error_type}", guard),
        error_type
    )
    return node


def fan(name: str = "fan-1") -> SystemNode:
    """Builds a fan supervision function that manifests 'FanFailure' when the fan turns too slowly."""
    return system_function(name, "rpm", lambda rpm: rpm < 500, "FanFailure")


def active(fm: OranFaultManagement) -> List[Tuple[int, str, str]]:
    """Reduces the active-alarm-list to (fault-id, fault-source, fault-severity) for comparison."""
    return [(a["fault-id"], a["fault-source"], a["fault-severity"]) for a in fm.get_active_alarm_list()]


def notified(alarms: List[OranAlarm]) -> List[Tuple[int, str, str, bool]]:
    """Reduces alarm notifications to (fault-id, fault-source, fault-severity, is-cleared)."""
    return [(a.fault_id, a.fault_source, a.fault_severity.value, a.is_cleared) for a in alarms]


def subscriber(fm: OranFaultManagement, severities: Optional[List[FaultSeverity]] = None) -> List[OranAlarm]:
    """Subscribes a client to the alarm notifications and returns the list they are collected in."""
    received: List[OranAlarm] = []
    fm.subscribe(received.append, severities)
    return received


# --- The alarm and its leafs (Annex A.1, o-ran-fm) ---

def test_alarm_always_has_the_five_mandatory_leafs():
    """
    Annex A.1: fault-id, fault-source, fault-severity, is-cleared and event-time are
    mandatory in an alarm notification. They are given under their YANG leaf names,
    event-time as a date-and-time in UTC; optional leafs without a value are left out.
    """
    alarm = OranAlarm(fault_id=2, fault_source="ru-module", fault_severity=CRITICAL, event_time=1_700_000_000.0)

    assert alarm.to_dict() == {
        "fault-id": 2,
        "fault-source": "ru-module",
        "fault-severity": "CRITICAL",
        "is-cleared": False,
        "event-time": "2023-11-14T22:13:20Z"
    }


def test_alarm_reports_the_optional_leafs_that_are_set():
    """
    o-ran-fm: affected-objects (name and optional identifier), fault-text,
    probable-cause, specific-problem, proposed-repair-actions, additional-information
    (keyed by identifier), alarm-type and fault-name are reported when they have a value.
    """
    alarm = OranAlarm(
        fault_id=29, fault_source="port-0", fault_severity=CRITICAL, event_time=0.0,
        affected_objects=[AffectedObject("element-0", "/processing-elements/ru-elements[name='element-0']"),
                          AffectedObject("tx-array-1")],
        fault_text="Transceiver does not respond",
        probable_cause="hardware",
        specific_problem="no response on I2C",
        proposed_repair_actions="Replace the transceiver",
        additional_information={"vendor": "ACME", "serial": "42"},
        alarm_type=AlarmType.EQUIPMENT_ALARM,
        fault_name="Transceiver Fault"
    )

    leafs = alarm.to_dict()

    assert leafs["affected-objects"] == [
        {"name": "element-0", "identifier": "/processing-elements/ru-elements[name='element-0']"},
        {"name": "tx-array-1"}
    ]
    assert leafs["additional-information"] == [
        {"identifier": "serial", "information": "42"},
        {"identifier": "vendor", "information": "ACME"}
    ]
    assert leafs["fault-text"] == "Transceiver does not respond"
    assert leafs["probable-cause"] == "hardware"
    assert leafs["specific-problem"] == "no response on I2C"
    assert leafs["proposed-repair-actions"] == "Replace the transceiver"
    assert leafs["alarm-type"] == "EQUIPMENT-ALARM"
    assert leafs["fault-name"] == "Transceiver Fault"


# --- Active and historical alarm list (11.1, 11.6) ---

def test_raised_alarm_is_listed_until_it_is_cleared_and_then_kept_as_history():
    """
    11.1: a raised alarm is added to the active-alarm-list; a cleared alarm is removed
    from it and added to the historical-alarm-list with is-cleared set to true.
    """
    fm = OranFaultManagement("ru-1")

    fm.raise_alarm(5, "fan-1", MAJOR, event_time=10.0, fault_name="Cooling fan broken")

    assert fm.get_active_alarm_list() == [{
        "fault-id": 5, "fault-source": "fan-1", "fault-severity": "MAJOR", "is-cleared": False,
        "event-time": "1970-01-01T00:00:10Z", "fault-name": "Cooling fan broken"
    }]
    assert fm.get_historical_alarm_list() == []

    fm.clear_alarm(5, "fan-1", event_time=25.0)

    assert fm.get_active_alarm_list() == []
    assert fm.get_historical_alarm_list() == [{
        "fault-id": 5, "fault-source": "fan-1", "fault-severity": "MAJOR", "is-cleared": True,
        "event-time": "1970-01-01T00:00:25Z", "fault-name": "Cooling fan broken"
    }]


def test_raising_an_active_alarm_again_changes_nothing():
    """11.2: only new alarms are notified; an alarm that is already active is not added or notified again."""
    fm = OranFaultManagement("ru-1")
    received = subscriber(fm)

    assert len(fm.raise_alarm(5, "fan-1", MAJOR, event_time=10.0)) == 1
    assert fm.raise_alarm(5, "fan-1", MAJOR, event_time=11.0) == []

    assert active(fm) == [(5, "fan-1", "MAJOR")]
    assert notified(received) == [(5, "fan-1", "MAJOR", False)]


def test_clearing_an_alarm_that_is_not_active_changes_nothing():
    """Clearing is only notified for an alarm that is removed from the active-alarm-list."""
    fm = OranFaultManagement("ru-1")
    received = subscriber(fm)

    assert fm.clear_alarm(5, "fan-1", event_time=10.0) == []

    assert received == []
    assert fm.get_historical_alarm_list() == []


def test_alarms_with_another_fault_id_or_fault_source_are_independent():
    """
    11.4: the same fault-id can be active for several fault sources, and one fault
    source can have alarms with several fault-ids. Clearing one leaves the others.
    """
    fm = OranFaultManagement("ru-1")
    fm.raise_alarm(5, "fan-1", MAJOR, event_time=1.0)
    fm.raise_alarm(5, "fan-2", MAJOR, event_time=2.0)
    fm.raise_alarm(6, "fan-1", MINOR, event_time=3.0)

    fm.clear_alarm(5, "fan-1", event_time=4.0)

    assert active(fm) == [(5, "fan-2", "MAJOR"), (6, "fan-1", "MINOR")]


def test_lost_odu_supervision_is_reported_per_supervision_session():
    """
    Annex A, fault-id 35 (notes 4 and 5): the alarm is reported and cancelled separately
    for each lost supervision session; the fault source is the odu-id.
    """
    fm = OranFaultManagement("ru-1")
    definition = common_alarm(35)
    for odu_id in ("odu-a", "odu-b"):
        fm.raise_alarm(definition.fault_id, odu_id, definition.severity_for(), event_time=1.0)

    fm.clear_alarm(35, "odu-a", event_time=2.0)

    assert active(fm) == [(35, "odu-b", "MAJOR")]


def test_change_of_severity_adds_the_new_alarm_and_clears_the_previous_one():
    """
    11.4: of the alarms with the same fault-id and fault-source only one severity can be
    active. A new severity is added and the previous one is cleared at the same time,
    and subscribers are notified of both.
    """
    fm = OranFaultManagement("ru-1")
    fm.raise_alarm(1, "ru-module", MINOR, event_time=10.0)
    received = subscriber(fm)

    issued = fm.raise_alarm(1, "ru-module", MAJOR, event_time=20.0)

    assert notified(issued) == [(1, "ru-module", "MAJOR", False), (1, "ru-module", "MINOR", True)]
    assert received == issued
    assert {alarm.event_time for alarm in issued} == {20.0}  # simultaneously
    assert active(fm) == [(1, "ru-module", "MAJOR")]
    assert [(a["fault-severity"], a["is-cleared"]) for a in fm.get_historical_alarm_list()] == [("MINOR", True)]


def test_warning_is_notified_but_never_kept_in_an_alarm_list():
    """
    11.1: alarms of severity WARNING are excluded from the active-alarm-list and from the
    historical-alarm-list. Subscribers are still told when it is raised and cleared.
    """
    fm = OranFaultManagement("ru-1")
    received = subscriber(fm)

    fm.raise_alarm(31, "rx-endpoint-0", WARNING, event_time=1.0)
    fm.raise_alarm(31, "rx-endpoint-0", WARNING, event_time=2.0)  # still raised: nothing new
    fm.clear_alarm(31, "rx-endpoint-0", event_time=3.0)

    assert notified(received) == [(31, "rx-endpoint-0", "WARNING", False), (31, "rx-endpoint-0", "WARNING", True)]
    assert fm.get_active_alarm_list() == []
    assert fm.get_historical_alarm_list() == []


def test_warning_and_listed_severities_replace_each_other():
    """
    A fault that worsens from WARNING to MAJOR enters the active-alarm-list, and leaves
    it when it improves to WARNING again; only the listed severity gets into the history.
    """
    fm = OranFaultManagement("ru-1")
    fm.raise_alarm(31, "rx-endpoint-0", WARNING, event_time=1.0)

    worse = fm.raise_alarm(31, "rx-endpoint-0", MAJOR, event_time=2.0)
    assert notified(worse) == [(31, "rx-endpoint-0", "MAJOR", False), (31, "rx-endpoint-0", "WARNING", True)]
    assert active(fm) == [(31, "rx-endpoint-0", "MAJOR")]

    better = fm.raise_alarm(31, "rx-endpoint-0", WARNING, event_time=3.0)
    assert notified(better) == [(31, "rx-endpoint-0", "WARNING", False), (31, "rx-endpoint-0", "MAJOR", True)]
    assert active(fm) == []
    assert [a["fault-severity"] for a in fm.get_historical_alarm_list()] == ["MAJOR"]


def test_historical_alarm_list_is_an_optional_feature():
    """11.6: an O-RU that does not support the historical-alarm-list still manages the active-alarm-list."""
    fm = OranFaultManagement("ru-1", historical_alarm_list=False)
    fm.raise_alarm(5, "fan-1", MAJOR, event_time=1.0)
    fm.clear_alarm(5, "fan-1", event_time=2.0)

    assert fm.get_active_alarm_list() == []
    with pytest.raises(RuntimeError, match="HISTORICAL-ALARM-LIST"):
        fm.get_historical_alarm_list()


def test_historical_alarm_list_ages_out_the_oldest_entries():
    """11.6: ageing of the historical-alarm-list is implementation specific; here the oldest entries go first."""
    fm = OranFaultManagement("ru-1", max_historical_alarms=2)
    for number in range(3):
        fm.raise_alarm(5, f"fan-{number}", MAJOR, event_time=float(number))
        fm.clear_alarm(5, f"fan-{number}", event_time=number + 0.5)

    assert [a["fault-source"] for a in fm.get_historical_alarm_list()] == ["fan-1", "fan-2"]


def test_active_alarm_list_can_be_read_filtered_by_severity():
    """9.1.1 (Figure 9.1.1-1): a client can read only the alarms of a severity, e.g. all critical alarms."""
    fm = OranFaultManagement("ru-1")
    fm.raise_alarm(2, "ru-module", CRITICAL, event_time=1.0)
    fm.raise_alarm(5, "fan-1", MAJOR, event_time=2.0)
    fm.raise_alarm(6, "fan-2", MINOR, event_time=3.0)

    critical = fm.get_active_alarm_list(severities=[CRITICAL])
    not_critical = fm.get_active_alarm_list(severities=[MAJOR, MINOR])

    assert [a["fault-id"] for a in critical] == [2]
    assert [a["fault-id"] for a in not_critical] == [5, 6]


def test_deleting_a_fault_source_clears_its_alarms_and_notifies():
    """
    11.1 and 11.2: when the element that is the fault-source of alarms is deleted, the
    alarms are removed from the active-alarm-list. This counts as clearing, so
    subscribers are notified; alarms of other sources stay.
    """
    fm = OranFaultManagement("ru-1")
    fm.raise_alarm(5, "fan-1", MAJOR, event_time=1.0)
    fm.raise_alarm(6, "fan-1", MINOR, event_time=2.0)
    fm.raise_alarm(5, "fan-2", MAJOR, event_time=3.0)
    received = subscriber(fm)

    issued = fm.delete_fault_source("fan-1", event_time=9.0)

    assert notified(issued) == [(5, "fan-1", "MAJOR", True), (6, "fan-1", "MINOR", True)]
    assert received == issued
    assert active(fm) == [(5, "fan-2", "MAJOR")]
    assert [a["event-time"] for a in fm.get_historical_alarm_list()] == ["1970-01-01T00:00:09Z"] * 2


# --- Alarm notifications and subscriptions (11.2, 11.3, 19.8) ---

def test_subscriber_is_only_told_about_changes_and_reads_the_list_for_the_rest():
    """
    11.2 and 11.3: <alarm-notif> is sent for new and for cancelled alarms, not for all
    active alarms. A client therefore reads the active-alarm-list after subscribing to
    learn the alarms that were raised before.
    """
    fm = OranFaultManagement("ru-1")
    fm.raise_alarm(5, "fan-1", MAJOR, event_time=1.0)

    received = subscriber(fm)
    assert received == []
    assert active(fm) == [(5, "fan-1", "MAJOR")]

    fm.raise_alarm(2, "ru-module", CRITICAL, event_time=2.0)
    fm.clear_alarm(5, "fan-1", event_time=3.0)

    assert notified(received) == [(2, "ru-module", "CRITICAL", False), (5, "fan-1", "MAJOR", True)]
    assert fm.notification_log[1:] == received  # the log also has the alarm raised before the subscription


def test_subscription_can_filter_the_notifications_by_severity():
    """
    11.3: the client can define a filter on fault-severity, e.g. CRITICAL, MAJOR and
    MINOR. It then receives the raise and the clear of those alarms only.
    """
    fm = OranFaultManagement("ru-1")
    without_warnings = subscriber(fm, [CRITICAL, MAJOR, MINOR])
    critical_only = subscriber(fm, [CRITICAL])

    fm.raise_alarm(2, "ru-module", CRITICAL, event_time=1.0)
    fm.raise_alarm(5, "fan-1", MAJOR, event_time=2.0)
    fm.raise_alarm(31, "rx-endpoint-0", WARNING, event_time=3.0)
    fm.clear_alarm(2, "ru-module", event_time=4.0)

    assert notified(without_warnings) == [
        (2, "ru-module", "CRITICAL", False), (5, "fan-1", "MAJOR", False), (2, "ru-module", "CRITICAL", True)
    ]
    assert notified(critical_only) == [(2, "ru-module", "CRITICAL", False), (2, "ru-module", "CRITICAL", True)]


def test_terminated_subscription_receives_no_further_notifications():
    """11.3: after the client has terminated its subscription it is not notified any more."""
    fm = OranFaultManagement("ru-1")
    received: List[OranAlarm] = []
    subscription_id = fm.subscribe(received.append)
    fm.raise_alarm(5, "fan-1", MAJOR, event_time=1.0)

    fm.unsubscribe(subscription_id)
    fm.unsubscribe(subscription_id)  # terminating twice is harmless
    fm.clear_alarm(5, "fan-1", event_time=2.0)

    assert notified(received) == [(5, "fan-1", "MAJOR", False)]


def test_every_client_of_a_shared_o_ru_sees_the_same_alarms():
    """
    19.8 and 11.2: any client can read the active-alarm-list and subscribe. When one
    client deletes an element, the others are notified as well, so that they stay aligned.
    """
    fm = OranFaultManagement("shared-ru")
    host_operator = subscriber(fm)
    shared_resource_operator = subscriber(fm)
    fm.raise_alarm(28, "element-0", MAJOR, event_time=1.0)

    fm.delete_fault_source("element-0", event_time=2.0)

    assert notified(host_operator) == [(28, "element-0", "MAJOR", False), (28, "element-0", "MAJOR", True)]
    assert shared_resource_operator == host_operator


# --- Fault ids, the common alarm table and fault sources (11.4, Annex A) ---

@pytest.mark.parametrize("fault_id", [-1, 65536])
def test_fault_id_must_fit_into_16_bits(fault_id):
    """o-ran-fm: fault-id is a uint16; other values are rejected for alarms and for alarm definitions."""
    with pytest.raises(ValueError, match="fault-id"):
        OranFaultManagement("ru-1").raise_alarm(fault_id, "fan-1", MAJOR)
    with pytest.raises(ValueError, match="fault-id"):
        AlarmDefinition(fault_id, "Out of range")


def test_fault_ids_from_1000_are_vendor_specific():
    """11.4: the vendor specific range of the fault-id is [1000 .. 65535]; lower ids are common."""
    assert VENDOR_SPECIFIC_FAULT_ID_MIN == 1000
    assert not AlarmDefinition(999, "Reserved for common alarms").is_vendor_specific
    assert AlarmDefinition(1000, "First vendor specific alarm").is_vendor_specific
    assert AlarmDefinition(65535, "Last vendor specific alarm").is_vendor_specific


def test_common_alarm_table_holds_the_alarms_of_annex_a():
    """
    Annex A: the common O-RU alarms have the fault-ids 1 to 45. Each has a name, its
    possible sources, the severities it may be reported with and an alarm type, and
    none of them is in the vendor specific range.
    """
    assert sorted(COMMON_ALARMS) == list(range(1, 46))
    for fault_id, definition in COMMON_ALARMS.items():
        assert definition.fault_id == fault_id
        assert definition.fault_name and definition.sources
        assert definition.severities
        assert isinstance(definition.alarm_type, AlarmType)
        assert not definition.is_vendor_specific

    overheating = common_alarm(2)
    assert (overheating.fault_name, overheating.severities, overheating.alarm_type) == (
        "Unit dangerously overheating", (CRITICAL,), AlarmType.ENVIRONMENTAL_ALARM
    )
    assert common_alarm(31).severities == (MAJOR, MINOR, WARNING)
    assert common_alarm(35).sources == "odu-id"
    assert common_alarm(40).alarm_type == AlarmType.SECURITY_SERVICE_OR_MECHANISM_VIOLATION
    with pytest.raises(KeyError, match="1000"):
        common_alarm(1000)


@pytest.mark.parametrize("fault_id, reported, expected", [
    (2, MINOR, CRITICAL),      # only CRITICAL is defined
    (2, None, CRITICAL),
    (26, MINOR, MINOR),        # MINOR, MAJOR and CRITICAL are defined: the reported one is used
    (26, CRITICAL, CRITICAL),
    (5, MINOR, MAJOR),         # CRITICAL or MAJOR: the closest defined severity
    (1, CRITICAL, MAJOR),      # MINOR or MAJOR
    (4, MAJOR, CRITICAL),      # CRITICAL or MINOR are equally close: the more severe
    (31, CRITICAL, MAJOR),     # MAJOR, MINOR or WARNING
    (31, WARNING, WARNING),
])
def test_alarm_is_reported_with_a_severity_its_definition_allows(fault_id, reported, expected):
    """
    Annex A lists the severities of each common alarm. The severity reported by the
    system function is used if it is one of them, otherwise the closest one.
    """
    assert common_alarm(fault_id).severity_for(reported) == expected


def test_severity_of_a_definition_follows_its_rules():
    """
    A definition without listed severities accepts any reported severity; a fixed
    severity overrides the reported one and must be one of the listed severities; and
    a severity is needed when the definition leaves a choice.
    """
    vendor_alarm = AlarmDefinition(1001, "Vendor specific alarm")
    assert vendor_alarm.severity_for(WARNING) == WARNING

    fixed = AlarmDefinition(1002, "Always minor", fault_severity=MINOR)
    assert fixed.severity_for(CRITICAL) == MINOR

    with pytest.raises(ValueError, match="CRITICAL"):
        AlarmDefinition(1003, "Inconsistent", fault_severity=CRITICAL, severities=(MAJOR, MINOR))
    with pytest.raises(ValueError, match="needs a severity"):
        common_alarm(26).severity_for()


def test_fault_sources_outside_the_o_ru_have_a_predefined_name():
    """
    Annex A.1: an antenna line is named "<array name>:<array element>" and a tx array
    carrier per antenna line "<array carrier name>/<array name>:<array element>".
    Sources inside the O-RU are named after an element of the data model.
    """
    assert antenna_line_source("tx-array-1", 0) == "tx-array-1:0"
    assert antenna_line_source("rx-array-2", 15) == "rx-array-2:15"
    assert tx_array_carrier_source("tx-array-carrier-1", "tx-array-1", 0) == "tx-array-carrier-1/tx-array-1:0"
    with pytest.raises(ValueError):
        antenna_line_source("tx-array-1", -1)

    assert FAULT_SOURCE_ELEMENTS["Fan supervision"] == "fan-tray/fan-state/name"
    assert FAULT_SOURCE_ELEMENTS["O-DU supervision"].endswith("odu-id")
    assert len(FAULT_SOURCE_ELEMENTS) == 17


# --- From the FH Agents of the system functions to the alarm list ---
# (docs/Alarm Raise-Cease and Reporting.pdf)

def test_failure_of_a_system_function_is_mapped_to_an_alarm_and_ceases_with_it():
    """
    The report of a system function's FH Agent is an Observation Point of fault
    management. It is mapped to the alarm of the alarm table, sent to the subscribers
    and listed; when the system function ceases its report, the alarm is cleared.
    """
    fm = OranFaultManagement("ru-1")
    fan_supervision = fan("fan-1")
    fm.supervise(fan_supervision, "FanFailure", common_alarm(5))
    received = subscriber(fm)

    fan_supervision.inject_telemetry("rpm", 0, 100.0)

    assert fm.get_active_alarm_list() == [{
        "fault-id": 5, "fault-source": "fan-1", "fault-severity": "MAJOR", "is-cleared": False,
        "event-time": "1970-01-01T00:01:40Z", "alarm-type": "EQUIPMENT-ALARM", "fault-name": "Cooling fan broken"
    }]

    fan_supervision.inject_telemetry("rpm", 3000, 160.0)

    assert fm.get_active_alarm_list() == []
    assert notified(received) == [(5, "fan-1", "MAJOR", False), (5, "fan-1", "MAJOR", True)]
    assert [alarm.event_time for alarm in received] == [100.0, 160.0]


def test_alarm_severity_follows_the_impact_of_the_failure():
    """
    A failure that makes the source unusable is reported as CRITICAL, one that leaves
    it working as MINOR and any other as MAJOR, within what the alarm definition allows.
    The fault-source can be given explicitly.
    """
    fm = OranFaultManagement("ru-1")
    power = system_function("psu", "voltage", lambda volts: volts < 40, "PowerSupplyFault")
    backup = system_function("psu-backup", "voltage", lambda volts: volts < 40, "BackupSupplyFault")
    fm.supervise(power, "PowerSupplyFault", common_alarm(26), fault_source="power-supply-0", is_service_impact=True)
    fm.supervise(backup, "BackupSupplyFault", AlarmDefinition(1026, "Backup supply faulty"), is_degrading=True)

    power.inject_telemetry("voltage", 12, 1.0)
    backup.inject_telemetry("voltage", 12, 2.0)

    assert active(fm) == [(26, "power-supply-0", "CRITICAL"), (1026, "psu-backup", "MINOR")]


def test_alarm_carries_the_text_and_repair_action_of_its_definition():
    """The meaning and the proposed repair action of the alarm table are reported as fault-text and proposed-repair-actions."""
    fm = OranFaultManagement("ru-1")
    definition = AlarmDefinition(
        1005, "Fan filter clogged", MINOR, AlarmType.EQUIPMENT_ALARM,
        meaning="Air flow through the fan filter is too low.", proposed_repair_actions="Clean the fan filter"
    )
    filter_supervision = system_function("fan-filter", "air_flow", lambda flow: flow < 0.3, "FilterClogged")
    fm.supervise(filter_supervision, "FilterClogged", definition)

    filter_supervision.inject_telemetry("air_flow", 0.1, 1.0)

    alarm = fm.get_active_alarm_list()[0]
    assert alarm["fault-text"] == "Air flow through the fan filter is too low."
    assert alarm["proposed-repair-actions"] == "Clean the fan filter"
    assert alarm["fault-severity"] == "MINOR"


def test_fault_that_the_system_function_recovers_from_raises_no_alarm():
    """
    The FH Agent of the system function first tries to recover, e.g. by a reset. If
    that removes the fault there is nothing to report, and no alarm is raised.
    """
    fm = OranFaultManagement("ru-1")
    fan_supervision = fan("fan-1")
    resets = []
    fan_supervision.fh_agent.recovery.register_procedure(
        "FanFailure", lambda error: (resets.append(error.failed_entity) or True, None)
    )
    fm.supervise(fan_supervision, "FanFailure", common_alarm(5))

    fan_supervision.inject_telemetry("rpm", 0, 1.0)

    assert resets == ["fan-1"]
    assert fm.get_active_alarm_list() == []
    assert fm.notification_log == []


def test_secondary_fault_is_suppressed_and_only_the_root_cause_is_alarmed():
    """
    A C/U-Plane connection runs over a port. When the port transceiver fails, the
    connection fault that follows is suppressed by the FH Agent of the connection, so
    that only the transceiver alarm is raised. If the connection is still faulty after
    the transceiver works again, it is a fault of its own and is alarmed then.
    """
    fm = OranFaultManagement("ru-1")
    port = system_function("port-0", "rx_power_dbm", lambda dbm: dbm < -30, "TransceiverFault")
    connection = system_function("element-0", "cu_plane_messages", lambda count: count == 0, "CUPlaneConnectionFault")
    connection.add_dependee(port)
    fm.supervise(port, "TransceiverFault", common_alarm(29))
    fm.supervise(connection, "CUPlaneConnectionFault", common_alarm(28))

    port.inject_telemetry("rx_power_dbm", -40, 1.0)
    connection.inject_telemetry("cu_plane_messages", 0, 1.5)

    assert active(fm) == [(29, "port-0", "CRITICAL")]
    assert [alarm.fault_id for alarm in fm.notification_log] == [29]

    port.inject_telemetry("rx_power_dbm", -5, 5.0)
    assert active(fm) == [(28, "element-0", "MAJOR")]

    connection.inject_telemetry("cu_plane_messages", 120, 6.0)
    assert active(fm) == []


def test_filter_keeps_an_alarm_from_toggling():
    """
    Annex A.1: the O-RU avoids unreasonably fast toggling of alarms, e.g. by time
    filtering. With a time filter of 5 s a short glitch raises no alarm, a lasting
    failure does, and the alarm is only cleared after the failure has been gone for 5 s.
    """
    fm = OranFaultManagement("ru-1")
    fan_supervision = fan("fan-1")
    fm.supervise(
        fan_supervision, "FanFailure", common_alarm(5),
        filter_obj=TimeFilter(duration_sec=5.0, reset_duration_sec=5.0)
    )

    fan_supervision.inject_telemetry("rpm", 0, 10.0)
    fan_supervision.inject_telemetry("rpm", 3000, 12.0)
    fm.poll(20.0)
    assert active(fm) == []  # a glitch of 2 s

    fan_supervision.inject_telemetry("rpm", 0, 30.0)
    fm.poll(34.0)
    assert active(fm) == []
    fm.poll(35.0)
    assert active(fm) == [(5, "fan-1", "MAJOR")]

    fan_supervision.inject_telemetry("rpm", 3000, 40.0)
    fm.poll(44.0)
    assert active(fm) == [(5, "fan-1", "MAJOR")]  # not yet gone for 5 s
    fm.poll(45.0)
    assert active(fm) == []
    assert len(fm.notification_log) == 2  # one raise and one clear


def test_same_type_of_failure_of_two_sources_gives_two_alarms_with_the_same_fault_id():
    """11.4: several alarms with the same fault-id are reported with different fault sources."""
    fm = OranFaultManagement("ru-1")
    fans = [fan("fan-1"), fan("fan-2")]
    for fan_supervision in fans:
        fm.supervise(fan_supervision, "FanFailure", common_alarm(5))

    for fan_supervision in fans:
        fan_supervision.inject_telemetry("rpm", 0, 1.0)
    fans[0].inject_telemetry("rpm", 3000, 2.0)

    assert active(fm) == [(5, "fan-2", "MAJOR")]


def test_one_type_of_failure_cannot_be_mapped_to_two_alarm_definitions():
    """The alarm table is unambiguous: a type of failure is reported as one alarm."""
    fm = OranFaultManagement("ru-1")
    fm.supervise(fan("fan-1"), "FanFailure", common_alarm(5))

    with pytest.raises(ValueError, match="fault-id 5"):
        fm.supervise(fan("fan-2"), "FanFailure", common_alarm(6))


def test_report_without_an_alarm_definition_is_not_an_o_ran_alarm():
    """
    Annex A.1: alarms that are not applicable are not reported. A failure that fault
    management observes without an alarm definition leads to no alarm.
    """
    fm = OranFaultManagement("ru-1")
    debug_port = system_function("debug-port", "link", lambda up: not up, "DebugLinkDown")
    fm.node.add_subsystem(debug_port)
    fm.node.observe_subsystem_failure("debug-port", "DebugLinkDown", error_type="DebugLinkDown")

    debug_port.inject_telemetry("link", False, 1.0)

    assert fm.get_active_alarm_list() == []
    assert fm.notification_log == []


def test_deleting_a_supervised_fault_source_ends_its_supervision():
    """
    11.1 and 11.2: deleting the element that is the fault-source clears its alarm with
    one notification, at once and also if a filter would hold the alarm. Nothing of
    the element stays behind: it raises no further alarms, and fault management works
    again without disturbance. A new element with the same name can be supervised again.
    """
    fm = OranFaultManagement("ru-1")
    fan_supervision = fan("fan-1")
    hold = TimeFilter(duration_sec=0.0, reset_duration_sec=60.0)
    fm.supervise(fan_supervision, "FanFailure", common_alarm(5), filter_obj=hold)
    fan_supervision.inject_telemetry("rpm", 0, 1.0)
    assert active(fm) == [(5, "fan-1", "MAJOR")]

    issued = fm.delete_fault_source("fan-1", event_time=2.0)

    assert notified(issued) == [(5, "fan-1", "MAJOR", True)]
    assert issued[0].event_time == 2.0
    assert active(fm) == []
    assert fm.node.sub_systems == {}
    assert fm.node.fh_agent.error_manifestation.active_errors == {}
    assert fm.node.external_state.operational_state == OperationalState.ENABLED

    fan_supervision.inject_telemetry("rpm", 3000, 3.0)
    fan_supervision.inject_telemetry("rpm", 0, 4.0)
    assert active(fm) == []  # the deleted element is not supervised any more

    replacement = fan("fan-1")
    fm.supervise(replacement, "FanFailure", common_alarm(5))
    replacement.inject_telemetry("rpm", 0, 5.0)
    assert active(fm) == [(5, "fan-1", "MAJOR")]


# --- The O-RU Controller ---

def controller_observing_fan_alarm(fm: OranFaultManagement) -> Tuple[SystemNode, List[str]]:
    """
    Builds an O-RU Controller whose FH Agent observes the fan alarm (fault-id 5) of
    'fan-1' and returns it with the list of alarm states it was given.
    """
    controller = SystemNode("o-ru-controller", is_managed_boundary=True)
    op_id = fm.attach_controller(controller, 5, "fan-1", "RUCoolingFault")
    states: List[str] = []
    inject = controller.inject_telemetry

    def recording_inject(observed_op: str, value: Any, timestamp: Optional[float] = None):
        """Records the values fed to the Controller's Observation Point before passing them on."""
        if observed_op == op_id:
            states.append(value)
        return inject(observed_op, value, timestamp)

    controller.inject_telemetry = recording_inject  # type: ignore[method-assign]
    return controller, states


def controller_reports(controller: SystemNode) -> List[Tuple[str, str]]:
    """Reduces the active reports of the Controller to (failed entity, failure type)."""
    return [(f.failed_entity, f.failure_type) for f in controller.fh_agent.reporting.active_failures.values()]


def test_alarm_is_a_fault_for_the_controller_that_it_handles_on_its_level():
    """
    The alarm of the O-RU is an Observation Point of the O-RU Controller's FH Agent: a
    raised alarm starts a Fault Thread in the Controller, and the cleared alarm ends it.
    """
    fm = OranFaultManagement("ru-1")
    controller, _ = controller_observing_fan_alarm(fm)

    fm.raise_alarm(5, "fan-1", MAJOR, event_time=10.0)
    assert controller_reports(controller) == [("ru-1/fan-1", "RUCoolingFault")]

    fm.clear_alarm(5, "fan-1", event_time=20.0)
    assert controller_reports(controller) == []
    assert [thread.is_raise for thread in controller.fh_agent.thread_history] == [True, False]


def test_controller_can_recover_from_an_alarm_by_resetting_the_o_ru():
    """
    Annex A.1: the recovery action "Reset" of the NETCONF client means that the client
    forces a reset of the O-RU. It is a recovery procedure of the Controller's FH Agent,
    started by the alarm; if it succeeds the Controller has nothing to report further.
    """
    fm = OranFaultManagement("ru-1")
    controller = SystemNode("o-ru-controller", is_managed_boundary=True)
    reset_requests = []

    def reset_o_ru(error):
        """Recovery procedure of the Controller: requests a reset of the O-RU and succeeds."""
        reset_requests.append(error.failed_entity)
        return True, None

    controller.fh_agent.recovery.register_procedure("RUOutOfOrder", reset_o_ru)
    fm.attach_controller(controller, 15, "ru-module", "RUOutOfOrder")

    fm.raise_alarm(15, "ru-module", CRITICAL, event_time=1.0)

    assert reset_requests == ["ru-1/ru-module"]
    assert controller.fh_agent.thread_history[-1].recovered
    assert controller_reports(controller) == []


def test_controller_learns_an_alarm_that_was_active_before_it_subscribed():
    """
    11.1 and 11.3: the Controller reads the active-alarm-list after subscribing, so an
    alarm that was raised before is known to it as well.
    """
    fm = OranFaultManagement("ru-1")
    fm.raise_alarm(5, "fan-1", MAJOR, event_time=10.0)

    controller, _ = controller_observing_fan_alarm(fm)

    assert controller_reports(controller) == [("ru-1/fan-1", "RUCoolingFault")]


def test_change_of_severity_does_not_interrupt_the_fault_for_the_controller():
    """
    11.4: a change of severity is notified as a new alarm and a cleared one. For the
    Controller the fault stays present; alarms of other sources do not concern it.
    """
    fm = OranFaultManagement("ru-1")
    controller, states = controller_observing_fan_alarm(fm)

    fm.raise_alarm(5, "fan-1", MAJOR, event_time=10.0)
    fm.raise_alarm(5, "fan-1", CRITICAL, event_time=20.0)
    fm.raise_alarm(5, "fan-2", MAJOR, event_time=25.0)

    assert set(states) == {"raised"}
    assert controller_reports(controller) == [("ru-1/fan-1", "RUCoolingFault")]
    assert len(controller.fh_agent.thread_history) == 1

    fm.clear_alarm(5, "fan-1", event_time=30.0)
    assert states[-1] == "ceased"
    assert controller_reports(controller) == []
