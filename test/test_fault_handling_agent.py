#!/usr/bin/env python3

"""
Author: Rajib Dash
Tests for Fault Threads within one Fault Handling Agent (Sections 5.1, 5.2 and 5.7).

A Fault Thread is the chain of processing steps that follows a change at an
Observation Point: condition detection -> filter -> error manifestation ->
suppression/correlation -> recovery -> reporting. These tests feed values to the
Observation Points of a single System and check which System Failures the System
raises or ceases, and how its External State changes.
"""

from typing import Any

from fault_handling_agent import (
    AvailabilityStatus, ConditionDetection, ObservationPoint, OperationalState, ReportClass,
    SystemNode, TimeFilter
)


def watch(node: SystemNode, op_id: str, guard, error_type: str, initial: Any = 0, **options) -> None:
    """
    Registers an Observation Point `op_id` on `node`. `guard(value)` is the guard
    criterion: when it returns True the Error `error_type` is manifested. `options` are
    passed on to `FaultHandlingAgent.register_observation_point`.
    """
    node.fh_agent.register_observation_point(
        ObservationPoint(op_id, node.system_id, op_id, current_value=initial),
        ConditionDetection(op_id, f"{op_id}:{error_type}", guard),
        error_type,
        **options
    )


def events(failures) -> list:
    """Reduces System Failures to (failure type, alarm state) pairs for comparison."""
    return [(f.failure_type, f.alarm_state.value) for f in failures]


def test_raise_and_clear_fault_threads_run_the_stereotypes_in_order():
    """
    A fault that appears and later disappears produces a raise/clear pair of Fault Threads
    (Section 5.2). The raise thread passes all Stereotypes in order and ends in a raised
    Alarm, and the System becomes disabled/failed. While the fault persists nothing is
    repeated. The clear thread ceases the same Alarm and enables the System again.
    """
    node = SystemNode("BTS_EthPort_0", is_managed_boundary=True)
    watch(node, "los", lambda bits: bits >= 10, "EthernetLinkFailure")

    raised = node.inject_telemetry("los", 10, timestamp=100.0)

    assert events(raised) == [("EthernetLinkFailure", "raised")]
    failure = raised[0]
    assert failure.failed_entity == "BTS_EthPort_0" and failure.raise_time == 100.0
    assert node.external_state.operational_state == OperationalState.DISABLED
    assert node.external_state.availability_status == {AvailabilityStatus.FAILED}
    assert node.external_state.is_valid()

    raise_thread = node.fh_agent.thread_history[-1]
    assert raise_thread.is_raise and raise_thread.resulting_failure is failure
    assert [step.split("(")[0] for step in raise_thread.steps_executed] == [
        "ConditionDetection", "Filter", "ErrorManifestation", "Recovery", "Reporting"
    ]

    # The fault persists: nothing new to tell the environment
    assert node.inject_telemetry("los", 12, timestamp=101.0) == []

    ceased = node.inject_telemetry("los", 0, timestamp=130.0)

    assert events(ceased) == [("EthernetLinkFailure", "ceased")]
    assert ceased[0] is failure and failure.cease_time == 130.0
    assert node.external_state.operational_state == OperationalState.ENABLED
    assert node.external_state.availability_status == set()
    assert not node.fh_agent.thread_history[-1].is_raise
    assert len(node.fh_agent.thread_history) == 2


def test_forked_fault_thread_yields_a_resource_alarm_and_a_service_alarm():
    """
    Two condition detection functions on one Observation Point fork the Fault Thread
    (Section 5.2.1): the same loss of signal yields one Resource Alarm for maintenance and
    one Service Alarm for service management. Both cease when the signal is back.
    """
    node = SystemNode("BTS_EthPort_0", is_managed_boundary=True)
    op = ObservationPoint("los", "BTS_EthPort_0", "los_bits", current_value=0)
    node.fh_agent.register_observation_point(
        op, ConditionDetection("los", "LOS", lambda bits: bits >= 10), "EthernetLinkFailure"
    )
    node.fh_agent.register_observation_point(
        op, ConditionDetection("los", "LOS_ServiceImpact", lambda bits: bits >= 10), "BackhaulServiceLost",
        is_service_impact=True
    )

    raised = node.inject_telemetry("los", 10)

    assert {(f.failure_type, f.report_class) for f in raised} == {
        ("EthernetLinkFailure", ReportClass.RESOURCE_ALARM),
        ("BackhaulServiceLost", ReportClass.SERVICE_ALARM),
    }
    assert len(raised) == 2

    ceased = node.inject_telemetry("los", 0)
    assert sorted(events(ceased)) == [("BackhaulServiceLost", "ceased"), ("EthernetLinkFailure", "ceased")]


def test_successful_recovery_heals_the_system_without_any_report():
    """
    If the recovery Stereotype removes the Error (Section 5.4.6) the System heals itself:
    nothing is reported, the System stays enabled, and the later clear thread has no
    Failure to cease.
    """
    node = SystemNode("DeviceController", is_managed_boundary=True)
    watch(node, "hw_status", lambda status: status == "failed", "HWDeviceFailure", initial="ok")

    def switch_to_standby(error):
        """Recovery procedure that always succeeds."""
        return True, None

    node.fh_agent.recovery.register_procedure("HWDeviceFailure", switch_to_standby)

    assert node.inject_telemetry("hw_status", "failed") == []

    thread = node.fh_agent.thread_history[-1]
    assert thread.recovered and thread.recovery_action_used == "switch_to_standby"
    assert node.external_state.operational_state == OperationalState.ENABLED
    assert node.fh_agent.reporting.active_failures == {}

    # The fault disappears after the recovery: there is no raised Failure to cease
    assert node.inject_telemetry("hw_status", "ok") == []


def test_degrading_error_leaves_the_system_enabled_and_degraded():
    """
    An Error registered as degrading leaves the System operable: its External State is
    enabled/degraded (Section 5.7.3, Table 3) and returns to enabled when the Error ceases.
    """
    node = SystemNode("Cell_1")
    watch(node, "carriers", lambda active: active < 4, "CellCapacityDegraded", initial=4, is_degrading=True)

    raised = node.inject_telemetry("carriers", 3)

    assert events(raised) == [("CellCapacityDegraded", "raised")]
    assert node.external_state.operational_state == OperationalState.ENABLED
    assert node.external_state.availability_status == {AvailabilityStatus.DEGRADED}
    assert node.external_state.is_valid()

    node.inject_telemetry("carriers", 4)
    assert node.external_state.availability_status == set()


def test_time_filtered_condition_is_reported_once_it_lasted_long_enough():
    """
    With a time filter the Abnormal Condition becomes permanent only after it has lasted
    for the filter time. `poll` lets the filter act when no new value arrives. The Failure
    is reported once, with the time at which the condition became permanent.
    """
    node = SystemNode("Board_1")
    watch(node, "temp", lambda celsius: celsius > 90, "BoardOverheated", filter_obj=TimeFilter(duration_sec=5.0))

    assert node.inject_telemetry("temp", 95, timestamp=0.0) == []
    assert node.poll(now=4.0) == []

    raised = node.poll(now=5.0)
    assert events(raised) == [("BoardOverheated", "raised")]
    assert raised[0].raise_time == 5.0

    # Later samples and polls of the same lasting condition report nothing new
    assert node.inject_telemetry("temp", 96, timestamp=6.0) == []
    assert node.poll(now=7.0) == []


def test_suppressed_error_is_reported_once_the_controlling_error_ceases():
    """
    Inverse suppression rule (Section 5.4.4): an Error that was suppressed as a secondary
    fault is reported after all if it is still prevalent when the controlling Error ceases.
    """
    node = SystemNode("Server_1", is_managed_boundary=True)
    watch(node, "power", lambda volts: volts < 11, "PowerFailure", initial=12)
    watch(node, "fan", lambda rpm: rpm < 1000, "FanSpeedLow", initial=3000)
    node.fh_agent.suppression.add_rule("PowerFailure", "FanSpeedLow")

    assert events(node.inject_telemetry("power", 0)) == [("PowerFailure", "raised")]
    assert node.inject_telemetry("fan", 0) == []
    assert node.fh_agent.thread_history[-1].suppressed

    # Power returns but the fan still does not turn: the fan Error is no longer a secondary fault
    restored = node.inject_telemetry("power", 12)
    assert events(restored) == [("PowerFailure", "ceased"), ("FanSpeedLow", "raised")]

    assert events(node.inject_telemetry("fan", 3000)) == [("FanSpeedLow", "ceased")]


def test_suppressed_error_that_ceases_while_suppressed_stays_silent():
    """
    A suppressed Error that ceases while it is suppressed never reaches the environment:
    neither a raise nor a cease is reported for it.
    """
    node = SystemNode("Server_1", is_managed_boundary=True)
    watch(node, "power", lambda volts: volts < 11, "PowerFailure", initial=12)
    watch(node, "fan", lambda rpm: rpm < 1000, "FanSpeedLow", initial=3000)
    node.fh_agent.suppression.add_rule("PowerFailure", "FanSpeedLow")

    node.inject_telemetry("power", 0)
    assert node.inject_telemetry("fan", 0) == []
    assert node.inject_telemetry("fan", 3000) == []

    assert events(node.inject_telemetry("power", 12)) == [("PowerFailure", "ceased")]


def cable_supervision_node() -> SystemNode:
    """A Managing System that correlates link failures of two connected NEs to a cable break."""
    ems = SystemNode("EMS", is_managed_boundary=True)
    ems.fh_agent.correlation.add_rule(
        rule_name="cable_break",
        required_errors={"LinkFail_NE1", "LinkFail_NE2"},
        time_window=5.0,
        root_error_type="PhysicalCableBroken",
        target_entity="Cable_NE1_NE2"
    )
    for ne in ("NE1", "NE2"):
        ems.fh_agent.register_observation_point(
            ObservationPoint(f"alarm_{ne}", ne, "alarm_state", current_value="ceased"),
            ConditionDetection(f"alarm_{ne}", f"{ne}_LinkDown", lambda state: state == "raised"),
            f"LinkFail_{ne}"
        )
    return ems


def test_root_cause_error_replaces_the_correlated_alarms_and_hands_back_when_it_ceases():
    """
    Life cycle of a generated Root Cause Error (Sections 5.4.5 and 5.8.2): when the pattern
    completes, the Root Cause Alarm replaces the Alarm already raised for a member Error;
    when the pattern breaks, the Root Cause Alarm ceases and the Error that is still
    prevalent is reported for itself.
    """
    ems = cable_supervision_node()

    assert events(ems.inject_telemetry("alarm_NE1", "raised", timestamp=10.0)) == [("LinkFail_NE1", "raised")]

    # The second link failure completes the pattern: one Root Cause Alarm replaces the first alarm
    correlated = ems.inject_telemetry("alarm_NE2", "raised", timestamp=11.0)
    assert events(correlated) == [("LinkFail_NE1", "ceased"), ("PhysicalCableBroken", "raised")]
    assert [f.failure_type for f in ems.fh_agent.reporting.active_failures.values()] == ["PhysicalCableBroken"]

    # NE1 recovers alone, so it was not the cable: the remaining link failure stands for itself
    partly_cleared = ems.inject_telemetry("alarm_NE1", "ceased", timestamp=20.0)
    assert events(partly_cleared) == [("PhysicalCableBroken", "ceased"), ("LinkFail_NE2", "raised")]

    assert events(ems.inject_telemetry("alarm_NE2", "ceased", timestamp=21.0)) == [("LinkFail_NE2", "ceased")]
    assert ems.fh_agent.reporting.active_failures == {}
    assert ems.external_state.operational_state == OperationalState.ENABLED


def test_unrelated_error_does_not_repeat_reports_that_are_already_raised():
    """
    A new, unrelated Error leads to exactly one new report; reports that are already
    raised are not issued again.
    """
    ems = cable_supervision_node()
    watch(ems, "disk", lambda free_percent: free_percent < 5, "DiskFull", initial=50)
    ems.inject_telemetry("alarm_NE1", "raised", timestamp=10.0)
    ems.inject_telemetry("alarm_NE2", "raised", timestamp=11.0)

    assert events(ems.inject_telemetry("disk", 1, timestamp=12.0)) == [("DiskFull", "raised")]
