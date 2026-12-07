#!/usr/bin/env python3

"""
Author: Rajib Dash
Tests for the functionality that supports trouble shooting (Appendix D): the log
service, the performance counters, tracing and the post mortem dump.
"""

import json

import pytest

from fault_handling_agent import (
    ConditionDetection, ObservationPoint, PerformanceCounters, StateNotification, SystemNode,
    TraceRecorder, post_mortem_dump, save_post_mortem_dump
)


def ethernet_port() -> SystemNode:
    """Builds a managed System 'EthPort' with one Observation Point for loss of signal."""
    node = SystemNode("EthPort", is_managed_boundary=True)
    node.fh_agent.register_observation_point(
        ObservationPoint("los", "EthPort", "los_bits", current_value=0),
        ConditionDetection("los", "LOS", lambda bits: bits >= 10),
        "EthernetLinkFailure"
    )
    return node


# --- Appendix D.I Logging ---

def test_log_collects_the_notifications_its_discriminator_selects_with_event_time():
    """
    A log created with a discriminator records only the selected Notifications. Each
    record carries the time of the event, not only the time it was written.
    """
    node = ethernet_port()
    node.log_service.create_log("state_changes", lambda n: isinstance(n, StateNotification))
    node.log_service.create_log("everything")

    node.inject_telemetry("los", 10, timestamp=100.0)
    node.inject_telemetry("los", 0, timestamp=160.0)

    state_records = node.log_service.records("state_changes")
    assert [r.event_type for r in state_records] == ["StateNotification", "StateNotification"]
    assert [r.event_time for r in state_records] == [100.0, 160.0]
    assert [r.attributes["operational_state"] for r in state_records] == ["disabled", "enabled"]
    assert all(r.managed_object == "System=EthPort" for r in state_records)
    assert all(r.logged_time >= 160.0 for r in state_records)  # written now, long after the event time
    assert len(node.log_service.records("everything")) == 4  # 2 Alarm and 2 State Notifications


def test_log_can_be_suspended_and_deleted_and_is_bounded():
    """
    Logs are under the trouble shooter's control: a suspended log records nothing, a
    deleted log is gone, and a full log drops its oldest records.
    """
    node = ethernet_port()
    log = node.log_service.create_log("recent", max_records=2)

    node.log_service.set_enabled("recent", False)
    node.inject_telemetry("los", 10, timestamp=1.0)
    assert log.records == []

    node.log_service.set_enabled("recent", True)
    node.inject_telemetry("los", 0, timestamp=2.0)
    node.inject_telemetry("los", 10, timestamp=3.0)
    assert [r.event_time for r in log.records] == [3.0, 3.0]  # only the 2 newest of 4 records

    with pytest.raises(ValueError):
        node.log_service.create_log("recent")

    node.log_service.delete_log("recent")
    assert "recent" not in node.log_service.logs


# --- Appendix D.II Performance Monitoring ---

def test_performance_counters_follow_the_fault_handling_activity():
    """
    The FH Agent counts what its Stereotypes do: conditions, Errors, suppressions,
    recoveries and reports. One fault that is raised and ceased is counted once each.
    """
    node = ethernet_port()

    node.inject_telemetry("los", 10)
    node.inject_telemetry("los", 0)

    counters = node.fh_agent.performance.snapshot()
    assert counters["abnormal_conditions"] == 1
    assert counters["permanent_abnormal_conditions"] == 1
    assert counters["fault_threads"] == 2
    assert (counters["errors_raised"], counters["errors_ceased"]) == (1, 1)
    assert (counters["failures_raised"], counters["failures_ceased"]) == (1, 1)
    assert counters["errors_suppressed"] == 0


def test_performance_counters_count_suppression_and_recovery():
    """Suppressed Errors and successful and failed recoveries have their own counters."""
    node = ethernet_port()
    node.fh_agent.register_observation_point(
        ObservationPoint("crc", "EthPort", "crc_errors", current_value=0),
        ConditionDetection("crc", "CRCErrors", lambda errors: errors > 100),
        "FrameErrors"
    )
    node.fh_agent.suppression.add_rule("EthernetLinkFailure", "FrameErrors")
    node.fh_agent.recovery.register_procedure("EthernetLinkFailure", lambda error: (False, None))

    node.inject_telemetry("los", 10)     # recovery fails, Failure is raised
    node.inject_telemetry("crc", 500)    # suppressed by the link failure

    counters = node.fh_agent.performance
    assert counters.value("recoveries_failed") == 1
    assert counters.value("recoveries_succeeded") == 0
    assert counters.value("errors_suppressed") == 1


def test_performance_counters_can_be_extended_and_reset():
    """A new counter name starts a new counter; `reset` starts a new measurement period."""
    counters = PerformanceCounters()

    counters.increment("custom_events", by=3)
    assert counters.value("custom_events") == 3
    assert counters.value("unknown") == 0

    counters.reset()
    assert counters.value("custom_events") == 0


# --- Appendix D.III Tracing ---

def test_trace_records_state_variables_only_when_they_change_and_events_always():
    """
    Recording of state variables notes a variable only when its value changes;
    recording of events notes every pass of a trace point with its parameters.
    """
    trace = TraceRecorder()
    trace.enabled = True

    trace.record_state("link", "up", event_time=1.0)
    trace.record_state("link", "up", event_time=2.0)      # unchanged: not recorded
    trace.record_state("link", "down", event_time=3.0)
    trace.record_event("restart", event_time=4.0, reason="watchdog")

    assert [(r.kind, r.name, r.value, r.event_time) for r in trace.records] == [
        ("state", "link", "up", 1.0),
        ("state", "link", "down", 3.0),
        ("event", "restart", None, 4.0),
    ]
    assert trace.records[-1].parameters == {"reason": "watchdog"}


def test_disabled_trace_records_nothing():
    """Real time neutrality: tracing is off by default and a disabled recorder does no work."""
    trace = TraceRecorder()

    trace.record_state("link", "down")
    trace.record_event("restart")

    assert trace.records == []


def test_system_traces_its_state_its_fault_threads_and_its_failures_when_enabled():
    """
    With tracing enabled a System records how it reached its state: the Fault Thread
    that ran, the System Failure it raised, and the change of its External State.
    """
    node = ethernet_port()
    node.trace.enabled = True

    node.inject_telemetry("los", 10, timestamp=100.0)

    by_name = {record.name: record for record in node.trace.records}
    assert by_name["fault_thread"].parameters["op_id"] == "los"
    assert by_name["fault_thread"].parameters["is_raise"] is True
    assert by_name["system_failure"].parameters["failure_type"] == "EthernetLinkFailure"
    assert by_name["external_state.operational_state"].value == "disabled"
    assert by_name["external_state.availability_status"].value == ("failed",)
    assert all(record.event_time == 100.0 for record in node.trace.records)


# --- Appendix D.IV Post Mortem Dump ---

def test_post_mortem_dump_captures_the_fault_handling_state_of_a_system():
    """
    The dump holds what is needed to understand the situation afterwards: the State,
    the Observation Points, the Errors, the raised Failures, the recent Fault Threads
    and the counters.
    """
    node = ethernet_port()
    node.inject_telemetry("los", 10, timestamp=100.0)

    dump = post_mortem_dump(node)

    assert dump["system_id"] == "EthPort"
    assert dump["external_state"] == {"operational_state": "disabled", "availability_status": ["failed"]}
    assert dump["observation_points"][0]["fault_state"] == "active"
    assert dump["observation_points"][0]["current_value"] == "10"
    assert [(e["error_type"], e["state"]) for e in dump["errors"]] == [("EthernetLinkFailure", "prevalent")]
    assert [f["failure_type"] for f in dump["active_failures"]] == ["EthernetLinkFailure"]
    assert dump["recent_fault_threads"][0]["op_id"] == "los"
    assert dump["performance_counters"]["failures_raised"] == 1


def test_post_mortem_dump_is_stored_persistently_as_json(tmp_path):
    """`save_post_mortem_dump` writes the snapshot to a file that can be read back as JSON."""
    node = ethernet_port()
    node.inject_telemetry("los", 10)
    path = tmp_path / "dump.json"

    dump = save_post_mortem_dump(node, str(path))

    assert json.loads(path.read_text(encoding="utf-8")) == dump
