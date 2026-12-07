#!/usr/bin/env python3

"""
Author: Rajib Dash
Tests for fault handling across related Systems (Sections 5.3, 5.6, 5.8 and 6.1.5,
and Appendix B).

Systems are related in two ways:

* dependency: a Depender observes the External State of its Dependees; when a
  Dependee is disabled the Depender manifests 'Lower layer Service Fault' and
  suppresses its own (secondary) Errors;
* hierarchy: a superior System observes the System Failures of its sub-Systems and
  continues the Fault Thread on its own level (a "super Fault Thread").
"""

from typing import Any

import pytest

from fault_handling_agent import (
    AvailabilityStatus, ConditionDetection, ObservationPoint, OperationalState, ReportClass,
    SystemNode, TimeFilter
)
from fault_handling_agent.models import LOWER_LAYER_SERVICE_DEGRADED, LOWER_LAYER_SERVICE_FAULT


def watch(node: SystemNode, op_id: str, guard, error_type: str, initial: Any = 0, **options) -> None:
    """
    Registers an Observation Point `op_id` on `node`. `guard(value)` is the guard
    criterion: when it returns True the Error `error_type` is manifested.
    """
    node.fh_agent.register_observation_point(
        ObservationPoint(op_id, node.system_id, op_id, current_value=initial),
        ConditionDetection(op_id, f"{op_id}:{error_type}", guard),
        error_type,
        **options
    )


def events(failures) -> list:
    """Reduces System Failures to (failed entity, failure type, alarm state) for comparison."""
    return [(f.failed_entity, f.failure_type, f.alarm_state.value) for f in failures]


def transport_stack():
    """
    Builds Ethernet <- IP <- S1-C service, each a managed System. The Ethernet port and
    the IP interface have a native fault each; the service treats a lower layer fault
    as a Service Alarm.
    """
    eth = SystemNode("Eth", is_managed_boundary=True)
    ip = SystemNode("IP", is_managed_boundary=True)
    service = SystemNode("S1C", is_managed_boundary=True)
    ip.add_dependee(eth)
    service.add_dependee(ip)
    watch(eth, "los", lambda bits: bits >= 10, "EthernetLinkFailure")
    watch(ip, "arp", lambda reachable: not reachable, "IPInterfaceDown", initial=True)
    service.fh_agent.service_impacting_errors.add(LOWER_LAYER_SERVICE_FAULT)
    return eth, ip, service


# --- Dependency chains (Section 5.8.1, Appendix B) ---

def test_dependency_chain_reports_the_root_cause_and_the_service_impact_and_clears_both():
    """
    Dependency chain (Section 5.8.1, Appendix B): an Ethernet link failure yields exactly
    one Resource Alarm for the root cause and one Service Alarm at the service on top. The
    layers in between become disabled/dependent without alarms. When the link recovers,
    both alarms cease and every layer is enabled again.
    """
    eth, ip, service = transport_stack()

    raised = eth.inject_telemetry("los", 10)

    assert events(raised) == [
        ("Eth", "EthernetLinkFailure", "raised"),
        ("S1C", LOWER_LAYER_SERVICE_FAULT, "raised"),
    ]
    assert [f.report_class for f in raised] == [ReportClass.RESOURCE_ALARM, ReportClass.SERVICE_ALARM]
    for depender in (ip, service):
        assert depender.external_state.operational_state == OperationalState.DISABLED
        assert depender.external_state.availability_status == {AvailabilityStatus.DEPENDENT}

    ceased = eth.inject_telemetry("los", 0)

    assert events(ceased) == [
        ("Eth", "EthernetLinkFailure", "ceased"),
        ("S1C", LOWER_LAYER_SERVICE_FAULT, "ceased"),
    ]
    for system in (eth, ip, service):
        assert system.external_state.operational_state == OperationalState.ENABLED
        assert system.external_state.availability_status == set()


def test_secondary_error_during_a_dependee_outage_is_never_reported():
    """
    A native Error of a Depender during the outage of its Dependee is a secondary fault:
    neither its raise nor its cease is reported.
    """
    eth, ip, _ = transport_stack()
    eth.inject_telemetry("los", 10)

    assert ip.inject_telemetry("arp", False) == []
    assert ip.inject_telemetry("arp", True) == []


def test_native_error_that_outlives_the_dependee_outage_is_reported():
    """
    A native Error that is still prevalent when the Dependee is back is no longer
    secondary: it is reported, and the Depender is disabled/failed.
    """
    eth, ip, _ = transport_stack()
    eth.inject_telemetry("los", 10)
    ip.inject_telemetry("arp", False)

    # The link is back but the IP interface is still unreachable: now it is a fault of its own
    after_link_recovery = eth.inject_telemetry("los", 0)

    assert ("IP", "IPInterfaceDown", "raised") in events(after_link_recovery)
    assert ip.external_state.operational_state == OperationalState.DISABLED
    assert ip.external_state.availability_status == {AvailabilityStatus.FAILED}

    assert ("IP", "IPInterfaceDown", "ceased") in events(ip.inject_telemetry("arp", True))


def test_depender_stays_disabled_until_all_its_dependees_have_recovered():
    """
    A Depender with two non-redundant Dependees stays disabled/dependent until the last
    disabled Dependee has recovered.
    """
    power_a, power_b, board = SystemNode("PowerA"), SystemNode("PowerB"), SystemNode("Board")
    board.add_dependee(power_a)
    board.add_dependee(power_b)
    for supply in (power_a, power_b):
        watch(supply, "output", lambda volts: volts < 11, "PowerSupplyFailure", initial=12)

    power_a.inject_telemetry("output", 0)
    power_b.inject_telemetry("output", 0)
    power_a.inject_telemetry("output", 12)

    assert board.external_state.operational_state == OperationalState.DISABLED
    assert board.external_state.availability_status == {AvailabilityStatus.DEPENDENT}

    power_b.inject_telemetry("output", 12)

    assert board.external_state.operational_state == OperationalState.ENABLED


# --- Redundant Dependees (Appendix B: 'SCTP Association' over several 'SCTP Path') ---

def sctp_association():
    """Builds an SCTP association that depends on two redundant SCTP paths."""
    association = SystemNode("SCTP_Assoc", is_managed_boundary=True, redundant_dependees=True)
    paths = [SystemNode("SCTP_Path_1"), SystemNode("SCTP_Path_2")]
    for path in paths:
        association.add_dependee(path)
        watch(path, "heartbeat", lambda timed_out: timed_out, "SCTPPathFailure", initial=False)
    association.fh_agent.service_impacting_errors.update({LOWER_LAYER_SERVICE_FAULT, LOWER_LAYER_SERVICE_DEGRADED})
    return association, paths


def test_redundant_dependees_degrade_the_depender_until_all_of_them_are_disabled():
    """
    Redundant Dependees (Appendix B, 'SCTP Association'): one of two paths down degrades the
    association, both down disable it, and the reports follow each change.
    """
    association, (path_1, path_2) = sctp_association()

    one_down = path_1.inject_telemetry("heartbeat", True)

    assert ("SCTP_Assoc", LOWER_LAYER_SERVICE_DEGRADED, "raised") in events(one_down)
    assert association.external_state.operational_state == OperationalState.ENABLED
    assert association.external_state.availability_status == {AvailabilityStatus.DEGRADED}

    both_down = path_2.inject_telemetry("heartbeat", True)

    assert ("SCTP_Assoc", LOWER_LAYER_SERVICE_FAULT, "raised") in events(both_down)
    assert ("SCTP_Assoc", LOWER_LAYER_SERVICE_DEGRADED, "ceased") in events(both_down)
    assert association.external_state.operational_state == OperationalState.DISABLED
    assert association.external_state.availability_status == {AvailabilityStatus.DEPENDENT}

    one_back = path_1.inject_telemetry("heartbeat", False)

    assert ("SCTP_Assoc", LOWER_LAYER_SERVICE_FAULT, "ceased") in events(one_back)
    assert ("SCTP_Assoc", LOWER_LAYER_SERVICE_DEGRADED, "raised") in events(one_back)
    assert association.external_state.availability_status == {AvailabilityStatus.DEGRADED}

    path_2.inject_telemetry("heartbeat", False)

    assert association.external_state.operational_state == OperationalState.ENABLED
    assert association.external_state.availability_status == set()
    assert association.fh_agent.reporting.active_failures == {}


def test_native_error_is_not_suppressed_while_redundant_dependees_only_degrade():
    """
    While redundant Dependees only degrade the Depender its Service is still delivered, so
    its native Errors are real faults and are reported.
    """
    association, (path_1, _) = sctp_association()
    watch(association, "state", lambda state: state == "aborted", "AssociationAborted", initial="established")
    path_1.inject_telemetry("heartbeat", True)

    raised = association.inject_telemetry("state", "aborted")

    assert events(raised) == [("SCTP_Assoc", "AssociationAborted", "raised")]


# --- System hierarchy: super Fault Threads and recovery chains (Sections 5.3, 5.9) ---

def device_controller():
    """Builds a device controller whose sub-System 'HW_1' reports 'HWFailure' when its self test fails."""
    controller = SystemNode("DeviceController", is_managed_boundary=True)
    hw_device = SystemNode("HW_1")
    controller.add_subsystem(hw_device)
    watch(hw_device, "selftest", lambda result: result == "failed", "HWFailure", initial="passed")
    controller.observe_subsystem_failure("HW_1", "HWFailure", error_type="MissingHWDevice")
    return controller, hw_device


def test_superior_system_recovers_from_the_failure_of_a_sub_system():
    """
    Recovery chain across the System hierarchy (Section 5.9.1, Figure 41): the sub-System
    reports a Failure it cannot recover from; the superior System observes it and recovers
    by activating a standby device.
    """
    controller, hw_device = device_controller()
    activated_for = []

    def activate_standby_device(error):
        """Recovery procedure of the controller: notes the failed device and succeeds."""
        activated_for.append(error.failed_entity)
        return True, None

    controller.fh_agent.recovery.register_procedure("MissingHWDevice", activate_standby_device)

    emitted = hw_device.inject_telemetry("selftest", "failed")

    # The sub-System asks for help; the controller recovers and has nothing to report itself
    assert events(emitted) == [("HW_1", "HWFailure", "raised")]
    assert activated_for == ["HW_1"]
    assert controller.fh_agent.thread_history[-1].recovered
    assert controller.external_state.operational_state == OperationalState.ENABLED


def test_superior_system_escalates_a_sub_system_failure_it_cannot_recover_from():
    """
    A superior System that cannot recover either reports the Failure on its own level, and
    ceases it when the Failure of the sub-System ceases.
    """
    controller, hw_device = device_controller()

    emitted = hw_device.inject_telemetry("selftest", "failed")

    assert events(emitted) == [("HW_1", "HWFailure", "raised"), ("HW_1", "MissingHWDevice", "raised")]
    assert emitted[1].report_class == ReportClass.RESOURCE_ALARM  # the controller reports to a Managing System

    ceased = hw_device.inject_telemetry("selftest", "passed")

    assert events(ceased) == [("HW_1", "HWFailure", "ceased"), ("HW_1", "MissingHWDevice", "ceased")]


def test_observing_failures_of_an_unknown_sub_system_is_rejected():
    """A System can only observe the Failures of its own sub-Systems."""
    controller = SystemNode("DeviceController")

    with pytest.raises(KeyError):
        controller.observe_subsystem_failure("HW_9", "HWFailure", error_type="MissingHWDevice")


def test_removed_sub_system_is_not_observed_any_more_and_its_failure_is_ceased():
    """
    When a sub-System is removed, e.g. because the device is deleted, the Failure the
    superior System reported for it is ceased at once, also if a filter would hold it
    for a reset time, and later Failures of the removed sub-System are not observed.
    """
    controller = SystemNode("DeviceController", is_managed_boundary=True)
    hw_device = SystemNode("HW_1")
    controller.add_subsystem(hw_device)
    watch(hw_device, "selftest", lambda result: result == "failed", "HWFailure", initial="passed")
    controller.observe_subsystem_failure(
        "HW_1", "HWFailure", error_type="MissingHWDevice",
        filter_obj=TimeFilter(duration_sec=0.0, reset_duration_sec=60.0)
    )
    hw_device.inject_telemetry("selftest", "failed", 1.0)
    assert controller.external_state.operational_state == OperationalState.DISABLED

    ceased = controller.remove_subsystem("HW_1", 2.0)

    assert events(ceased) == [("HW_1", "MissingHWDevice", "ceased")]
    assert ceased[0].cease_time == 2.0
    assert controller.external_state.operational_state == OperationalState.ENABLED
    assert controller.sub_systems == {} and hw_device.superior is None
    assert events(hw_device.inject_telemetry("selftest", "passed", 3.0)) == [("HW_1", "HWFailure", "ceased")]
    assert events(hw_device.inject_telemetry("selftest", "failed", 4.0)) == [("HW_1", "HWFailure", "raised")]


def test_observation_of_one_failure_type_can_be_ended_while_others_continue():
    """
    A superior System can stop observing one type of Failure of a sub-System and keep
    observing the others. Ending an observation that does not exist is rejected.
    """
    controller, hw_device = device_controller()
    watch(hw_device, "temp", lambda celsius: celsius > 90, "Overheated", initial=40)
    controller.observe_subsystem_failure("HW_1", "Overheated", error_type="HotHWDevice")
    hw_device.inject_telemetry("selftest", "failed", 1.0)
    hw_device.inject_telemetry("temp", 95, 1.0)

    ceased = controller.stop_observing_subsystem_failure("HW_1", "HWFailure", 2.0)

    assert events(ceased) == [("HW_1", "MissingHWDevice", "ceased")]
    assert [f.failure_type for f in controller.fh_agent.reporting.active_failures.values()] == ["HotHWDevice"]
    assert events(hw_device.inject_telemetry("temp", 40, 3.0)) == [
        ("HW_1", "Overheated", "ceased"), ("HW_1", "HotHWDevice", "ceased")
    ]
    with pytest.raises(KeyError):
        controller.stop_observing_subsystem_failure("HW_1", "HWFailure")


# --- Service outages detected by the consumer (Section 5.6) ---

def test_sla_violation_from_the_consumer_starts_a_fault_thread_in_the_producer():
    """
    Consumer detected Service Failure (Section 5.6, Figure 30): the SLA violation is an
    Observation Point of the producer. The producer becomes degraded and reports it;
    withdrawing the violation ceases the report.
    """
    consumer, producer = SystemNode("Consumer"), SystemNode("Producer")
    consumer.add_dependee(producer)

    raised = consumer.signal_sla_violation("Producer", timestamp=5.0)

    assert events(raised) == [("Producer", "SLAViolation", "raised")]
    assert raised[0].raise_time == 5.0
    assert producer.external_state.operational_state == OperationalState.ENABLED
    assert producer.external_state.availability_status == {AvailabilityStatus.DEGRADED}
    assert consumer.external_state.operational_state == OperationalState.ENABLED

    ceased = consumer.signal_sla_violation("Producer", violated=False, timestamp=9.0)

    assert events(ceased) == [("Producer", "SLAViolation", "ceased")]
    assert producer.external_state.availability_status == set()


def test_producer_can_recover_from_an_sla_violation_by_itself():
    """
    A producer with a recovery procedure for the SLA violation heals itself and reports nothing.
    """
    consumer, producer = SystemNode("Consumer"), SystemNode("Producer")
    consumer.add_dependee(producer)
    producer.fh_agent.recovery.register_procedure("SLAViolation", lambda error: (True, None))

    assert consumer.signal_sla_violation("Producer") == []
    assert producer.external_state.availability_status == set()


# --- Correlation based on dynamic bindings (Section 6.1.5) ---

def powered_board():
    """Builds a board that depends on a power supply and monitors its incoming power."""
    psu = SystemNode("PSU", is_managed_boundary=True)
    board = SystemNode("Board", is_managed_boundary=True)
    board.add_dependee(psu)
    watch(psu, "output", lambda volts: volts < 11, "PowerSupplyFailure", initial=12)
    watch(board, "vin", lambda volts: volts < 11, "IncomingPowerLow", initial=12)
    board.fh_agent.correlation.add_rule(
        rule_name="broken_power_cable",
        required_errors={"IncomingPowerLow"},
        time_window=5.0,
        root_error_type="BrokenPowerDistributionCable",
        target_entity="PowerCable_PSU_Board",
        dependee_state=OperationalState.ENABLED
    )
    return psu, board


def test_poor_input_while_the_provider_is_enabled_is_correlated_to_a_broken_connection():
    """
    Section 6.1.5: poor incoming power while the provider is enabled is correlated to a
    broken power cable, which replaces the original Error.
    """
    _, board = powered_board()

    raised = board.inject_telemetry("vin", 3)

    assert events(raised) == [("PowerCable_PSU_Board", "BrokenPowerDistributionCable", "raised")]


def test_poor_input_while_the_provider_is_disabled_is_suppressed():
    """
    Section 6.1.5: poor incoming power while the provider is disabled is a secondary fault
    and is suppressed.
    """
    psu, board = powered_board()

    assert events(psu.inject_telemetry("output", 0)) == [("PSU", "PowerSupplyFailure", "raised")]
    assert board.inject_telemetry("vin", 3) == []
