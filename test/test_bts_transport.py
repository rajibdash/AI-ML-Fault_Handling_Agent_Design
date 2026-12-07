#!/usr/bin/env python3

"""
Author: Rajib Dash
Tests for the base station transport example (Appendix B) and the resource model it is
built on (Section 6.1).

The scenarios follow Appendix B.IV: an Ethernet link failure must not cause an alarm
storm. The Alarm view shall contain one Ethernet Link Alarm and one Service Alarm per
lost Service, and nothing else.
"""

import pytest

from fault_handling_agent import (
    AvailabilityStatus, ConditionDetection, ObservationPoint, OperationalState, ReportClass,
    ResourceModel, ServiceState, measure_issuing_accuracy
)
from fault_handling_agent.bts_transport import build_bts_transport


def events(failures) -> list:
    """Reduces System Failures to (failed entity, failure type, alarm state) for comparison."""
    return [(f.failed_entity, f.failure_type, f.alarm_state.value) for f in failures]


# --- Appendix B.IV: alarm storm as consequence of an Ethernet link failure ---

def test_ethernet_link_failure_yields_one_link_alarm_and_one_alarm_per_lost_service():
    """
    The whole transport stack (28 resources) depends on the backhaul link. When it
    fails, exactly four Alarms are issued: the Ethernet Link Alarm (Root Cause, with
    its Corrective Action) and one Service Alarm each for the MME control plane, the
    inter BTS control plane and cell access. Every other resource becomes
    disabled/dependent silently. The issuing accuracy is 1.
    """
    bts = build_bts_transport()

    raised = bts.set_ethernet_link(up=False, timestamp=100.0)

    assert events(raised) == [
        ("BTS1_SFP_Transceiver", "Ethernet Link Failure", "raised"),
        ("BTS1_MME_Control_Plane", "MME-BTS Control Plane Missing", "raised"),
        ("BTS1_Inter_BTS_Control_Plane", "Inter BTS Control Plane Missing", "raised"),
        ("BTS1_Cell_Access", "Cell Failure", "raised"),
    ]
    assert [f.report_class for f in raised] == [ReportClass.RESOURCE_ALARM] + [ReportClass.SERVICE_ALARM] * 3
    assert raised[0].corrective_action is not None
    assert bts.poll(now=110.0) == []  # nothing follows later
    assert measure_issuing_accuracy(
        [(f.failed_entity, f.failure_type) for f in raised], bts.alarm_view()
    ) == 1.0

    dependent = [
        node for node in bts.model.resources.values()
        if node.external_state.availability_status == {AvailabilityStatus.DEPENDENT}
    ]
    assert len(dependent) == len(bts.model.resources) - 1  # all but the transceiver itself
    assert bts.transceiver.external_state.availability_status == {AvailabilityStatus.FAILED}


def test_secondary_symptoms_during_the_link_failure_raise_no_alarm():
    """
    While the link is down, the protocol entities above it see their own symptoms
    (SCTP heartbeats time out, the next hop is unreachable). These are Secondary Faults
    and must not appear in the Alarm view, neither when they come nor when they go.
    """
    bts = build_bts_transport()
    bts.set_ethernet_link(up=False, timestamp=100.0)
    alarm_view = bts.alarm_view()

    assert bts.set_sctp_path("S1C1", 0, up=False, timestamp=101.0) == []
    assert bts.set_ip_reachability(False, timestamp=101.0) == []
    assert bts.set_sctp_path("S1C1", 0, up=True, timestamp=102.0) == []
    assert bts.set_ip_reachability(True, timestamp=102.0) == []

    assert bts.alarm_view() == alarm_view


def test_link_recovery_ceases_all_alarms_and_enables_every_resource():
    """When the link is restored, the four Alarms cease and every resource is enabled again."""
    bts = build_bts_transport()
    bts.set_ethernet_link(up=False, timestamp=100.0)

    ceased = bts.set_ethernet_link(up=True, timestamp=200.0)

    assert [state for _, _, state in events(ceased)] == ["ceased"] * 4
    assert bts.alarm_view() == []
    assert all(
        node.external_state.operational_state == OperationalState.ENABLED
        and node.external_state.availability_status == set()
        for node in bts.model.resources.values()
    )


# --- "Real" faults on protocol level while the underlying layer works ---

def test_single_sctp_path_failure_is_a_resource_alarm_without_service_impact():
    """
    One SCTP path fails because of trouble at the remote endpoint while the link works.
    That is a real fault of the path: it is reported. The association still has another
    path, so it is enabled/degraded and no Service is affected.
    """
    bts = build_bts_transport()

    raised = bts.set_sctp_path("S1C1", 0, up=False, timestamp=100.0)

    assert events(raised) == [("BTS1_S1C1_SCTP_Path1", "SCTPPathFailure", "raised")]
    assert bts.poll(now=110.0) == []
    association = bts.associations["S1C1"]
    assert association.external_state.operational_state == OperationalState.ENABLED
    assert association.external_state.availability_status == {AvailabilityStatus.DEGRADED}
    assert bts.endpoints["S1C1"].external_state.operational_state == OperationalState.ENABLED


def test_losing_one_of_two_mme_connections_degrades_the_control_plane_service():
    """
    All SCTP paths of one S1-C endpoint fail: its association and the endpoint are
    disabled. One of the two MME connections is lost, so the Service Alarm
    "MME-BTS Control Plane Degraded" is raised once the condition has lasted.
    """
    bts = build_bts_transport()
    bts.set_sctp_path("S1C1", 0, up=False, timestamp=100.0)

    second = bts.set_sctp_path("S1C1", 1, up=False, timestamp=101.0)

    assert events(second) == [("BTS1_S1C1_SCTP_Path2", "SCTPPathFailure", "raised")]
    assert bts.endpoints["S1C1"].external_state.operational_state == OperationalState.DISABLED

    degraded = bts.poll(now=103.0)
    assert events(degraded) == [("BTS1_MME_Control_Plane", "MME-BTS Control Plane Degraded", "raised")]
    assert degraded[0].report_class == ReportClass.SERVICE_ALARM
    assert degraded[0].service_state == ServiceState.DEGRADED


def test_losing_all_mme_connections_replaces_degraded_by_missing():
    """
    When the last S1-C endpoint is lost as well, the control plane Service is gone:
    "MME-BTS Control Plane Missing" is raised and the "Degraded" Alarm ceases.
    """
    bts = build_bts_transport()
    for path_index in (0, 1):
        bts.set_sctp_path("S1C1", path_index, up=False, timestamp=100.0)
    bts.poll(now=103.0)
    bts.set_sctp_path("S1C2", 0, up=False, timestamp=110.0)

    last = bts.set_sctp_path("S1C2", 1, up=False, timestamp=111.0)

    assert ("BTS1_MME_Control_Plane", "MME-BTS Control Plane Missing", "raised") in events(last)
    assert ("BTS1_MME_Control_Plane", "MME-BTS Control Plane Degraded", "ceased") in events(last)
    assert ("BTS1_MME_Control_Plane", "MME-BTS Control Plane Missing") in bts.alarm_view()
    assert ("BTS1_MME_Control_Plane", "MME-BTS Control Plane Degraded") not in bts.alarm_view()


def test_losing_one_user_plane_path_is_a_rab_failure_and_losing_all_a_cell_failure():
    """Some GTP-U paths disabled -> "RAB Failure"; all disabled -> "Cell Failure"."""
    bts = build_bts_transport()

    bts.set_gtpu_path(0, up=False, timestamp=100.0)
    assert ("BTS1_Cell_Access", "RAB Failure", "raised") in events(bts.poll(now=102.0))

    all_down = bts.set_gtpu_path(1, up=False, timestamp=110.0)
    assert ("BTS1_Cell_Access", "Cell Failure", "raised") in events(all_down)
    assert ("BTS1_Cell_Access", "RAB Failure", "ceased") in events(all_down)


# --- Resource model (Section 6.1) ---

def test_resource_model_registers_resources_types_and_dependencies():
    """
    The resource model knows every resource object, its type and its dependency
    relations in both directions, and exposes the State of every resource.
    """
    model = ResourceModel("Server1")
    model.add_resource("Power Control", "PSU")
    model.add_resource("Board", "Board_1", depends_on=["PSU"])
    model.add_resource("Board", "Board_2", depends_on=["PSU"])

    assert [node.system_id for node in model.resources_of_type("Board")] == ["Board_1", "Board_2"]
    assert model.dependees_of("Board_1") == ["PSU"]
    assert model.dependers_of("PSU") == ["Board_1", "Board_2"]
    assert model.exposed_state()["Board_1"] == {
        "resource_type": "Board",
        "external_state": {"operational_state": "enabled", "availability_status": []},
        "depends_on": ["PSU"]
    }

    with pytest.raises(ValueError):
        model.add_resource("Board", "Board_1")
    with pytest.raises(KeyError):
        model.add_resource("Board", "Board_3", depends_on=["Unknown"])


def test_rebinding_to_a_standby_resource_restores_the_depender_without_rule_changes():
    """
    Redundancy switch (Section 6.1.5): the master power unit fails and the board is
    rebound to the slave. The board is enabled again and its fault handling is
    unchanged: it now follows the State of the slave and ignores the master.
    """
    model = ResourceModel("Server1")
    master = model.add_resource("Power Control", "PSU_Master")
    slave = model.add_resource("Power Control", "PSU_Slave")
    board = model.add_resource("Board", "Board_1", depends_on=["PSU_Master"])
    for unit in (master, slave):
        unit.fh_agent.register_observation_point(
            ObservationPoint("output", unit.system_id, "output_voltage", current_value=12),
            ConditionDetection("output", f"NoOutput_{unit.system_id}", lambda volts: volts < 11),
            "PowerUnitFailure"
        )
    master.inject_telemetry("output", 0)
    assert board.external_state.availability_status == {AvailabilityStatus.DEPENDENT}

    model.rebind("Board_1", "PSU_Master", "PSU_Slave")

    assert board.external_state.operational_state == OperationalState.ENABLED
    assert model.dependees_of("Board_1") == ["PSU_Slave"]
    assert model.dependers_of("PSU_Master") == []

    master.inject_telemetry("output", 12)   # the old binding no longer matters
    assert board.external_state.operational_state == OperationalState.ENABLED

    slave.inject_telemetry("output", 0)     # the new binding does
    assert board.external_state.availability_status == {AvailabilityStatus.DEPENDENT}

    with pytest.raises(KeyError):
        model.rebind("Board_1", "PSU_Master", "PSU_Slave")  # that binding no longer exists
