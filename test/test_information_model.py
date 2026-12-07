#!/usr/bin/env python3

"""
Author: Rajib Dash
Tests for the Information Model of a System (Sections 2.2.21-2.2.28 and 6.2, Appendix A).

They check the requirements a "healing" System puts on a "payload" System:

* Req_1/Req_4  one Information Model with Managed Objects for the System and its resources;
* Req_2        a Notification for every change of operational state or fault state;
* Req_3/Req_5  the dynamic status can be read at any time, on every level of the System;

and the specializations of the Information Model: the MIM with its MIB, and the
Service Model with Service Level Indicators.
"""

import pytest

from fault_handling_agent import (
    AlarmNotification, ConditionDetection, FailureNotification, InformationModel,
    ManagementInformationModel, ObservationPoint, ServiceModel, StateNotification, SystemNode
)


def ethernet_port(is_managed_boundary: bool = True) -> SystemNode:
    """Builds a System 'EthPort' with one Observation Point for loss of signal."""
    node = SystemNode("EthPort", is_managed_boundary=is_managed_boundary)
    node.fh_agent.register_observation_point(
        ObservationPoint("los", "EthPort", "los_bits", current_value=0),
        ConditionDetection("los", "LOS", lambda bits: bits >= 10),
        "EthernetLinkFailure"
    )
    return node


# --- Managed Objects and solicited access ---

def test_managed_objects_have_distinguished_names_attributes_and_relations():
    """
    A Managed Object is identified by "<class>=<instance>", exposes attributes that can
    be read at any time, and can be related to other Managed Objects. Adding an object
    that exists returns the existing one.
    """
    model = InformationModel("BTS1")
    port = model.add_managed_object("EthernetPort", "eth0", {"speed_mbps": 1000})
    model.add_managed_object("IPDevice", "ip0")
    model.relate("IPDevice=ip0", "DEPENDS_ON", port.dn)

    assert port.dn == "EthernetPort=eth0"
    assert model.add_managed_object("EthernetPort", "eth0", {"mtu": 1500}) is port
    assert model.read("EthernetPort=eth0") == {"speed_mbps": 1000, "mtu": 1500}
    assert model.managed_objects["IPDevice=ip0"].relations == [("DEPENDS_ON", "EthernetPort=eth0")]
    assert model.find("ip0") is model.managed_objects["IPDevice=ip0"]
    assert model.find("unknown") is None

    with pytest.raises(KeyError):
        model.read("EthernetPort=eth9")
    with pytest.raises(KeyError):
        model.relate("IPDevice=ip0", "DEPENDS_ON", "EthernetPort=eth9")


def test_mib_is_the_snapshot_of_all_managed_object_instances():
    """The MIB of a MIM lists every Managed Object instance with class, attributes and relations."""
    mim = ManagementInformationModel("BTS1")
    mim.add_managed_object("EthernetPort", "eth0", {"operational_state": "enabled"})

    assert mim.mib() == {
        "EthernetPort=eth0": {
            "class": "EthernetPort",
            "attributes": {"operational_state": "enabled"},
            "relations": []
        }
    }


# --- Event reporting ---

def test_subscribers_receive_the_notifications_their_discriminator_selects():
    """
    Event reporting (ITU-T X.734): every published Notification gets the next sequence
    number and is logged; a subscriber receives the Notifications that pass its
    discriminator, until it unsubscribes.
    """
    model = InformationModel("Sys")
    everything, states_only = [], []
    model.subscribe(everything.append)
    subscription = model.subscribe(states_only.append, lambda n: isinstance(n, StateNotification))

    state = model.publish(StateNotification(
        source_system="Sys", managed_object="System=Sys", event_time=1.0, operational_state="disabled"
    ))
    failure = model.publish(FailureNotification(
        source_system="Sys", managed_object="System=Sys", event_time=2.0, is_raise=True
    ))

    assert (state.sequence_number, failure.sequence_number) == (1, 2)
    assert everything == [state, failure]
    assert states_only == [state]
    assert model.notification_log == [state, failure]

    model.unsubscribe(subscription)
    model.publish(StateNotification(
        source_system="Sys", managed_object="System=Sys", event_time=3.0, operational_state="enabled"
    ))
    assert states_only == [state]


def test_system_issues_alarm_and_state_notifications_for_a_failure_and_its_cease():
    """
    Appendix A, Req_2: when a fault disables a managed System it issues one raise Alarm
    Notification and one State Notification; when the fault is gone, one cease Alarm
    Notification and one State Notification. Each refers to the System's Managed Object
    and carries the time of the event.
    """
    node = ethernet_port()
    received = []
    node.information_model.subscribe(received.append)

    node.inject_telemetry("los", 10, timestamp=100.0)

    alarm, state = received
    assert isinstance(alarm, AlarmNotification) and alarm.is_raise
    assert alarm.managed_object == "System=EthPort" and alarm.event_time == 100.0
    assert alarm.failure["failure_type"] == "EthernetLinkFailure"
    assert isinstance(state, StateNotification)
    assert (state.operational_state, state.availability_status) == ("disabled", ["failed"])
    assert state.previous_operational_state == "enabled"

    node.inject_telemetry("los", 0, timestamp=160.0)

    cease, enabled = received[2:]
    assert isinstance(cease, AlarmNotification) and not cease.is_raise and cease.event_time == 160.0
    assert cease.failure["alarm_state"] == "ceased"
    assert (enabled.operational_state, enabled.availability_status) == ("enabled", [])


def test_system_without_managing_system_issues_plain_failure_notifications():
    """A System that does not report to a Managing System issues Failure Notifications, not Alarms."""
    node = ethernet_port(is_managed_boundary=False)
    received = []
    node.information_model.subscribe(received.append, lambda n: isinstance(n, FailureNotification))

    node.inject_telemetry("los", 10)

    assert type(received[0]) is FailureNotification
    assert not isinstance(node.information_model, ManagementInformationModel)


def test_every_alarm_refers_to_a_managed_object_of_the_failed_entity():
    """
    "An MO for every Alarm" (Appendix C): an Alarm about a resource other than the
    System itself refers to a Managed Object of that resource, which is created in
    the Information Model if needed and lists the raised Failure.
    """
    ems = SystemNode("EMS", is_managed_boundary=True)
    ems.fh_agent.register_observation_point(
        ObservationPoint("alarm_NE1", "NE1_Eth1", "alarm_state", current_value="ceased"),
        ConditionDetection("alarm_NE1", "NE1_LinkDown", lambda state: state == "raised"),
        "LinkFailure"
    )
    received = []
    ems.information_model.subscribe(received.append, lambda n: isinstance(n, AlarmNotification))

    ems.inject_telemetry("alarm_NE1", "raised")

    assert received[0].managed_object == "Resource=NE1_Eth1"
    assert ems.information_model.read("Resource=NE1_Eth1") == {"active_failures": ["LinkFailure"]}

    ems.inject_telemetry("alarm_NE1", "ceased")
    assert ems.information_model.read("Resource=NE1_Eth1") == {"active_failures": []}


def test_secondary_dependency_fault_issues_only_a_state_notification():
    """
    A Depender whose Dependee is disabled changes its own State but does not issue a
    Failure Notification, because 'Lower layer Service Fault' is a secondary fault.
    """
    eth = ethernet_port()
    ip = SystemNode("IPInterface", is_managed_boundary=True)
    ip.add_dependee(eth)
    received = []
    ip.information_model.subscribe(received.append)

    eth.inject_telemetry("los", 10)

    assert [n.kind for n in received] == ["StateNotification"]
    assert received[0].availability_status == ["dependent"]


# --- Exposed State ---

def test_exposed_state_covers_the_system_its_dependees_and_its_sub_systems():
    """
    Appendix A, Req_3 and Req_5: the Exposed State can be read at any time and covers
    the System's own State and raised Failures, the Dependees it knows, and - by
    inclusion - the Exposed State of its sub-Systems.
    """
    eth = ethernet_port()
    ip = SystemNode("IPInterface", is_managed_boundary=True)
    ip.add_dependee(eth)
    bts = SystemNode("BTS", is_managed_boundary=True)
    bts.add_subsystem(eth)
    eth.inject_telemetry("los", 10)

    exposed = bts.exposed_state()
    eth_exposed = exposed["sub_systems"]["EthPort"]

    assert exposed["external_state"] == {"operational_state": "enabled", "availability_status": []}
    assert eth_exposed["external_state"] == {"operational_state": "disabled", "availability_status": ["failed"]}
    assert [f["failure_type"] for f in eth_exposed["active_failures"]] == ["EthernetLinkFailure"]

    ip_exposed = ip.exposed_state()
    assert ip_exposed["managed_objects"]["System=EthPort"] == {"operational_state": "disabled"}
    assert ip_exposed["managed_objects"]["System=IPInterface"]["availability_status"] == ["dependent"]
    assert ip_exposed["active_failures"] == []  # the secondary fault is not exposed as a Failure


# --- Service Model ---

def test_service_model_tells_which_service_level_indicators_violate_the_agreement():
    """
    A Service Model describes a Service instance with its SLA (agreed minimum per
    indicator) and measured SLIs; `violated_slis` lists the indicators below the agreement.
    """
    services = ServiceModel("Producer")
    services.add_service("backhaul", sla={"availability": 0.999, "throughput_mbps": 100.0})

    assert services.violated_slis("backhaul") == []  # nothing measured yet

    services.update_sli("backhaul", "availability", 0.9995)
    services.update_sli("backhaul", "throughput_mbps", 80.0)

    assert services.violated_slis("backhaul") == ["throughput_mbps"]

    with pytest.raises(KeyError):
        services.violated_slis("unknown")


def test_consumer_signals_the_sla_violation_found_in_the_service_model_to_the_producer():
    """
    Section 5.6: the consumer supervises the delivered Service with the Service Model
    and, when the SLA is violated, informs the producer, which starts a Fault Thread.
    """
    producer = SystemNode("Producer", information_model=ServiceModel("Producer"))
    consumer = SystemNode("Consumer")
    consumer.add_dependee(producer)
    services = producer.information_model
    assert isinstance(services, ServiceModel)
    services.add_service("backhaul", sla={"throughput_mbps": 100.0})
    services.update_sli("backhaul", "throughput_mbps", 40.0)

    emitted = consumer.signal_sla_violation("Producer", violated=bool(services.violated_slis("backhaul")))

    assert [(f.failed_entity, f.failure_type) for f in emitted] == [("Producer", "SLAViolation")]
