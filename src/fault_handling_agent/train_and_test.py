#!/usr/bin/env python3

"""
Author: Rajib Dash
AI model training and end-to-end verification scenarios for the Fault Handling Agent.

Each scenario builds a small System-of-Systems, injects a fault and checks that the
Fault Handling Agents behave as the architecture prescribes:

1. `test_bts_transport_alarm_storm`              Appendix B: an Ethernet link failure in a
   base station transport stack produces one Root Cause Alarm and one Service Alarm
   instead of an alarm storm (dynamic binding suppression, Section 5.8.1).
2. `test_ai_framework_and_inter_ne_correlation`  Sections 5.5 and 5.8.2: a Managing System
   with an AI Framework mines its Knowledge Base for topology, correlates the link
   failures of two connected network elements to a broken cable, and classifies
   fault episodes with a trained model.
3. `test_self_healing_and_assisted_recovery`     Sections 5.4.6 and 5.9.3: a partial
   recovery passes on what it achieved to the next System in the recovery chain.
4. `test_oran_alarm_raise_cease_and_reporting`   O-RAN.WG4.TS.MP.0 clause 11 and
   "Alarm Raise-Cease and Reporting": the FH Agents of the system functions of an O-RU
   feed its fault management function, which keeps the active-alarm-list and notifies
   the O-RU Controller.

Run all scenarios with  `python -m fault_handling_agent.train_and_test`  or the
installed command  `fha-verify`. They are also collected by pytest (test/test_e2e_scenarios.py).
"""

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]

from .models import ObservationPoint
from .stereotypes import ConditionDetection
from .agent_system import SystemNode
from .oran_fm import OranFaultManagement, common_alarm

def generate_synthetic_training_data(n_samples: int = 600) -> pd.DataFrame:
    """
    Generates normalized fault episodes for training the AI Framework ML classifier.

    Four kinds of episode are drawn at random, each with its typical features and the
    label the classifier shall learn:

        Ethernet link down        -> ROOT_CAUSE_RESOURCE
        power cascade (Dependee   -> SUPPRESS_SECONDARY
          disabled)
        cable break (peer link    -> CORRELATE_CABLE_BREAK
          failure)
        SCTP remote failure       -> ROOT_CAUSE_PROTOCOL

    Args:
        n_samples: number of episodes to generate.

    Returns:
        One episode per row with the columns `resource_type`, `error_type`,
        `dependee_state`, `burst_rate`, `metric_deviation` and `root_cause_label`.
    """
    rng = np.random.default_rng(42)
    records = []
    for _ in range(n_samples):
        scenario = rng.choice(["eth_link_down", "sctp_remote_fail", "cable_break", "power_cascade"])
        if scenario == "eth_link_down":
            records.append({
                "resource_type": "EthernetPort",
                "error_type": "LossOfSignal",
                "dependee_state": "enabled",
                "burst_rate": rng.uniform(0.1, 1.0),
                "metric_deviation": rng.uniform(0.8, 1.0),
                "root_cause_label": "ROOT_CAUSE_RESOURCE"
            })
        elif scenario == "power_cascade":
            records.append({
                "resource_type": "ServerPSU",
                "error_type": "IncomingPowerLow",
                "dependee_state": "disabled",
                "burst_rate": rng.uniform(0.5, 2.0),
                "metric_deviation": rng.uniform(0.9, 1.0),
                "root_cause_label": "SUPPRESS_SECONDARY"
            })
        elif scenario == "cable_break":
            records.append({
                "resource_type": "EthernetPort",
                "error_type": "LinkFail_Peer",
                "dependee_state": "enabled",
                "burst_rate": rng.uniform(0.1, 0.5),
                "metric_deviation": rng.uniform(0.7, 1.0),
                "root_cause_label": "CORRELATE_CABLE_BREAK"
            })
        else:
            records.append({
                "resource_type": "SCTP_Path",
                "error_type": "HeartbeatTimeout",
                "dependee_state": "enabled",
                "burst_rate": rng.uniform(0.2, 1.5),
                "metric_deviation": rng.uniform(0.5, 0.9),
                "root_cause_label": "ROOT_CAUSE_PROTOCOL"
            })
    return pd.DataFrame(records)


def test_bts_transport_alarm_storm():
    """
    Appendix B Scenario: Ethernet Link Failure in Base Station (BTS) Transport Stack.
    Hierarchy: Ethernet_Link -> IP_Layer -> SCTP_Path -> S1_C_Service.
    Verifies that an Ethernet link failure produces ONLY:
      1. One Root Cause Resource Alarm (Ethernet Link)
      2. One Service Failure Notification (S1-C Control Plane Missing)
      3. Complete suppression of intermediate IP and SCTP secondary alarms.
    """
    print("\n--- TEST 1: BTS Transport Alarm Storm Prevention (Appendix B) ---")
    eth_node = SystemNode("BTS_EthPort_0", is_managed_boundary=True)
    ip_node = SystemNode("BTS_IP_Interface_0", is_managed_boundary=True)
    sctp_node = SystemNode("BTS_SCTP_Path_0", is_managed_boundary=True)
    s1c_service = SystemNode("BTS_S1C_Service", is_managed_boundary=True)

    # Dynamic Dependency Bindings
    ip_node.add_dependee(eth_node)
    sctp_node.add_dependee(ip_node)
    s1c_service.add_dependee(sctp_node)

    # Configure Observation Points
    eth_op = ObservationPoint("op_eth_los", "BTS_EthPort_0", "los_bits", current_value=0)
    eth_node.fh_agent.register_observation_point(
        eth_op,
        ConditionDetection("op_eth_los", "LOS", lambda v: v >= 10),
        error_type="EthernetLinkFailure"
    )

    ip_op = ObservationPoint("op_ip_reach", "BTS_IP_Interface_0", "arp_reachable", current_value=True)
    ip_node.fh_agent.register_observation_point(
        ip_op,
        ConditionDetection("op_ip_reach", "IPUnreachable", lambda v: not v),
        error_type="IPInterfaceDown"
    )

    sctp_op = ObservationPoint("op_sctp_hb", "BTS_SCTP_Path_0", "hb_timeout", current_value=False)
    sctp_node.fh_agent.register_observation_point(
        sctp_op,
        ConditionDetection("op_sctp_hb", "SCTPTimeout", lambda v: v is True),
        error_type="SCTPPathFailure"
    )

    # S1-C Service treats LowerLayerServiceFault as Service Alarm
    s1c_service.fh_agent.service_impacting_errors.add("LowerLayerServiceFault")

    # 1. Trigger Root Cause: Ethernet LOS (10 consecutive zero bits)
    emitted = eth_node.inject_telemetry("op_eth_los", 10)
    
    # 2. Simulate cascading native symptoms on dependent layers
    emitted.extend(ip_node.inject_telemetry("op_ip_reach", False))
    emitted.extend(sctp_node.inject_telemetry("op_sctp_hb", True))

    print(f"Total Alarms/Failures Emitted: {len(emitted)}")
    for f in emitted:
        print(f"  -> [{f.failed_entity}] {f.failure_type} | ServiceImpact={f.is_service_failure} | State={f.alarm_state.value}")

    assert len(emitted) == 2, f"Expected exactly 2 notifications (1 Root Resource + 1 Service), got {len(emitted)}"
    assert emitted[0].failure_type == "EthernetLinkFailure"
    assert emitted[1].failure_type == "LowerLayerServiceFault" and emitted[1].is_service_failure
    print("PASSED: Secondary alarms on IP and SCTP layers were dynamically suppressed!")


def test_ai_framework_and_inter_ne_correlation():
    """
    Section 5.5 & 5.8.2: EMS Managing System with AI Framework.
    Mines topology from Knowledge Base, configures Correlation rules, and trains ML model.
    """
    print("\n--- TEST 2: AI Framework Training & Inter-NE Cable Break Correlation ---")
    ems_node = SystemNode("EMS_NetworkManager", is_managed_boundary=True, enable_ai=True)
    
    # Populate Knowledge Base with Ontology Facts & Topology
    kb = ems_node.fh_agent.kb
    if kb is None:
        raise RuntimeError("AI-enabled EMS node has no knowledge base")
    kb.add_relation("NE1_Eth1", "CONNECTED_TO", "NE2_Eth1")
    for val in [12.0, 14.5, 13.1, 15.0, 11.8, 14.2]:
        kb.insert_fact("Telemetry", {"cpu_temp": val, "is_fault": False})

    # Train ML Classifier & Optimize Guard Thresholds
    df_train = generate_synthetic_training_data()
    ai_framework = ems_node.fh_agent.ai_framework
    if ai_framework is None:
        raise RuntimeError("AI-enabled EMS node has no AI framework")
    ai_framework.train_root_cause_model(df_train)
    learned_guard = ai_framework.optimize_guard_threshold("cpu_temp", percentile=95.0)
    print(f"AI Learned Guard Threshold for CPU Temp: {learned_guard:.2f}")

    # Apply AI-mined correlation rules to EMS FH Agent
    ems_node.fh_agent.apply_ai_parameters()

    # Register NE1 and NE2 alarms as Observation Points in EMS
    op_ne1 = ObservationPoint("op_ne1", "NE1_Eth1", "alarm_state", current_value="ceased")
    op_ne2 = ObservationPoint("op_ne2", "NE2_Eth1", "alarm_state", current_value="ceased")

    ems_node.fh_agent.register_observation_point(
        op_ne1,
        ConditionDetection("op_ne1", "NE1_EthDown", lambda v: v == "raised"),
        error_type="LinkFail_NE1_Eth1"
    )
    ems_node.fh_agent.register_observation_point(
        op_ne2,
        ConditionDetection("op_ne2", "NE2_EthDown", lambda v: v == "raised"),
        error_type="LinkFail_NE2_Eth1"
    )

    # Both NEs raise Ethernet Link Failure within correlation window
    ems_node.inject_telemetry("op_ne1", "raised")
    ems_failures = ems_node.inject_telemetry("op_ne2", "raised")

    correlated = [f for f in ems_failures if f.failure_type == "PhysicalCableBroken"]
    assert len(correlated) == 1, "AI-mined correlation rule failed to synthesize PhysicalCableBroken!"
    print(f"PASSED: AI-parameterized Correlation synthesized Root Cause: {correlated[0].failure_type} on {correlated[0].failed_entity}")

    # Verify ML Runtime Inference
    pred_label, confidence = ai_framework.predict_root_cause({
        "resource_type": "ServerPSU",
        "error_type": "IncomingPowerLow",
        "dependee_state": "disabled",
        "burst_rate": 1.2,
        "metric_deviation": 0.95
    })
    print(f"ML Inference Check -> Prediction: {pred_label} (Confidence: {confidence:.2f})")
    assert pred_label == "SUPPRESS_SECONDARY"


def test_self_healing_and_assisted_recovery():
    """
    Section 5.4.6 & 5.9.3: Self-healing recovery and Assisted Recovery chain.
    """
    print("\n--- TEST 3: Self-Healing & Assisted Recovery Chain ---")
    compute_node = SystemNode("NFVI_Compute_01")
    op_vm = ObservationPoint("op_vm_health", "NFVI_Compute_01", "active_vms", current_value=10)
    
    compute_node.fh_agent.register_observation_point(
        op_vm,
        ConditionDetection("op_vm_health", "VMsLost", lambda v: v < 10),
        error_type="VMExecutionFault"
    )

    # Register Partial/Assisted Recovery (VIM only has 7 spare VMs out of 10 needed)
    def vim_partial_recovery(err):
        """Recovery procedure of the VIM: replaces 7 of the 10 lost VMs and reports the rest as missing."""
        return False, {"recovered_vms": 7, "missing_vms": 3}

    compute_node.fh_agent.recovery.register_procedure("VMExecutionFault", vim_partial_recovery)

    failures = compute_node.inject_telemetry("op_vm_health", 0)
    assert len(failures) == 1
    assert failures[0].assisted_recovery_info == {"recovered_vms": 7, "missing_vms": 3}
    print(f"PASSED: Escalated SystemFailure with Assisted Recovery payload: {failures[0].assisted_recovery_info}")


def test_oran_alarm_raise_cease_and_reporting():
    """
    O-RAN.WG4.TS.MP.0 clause 11 and "Alarm Raise-Cease and Reporting".

    An O-RU has two system functions with their own FH Agents: a port transceiver and
    the C/U-Plane connection that runs over it. Their reports are Observation Points
    of the O-RU's fault management function, which maps them to the common alarms
    "Transceiver Fault" (fault-id 29) and "C/U-plane logical Connection faulty"
    (fault-id 28) and notifies the O-RU Controller.

    Expected: when the transceiver fails and the connection fails as a consequence,
    the connection fault is suppressed where it occurs, so the Controller receives one
    alarm, the root cause; the alarm is in the active-alarm-list until the transceiver
    works again and is then cleared with a second notification.
    """
    print("\n--- Verification 4: O-RAN alarm raise, cease and reporting ---")
    fault_management = OranFaultManagement("o-ru-1")

    port = SystemNode("port-0")
    port.fh_agent.register_observation_point(
        ObservationPoint("op_rx_power", "port-0", "rx_power_dbm", current_value=-5),
        ConditionDetection("op_rx_power", "LowRxPower", lambda dbm: dbm < -30),
        "TransceiverFault"
    )
    connection = SystemNode("element-0")
    connection.fh_agent.register_observation_point(
        ObservationPoint("op_cu_messages", "element-0", "cu_plane_messages", current_value=100),
        ConditionDetection("op_cu_messages", "NoCUPlaneMessages", lambda count: count == 0),
        "CUPlaneConnectionFault"
    )
    connection.add_dependee(port)
    fault_management.supervise(port, "TransceiverFault", common_alarm(29))
    fault_management.supervise(connection, "CUPlaneConnectionFault", common_alarm(28))

    # The O-RU Controller subscribes and then reads the active-alarm-list
    controller_inbox = []
    fault_management.subscribe(controller_inbox.append)
    assert fault_management.get_active_alarm_list() == []

    port.inject_telemetry("op_rx_power", -40, 100.0)
    connection.inject_telemetry("op_cu_messages", 0, 100.5)

    alarms = fault_management.get_active_alarm_list()
    assert [(a["fault-id"], a["fault-source"], a["fault-severity"]) for a in alarms] == [(29, "port-0", "CRITICAL")]
    assert [(n.fault_id, n.is_cleared) for n in controller_inbox] == [(29, False)]
    print(f"PASSED: One root cause alarm raised towards the Controller: {alarms[0]}")

    connection.inject_telemetry("op_cu_messages", 100, 130.0)
    port.inject_telemetry("op_rx_power", -5, 130.0)

    assert fault_management.get_active_alarm_list() == []
    assert [(n.fault_id, n.is_cleared) for n in controller_inbox] == [(29, False), (29, True)]
    history = fault_management.get_historical_alarm_list()
    assert [(a["fault-id"], a["is-cleared"]) for a in history] == [(29, True)]
    print(f"PASSED: Alarm cleared, notified and kept in the historical-alarm-list: {history[0]}")


def main():
    """Runs all verification scenarios in order; raises AssertionError if one fails."""
    test_bts_transport_alarm_storm()
    test_ai_framework_and_inter_ne_correlation()
    test_self_healing_and_assisted_recovery()
    test_oran_alarm_raise_cease_and_reporting()
    print("\nAll architectural verification suites passed successfully.")


if __name__ == "__main__":
    main()
