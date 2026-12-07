#!/usr/bin/env python3

"""
Author: Rajib Dash
Application example: transport functionality of a base station (Appendix B).

Problem (Appendix B.IV)
-----------------------
The backhaul link of a base station (BTS) is a Dependee of almost every transport
resource. In a naive design, a single Ethernet link failure makes every dependent
protocol entity raise its own Alarm: an Alarm storm that hides the Root Cause. The
Alarm view the operator needs contains only

* one Ethernet Link Alarm for the failed port (the Root Cause), and
* one Service Alarm per lost Service: the control plane to the core network (MME),
  the control plane to neighbouring base stations, and cell access.

Solution (Appendix B.IV.c)
--------------------------
Every resource of the transport resource model (Figure 54) gets its own FH Agent that

1. observes the operational state of its Dependees; a disabled Dependee manifests the
   Error 'Lower layer Service Fault' and makes the resource disabled/dependent;
2. suppresses all its native Errors while 'Lower layer Service Fault' is prevalent;
3. reports its native Errors otherwise.

An 'SCTP Association' is disabled only when all its 'SCTP Path' resources are disabled
and is enabled/degraded when some are. The Service level is modelled as resources
above the transport resources that aggregate the State of their Dependees:

    all S1-C endpoints disabled   -> Service Alarm "MME-BTS Control Plane Missing"
    some S1-C endpoints disabled  -> Service Alarm "MME-BTS Control Plane Degraded"
    all X2-C endpoints disabled   -> Service Alarm "Inter BTS Control Plane Missing"
    some X2-C endpoints disabled  -> Service Alarm "Inter BTS Control Plane Degraded"
    all GTP-U paths disabled      -> Service Alarm "Cell Failure"
    some GTP-U paths disabled     -> Service Alarm "RAB Failure"

Resource model built here (simplified from Figure 54; arrows are "depends on")
------------------------------------------------------------------------------

    MME Control Plane        Inter BTS Control Plane        Cell Access      (Services)
      |  (redundant)            |  (redundant)                |  (redundant)
    S1-C EP 1..n             X2-C EP 1..n                  GTP-U Path EP 1..n     OM Channel
      |                         |                             |                      |
    SCTP Association         SCTP Association              UDP Host                  |
      |  (redundant)            |  (redundant)                |                      |
    SCTP Path 1..m           SCTP Path 1..m                   |                      |
      +-------------------------+-----------------------------+----------------------+
                                            |
                                        IP Device
                                            |
                                     VLAN Termination
                                            |
                                  Ethernet MAC Termination
                                            |
                                         SFP Port
                                            |
                                      SFP Transceiver        (Ethernet link supervision)

Use `build_bts_transport()` to create the model and the helper methods of
`BtsTransport` to inject faults.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .agent_system import SystemNode
from .models import (
    LOWER_LAYER_SERVICE_DEGRADED, LOWER_LAYER_SERVICE_FAULT, ObservationPoint, SystemFailure
)
from .resource_model import ResourceModel
from .stereotypes import ConditionDetection, TimeFilter

# Observation Points of the transport resources
OP_LOSS_OF_SIGNAL = "los_bits"            # SFP transceiver: consecutive zero bits received
OP_ARP_REACHABLE = "arp_reachable"        # IP device: next hop answers ARP
OP_HEARTBEAT_TIMEOUT = "heartbeat_timeout"  # SCTP path: heartbeat interval exceeded
OP_ECHO_TIMEOUT = "echo_timeout"          # GTP-U path: echo request not answered

# Time a "some Dependees disabled" condition must last before a Service is reported as
# degraded. It lets a cascade pass in which all Dependees fail one after the other.
DEGRADED_FILTER_SEC = 1.0


@dataclass
class BtsTransport:
    """
    The transport resources of one base station, with helpers to inject faults.

    Attributes:
        bts_id: identity of the base station.
        model: the resource model that holds every resource.
        transceiver: the SFP transceiver that supervises the Ethernet link.
        ip_device: the IP device.
        sctp_paths: the SCTP paths of each control plane endpoint, by endpoint name
            ("S1C1", "X2C1", ...).
        associations: the SCTP association of each control plane endpoint.
        endpoints: the S1-C and X2-C endpoints, by endpoint name.
        gtpu_paths: the GTP-U path endpoints.
        om_channel: the O&M channel.
        mme_control_plane, inter_bts_control_plane, cell_access: the Service level resources.
    """
    bts_id: str
    model: ResourceModel
    transceiver: SystemNode
    ip_device: SystemNode
    sctp_paths: Dict[str, List[SystemNode]] = field(default_factory=dict)
    associations: Dict[str, SystemNode] = field(default_factory=dict)
    endpoints: Dict[str, SystemNode] = field(default_factory=dict)
    gtpu_paths: List[SystemNode] = field(default_factory=list)
    om_channel: Optional[SystemNode] = None
    mme_control_plane: Optional[SystemNode] = None
    inter_bts_control_plane: Optional[SystemNode] = None
    cell_access: Optional[SystemNode] = None

    def set_ethernet_link(self, up: bool, timestamp: Optional[float] = None) -> List[SystemFailure]:
        """
        Breaks or restores the Ethernet backhaul link.

        Args:
            up: False to break the link (loss of signal), True to restore it.
            timestamp: when it happens.

        Returns:
            The System Failures raised or ceased in the whole base station.
        """
        return self.transceiver.inject_telemetry(OP_LOSS_OF_SIGNAL, 0 if up else 10, timestamp)

    def set_ip_reachability(self, reachable: bool, timestamp: Optional[float] = None) -> List[SystemFailure]:
        """Makes the next hop of the IP device answer ARP or not (a native IP fault)."""
        return self.ip_device.inject_telemetry(OP_ARP_REACHABLE, reachable, timestamp)

    def set_sctp_path(
        self,
        endpoint: str,
        path_index: int,
        up: bool,
        timestamp: Optional[float] = None
    ) -> List[SystemFailure]:
        """
        Fails or restores one SCTP path, e.g. because of trouble at the remote SCTP endpoint.

        Args:
            endpoint: the control plane endpoint the path belongs to, e.g. "S1C1".
            path_index: which path of that endpoint (0-based).
            up: False for a heartbeat timeout, True for normal heartbeats.
            timestamp: when it happens.
        """
        return self.sctp_paths[endpoint][path_index].inject_telemetry(OP_HEARTBEAT_TIMEOUT, not up, timestamp)

    def set_gtpu_path(self, path_index: int, up: bool, timestamp: Optional[float] = None) -> List[SystemFailure]:
        """Fails or restores one GTP-U path (0-based index)."""
        return self.gtpu_paths[path_index].inject_telemetry(OP_ECHO_TIMEOUT, not up, timestamp)

    def poll(self, now: Optional[float] = None) -> List[SystemFailure]:
        """Lets the time-based filters of all resources act; returns the Failures raised or ceased."""
        return self.model.poll(now)

    def alarm_view(self) -> List[tuple]:
        """Returns the raised Alarms of the base station as sorted (failed entity, Alarm Type) pairs."""
        return sorted((alarm.failed_entity, alarm.failure_type) for alarm in self.model.active_alarms())


def _add_service(model: ResourceModel, name: str, depends_on: List[str], missing: str, degraded: str) -> SystemNode:
    """
    Adds a Service level resource that aggregates the State of redundant Dependees.

    Args:
        model: the resource model.
        name: instance id of the Service resource.
        depends_on: the resources that carry the Service.
        missing: Alarm Type when all of them are disabled.
        degraded: Alarm Type when some of them are disabled.
    """
    service = model.add_resource(
        "Service", name, depends_on=depends_on, redundant_dependees=True,
        degraded_filter=TimeFilter(duration_sec=DEGRADED_FILTER_SEC)
    )
    agent = service.fh_agent
    agent.service_impacting_errors.update({LOWER_LAYER_SERVICE_FAULT, LOWER_LAYER_SERVICE_DEGRADED})
    agent.reporting.failure_type_map[LOWER_LAYER_SERVICE_FAULT] = missing
    agent.reporting.failure_type_map[LOWER_LAYER_SERVICE_DEGRADED] = degraded
    return service


def build_bts_transport(
    bts_id: str = "BTS1",
    s1c_endpoints: int = 2,
    x2c_endpoints: int = 2,
    gtpu_paths: int = 2,
    sctp_paths_per_association: int = 2,
    enable_ai: bool = False
) -> BtsTransport:
    """
    Builds the transport resource model of a base station with one FH Agent per resource.

    Args:
        bts_id: identity of the base station; it prefixes every resource instance id.
        s1c_endpoints: number of S1-C endpoints (connections to MMEs).
        x2c_endpoints: number of X2-C endpoints (connections to neighbouring base stations).
        gtpu_paths: number of GTP-U paths (user plane).
        sctp_paths_per_association: number of redundant SCTP paths per association.
        enable_ai: True to co-deploy an AI Framework with every resource.

    Returns:
        The base station transport with all resources bound to each other.
    """
    model = ResourceModel(bts_id, is_managed_boundary=True, enable_ai=enable_ai)

    def name(suffix: str) -> str:
        """Returns the instance id of a resource of this base station."""
        return f"{bts_id}_{suffix}"

    # --- Physical and link layer ---
    transceiver = model.add_resource("SFP Transceiver", name("SFP_Transceiver"))
    transceiver.fh_agent.register_observation_point(
        ObservationPoint(OP_LOSS_OF_SIGNAL, transceiver.system_id, "consecutive_zero_bits", current_value=0),
        # LOS is present when 10 consecutive bits are zero (ITU-T G.704)
        ConditionDetection(OP_LOSS_OF_SIGNAL, "LOS", lambda bits: bits >= 10),
        error_type="EthernetLinkFailure"
    )
    transceiver.fh_agent.reporting.failure_type_map["EthernetLinkFailure"] = "Ethernet Link Failure"
    transceiver.fh_agent.reporting.corrective_actions["EthernetLinkFailure"] = (
        "Check the Ethernet cable and the SFP module of the backhaul port; replace the faulty part"
    )
    model.add_resource("SFP Port", name("SFP_Port"), depends_on=[transceiver.system_id])
    model.add_resource("Ethernet MAC Termination", name("Ethernet_MAC"), depends_on=[name("SFP_Port")])
    model.add_resource("VLAN Termination", name("VLAN"), depends_on=[name("Ethernet_MAC")])

    # --- Network layer ---
    ip_device = model.add_resource("IP Device", name("IP_Device"), depends_on=[name("VLAN")])
    ip_device.fh_agent.register_observation_point(
        ObservationPoint(OP_ARP_REACHABLE, ip_device.system_id, "next_hop_reachable", current_value=True),
        ConditionDetection(OP_ARP_REACHABLE, "NextHopUnreachable", lambda reachable: not reachable),
        error_type="IPInterfaceDown"
    )

    bts = BtsTransport(bts_id=bts_id, model=model, transceiver=transceiver, ip_device=ip_device)

    # --- Control plane: SCTP paths -> SCTP association -> S1-C / X2-C endpoint ---
    for prefix, count, ro_type in (("S1C", s1c_endpoints, "S1-C EP"), ("X2C", x2c_endpoints, "X2-C EP")):
        for index in range(1, count + 1):
            endpoint = f"{prefix}{index}"
            paths = []
            for path_index in range(1, sctp_paths_per_association + 1):
                path = model.add_resource(
                    "SCTP Path", name(f"{endpoint}_SCTP_Path{path_index}"), depends_on=[ip_device.system_id]
                )
                path.fh_agent.register_observation_point(
                    ObservationPoint(OP_HEARTBEAT_TIMEOUT, path.system_id, "heartbeat_timeout", current_value=False),
                    ConditionDetection(OP_HEARTBEAT_TIMEOUT, "HeartbeatTimeout", lambda timed_out: timed_out is True),
                    error_type="SCTPPathFailure"
                )
                paths.append(path)
            association = model.add_resource(
                "SCTP Association EP", name(f"{endpoint}_SCTP_Association"),
                depends_on=[path.system_id for path in paths], redundant_dependees=True
            )
            bts.sctp_paths[endpoint] = paths
            bts.associations[endpoint] = association
            bts.endpoints[endpoint] = model.add_resource(
                ro_type, name(f"{endpoint}_EP"), depends_on=[association.system_id]
            )

    # --- User plane: UDP host -> GTP-U path endpoints ---
    udp_host = model.add_resource("UDP Host", name("UDP_Host"), depends_on=[ip_device.system_id])
    for index in range(1, gtpu_paths + 1):
        gtpu = model.add_resource("GTPU Path EP", name(f"GTPU_Path{index}_EP"), depends_on=[udp_host.system_id])
        gtpu.fh_agent.register_observation_point(
            ObservationPoint(OP_ECHO_TIMEOUT, gtpu.system_id, "echo_timeout", current_value=False),
            ConditionDetection(OP_ECHO_TIMEOUT, "EchoTimeout", lambda timed_out: timed_out is True),
            error_type="GTPUPathFailure"
        )
        bts.gtpu_paths.append(gtpu)

    # --- Management plane ---
    bts.om_channel = model.add_resource("OM Channel", name("OM_Channel"), depends_on=[ip_device.system_id])

    # --- Service level: "logic" that aggregates the State of the closest Dependees ---
    bts.mme_control_plane = _add_service(
        model, name("MME_Control_Plane"),
        [node.system_id for endpoint, node in bts.endpoints.items() if endpoint.startswith("S1C")],
        missing="MME-BTS Control Plane Missing", degraded="MME-BTS Control Plane Degraded"
    )
    bts.inter_bts_control_plane = _add_service(
        model, name("Inter_BTS_Control_Plane"),
        [node.system_id for endpoint, node in bts.endpoints.items() if endpoint.startswith("X2C")],
        missing="Inter BTS Control Plane Missing", degraded="Inter BTS Control Plane Degraded"
    )
    bts.cell_access = _add_service(
        model, name("Cell_Access"), [gtpu.system_id for gtpu in bts.gtpu_paths],
        missing="Cell Failure", degraded="RAB Failure"
    )
    return bts
