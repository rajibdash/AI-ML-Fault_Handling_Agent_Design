#!/usr/bin/env python3

"""
Author: Rajib Dash
Resource modelling for distributed fault handling (Section 6.1).

A System needs resources to produce its Services: physical ones such as boards and
ports, and logical ones such as protocol entities and connections. The set of
resources and their relations is the System's resource model (Section 6.1.1.1). The
run-time version of the model is highly dynamic: resource instances come and go and
the relations between them change with configuration and redundancy switches.

Design
------
Every resource object (RO) is treated as a System of its own (Section 6.1.3): it has a
resource controller that maintains the resource's State and carries out its fault
handling. Here a resource is therefore a `SystemNode` with its own FH Agent, and the
dependency relations of the resource model are the dynamic bindings between the nodes:

    resource "IP device"  --depends on-->  resource "Ethernet MAC"

Because suppression and correlation only look at what arrives over the bindings, not
at the type or instance of the resource at the other end (Section 6.1.5, Figure 49),
the model can be rearranged at run time (`rebind`) without changing any fault handling
rule.

`ResourceModel` is the registry that builds and rearranges such a model. See
`bts_transport.py` for a complete example.
"""

from typing import Any, Dict, Iterable, List, Optional

from .agent_system import SystemNode
from .models import ReportClass, SystemFailure
from .stereotypes import BaseFilter


class ResourceModel:
    """
    The run-time resource model of a System: its resource objects and the dependency
    relations between them.

    Attributes:
        system_id: the System the resources belong to.
        is_managed_boundary: default for new resources: True if their reports are Alarms.
        enable_ai: default for new resources: True to co-deploy an AI Framework.
        resources: the resource objects by instance id.
        resource_types: the type of each resource object, by instance id.
    """
    def __init__(self, system_id: str, is_managed_boundary: bool = True, enable_ai: bool = False):
        """
        Args:
            system_id: the System the resources belong to, e.g. "BTS1".
            is_managed_boundary: True if the resources report Alarms to a Managing System.
            enable_ai: True to co-deploy an AI Framework with every resource.
        """
        self.system_id = system_id
        self.is_managed_boundary = is_managed_boundary
        self.enable_ai = enable_ai
        self.resources: Dict[str, SystemNode] = {}
        self.resource_types: Dict[str, str] = {}

    def add_resource(
        self,
        ro_type: str,
        instance_id: str,
        depends_on: Iterable[str] = (),
        redundant_dependees: bool = False,
        degraded_filter: Optional[BaseFilter] = None
    ) -> SystemNode:
        """
        Instantiates a resource object and binds it to the resources it depends on.

        Args:
            ro_type: type of the resource, e.g. "SCTP Path".
            instance_id: identity of the instance; must be unique in the model.
            depends_on: instance ids of the resources this resource depends on. They
                must exist already.
            redundant_dependees: True if those resources are alternatives of each
                other (the resource fails only when all of them fail).
            degraded_filter: for redundant Dependees, a filter for the condition "some
                Dependees are disabled", e.g. to ride through a cascade in which all
                of them fail one after the other.

        Returns:
            The System that represents the resource; register the resource's own
            Observation Points on its `fh_agent`.

        Raises:
            ValueError: a resource with this instance id exists.
            KeyError: a resource in `depends_on` does not exist.
        """
        if instance_id in self.resources:
            raise ValueError(f"Resource {instance_id} already exists")
        node = SystemNode(
            instance_id,
            is_managed_boundary=self.is_managed_boundary,
            enable_ai=self.enable_ai,
            redundant_dependees=redundant_dependees,
            degraded_filter=degraded_filter
        )
        node.information_model.set_attribute(f"{SystemNode.SYSTEM_CLASS}={instance_id}", "resource_type", ro_type)
        for dependee_id in depends_on:
            node.add_dependee(self.resources[dependee_id])
        self.resources[instance_id] = node
        self.resource_types[instance_id] = ro_type
        return node

    def resource(self, instance_id: str) -> SystemNode:
        """
        Returns the resource object with this instance id.

        Raises:
            KeyError: the resource does not exist.
        """
        return self.resources[instance_id]

    def resources_of_type(self, ro_type: str) -> List[SystemNode]:
        """Returns the resource objects of one type, in the order they were added."""
        return [node for instance_id, node in self.resources.items() if self.resource_types[instance_id] == ro_type]

    def dependees_of(self, instance_id: str) -> List[str]:
        """Returns the instance ids of the resources that `instance_id` depends on."""
        return list(self.resources[instance_id].dependees)

    def dependers_of(self, instance_id: str) -> List[str]:
        """Returns the instance ids of the resources that depend on `instance_id`."""
        return [depender.system_id for depender in self.resources[instance_id].dependers]

    def bind(self, depender_id: str, dependee_id: str) -> None:
        """
        Adds a dependency binding between two existing resources.

        Raises:
            KeyError: one of the resources does not exist.
        """
        self.resources[depender_id].add_dependee(self.resources[dependee_id])

    def rebind(
        self,
        depender_id: str,
        old_dependee_id: str,
        new_dependee_id: str,
        timestamp: Optional[float] = None
    ) -> List[SystemFailure]:
        """
        Moves a dependency binding from one resource to another, e.g. from a failed
        master unit to its standby (Section 6.1.5). The new binding is made before the
        old one is taken down. No fault handling rule changes: the Depender simply
        observes the State of whatever it is bound to.

        Args:
            depender_id: the resource whose binding is moved.
            old_dependee_id: the resource it depended on.
            new_dependee_id: the resource it shall depend on.
            timestamp: when the binding is moved.

        Returns:
            The System Failures raised or ceased as a consequence.

        Raises:
            KeyError: a resource does not exist, or the old binding does not exist.
        """
        depender = self.resources[depender_id]
        if old_dependee_id not in depender.dependees:
            raise KeyError(f"{depender_id} does not depend on {old_dependee_id}")
        new_dependee = self.resources[new_dependee_id]
        depender.add_dependee(new_dependee)
        failures = depender.inject_telemetry(
            SystemNode.dependee_op_id(new_dependee_id), new_dependee.external_state.operational_state, timestamp
        )
        failures.extend(depender.remove_dependee(old_dependee_id, timestamp))
        return failures

    def poll(self, now: Optional[float] = None) -> List[SystemFailure]:
        """
        Lets the time-based filters of every resource act on elapsed time.

        Returns:
            The System Failures raised or ceased.
        """
        failures: List[SystemFailure] = []
        for node in list(self.resources.values()):
            failures.extend(node.poll(now))
        return failures

    def active_alarms(self) -> List[SystemFailure]:
        """
        Returns the Alarm view of the System: the Resource Alarms and Service Alarms
        that are currently raised by any resource. Failures a resource only derived
        from the State of its Dependees are secondary and not part of the view.
        """
        alarm_classes = (ReportClass.RESOURCE_ALARM, ReportClass.SERVICE_ALARM)
        return [
            failure
            for node in self.resources.values()
            for failure in node.fh_agent.reporting.active_failures.values()
            if failure.report_class in alarm_classes and node._is_exposed(failure)
        ]

    def exposed_state(self) -> Dict[str, Any]:
        """
        Returns the Exposed State of the System on resource granularity: the type and
        External State of every resource and what it depends on (Appendix A, Req_5).
        """
        return {
            instance_id: {
                "resource_type": self.resource_types[instance_id],
                "external_state": node.external_state.to_dict(),
                "depends_on": list(node.dependees)
            }
            for instance_id, node in self.resources.items()
        }
