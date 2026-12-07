#!/usr/bin/env python3

"""
Author: Rajib Dash
Information Model of a System: Managed Objects, Notifications and event reporting.

An Information Model is the abstraction of the information a System makes available at
its border for other Systems (Section 2.2.21, 6.2 and Appendix E, Information Model
package). The requirements of Appendix A are realized here:

* Req_1  the System exposes its Services, resources and state in one model;
* Req_2  the System issues Notifications whenever its operational or fault state changes;
* Req_3  the dynamic status can be read ("solicited") at any time;
* Req_4  there is one single consistent Information Model per System;
* Req_5  the Exposed State covers all granularity levels, from single resource to System.

Contents:

* `ManagedObject`            - the manager's view of a resource (Section 2.2.25). Every
                               Notification refers to a Managed Object ("an MO for
                               every Alarm", Appendix C).
* `Notification` and its specializations `StateNotification`, `FailureNotification`
  and `AlarmNotification` (Sections 2.2.4, 2.2.28, 2.2.43).
* `InformationModel`         - the model itself: Managed Objects, solicited access,
                               and event reporting with subscriptions in the style of
                               ITU-T X.734 (a subscriber gives a discriminator that
                               selects the Notifications it wants).
* `ManagementInformationModel` - the specialization used between a Managed and a
                               Managing System (MIM, Section 2.2.26); its instances and
                               attribute values are the MIB (Section 2.2.27).
* `ServiceModel`             - the specialization that describes Service instances with
                               their Service Level Indicators and agreement (Sections
                               2.2.40, 2.2.41).

`SystemNode` in `agent_system.py` owns one Information Model and publishes a State
Notification for every change of its External State and a Failure/Alarm Notification
for every System Failure it raises or ceases.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid


@dataclass
class ManagedObject:
    """
    The view of a resource, function or service that is exposed for management
    (Section 2.2.25).

    Attributes:
        mo_class: type of resource the object represents, e.g. "EthernetPort".
        instance_id: identity of the instance within its class.
        attributes: the exposed attribute values of the instance.
        relations: relations to other Managed Objects as (relation name, distinguished
            name of the other object), e.g. ("DEPENDS_ON", "IPDevice=ip0").
    """
    mo_class: str
    instance_id: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    relations: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def dn(self) -> str:
        """Distinguished name of the instance: "<class>=<instance id>"."""
        return f"{self.mo_class}={self.instance_id}"


@dataclass(kw_only=True)
class Notification:
    """
    Communication entity that conveys information from a System to its environment
    (Section 2.2.28). It is a specialization of the "Event Report" of ITU-T X.734.

    Attributes:
        source_system: the System that issued the Notification.
        managed_object: distinguished name of the Managed Object the Notification is about.
        event_time: when the reported event happened (not when the Notification was created).
        notification_id: identity of the Notification.
        sequence_number: position in the stream of Notifications of the Information
            Model; assigned when the Notification is published.
    """
    source_system: str
    managed_object: str
    event_time: float
    notification_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    sequence_number: int = 0

    @property
    def kind(self) -> str:
        """Name of the Notification type, e.g. "StateNotification"."""
        return type(self).__name__

    def to_dict(self) -> Dict[str, Any]:
        """Returns the Notification as plain values, e.g. for a log record or JSON."""
        return {
            "kind": self.kind,
            "notification_id": self.notification_id,
            "sequence_number": self.sequence_number,
            "source_system": self.source_system,
            "managed_object": self.managed_object,
            "event_time": self.event_time
        }


@dataclass(kw_only=True)
class StateNotification(Notification):
    """
    Notification issued when the State of a System has changed (Section 2.2.43).

    Attributes:
        operational_state: the new operational state ("enabled"/"disabled").
        availability_status: the new availability status values.
        previous_operational_state: the operational state before the change.
    """
    operational_state: str
    availability_status: List[str] = field(default_factory=list)
    previous_operational_state: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Returns the Notification as plain values, including the new State."""
        return {
            **super().to_dict(),
            "operational_state": self.operational_state,
            "availability_status": list(self.availability_status),
            "previous_operational_state": self.previous_operational_state
        }


@dataclass(kw_only=True)
class FailureNotification(Notification):
    """
    Notification issued when a System Failure is raised or ceased. It tells the
    environment that the System has an Error it cannot recover from by itself
    (Appendix A, II.b).

    Attributes:
        is_raise: True for a raise, False for a cease.
        failure: the reported System Failure as plain values (`SystemFailure.to_dict()`).
    """
    is_raise: bool
    failure: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Returns the Notification as plain values, including the reported Failure."""
        return {**super().to_dict(), "is_raise": self.is_raise, "failure": dict(self.failure)}


@dataclass(kw_only=True)
class AlarmNotification(FailureNotification):
    """
    Failure Notification issued from a Managed System to a Managing System when the
    state of an Alarm changes: a raise Alarm Notification or a cease Alarm Notification
    (Section 2.2.4).
    """


# A discriminator selects the Notifications a subscriber or a log wants to receive
Discriminator = Callable[[Notification], bool]


class InformationModel:
    """
    The single Information Model of a System (Appendix A, Req_4).

    It holds the Managed Objects that represent the System and its resources, gives
    read access to their attributes at any time, and reports events to subscribers.
    """
    def __init__(self, system_id: str):
        """
        Args:
            system_id: the System that provides this Information Model.
        """
        self.system_id = system_id
        self.managed_objects: Dict[str, ManagedObject] = {}
        # Every Notification published so far, in order
        self.notification_log: List[Notification] = []
        self._subscriptions: Dict[int, Tuple[Callable[[Notification], None], Optional[Discriminator]]] = {}
        self._next_subscription_id = 1
        self._next_sequence_number = 1

    # --- Managed Objects ---
    def add_managed_object(
        self,
        mo_class: str,
        instance_id: str,
        attributes: Optional[Dict[str, Any]] = None
    ) -> ManagedObject:
        """
        Adds a Managed Object, or returns the existing one with the same distinguished name.

        Args:
            mo_class: type of resource the object represents.
            instance_id: identity of the instance.
            attributes: attribute values to set (also on an existing object).
        """
        dn = f"{mo_class}={instance_id}"
        mo = self.managed_objects.get(dn)
        if mo is None:
            mo = ManagedObject(mo_class, instance_id)
            self.managed_objects[dn] = mo
        if attributes:
            mo.attributes.update(attributes)
        return mo

    def find(self, instance_id: str) -> Optional[ManagedObject]:
        """Returns the Managed Object with this instance id (of any class), or None."""
        for mo in self.managed_objects.values():
            if mo.instance_id == instance_id:
                return mo
        return None

    def relate(self, source_dn: str, relation: str, target_dn: str) -> None:
        """
        Records a relation from one Managed Object to another, e.g. a dependency.

        Raises:
            KeyError: one of the Managed Objects does not exist.
        """
        if target_dn not in self.managed_objects:
            raise KeyError(f"Unknown Managed Object {target_dn}")
        relations = self.managed_objects[source_dn].relations
        if (relation, target_dn) not in relations:
            relations.append((relation, target_dn))

    def set_attribute(self, dn: str, name: str, value: Any) -> None:
        """
        Sets an exposed attribute of a Managed Object.

        Raises:
            KeyError: the Managed Object does not exist.
        """
        self.managed_objects[dn].attributes[name] = value

    # --- Solicited access (Req_3) ---
    def read(self, dn: str) -> Dict[str, Any]:
        """
        Returns the current attribute values of a Managed Object.

        Raises:
            KeyError: the Managed Object does not exist.
        """
        return dict(self.managed_objects[dn].attributes)

    def exposed_state(self) -> Dict[str, Dict[str, Any]]:
        """
        Returns the Exposed State of the System: the attribute values of all Managed
        Objects by distinguished name (Section 2.2.13).
        """
        return {dn: dict(mo.attributes) for dn, mo in self.managed_objects.items()}

    # --- Event reporting (Req_2, ITU-T X.734) ---
    def subscribe(
        self,
        callback: Callable[[Notification], None],
        discriminator: Optional[Discriminator] = None
    ) -> int:
        """
        Subscribes to the Notifications of this Information Model.

        Args:
            callback: called with every Notification that passes the discriminator.
            discriminator: selects the wanted Notifications; None selects all.

        Returns:
            The subscription id, for `unsubscribe`.
        """
        subscription_id = self._next_subscription_id
        self._next_subscription_id += 1
        self._subscriptions[subscription_id] = (callback, discriminator)
        return subscription_id

    def unsubscribe(self, subscription_id: int) -> None:
        """Ends a subscription. Unknown ids are ignored."""
        self._subscriptions.pop(subscription_id, None)

    def publish(self, notification: Notification) -> Notification:
        """
        Issues a Notification: assigns its sequence number, records it in the
        notification log and delivers it to the matching subscribers.

        Returns:
            The published Notification.
        """
        notification.sequence_number = self._next_sequence_number
        self._next_sequence_number += 1
        self.notification_log.append(notification)
        for callback, discriminator in list(self._subscriptions.values()):
            if discriminator is None or discriminator(notification):
                callback(notification)
        return notification


class ManagementInformationModel(InformationModel):
    """
    Information Model in the interface between a Managed System and a Managing System
    (MIM, Section 2.2.26).
    """
    def mib(self) -> Dict[str, Dict[str, Any]]:
        """
        Returns the Management Information Base: the Managed Object instances with
        their attribute values and relations at this moment (Section 2.2.27).
        """
        return {
            dn: {
                "class": mo.mo_class,
                "attributes": dict(mo.attributes),
                "relations": list(mo.relations)
            }
            for dn, mo in self.managed_objects.items()
        }


class ServiceModel(InformationModel):
    """
    Description of the Service instances a producer System delivers to its consumers
    (Section 2.2.41). Each Service has Service Level Indicators (SLI) and a Service
    Level Agreement (SLA) that states the minimum value agreed for each indicator
    (Section 2.2.40).
    """
    SERVICE_CLASS = "Service"

    def add_service(self, service_id: str, sla: Optional[Dict[str, float]] = None) -> ManagedObject:
        """
        Adds a Service instance.

        Args:
            service_id: identity of the Service instance.
            sla: the agreed minimum value per Service Level Indicator, e.g.
                {"availability": 0.999, "throughput_mbps": 100.0}.
        """
        return self.add_managed_object(
            self.SERVICE_CLASS, service_id, {"sla": dict(sla or {}), "sli": {}, "service_state": "operational"}
        )

    def update_sli(self, service_id: str, indicator: str, value: float) -> None:
        """
        Records the measured value of a Service Level Indicator.

        Raises:
            KeyError: the Service does not exist.
        """
        self.managed_objects[f"{self.SERVICE_CLASS}={service_id}"].attributes["sli"][indicator] = value

    def violated_slis(self, service_id: str) -> List[str]:
        """
        Returns the indicators whose measured value is below the agreed value, i.e.
        how the SLA is violated. An empty list means the SLA is fulfilled (indicators
        without a measurement are not counted).

        Raises:
            KeyError: the Service does not exist.
        """
        attributes = self.managed_objects[f"{self.SERVICE_CLASS}={service_id}"].attributes
        measured = attributes["sli"]
        return sorted(
            indicator for indicator, agreed in attributes["sla"].items()
            if indicator in measured and measured[indicator] < agreed
        )
