#!/usr/bin/env python3

"""
Author: Rajib Dash
Failure Notification Accuracy (Appendix A, II.b).

A System calls for help with Failure Notifications. To be useful, it should issue only
Notifications that correspond to the Root Cause ("valid" Notifications), and each
Notification should carry the right information. The specification defines three
measures, all between 0 and 1 where 1 is the wanted fully accurate System:

* Failure Notification Issuing Accuracy   NA = (Ven / Aen) x (Ven / Vn)
* Failure Notification Quality            Qn = (Iin / In) x (VIn / Ian)
* Failure Notification Accuracy           As = NA x Q1 x Q2 x ... x Qn

A Failure Notification accurate System issues, for a single Failure, precisely one
Resource Failure Notification and one or zero Service Failure Notifications.

Note on Qn: the specification prints the first factor as In / Iin. Since Iin (entities
also present in the Information Model) can never exceed In (all entities of the
Notification), that ratio would be 1 or more, which contradicts the stated range of
0..1. The factor is therefore implemented as Iin / In: the share of the Notification's
information that is defined in the Information Model.
"""

from typing import Hashable, Iterable


def _ratio(numerator: float, denominator: float) -> float:
    """Returns numerator/denominator, checking that the result is a share between 0 and 1."""
    if denominator <= 0:
        raise ValueError("The denominator must be greater than zero")
    if numerator < 0 or numerator > denominator:
        raise ValueError("The numerator must be between zero and the denominator")
    return numerator / denominator


def issuing_accuracy(valid_exposed: int, all_exposed: int, valid_expected: int) -> float:
    """
    Failure Notification Issuing Accuracy, NA = (Ven / Aen) x (Ven / Vn).

    The first factor falls when the System issues Notifications it should not (e.g.
    for secondary faults); the second falls when it misses Notifications it should issue.

    Args:
        valid_exposed: Ven, the number of valid exposed Failure Notifications.
        all_exposed: Aen, the number of all exposed Failure Notifications (> 0).
        valid_expected: Vn, the number of Failure Notifications that are valid and
            shall be exposed (> 0).

    Returns:
        NA in the range 0..1.

    Raises:
        ValueError: a count is out of range.
    """
    return _ratio(valid_exposed, all_exposed) * _ratio(valid_exposed, valid_expected)


def measure_issuing_accuracy(exposed: Iterable[Hashable], expected: Iterable[Hashable]) -> float:
    """
    Computes the issuing accuracy from the Notifications a System exposed and the ones
    it should have exposed.

    Args:
        exposed: one item per exposed Failure Notification, e.g. (failed entity,
            failure type). Repeated items count as separate Notifications.
        expected: the items that are valid and shall be exposed.

    Returns:
        NA in the range 0..1. A System that exposed nothing has accuracy 0, unless
        nothing was expected either, in which case it is fully accurate (1).

    Example:
        An Ethernet link failure for which the System issues the link Alarm, the
        Service Alarm and three secondary Alarms: Ven=2, Aen=5, Vn=2, so NA = 0.4.
    """
    exposed_list = list(exposed)
    expected_set = set(expected)
    if not expected_set:
        return 1.0 if not exposed_list else 0.0
    if not exposed_list:
        return 0.0
    valid_exposed = len(set(exposed_list) & expected_set)
    return issuing_accuracy(valid_exposed, len(exposed_list), len(expected_set))


def notification_quality(
    information_entities: int,
    entities_in_information_model: int,
    valid_entities: int,
    entities_that_should_be_conveyed: int
) -> float:
    """
    Failure Notification Quality, Qn = (Iin / In) x (VIn / Ian): the share of relevant
    information among the information a Notification conveys.

    Args:
        information_entities: In, the number of information entities of the Notification (> 0).
        entities_in_information_model: Iin, how many of them are also present in the
            Information Model.
        valid_entities: VIn, the number of valid information entities of the Notification.
        entities_that_should_be_conveyed: Ian, the number of information entities the
            Notification should convey (> 0).

    Returns:
        Qn in the range 0..1.

    Raises:
        ValueError: a count is out of range.
    """
    return _ratio(entities_in_information_model, information_entities) * _ratio(
        valid_entities, entities_that_should_be_conveyed
    )


def failure_notification_accuracy(issuing_accuracy_value: float, qualities: Iterable[float]) -> float:
    """
    Total Failure Notification Accuracy of a System, As = NA x Q1 x ... x Qn: the
    issuing accuracy combined with the quality of every issued Notification.

    Args:
        issuing_accuracy_value: NA.
        qualities: Qk of each issued Failure Notification.

    Returns:
        As in the range 0..1.

    Raises:
        ValueError: a value is outside 0..1.
    """
    accuracy = issuing_accuracy_value
    for quality in qualities:
        if not 0.0 <= quality <= 1.0:
            raise ValueError("Every Notification quality must be between 0 and 1")
        accuracy *= quality
    if not 0.0 <= issuing_accuracy_value <= 1.0:
        raise ValueError("The issuing accuracy must be between 0 and 1")
    return accuracy
