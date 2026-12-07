#!/usr/bin/env python3

"""
Author: Rajib Dash
Tests for the Failure Notification Accuracy measures (Appendix A, II.b).

    NA = (Ven / Aen) x (Ven / Vn)      issuing accuracy
    Qn = (Iin / In)  x (VIn / Ian)     quality of one Notification
    As = NA x Q1 x ... x Qn            total accuracy of a System

A fully accurate System issues, for one Failure, exactly one Resource Failure
Notification and at most one Service Failure Notification.
"""

import pytest

from fault_handling_agent import (
    failure_notification_accuracy, issuing_accuracy, measure_issuing_accuracy, notification_quality
)


def test_issuing_accuracy_is_one_for_exactly_the_valid_notifications():
    """A System that exposes all valid Notifications and nothing else is fully accurate."""
    assert issuing_accuracy(valid_exposed=2, all_exposed=2, valid_expected=2) == 1.0


def test_issuing_accuracy_falls_with_superfluous_and_with_missing_notifications():
    """
    Superfluous Notifications (an alarm storm) lower the first factor; missing valid
    Notifications lower the second.
    """
    # Alarm storm: the 2 valid alarms plus 3 secondary ones
    assert issuing_accuracy(valid_exposed=2, all_exposed=5, valid_expected=2) == pytest.approx(0.4)
    # One of the two valid alarms is missing
    assert issuing_accuracy(valid_exposed=1, all_exposed=1, valid_expected=2) == pytest.approx(0.5)


def test_issuing_accuracy_rejects_impossible_counts():
    """Counts that cannot occur (no Notification at all, more valid than exposed) are rejected."""
    with pytest.raises(ValueError):
        issuing_accuracy(valid_exposed=0, all_exposed=0, valid_expected=1)
    with pytest.raises(ValueError):
        issuing_accuracy(valid_exposed=3, all_exposed=2, valid_expected=3)


def test_issuing_accuracy_can_be_measured_from_exposed_and_expected_notifications():
    """
    `measure_issuing_accuracy` counts for itself: the exposed Notifications are compared
    with the ones that should have been exposed.
    """
    expected = [("EthPort", "EthernetLinkFailure"), ("S1C", "ControlPlaneMissing")]
    storm = expected + [("IP", "IPInterfaceDown"), ("SCTP", "SCTPPathFailure"), ("UDP", "UDPHostDown")]

    assert measure_issuing_accuracy(expected, expected) == 1.0
    assert measure_issuing_accuracy(storm, expected) == pytest.approx(0.4)
    assert measure_issuing_accuracy([], expected) == 0.0
    assert measure_issuing_accuracy([], []) == 1.0  # nothing to report and nothing reported


def test_notification_quality_is_the_share_of_relevant_modelled_information():
    """
    Quality is 1 when every information entity of the Notification is defined in the
    Information Model and the Notification conveys exactly what it should.
    """
    assert notification_quality(
        information_entities=4, entities_in_information_model=4,
        valid_entities=4, entities_that_should_be_conveyed=4
    ) == 1.0
    # 1 of 4 entities is not in the Information Model, and 3 of the 4 needed entities are valid
    assert notification_quality(
        information_entities=4, entities_in_information_model=3,
        valid_entities=3, entities_that_should_be_conveyed=4
    ) == pytest.approx(0.75 * 0.75)


def test_total_accuracy_combines_issuing_accuracy_and_every_notification_quality():
    """The total accuracy is the issuing accuracy multiplied by the quality of each Notification."""
    assert failure_notification_accuracy(1.0, [1.0, 1.0]) == 1.0
    assert failure_notification_accuracy(0.8, [0.5, 0.9]) == pytest.approx(0.36)

    with pytest.raises(ValueError):
        failure_notification_accuracy(0.8, [1.2])
