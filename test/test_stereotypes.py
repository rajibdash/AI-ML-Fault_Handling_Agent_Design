#!/usr/bin/env python3

"""
Author: Rajib Dash
Tests for the functional Stereotypes of the Fault Handling Agent, each on its own
(Section 5.4): condition detection, error manifestation, suppression, correlation,
recovery and reporting. The filter Stereotype is covered in test_filters.py, and the
cooperation of all Stereotypes within Fault Threads in test_fault_handling_agent.py.
"""

import pytest

from fault_handling_agent import (
    AbnormalCondition, AlarmState, ConditionDetection, Correlation, Error, ErrorManifestation,
    ErrorPrevalence, ExternalState, FaultState, ObservationPoint, OperationalState, Recovery,
    RecoveryProcedure, RecoveryType, ReportClass, Reporting, ServiceState, Severity, Suppression
)
from fault_handling_agent.models import LOWER_LAYER_SERVICE_FAULT


def prevalent_error(error_type: str, entity: str = "res", appeared: float = 0.0) -> Error:
    """Builds a prevalent Error of `error_type` on `entity` that appeared at time `appeared`."""
    return Error(error_id=error_type, error_type=error_type, failed_entity=entity, time_of_appearance=appeared)


def as_active_errors(*errors: Error) -> dict:
    """Arranges Errors the way the error manifestation Stereotype stores them."""
    return {f"{e.failed_entity}:{e.error_type}": e for e in errors}


def permanent_condition(condition_type: str, is_active: bool, timestamp: float = 0.0) -> AbnormalCondition:
    """Builds the set or reset of a Permanent Abnormal Condition of resource 'res'."""
    return AbnormalCondition(
        ac_id="pac", op_id="op", resource_id="res", condition_type=condition_type,
        is_active=is_active, timestamp=timestamp, is_permanent=True
    )


# --- 5.4.1 Condition Detection ---

def test_condition_detection_runs_an_abnormal_condition_cycle():
    """
    Condition detection (Section 5.4.1): the Abnormal Condition is set when the guard
    criterion is broken, not repeated while it stays broken, and reset when the value is
    normal again. The Fault state of the Observation Point follows.
    """
    op = ObservationPoint("op_temp", "CPU_1", "temperature", current_value=40)
    detector = ConditionDetection("op_temp", "TemperatureTooHigh", lambda value: value > 90)

    assert detector.evaluate(op, timestamp=1.0) is None  # normal value: nothing to report
    assert op.fault_state == FaultState.DORMANT

    op.current_value = 95
    raised = detector.evaluate(op, timestamp=2.0)
    assert raised is not None and raised.is_active
    assert (raised.op_id, raised.resource_id, raised.condition_type) == ("op_temp", "CPU_1", "TemperatureTooHigh")
    assert raised.timestamp == 2.0
    assert op.fault_state == FaultState.ACTIVE

    assert detector.evaluate(op, timestamp=3.0) is None  # still violated: the condition is already set

    op.current_value = 50
    reset = detector.evaluate(op, timestamp=4.0)
    assert reset is not None and not reset.is_active
    assert op.fault_state == FaultState.DORMANT


def test_detectors_on_one_observation_point_judge_independently():
    """
    Two detectors with different guard criteria on one Observation Point keep separate
    Fault states, so one being active does not disturb the other.
    """
    op = ObservationPoint("op_temp", "CPU_1", "temperature", current_value=95)
    too_high = ConditionDetection("op_temp", "TemperatureTooHigh", lambda value: value > 90)
    out_of_range = ConditionDetection("op_temp", "ProbeOutOfRange", lambda value: value > 200)

    assert too_high.evaluate(op) is not None
    assert out_of_range.evaluate(op) is None

    # A second look at the unchanged value produces no new conditions from either detector
    assert too_high.evaluate(op) is None
    assert out_of_range.evaluate(op) is None
    assert too_high.fault_state == FaultState.ACTIVE
    assert out_of_range.fault_state == FaultState.DORMANT


# --- 5.4.3 Error Manifestation ---

def test_error_manifestation_raises_and_ceases_an_error():
    """
    Error manifestation (Section 5.4.3): a Permanent Abnormal Condition becomes a prevalent
    Error with Error Type, failed entity and time of appearance; its reset ceases that Error.
    """
    manifestation = ErrorManifestation({"LOS": "EthernetLinkFailure"})

    error = manifestation.manifest(permanent_condition("LOS", True, timestamp=7.0))
    assert error is not None
    assert (error.error_type, error.failed_entity, error.state) == ("EthernetLinkFailure", "res", ErrorPrevalence.PREVALENT)
    assert error.time_of_appearance == 7.0
    assert manifestation.active_errors == {"res:EthernetLinkFailure": error}

    ceased = manifestation.manifest(permanent_condition("LOS", False, timestamp=9.0))
    assert ceased is not None
    assert ceased is error and ceased.state == ErrorPrevalence.NOT_PREVALENT
    assert manifestation.active_errors == {}


def test_error_with_several_causes_stays_prevalent_until_the_last_is_reset():
    """
    An Error with two causes (two disabled Dependees) is manifested once and stays
    prevalent until both causes are gone.
    """
    manifestation = ErrorManifestation({"DependeeA": "LowerLayerServiceFault", "DependeeB": "LowerLayerServiceFault"})

    error = manifestation.manifest(permanent_condition("DependeeA", True))
    assert error is not None
    assert manifestation.manifest(permanent_condition("DependeeB", True)) is None  # same Error, already prevalent

    assert manifestation.manifest(permanent_condition("DependeeA", False)) is None  # B still causes it
    assert error.state == ErrorPrevalence.PREVALENT

    assert manifestation.manifest(permanent_condition("DependeeB", False)) is error
    assert error.state == ErrorPrevalence.NOT_PREVALENT


# --- 5.4.4 Suppression ---

def test_suppression_rule_closes_the_path_while_the_controlling_error_is_prevalent():
    """
    Suppression rule (Section 5.4.4): the object Error is suppressed only while the
    controlling Error is prevalent; the controlling Error itself and clear threads pass.
    """
    suppression = Suppression()
    suppression.add_rule("PowerFailure", "FanSpeedLow")
    fan = prevalent_error("FanSpeedLow")

    assert not suppression.should_suppress(fan, as_active_errors(fan))

    power = prevalent_error("PowerFailure")
    assert suppression.should_suppress(fan, as_active_errors(fan, power))
    assert not suppression.should_suppress(power, as_active_errors(fan, power))  # only the object Error is gated

    fan.state = ErrorPrevalence.NOT_PREVALENT
    assert not suppression.should_suppress(fan, as_active_errors(fan, power))  # clears are never suppressed


def test_native_errors_are_suppressed_while_lower_layer_service_fault_is_prevalent():
    """
    Dynamic binding rule (Appendix B): while 'Lower layer Service Fault' is prevalent every
    native Error is suppressed, but not 'Lower layer Service Fault' itself.
    """
    suppression = Suppression()
    lower_layer = prevalent_error(LOWER_LAYER_SERVICE_FAULT)
    native = prevalent_error("SCTPPathFailure")
    active = as_active_errors(lower_layer, native)

    assert suppression.should_suppress(native, active)
    assert not suppression.should_suppress(lower_layer, active)


def test_held_errors_are_released_when_the_controlling_error_ceases():
    """
    Inverse rule: when the controlling Error ceases, the held Errors that are still
    prevalent are released; held Errors that ceased in the meantime are dropped.
    """
    suppression = Suppression()
    suppression.add_rule("PowerFailure", "FanSpeedLow")
    suppression.add_rule("PowerFailure", "DiskOffline")
    power, fan, disk = prevalent_error("PowerFailure"), prevalent_error("FanSpeedLow"), prevalent_error("DiskOffline")
    active = as_active_errors(power, fan, disk)
    suppression.hold(fan)
    suppression.hold(disk)

    assert suppression.release_unsuppressed(active) == []  # still suppressed

    # The disk Error ceases by itself; then the controlling Error ceases
    disk.state = ErrorPrevalence.NOT_PREVALENT
    del active["res:DiskOffline"]
    power.state = ErrorPrevalence.NOT_PREVALENT
    del active["res:PowerFailure"]

    assert suppression.release_unsuppressed(active) == [fan]  # only the Error that is still prevalent
    assert suppression.held == {}


# --- 5.4.5 Correlation ---

def cable_break_correlation() -> Correlation:
    """A correlation with one rule: link failures on both ends of a cable mean a broken cable."""
    correlation = Correlation()
    correlation.add_rule(
        rule_name="cable_break",
        required_errors={"LinkFail_NE1", "LinkFail_NE2"},
        time_window=5.0,
        root_error_type="PhysicalCableBroken",
        target_entity="Cable_NE1_NE2"
    )
    return correlation


def test_correlation_generates_one_root_cause_error_and_ceases_it_with_the_pattern():
    """
    Correlation (Section 5.4.5): the Root Cause Error is generated once when all required
    Errors are prevalent within the time window, carries the earliest time of appearance,
    and ceases when the pattern is gone.
    """
    correlation = cable_break_correlation()
    ne1 = prevalent_error("LinkFail_NE1", "NE1", appeared=10.0)
    ne2 = prevalent_error("LinkFail_NE2", "NE2", appeared=12.0)

    assert correlation.evaluate(as_active_errors(ne1)) == ([], [])

    generated, ceased = correlation.evaluate(as_active_errors(ne1, ne2))
    assert ceased == [] and len(generated) == 1
    root = generated[0]
    assert (root.error_type, root.failed_entity, root.state) == ("PhysicalCableBroken", "Cable_NE1_NE2", ErrorPrevalence.PREVALENT)
    assert root.time_of_appearance == 10.0
    assert correlation.is_replaced(ne1) and correlation.is_replaced(ne2)

    assert correlation.evaluate(as_active_errors(ne1, ne2)) == ([], [])  # pattern unchanged: no second Error

    generated, ceased = correlation.evaluate(as_active_errors(ne2))
    assert generated == [] and ceased == [root]
    assert root.state == ErrorPrevalence.NOT_PREVALENT
    assert not correlation.is_replaced(ne2)


def test_correlation_ignores_errors_outside_the_time_window():
    """Errors that appeared further apart than the time window do not match the rule."""
    correlation = cable_break_correlation()
    ne1 = prevalent_error("LinkFail_NE1", "NE1", appeared=10.0)
    ne2 = prevalent_error("LinkFail_NE2", "NE2", appeared=16.0)  # 6 s apart, window is 5 s

    assert correlation.evaluate(as_active_errors(ne1, ne2)) == ([], [])


def test_correlation_rule_can_require_the_dependees_state():
    """
    A rule with `dependee_state` matches only while the Dependees are in that state
    (Section 6.1.5: poor input while the provider is enabled means a broken connection).
    """
    correlation = Correlation()
    correlation.add_rule(
        rule_name="broken_power_cable",
        required_errors={"IncomingPowerLow"},
        time_window=5.0,
        root_error_type="BrokenPowerDistributionCable",
        target_entity="PowerCable",
        dependee_state=OperationalState.ENABLED
    )
    power_low = as_active_errors(prevalent_error("IncomingPowerLow"))
    provider_disabled = {"PSU": ExternalState(operational_state=OperationalState.DISABLED)}
    provider_enabled = {"PSU": ExternalState()}

    assert correlation.evaluate(power_low, provider_disabled) == ([], [])

    generated, _ = correlation.evaluate(power_low, provider_enabled)
    assert [e.error_type for e in generated] == ["BrokenPowerDistributionCable"]


# --- 5.4.6 Recovery ---

def test_recovery_chain_runs_procedures_in_order_until_one_succeeds():
    """
    Recovery chain (Section 5.9.1): the procedures run in the order they were registered
    and the chain stops at the first one that succeeds.
    """
    recovery = Recovery()
    calls = []

    def restart_vm(error):
        """First recovery step; it fails."""
        calls.append("restart_vm")
        return False, None

    def reload_vm(error):
        """Second recovery step; it succeeds."""
        calls.append("reload_vm")
        return True, None

    def reallocate_vm(error):
        """Heavier recovery step that must not be reached."""
        calls.append("reallocate_vm")
        return True, None

    for procedure in (restart_vm, reload_vm, reallocate_vm):
        recovery.register_procedure("VMExecutionFault", procedure)

    assert recovery.attempt_recovery(prevalent_error("VMExecutionFault")) == (True, None)
    assert calls == ["restart_vm", "reload_vm"]  # the chain stops at the first success
    assert recovery.last_attempted == ["restart_vm", "reload_vm"]


def test_failed_recovery_chain_collects_assistance_information():
    """
    Assisted recovery (Section 5.9.3): if every procedure fails, the partial results of all
    of them are combined for the next System in the recovery chain.
    """
    recovery = Recovery()
    recovery.register_procedure("VMExecutionFault", lambda error: (False, {"recovered_vms": 7}))
    recovery.register_procedure("VMExecutionFault", lambda error: (False, None))
    recovery.register_procedure("VMExecutionFault", lambda error: (False, {"missing_vms": 3}))

    recovered, assistance = recovery.attempt_recovery(prevalent_error("VMExecutionFault"))

    assert not recovered
    assert assistance == {"recovered_vms": 7, "missing_vms": 3}
    assert len(recovery.last_attempted) == 3


def test_recovery_without_procedure_fails_and_ceased_error_needs_none():
    """
    Without a registered procedure the recovery fails without information; an Error that
    is no longer prevalent needs no recovery.
    """
    recovery = Recovery()
    error = prevalent_error("UnknownFault")

    assert recovery.attempt_recovery(error) == (False, None)

    error.state = ErrorPrevalence.NOT_PREVALENT
    assert recovery.attempt_recovery(error) == (True, None)


# --- 5.4.7 Reporting ---

@pytest.mark.parametrize(
    "is_managed_boundary, is_service_impact, expected_class",
    [
        (False, False, ReportClass.SYSTEM_FAILURE),
        (False, True, ReportClass.SERVICE_FAILURE),
        (True, False, ReportClass.RESOURCE_ALARM),
        (True, True, ReportClass.SERVICE_ALARM),
    ],
)
def test_report_class_depends_on_receiver_and_service_impact(is_managed_boundary, is_service_impact, expected_class):
    """
    Reporting (Section 5.4.7): the report class follows from the receiver (a Managing
    System or not) and from whether a Service is affected.
    """
    reporting = Reporting("sys", is_managed_boundary=is_managed_boundary)

    failure = reporting.report(prevalent_error("E"), is_service_impact=is_service_impact)

    assert failure is not None
    assert failure.report_class == expected_class
    assert failure.is_alarm == is_managed_boundary
    assert failure.is_service_failure == is_service_impact
    assert failure.severity == (Severity.CRITICAL if is_service_impact else Severity.MAJOR)
    assert reporting.active_list(expected_class) == [failure]


def test_reporting_raises_once_and_ceases_into_the_history_log():
    """
    A Failure is raised once, not repeated while it is raised, and on cease gets its cease
    time and moves to the history log.
    """
    reporting = Reporting("sys", is_managed_boundary=True)
    error = prevalent_error("EthernetLinkFailure", "Port_0", appeared=10.0)

    failure = reporting.report(error)
    assert failure is not None
    assert (failure.failure_type, failure.failed_entity, failure.alarm_state) == ("EthernetLinkFailure", "Port_0", AlarmState.RAISED)
    assert failure.raise_time == 10.0 and failure.cease_time is None

    assert reporting.report(error) is None  # already raised: nothing new for the environment

    error.state = ErrorPrevalence.NOT_PREVALENT
    ceased = reporting.report(error, timestamp=25.0)
    assert ceased is not None and ceased is failure
    assert ceased.alarm_state == AlarmState.CEASED and ceased.cease_time == 25.0
    assert reporting.active_failures == {}
    assert reporting.history_log == [failure]


def test_reporting_does_not_cease_a_failure_that_was_never_raised():
    """Ceasing an Error that was never reported (e.g. a suppressed one) produces no report."""
    reporting = Reporting("sys")
    error = prevalent_error("E")
    error.state = ErrorPrevalence.NOT_PREVALENT

    assert reporting.report(error) is None
    assert reporting.history_log == []


def test_suppression_and_correlation_rules_can_be_removed_again():
    """The applied rules may vary over time (Section 5.4.4): a removed rule no longer applies."""
    suppression = Suppression()
    suppression.add_rule("PowerFailure", "FanSpeedLow")
    suppression.remove_rule("PowerFailure", "FanSpeedLow")
    fan, power = prevalent_error("FanSpeedLow"), prevalent_error("PowerFailure")

    assert not suppression.should_suppress(fan, as_active_errors(fan, power))

    correlation = cable_break_correlation()
    correlation.remove_rule("cable_break")
    ne1, ne2 = prevalent_error("LinkFail_NE1", "NE1"), prevalent_error("LinkFail_NE2", "NE2")

    assert correlation.evaluate(as_active_errors(ne1, ne2)) == ([], [])


def test_correlation_rule_can_name_the_entities_of_the_required_errors():
    """
    A requirement "<entity>:<Error Type>" matches the Error on that entity only. This
    allows a rule for the same Error Type on two particular resources, e.g. the two
    ends of one cable, and the Root Cause Error names the correlated entities.
    """
    correlation = Correlation()
    correlation.add_rule(
        rule_name="cable_NE1_NE2",
        required_errors={"NE1:EthernetLinkFailure", "NE2:EthernetLinkFailure"},
        time_window=5.0,
        root_error_type="PhysicalCableBroken",
        target_entity="Cable_NE1_NE2"
    )
    ne1 = prevalent_error("EthernetLinkFailure", "NE1")
    ne2 = prevalent_error("EthernetLinkFailure", "NE2")
    ne3 = prevalent_error("EthernetLinkFailure", "NE3")

    assert correlation.evaluate(as_active_errors(ne1, ne3)) == ([], [])  # NE3 is not part of the rule

    generated, _ = correlation.evaluate(as_active_errors(ne1, ne2, ne3))
    assert [e.error_type for e in generated] == ["PhysicalCableBroken"]
    assert generated[0].metadata["correlated_entities"] == ["NE1", "NE2"]
    assert correlation.is_replaced(ne1) and not correlation.is_replaced(ne3)


def test_recovery_procedure_carries_its_name_and_type():
    """
    A recovery procedure can be registered with a name and one of the four types of
    Section 5.9 (disable, reconfigure, reset, adjust); the name identifies it in the
    list of attempted procedures.
    """
    recovery = Recovery()
    recovery.register_procedure("PortStuck", lambda error: (True, None), kind=RecoveryType.RESET, name="reset_port")

    assert recovery.attempt_recovery(prevalent_error("PortStuck")) == (True, None)
    assert recovery.last_attempted == ["reset_port"]
    procedure = recovery.procedures["PortStuck"][0]
    assert isinstance(procedure, RecoveryProcedure) and procedure.kind == RecoveryType.RESET


def test_alarm_follows_the_life_cycle_raised_acknowledged_cleared_ceased():
    """
    Alarm life cycle (Section 2.2.5, Figure 2): the operator acknowledges a raised
    Alarm and clears it after the Corrective Action; it ceases when the System has
    recovered. Every step is recorded in the event log, and steps out of order are refused.
    """
    reporting = Reporting("sys", is_managed_boundary=True)
    error = prevalent_error("BoardFailure", "Board_1", appeared=10.0)
    alarm = reporting.report(error)
    assert alarm is not None

    with pytest.raises(ValueError):
        reporting.clear(alarm.failure_id)  # not acknowledged yet
    with pytest.raises(KeyError):
        reporting.acknowledge("no-such-id")

    assert reporting.acknowledge(alarm.failure_id, timestamp=20.0).alarm_state == AlarmState.ACKNOWLEDGED
    assert reporting.clear(alarm.failure_id, timestamp=30.0).alarm_state == AlarmState.CLEARED
    assert reporting.active_list(ReportClass.RESOURCE_ALARM) == [alarm]  # active until the System recovers

    error.state = ErrorPrevalence.NOT_PREVALENT
    reporting.report(error, timestamp=40.0)

    assert alarm.alarm_state == AlarmState.CEASED
    assert [(e["event"], e["event_time"]) for e in reporting.event_log] == [
        ("raised", 10.0), ("acknowledged", 20.0), ("cleared", 30.0), ("ceased", 40.0)
    ]


def test_report_uses_the_alarm_type_and_corrective_action_of_the_information_model():
    """
    The reporting Stereotype translates the internal Error Type to the Alarm Type of
    the external Information Model and conveys the Corrective Action (Sections 2.2.6
    and 2.2.10). The original Error Type stays available.
    """
    reporting = Reporting("sys", is_managed_boundary=True)
    reporting.failure_type_map["EthernetLinkFailure"] = "Ethernet Link Failure"
    reporting.corrective_actions["EthernetLinkFailure"] = "Replace the cable"

    alarm = reporting.report(prevalent_error("EthernetLinkFailure", "Port_0"), related_entities=["Cable_7"])

    assert alarm is not None
    assert (alarm.failure_type, alarm.error_type) == ("Ethernet Link Failure", "EthernetLinkFailure")
    assert alarm.corrective_action == "Replace the cable"
    assert alarm.related_entities == ["Cable_7"]
    assert alarm.to_dict()["failure_type"] == "Ethernet Link Failure"


def test_service_report_carries_the_service_state_and_degradation_level():
    """
    Table 2: a Service Alarm tells the state of the Service. A failed Service is
    critical with degradation level 1; a degraded Service is minor with the given
    level. On cease the Service is operational again.
    """
    reporting = Reporting("sys", is_managed_boundary=True)
    failed_error = prevalent_error("ControlPlaneMissing")
    degraded_error = prevalent_error("ControlPlaneDegraded")

    failed = reporting.report(failed_error, is_service_impact=True)
    degraded = reporting.report(
        degraded_error, is_service_impact=True, is_degraded=True, service_degradation_level=0.5
    )

    assert failed is not None and degraded is not None
    assert (failed.service_state, failed.service_degradation_level, failed.severity) == (
        ServiceState.FAILED, 1.0, Severity.CRITICAL
    )
    assert (degraded.service_state, degraded.service_degradation_level, degraded.severity) == (
        ServiceState.DEGRADED, 0.5, Severity.MINOR
    )

    failed_error.state = ErrorPrevalence.NOT_PREVALENT
    reporting.report(failed_error)
    assert (failed.service_state, failed.service_degradation_level) == (ServiceState.OPERATIONAL, 0.0)
