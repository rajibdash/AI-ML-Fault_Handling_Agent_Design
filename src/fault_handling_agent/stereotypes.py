#!/usr/bin/env python3

"""
Author: Rajib Dash
The seven functional Stereotypes of the Fault Handling Agent (Section 5.4).

A Stereotype is a template for one fault handling function; a System "fills" it with a
realization and parameters (Section 5, prolog). A Fault is processed by the Stereotypes
in this order (Figure 10 and Appendix E, FH Agent package):

    step 1  condition detection   Observation Point -> Abnormal Condition        (5.4.1)
    step 2  filter                Abnormal Condition -> Permanent Abnormal Cond.  (5.4.2)
    step 3  error manifestation   Permanent Abnormal Condition -> Error           (5.4.3)
    step 4a suppression           decides whether the Error is a secondary fault  (5.4.4)
    step 4b correlation           replaces several Errors by a Root Cause Error   (5.4.5)
    step 5  recovery              tries to remove the Root Cause Error            (5.4.6)
    step 6  reporting             exposes the Error as a System Failure / Alarm   (5.4.7)

Each class in this module realizes one Stereotype in a generic, data-driven way: its
behaviour is controlled by parameters (guard criteria, filter settings, rules,
procedures) that are set by the System designer or by the AI Framework
(`ai_framework.py`). The FH Agent in `agent_system.py` connects the Stereotypes into
Fault Threads.

All times are seconds; functions that take a `timestamp`/`now` use the current time if
it is omitted.
"""

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple
import time
import uuid

from .models import (
    LOWER_LAYER_SERVICE_FAULT, AbnormalCondition, AlarmState, Error, ErrorPrevalence,
    ExternalState, FaultState, ObservationPoint, OperationalState, RecoveryType, ReportClass,
    ServiceState, Severity, SystemFailure
)

# A recovery procedure takes the Error and returns (success, partial recovery information)
RecoveryAction = Callable[[Error], Tuple[bool, Optional[Dict[str, Any]]]]


def _new_id() -> str:
    """Returns a short unique identity for a new information entity."""
    return str(uuid.uuid4())[:8]


def error_key(error: Error) -> str:
    """
    Returns the key that identifies an Error within one System: the failed entity
    together with the Error Type. A System has at most one Error per key at a time.
    """
    return f"{error.failed_entity}:{error.error_type}"


# --- 5.4.1 Condition Detection Stereotype ---
class ConditionDetection:
    """
    Condition detection function for one Observation Point (Section 5.4.1).

    It analyses the value of the Observation Point with a guard criterion and maintains
    the Fault state: when the guard criterion is broken the Fault becomes active and an
    Abnormal Condition is set; when the value is normal again the Abnormal Condition is
    reset. Several detectors with different guard criteria can observe the same
    Observation Point, each producing its own Abnormal Condition.
    """
    def __init__(self, op_id: str, condition_type: str, guard_fn: Callable[[Any], bool]):
        """
        Args:
            op_id: the Observation Point this function observes.
            condition_type: name of the Abnormal Condition it generates, e.g. "LOS".
                It must be unique within the FH Agent.
            guard_fn: the guard criterion. It receives the observed value and returns
                True if the value is abnormal. It can be replaced at run time, e.g. by
                the AI Framework.
        """
        self.op_id = op_id
        self.condition_type = condition_type
        self.guard_fn = guard_fn  # Dynamically updatable by AI Framework
        # The Fault state is judged by the condition detection function, not by the
        # Observation Point, so several detectors can observe one Observation Point.
        self.fault_state = FaultState.DORMANT

    def evaluate(self, op: ObservationPoint, timestamp: Optional[float] = None) -> Optional[AbnormalCondition]:
        """
        Applies the guard criterion to the current value of the Observation Point.

        Args:
            op: the Observation Point, holding the value to judge.
            timestamp: when the value was observed.

        Returns:
            The Abnormal Condition if it was set (`is_active=True`) or reset
            (`is_active=False`) by this value, or None if the Fault state did not change.
        """
        is_violated = bool(self.guard_fn(op.current_value))
        if is_violated == (self.fault_state == FaultState.ACTIVE):
            return None
        self.fault_state = FaultState.ACTIVE if is_violated else FaultState.DORMANT
        op.fault_state = self.fault_state
        return AbnormalCondition(
            ac_id=_new_id(),
            op_id=op.op_id,
            resource_id=op.resource_id,
            condition_type=self.condition_type,
            is_active=is_violated,
            timestamp=time.time() if timestamp is None else timestamp
        )


# --- 5.4.2 Filtering Stereotypes ---
class BaseFilter(ABC):
    """
    Filter function (Section 5.4.2): turns the Abnormal Conditions of one condition
    detection function into a stable Permanent Abnormal Condition when they show a
    certain pattern.

    A filter is driven in two ways, because some patterns depend on time passing:

    * `process(ac)` feeds a set or a reset of the Abnormal Condition;
    * `poll(now)` re-evaluates the filter when only time has passed.

    Both return the Permanent Abnormal Condition at the moment it is set or reset, and
    None otherwise. `is_permanent_active` tells whether it is currently set.

    Subclasses implement the pattern in `_on_condition` and `_evaluate`.
    """
    def __init__(self):
        """Starts with the Permanent Abnormal Condition reset and no Abnormal Condition seen yet."""
        self.is_permanent_active: bool = False
        self._last_ac: Optional[AbnormalCondition] = None

    def process(self, ac: AbnormalCondition) -> Optional[AbnormalCondition]:
        """
        Feeds a set or reset of the Abnormal Condition to the filter.

        Args:
            ac: the Abnormal Condition event; its `timestamp` is the time of the event.

        Returns:
            The Permanent Abnormal Condition if this event sets or resets it, else None.
        """
        self._last_ac = ac
        self._on_condition(ac)
        return self._emit(ac.timestamp)

    def poll(self, now: Optional[float] = None) -> Optional[AbnormalCondition]:
        """
        Re-evaluates the filter at time `now` without a new Abnormal Condition event.

        Returns:
            The Permanent Abnormal Condition if the elapsed time sets or resets it, else None.
        """
        if self._last_ac is None:
            return None
        return self._emit(time.time() if now is None else now)

    def force_reset(self, now: Optional[float] = None) -> Optional[AbnormalCondition]:
        """
        Resets the Permanent Abnormal Condition regardless of the pattern, e.g. without
        waiting for a reset filter time. It is used when the observation ends because
        the observed resource is removed; the filter is not used afterwards.

        Returns:
            The reset Permanent Abnormal Condition, or None if it was not set.
        """
        if not self.is_permanent_active or self._last_ac is None:
            return None
        self.is_permanent_active = False
        return replace(
            self._last_ac, ac_id=_new_id(), is_active=False, is_permanent=True,
            timestamp=time.time() if now is None else now
        )

    def _emit(self, now: float) -> Optional[AbnormalCondition]:
        """Returns the Permanent Abnormal Condition if its state changes at `now`."""
        wanted = self._evaluate(now)
        if wanted == self.is_permanent_active or self._last_ac is None:
            return None
        self.is_permanent_active = wanted
        return replace(self._last_ac, ac_id=_new_id(), is_active=wanted, is_permanent=True, timestamp=now)

    @abstractmethod
    def _on_condition(self, ac: AbnormalCondition) -> None:
        """Records a set or reset of the Abnormal Condition in the filter's state."""

    @abstractmethod
    def _evaluate(self, now: float) -> bool:
        """Returns whether the Permanent Abnormal Condition shall be set at time `now`."""


class PassThroughFilter(BaseFilter):
    """
    No filtering: every Abnormal Condition is permanent at once. Used for Abnormal
    Conditions that are stable by nature, e.g. a failed self test or an expired timeout.
    """
    def __init__(self):
        """Starts with the Abnormal Condition reset."""
        super().__init__()
        self._active = False

    def _on_condition(self, ac: AbnormalCondition) -> None:
        """Remembers whether the Abnormal Condition is set."""
        self._active = ac.is_active

    def _evaluate(self, now: float) -> bool:
        """The Permanent Abnormal Condition simply follows the Abnormal Condition."""
        return self._active


class TimeFilter(BaseFilter):
    """
    Time filter: the Permanent Abnormal Condition is set when the Abnormal Condition
    lasts for a certain time, and reset when the Abnormal Condition is reset.
    """
    def __init__(self, duration_sec: float = 2.0, reset_duration_sec: float = 0.0):
        """
        Args:
            duration_sec: how long the Abnormal Condition must last before the
                Permanent Abnormal Condition is set ("set filter time").
            reset_duration_sec: how long the Abnormal Condition must have been reset
                before the Permanent Abnormal Condition is reset ("reset filter time").
                With the default 0 it is reset together with the Abnormal Condition.
        """
        super().__init__()
        self.duration_sec = duration_sec
        self.reset_duration_sec = reset_duration_sec
        self._set_since: Optional[float] = None
        self._reset_since: Optional[float] = None

    def _on_condition(self, ac: AbnormalCondition) -> None:
        """
        On a set: starts the set timer (unless it is already running) and stops the reset timer.
        On a reset: stops the set timer and starts the reset timer.
        """
        if ac.is_active:
            if self._set_since is None:
                self._set_since = ac.timestamp
            self._reset_since = None
        else:
            self._set_since = None
            self._reset_since = ac.timestamp

    def _evaluate(self, now: float) -> bool:
        """
        While the Abnormal Condition is set, the Permanent Abnormal Condition is set once the
        condition has lasted `duration_sec`, and then stays set. While the Abnormal Condition is
        reset, it stays set only until the condition has been gone for `reset_duration_sec`.
        """
        if self._set_since is not None:
            return self.is_permanent_active or (now - self._set_since) >= self.duration_sec
        return (
            self.is_permanent_active
            and self._reset_since is not None
            and (now - self._reset_since) < self.reset_duration_sec
        )


class LeakyBucketFilter(BaseFilter):
    """
    Leaking bucket filter: the Permanent Abnormal Condition is set when a certain time
    density (burst) of Abnormal Condition Cycles is observed. Every set of the
    Abnormal Condition adds one unit to a bucket that leaks at a constant rate.
    """
    def __init__(self, leak_rate_per_sec: float = 0.5, raise_threshold: float = 3.0, reset_threshold: float = 0.5):
        """
        Args:
            leak_rate_per_sec: how many units leave the bucket per second.
            raise_threshold: bucket level at which the Permanent Abnormal Condition is set.
            reset_threshold: bucket level at or below which it is reset.
        """
        super().__init__()
        self.leak_rate = leak_rate_per_sec
        self.raise_threshold = raise_threshold
        self.reset_threshold = reset_threshold
        self.bucket_level: float = 0.0
        self.last_update: Optional[float] = None

    def _leak(self, now: float) -> None:
        """Lowers the bucket level by what has leaked since the last update."""
        if self.last_update is not None and now > self.last_update:
            self.bucket_level = max(0.0, self.bucket_level - (now - self.last_update) * self.leak_rate)
        if self.last_update is None or now > self.last_update:
            self.last_update = now

    def _on_condition(self, ac: AbnormalCondition) -> None:
        """
        Lets the bucket leak up to the time of the event, then adds one unit for a set.
        A reset adds nothing.
        """
        self._leak(ac.timestamp)
        if ac.is_active:
            self.bucket_level += 1.0

    def _evaluate(self, now: float) -> bool:
        """
        Lets the bucket leak up to `now`, then compares the level with the thresholds. Between
        the reset and the raise threshold the previous state is kept (hysteresis), so the
        Permanent Abnormal Condition does not flap.
        """
        self._leak(now)
        if self.bucket_level >= self.raise_threshold:
            return True
        if self.bucket_level <= self.reset_threshold:
            return False
        return self.is_permanent_active


class FrequencyFilter(BaseFilter):
    """
    Frequency filter: the Permanent Abnormal Condition is set when the frequency of
    Abnormal Condition Cycles, measured over a sliding window, is above a threshold,
    and reset when the frequency decreases below a threshold.
    """
    def __init__(self, window_sec: float = 10.0, raise_frequency: float = 0.5, clear_frequency: Optional[float] = None):
        """
        Args:
            window_sec: length of the analysing sliding window.
            raise_frequency: cycles per second at or above which the condition is set.
            clear_frequency: cycles per second below which it is reset; defaults to
                `raise_frequency`.
        """
        super().__init__()
        self.window_sec = window_sec
        self.raise_frequency = raise_frequency
        self.clear_frequency = raise_frequency if clear_frequency is None else clear_frequency
        self._cycle_times: Deque[float] = deque()

    def frequency(self, now: float) -> float:
        """Returns the Abnormal Condition Cycles per second within the window that ends at `now`."""
        while self._cycle_times and self._cycle_times[0] <= now - self.window_sec:
            self._cycle_times.popleft()
        return len(self._cycle_times) / self.window_sec

    def _on_condition(self, ac: AbnormalCondition) -> None:
        """Records the time of each set; one set is one Abnormal Condition Cycle."""
        if ac.is_active:
            self._cycle_times.append(ac.timestamp)

    def _evaluate(self, now: float) -> bool:
        """
        Compares the cycle frequency in the window with the thresholds. Between the clear and
        the raise frequency the previous state is kept.
        """
        frequency = self.frequency(now)
        if frequency >= self.raise_frequency:
            return True
        if frequency < self.clear_frequency:
            return False
        return self.is_permanent_active


class CountingFilter(BaseFilter):
    """
    Counting filter: the Permanent Abnormal Condition is set when the number of
    Abnormal Condition Cycles reaches a threshold. It is reset only by an external
    action or when the stream of cycles stops for a while.
    """
    def __init__(self, threshold_count: int = 3, quiet_period_sec: Optional[float] = None):
        """
        Args:
            threshold_count: number of cycles at which the condition is set.
            quiet_period_sec: if given, the count starts again from zero when no cycle
                arrives for this long. If None, only `external_reset` resets the filter.
        """
        super().__init__()
        self.threshold_count = threshold_count
        self.quiet_period_sec = quiet_period_sec
        self.count = 0
        self._last_cycle: Optional[float] = None

    def _on_condition(self, ac: AbnormalCondition) -> None:
        """
        Counts a set. If the quiet period has passed since the previous cycle, the count starts
        from zero first.
        """
        if ac.is_active:
            self._expire(ac.timestamp)
            self.count += 1
            self._last_cycle = ac.timestamp

    def _expire(self, now: float) -> None:
        """Empties the counter if the quiet period has passed since the last cycle."""
        if (
            self.quiet_period_sec is not None
            and self._last_cycle is not None
            and (now - self._last_cycle) >= self.quiet_period_sec
        ):
            self.count = 0

    def _evaluate(self, now: float) -> bool:
        """
        The Permanent Abnormal Condition is set while the count is at or above the threshold;
        an expired quiet period empties the counter first.
        """
        self._expire(now)
        return self.count >= self.threshold_count

    def external_reset(self) -> None:
        """
        Empties the counter, e.g. from a recovery procedure. The reset of the Permanent
        Abnormal Condition is emitted by the next `process` or `poll`.
        """
        self.count = 0


class CompositeFilter(BaseFilter):
    """
    Combination of basic filter models (Section 5.4.2: "any possible combination of
    models"). The Permanent Abnormal Condition is set while any member filter has it
    set, e.g. a leaky bucket for bursts combined with a time filter for a lasting
    condition.
    """
    def __init__(self, *filters: BaseFilter):
        """
        Args:
            filters: the member filters; each receives every Abnormal Condition event.
        """
        super().__init__()
        self.filters: Tuple[BaseFilter, ...] = filters

    def _on_condition(self, ac: AbnormalCondition) -> None:
        """Passes the event to every member filter."""
        for member in self.filters:
            member.process(ac)

    def _evaluate(self, now: float) -> bool:
        """
        Lets every member act on the elapsed time, then reports whether any member has its
        Permanent Abnormal Condition set.
        """
        for member in self.filters:
            member.poll(now)
        return any(member.is_permanent_active for member in self.filters)


# --- 5.4.3 Error Manifestation Stereotype ---
class ErrorManifestation:
    """
    Error manifestation function (Section 5.4.3): makes the System aware of a prevalent
    Error. It decides which Error a Permanent Abnormal Condition means, references the
    failed resource/function, time stamps the Error and keeps the set of prevalent
    Errors, which is part of the System's Collective State.
    """
    def __init__(self, condition_to_error_map: Dict[str, str]):
        """
        Args:
            condition_to_error_map: which Error Type each Abnormal Condition type
                manifests as. A condition type that is not in the map manifests as
                "Err_<condition type>".
        """
        self.condition_to_error_map = condition_to_error_map
        self.active_errors: Dict[str, Error] = {}  # Key: failed_entity:error_type
        # Permanent Abnormal Conditions currently causing each Error
        self._causes: Dict[str, Set[str]] = {}

    def manifest(self, pac: AbnormalCondition) -> Optional[Error]:
        """
        Updates the System's Errors for a Permanent Abnormal Condition that was set or reset.

        An Error that is caused by several conditions (e.g. 'Lower layer Service Fault'
        with two disabled Dependees) stays prevalent until the last of them is reset.

        Args:
            pac: the Permanent Abnormal Condition; `is_active` tells set from reset.

        Returns:
            The Error whose state changed: a new prevalent Error for a set, the ceased
            Error (state NOT_PREVALENT) for a reset; None if the Errors are unchanged.
        """
        error_type = self.condition_to_error_map.get(pac.condition_type, f"Err_{pac.condition_type}")
        key = f"{pac.resource_id}:{error_type}"

        if pac.is_active:
            self._causes.setdefault(key, set()).add(pac.condition_type)
            existing = self.active_errors.get(key)
            if existing is not None and existing.state == ErrorPrevalence.PREVALENT:
                return None
            err = Error(
                error_id=_new_id(),
                error_type=error_type,
                failed_entity=pac.resource_id,
                state=ErrorPrevalence.PREVALENT,
                time_of_appearance=pac.timestamp
            )
            self.active_errors[key] = err
            return err

        causes = self._causes.get(key, set())
        causes.discard(pac.condition_type)
        if causes:
            return None
        self._causes.pop(key, None)
        err = self.active_errors.pop(key, None)
        if err is not None:
            err.state = ErrorPrevalence.NOT_PREVALENT
        return err


# --- 5.4.4 Suppression Stereotype (Dynamic Binding & Rule Based) ---
class Suppression:
    """
    Suppression function (Section 5.4.4, Figure 20): a gate that stops an "object"
    Error from continuing its Fault Thread while certain "controlling" Errors are
    prevalent, because the object Error is then a secondary fault.

    Two kinds of rules apply:

    * explicit rules (controlling Error Type, object Error Type);
    * the dynamic binding rule (Section 6.1.5, Appendix B): every native Error of the
      System is suppressed while 'Lower layer Service Fault' is prevalent, i.e. while
      the Dependees do not deliver their Service. It needs no knowledge of the type or
      instance of the Dependees.

    Suppressed Errors are held; when the controlling Error ceases the gate opens again
    and the held Errors that are still prevalent continue their Fault Thread (the
    inverse rule).
    """
    def __init__(self):
        # Rules: list of tuples (controlling_error_type, suppressed_object_error_type)
        """
        Starts without explicit rules and without held Errors. The dynamic binding rule is always active.
        """
        self.rules: List[Tuple[str, str]] = []
        # Object Errors whose path to the output is currently closed, by failed_entity:error_type
        self.held: Dict[str, Error] = {}

    def add_rule(self, controlling_error_type: str, object_error_type: str):
        """
        Adds a suppression rule: Errors of `object_error_type` are suppressed while an
        Error of `controlling_error_type` is prevalent. Adding a rule twice has no effect.
        """
        if (controlling_error_type, object_error_type) not in self.rules:
            self.rules.append((controlling_error_type, object_error_type))

    def remove_rule(self, controlling_error_type: str, object_error_type: str):
        """Removes a suppression rule, if present. The applied rules may vary over time."""
        if (controlling_error_type, object_error_type) in self.rules:
            self.rules.remove((controlling_error_type, object_error_type))

    def should_suppress(self, target_error: Error, active_errors: Dict[str, Error]) -> bool:
        """
        Decides whether the object Error shall be suppressed.

        Args:
            target_error: the object Error.
            active_errors: the Errors of the System (the controlling input Errors).

        Returns:
            True if a rule matches. An Error that is no longer prevalent is never
            suppressed, so that clear Fault Threads always pass.
        """
        if target_error.state == ErrorPrevalence.NOT_PREVALENT:
            return False  # Never suppress clear threads

        active_types = {e.error_type for e in active_errors.values() if e.state == ErrorPrevalence.PREVALENT}

        # 1. Dynamic Binding Suppression (Section 6.1.5 & Appendix B):
        # Suppress native Errors while 'Lower layer Service Fault' is prevalent
        if target_error.error_type != LOWER_LAYER_SERVICE_FAULT and LOWER_LAYER_SERVICE_FAULT in active_types:
            return True

        # 2. Explicit Suppression Rules (Section 5.4.4)
        for ctrl_type, obj_type in self.rules:
            if target_error.error_type == obj_type and ctrl_type in active_types:
                return True

        return False

    def hold(self, error: Error) -> None:
        """Remembers a suppressed Error so it can be released when the gate opens again."""
        self.held[error_key(error)] = error

    def release(self, error: Error) -> bool:
        """
        Forgets a held Error, e.g. when it ceases.

        Returns:
            True if the Error was held, i.e. it was suppressed and never reported.
        """
        return self.held.pop(error_key(error), None) is not None

    def release_unsuppressed(self, active_errors: Dict[str, Error]) -> List[Error]:
        """
        Applies the inverse of the suppression rules.

        Args:
            active_errors: the Errors of the System.

        Returns:
            The held Errors that are still prevalent but no longer suppressed. They are
            no longer held; the caller continues their Fault Threads. Held Errors that
            ceased in the meantime are dropped.
        """
        released = []
        for key, error in list(self.held.items()):
            if error.state != ErrorPrevalence.PREVALENT or active_errors.get(key) is not error:
                del self.held[key]
            elif not self.should_suppress(error, active_errors):
                del self.held[key]
                released.append(error)
        return released


# --- 5.4.5 Correlation Stereotype ---
class Correlation:
    """
    Correlation function (Section 5.4.5, Figure 21): recognizes a pattern in a set of
    Errors and generates one Root Cause Error that replaces them. The generated Error
    is defined by the rule; it need not exist in the Information Models the input
    Errors come from (e.g. two "link failure" Errors are replaced by "cable broken").

    A generated Root Cause Error stays prevalent while its pattern holds and ceases
    when the pattern is gone.
    """
    def __init__(self):
        # Pattern: {rule_name: {"required_errors": set, "time_window": float, "root_error_type": str,
        #                       "target_entity": str, "dependee_state": Optional[OperationalState]}}
        """Starts without rules and without generated Root Cause Errors."""
        self.rules: Dict[str, Dict[str, Any]] = {}
        # Root Cause Errors generated by the rules whose pattern currently holds
        self.active_roots: Dict[str, Error] = {}

    def add_rule(
        self,
        rule_name: str,
        required_errors: Set[str],
        time_window: float,
        root_error_type: str,
        target_entity: str,
        dependee_state: Optional[OperationalState] = None
    ):
        """
        Adds or replaces a correlation rule.

        Args:
            rule_name: identity of the rule.
            required_errors: the Errors that must all be prevalent (the trigger pattern).
                Each is either an Error Type, which matches that type on any entity, or
                "<failed entity>:<Error Type>", which matches it on that entity only.
            time_window: the Errors must have appeared within this many seconds of each other.
            root_error_type: Error Type of the Root Cause Error the rule generates.
            target_entity: failed entity of the generated Error.
            dependee_state: if given, the pattern also requires every Dependee of the
                System to be in this operational state. This expresses rules such as
                "poor incoming power while the provider is still enabled means a broken
                cable" (Section 6.1.5) without naming the Dependees.
        """
        self.rules[rule_name] = {
            "required_errors": set(required_errors),
            "time_window": time_window,
            "root_error_type": root_error_type,
            "target_entity": target_entity,
            "dependee_state": dependee_state
        }

    def remove_rule(self, rule_name: str):
        """Removes a correlation rule, if present. A Root Cause Error it generated stays until it ceases."""
        if rule_name not in self.active_roots:
            self.rules.pop(rule_name, None)

    def evaluate(
        self,
        active_errors: Dict[str, Error],
        dependee_states: Optional[Dict[str, ExternalState]] = None
    ) -> Tuple[List[Error], List[Error]]:
        """
        Compares the Errors with the correlation rules.

        Args:
            active_errors: the Errors to correlate (the input Errors).
            dependee_states: External States of the System's Dependees, for rules with
                a `dependee_state`.

        Returns:
            (generated, ceased): the Root Cause Errors newly generated because the
            pattern of a rule appeared, and the Root Cause Errors generated earlier
            whose pattern is gone (their state is set to NOT_PREVALENT).
        """
        prevalent = [e for e in active_errors.values() if e.state == ErrorPrevalence.PREVALENT]
        generated: List[Error] = []
        ceased: List[Error] = []

        for rule_name, rule in self.rules.items():
            members = [e for e in prevalent if self._is_required(rule["required_errors"], e)]
            pattern_present = all(
                any(self.requirement_matches(requirement, e) for e in members)
                for requirement in rule["required_errors"]
            )
            if pattern_present and rule["dependee_state"] is not None:
                pattern_present = all(
                    s.operational_state == rule["dependee_state"] for s in (dependee_states or {}).values()
                )

            root = self.active_roots.get(rule_name)
            if root is not None:
                if not pattern_present:
                    del self.active_roots[rule_name]
                    root.state = ErrorPrevalence.NOT_PREVALENT
                    ceased.append(root)
                continue
            if not pattern_present:
                continue

            timestamps = [e.time_of_appearance for e in members]
            if (max(timestamps) - min(timestamps)) > rule["time_window"]:
                continue
            root = Error(
                error_id=_new_id(),
                error_type=rule["root_error_type"],
                failed_entity=rule["target_entity"],
                state=ErrorPrevalence.PREVALENT,
                time_of_appearance=min(timestamps),
                is_root_cause=True,
                metadata={
                    "correlation_rule": rule_name,
                    "required_errors": sorted(rule["required_errors"]),
                    "correlated_entities": sorted({e.failed_entity for e in members})
                }
            )
            self.active_roots[rule_name] = root
            generated.append(root)

        return generated, ceased

    @staticmethod
    def requirement_matches(requirement: str, error: Error) -> bool:
        """
        Returns True if the Error fulfils one requirement of a rule: its Error Type, or
        "<failed entity>:<Error Type>" for a requirement that names the entity.
        """
        return requirement == error.error_type or requirement == error_key(error)

    @classmethod
    def _is_required(cls, required_errors, error: Error) -> bool:
        """Returns True if the Error fulfils any of the given requirements."""
        return any(cls.requirement_matches(requirement, error) for requirement in required_errors)

    def is_replaced(self, error: Error) -> bool:
        """Returns True if the Error is currently replaced by a generated Root Cause Error."""
        return any(
            self._is_required(self.rules[rule_name]["required_errors"], error) for rule_name in self.active_roots
        )

    @classmethod
    def replaces(cls, root: Error, error: Error) -> bool:
        """Returns True if the Error belongs to the pattern the Root Cause Error `root` was generated for."""
        return cls._is_required(root.metadata.get("required_errors", []), error)


# --- 5.4.6 Recovery Stereotype ---
@dataclass
class RecoveryProcedure:
    """
    An atomic recovery procedure with a name and a type (Section 5.9).

    Attributes:
        name: name of the procedure, e.g. "restart_vm". It identifies the procedure in
            Fault Threads and for the AI Framework.
        kind: which of the four main types of recovery the procedure is.
        action: the function that carries out the procedure. It receives the Error and
            returns (success, partial recovery information).
    """
    name: str
    kind: Optional[RecoveryType]
    action: RecoveryAction

    def __call__(self, error: Error) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Executes the procedure for the Error."""
        return self.action(error)


class Recovery:
    """
    Recovery function (Section 5.4.6): tries to remove a Root Cause Error with the
    recovery procedures registered for its Error Type.

    The procedures of one Error Type form a recovery chain (Section 5.9.1): they are
    tried in order, typically from the simplest to the heaviest, until one succeeds.
    The order can be re-ranked at run time by the AI Framework.
    """
    def __init__(self):
        # Callable returns: (success: bool, partial_info: Optional[Dict])
        """Starts without recovery procedures."""
        self.procedures: Dict[str, List[RecoveryAction]] = {}
        # Names of the procedures tried by the latest attempt_recovery, in order
        self.last_attempted: List[str] = []

    @staticmethod
    def procedure_name(action_fn: Callable) -> str:
        """Returns the name of a recovery procedure: its `name`, else its function name."""
        return getattr(action_fn, "name", None) or getattr(action_fn, "__name__", None) or repr(action_fn)

    def register_procedure(
        self,
        error_type: str,
        action_fn: RecoveryAction,
        kind: Optional[RecoveryType] = None,
        name: Optional[str] = None
    ):
        """
        Appends a recovery procedure to the recovery chain of an Error Type.

        Args:
            error_type: the Error Type the procedure recovers from.
            action_fn: called with the Error; returns (success, partial_info), where
                `partial_info` describes what a failed procedure did achieve.
            kind: type of recovery (disable, reconfigure, reset, adjust), if known.
            name: name of the procedure; defaults to the name of `action_fn`.
        """
        if kind is not None or name is not None:
            action_fn = RecoveryProcedure(name or self.procedure_name(action_fn), kind, action_fn)
        self.procedures.setdefault(error_type, []).append(action_fn)

    def attempt_recovery(self, error: Error) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Runs the recovery chain for the Error.

        Args:
            error: the Root Cause Error to recover from.

        Returns:
            (True, None) if a procedure removed the Error, or if the Error is no longer
            prevalent. (False, info) if every procedure failed or none is registered;
            `info` combines what the procedures recovered partially, to assist the next
            System in the recovery chain (Section 5.9.3), or is None.
            `last_attempted` lists the procedures that were tried.
        """
        self.last_attempted = []
        if error.state == ErrorPrevalence.NOT_PREVALENT:
            return True, None
        aggregated_assistance: Dict[str, Any] = {}
        for action in self.procedures.get(error.error_type, []):
            self.last_attempted.append(self.procedure_name(action))
            success, partial_info = action(error)
            if success:
                return True, None
            if partial_info:
                # Assisted Recovery (Section 5.9.3)
                aggregated_assistance.update(partial_info)
        return False, aggregated_assistance if aggregated_assistance else None


# --- 5.4.7 Reporting Stereotype ---
class Reporting:
    """
    Reporting function (Section 5.4.7, Figure 23): makes information about the System's
    Failures available to its environment.

    It converts an Error into the class of report that suits the receiver (System
    Failure, Service Failure, Service Alarm or Resource Alarm), keeps the active Failure
    lists and the history log, and records every event of a report in an event log.
    """
    def __init__(self, system_id: str, is_managed_boundary: bool = False):
        """
        Args:
            system_id: the reporting System.
            is_managed_boundary: True if the receiver is a Managing System (OSS/EMS);
                the reports are then Alarms.
        """
        self.system_id = system_id
        self.is_managed_boundary = is_managed_boundary  # True if reporting Alarms to OSS/EMS
        self.active_failures: Dict[str, SystemFailure] = {}
        self.history_log: List[SystemFailure] = []
        # Translation of internal Error Types to the Failure/Alarm Types of the external Information Model
        self.failure_type_map: Dict[str, str] = {}
        # Corrective Action per Error Type, conveyed with the report (Section 2.2.10)
        self.corrective_actions: Dict[str, str] = {}
        # Every event of every report: raised, acknowledged, cleared, ceased
        self.event_log: List[Dict[str, Any]] = []

    def report_class_for(self, is_service_impact: bool) -> ReportClass:
        """
        Selects the class of report from the receiver and the kind of Error.

        Args:
            is_service_impact: True if the Error means a Service is not delivered.
        """
        if self.is_managed_boundary:
            return ReportClass.SERVICE_ALARM if is_service_impact else ReportClass.RESOURCE_ALARM
        return ReportClass.SERVICE_FAILURE if is_service_impact else ReportClass.SYSTEM_FAILURE

    def active_list(self, report_class: ReportClass) -> List[SystemFailure]:
        """Returns the active Failure list of one report class, e.g. the Active Alarm List."""
        return [f for f in self.active_failures.values() if f.report_class == report_class]

    def find(self, failure_id: str) -> Optional[SystemFailure]:
        """Returns the active report with this identity, or None."""
        for failure in self.active_failures.values():
            if failure.failure_id == failure_id:
                return failure
        return None

    def report(
        self,
        error: Error,
        is_service_impact: bool = False,
        assistance_info: Optional[Dict] = None,
        timestamp: Optional[float] = None,
        is_degraded: bool = False,
        related_entities: Optional[List[str]] = None,
        service_degradation_level: Optional[float] = None
    ) -> Optional[SystemFailure]:
        """
        Raises the System Failure of a prevalent Error, or ceases it once the Error is
        no longer prevalent.

        Args:
            error: the Error to expose.
            is_service_impact: True if the Error means a Service is not delivered as agreed.
            assistance_info: result of a partial recovery, for assisted recovery.
            timestamp: the cease time when ceasing.
            is_degraded: True if the Error only reduces capacity or functionality.
            related_entities: instances related to the Failure.
            service_degradation_level: lost fraction of the Service (0..1) for a
                degraded Service; a failed Service is reported with 1.0.

        Returns:
            The raised or ceased System Failure, or None if nothing changes for the
            environment: the Failure is already raised, or there is no raised Failure to cease.
        """
        if error.state != ErrorPrevalence.PREVALENT:
            return self.withdraw(error, timestamp)
        key = error_key(error)
        if key in self.active_failures:
            return None

        report_class = self.report_class_for(is_service_impact)
        if is_degraded:
            severity = Severity.MINOR
        else:
            severity = Severity.CRITICAL if is_service_impact else Severity.MAJOR
        failure = SystemFailure(
            failure_type=self.failure_type_map.get(error.error_type, error.error_type),
            failed_entity=error.failed_entity,
            raise_time=error.time_of_appearance,
            is_service_failure=is_service_impact,
            is_alarm=self.is_managed_boundary,
            alarm_state=AlarmState.RAISED,
            severity=severity,
            related_entities=list(related_entities or []),
            assisted_recovery_info=assistance_info,
            report_class=report_class,
            error_type=error.error_type,
            corrective_action=self.corrective_actions.get(error.error_type)
        )
        if is_service_impact:
            failure.service_state = ServiceState.DEGRADED if is_degraded else ServiceState.FAILED
            if report_class == ReportClass.SERVICE_ALARM:
                failure.service_degradation_level = service_degradation_level if is_degraded else 1.0
        self.active_failures[key] = failure
        self._log_event("raised", failure, failure.raise_time)
        return failure

    def withdraw(self, error: Error, timestamp: Optional[float] = None) -> Optional[SystemFailure]:
        """
        Ceases the raised System Failure of the Error and moves it to the history log.

        Args:
            error: the Error whose report is ceased, e.g. because the Error ceased or
                because a Root Cause Error replaced it.
            timestamp: the cease time.

        Returns:
            The ceased System Failure, or None if the Error has no raised Failure.
        """
        failure = self.active_failures.pop(error_key(error), None)
        if failure is None:
            return None
        failure.cease_time = time.time() if timestamp is None else timestamp
        failure.alarm_state = AlarmState.CEASED
        if failure.service_state is not None:
            failure.service_state = ServiceState.OPERATIONAL
        if failure.service_degradation_level is not None:
            failure.service_degradation_level = 0.0
        self.history_log.append(failure)
        self._log_event("ceased", failure, failure.cease_time)
        return failure

    def acknowledge(self, failure_id: str, timestamp: Optional[float] = None) -> SystemFailure:
        """
        Records that the operator has recognized a raised Alarm (Figure 2: Raised -> Acknowledged).

        Raises:
            KeyError: no active report has this identity.
            ValueError: the report is not in the state raised.
        """
        return self._operator_transition(failure_id, AlarmState.RAISED, AlarmState.ACKNOWLEDGED, timestamp)

    def clear(self, failure_id: str, timestamp: Optional[float] = None) -> SystemFailure:
        """
        Records that the Corrective Action for an acknowledged Alarm is done
        (Figure 2: Acknowledged -> Cleared). The Alarm becomes ceased when the System
        has recovered, i.e. when its Error ceases.

        Raises:
            KeyError: no active report has this identity.
            ValueError: the report is not in the state acknowledged.
        """
        return self._operator_transition(failure_id, AlarmState.ACKNOWLEDGED, AlarmState.CLEARED, timestamp)

    def _operator_transition(
        self,
        failure_id: str,
        from_state: AlarmState,
        to_state: AlarmState,
        timestamp: Optional[float]
    ) -> SystemFailure:
        """Moves an active report from one Alarm State to the next on behalf of the operator."""
        failure = self.find(failure_id)
        if failure is None:
            raise KeyError(f"No active report with id {failure_id}")
        if failure.alarm_state != from_state:
            raise ValueError(
                f"Report {failure_id} is {failure.alarm_state.value}, expected {from_state.value}"
            )
        failure.alarm_state = to_state
        self._log_event(to_state.value, failure, time.time() if timestamp is None else timestamp)
        return failure

    def _log_event(self, event: str, failure: SystemFailure, event_time: float) -> None:
        """Appends an event of a report to the event log."""
        self.event_log.append({
            "event": event,
            "event_time": event_time,
            "failure_id": failure.failure_id,
            "failure_type": failure.failure_type,
            "failed_entity": failure.failed_entity,
            "report_class": failure.report_class.value
        })
