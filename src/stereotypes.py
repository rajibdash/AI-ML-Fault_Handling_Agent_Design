#!/usr/bin/env python3

"""Stereotypes for condition detection, filtering, and reporting in fault handling."""

import sys
import os
from abc import ABC, abstractmethod
from collections import deque
from dbm import error
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import time
import uuid

# Point to the project root instead of ../src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Need some fixes for .models issue.

from .models import (
    AbnormalCondition, AlarmState, AvailabilityStatus, Error, ErrorPrevalence,
    ExternalState, FaultState, ObservationPoint, OperationalState, Severity, SystemFailure
)

# --- 5.4.1 Condition Detection Stereotype ---
class ConditionDetection:
    def __init__(self, op_id: str, condition_type: str, guard_fn: Callable[[Any], bool]):
        self.op_id = op_id
        self.condition_type = condition_type
        self.guard_fn = guard_fn  # Dynamically updatable by AI Framework

    def evaluate(self, op: ObservationPoint) -> Optional[AbnormalCondition]:
        is_violated = self.guard_fn(op.current_value)
        
        if is_violated and op.fault_state == FaultState.DORMANT:
            op.fault_state = FaultState.ACTIVE
            return AbnormalCondition(
                ac_id=str(uuid.uuid4())[:8],
                op_id=op.op_id,
                resource_id=op.resource_id,
                condition_type=self.condition_type,
                is_active=True
            )
        elif not is_violated and op.fault_state == FaultState.ACTIVE:
            op.fault_state = FaultState.DORMANT
            return AbnormalCondition(
                ac_id=str(uuid.uuid4())[:8],
                op_id=op.op_id,
                resource_id=op.resource_id,
                condition_type=self.condition_type,
                is_active=False
            )
        return None

# --- 5.4.2 Filtering Stereotypes ---
class BaseFilter(ABC):
    @abstractmethod
    def process(self, ac: AbnormalCondition) -> Optional[AbnormalCondition]:
        pass

class PassThroughFilter(BaseFilter):
    def process(self, ac: AbnormalCondition) -> Optional[AbnormalCondition]:
        ac.is_permanent = True
        return ac

class TimeFilter(BaseFilter):
    """Generates Permanent Abnormal Condition if Abnormal Condition lasts >= duration_sec."""
    def __init__(self, duration_sec: float = 2.0):
        self.duration_sec = duration_sec
        self.active_since: Dict[str, float] = {}
        self.permanent_raised: Dict[str, bool] = {}

    def process(self, ac: AbnormalCondition) -> Optional[AbnormalCondition]:
        key = f"{ac.resource_id}:{ac.condition_type}"
        if ac.is_active:
            if key not in self.active_since:
                self.active_since[key] = ac.timestamp
            if (time.time() - self.active_since[key]) >= self.duration_sec and not self.permanent_raised.get(key):
                self.permanent_raised[key] = True
                ac.is_permanent = True
                return ac
        else:
            self.active_since.pop(key, None)
            if self.permanent_raised.pop(key, False):
                ac.is_permanent = True
                return ac
        return None

class LeakyBucketFilter(BaseFilter):
    """Generates Permanent Abnormal Condition based on burst density."""
    def __init__(self, leak_rate_per_sec: float = 0.5, raise_threshold: float = 3.0, reset_threshold: float = 0.5):
        self.leak_rate = leak_rate_per_sec
        self.raise_threshold = raise_threshold
        self.reset_threshold = reset_threshold
        self.bucket_level: float = 0.0
        self.last_update: float = time.time()
        self.is_permanent_active: bool = False

    def process(self, ac: AbnormalCondition) -> Optional[AbnormalCondition]:
        now = time.time()
        elapsed = now - self.last_update
        self.bucket_level = max(0.0, self.bucket_level - elapsed * self.leak_rate)
        self.last_update = now

        if ac.is_active:
            self.bucket_level += 1.0
            if self.bucket_level >= self.raise_threshold and not self.is_permanent_active:
                self.is_permanent_active = True
                ac.is_permanent = True
                return ac
        else:
            if self.bucket_level <= self.reset_threshold and self.is_permanent_active:
                self.is_permanent_active = False
                ac.is_permanent = True
                return ac
        return None

class CountingFilter(BaseFilter):
    """Generates Permanent Abnormal Condition after N cycles."""
    def __init__(self, threshold_count: int = 3):
        self.threshold_count = threshold_count
        self.count = 0
        self.triggered = False

    def process(self, ac: AbnormalCondition) -> Optional[AbnormalCondition]:
        if ac.is_active:
            self.count += 1
            if self.count >= self.threshold_count and not self.triggered:
                self.triggered = True
                ac.is_permanent = True
                return ac
        elif not ac.is_active and self.triggered and self.count == 0:
            self.triggered = False
            ac.is_permanent = True
            return ac
        return None

    def external_reset(self):
        self.count = 0
        self.triggered = False

# --- 5.4.3 Error Manifestation Stereotype ---
class ErrorManifestation:
    def __init__(self, condition_to_error_map: Dict[str, str]):
        self.condition_to_error_map = condition_to_error_map
        self.active_errors: Dict[str, Error] = {}  # Key: failed_entity:error_type

    def manifest(self, pac: AbnormalCondition) -> Optional[Error]:
        error_type = self.condition_to_error_map.get(pac.condition_type, f"Err_{pac.condition_type}")
        key = f"{pac.resource_id}:{error_type}"

        if pac.is_active:
            err = Error(
                error_id=str(uuid.uuid4())[:8],
                error_type=error_type,
                failed_entity=pac.resource_id,
                state=ErrorPrevalence.PREVALENT,
                time_of_appearance=pac.timestamp
            )
            self.active_errors[key] = err
            return err
        else:
            if key in self.active_errors:
                err = self.active_errors.pop(key)
                err.state = ErrorPrevalence.NOT_PREVALENT
                return err
        return None

# --- 5.4.4 Suppression Stereotype (Dynamic Binding & Rule Based) ---
class Suppression:
    def __init__(self):
        # Rules: list of tuples (controlling_error_type, suppressed_object_error_type)
        self.rules: List[Tuple[str, str]] = []

    def add_rule(self, controlling_error_type: str, object_error_type: str):
        if (controlling_error_type, object_error_type) not in self.rules:
            self.rules.append((controlling_error_type, object_error_type))

    def should_suppress(self, target_error: Error, active_errors: Dict[str, Error], dependee_states: Dict[str, ExternalState]) -> bool:
        if target_error.state == ErrorPrevalence.NOT_PREVALENT:
            return False  # Never suppress clear threads

        # 1. Dynamic Binding Suppression (Section 6.1.5):
        # Suppress native errors if any Dependee system is DISABLED
        if target_error.error_type != "LowerLayerServiceFault":
            for dep_id, ext_state in dependee_states.items():
                if ext_state.operational_state == OperationalState.DISABLED:
                    return True

        # 2. Explicit Suppression Rules (Section 5.4.4)
        active_types = {e.error_type for e in active_errors.values() if e.state == ErrorPrevalence.PREVALENT}
        for ctrl_type, obj_type in self.rules:
            if target_error.error_type == obj_type and ctrl_type in active_types:
                return True

        return False

# --- 5.4.5 Correlation Stereotype ---
class Correlation:
    def __init__(self):
        # Pattern: {rule_name: {"required_errors": set, "time_window": float, "root_error_type": str, "target_entity": str}}
        self.rules: Dict[str, Dict[str, Any]] = {}

    def add_rule(self, rule_name: str, required_errors: Set[str], time_window: float, root_error_type: str, target_entity: str):
        self.rules[rule_name] = {
            "required_errors": required_errors,
            "time_window": time_window,
            "root_error_type": root_error_type,
            "target_entity": target_entity
        }

    def evaluate(self, active_errors: Dict[str, Error]) -> Optional[Error]:
        now = time.time()
        prevalent = [e for e in active_errors.values() if e.state == ErrorPrevalence.PREVALENT]
        prevalent_types = {e.error_type for e in prevalent}

        for rule_name, rule in self.rules.items():
            if rule["required_errors"].issubset(prevalent_types):
                matching_errors = [e for e in prevalent if e.error_type in rule["required_errors"]]
                timestamps = [e.time_of_appearance for e in matching_errors]
                if (max(timestamps) - min(timestamps)) <= rule["time_window"]:
                    return Error(
                        error_id=str(uuid.uuid4())[:8],
                        error_type=rule["root_error_type"],
                        failed_entity=rule["target_entity"],
                        state=ErrorPrevalence.PREVALENT,
                        time_of_appearance=min(timestamps),
                        is_root_cause=True,
                        metadata={
                            "correlation_rule": rule_name,
                            "required_errors": sorted(rule["required_errors"])
                        }
                    )
        return None

# --- 5.4.6 Recovery Stereotype ---
class Recovery:
    def __init__(self):
        # Callable returns: (success: bool, partial_info: Optional[Dict])
        self.procedures: Dict[str, List[Callable[[Error], Tuple[bool, Optional[Dict]]]]] = {}

    def register_procedure(self, error_type: str, action_fn: Callable[[Error], Tuple[bool, Optional[Dict]]]):
        self.procedures.setdefault(error_type, []).append(action_fn)

    def attempt_recovery(self, error: Error) -> Tuple[bool, Optional[Dict[str, Any]]]:
        if error.state == ErrorPrevalence.NOT_PREVALENT:
            return True, None
        actions = self.procedures.get(error.error_type, [])
        aggregated_assistance = {}
        for action in actions:
            success, partial_info = action(error)
            if success:
                return True, None
            if partial_info:
                # Assisted Recovery (Section 5.9.3)
                aggregated_assistance.update(partial_info)
                return False, aggregated_assistance if aggregated_assistance else None
        return False, aggregated_assistance if aggregated_assistance else None
            
# --- 5.4.7 Reporting Stereotype ---
class Reporting:
    def __init__(self, system_id: str, is_managed_boundary: bool = False):
        self.system_id = system_id
        self.is_managed_boundary = is_managed_boundary  # True if reporting Alarms to OSS/EMS
        self.active_failures: Dict[str, SystemFailure] = {}
        self.history_log: List[SystemFailure] = []

    def report(self, error: Error, is_service_impact: bool = False, assistance_info: Optional[Dict] = None) -> SystemFailure:
        key = f"{error.failed_entity}:{error.error_type}"
        if error.state == ErrorPrevalence.PREVALENT:
            if key in self.active_failures:
                return self.active_failures[key]
            failure = SystemFailure(
                failure_type=error.error_type,
                failed_entity=error.failed_entity,
                raise_time=error.time_of_appearance,
                is_service_failure=is_service_impact,
                is_alarm=self.is_managed_boundary,
                alarm_state=AlarmState.RAISED,
                severity=Severity.CRITICAL if is_service_impact else Severity.MAJOR,
                assisted_recovery_info=assistance_info
            )
            self.active_failures[key] = failure
            return failure
        else:
            failure = self.active_failures.pop(key, None)
            if failure:
                failure.cease_time = time.time()
                failure.alarm_state = AlarmState.CEASED
                self.history_log.append(failure)
                return failure
            return SystemFailure(
                failure_type=error.error_type,
                failed_entity=error.failed_entity,
                cease_time=time.time(),
                alarm_state=AlarmState.CEASED
            )
