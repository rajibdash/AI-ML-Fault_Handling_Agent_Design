#!/usr/bin/env python3

"""
Author: Rajib Dash
Agent System for Fault Handling.

Coordinates the deployment and operation of Fault Handling Agents,
integrating the AI Framework for ontology management, knowledge base mining,
and root cause analysis.

Two classes are defined here:

* `FaultHandlingAgent` - the logical FH Agent of one System (Section 5). It connects the
  seven Stereotypes of `stereotypes.py` into Fault Threads: a change at an Observation
  Point is detected, filtered, manifested as an Error, checked by suppression and
  correlation, recovered from if possible and otherwise reported as a System Failure.

* `SystemNode` - a System in a System-of-Systems (Section 5.3). It owns an FH Agent,
  an External State and an Information Model, and is related to other Systems by
  - dependency: it observes the External State of its Dependees (Section 5.7.4.2);
    a disabled Dependee is a Fault for the Depender;
  - hierarchy: a superior System observes the System Failures of its sub-Systems, so
    that the Fault Thread continues on the next level ("super Fault Thread").

Typical use:

    eth = SystemNode("EthPort", is_managed_boundary=True)
    ip = SystemNode("IPInterface", is_managed_boundary=True)
    ip.add_dependee(eth)                                   # IP depends on Ethernet
    eth.fh_agent.register_observation_point(
        ObservationPoint("los", "EthPort", "los_bits", current_value=0),
        ConditionDetection("los", "LOS", lambda bits: bits >= 10),
        error_type="EthernetLinkFailure")
    failures = eth.inject_telemetry("los", 10)             # -> [EthernetLinkFailure alarm]
"""

import time
from typing import Any, Dict, List, Optional, Tuple

from .models import (
    LOWER_LAYER_SERVICE_DEGRADED, LOWER_LAYER_SERVICE_FAULT, AbnormalCondition, AlarmState,
    AvailabilityStatus, Error, ErrorPrevalence, ExternalState, FaultState, FaultThread,
    ObservationPoint, OperationalState, SystemFailure
)
from .stereotypes import (
    BaseFilter, ConditionDetection, Correlation, ErrorManifestation,
    PassThroughFilter, Recovery, Reporting, Suppression, error_key
)
from .ai_framework import AIParameterizationFramework, KnowledgeBase
from .information_model import (
    AlarmNotification, FailureNotification, InformationModel, ManagementInformationModel,
    StateNotification
)
from .troubleshooting import LogService, PerformanceCounters, TraceRecorder

# Errors a Depender derives from its Dependees' External State
DEPENDENCY_ERROR_TYPES = {LOWER_LAYER_SERVICE_FAULT, LOWER_LAYER_SERVICE_DEGRADED}


class FaultHandlingAgent:
    """
    Section 5: Logical Fault Handling Agent composed of the 7 Functional Stereotypes.
    Executes Fault Threads and interacts with State Handling & AI Framework.

    The agent is generic: what it does for a particular System is given by the
    Observation Points, detectors, filters, rules and recovery procedures registered
    with it.

    Attributes:
        system_id: the System the agent is associated with.
        observation_points: the Observation Points by id.
        detectors: the condition detection functions of each Observation Point.
        filters: the filter of each Abnormal Condition type.
        error_manifestation, suppression, correlation, recovery, reporting: the
            instantiated Stereotypes; rules and procedures are added on these objects.
        service_impacting_errors: Error Types that mean a Service is not delivered; they
            are reported as Service Failures/Service Alarms.
        degrading_errors: Error Types that leave the System operable with reduced
            capacity or functionality (External State enabled/degraded).
        thread_history: the executed Fault Threads, oldest first.
        performance: counters of the fault handling activity (Appendix D.II).
        kb, ai_framework: the Knowledge Base and AI Framework, or None if the agent is
            parameterized manually.
    """
    def __init__(self, system_id: str, is_managed_boundary: bool = False, enable_ai: bool = False):
        """
        Args:
            system_id: the System the agent is associated with.
            is_managed_boundary: True if the agent reports to a Managing System; its
                reports are then Alarms.
            enable_ai: True to co-deploy an AI Framework with a Knowledge Base of this
                System's scope (Section 5.5.3).
        """
        self.system_id = system_id
        self.observation_points: Dict[str, ObservationPoint] = {}
        self.detectors: Dict[str, List[ConditionDetection]] = {}
        self.filters: Dict[str, BaseFilter] = {}
        self.error_manifestation = ErrorManifestation(condition_to_error_map={})
        self.suppression = Suppression()
        self.correlation = Correlation()
        self.recovery = Recovery()
        self.reporting = Reporting(system_id=system_id, is_managed_boundary=is_managed_boundary)

        self.service_impacting_errors: set = set()
        # Errors that leave the System operable with reduced capacity or functionality
        self.degrading_errors: set = set()
        self.thread_history: List[FaultThread] = []
        self.performance = PerformanceCounters()
        # When each Abnormal Condition was set, to measure its Abnormal Condition Cycle
        self._condition_set_times: Dict[str, float] = {}

        # Optional AI Framework co-deployment (Section 5.5.3)
        if enable_ai:
            kb = KnowledgeBase(system_scope=system_id)
            self.kb = kb
            self.ai_framework = AIParameterizationFramework(kb)
        else:
            self.kb = None
            self.ai_framework = None

    # Observation point for fault/error manifestation
    def register_observation_point(
        self,
        op: ObservationPoint,
        detector: ConditionDetection,
        error_type: str,
        filter_obj: Optional[BaseFilter] = None,
        is_service_impact: bool = False,
        is_degrading: bool = False
    ):
        """
        Associates a condition detection function with an Observation Point, i.e.
        instantiates the Stereotypes for one Fault Thread (Section 5.2, Figure 11).

        Registering several detectors for the same Observation Point forks its Fault
        Threads (Section 5.2.1), e.g. one that leads to a Resource Alarm and one that
        leads to a Service Alarm.

        Args:
            op: the Observation Point.
            detector: the condition detection function with its guard criterion.
            error_type: the Error Type that is manifested when the detector's Abnormal
                Condition becomes permanent.
            filter_obj: the filter for the Abnormal Condition; without one the
                condition is permanent at once.
            is_service_impact: True if the Error means a Service is not delivered.
            is_degrading: True if the Error only degrades the System instead of disabling it.
        """
        self.observation_points[op.op_id] = op
        self.detectors.setdefault(op.op_id, []).append(detector)
        self.filters[detector.condition_type] = filter_obj or PassThroughFilter()
        self.error_manifestation.condition_to_error_map[detector.condition_type] = error_type
        if is_service_impact:
            self.service_impacting_errors.add(error_type)
        if is_degrading:
            self.degrading_errors.add(error_type)

    def unregister_observation_point(self, op_id: str):
        """
        Removes an Observation Point with its detectors and filters, e.g. when a
        dynamic binding to another System is taken down. Errors it caused should be
        ceased first by feeding a normal value. Unknown ids are ignored.
        """
        for detector in self.detectors.pop(op_id, []):
            self.filters.pop(detector.condition_type, None)
            self.error_manifestation.condition_to_error_map.pop(detector.condition_type, None)
            self._condition_set_times.pop(detector.condition_type, None)
        self.observation_points.pop(op_id, None)

    def retire_observation_point(
        self,
        op_id: str,
        dependee_states: Dict[str, ExternalState],
        system_state: ExternalState,
        timestamp: Optional[float] = None
    ) -> List[SystemFailure]:
        """
        Ends the observation of an Observation Point whose resource is removed. Every
        Permanent Abnormal Condition it still has set is reset at once, also if a
        filter would hold it for a reset time, and the clear Fault Threads are run, so
        that no Error of the removed resource stays behind. Then the Observation Point
        is unregistered. Unknown ids are ignored.

        Args:
            op_id: the Observation Point.
            dependee_states: External States of the Systems this System depends on.
            system_state: the External State of this System; it is updated in place.
            timestamp: when the resource was removed (defaults to now).

        Returns:
            The System Failures ceased by the clear Fault Threads.
        """
        now = time.time() if timestamp is None else timestamp
        emitted_failures: List[SystemFailure] = []
        for detector in self.detectors.get(op_id, []):
            pac = self.filters[detector.condition_type].force_reset(now)
            if pac:
                emitted_failures.extend(self._run_fault_thread(pac, None, dependee_states, system_state))
        self.unregister_observation_point(op_id)
        return emitted_failures

    def apply_ai_parameters(self):
        """
        Updates Stereotype rules dynamically from the co-deployed AI Framework:
        correlation and suppression rules, filter parameters and the order of recovery
        procedures (Section 5.5.2). Does nothing without an AI Framework.
        """
        if not self.ai_framework:
            return
        self.ai_framework.sync_parameters_to_agent(self)

    def process_observation(
        self,
        op_id: str,
        value: Any,
        dependee_states: Dict[str, ExternalState],
        system_state: ExternalState,
        timestamp: Optional[float] = None
    ) -> List[SystemFailure]:
        """
        Starts the Fault Threads caused by a new value at an Observation Point.

        Args:
            op_id: the Observation Point.
            value: the newly observed value.
            dependee_states: External States of the Systems this System depends on.
            system_state: the External State of this System; it is updated in place.
            timestamp: when the value was observed (defaults to now).

        Returns:
            The System Failures raised or ceased by the Fault Threads.

        Raises:
            KeyError: the Observation Point is not registered.
        """
        op = self.observation_points[op_id]
        op.current_value = value
        now = time.time() if timestamp is None else timestamp
        emitted_failures: List[SystemFailure] = []
        detectors = self.detectors.get(op_id, [])

        for detector in detectors:
            # 1. Condition Detection
            ac = detector.evaluate(op, now)
            # 2. Filtering
            flt = self.filters[detector.condition_type]
            if ac:
                self._record_condition_cycle(ac, flt)
                step = f"ConditionDetection({ac.condition_type}, active={ac.is_active})"
                pac = flt.process(ac)
            else:
                # No change at the Observation Point: the filter may still act on elapsed time
                step = None
                pac = flt.poll(now)
            if pac:
                emitted_failures.extend(self._run_fault_thread(pac, step, dependee_states, system_state))

        if detectors:
            any_active = any(d.fault_state == FaultState.ACTIVE for d in detectors)
            op.fault_state = FaultState.ACTIVE if any_active else FaultState.DORMANT
        return emitted_failures

    def poll(
        self,
        dependee_states: Dict[str, ExternalState],
        system_state: ExternalState,
        now: Optional[float] = None
    ) -> List[SystemFailure]:
        """
        Lets the filters act on elapsed time alone, e.g. a time filter whose duration
        has expired or a leaky bucket that has drained, and runs the resulting Fault
        Threads. Call it periodically when Observation Points are not sampled regularly.

        Args:
            dependee_states: External States of the Systems this System depends on.
            system_state: the External State of this System; it is updated in place.
            now: the current time.

        Returns:
            The System Failures raised or ceased.
        """
        now = time.time() if now is None else now
        emitted_failures: List[SystemFailure] = []
        for flt in list(self.filters.values()):
            pac = flt.poll(now)
            if pac:
                emitted_failures.extend(self._run_fault_thread(pac, None, dependee_states, system_state))
        return emitted_failures

    def _record_condition_cycle(self, ac: AbnormalCondition, flt: BaseFilter):
        """
        Counts a set Abnormal Condition and, when it is reset, records the completed
        Abnormal Condition Cycle in the Knowledge Base (its duration and whether the
        filter judged it permanent), as experience for mining filter parameters.
        """
        if ac.is_active:
            self.performance.increment("abnormal_conditions")
            self._condition_set_times[ac.condition_type] = ac.timestamp
            return
        set_time = self._condition_set_times.pop(ac.condition_type, None)
        if self.ai_framework and set_time is not None:
            self.ai_framework.record_condition_cycle(
                condition_type=ac.condition_type,
                op_id=ac.op_id,
                duration=ac.timestamp - set_time,
                became_permanent=flt.is_permanent_active
            )

    def _run_fault_thread(
        self,
        pac: AbnormalCondition,
        detection_step: Optional[str],
        dependee_states: Dict[str, ExternalState],
        system_state: ExternalState
    ) -> List[SystemFailure]:
        """
        Runs the Fault Thread of a Permanent Abnormal Condition from error
        manifestation to reporting.

        Args:
            pac: the Permanent Abnormal Condition that was set (raise thread) or reset
                (clear thread).
            detection_step: description of the condition detection step, if the thread
                was started by a new value (None if a filter acted on elapsed time).
            dependee_states: External States of the Systems this System depends on.
            system_state: the External State of this System; it is updated in place.

        Returns:
            The System Failures raised or ceased by this thread.
        """
        thread = FaultThread(
            system_id=self.system_id, op_id=pac.op_id, is_raise=pac.is_active, timestamp=pac.timestamp
        )
        if detection_step:
            thread.steps_executed.append(detection_step)
        thread.steps_executed.append(f"Filter(PermanentAbnormalCondition, active={pac.is_active})")
        if pac.is_active:
            self.performance.increment("permanent_abnormal_conditions")

        # 3. Error Manifestation
        error = self.error_manifestation.manifest(pac)
        if not error:
            return []
        thread.resulting_error = error
        thread.steps_executed.append(f"ErrorManifestation({error.error_type}, {error.state.value})")
        self.performance.increment("fault_threads")

        emitted: List[SystemFailure] = []
        if error.state == ErrorPrevalence.PREVALENT:
            self.performance.increment("errors_raised")
            # 4a. Suppression (Dynamic Bindings & Rules)
            if self.suppression.should_suppress(error, self.error_manifestation.active_errors):
                self.suppression.hold(error)
                thread.suppressed = True
                thread.steps_executed.append("Suppression(SUPPRESSED)")
                self.performance.increment("errors_suppressed")
            else:
                # 4b. Correlation
                self._correlate(thread, dependee_states, emitted)
                if self.correlation.is_replaced(error):
                    thread.steps_executed.append("Correlation(ReplacedByRootCause)")
                else:
                    # 5. Recovery, 6. Reporting
                    self._escalate(thread, error, emitted)
        else:
            self.performance.increment("errors_ceased")
            if self.suppression.release(error):
                thread.suppressed = True
            self._correlate(thread, dependee_states, emitted)
            self._report(thread, error, emitted)
            # Inverse suppression rules: Errors held back by the ceased Error are let through
            released = self.suppression.release_unsuppressed(self.error_manifestation.active_errors)
            if released:
                thread.steps_executed.append(
                    f"Suppression(RELEASED={sorted(e.error_type for e in released)})"
                )
                self._correlate(thread, dependee_states, emitted)
                for released_error in released:
                    if not self.correlation.is_replaced(released_error):
                        self._escalate(thread, released_error, emitted)

        # Update System External State (Section 5.7.4)
        self._update_system_state(system_state)
        self._complete_thread(thread, dependee_states)
        return emitted

    def _correlate(
        self,
        thread: FaultThread,
        dependee_states: Dict[str, ExternalState],
        emitted: List[SystemFailure]
    ):
        """
        Step 4b: generates and ceases Root Cause Errors according to the correlation rules.

        A generated Root Cause Error replaces the Errors of its pattern: their reports
        are ceased and the Root Cause Error continues with recovery and reporting. When
        the pattern is gone, the Root Cause Error ceases and the Errors that are still
        prevalent stand for themselves again.

        Args:
            thread: the Fault Thread being executed; its steps are extended.
            dependee_states: External States of the Dependees, for rules that need them.
            emitted: the System Failures raised or ceased so far; extended in place.
        """
        active_errors = self.error_manifestation.active_errors
        # Suppressed Errors do not pass the suppression gate, so they are not correlated
        visible = {k: e for k, e in active_errors.items() if k not in self.suppression.held}
        generated, ceased = self.correlation.evaluate(visible, dependee_states)

        for root in ceased:
            active_errors.pop(error_key(root), None)
            thread.steps_executed.append(f"Correlation(Ceased={root.error_type})")
            self._report(thread, root, emitted)
            # Errors the Root Cause Error replaced and that are still prevalent stand for themselves again
            for error in list(visible.values()):
                if (
                    self.correlation.replaces(root, error)
                    and error.state == ErrorPrevalence.PREVALENT
                    and not self.correlation.is_replaced(error)
                ):
                    error.is_root_cause = True
                    self._escalate(thread, error, emitted)

        for root in generated:
            # The generated Error is manifested on behalf of the error manifestation function
            active_errors[error_key(root)] = root
            thread.steps_executed.append(f"Correlation(Generated={root.error_type})")
            self.performance.increment("root_causes_generated")
            for error in visible.values():
                if self.correlation.replaces(root, error) and error.state == ErrorPrevalence.PREVALENT:
                    error.is_root_cause = False
                    withdrawn = self.reporting.withdraw(error, thread.timestamp)
                    if withdrawn:
                        self.performance.increment("failures_ceased")
                        emitted.append(withdrawn)
            self._escalate(thread, root, emitted)

    def _escalate(self, thread: FaultThread, error: Error, emitted: List[SystemFailure]):
        """
        Steps 5 and 6: tries to recover from a prevalent Root Cause Error and reports
        it if the recovery fails.

        Args:
            thread: the Fault Thread being executed; its steps and outcome are updated.
            error: the Root Cause Error.
            emitted: the System Failures raised or ceased so far; extended in place.
        """
        # 5. Recovery
        recovered, assistance_info = self.recovery.attempt_recovery(error)
        thread.recovery_actions.extend(self.recovery.last_attempted)
        if self.recovery.last_attempted:
            thread.recovery_action_used = self.recovery.last_attempted[-1]
        if recovered:
            thread.recovered = True
            thread.steps_executed.append("Recovery(SUCCEEDED)")
            self.performance.increment("recoveries_succeeded")
            # Self-healed: the Error is no longer prevalent
            error.state = ErrorPrevalence.NOT_PREVALENT
            return
        thread.steps_executed.append("Recovery(FAILED_OR_UNAVAILABLE)")
        if self.recovery.last_attempted:
            self.performance.increment("recoveries_failed")

        # 6. Reporting (Escalate SystemFailure / Alarm to higher-level System)
        self._report(thread, error, emitted, assistance_info)

    def _report(
        self,
        thread: FaultThread,
        error: Error,
        emitted: List[SystemFailure],
        assistance_info: Optional[Dict[str, Any]] = None
    ):
        """
        Step 6: raises the System Failure of a prevalent Error or ceases the one of an
        Error that is no longer prevalent, and adds it to `emitted` if anything changed.
        """
        is_svc = error.error_type in self.service_impacting_errors
        failure = self.reporting.report(
            error,
            is_service_impact=is_svc,
            assistance_info=assistance_info,
            timestamp=thread.timestamp,
            is_degraded=error.error_type in self.degrading_errors,
            related_entities=error.metadata.get("correlated_entities")
        )
        if failure is None:
            return
        thread.resulting_failure = failure
        thread.steps_executed.append(
            f"Reporting({failure.failure_type}, class={failure.report_class.value}, state={failure.alarm_state.value})"
        )
        self.performance.increment(
            "failures_raised" if failure.alarm_state == AlarmState.RAISED else "failures_ceased"
        )
        emitted.append(failure)

    def _complete_thread(self, thread: FaultThread, dependee_states: Dict[str, ExternalState]):
        """Stores the finished Fault Thread and lets the AI Framework learn from it."""
        self.thread_history.append(thread)
        # Feed experience back into AI Knowledge Base (Section 5.5.6)
        if self.ai_framework:
            self.ai_framework.observe_fault_thread(
                thread, dependee_states, self.error_manifestation.active_errors, self
            )

    def _update_system_state(self, system_state: ExternalState):
        """
        Synchronizes Fault Handling with ITU-T X.731 External State (Section 5.7.4):

        * a prevalent Error that is not merely degrading disables the System; the
          availability status is `dependent` if the cause is a disabled Dependee
          ('Lower layer Service Fault'), else `failed`;
        * only degrading Errors: the System stays enabled with status `degraded`;
        * no prevalent Error: enabled with an empty availability status.
        """
        prevalent = [
            e for e in self.error_manifestation.active_errors.values()
            if e.state == ErrorPrevalence.PREVALENT
        ]
        disabling = [e for e in prevalent if e.error_type not in self.degrading_errors]

        system_state.availability_status.clear()
        if disabling:
            system_state.operational_state = OperationalState.DISABLED
            if any(e.error_type == LOWER_LAYER_SERVICE_FAULT for e in disabling):
                system_state.availability_status.add(AvailabilityStatus.DEPENDENT)
            else:
                system_state.availability_status.add(AvailabilityStatus.FAILED)
        else:
            system_state.operational_state = OperationalState.ENABLED
            if prevalent:
                system_state.availability_status.add(AvailabilityStatus.DEGRADED)


class SystemNode:
    """
    Section 5.3: Recursive System-of-Systems node.
    Contains sub-systems, Dependee bindings, External State, and an associated FH Agent.

    Attributes:
        system_id: identity of the System.
        external_state: the External State other Systems observe.
        fh_agent: the Fault Handling Agent of the System.
        dependees: the Systems this System depends on, by id.
        dependers: the Systems that depend on this System.
        sub_systems: the Systems contained in this System, by id.
        superior: the System that contains this System, or None.
        redundant_dependees: True if the Dependees are alternatives of each other.
        information_model: the single Information Model of the System; it issues the
            State, Failure and Alarm Notifications.
        log_service: logs of the Information Model (Appendix D.I).
        trace: recorder of state variables and events (Appendix D.III); off by default.
    """
    DEPENDEE_GROUP_OP = "ext_state_dependees"
    SYSTEM_CLASS = "System"
    RESOURCE_CLASS = "Resource"

    def __init__(
        self,
        system_id: str,
        is_managed_boundary: bool = False,
        enable_ai: bool = False,
        redundant_dependees: bool = False,
        information_model: Optional[InformationModel] = None,
        degraded_filter: Optional[BaseFilter] = None
    ):
        """
        Args:
            system_id: identity of the System.
            is_managed_boundary: True if the System reports to a Managing System; its
                reports are Alarms and its Information Model is a MIM.
            enable_ai: True to co-deploy an AI Framework with the FH Agent.
            redundant_dependees: True if the Dependees are alternatives of each other
                (Appendix B, 'SCTP Association' over several 'SCTP Path'): the System
                is disabled only when all of them are disabled, and enabled/degraded
                while some of them are.
            information_model: the Information Model to use, e.g. a `ServiceModel`;
                by default a MIM for a managed System and a plain Information Model otherwise.
            degraded_filter: for redundant Dependees, the filter of the condition "some
                Dependees are disabled". A short time filter keeps the System from
                reporting "degraded" during a cascade in which all Dependees fail one
                after the other.
        """
        self.system_id = system_id
        self.external_state = ExternalState()
        self.fh_agent = FaultHandlingAgent(system_id, is_managed_boundary, enable_ai)
        self.dependees: Dict[str, "SystemNode"] = {}
        self.dependers: List["SystemNode"] = []
        self.sub_systems: Dict[str, "SystemNode"] = {}
        self.superior: Optional["SystemNode"] = None
        self.redundant_dependees = redundant_dependees
        self._degraded_filter = degraded_filter
        # (sub-system id, failure type) -> Observation Point of this node
        self._inferior_failure_ops: Dict[Tuple[str, str], str] = {}

        if information_model is None:
            model_class = ManagementInformationModel if is_managed_boundary else InformationModel
            information_model = model_class(system_id)
        self.information_model = information_model
        self._system_mo = self.information_model.add_managed_object(
            self.SYSTEM_CLASS, system_id, self.external_state.to_dict()
        )
        self.log_service = LogService(self.information_model)
        self.trace = TraceRecorder()

    @staticmethod
    def dependee_op_id(dependee_id: str) -> str:
        """Returns the id of the Observation Point that observes the External State of a Dependee."""
        return f"ext_state_{dependee_id}"

    # --- Dependencies (dynamic bindings, Section 6.1.5) ---
    def add_dependee(self, dependee: "SystemNode"):
        """
        Establishes a dynamic dependency binding (Section 6.1.5): this System (the
        Depender) depends on `dependee`.

        The Dependee's External State becomes an external Observation Point. While the
        Dependee is disabled, the Depender manifests 'Lower layer Service Fault',
        becomes disabled/dependent itself and suppresses its native Errors (Appendix B).
        """
        self.dependees[dependee.system_id] = dependee
        if self not in dependee.dependers:
            dependee.dependers.append(self)
        dependee_mo = self.information_model.add_managed_object(
            self.SYSTEM_CLASS, dependee.system_id,
            {"operational_state": dependee.external_state.operational_state.value}
        )
        self.information_model.relate(self._system_mo.dn, "DEPENDS_ON", dependee_mo.dn)

        if self.redundant_dependees:
            self._register_dependee_group()
            return

        # Automatically register Dependee's External State as an external Observation Point
        op_id = self.dependee_op_id(dependee.system_id)
        op = ObservationPoint(
            op_id=op_id,
            resource_id=self.system_id,
            metric_name="dependee_operational_state",
            current_value=dependee.external_state.operational_state,
            is_external=True
        )
        detector = ConditionDetection(
            op_id=op_id,
            condition_type=f"DependeeDisabled_{dependee.system_id}",
            guard_fn=lambda val: val == OperationalState.DISABLED
        )
        self.fh_agent.register_observation_point(
            op=op,
            detector=detector,
            error_type=LOWER_LAYER_SERVICE_FAULT
        )

    def remove_dependee(self, dependee_id: str, timestamp: Optional[float] = None) -> List[SystemFailure]:
        """
        Takes down the dependency binding to a Dependee, e.g. after a redundancy
        switch. A Fault the Dependee caused in this System is cleared.

        Args:
            dependee_id: the Dependee to unbind.
            timestamp: when the binding was taken down.

        Returns:
            The System Failures raised or ceased as a consequence.

        Raises:
            KeyError: the System does not depend on `dependee_id`.
        """
        dependee = self.dependees.pop(dependee_id)
        if self in dependee.dependers:
            dependee.dependers.remove(self)
        if self.redundant_dependees:
            return self.inject_telemetry(self.DEPENDEE_GROUP_OP, self._dependee_group_value(), timestamp)
        op_id = self.dependee_op_id(dependee_id)
        failures = self.inject_telemetry(op_id, OperationalState.ENABLED, timestamp)
        self.fh_agent.unregister_observation_point(op_id)
        return failures

    def _register_dependee_group(self):
        """
        Observes redundant Dependees together through one Observation Point whose
        value is (number of disabled Dependees, number of Dependees). Two detectors
        fork from it: all disabled -> 'Lower layer Service Fault'; some disabled ->
        'Lower layer Service Degraded'.
        """
        op_id = self.DEPENDEE_GROUP_OP
        if op_id in self.fh_agent.observation_points:
            self.fh_agent.observation_points[op_id].current_value = self._dependee_group_value()
            return
        op = ObservationPoint(
            op_id=op_id,
            resource_id=self.system_id,
            metric_name="dependee_operational_states",
            current_value=self._dependee_group_value(),
            is_external=True
        )
        self.fh_agent.register_observation_point(
            op=op,
            detector=ConditionDetection(op_id, "AllDependeesDisabled", lambda v: 0 < v[1] == v[0]),
            error_type=LOWER_LAYER_SERVICE_FAULT
        )
        self.fh_agent.register_observation_point(
            op=op,
            detector=ConditionDetection(op_id, "SomeDependeesDisabled", lambda v: 0 < v[0] < v[1]),
            error_type=LOWER_LAYER_SERVICE_DEGRADED,
            filter_obj=self._degraded_filter,
            is_degrading=True
        )

    def _dependee_group_value(self) -> Tuple[int, int]:
        """Returns (number of disabled Dependees, number of Dependees)."""
        disabled = sum(
            1 for d in self.dependees.values()
            if d.external_state.operational_state == OperationalState.DISABLED
        )
        return disabled, len(self.dependees)

    # --- System hierarchy (Section 5.3) ---
    def add_subsystem(self, sub: "SystemNode"):
        """Places a System below this one in the System hierarchy; this System becomes its superior."""
        self.sub_systems[sub.system_id] = sub
        sub.superior = self

    def observe_subsystem_failure(
        self,
        sub_system_id: str,
        failure_type: str,
        error_type: str,
        filter_obj: Optional[BaseFilter] = None,
        is_service_impact: bool = False,
        is_degrading: bool = False
    ) -> str:
        """
        Makes a System Failure of a sub-System an Observation Point of this System, so
        that the Fault Thread continues here as a "super Fault Thread" (Section 5.3,
        Figures 15 and 16). This System can then recover the sub-System with its own
        recovery procedures (Section 5.9.1), or report the Failure further.

        Args:
            sub_system_id: the observed sub-System.
            failure_type: the type of System Failure to observe.
            error_type: the Error Type this System manifests while the Failure is raised.
            filter_obj: an optional filter for the observed Failure.
            is_service_impact: True if the Error means a Service is not delivered.
            is_degrading: True if the Error only degrades this System.

        Returns:
            The id of the new Observation Point.

        Raises:
            KeyError: `sub_system_id` is not a sub-System of this System.
        """
        if sub_system_id not in self.sub_systems:
            raise KeyError(f"{sub_system_id} is not a sub-System of {self.system_id}")
        op_id = f"failure_{sub_system_id}_{failure_type}"
        op = ObservationPoint(
            op_id=op_id,
            resource_id=sub_system_id,
            metric_name="system_failure_state",
            current_value=AlarmState.CEASED.value,
            is_external=True
        )
        detector = ConditionDetection(
            op_id=op_id,
            condition_type=f"InferiorFailure_{sub_system_id}_{failure_type}",
            guard_fn=lambda val: val == AlarmState.RAISED.value
        )
        self.fh_agent.register_observation_point(
            op=op,
            detector=detector,
            error_type=error_type,
            filter_obj=filter_obj,
            is_service_impact=is_service_impact,
            is_degrading=is_degrading
        )
        self._inferior_failure_ops[(sub_system_id, failure_type)] = op_id
        return op_id

    def stop_observing_subsystem_failure(
        self,
        sub_system_id: str,
        failure_type: str,
        timestamp: Optional[float] = None
    ) -> List[SystemFailure]:
        """
        Ends the observation started with `observe_subsystem_failure`, e.g. because the
        observed resource is deleted. An Error the observed Failure caused in this
        System is ceased at once, also if a filter has a reset time.

        Args:
            sub_system_id: the observed sub-System.
            failure_type: the observed type of System Failure.
            timestamp: when the observation ended.

        Returns:
            The System Failures ceased as a consequence.

        Raises:
            KeyError: this type of Failure of the sub-System is not observed.
        """
        op_id = self._inferior_failure_ops.pop((sub_system_id, failure_type))
        before = self._snapshot()
        raw_failures = self.fh_agent.retire_observation_point(
            op_id, self._dependee_states(), self.external_state, timestamp
        )
        return self._propagate(raw_failures, before, timestamp)

    def remove_subsystem(self, sub_system_id: str, timestamp: Optional[float] = None) -> List[SystemFailure]:
        """
        Takes a sub-System out of the System hierarchy, e.g. because it is deleted. The
        observation of its System Failures ends and the Errors they caused in this
        System are ceased.

        Args:
            sub_system_id: the sub-System to remove.
            timestamp: when the sub-System was removed.

        Returns:
            The System Failures ceased as a consequence.

        Raises:
            KeyError: `sub_system_id` is not a sub-System of this System.
        """
        sub = self.sub_systems.pop(sub_system_id)
        sub.superior = None
        failures: List[SystemFailure] = []
        for observed_id, failure_type in list(self._inferior_failure_ops):
            if observed_id == sub_system_id:
                failures.extend(self.stop_observing_subsystem_failure(observed_id, failure_type, timestamp))
        return failures

    # --- Service outages (Section 5.6) ---
    def signal_sla_violation(
        self,
        dependee_id: str,
        violated: bool = True,
        timestamp: Optional[float] = None
    ) -> List[SystemFailure]:
        """
        Section 5.6: as consumer, tells the producer `dependee_id` that the Service it
        delivers does not perform as agreed (or does again). The producer treats the
        SLA violation as an Observation Point: it manifests the Error 'SLAViolation',
        which degrades it and starts a Fault Thread for recovery within the producer.

        Args:
            dependee_id: the producer System; it must be a Dependee of this System.
            violated: True when the SLA is violated, False when the Service is back to normal.
            timestamp: when the violation was observed.

        Returns:
            The System Failures raised or ceased as a consequence.

        Raises:
            KeyError: the System does not depend on `dependee_id`.
        """
        producer = self.dependees[dependee_id]
        op_id = f"sla_violation_{self.system_id}"
        if op_id not in producer.fh_agent.observation_points:
            producer.fh_agent.register_observation_point(
                op=ObservationPoint(op_id, producer.system_id, "sla_violation", current_value=False, is_external=True),
                detector=ConditionDetection(op_id, f"SLAViolation_{self.system_id}", lambda val: val is True),
                error_type="SLAViolation",
                is_degrading=True
            )
        return producer.inject_telemetry(op_id, violated, timestamp)

    # --- Observation and time ---
    def inject_telemetry(self, op_id: str, value: Any, timestamp: Optional[float] = None) -> List[SystemFailure]:
        """
        Feeds a new value of an Observation Point to the FH Agent.

        Args:
            op_id: the Observation Point.
            value: the newly observed value.
            timestamp: when the value was observed (defaults to now).

        Returns:
            Every System Failure raised or ceased as a consequence: by this System, by
            the Systems that depend on it and by its superior Systems.

        Raises:
            KeyError: the Observation Point is not registered.
        """
        if self.redundant_dependees and op_id in {self.dependee_op_id(d) for d in self.dependees}:
            # Redundant Dependees are judged together
            op_id, value = self.DEPENDEE_GROUP_OP, self._dependee_group_value()

        before = self._snapshot()
        raw_failures = self.fh_agent.process_observation(
            op_id, value, self._dependee_states(), self.external_state, timestamp
        )
        return self._propagate(raw_failures, before, timestamp)

    def poll(self, now: Optional[float] = None) -> List[SystemFailure]:
        """
        Lets the time-based filters of this System act when no new observation arrives
        (see `FaultHandlingAgent.poll`).

        Returns:
            Every System Failure raised or ceased as a consequence.
        """
        before = self._snapshot()
        raw_failures = self.fh_agent.poll(self._dependee_states(), self.external_state, now)
        return self._propagate(raw_failures, before, now)

    def exposed_state(self) -> Dict[str, Any]:
        """
        Returns the Exposed State of the System (Section 5.7.2): its External State,
        its Managed Objects, its raised Failures and, by inclusion, the Exposed State
        of its sub-Systems. This is the solicited access of Appendix A, Req_3 and Req_5.
        """
        return {
            "system_id": self.system_id,
            "external_state": self.external_state.to_dict(),
            "managed_objects": self.information_model.exposed_state(),
            "active_failures": [
                failure.to_dict() for failure in self.fh_agent.reporting.active_failures.values()
                if self._is_exposed(failure)
            ],
            "sub_systems": {sub_id: sub.exposed_state() for sub_id, sub in self.sub_systems.items()}
        }

    def _dependee_states(self) -> Dict[str, ExternalState]:
        """Returns the External States of the Dependees by id."""
        return {k: v.external_state for k, v in self.dependees.items()}

    def _snapshot(self) -> Tuple[OperationalState, frozenset, int]:
        """Returns the External State and the number of Fault Threads before an observation is processed."""
        return (
            self.external_state.operational_state,
            frozenset(self.external_state.availability_status),
            len(self.fh_agent.thread_history)
        )

    @staticmethod
    def _is_exposed(failure: SystemFailure) -> bool:
        """
        A Failure derived from the Dependees' state is a secondary fault; it is only
        exposed if this System treats it as a failure of its own Service.
        """
        return failure.error_type not in DEPENDENCY_ERROR_TYPES or failure.is_service_failure

    def _propagate(
        self,
        raw_failures: List[SystemFailure],
        before: Tuple[OperationalState, frozenset, int],
        timestamp: Optional[float]
    ) -> List[SystemFailure]:
        """
        Makes the outcome of the FH Agent visible to the environment:

        1. issues a Failure/Alarm Notification for every exposed System Failure;
        2. issues a State Notification if the External State changed, and lets the
           Dependers observe the new operational state (Section 5.8.1);
        3. lets the superior System observe the System Failures it subscribed to
           (Section 5.3).

        Args:
            raw_failures: the System Failures raised or ceased by the FH Agent.
            before: the snapshot taken before the observation was processed.
            timestamp: time of the observation.

        Returns:
            The exposed System Failures of this System followed by those of the
            Dependers and superior Systems.
        """
        prev_op_state, prev_status, prev_thread_count = before
        own_failures = [f for f in raw_failures if self._is_exposed(f)]
        failures = list(own_failures)
        event_time = time.time() if timestamp is None else timestamp

        self._trace_fault_threads(prev_thread_count)
        for failure in own_failures:
            self._notify_failure(failure)

        state_changed = (
            self.external_state.operational_state != prev_op_state
            or self.external_state.availability_status != prev_status
        )
        if state_changed:
            self._notify_state_change(prev_op_state, event_time)

        # Propagate External State changes to all Dependers (Section 5.8.1)
        if self.external_state.operational_state != prev_op_state:
            for depender in list(self.dependers):
                depender.information_model.add_managed_object(
                    self.SYSTEM_CLASS, self.system_id,
                    {"operational_state": self.external_state.operational_state.value}
                )
                failures.extend(depender.inject_telemetry(
                    self.dependee_op_id(self.system_id), self.external_state.operational_state, timestamp
                ))

        # System Failures are Faults for the superior System that observes them (Section 5.3)
        if self.superior is not None:
            for failure in own_failures:
                op_id = self.superior._inferior_failure_ops.get((self.system_id, failure.failure_type))
                if op_id is not None:
                    failures.extend(self.superior.inject_telemetry(op_id, failure.alarm_state.value, timestamp))

        return failures

    def _notify_failure(self, failure: SystemFailure):
        """
        Issues the Failure Notification (an Alarm Notification towards a Managing
        System) of a raised or ceased System Failure. The Notification refers to the
        Managed Object of the failed entity, which is created if it is not yet in the
        Information Model ("an MO for every Alarm").
        """
        is_raise = failure.alarm_state != AlarmState.CEASED
        if failure.failed_entity == self.system_id:
            mo = self._system_mo
        else:
            mo = (
                self.information_model.find(failure.failed_entity)
                or self.information_model.add_managed_object(self.RESOURCE_CLASS, failure.failed_entity)
            )
        raised_types = [t for t in mo.attributes.get("active_failures", []) if t != failure.failure_type]
        if is_raise:
            raised_types.append(failure.failure_type)
        mo.attributes["active_failures"] = raised_types

        notification_class = AlarmNotification if failure.is_alarm else FailureNotification
        event_time = failure.raise_time if is_raise else (failure.cease_time or time.time())
        self.information_model.publish(notification_class(
            source_system=self.system_id,
            managed_object=mo.dn,
            event_time=event_time,
            is_raise=is_raise,
            failure=failure.to_dict()
        ))
        self.trace.record_event(
            "system_failure", event_time,
            failure_type=failure.failure_type, failed_entity=failure.failed_entity,
            alarm_state=failure.alarm_state.value
        )

    def _notify_state_change(self, prev_op_state: OperationalState, event_time: float):
        """Updates the System's Managed Object and issues a State Notification for a changed External State."""
        state = self.external_state.to_dict()
        self._system_mo.attributes.update(state)
        self.information_model.publish(StateNotification(
            source_system=self.system_id,
            managed_object=self._system_mo.dn,
            event_time=event_time,
            operational_state=state["operational_state"],
            availability_status=state["availability_status"],
            previous_operational_state=prev_op_state.value
        ))
        self.trace.record_state("external_state.operational_state", state["operational_state"], event_time)
        self.trace.record_state(
            "external_state.availability_status", tuple(state["availability_status"]), event_time
        )

    def _trace_fault_threads(self, prev_thread_count: int):
        """Records the Fault Threads executed since the snapshot as trace events."""
        if not self.trace.enabled:
            return
        for thread in self.fh_agent.thread_history[prev_thread_count:]:
            self.trace.record_event(
                "fault_thread", thread.timestamp,
                op_id=thread.op_id, is_raise=thread.is_raise, steps=list(thread.steps_executed)
            )
