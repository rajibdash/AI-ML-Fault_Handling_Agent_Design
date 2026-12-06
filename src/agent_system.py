#!/usr/bin/env python3

"""
Author: Rajib Dash
Agent System for Fault Handling.

Coordinates the deployment and operation of Fault Handling Agents,
integrating the AI Framework for ontology management, knowledge base mining,
and root cause analysis.
"""

from typing import Any, Dict, List, Optional

# Need some fixes for .models issue

from models import (
    AvailabilityStatus, Error, ErrorPrevalence, ExternalState,
    FaultThread, ObservationPoint, OperationalState, SystemFailure
)
from stereotypes import (
    BaseFilter, ConditionDetection, Correlation, ErrorManifestation,
    PassThroughFilter, Recovery, Reporting, Suppression
)
from ai_framework import AIParameterizationFramework, KnowledgeBase

class FaultHandlingAgent:
    """
    Section 5: Logical Fault Handling Agent composed of the 7 Functional Stereotypes.
    Executes Fault Threads and interacts with State Handling & AI Framework.
    """
    def __init__(self, system_id: str, is_managed_boundary: bool = False, enable_ai: bool = False):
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
        self.thread_history: List[FaultThread] = []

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
        is_service_impact: bool = False
    ):
        self.observation_points[op.op_id] = op
        self.detectors.setdefault(op.op_id, []).append(detector)
        self.filters[detector.condition_type] = filter_obj or PassThroughFilter()
        self.error_manifestation.condition_to_error_map[detector.condition_type] = error_type
        if is_service_impact:
            self.service_impacting_errors.add(error_type)

    def apply_ai_parameters(self):
        """Updates Stereotype rules dynamically from the co-deployed AI Framework."""
        if not self.ai_framework:
            return
        for rule in self.ai_framework.mine_topology_correlation_rules():
            self.correlation.add_rule(**rule)

    def process_observation(
        self,
        op_id: str,
        value: Any,
        dependee_states: Dict[str, ExternalState],
        system_state: ExternalState
    ) -> List[SystemFailure]:
        op = self.observation_points[op_id]
        op.current_value = value
        emitted_failures: List[SystemFailure] = []

        for detector in self.detectors.get(op_id, []):
            # 1. Condition Detection
            ac = detector.evaluate(op)
            if not ac:
                continue

            thread = FaultThread(system_id=self.system_id, op_id=op_id, is_raise=ac.is_active)
            thread.steps_executed.append(f"ConditionDetection({ac.condition_type}, active={ac.is_active})")

            # 2. Filtering
            flt = self.filters[ac.condition_type]
            pac = flt.process(ac)
            if not pac:
                continue
            thread.steps_executed.append("Filter(PermanentAbnormalCondition)")

            # 3. Error Manifestation
            error = self.error_manifestation.manifest(pac)
            if not error:
                continue
            thread.resulting_error = error
            thread.steps_executed.append(f"ErrorManifestation({error.error_type}, {error.state.value})")

            # Update System External State (Section 5.7.4)
            self._update_system_state(error, system_state, dependee_states)

            # 4. Suppression (Dynamic Bindings & Rules)
            if self.suppression.should_suppress(error, self.error_manifestation.active_errors, dependee_states):
                thread.suppressed = True
                thread.steps_executed.append("Suppression(SUPPRESSED)")
                self.thread_history.append(thread)
                continue

            # 5. Correlation
            correlated_error = self.correlation.evaluate(self.error_manifestation.active_errors)
            target_error = correlated_error if correlated_error else error
            if correlated_error:
                thread.steps_executed.append(f"Correlation(Generated={correlated_error.error_type})")

            # 6. Recovery
            recovered, assistance_info = self.recovery.attempt_recovery(target_error)
            if recovered and target_error.state == ErrorPrevalence.PREVALENT:
                thread.recovered = True
                thread.steps_executed.append("Recovery(SUCCEEDED)")
                # Self-healed: clear internal error and reset state
                target_error.state = ErrorPrevalence.NOT_PREVALENT
                self._update_system_state(target_error, system_state, dependee_states)
                self.thread_history.append(thread)
                continue
            elif target_error.state == ErrorPrevalence.PREVALENT:
                thread.steps_executed.append("Recovery(FAILED_OR_UNAVAILABLE)")

            # 7. Reporting (Escalate SystemFailure / Alarm to higher-level System)
            is_svc = target_error.error_type in self.service_impacting_errors
            failure = self.reporting.report(target_error, is_service_impact=is_svc, assistance_info=assistance_info)
            thread.resulting_failure = failure
            thread.steps_executed.append(f"Reporting({failure.failure_type}, alarm={failure.is_alarm}, state={failure.alarm_state.value})")
            
            # Feed experience back into AI Knowledge Base (Section 5.5.6)
            if self.kb:
                self.kb.insert_fact("FaultEpisode", {
                    "error_type": target_error.error_type,
                    "entity": target_error.failed_entity,
                    "recovered": thread.recovered,
                    "suppressed": thread.suppressed
                })

            emitted_failures.append(failure)
            self.thread_history.append(thread)

        return emitted_failures

    def _update_system_state(self, error: Error, system_state: ExternalState, dependee_states: Dict[str, ExternalState]):
        """Synchronizes Fault Handling with ITU-T X.731 External State."""
        has_prevalent = any(e.state == ErrorPrevalence.PREVALENT for e in self.error_manifestation.active_errors.values())
        any_dependee_disabled = any(s.operational_state == OperationalState.DISABLED for s in dependee_states.values())

        if has_prevalent:
            system_state.operational_state = OperationalState.DISABLED
            system_state.availability_status.clear()
            if any_dependee_disabled:
                system_state.availability_status.add(AvailabilityStatus.DEPENDENT)
            else:
                system_state.availability_status.add(AvailabilityStatus.FAILED)
        else:
            system_state.operational_state = OperationalState.ENABLED
            system_state.availability_status.clear()


class SystemNode:
    """
    Section 5.3: Recursive System-of-Systems node.
    Contains sub-systems, Dependee bindings, External State, and an associated FH Agent.
    """
    def __init__(self, system_id: str, is_managed_boundary: bool = False, enable_ai: bool = False):
        self.system_id = system_id
        self.external_state = ExternalState()
        self.fh_agent = FaultHandlingAgent(system_id, is_managed_boundary, enable_ai)
        self.dependees: Dict[str, "SystemNode"] = {}
        self.dependers: List["SystemNode"] = []
        self.sub_systems: Dict[str, "SystemNode"] = {}

    def add_dependee(self, dependee: "SystemNode"):
        """Establishes a dynamic dependency binding (Section 6.1.5)."""
        self.dependees[dependee.system_id] = dependee
        dependee.dependers.append(self)

        # Automatically register Dependee's External State as an external Observation Point
        op_id = f"ext_state_{dependee.system_id}"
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
            error_type="LowerLayerServiceFault"
        )

    def add_subsystem(self, sub: "SystemNode"):
        self.sub_systems[sub.system_id] = sub

    def inject_telemetry(self, op_id: str, value: Any) -> List[SystemFailure]:
        dependee_states = {k: v.external_state for k, v in self.dependees.items()}
        prev_op_state = self.external_state.operational_state

        raw_failures = self.fh_agent.process_observation(op_id, value, dependee_states, self.external_state)

        # Only emit LowerLayerServiceFault if this node treats it as a service failure
        failures = [
            f for f in raw_failures
            if f.failure_type != "LowerLayerServiceFault" or f.is_service_failure
        ]

        # Propagate External State changes to all Dependers (Section 5.8.1)
        if self.external_state.operational_state != prev_op_state:
            for depender in self.dependers:
                ext_op_id = f"ext_state_{self.system_id}"
                failures.extend(depender.inject_telemetry(ext_op_id, self.external_state.operational_state))

        return failures

