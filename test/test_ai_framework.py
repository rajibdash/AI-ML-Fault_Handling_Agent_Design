#!/usr/bin/env python3

"""
Author: Rajib Dash
Tests for the AI Framework (Section 5.5): Knowledge Base and ontology, the knowledge
base handler, the data mining functions, and the closed learning loop between an FH
Agent and its AI Framework:

    FH Agent --experience--> Knowledge Base --data mining--> rules/parameters --> FH Agent

The loop is always closed explicitly with `apply_ai_parameters()`, so the tests first
show what was learned and then what the agent does differently afterwards.
"""

from typing import Any, Tuple

import numpy as np
import pytest

from fault_handling_agent import (
    AIParameterizationFramework, ConditionDetection, DataMiningFunction, GuardThresholdMiner,
    KnowledgeBase, KnowledgeBaseHandler, ObservationPoint, Ontology, SystemNode, TimeFilter
)
from fault_handling_agent.models import LOWER_LAYER_SERVICE_FAULT


def watch(node: SystemNode, op_id: str, guard, error_type: str, initial: Any = 0, resource_id=None, **options) -> None:
    """
    Registers an Observation Point `op_id` on `node`. `guard(value)` is the guard
    criterion: when it returns True the Error `error_type` is manifested on
    `resource_id` (default: the System itself).
    """
    node.fh_agent.register_observation_point(
        ObservationPoint(op_id, resource_id or node.system_id, op_id, current_value=initial),
        ConditionDetection(op_id, f"{op_id}:{error_type}", guard),
        error_type,
        **options
    )


def knowledge(node: SystemNode) -> Tuple[KnowledgeBase, AIParameterizationFramework]:
    """Returns the Knowledge Base and the AI Framework of a System that was created with `enable_ai=True`."""
    kb, ai = node.fh_agent.kb, node.fh_agent.ai_framework
    assert kb is not None and ai is not None, "the System has no AI Framework"
    return kb, ai


def experiences(node: SystemNode) -> list:
    """Returns the Fault Thread experiences the AI Framework stored in the Knowledge Base."""
    return [f for f in knowledge(node)[0].facts if f["fact_type"] == "FaultThreadExperience"]


# --- Knowledge Base and ontology (5.5.1.1, 5.5.4) ---

def test_new_kinds_of_facts_and_relations_lift_the_ontology():
    """
    A fact of an unknown class, with unknown attributes, or a relation of an unknown
    kind extends the ontology (ontology lifting, B U A). Facts carry the scope of the
    Knowledge Base, and a known relation is not stored twice.
    """
    kb = KnowledgeBase("EMS")
    assert "Telemetry" not in kb.ontology.classes

    record = kb.insert_fact("Telemetry", {"cpu_temp": 40.0})
    kb.insert_fact("Alarm", {"severity": "major"})
    kb.add_relation("NE1", "PEERS_WITH", "NE2")
    kb.add_relation("NE1", "PEERS_WITH", "NE2")

    assert "Telemetry" in kb.ontology.classes
    assert kb.ontology.attributes["Telemetry"] == {"cpu_temp"}
    assert "PEERS_WITH" in kb.ontology.relations
    assert (record["fact_type"], record["scope"], record["cpu_temp"]) == ("Telemetry", "EMS", 40.0)
    assert kb.topology_edges == [("NE1", "PEERS_WITH", "NE2")]
    assert len(kb.get_dataframe("Telemetry")) == 1
    assert len(kb.get_dataframe()) == 2


def test_lifted_ontology_includes_the_ontology_it_was_lifted_from():
    """A higher knowledge level includes the lower one, not the other way round (Figure 24)."""
    base, lifted = Ontology(), Ontology()
    lifted.lift_vocabulary(new_classes={"Cable"}, new_relations={"ROUTED_OVER"}, new_attributes={"Cable": {"length"}})

    assert lifted.includes(base)
    assert not base.includes(lifted)


def test_knowledge_base_handler_collects_from_pushed_items_and_registered_sources():
    """
    The knowledge base handler is the controlled way into the Knowledge Base: it leaves
    out attributes without a value, records where each fact came from, and pulls new
    items from the sources registered with it.
    """
    kb = KnowledgeBase("BTS")
    handler = KnowledgeBaseHandler(kb)

    pushed = handler.collect("pm_counters", "Telemetry", {"cpu_temp": 41.5, "fan_rpm": None})
    handler.register_source("inventory", lambda: [("Resource", {"name": "Board_1"}), ("Resource", {"name": "Board_2"})])
    inserted = handler.collect_from_sources()
    handler.collect_relation("Board_1", "HOSTS", "CPU_1")

    assert pushed["source"] == "pm_counters" and "fan_rpm" not in pushed
    assert inserted == 2
    assert [f["name"] for f in kb.facts if f.get("source") == "inventory"] == ["Board_1", "Board_2"]
    assert ("Board_1", "HOSTS", "CPU_1") in kb.topology_edges


# --- Data mining process (5.5.1.2) ---

def test_data_mining_function_runs_its_five_steps_in_order():
    """
    Every data mining function runs selection -> normalization -> analysis ->
    conclusion -> rule/fact generation, and only findings accepted by the conclusion
    step are turned into rules.
    """
    steps = []

    class EvenNumberMiner(DataMiningFunction):
        """Toy miner: the "facts" are numbers and a finding is accepted if it is even."""
        stereotype = "example"

        def select(self):
            """Selects three numbers."""
            steps.append("select")
            return [1, 2, 4]

        def normalize(self, data):
            """Doubles nothing; just records the step."""
            steps.append("normalize")
            return data

        def analyze(self, data):
            """Turns every number into a finding."""
            steps.append("analyze")
            return [{"value": value} for value in data]

        def conclude(self, finding):
            """Accepts even numbers."""
            steps.append("conclude")
            return finding["value"] % 2 == 0

        def generate(self, findings):
            """Returns the accepted findings as rules."""
            steps.append("generate")
            return findings

    rules = EvenNumberMiner(KnowledgeBase("X")).run()

    assert rules == [{"value": 2}, {"value": 4}]
    assert steps == ["select", "normalize", "analyze", "conclude", "conclude", "conclude", "generate"]


def test_guard_threshold_is_mined_from_normal_telemetry_only():
    """
    Mining for condition detection: the guard threshold is the requested percentile of
    the values recorded in normal operation; values recorded during a fault are left
    out. Without data for the metric there is no threshold (0.0).
    """
    node = SystemNode("Board", enable_ai=True)
    kb, ai = knowledge(node)
    normal = list(range(10, 20))
    for value in normal:
        kb.insert_fact("Telemetry", {"cpu_temp": float(value), "is_fault": False})
    kb.insert_fact("Telemetry", {"cpu_temp": 99.0, "is_fault": True})

    assert ai.optimize_guard_threshold("cpu_temp", percentile=90.0) == pytest.approx(np.percentile(normal, 90))
    assert ai.optimize_guard_threshold("unknown_metric") == 0.0
    assert GuardThresholdMiner(kb, "cpu_temp").run()[0]["samples"] == 10


# --- Learning from the FH Agent (5.5.6) ---

def test_every_fault_thread_outcome_is_recorded_as_experience():
    """
    The Knowledge Base receives the experience of every Fault Thread, whatever its
    outcome: reported, recovered or suppressed.
    """
    node = SystemNode("Server", enable_ai=True)
    watch(node, "a", lambda v: v > 0, "ReportedFault")
    watch(node, "b", lambda v: v > 0, "RecoveredFault")
    watch(node, "c", lambda v: v > 0, "SuppressedFault")
    node.fh_agent.recovery.register_procedure("RecoveredFault", lambda error: (True, None))
    node.fh_agent.suppression.add_rule("ReportedFault", "SuppressedFault")

    for op_id in ("a", "b", "c"):
        node.inject_telemetry(op_id, 1)

    outcome = {f["error_type"]: (f["suppressed"], f["recovered"]) for f in experiences(node)}
    assert outcome == {
        "ReportedFault": (False, False),
        "RecoveredFault": (False, True),
        "SuppressedFault": (True, False),
    }
    assert all(f["is_raise"] for f in experiences(node))


def test_filter_time_is_mined_from_the_observed_transient_conditions():
    """
    Mining for the filter: the FH Agent records every Abnormal Condition Cycle. From
    the cycles that never became permanent, the AI Framework derives a time filter
    duration that still ignores those transients, and sets it on the agent's filter.
    """
    node = SystemNode("Board", enable_ai=True)
    time_filter = TimeFilter(duration_sec=10.0)
    watch(node, "temp", lambda celsius: celsius > 90, "BoardOverheated", filter_obj=time_filter)
    durations = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    for index, duration in enumerate(durations):
        start = 100.0 * index
        node.inject_telemetry("temp", 95, timestamp=start)
        node.inject_telemetry("temp", 50, timestamp=start + duration)

    mined = knowledge(node)[1].run_data_mining()["filter"]

    expected = float(np.percentile(durations, 95))
    assert mined == [{"condition_type": "temp:BoardOverheated", "duration_sec": pytest.approx(expected), "cycles": 6}]

    node.fh_agent.apply_ai_parameters()
    assert time_filter.duration_sec == pytest.approx(expected)

    # A condition that lasts longer than the learned transients is now reported sooner
    node.inject_telemetry("temp", 95, timestamp=1000.0)
    assert [f.failure_type for f in node.poll(now=1006.0)] == ["BoardOverheated"]


def test_suppression_rule_is_learned_from_errors_during_a_dependee_outage():
    """
    Mining for suppression: an Error Type seen while a Dependee is disabled is a
    secondary fault, so a rule is learned that suppresses it while 'Lower layer Service
    Fault' is prevalent. `apply_ai_parameters` gives the rule to the suppression function.
    """
    eth = SystemNode("Eth")
    ip = SystemNode("IP", enable_ai=True)
    ip.add_dependee(eth)
    watch(eth, "los", lambda bits: bits >= 10, "EthernetLinkFailure")
    watch(ip, "arp", lambda reachable: not reachable, "IPInterfaceDown", initial=True)
    eth.inject_telemetry("los", 10)
    ip.inject_telemetry("arp", False)

    _, ai = knowledge(ip)
    assert (LOWER_LAYER_SERVICE_FAULT, "IPInterfaceDown") in ai.discovered_suppression_rules
    assert ai.run_data_mining()["suppression"] == [{
        "controlling_error_type": LOWER_LAYER_SERVICE_FAULT,
        "object_error_type": "IPInterfaceDown",
        "support": 1
    }]

    ip.fh_agent.apply_ai_parameters()
    assert (LOWER_LAYER_SERVICE_FAULT, "IPInterfaceDown") in ip.fh_agent.suppression.rules


def test_correlation_rule_is_learned_from_errors_that_keep_occurring_together():
    """
    Online mining for correlation: two Error Types that are raised close together again
    and again are proposed as a correlation rule, and their relation is added to the
    ontology. Once applied, the pair is reported as one Root Cause.
    """
    node = SystemNode("Rack", is_managed_boundary=True, enable_ai=True)
    watch(node, "fan", lambda rpm: rpm < 1000, "FanFailure", initial=3000)
    watch(node, "temp", lambda celsius: celsius > 90, "TempHigh", initial=40)

    for _ in range(3):
        node.inject_telemetry("fan", 0)
        node.inject_telemetry("temp", 95)
        node.inject_telemetry("fan", 3000)
        node.inject_telemetry("temp", 40)

    kb, ai = knowledge(node)
    assert "AutoCorr_FanFailureTempHigh" in ai.discovered_correlation_rules
    assert ("FanFailure", "CORRELATES_WITH", "TempHigh") in kb.topology_edges
    assert "CORRELATES_WITH" in kb.ontology.relations

    node.fh_agent.apply_ai_parameters()
    node.inject_telemetry("fan", 0)
    node.inject_telemetry("temp", 95)

    raised = [f.failure_type for f in node.fh_agent.reporting.active_failures.values()]
    assert raised == ["CorrelatedRootFanFailureTempHigh"]


def test_association_between_entities_is_learned_and_becomes_a_correlation_rule():
    """
    "Free running" mining (Section 5.8.2): two network elements that repeatedly raise
    the same Alarm at almost the same time are recorded as associated in the Knowledge
    Base. The correlation mining turns the association into a rule, so that the next
    time one common cause is reported instead of two Alarms.
    """
    ems = SystemNode("EMS", is_managed_boundary=True, enable_ai=True)
    for ne in ("NE1", "NE2"):
        watch(
            ems, f"alarm_{ne}", lambda state: state == "raised", "EthernetLinkFailure",
            initial="ceased", resource_id=f"{ne}_Eth1"
        )
    for start in (100.0, 200.0):
        ems.inject_telemetry("alarm_NE1", "raised", timestamp=start)
        ems.inject_telemetry("alarm_NE2", "raised", timestamp=start + 1.0)
        ems.inject_telemetry("alarm_NE1", "ceased", timestamp=start + 10.0)
        ems.inject_telemetry("alarm_NE2", "ceased", timestamp=start + 11.0)

    ems.fh_agent.apply_ai_parameters()

    kb, _ = knowledge(ems)
    assert ("NE1_Eth1", "ASSOCIATED_WITH", "NE2_Eth1") in kb.topology_edges
    assert "Corr_Assoc_EthernetLinkFailure_NE1_Eth1_NE2_Eth1" in ems.fh_agent.correlation.rules

    ems.inject_telemetry("alarm_NE1", "raised", timestamp=300.0)
    correlated = ems.inject_telemetry("alarm_NE2", "raised", timestamp=301.0)

    assert [(f.failed_entity, f.failure_type, f.alarm_state.value) for f in correlated] == [
        ("NE1_Eth1", "EthernetLinkFailure", "ceased"),
        ("Association_NE1_Eth1_NE2_Eth1", "CommonCause_EthernetLinkFailure", "raised"),
    ]
    assert correlated[1].related_entities == ["NE1_Eth1", "NE2_Eth1"]

    # Mining again does not learn the same association twice
    ems.fh_agent.apply_ai_parameters()
    assert [edge for edge in kb.topology_edges if edge[1] == "ASSOCIATED_WITH"] == [
        ("NE1_Eth1", "ASSOCIATED_WITH", "NE2_Eth1")
    ]


def test_recovery_procedures_are_reordered_by_what_was_learned_to_work():
    """
    Reinforcement learning for recovery: a procedure that keeps failing loses value, the
    one that succeeds gains value. After `apply_ai_parameters` the successful procedure
    is tried first, which shortens the recovery chain.
    """
    node = SystemNode("VIM", enable_ai=True)
    watch(node, "vm", lambda alive: not alive, "VMExecutionFault", initial=True)

    def restart_vm(error):
        """A quick recovery step that never helps for this fault."""
        return False, None

    def reallocate_vm(error):
        """A heavier recovery step that does help."""
        return True, None

    node.fh_agent.recovery.register_procedure("VMExecutionFault", restart_vm)
    node.fh_agent.recovery.register_procedure("VMExecutionFault", reallocate_vm)
    learner = knowledge(node)[1].online_learner
    learner.epsilon = 0.0  # no random exploration, so the outcome is deterministic

    for _ in range(3):
        node.inject_telemetry("vm", False)
        node.inject_telemetry("vm", True)

    values = learner.q_values["VMExecutionFault:enabled"]
    assert values["reallocate_vm"] > 0 > values["restart_vm"]

    node.fh_agent.apply_ai_parameters()
    assert node.fh_agent.recovery.procedures["VMExecutionFault"] == [reallocate_vm, restart_vm]

    node.inject_telemetry("vm", False)
    assert node.fh_agent.thread_history[-1].recovery_actions == ["reallocate_vm"]


def test_untrained_root_cause_model_answers_unknown():
    """Before `train_root_cause_model` the classifier makes no prediction."""
    _, ai = knowledge(SystemNode("EMS", enable_ai=True))

    assert ai.predict_root_cause({"resource_type": "Port", "error_type": "LOS", "dependee_state": "enabled"}) == (
        "UNKNOWN", 0.0
    )
