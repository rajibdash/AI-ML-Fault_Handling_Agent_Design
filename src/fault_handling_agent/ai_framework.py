#!/usr/bin/env python3

"""
Author: Rajib Dash
AI Framework for Fault Handling Agent.

Includes Ontology, Knowledge Base, and AI Parameterization Framework
for mining topological correlations and training root cause models.

The FH Agent is defined in a strictly functional way: the behaviour of every Stereotype
is controlled by parameters (guard criteria, filter settings, suppression and
correlation rules, the order of recovery procedures). The AI Framework is an optional
companion of an FH Agent that supplies these parameters intelligently instead of an
operator (Section 5.5, Figure 27). Its parts are:

* `Ontology` and `KnowledgeBase` (5.5.1.1, 5.5.4) - the facts known within the scope of
  one System, structured by an ontology (classes, attributes and relations). The
  ontology grows ("is lifted") when new kinds of facts are learned.
* `KnowledgeBaseHandler` (5.5.4, 5.5.6)          - collects information items from the
  Stereotypes and from other sources, translates them according to the ontology and
  updates the Knowledge Base in a controlled way.
* `DataMiningFunction` and its subclasses (5.5.1.2, 5.5.5) - one data mining function
  per FH Agent sub-function. Each follows the same process: data selection ->
  normalization -> analysis -> conclusion -> rule/fact generation.
* `OnlineRecoveryBandit` (5.5.6)                 - learns online from every Fault Thread:
  which recovery procedure works, and which Errors occur together.
* `AIParameterizationFramework`                  - the facade the FH Agent talks to. It
  owns the parts above, trains the root cause classifier and pushes the mined
  parameters into the agent's Stereotypes.

Information flow:

    FH Agent --(Fault Threads, Abnormal Condition Cycles)--> Knowledge Base
    other sources (telemetry, topology) ------------------> Knowledge Base
    Knowledge Base --(data mining)--> rules and parameters --> FH Agent Stereotypes
"""

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple
import numpy as np  # pyright: ignore[reportMissingImports]
import pandas as pd  # pyright: ignore[reportMissingModuleSource]
from sklearn.ensemble import RandomForestClassifier  # pyright: ignore[reportMissingModuleSource]
from sklearn.feature_extraction import FeatureHasher  # pyright: ignore[reportMissingModuleSource]
from sklearn.linear_model import SGDClassifier  # pyright: ignore[reportMissingModuleSource]
from sklearn.preprocessing import LabelEncoder  # pyright: ignore[reportMissingModuleSource]

from .models import LOWER_LAYER_SERVICE_FAULT


# --- 5.5.1 Ontology & Knowledge Base ---
@dataclass
class Ontology:
    """
    The vocabulary that gives the facts of a Knowledge Base their structure and meaning
    (Section 5.5.1.1): the classes of things, the attributes facts of a class have, and
    the relations between things.

    Attributes:
        classes: the known classes of facts and entities.
        relations: the known relations between entities.
        attributes: the attribute names seen for each class of fact.
    """
    classes: Set[str] = field(default_factory=lambda: {"Resource", "Service", "Fault", "Error", "Alarm", "Link"})
    relations: Set[str] = field(default_factory=lambda: {"DEPENDS_ON", "CONNECTED_TO", "HOSTS", "CAUSES"})
    attributes: Dict[str, Set[str]] = field(default_factory=dict)

    def lift_vocabulary(
        self,
        new_classes: Optional[Set[str]] = None,
        new_relations: Optional[Set[str]] = None,
        new_attributes: Optional[Dict[str, Set[str]]] = None
    ):
        """
        Section 5.5.1: Ontology Lifting (B U A). Extends the ontology A with the
        additions B that are needed to model newly concluded kinds of facts, which
        lifts the Knowledge Base to a higher level of knowledge.

        Args:
            new_classes: classes to add.
            new_relations: relations to add.
            new_attributes: attribute names to add, per class.
        """
        if new_classes:
            self.classes.update(new_classes)
        if new_relations:
            self.relations.update(new_relations)
        for fact_class, names in (new_attributes or {}).items():
            self.attributes.setdefault(fact_class, set()).update(names)

    def includes(self, other: "Ontology") -> bool:
        """
        Returns True if this ontology includes `other`, i.e. it is on the same or a
        higher knowledge level (Figure 24).
        """
        return (
            other.classes <= self.classes
            and other.relations <= self.relations
            and all(names <= self.attributes.get(cls, set()) for cls, names in other.attributes.items())
        )


class KnowledgeBase:
    """
    Section 5.5.4: Stores structured facts interpreted through an Ontology.

    There is one Knowledge Base per fault handling System; its informational scope is
    that System (Section 5.5.7).

    Attributes:
        system_scope: the System whose knowledge this is.
        ontology: the ontology that structures the facts.
        facts: the facts, each a record with "fact_type", "scope", "timestamp" and
            the attributes of the fact.
        topology_edges: relations between entities as (entity_a, relation, entity_b).
        co_occurrences: how often two Error Types were observed close together in time.
    """
    def __init__(self, system_scope: str, ontology: Optional[Ontology] = None):
        """
        Args:
            system_scope: the System whose knowledge is stored.
            ontology: the ontology to start from; a default one if omitted.
        """
        self.system_scope = system_scope
        self.ontology = ontology or Ontology()
        self.facts: List[Dict[str, Any]] = []
        self.topology_edges: List[Tuple[str, str, str]] = []  # (entity_a, relation, entity_b)
        self.co_occurrences: Dict[Tuple[str, str], int] = defaultdict(int)  # (error_a, error_b) -> count

    def insert_fact(self, fact_type: str, attributes: Dict[str, Any]) -> Dict[str, Any]:
        """
        Adds a fact. A fact of a class or with attributes the ontology does not know
        yet lifts the ontology.

        Args:
            fact_type: the class of the fact, e.g. "Telemetry" or "FaultThreadExperience".
            attributes: the attribute values of the fact.

        Returns:
            The stored record.
        """
        # Ontology Lifting (Section 5.5.1 - Learning new vocabulary B U A)
        self.ontology.lift_vocabulary(new_classes={fact_type}, new_attributes={fact_type: set(attributes)})
        record = {"fact_type": fact_type,
                  "scope": self.system_scope,
                  "timestamp": time.time(),
                  **attributes}
        self.facts.append(record)
        return record

    def add_relation(self, entity_a: str, relation: str, entity_b: str):
        """
        Adds a relation between two entities, e.g. ("NE1_Eth1", "CONNECTED_TO",
        "NE2_Eth1"). A new kind of relation lifts the ontology; a relation that is
        already known is not added twice.
        """
        if relation not in self.ontology.relations:
            self.ontology.relations.add(relation)
        edge = (entity_a, relation, entity_b)
        if edge not in self.topology_edges:
            self.topology_edges.append(edge)

    def get_dataframe(self, fact_type: Optional[str] = None) -> pd.DataFrame:
        """
        Returns the facts as a table for analysis.

        Args:
            fact_type: the class of facts to return; all facts if omitted.
        """
        filtered = [f for f in self.facts if fact_type is None or f["fact_type"] == fact_type]
        return pd.DataFrame(filtered)


class KnowledgeBaseHandler:
    """
    Knowledge base handler function (Sections 5.5.4 and 5.5.6): the way information from
    outside the AI Framework gets into the Knowledge Base. It collects information items
    from a diversity of sources, translates them according to the ontology and does a
    controlled update. This is how the System learns from experience. (The online
    learner and the data mining functions, which are part of the AI Framework, insert
    their own facts directly.)

    Information can be pushed with `collect`, or pulled from registered sources with
    `collect_from_sources`.
    """
    def __init__(self, kb: KnowledgeBase):
        """
        Args:
            kb: the Knowledge Base to maintain.
        """
        self.kb = kb
        # Named sources that are asked for new information items: name -> fetch function
        self.sources: Dict[str, Callable[[], Iterable[Tuple[str, Dict[str, Any]]]]] = {}

    def collect(self, source: str, fact_type: str, attributes: Dict[str, Any]) -> Dict[str, Any]:
        """
        Inserts one information item as a fact.

        Args:
            source: where the item comes from, e.g. "fh_agent" or "pm_counters".
            fact_type: the class of the fact.
            attributes: the attribute values; attributes without a value are left out.

        Returns:
            The stored record; it carries the source in the attribute "source".
        """
        translated = {name: value for name, value in attributes.items() if value is not None}
        translated["source"] = source
        return self.kb.insert_fact(fact_type, translated)

    def collect_relation(self, entity_a: str, relation: str, entity_b: str):
        """Inserts a relation between two entities, e.g. from a topology inventory."""
        self.kb.add_relation(entity_a, relation, entity_b)

    def register_source(self, name: str, fetch_fn: Callable[[], Iterable[Tuple[str, Dict[str, Any]]]]):
        """
        Registers a source of information that is not a fault handling function, e.g.
        performance data or an inventory.

        Args:
            name: name of the source.
            fetch_fn: returns the new information items as (fact_type, attributes) pairs.
        """
        self.sources[name] = fetch_fn

    def collect_from_sources(self) -> int:
        """
        Asks every registered source for new information items and inserts them.

        Returns:
            The number of facts inserted.
        """
        inserted = 0
        for name, fetch_fn in self.sources.items():
            for fact_type, attributes in fetch_fn():
                self.collect(name, fact_type, attributes)
                inserted += 1
        return inserted


# --- 5.5.5 Data Mining functions, one per FH Agent sub-function ---
class DataMiningFunction(ABC):
    """
    A data mining function (Sections 5.5.1.2 and 5.5.5). It analyses the Knowledge Base
    to create parameters for one FH Agent sub-function, or new facts for the Knowledge
    Base itself. Every function runs the same process:

        1. data selection   - retrieve the data relevant for this mining (`select`)
        2. normalization    - bring the data into a form that can be analysed (`normalize`)
        3. analysis         - find patterns; each pattern is a finding (`analyze`)
        4. conclusion       - keep the findings that hold against what is known (`conclude`)
        5. rule/fact generation - turn the findings into rules or facts (`generate`)

    Attributes:
        stereotype: the FH Agent sub-function the mined parameters are for.
        kb: the Knowledge Base that is mined.
    """
    stereotype: str = ""

    def __init__(self, kb: KnowledgeBase):
        """
        Args:
            kb: the Knowledge Base to mine.
        """
        self.kb = kb

    def run(self) -> List[Dict[str, Any]]:
        """
        Runs the data mining process once.

        Returns:
            The generated rules or parameters, one dictionary each.
        """
        findings = self.analyze(self.normalize(self.select()))
        return self.generate([finding for finding in findings if self.conclude(finding)])

    @abstractmethod
    def select(self) -> Any:
        """Step 1: returns the data of the Knowledge Base this mining needs."""

    def normalize(self, data: Any) -> Any:
        """Step 2: returns the selected data in the form the analysis needs. Default: unchanged."""
        return data

    @abstractmethod
    def analyze(self, data: Any) -> List[Dict[str, Any]]:
        """Step 3: returns the findings in the normalized data."""

    def conclude(self, finding: Dict[str, Any]) -> bool:
        """Step 4: returns True if the finding is reliable enough to be used. Default: accept."""
        return True

    def generate(self, findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Step 5: returns the rules/parameters for the accepted findings. Default: the findings."""
        return findings


class GuardThresholdMiner(DataMiningFunction):
    """
    Data mining for the condition detection function: derives the guard criterion of a
    gauge-like Observation Point from its values during normal operation. A value
    above the returned threshold is rare in normal operation and therefore abnormal.
    """
    stereotype = "condition_detection"

    def __init__(
        self,
        kb: KnowledgeBase,
        metric_name: str,
        percentile: float = 95.0,
        fact_type: str = "Telemetry",
        min_samples: int = 1
    ):
        """
        Args:
            kb: the Knowledge Base to mine.
            metric_name: the attribute that holds the observed values.
            percentile: the share of normal values (in %) that shall stay below the threshold.
            fact_type: the class of facts that hold the telemetry. Facts with the
                attribute `is_fault` set to True are excluded.
            min_samples: the number of normal values needed for a reliable threshold.
        """
        super().__init__(kb)
        self.metric_name = metric_name
        self.percentile = percentile
        self.fact_type = fact_type
        self.min_samples = min_samples

    def select(self) -> List[Dict[str, Any]]:
        """
        Step 1 - data selection: takes the telemetry facts that hold the metric and leaves out
        the ones recorded during a fault, so that only normal operation is analysed. Returns an
        empty table if the metric was never recorded.
        """
        return [
            fact for fact in self.kb.facts
            if fact["fact_type"] == self.fact_type
            and fact.get(self.metric_name) is not None
            and not fact.get("is_fault", False)
        ]

    def normalize(self, data: List[Dict[str, Any]]) -> List[float]:
        """
        Step 2 - normalization: reduces the selected facts to one numeric series of the metric,
        without missing values.
        """
        return [float(fact[self.metric_name]) for fact in data]

    def analyze(self, data: List[float]) -> List[Dict[str, Any]]:
        """
        Step 3 - analysis: computes the requested percentile of the normal values. The single
        finding holds the metric, the threshold and the number of values it is based on.
        """
        if not data:
            return []
        return [{
            "metric_name": self.metric_name,
            "guard_threshold": float(np.percentile(data, self.percentile)),
            "samples": len(data)
        }]

    def conclude(self, finding: Dict[str, Any]) -> bool:
        """
        Step 4 - conclusion: accepts the threshold only if it is based on at least `min_samples` values.
        """
        return finding["samples"] >= self.min_samples


class FilterParameterMiner(DataMiningFunction):
    """
    Data mining for the filter function: derives the duration of a time filter from
    the observed Abnormal Condition Cycles. Cycles that never became permanent are
    transients; the filter time should be just long enough to ignore them.
    """
    stereotype = "filter"

    def __init__(self, kb: KnowledgeBase, percentile: float = 95.0, min_cycles: int = 5):
        """
        Args:
            kb: the Knowledge Base to mine.
            percentile: the share of transient cycles (in %) the filter time shall cover.
            min_cycles: the number of transient cycles needed per condition type.
        """
        super().__init__(kb)
        self.percentile = percentile
        self.min_cycles = min_cycles

    def select(self) -> List[Dict[str, Any]]:
        """
        Step 1 - data selection: takes the Abnormal Condition Cycles that the filter did not
        declare permanent, i.e. the transients the filter is there to ignore.
        """
        return [
            fact for fact in self.kb.facts
            if fact["fact_type"] == "AbnormalConditionCycle" and not fact["became_permanent"]
        ]

    def analyze(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Step 3 - analysis: per Abnormal Condition type, computes the duration that covers the
        requested share of the transient cycles. A time filter with this duration ignores those
        transients and reacts as early as possible to anything that lasts longer.
        """
        durations: Dict[str, List[float]] = defaultdict(list)
        for fact in data:
            durations[fact["condition_type"]].append(float(fact["duration"]))
        return [
            {
                "condition_type": condition_type,
                "duration_sec": float(np.percentile(values, self.percentile)),
                "cycles": len(values)
            }
            for condition_type, values in sorted(durations.items())
        ]

    def conclude(self, finding: Dict[str, Any]) -> bool:
        """
        Step 4 - conclusion: accepts a duration only if enough transient cycles were observed
        and the duration is greater than zero.
        """
        return finding["cycles"] >= self.min_cycles and finding["duration_sec"] > 0.0


class SuppressionRuleMiner(DataMiningFunction):
    """
    Data mining for the suppression function: finds the Error Types that appear while
    a Dependee is disabled. Such Errors are secondary faults, so a rule is generated
    that suppresses them while 'Lower layer Service Fault' is prevalent.
    """
    stereotype = "suppression"

    def __init__(self, kb: KnowledgeBase, min_support: int = 1):
        """
        Args:
            kb: the Knowledge Base to mine.
            min_support: how often an Error Type must have been seen during a Dependee outage.
        """
        super().__init__(kb)
        self.min_support = min_support

    def select(self) -> List[Dict[str, Any]]:
        """
        Step 1 - data selection: takes the raise Fault Threads that ran while a Dependee was
        disabled, except those of 'Lower layer Service Fault' itself.
        """
        return [
            fact for fact in self.kb.facts
            if fact["fact_type"] == "FaultThreadExperience"
            and fact["is_raise"]
            and fact["dependee_state"] == "disabled"
            and fact["error_type"] != LOWER_LAYER_SERVICE_FAULT
        ]

    def analyze(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Step 3 - analysis: counts how often each Error Type was raised during a Dependee outage.
        Each Error Type is a candidate suppression rule, with the count as its support.
        """
        support: Dict[str, int] = defaultdict(int)
        for fact in data:
            support[fact["error_type"]] += 1
        return [
            {
                "controlling_error_type": LOWER_LAYER_SERVICE_FAULT,
                "object_error_type": error_type,
                "support": count
            }
            for error_type, count in sorted(support.items())
        ]

    def conclude(self, finding: Dict[str, Any]) -> bool:
        """
        Step 4 - conclusion: accepts a rule only if the Error Type was seen at least `min_support` times.
        """
        return finding["support"] >= self.min_support


class CorrelationRuleMiner(DataMiningFunction):
    """
    Data mining for the correlation function (Section 5.8.2): turns the known
    associations between entities into correlation rules.

    * Two entities that are CONNECTED_TO each other (e.g. two interfaces at the ends
      of a cable): link failures of both mean the connection itself is broken.
    * Two entities with a learned association (fact "LearnedAssociation"): the same
      Error on both within a short time has a common cause.
    """
    stereotype = "correlation"

    def __init__(self, kb: KnowledgeBase, time_window: float = 5.0):
        """
        Args:
            kb: the Knowledge Base to mine.
            time_window: the time (seconds) within which the Errors must appear.
        """
        super().__init__(kb)
        self.time_window = time_window

    def select(self) -> Dict[str, Any]:
        """
        Step 1 - data selection: takes the pairs of entities that are known to be connected and
        the associations learned by the `TopologyAssociationMiner`.
        """
        return {
            "connections": [(a, b) for a, relation, b in self.kb.topology_edges if relation == "CONNECTED_TO"],
            "associations": [f for f in self.kb.facts if f["fact_type"] == "LearnedAssociation"]
        }

    def analyze(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Step 3 - analysis: builds one correlation rule per connected pair (link failures at both
        ends mean the cable is broken) and one per learned association (the same Error on both
        entities has a common cause). Each rule is a set of keyword arguments for `Correlation.add_rule`.
        """
        rules = []
        for ent_a, ent_b in data["connections"]:
            rules.append({
                "rule_name": f"Corr_Link_{ent_a}_{ent_b}",
                "required_errors": {f"LinkFail_{ent_a}", f"LinkFail_{ent_b}"},
                "time_window": self.time_window,
                "root_error_type": "PhysicalCableBroken",
                "target_entity": f"Cable_{ent_a}_to_{ent_b}"
            })
        for fact in data["associations"]:
            ent_a, ent_b, error_type = fact["entity_a"], fact["entity_b"], fact["error_type"]
            rules.append({
                "rule_name": f"Corr_Assoc_{error_type}_{ent_a}_{ent_b}",
                # An Error requirement "<entity>:<type>" matches that Error Type on that entity only
                "required_errors": {f"{ent_a}:{error_type}", f"{ent_b}:{error_type}"},
                "time_window": self.time_window,
                "root_error_type": f"CommonCause_{error_type}",
                "target_entity": f"Association_{ent_a}_{ent_b}"
            })
        return rules


class TopologyAssociationMiner(DataMiningFunction):
    """
    "Free running" data mining that increases the knowledge itself (Sections 5.5.6 and
    5.8.2): it looks for entities that repeatedly raise the same Error at almost the
    same time and records them as associated. The findings go back into the Knowledge
    Base as the relation ASSOCIATED_WITH and as "LearnedAssociation" facts, which makes
    the System adaptive to changes in the topology.
    """
    stereotype = "knowledge"

    def __init__(self, kb: KnowledgeBase, time_window: float = 5.0, min_support: int = 2):
        """
        Args:
            kb: the Knowledge Base to mine.
            time_window: how close in time (seconds) the two Errors must be raised.
            min_support: how often the pair must have been observed.
        """
        super().__init__(kb)
        self.time_window = time_window
        self.min_support = min_support

    def select(self) -> List[Dict[str, Any]]:
        """
        Step 1 - data selection: takes the raise Fault Threads that were not suppressed, i.e. the
        Errors that were visible as faults of their own.
        """
        return [
            f for f in self.kb.facts
            if f["fact_type"] == "FaultThreadExperience" and f.get("is_raise") and not f.get("suppressed")
        ]

    def normalize(self, data: List[Dict[str, Any]]) -> List[Tuple[float, str, str]]:
        """
        Step 2 - normalization: reduces each experience to (time, entity, Error Type) and orders
        the experiences by time.
        """
        return sorted((f["event_time"], f["entity"], f["error_type"]) for f in data)

    def analyze(self, data: List[Tuple[float, str, str]]) -> List[Dict[str, Any]]:
        """
        Step 3 - analysis: walks over the time-ordered experiences and counts, per pair of
        different entities, how often both raised the same Error Type within the time window.
        """
        support: Dict[Tuple[str, str, str], int] = defaultdict(int)
        for index, (event_time, entity, error_type) in enumerate(data):
            for other_time, other_entity, other_type in data[index + 1:]:
                if other_time - event_time > self.time_window:
                    break
                if other_type == error_type and other_entity != entity:
                    first, second = sorted((entity, other_entity))
                    support[(first, second, error_type)] += 1
        return [
            {"entity_a": a, "entity_b": b, "error_type": error_type, "support": count}
            for (a, b, error_type), count in sorted(support.items())
        ]

    def conclude(self, finding: Dict[str, Any]) -> bool:
        """
        Step 4 - conclusion: accepts a pair that was observed often enough and is not already
        known as connected or associated.
        """
        known = {
            (a, b) for a, relation, b in self.kb.topology_edges
            if relation in ("CONNECTED_TO", "ASSOCIATED_WITH")
        }
        pair = (finding["entity_a"], finding["entity_b"])
        return finding["support"] >= self.min_support and pair not in known and pair[::-1] not in known

    def generate(self, findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Step 5 - fact generation: writes each accepted association back into the Knowledge Base,
        as the relation ASSOCIATED_WITH and as a "LearnedAssociation" fact, from which the
        correlation mining creates a rule.
        """
        for finding in findings:
            self.kb.add_relation(finding["entity_a"], "ASSOCIATED_WITH", finding["entity_b"])
            self.kb.insert_fact("LearnedAssociation", dict(finding))
        return findings


# --- Online Reinforcement Learning for Stereotype Action Selection ---
class OnlineRecoveryBandit:
    """
    Contextual Epsilon-Greedy Q-Learner for Recovery & Suppression Actions.
    Learns which recovery procedure succeeds fastest for a given (error_type, context_state)
    and updates action values after every FaultThread.

    Besides the Q-values it maintains an incremental classifier that learns to tell a
    Root Cause from a secondary fault, and it mines the stream of Errors online for
    suppression and correlation rules.

    Attributes:
        alpha: learning rate of the Q-value update.
        epsilon: probability of trying the recovery procedures in a random order
            (exploration) instead of the learned order.
        kb: the Knowledge Base the experiences are inserted into.
        correlation_threshold: how often two Error Types must occur together before a
            correlation rule is proposed.
        q_values: learned value of each recovery procedure, per context
            "<error type>:<dependee state>".
        action_counts: how often each recovery procedure was rated, per context.
        discovered_correlation_rules: correlation rules proposed from co-occurring Errors.
        discovered_suppression_rules: suppression rules proposed as (controlling Error
            Type, object Error Type).
    """
    def __init__(self, learning_rate: float = 0.25, epsilon: float = 0.1, kb: Optional[KnowledgeBase] = None, correlation_threshold: int = 3):
        """
        Args:
            learning_rate: weight of a new experience in the Q-value update (0..1).
            epsilon: exploration probability (0..1).
            kb: the Knowledge Base to record experiences in.
            correlation_threshold: co-occurrences needed to propose a correlation rule.
        """
        self.alpha = learning_rate
        self.epsilon = epsilon
        self.kb = kb
        self.correlation_threshold = correlation_threshold
        self.recent_error_window: List[Tuple[float, str, str]] = []
        self.discovered_correlation_rules: Dict[str, Dict[str, Any]] = {}
        self.discovered_suppression_rules: Set[Tuple[str, str]] = set()
        # Q-table: context_key -> {action_name: q_value}
        self.q_values: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.action_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.feature_hasher = FeatureHasher(n_features=1024, input_type="dict")
        self.incremental_classifier = SGDClassifier(random_state=42)

    def partial_fit_step(self, sample: Dict[str, Any], label: str) -> None:
        """
        Update the incremental classifier with one fault experience.

        Args:
            sample: the features of the experience (resource type, Error Type, Dependee
                state, burst rate, metric deviation).
            label: "ROOT_CAUSE" or "SUPPRESS_SECONDARY".
        """
        features = self.feature_hasher.transform(iter([sample]))
        self.incremental_classifier.partial_fit(
            features, [label], classes=np.array(["ROOT_CAUSE", "SUPPRESS_SECONDARY"])
        )

    def select_action_order(self, context_key: str, available_actions: List[str]) -> List[str]:
        """
        Returns the order in which recovery procedures should be tried.

        Args:
            context_key: the context, "<error type>:<dependee state>".
            available_actions: names of the recovery procedures.

        Returns:
            The names ordered by learned value, best first; with probability `epsilon`
            a random order, to keep exploring.
        """
        if not available_actions:
            return []
        if np.random.rand() < self.epsilon:
            return [str(name) for name in np.random.choice(available_actions, len(available_actions), replace=False)]
        return sorted(available_actions, key=lambda action: self.q_values[context_key][action], reverse=True)

    def update(self, context_key: str, action: str, reward: float) -> None:
        """
        Moves the learned value of a recovery procedure towards the reward it earned.

        Args:
            context_key: the context, "<error type>:<dependee state>".
            action: name of the recovery procedure.
            reward: positive if the procedure helped, negative if it did not.
        """
        current = self.q_values[context_key][action]
        self.q_values[context_key][action] = current + self.alpha * (reward - current)
        self.action_counts[context_key][action] += 1

    def observe_fault_thread(
        self,
        thread: Any,
        dependee_states: Dict[str, Any],
        active_errors: Dict[str, Any],
        fh_agent: Any
    ):
        """
        Closed-loop post-thread hook (Section 5.5.6):
        1. Inserts FaultThread experience into the Knowledge Base.
        2. Computes reinforcement reward and updates OnlineRecoveryBandit & SGDClassifier.
        3. Mines co-occurring errors & dependency cascades to auto-generate rules.

        Args:
            thread: the completed Fault Thread.
            dependee_states: External States of the Dependees when the thread ran.
            active_errors: the Errors of the System when the thread ran.
            fh_agent: the FH Agent that executed the thread.

        Raises:
            RuntimeError: the learner has no Knowledge Base.
        """
        error = thread.resulting_error
        if not error:
            return
        if self.kb is None:
            raise RuntimeError("A knowledge base is required to observe fault threads")

        now = time.time()
        any_dependee_disabled = any(
            s.operational_state.value == "disabled" for s in dependee_states.values()
        )
        dep_state_str = "disabled" if any_dependee_disabled else "enabled"
        attempted = list(getattr(thread, "recovery_actions", []) or [])

        # 1. Insert experience into Knowledge Base
        self.kb.insert_fact("FaultThreadExperience", {
            "thread_id": thread.thread_id,
            "event_time": thread.timestamp,
            "is_raise": thread.is_raise,
            "entity": error.failed_entity,
            "error_type": error.error_type,
            "dependee_state": dep_state_str,
            "suppressed": thread.suppressed,
            "recovered": thread.recovered,
            "recovery_actions": attempted
        })

        # 2. Compute Reinforcement Reward & Incremental Classification Label
        if thread.suppressed or any_dependee_disabled:
            inferred_label = "SUPPRESS_SECONDARY"
            reward = 1.0 if thread.suppressed else -0.5
        elif thread.recovered:
            inferred_label = "ROOT_CAUSE"
            reward = 1.0
        else:
            inferred_label = "ROOT_CAUSE"
            reward = -0.5 if thread.resulting_failure else 0.0

        # Update incremental ML model
        sample = {
            "resource_type": error.failed_entity.split("_")[0],
            "error_type": error.error_type,
            "dependee_state": dep_state_str,
            "burst_rate": len(active_errors) / 5.0,
            "metric_deviation": 1.0 if error.state.value == "prevalent" else 0.0
        }
        self.partial_fit_step(sample, inferred_label)

        # Update RL Q-values for the recovery procedures that were tried: every
        # procedure before the last one failed; the last one earns the thread's reward
        if attempted:
            ctx = f"{error.error_type}:{dep_state_str}"
            for failed_action in attempted[:-1]:
                self.update(ctx, failed_action, -0.5)
            self.update(ctx, attempted[-1], reward)

        # 3. Online Data Mining: Auto-discover Suppression & Correlation Rules
        if thread.is_raise:
            self._mine_online_rules(now, error, dependee_states)

    def _mine_online_rules(self, now: float, error: Any, dependee_states: Dict[str, Any]):
        """
        Detects recurring error co-occurrences within a 5s window to lift Ontology & create rules.

        Args:
            now: the current time.
            error: the Error that was just raised.
            dependee_states: External States of the Dependees.
        """
        if self.kb is None:
            raise RuntimeError("A knowledge base is required to mine online rules")
        # Purge stale window entries (> 5 seconds old)
        self.recent_error_window = [(t, ent, et) for (t, ent, et) in self.recent_error_window if (now - t) <= 5.0]

        for _, prev_ent, prev_et in self.recent_error_window:
            if prev_et != error.error_type:
                first_et, second_et = sorted([prev_et, error.error_type])
                pair = (first_et, second_et)
                self.kb.co_occurrences[pair] += 1
                # If two errors co-occur often enough, synthesize a correlation rule.
                if self.kb.co_occurrences[pair] >= self.correlation_threshold:
                    rule_name = f"AutoCorr_{pair[0]}{pair[1]}"
                    if rule_name not in self.discovered_correlation_rules:
                        self.kb.add_relation(pair[0], "CORRELATES_WITH", pair[1])
                        self.discovered_correlation_rules[rule_name] = {
                            "rule_name": rule_name,
                            "required_errors": {pair[0], pair[1]},
                            "time_window": 5.0,
                            "root_error_type": f"CorrelatedRoot{pair[0]}{pair[1]}",
                            "target_entity": f"Cluster{prev_ent}_{error.failed_entity}"
                        }

        # Auto-discover explicit suppression rules if a dependee is disabled.
        for state in dependee_states.values():
            if state.operational_state.value == "disabled" and error.error_type != LOWER_LAYER_SERVICE_FAULT:
                self.discovered_suppression_rules.add((LOWER_LAYER_SERVICE_FAULT, error.error_type))

        # Append current error to the recent window
        self.recent_error_window.append((now, error.failed_entity, error.error_type))

    def sync_parameters_to_agent(self, fh_agent: Any):
        """
        Pushes learned rules and RL-ranked recovery order into the FH Agent.

        Args:
            fh_agent: the FH Agent whose suppression, correlation and recovery
                Stereotypes are parameterized.
        """
        for ctrl_err, obj_err in self.discovered_suppression_rules:
            fh_agent.suppression.add_rule(ctrl_err, obj_err)
        for rule_spec in self.discovered_correlation_rules.values():
            fh_agent.correlation.add_rule(**rule_spec)
        # Reorder recovery procedures based on Reinforcement Learning Q-values
        for err_type, actions in fh_agent.recovery.procedures.items():
            action_names = [fh_agent.recovery.procedure_name(fn) for fn in actions]
            # Procedures can only be ranked if their names tell them apart
            if len(actions) > 1 and len(set(action_names)) == len(action_names):
                ctx = f"{err_type}:enabled"
                ranked_names = self.select_action_order(ctx, action_names)
                name_to_fn = dict(zip(action_names, actions))
                fh_agent.recovery.procedures[err_type] = [name_to_fn[n] for n in ranked_names]


# --- 5.5.5 & 5.5.6 Data Mining & ML Learning Engine ---
class AIParameterizationFramework:
    """
    Co-deployed with an FH Agent. Mines the Knowledge Base and trains ML models
    to dynamically configure Stereotype parameters (Guard thresholds, Correlation rules, Suppression).

    Attributes:
        kb: the Knowledge Base of the System.
        kb_handler: the knowledge base handler that inserts collected information.
        online_learner: learns from every Fault Thread of the FH Agent.
        data_mining_functions: the data mining functions that run on every
            `run_data_mining`, by the FH Agent sub-function they serve.
        root_cause_classifier: classifier that tells Root Causes from secondary
            faults, trained by `train_root_cause_model`.
        is_trained: True once the root cause classifier is trained.
    """
    def __init__(self, kb: KnowledgeBase):
        """
        Args:
            kb: the Knowledge Base of the System the FH Agent is associated with.
        """
        self.kb = kb
        self.kb_handler = KnowledgeBaseHandler(kb)
        self.root_cause_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.feature_encoders: Dict[str, LabelEncoder] = {}
        self.target_encoder = LabelEncoder()
        self.is_trained = False
        # Learns online from every Fault Thread of the co-deployed FH Agent (Section 5.5.6)
        self.online_learner = OnlineRecoveryBandit(kb=kb)
        # One data mining function per FH Agent sub-function (Section 5.5.5)
        self.data_mining_functions: Dict[str, DataMiningFunction] = {
            "knowledge": TopologyAssociationMiner(kb),
            "filter": FilterParameterMiner(kb),
            "suppression": SuppressionRuleMiner(kb),
            "correlation": CorrelationRuleMiner(kb),
        }

    @property
    def discovered_correlation_rules(self) -> Dict[str, Dict[str, Any]]:
        """Correlation rules the online learner proposed from co-occurring Errors."""
        return self.online_learner.discovered_correlation_rules

    @property
    def discovered_suppression_rules(self) -> Set[Tuple[str, str]]:
        """Suppression rules the online learner proposed, as (controlling, object) Error Types."""
        return self.online_learner.discovered_suppression_rules

    # --- Learning: experiences of the FH Agent (Section 5.5.6) ---
    def observe_fault_thread(
        self,
        thread: Any,
        dependee_states: Dict[str, Any],
        active_errors: Dict[str, Any],
        fh_agent: Any
    ):
        """
        Inserts the experience of a completed Fault Thread into the Knowledge Base and
        learns from it. Called by the FH Agent after every Fault Thread.

        Args:
            thread: the completed Fault Thread.
            dependee_states: External States of the Dependees when the thread ran.
            active_errors: the Errors of the System when the thread ran.
            fh_agent: the FH Agent that executed the thread.
        """
        self.online_learner.observe_fault_thread(thread, dependee_states, active_errors, fh_agent)

    def record_condition_cycle(self, condition_type: str, op_id: str, duration: float, became_permanent: bool):
        """
        Inserts a completed Abnormal Condition Cycle into the Knowledge Base. Called by
        the FH Agent whenever an Abnormal Condition is reset.

        Args:
            condition_type: the Abnormal Condition.
            op_id: the Observation Point where it was detected.
            duration: seconds between the set and the reset of the condition.
            became_permanent: True if the filter declared the condition permanent.
        """
        self.kb_handler.collect("fh_agent", "AbnormalConditionCycle", {
            "condition_type": condition_type,
            "op_id": op_id,
            "duration": float(duration),
            "became_permanent": bool(became_permanent)
        })

    # --- Data mining (Section 5.5.5) ---
    def run_data_mining(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Runs every data mining function on the Knowledge Base.

        Returns:
            The generated rules and parameters by FH Agent sub-function: "knowledge"
            (new associations inserted into the Knowledge Base), "filter",
            "suppression" and "correlation".
        """
        return {stereotype: miner.run() for stereotype, miner in self.data_mining_functions.items()}

    def mine_topology_correlation_rules(self, time_window: float = 5.0) -> List[Dict[str, Any]]:
        """
        Section 5.8.2: Free-running data mining for topological associations (e.g., Cable breaks).
        Finds CONNECTED_TO entities in KB and emits correlation rules.

        Args:
            time_window: the time (seconds) within which the Errors must appear.

        Returns:
            Correlation rules as keyword arguments for `Correlation.add_rule`.
        """
        return CorrelationRuleMiner(self.kb, time_window).run()

    def optimize_guard_threshold(self, metric_name: str, percentile: float = 95.0) -> float:
        """
        Data mining (Selection -> Normalization -> Statistical Analysis) to set
        Condition Detection guard criteria from normal operational telemetry in KB.

        Args:
            metric_name: the attribute of the "Telemetry" facts that holds the values.
            percentile: the share of normal values (in %) that shall stay below the threshold.

        Returns:
            The guard threshold, or 0.0 if the Knowledge Base holds no normal values
            of the metric.
        """
        findings = GuardThresholdMiner(self.kb, metric_name, percentile).run()
        return findings[0]["guard_threshold"] if findings else 0.0

    def sync_parameters_to_agent(self, fh_agent: Any):
        """
        Parameterizes the Stereotypes of the FH Agent with everything that was mined
        and learned (Section 5.5.2):

        * correlation  - rules from the known and learned topology, and from co-occurring Errors;
        * suppression  - rules for Errors seen during Dependee outages;
        * filter       - the duration of time filters, from the observed transients;
        * recovery     - the order of the recovery procedures, from their learned value.

        Args:
            fh_agent: the FH Agent to parameterize.
        """
        mined = self.run_data_mining()
        for rule in mined["correlation"]:
            fh_agent.correlation.add_rule(**rule)
        for rule in mined["suppression"]:
            fh_agent.suppression.add_rule(rule["controlling_error_type"], rule["object_error_type"])
        for parameter in mined["filter"]:
            self._apply_filter_parameter(fh_agent, parameter)
        self.online_learner.sync_parameters_to_agent(fh_agent)

    @staticmethod
    def _apply_filter_parameter(fh_agent: Any, parameter: Dict[str, Any]):
        """Sets the mined duration on the time filter of a condition type (also inside a combined filter)."""
        flt = fh_agent.filters.get(parameter["condition_type"])
        for candidate in [flt, *getattr(flt, "filters", ())]:
            if hasattr(candidate, "duration_sec"):
                candidate.duration_sec = parameter["duration_sec"]

    # --- Root cause classification ---
    def train_root_cause_model(self, training_df: pd.DataFrame):
        """
        Trains an ML classifier on historical normalized fault episodes to predict
        whether an observed error pattern represents a Root Cause or Secondary Fault,
        and identifies optimal guard thresholds.

        Args:
            training_df: one fault episode per row with the columns `resource_type`,
                `error_type`, `dependee_state`, `burst_rate`, `metric_deviation` and
                the label `root_cause_label`.
        """
        df = training_df.copy()
        categorical_cols = ["resource_type", "error_type", "dependee_state"]

        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = np.asarray(le.fit_transform(df[col].astype(str)))
            self.feature_encoders[col] = le

        X = df[["resource_type", "error_type", "dependee_state", "burst_rate", "metric_deviation"]]
        y = self.target_encoder.fit_transform(df["root_cause_label"])

        self.root_cause_classifier.fit(X, y)
        self.is_trained = True

    def predict_root_cause(self, sample: Dict[str, Any]) -> Tuple[str, float]:
        """
        Classifies an observed Error pattern with the trained root cause model.

        Args:
            sample: the features `resource_type`, `error_type`, `dependee_state` and
                optionally `burst_rate` and `metric_deviation`.

        Returns:
            (label, confidence): the predicted label and its probability (0..1);
            ("UNKNOWN", 0.0) if the model is not trained.
        """
        if not self.is_trained:
            return "UNKNOWN", 0.0

        row = {}
        for col in ["resource_type", "error_type", "dependee_state"]:
            le = self.feature_encoders[col]
            val = str(sample[col])
            known_values = set(np.asarray(le.classes_).tolist())
            row[col] = int(np.asarray(le.transform([val]))[0]) if val in known_values else 0

        row["burst_rate"] = sample.get("burst_rate", 0.0)
        row["metric_deviation"] = sample.get("metric_deviation", 0.0)

        X_pred = pd.DataFrame([row])
        probs = self.root_cause_classifier.predict_proba(X_pred)[0]
        best_idx = max(range(len(probs)), key=probs.__getitem__)
        label = str(np.asarray(self.target_encoder.inverse_transform([best_idx]))[0])
        return label, float(probs[best_idx])

    # --- Time-series detectors ---
    def calibrate_timeseries_detectors(self, fh_agent: Any, metric_col: str = "sensor_value"):
        """
        Mines normal time-series telemetry from the Knowledge Base (Section 5.5.5)
        and trains/updates LSTM Autoencoder guard thresholds for noisy Observation Points.

        Every detector of the FH Agent that can be trained (it has `train_baseline`) is
        trained on the normal values; the learned guard threshold is inserted back into
        the Knowledge Base as a "LearnedGuardParameter" fact.

        Args:
            fh_agent: the FH Agent whose detectors are calibrated.
            metric_col: the attribute of the "SensorTimeSeries" facts that holds the
                values. At least 30 normal values (`is_fault` False) are needed.
        """
        normal_values = [
            fact[metric_col] for fact in self.kb.facts
            if fact["fact_type"] == "SensorTimeSeries"
            and fact.get(metric_col) is not None
            and not fact.get("is_fault", False)
        ]
        normal_series = np.asarray(normal_values, dtype=np.float32)
        if len(normal_series) < 30:
            return

        for detector_list in fh_agent.detectors.values():
            for det in detector_list:
                if hasattr(det, "train_baseline"):
                    new_thresh = det.train_baseline(normal_series)
                    self.kb.insert_fact("LearnedGuardParameter", {
                        "op_id": det.op_id,
                        "condition_type": det.condition_type,
                        "reconstruction_threshold": new_thresh
                    })
