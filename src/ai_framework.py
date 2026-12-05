#!/usr/bin/env python3

"""AI Framework for Fault Handling Agent.

Includes Ontology, Knowledge Base, and AI Parameterization Framework
for mining topological correlations and training root cause models.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np  # pyright: ignore[reportMissingImports]
import pandas as pd  # pyright: ignore[reportMissingModuleSource]
from sklearn.ensemble import RandomForestClassifier  # pyright: ignore[reportMissingModuleSource]
from sklearn.feature_extraction import FeatureHasher  # pyright: ignore[reportMissingModuleSource]
from sklearn.linear_model import SGDClassifier  # pyright: ignore[reportMissingModuleSource]
from sklearn.preprocessing import LabelEncoder  # pyright: ignore[reportMissingModuleSource]

# --- 5.5.1 Ontology & Knowledge Base ---
@dataclass
class Ontology:
    classes: Set[str] = field(default_factory=lambda: {"Resource", "Service", "Fault", "Error", "Alarm", "Link"})
    relations: Set[str] = field(default_factory=lambda: {"DEPENDS_ON", "CONNECTED_TO", "HOSTS", "CAUSES"})

    def lift_vocabulary(self, new_classes: Optional[Set[str]] = None, new_relations: Optional[Set[str]] = None):
        """Section 5.5.1: Ontology Lifting (B U A)."""
        if new_classes:
            self.classes.update(new_classes)
        if new_relations:
            self.relations.update(new_relations)

class KnowledgeBase:
    """Section 5.5.4: Stores structured facts interpreted through an Ontology."""
    def __init__(self, system_scope: str, ontology: Optional[Ontology] = None):
        self.system_scope = system_scope
        self.ontology = ontology or Ontology()
        self.facts: List[Dict[str, Any]] = []
        self.topology_edges: List[Tuple[str, str, str]] = []  # (entity_a, relation, entity_b)
        self.co_occurrences: Dict[Tuple[str, str], int] = defaultdict(int)  # (error_a, error_b) -> count

    def insert_fact(self, fact_type: str, attributes: Dict[str, Any]):
        if fact_type not in self.ontology.classes:
            # Ontology Lifting (Section 5.5.1 - Learning new vocabulary B U A)
            self.ontology.classes.add(fact_type)
        record = {"fact_type": fact_type, 
                  "scope": self.system_scope, 
                  "timestamp": time.time(),
                  **attributes}
        self.facts.append(record)

    def add_relation(self, entity_a: str, relation: str, entity_b: str):
        if relation not in self.ontology.relations:
            self.ontology.relations.add(relation)
        edge = (entity_a, relation, entity_b)
        if edge not in self.topology_edges:
            self.topology_edges.append(edge)

    def get_dataframe(self, fact_type: Optional[str] = None) -> pd.DataFrame:
        filtered = [f for f in self.facts if fact_type is None or f["fact_type"] == fact_type]
        return pd.DataFrame(filtered)

# --- Online Reinforcement Learning for Stereotype Action Selection ---
class OnlineRecoveryBandit:
    """
    Contextual Epsilon-Greedy Q-Learner for Recovery & Suppression Actions.
    Learns which recovery procedure succeeds fastest for a given (error_type, context_state)
    and updates action values after every FaultThread.
    """
    def __init__(self, learning_rate: float = 0.25, epsilon: float = 0.1, kb: Optional[KnowledgeBase] = None, correlation_threshold: int = 3):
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
        """Update the incremental classifier with one fault experience."""
        features = self.feature_hasher.transform(iter([sample]))
        self.incremental_classifier.partial_fit(
            features, [label], classes=np.array(["ROOT_CAUSE", "SUPPRESS_SECONDARY"])
        )

    def select_action_order(self, context_key: str, available_actions: List[str]) -> List[str]:
        if not available_actions:
            return []
        if np.random.rand() < self.epsilon:
            return list(np.random.choice(available_actions, len(available_actions), replace=False))
        return sorted(available_actions, key=lambda action: self.q_values[context_key][action], reverse=True)

    def update(self, context_key: str, action: str, reward: float) -> None:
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

        # 1. Insert experience into Knowledge Base
        self.kb.insert_fact("FaultThreadExperience", {
            "thread_id": thread.thread_id,
            "entity": error.failed_entity,
            "error_type": error.error_type,
            "dependee_state": dep_state_str,
            "suppressed": thread.suppressed,
            "recovered": thread.recovered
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

        # Update RL Q-values for recovery actions if recovery was attempted
        executed_action = getattr(thread, "recovery_action_used", None)
        if executed_action:
            ctx = f"{error.error_type}:{dep_state_str}"
            self.update(ctx, executed_action, reward)

        # 3. Online Data Mining: Auto-discover Suppression & Correlation Rules
        self._mine_online_rules(now, error, dependee_states)

    def _mine_online_rules(self, now: float, error: Any, dependee_states: Dict[str, Any]):
        """Detects recurring error co-occurrences within a 5s window to lift Ontology & create rules."""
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
            if state.operational_state.value == "disabled" and error.error_type != "LowerLayerServiceFault":
                self.discovered_suppression_rules.add(("LowerLayerServiceFault", error.error_type))

        # Append current error to the recent window
        self.recent_error_window.append((now, error.failed_entity, error.error_type))

    def sync_parameters_to_agent(self, fh_agent: Any):
        """Pushes learned rules and RL-ranked recovery order into the FH Agent."""
        for ctrl_err, obj_err in self.discovered_suppression_rules:
            fh_agent.suppression.add_rule(ctrl_err, obj_err)
        for rule_spec in self.discovered_correlation_rules.values():
            fh_agent.correlation.add_rule(**rule_spec)
        # Reorder recovery procedures based on Reinforcement Learning Q-values
        for err_type, actions in fh_agent.recovery.procedures.items():
            if len(actions) > 1:
                ctx = f"{err_type}:enabled"
                action_names = [fn.name for fn in actions]
                ranked_names = self.select_action_order(ctx, action_names)
                name_to_fn = {fn.name: fn for fn in actions}
                fh_agent.recovery.procedures[err_type] = [name_to_fn[n] for n in ranked_names]


# --- 5.5.5 & 5.5.6 Data Mining & ML Learning Engine ---
class AIParameterizationFramework:
    """
    Co-deployed with an FH Agent. Mines the Knowledge Base and trains ML models
    to dynamically configure Stereotype parameters (Guard thresholds, Correlation rules, Suppression).
    """
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.root_cause_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.feature_encoders: Dict[str, LabelEncoder] = {}
        self.target_encoder = LabelEncoder()
        self.is_trained = False

    def mine_topology_correlation_rules(self, time_window: float = 5.0) -> List[Dict[str, Any]]:
        """
        Section 5.8.2: Free-running data mining for topological associations (e.g., Cable breaks).
        Finds CONNECTED_TO entities in KB and emits correlation rules.
        """
        discovered_rules = []
        for ent_a, rel, ent_b in self.kb.topology_edges:
            if rel == "CONNECTED_TO":
                rule = {
                    "rule_name": f"Corr_Link_{ent_a}_{ent_b}",
                    "required_errors": {f"LinkFail_{ent_a}", f"LinkFail_{ent_b}"},
                    "time_window": time_window,
                    "root_error_type": "PhysicalCableBroken",
                    "target_entity": f"Cable_{ent_a}_to_{ent_b}"
                }
                discovered_rules.append(rule)
        return discovered_rules

    def train_root_cause_model(self, training_df: pd.DataFrame):
        """
        Trains an ML classifier on historical normalized fault episodes to predict
        whether an observed error pattern represents a Root Cause or Secondary Fault,
        and identifies optimal guard thresholds.
        """
        df = training_df.copy()
        categorical_cols = ["resource_type", "error_type", "dependee_state"]
        
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.feature_encoders[col] = le

        X = df[["resource_type", "error_type", "dependee_state", "burst_rate", "metric_deviation"]]
        y = self.target_encoder.fit_transform(df["root_cause_label"])

        self.root_cause_classifier.fit(X, y)
        self.is_trained = True

    def predict_root_cause(self, sample: Dict[str, Any]) -> Tuple[str, float]:
        if not self.is_trained:
            return "UNKNOWN", 0.0

        row = {}
        for col in ["resource_type", "error_type", "dependee_state"]:
            le = self.feature_encoders[col]
            val = str(sample[col])
            row[col] = le.transform([val])[0] if val in le.classes_ else 0

        row["burst_rate"] = sample.get("burst_rate", 0.0)
        row["metric_deviation"] = sample.get("metric_deviation", 0.0)

        X_pred = pd.DataFrame([row])
        probs = self.root_cause_classifier.predict_proba(X_pred)[0]
        best_idx = max(range(len(probs)), key=probs.__getitem__)
        label = self.target_encoder.inverse_transform([best_idx])[0]
        return label, float(probs[best_idx])

    def optimize_guard_threshold(self, metric_name: str, percentile: float = 95.0) -> float:
        """
        Data mining (Selection -> Normalization -> Statistical Analysis) to set
        Condition Detection guard criteria from normal operational telemetry in KB.
        """
        df = self.kb.get_dataframe("Telemetry")
        if df.empty or metric_name not in df.columns:
            return 0.0
        normal_values = df[df["is_fault"] == False][metric_name].dropna()
        if normal_values.empty:
            return 0.0
        return float(normal_values.quantile(percentile / 100.0))

    def calibrate_timeseries_detectors(self, fh_agent: Any, metric_col: str = "sensor_value"):
        """
        Mines normal time-series telemetry from the Knowledge Base (Section 5.5.5)
        and trains/updates LSTM Autoencoder guard thresholds for noisy Observation Points.
        """
        df = self.kb.get_dataframe("SensorTimeSeries")
        if df.empty or metric_col not in df.columns:
            return

        normal_series = df[df["is_fault"] == False][metric_col].to_numpy(dtype=np.float32)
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