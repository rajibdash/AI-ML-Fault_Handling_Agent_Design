#!/usr/bin/env python3

"""
Author: Rajib Dash
AI-ML Fault Handling Agent Design package.

Implementation of "Fault Handling Agent Architecture and its Application": a generic
Fault Handling Agent (FH Agent) that can be associated with a System on any level of a
network, from a single port to a management system, and an AI Framework that supplies
its parameters.

Modules
-------
    models              information entities: Observation Point, Abnormal Condition,
                        Error, System Failure, External State, Fault Thread
    stereotypes         the seven functional Stereotypes: condition detection, filter,
                        error manifestation, suppression, correlation, recovery, reporting
    agent_system        `FaultHandlingAgent` (runs Fault Threads) and `SystemNode`
                        (a System in a System-of-Systems)
    information_model   Managed Objects, Notifications and event reporting
    ai_framework        Knowledge Base, data mining and learning that parameterize the agent
    timeseries_detector LSTM Autoencoder condition detection for noisy sensors
    resource_model      resource objects and their dynamic bindings
    bts_transport       application example: base station transport (Appendix B)
    oran_fm             O-RAN fault management of an O-RU: alarm lists and alarm
                        notifications (O-RAN.WG4.TS.MP.0, clause 11 and Annex A)
    accuracy            Failure Notification Accuracy measures (Appendix A)
    troubleshooting     logging, performance counters, tracing, post mortem dump (Appendix D)
    service_node        runs one System as a web service connected over Redis
    train_and_test      end-to-end verification scenarios

The most used names are importable from the package itself:

    from fault_handling_agent import SystemNode, ObservationPoint, ConditionDetection
"""

from .accuracy import (
    failure_notification_accuracy, issuing_accuracy, measure_issuing_accuracy, notification_quality
)
from .agent_system import FaultHandlingAgent, SystemNode
from .ai_framework import (
    AIParameterizationFramework, CorrelationRuleMiner, DataMiningFunction, FilterParameterMiner,
    GuardThresholdMiner, KnowledgeBase, KnowledgeBaseHandler, OnlineRecoveryBandit, Ontology,
    SuppressionRuleMiner, TopologyAssociationMiner
)
from .information_model import (
    AlarmNotification, FailureNotification, InformationModel, ManagedObject,
    ManagementInformationModel, Notification, ServiceModel, StateNotification
)
from .models import (
    AbnormalCondition, AlarmState, AvailabilityStatus, Error, ErrorPrevalence, ExternalState,
    FaultState, FaultThread, ObservationPoint, OperationalState, RecoveryType, ReportClass,
    ServiceState, Severity, SystemFailure
)
from .oran_fm import (
    COMMON_ALARMS, AffectedObject, AlarmDefinition, AlarmType, FaultSeverity, OranAlarm,
    OranFaultManagement, antenna_line_source, common_alarm, tx_array_carrier_source
)
from .resource_model import ResourceModel
from .stereotypes import (
    BaseFilter, CompositeFilter, ConditionDetection, Correlation, CountingFilter,
    ErrorManifestation, FrequencyFilter, LeakyBucketFilter, PassThroughFilter, Recovery,
    RecoveryProcedure, Reporting, Suppression, TimeFilter
)
from .troubleshooting import (
    LogService, PerformanceCounters, TraceRecorder, post_mortem_dump, save_post_mortem_dump
)

__version__ = "1.0.0"

__all__ = [
    "AIParameterizationFramework", "AbnormalCondition", "AffectedObject", "AlarmDefinition",
    "AlarmNotification", "AlarmState", "AlarmType", "AvailabilityStatus", "BaseFilter",
    "COMMON_ALARMS", "CompositeFilter", "ConditionDetection", "Correlation", "CorrelationRuleMiner",
    "CountingFilter", "DataMiningFunction", "Error", "ErrorManifestation", "ErrorPrevalence",
    "ExternalState", "FailureNotification", "FaultHandlingAgent", "FaultSeverity", "FaultState",
    "FaultThread", "FilterParameterMiner", "FrequencyFilter", "GuardThresholdMiner",
    "InformationModel", "KnowledgeBase", "KnowledgeBaseHandler", "LeakyBucketFilter", "LogService",
    "ManagedObject", "ManagementInformationModel", "Notification", "ObservationPoint",
    "OnlineRecoveryBandit", "Ontology", "OperationalState", "OranAlarm", "OranFaultManagement",
    "PassThroughFilter", "PerformanceCounters", "Recovery", "RecoveryProcedure", "RecoveryType",
    "ReportClass", "Reporting", "ResourceModel", "ServiceModel", "ServiceState", "Severity",
    "StateNotification", "Suppression", "SuppressionRuleMiner", "SystemFailure", "SystemNode",
    "TimeFilter", "TopologyAssociationMiner", "TraceRecorder", "antenna_line_source",
    "common_alarm", "failure_notification_accuracy", "issuing_accuracy", "measure_issuing_accuracy",
    "notification_quality", "post_mortem_dump", "save_post_mortem_dump", "tx_array_carrier_source",
]
