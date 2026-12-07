# Specification Alignment

Author: Rajib Dash

This document maps the specification
[Fault Handling Agent Architecture and its Application](<FH AI Agent Architecture and Application(ML Ops).pdf>)
(98 pages) to the implementation, section by section: where each part is realized in
the source code and which tests verify it. It ends with the deviations from the
specification and the parts that are not implemented. Section 6 does the same for the
fault management part of the O-RAN management plane specification and for the design
*Alarm Raise-Cease and Reporting*.

Status legend

| Status | Meaning |
|---|---|
| Implemented | realized in code and verified by tests |
| Partly | the principle is realized; details listed under "Remarks" are not |
| Informative | explanatory text of the specification; nothing to implement |
| Not implemented | no counterpart in the code; see section 4 |

Source modules are in `src/fault_handling_agent/`, tests in `test/`.

---

## 1. Main document

### Chapter 2 - Definitions

| Section | Subject | Status | Implementation | Tests |
|---|---|---|---|---|
| 2.2.1, 2.2.2 | Abnormal Condition, Abnormal Condition Cycle | Implemented | `models.AbnormalCondition`, `stereotypes.ConditionDetection.evaluate` | `test_stereotypes`: condition detection cycle |
| 2.2.3 - 2.2.6 | Alarm, Alarm Notification, Alarm State, Alarm Type | Implemented | `models.SystemFailure`, `AlarmState`, `Reporting` (`failure_type_map`, `acknowledge`, `clear`), `information_model.AlarmNotification` | `test_stereotypes`: alarm life cycle, alarm type; `test_information_model` |
| 2.2.7, 2.2.8 | Depender, Dependee | Implemented | `SystemNode.add_dependee`, `dependees`, `dependers` | `test_system_node` |
| 2.2.9, 2.2.13, 2.2.14, 2.2.22 | Collective, Exposed, External, Internal State | Partly | External State: `models.ExternalState`; Exposed State: `SystemNode.exposed_state`, `InformationModel.exposed_state` | `test_information_model`: exposed state |
| 2.2.10 | Corrective Action | Implemented | `Reporting.corrective_actions`, `SystemFailure.corrective_action` | `test_stereotypes`, `test_bts_transport` |
| 2.2.11, 2.2.12 | Error, Error Type | Implemented | `models.Error`, `ErrorManifestation` | `test_stereotypes`: error manifestation |
| 2.2.15, 2.2.46 | Failure, System Failure | Implemented | `models.SystemFailure`, `Reporting` | `test_stereotypes`: reporting |
| 2.2.16 | Fault (active / dormant) | Implemented | `models.FaultState`, `ConditionDetection.fault_state` | `test_stereotypes` |
| 2.2.17, 2.2.19 | FH Agent, Fault Thread | Implemented | `agent_system.FaultHandlingAgent`, `models.FaultThread` | `test_fault_handling_agent` |
| 2.2.21, 2.2.25 - 2.2.28 | Information Model, MO, MIM, MIB, Notification | Implemented | `information_model.py` | `test_information_model` |
| 2.2.23, 2.2.24 | Managed System, Managing System | Implemented | `is_managed_boundary` selects Alarms and a MIM | `test_stereotypes`: report class |
| 2.2.29 | Observation Point | Implemented | `models.ObservationPoint` | all agent tests |
| 2.2.30, 2.2.31 | Payload Function, Payload Functionality | Informative | the observed System; represented by Observation Points and recovery procedures | - |
| 2.2.32 | Permanent Abnormal Condition | Implemented | filters in `stereotypes.py` | `test_filters` |
| 2.2.33, 2.2.39 | Resource Alarm, Service Alarm | Implemented | `models.ReportClass` | `test_stereotypes`, `test_fault_handling_agent`: forked thread |
| 2.2.34 - 2.2.37 | Root Fault, Root Cause Error, Secondary Fault | Implemented | `Error.is_root_cause`, `Suppression`, `Correlation` | `test_fault_handling_agent`, `test_system_node` |
| 2.2.38, 2.2.40, 2.2.41 | Service, SLA, Service Model | Implemented | `information_model.ServiceModel`, `SystemNode.signal_sla_violation` | `test_information_model`: service model |
| 2.2.42, 2.2.43 | State, State Notification | Implemented | `ExternalState`, `StateNotification` | `test_information_model` |
| 2.2.44 | Stereotype | Implemented | classes of `stereotypes.py` | `test_stereotypes` |
| 2.2.45 | System | Implemented | `agent_system.SystemNode` | `test_system_node` |

### Chapter 4 - Fault Handling Overview

| Section | Subject | Status | Implementation | Tests |
|---|---|---|---|---|
| 4.1 | Fault Handling Agent | Implemented | `FaultHandlingAgent` | `test_fault_handling_agent` |
| 4.2 | Three Universe Model; the Failure of one System is the Fault of another | Implemented | `models.py`; `SystemNode._propagate` | `test_system_node` |
| 4.3 | Distribution of fault handling functionality | Implemented | one agent per `SystemNode`; `resource_model.py`; `service_node.py` | `test_bts_transport`, CI job `docker` |

### Chapter 5 - Fault Handling Agent Architecture

| Section | Subject | Status | Implementation | Tests |
|---|---|---|---|---|
| 5.1 | Overview: order of the Stereotypes | Implemented | `FaultHandlingAgent._run_fault_thread` | `test_fault_handling_agent`: steps in order |
| 5.2 | Fault Threads, raise/clear pair | Implemented | `FaultHandlingAgent`, `FaultThread`, `thread_history` | `test_fault_handling_agent` |
| 5.2.1 | Fault Thread forks | Implemented | several detectors per Observation Point (`register_observation_point`) | `test_fault_handling_agent`: forked thread; `test_stereotypes`: independent detectors |
| 5.3 | Inter-System fault handling, super Fault Threads | Implemented | `SystemNode.add_subsystem`, `observe_subsystem_failure` | `test_system_node`: superior System |
| 5.4.1 | Condition detection, Observation Points, internal/external | Implemented | `ConditionDetection`, `ObservationPoint.is_external` | `test_stereotypes` |
| 5.4.2 | Filtering: leaking bucket, frequency, counting, time filter, combinations | Implemented | `LeakyBucketFilter`, `FrequencyFilter`, `CountingFilter`, `TimeFilter`, `CompositeFilter`, `PassThroughFilter` | `test_filters` |
| 5.4.3 | Error manifestation | Partly | `ErrorManifestation` | `test_stereotypes` |
| 5.4.4 | Suppression with rules and inverse rules | Implemented | `Suppression` (`should_suppress`, `hold`, `release_unsuppressed`) | `test_stereotypes`, `test_fault_handling_agent`: suppressed error |
| 5.4.5 | Correlation: generated Root Cause Error | Implemented | `Correlation` | `test_stereotypes`, `test_fault_handling_agent`: root cause |
| 5.4.6 | Recovery algorithm | Implemented | `Recovery.attempt_recovery`, `FaultHandlingAgent._escalate` | `test_stereotypes`, `test_fault_handling_agent`: recovery |
| 5.4.7 | Reporting: report classes, Table 2 attributes, active lists, history, event reports | Implemented | `Reporting`, `SystemFailure`, `InformationModel.subscribe` | `test_stereotypes`, `test_information_model` |
| 5.5.1 | Knowledge base, ontology, data mining, learning (general) | Implemented | `Ontology`, `KnowledgeBase`, `DataMiningFunction` | `test_ai_framework` |
| 5.5.2 | FH Agent parameterization | Implemented | `FaultHandlingAgent.apply_ai_parameters`, `AIParameterizationFramework.sync_parameters_to_agent` | `test_ai_framework` |
| 5.5.3 | AI Framework for FH Agents | Implemented | `AIParameterizationFramework` (enabled with `enable_ai=True`) | `test_ai_framework` |
| 5.5.4 | Knowledge Base and knowledge base handler | Implemented | `KnowledgeBase`, `KnowledgeBaseHandler` | `test_ai_framework`: handler |
| 5.5.5 | Data mining per sub-function | Implemented | `GuardThresholdMiner`, `FilterParameterMiner`, `SuppressionRuleMiner`, `CorrelationRuleMiner`, `OnlineRecoveryBandit`, `calibrate_timeseries_detectors` | `test_ai_framework`, `test_lstm_anomaly_detection` |
| 5.5.6 | Learning; mining that only increases knowledge | Implemented | `observe_fault_thread`, `record_condition_cycle`, `TopologyAssociationMiner` | `test_ai_framework`: experience, association |
| 5.5.7 | FH level and knowledge scope | Implemented | one Knowledge Base per System (`KnowledgeBase.system_scope`); AI is optional per System | `test_ai_framework` |
| 5.6 | Service outages: Service Failure, SLA violation | Implemented | `ReportClass.SERVICE_FAILURE`, `SystemNode.signal_sla_violation`, `ServiceModel` | `test_system_node`: SLA violation; `test_information_model` |
| 5.7.1 - 5.7.3 | State handling, External State, Table 3 | Implemented | `ExternalState`, `is_valid`, `FaultHandlingAgent._update_system_state` | `test_fault_handling_agent`: degraded; `test_system_node` |
| 5.7.4 | Relation between fault handling and state handling | Implemented | own State from Errors; Dependee State as Observation Point | `test_system_node`: dependency chain |
| 5.8 | Runtime trouble shooting | Implemented | suppression, correlation and recovery working together | `test_bts_transport` |
| 5.8.1 | Suppression along dependency chains | Implemented | `SystemNode.add_dependee`, dynamic binding rule | `test_system_node`, `test_e2e_scenarios`: alarm storm |
| 5.8.2 | Correlation of faults of connected network elements | Implemented | `Correlation`; `CorrelationRuleMiner`; `TopologyAssociationMiner` | `test_e2e_scenarios`: cable break; `test_ai_framework`: association |
| 5.9 | Recovery procedures, four main types | Implemented | `RecoveryType`, `RecoveryProcedure` | `test_stereotypes`: procedure type |
| 5.9.1 | Recovery chains | Implemented | ordered procedures per Error Type; escalation to the superior System | `test_stereotypes`: chain; `test_system_node`: superior |
| 5.9.2 | Fault coupled via recovery | Partly | can be modelled with the existing means | - |
| 5.9.3 | Assisted recovery | Implemented | `assisted_recovery_info` | `test_stereotypes`, `test_e2e_scenarios`: assisted recovery |

### Chapter 6 - Supporting Architectural Principles

| Section | Subject | Status | Implementation | Tests |
|---|---|---|---|---|
| 6.1.1 - 6.1.3 | Resource model, resource objects, resource controller | Implemented | `resource_model.ResourceModel` (a resource is a `SystemNode`) | `test_bts_transport`: resource model |
| 6.1.4 | Example on resource modelling | Informative | covered by the Appendix B example | - |
| 6.1.5 | Correlation and suppression rules based on dynamic bindings | Implemented | dynamic binding rule; `Correlation.add_rule(dependee_state=...)`; `ResourceModel.rebind` | `test_system_node`: broken connection; `test_bts_transport`: rebinding |
| 6.2 | Unified and FCAPS common modelling: one Information Model | Implemented | one `InformationModel` per `SystemNode` | `test_information_model` |

## 2. Appendices

| Appendix | Subject | Status | Implementation | Tests |
|---|---|---|---|---|
| A, Req_1 | Information Model for observation and control | Implemented | `InformationModel`, `ManagedObject` | `test_information_model` |
| A, Req_2 | Notifications on change of operational and fault state | Implemented | `SystemNode._propagate`, `StateNotification`, `FailureNotification`, `AlarmNotification` | `test_information_model` |
| A, Req_3 | Solicited access to the dynamic status | Implemented | `InformationModel.read`, `SystemNode.exposed_state` | `test_information_model` |
| A, Req_4 | One single consistent Information Model | Implemented | exactly one model per `SystemNode` | `test_information_model` |
| A, Req_5 | Exposed State on all granularity levels | Implemented | `SystemNode.exposed_state` (includes sub-Systems), `ResourceModel.exposed_state` | `test_information_model`, `test_bts_transport` |
| A, Req_6 | Own fault handling logic per System for highest accuracy | Implemented | one FH Agent per System | `test_bts_transport` |
| A II.b | Failure Notification Accuracy: NA, Qn, As | Implemented | `accuracy.py` | `test_accuracy`, `test_bts_transport` |
| B | Base station transport: resource model, alarm storm scenario, tentative solution, Service Alarms | Implemented | `bts_transport.py` | `test_bts_transport`, `test_e2e_scenarios` |
| C | Golden rules | Implemented | lowest level handling (agent per resource); "an MO for every Alarm" (`SystemNode._notify_failure`); unified State (`ExternalState` for every System) | `test_information_model`: MO for every alarm |
| D.I | Logging | Implemented | `troubleshooting.LogService` | `test_troubleshooting` |
| D.II | Performance monitoring | Partly | `troubleshooting.PerformanceCounters` | `test_troubleshooting` |
| D.III | Tracing: state variables and events | Partly | `troubleshooting.TraceRecorder` | `test_troubleshooting` |
| D.IV | Post mortem dump | Partly | `troubleshooting.post_mortem_dump` | `test_troubleshooting` |
| D.V | Debug | Not implemented | - | - |
| E | UML model | Implemented | the packages of the UML model correspond to the modules: System -> `agent_system.py`, System State -> `models.py`, Information Model -> `information_model.py`, FH Agent -> `stereotypes.py` + `agent_system.py` | - |

## 3. Deviations from the specification

| # | Topic | Specification | Implementation | Reason |
|---|---|---|---|---|
| 1 | Failure Notification Quality Qn (Appendix A) | first factor printed as In / Iin | implemented as Iin / In | Iin can never exceed In, so In / Iin is 1 or more, which contradicts the stated range 0..1. The share of entities that are in the Information Model is Iin / In. |
| 2 | Order of suppression and correlation (Appendix E: steps 4a and 4b in arbitrary order) | either order | suppression first, then correlation | a suppressed Error must not take part in a correlation pattern |
| 3 | Reports on change only | not stated explicitly | a report is issued only when a Failure is raised or ceased; a cease is never issued for a Failure that was not raised | needed for the notification accuracy of Appendix A |
| 4 | Time filter reset | "reset when the Abnormal Condition on the input is reset" (text); the figure also shows a reset filter time | reset at once by default; optional `reset_duration_sec` | covers both the text and the figure |
| 5 | Applying learned parameters | the data mining functions "notify the sub-function instances" | learning is automatic; the parameters are pushed with `apply_ai_parameters()` | keeps the moment at which the agent's behaviour changes under control |
| 6 | Service degraded during a cascade (Appendix B) | not addressed | the "some Dependees disabled" condition can have a filter (`degraded_filter`) | avoids a transient "Degraded" Alarm when all Dependees fail one after the other |

## 4. Not implemented

| Topic | Specification | Remark |
|---|---|---|
| Internal State and Collective State as explicit entities | 2.2.9, 2.2.22, 5.7.2 | only the External State and the Exposed State are modelled; the Internal State is whatever the objects hold |
| Isolation of a Fault and flagging of unreliable data | 5.4.3 | error manifestation creates and ceases Errors; it does not act on Payload Functions |
| Suppression based on the dynamic pattern of Errors over a time period | 5.4.4 | suppression rules look at which controlling Errors are prevalent, not at their history |
| Conclusion step with "try-out" on existing knowledge | 5.5.1.2 | the conclusion step checks support thresholds; the specification marks rule/fact generation as "to be developed further" |
| Data mining for the reporting function | 5.5.5 | no parameters of reporting are mined |
| Administrative state, usage state | 5.7.3 | the specification leaves them optional |
| Management operations on Managed Objects (create, set, actions), CM and PM services | 6.1, 6.2 | Managed Objects expose attributes and relations; they are read-only for the environment |
| Performance monitoring as a management service (3GPP TS 32.412) | D.II | only the counters of the FH Agent itself |
| Tracing of instructions, code lines and protocol messages; stack snapshots | D.III | only state variables and events of the fault handling |
| Memory image dump at a crash | D.IV | the dump is a snapshot of the fault handling state, taken on request |
| Debug support (manipulating execution and messages) | D.V | outside the scope of a fault handling library |
| The wider ML vision of `ML_Architecture_Design.md` | - | see the implementation status table in that document |

## 5. How the alignment was verified

* Every row with the status "Implemented" has at least one test; run them with
  `python run_tests.py` and see [reports/TEST_REPORT.md](../reports/TEST_REPORT.md).
* The scenarios of the specification are reproduced as tests: raise and clear Fault
  Threads and the correlation to a Root Cause Error (the mechanisms of Figure 13) in
  `test_fault_handling_agent.py`; a dependency chain (Figure 37) and a device
  controller with a failing HW device (Figure 41) in `test_system_node.py`; the cable
  break (Figure 38) in `test_e2e_scenarios.py` and `test_ai_framework.py`; and the base
  station alarm storm (Appendix B) in `test_bts_transport.py`.

## 6. O-RAN fault management

Sources: [O-RAN.WG4.TS.MP.0-R005-v22.00](O-RAN.WG4.TS.MP.0-R005-v22.00.pdf) (clause 11
"Fault management", Annex A "Common alarm definition", Annex D.2.5 YANG module
o-ran-fm, and the fault management statements of clauses 9.1.1 and 19.8) and
[Alarm Raise-Cease and Reporting](<Alarm Raise-Cease and Reporting.pdf>).
Everything is implemented in `oran_fm.py` and verified by `test_oran_fm.py` (47 tests)
and the scenario `test_oran_alarm_raise_cease_and_reporting` (`test_e2e_scenarios.py`).
The design is described in [ARCHITECTURE.md](ARCHITECTURE.md), section 16.

### 6.1 Mapping

| Source | Subject | Status | Implementation | Tests (`test_oran_fm`) |
|---|---|---|---|---|
| Alarm PDF | FH Agent with all Stereotypes per system function | Implemented | a `SystemNode` per system function | `test_fault_that_the_system_function_recovers_from_raises_no_alarm`, `test_secondary_fault_is_suppressed_and_only_the_root_cause_is_alarmed` |
| Alarm PDF | Reports of the system functions are Observation Points of fault management | Implemented | `OranFaultManagement.supervise`, `SystemNode.observe_subsystem_failure` | `test_failure_of_a_system_function_is_mapped_to_an_alarm_and_ceases_with_it` |
| Alarm PDF | Error manifestation "mapping of alarm" | Implemented | `OranFaultManagement._on_failure_notification`, `AlarmDefinition` | `test_alarm_severity_follows_the_impact_of_the_failure`, `test_alarm_carries_the_text_and_repair_action_of_its_definition`, `test_report_without_an_alarm_definition_is_not_an_o_ran_alarm` |
| Alarm PDF | Reporting: alarm list towards the O-RU Controller | Implemented | `active_alarms`, `subscribe`, `attach_controller` | `test_alarm_is_a_fault_for_the_controller_that_it_handles_on_its_level` |
| 11.1 | active-alarm-list: raised alarms added, cleared alarms removed | Implemented | `raise_alarm`, `clear_alarm`, `get_active_alarm_list` | `test_raised_alarm_is_listed_until_it_is_cleared_and_then_kept_as_history` |
| 11.1 | Alarms of severity WARNING excluded from the lists | Implemented | `raise_alarm`, `_clear` | `test_warning_is_notified_but_never_kept_in_an_alarm_list`, `test_warning_and_listed_severities_replace_each_other` |
| 11.1, 11.2 | Deleting the fault-source removes its alarms; counts as clearing and is notified | Implemented | `delete_fault_source`, `SystemNode.remove_subsystem` | `test_deleting_a_fault_source_clears_its_alarms_and_notifies`, `test_deleting_a_supervised_fault_source_ends_its_supervision` |
| 11.1, 11.3 | Client reads the active-alarm-list after subscribing | Implemented | `get_active_alarm_list`, `attach_controller` | `test_subscriber_is_only_told_about_changes_and_reads_the_list_for_the_rest`, `test_controller_learns_an_alarm_that_was_active_before_it_subscribed` |
| 11.2 | `<alarm-notif>` only for new and for cancelled alarms | Implemented | `_notify`, `notification_log` | `test_raising_an_active_alarm_again_changes_nothing`, `test_clearing_an_alarm_that_is_not_active_changes_nothing` |
| 11.3 | Subscription with a filter on fault-severity; terminating a subscription | Partly | `subscribe`, `unsubscribe` | `test_subscription_can_filter_the_notifications_by_severity`, `test_terminated_subscription_receives_no_further_notifications` |
| 11.4 | fault-source; alarms with other fault-id or fault-source are independent | Implemented | `OranAlarm.identity` | `test_alarms_with_another_fault_id_or_fault_source_are_independent`, `test_same_type_of_failure_of_two_sources_gives_two_alarms_with_the_same_fault_id` |
| 11.4 | Change of severity: add the new alarm, clear the previous one, notify both | Implemented | `raise_alarm` | `test_change_of_severity_adds_the_new_alarm_and_clears_the_previous_one`, `test_change_of_severity_does_not_interrupt_the_fault_for_the_controller` |
| 11.4 | fault-id ranges: common ids, vendor specific [1000 .. 65535] | Implemented | `AlarmDefinition.is_vendor_specific`, `MAX_FAULT_ID` | `test_fault_id_must_fit_into_16_bits`, `test_fault_ids_from_1000_are_vendor_specific` |
| 11.4 | affected-objects | Implemented | `AffectedObject`; filled from the related entities of the report | `test_alarm_reports_the_optional_leafs_that_are_set` |
| 11.5, 18 | Alarm notification to an Event-Collector (configured subscription) | Not implemented | - | - |
| 11.6 | Optional historical-alarm-list with ageing | Implemented | `get_historical_alarm_list`, `max_historical_alarms` | `test_historical_alarm_list_is_an_optional_feature`, `test_historical_alarm_list_ages_out_the_oldest_entries` |
| 9.1.1 | Reading the alarms of one severity (filtered get) | Partly | `get_active_alarm_list(severities)` | `test_active_alarm_list_can_be_read_filtered_by_severity` |
| 19.8 | Shared O-RU: any client can read the list and subscribe | Implemented | several subscriptions | `test_every_client_of_a_shared_o_ru_sees_the_same_alarms` |
| Annex A.1 | Mandatory fields of alarm-notif | Implemented | `OranAlarm`, `OranAlarm.to_dict` | `test_alarm_always_has_the_five_mandatory_leafs` |
| Annex A.1 | No unreasonably fast toggling of alarms (time filtering) | Implemented | `supervise(filter_obj=...)`, `OranFaultManagement.poll` | `test_filter_keeps_an_alarm_from_toggling` |
| Annex A.1 | Alarms that are not applicable are not reported | Implemented | only supervised failures with an alarm definition become alarms | `test_report_without_an_alarm_definition_is_not_an_o_ran_alarm` |
| Annex A.1 | Fault source names: elements of the data model, antenna line, tx array carrier per antenna line | Partly | `FAULT_SOURCE_ELEMENTS`, `antenna_line_source`, `tx_array_carrier_source` | `test_fault_sources_outside_the_o_ru_have_a_predefined_name` |
| Annex A.1 | Client recovery action "Reset" | Implemented | a recovery procedure of the Controller's FH Agent | `test_controller_can_recover_from_an_alarm_by_resetting_the_o_ru` |
| Annex A | Common alarm table, fault-id 1 to 45: name, source, severity, alarm type | Partly | `COMMON_ALARMS`, `common_alarm`, `AlarmDefinition.severity_for` | `test_common_alarm_table_holds_the_alarms_of_annex_a`, `test_alarm_is_reported_with_a_severity_its_definition_allows`, `test_lost_odu_supervision_is_reported_per_supervision_session` |
| Annex D.2.5 | YANG module o-ran-fm: leafs of the alarm lists and of alarm-notif | Partly | `OranAlarm.to_dict` (leaf names and values) | `test_alarm_always_has_the_five_mandatory_leafs`, `test_alarm_reports_the_optional_leafs_that_are_set` |

Three methods were added to the core for this part, without changing existing
behaviour: `BaseFilter.force_reset`, `FaultHandlingAgent.retire_observation_point` and
`SystemNode.stop_observing_subsystem_failure` / `remove_subsystem`
(tests in `test_filters.py` and `test_system_node.py`).

### 6.2 Interpretations

| # | Topic | Specification | Implementation | Reason |
|---|---|---|---|---|
| 1 | Notification of WARNING | WARNING alarms are excluded from both lists (11.1); a notification is sent when an alarm is added to or removed from the active-alarm-list (11.2); the subscription example filters on severity (11.3) | a WARNING is notified when raised and when cleared, and is in no list | otherwise a WARNING would never be visible to a client; to be confirmed |
| 2 | Severity not allowed by the alarm definition | Annex A lists the severities per alarm | the closest listed severity is used, of two equally close ones the more severe | a report always leads to an alarm that conforms to the table |
| 3 | Severity of a mapped alarm | Annex A gives conditions per severity | CRITICAL if the failure makes the source unusable, MINOR if it still works, MAJOR otherwise | the report of an FH Agent carries the impact, not the O-RAN severity |
| 4 | Ageing of the historical-alarm-list | left to the vendor (11.6) | the oldest entries are removed when a maximum number is reached | simplest bounded behaviour |

### 6.3 Not implemented

| Topic | Specification | Remark |
|---|---|---|
| NETCONF protocol, YANG/XML encoding, XPath and subtree filters | 9, 11.3, Annex D | alarms are Python objects; subscribing and reading are method calls |
| Configured subscriptions towards an Event-Collector | 11.5, 18 | only the subscription of a client session is modelled |
| Start and cancel conditions, filter times and informative actions of the common alarms | Annex A | `COMMON_ALARMS` holds fault-id, name, source, severities and alarm type; detection is hardware specific and has to be connected by the integrator |
| Dependence of alarms on optional features (fault-id 24, 35) | Annex A, notes 3 and 4 | not checked |
| Validation of the fault-source against the data model | 11.4, Annex A.1 | the fault-source is free text |
| Persistence of the historical-alarm-list over a reset | 11.6 | left to the vendor by the specification; kept in memory here |
| All other clauses of the O-RAN specification | - | only fault management is in scope |
