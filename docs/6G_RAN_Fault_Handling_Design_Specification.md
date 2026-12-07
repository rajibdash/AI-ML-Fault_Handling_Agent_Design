# Fault Handling AI Agent Architecture and its Application

```text

A functional and conceptual analysis of the autonomy of Fault Handling Domain in RAN.
A thoughtful analysis to offer a fully autonomous future network to operator.
Also a needful consideration of what will be recovery process when any of the
ai agent/sub-agent fails to handle a identified major/minor fault, when all types of
faults (HW or Service/SW) span across the layers and supported by agent actions.
Here, not to confuse between Fault Handling and Fault Management!
Also, prediction of fault (before event occurence) and real-time fault (while events reported)
handling by agents are two different views.

```

> **Implementation.** The architecture described in this document is implemented in the Python
> package `fault_handling_agent` (see the [README](../README.md)). The section
> [Implementation Reference](#implementation-reference) at the end of this document tells where each
> chapter is realized in the code; [ARCHITECTURE.md](ARCHITECTURE.md) explains the implementation
> with diagrams and [SPEC_ALIGNMENT.md](SPEC_ALIGNMENT.md) gives the complete mapping with tests.

## 1 Introduction

### 1.1 The Fault Handling Problem as background
Every CSP spends a huge effort on their main assets, the network infrastructure (including its management), both on operational cost and as an investment. 
That infrastructure is the ultimate means that allow for beneficial production of services, where the profit for the service provider is to be found. 
Consequently, it is of highest importance that the network is fully operational 24/7, and capable of —in every single point of time —to produce active 
services and fulfil associated SLAs to as big extent as possible.

Contemporary network infrastructures are complexes entities. Likewise, are the operational processes surrounding them, and the cost for keeping the network up 
and running is constantly increasing. That is the major Fault handling problem: Cost for maintaining the network has reached a level where the margin per produced 
service is too small to allow for a sustainable operation of a communication service provider. 

From a service provider's perspective, a HA (high availability) network infrastructure is highly desired. The ultimate goal is a network that will always perform 
as expected, and without any operational concern at all.

To meet that desire, the network infrastructure needs to be highly automated in configuration and—in the context of this document—identification of, and recovery from, 
any thinkable Fault that may occur within the network itself, as well as in the network surroundings.

### 1.2 Document Scope
The subject of fault handling is in this document extended beyond the traditional management systems, and the overall idea is to promote a design where operational problems 
(due to anomalies in the network or its operational surroundings) are solved as close to their root as possible. Therefore, the functionality defined in this document is intended 
to be deployed all over a complex System, not only in the management nodes. As a consequence, it is judged to be beneficial from a pedagogical perspective to generally denote 
the functionality as **fault handling**, instead of **fault management** which is essentially the main stream denomination of the described functionality.

Here this document describes a meta-architecture for fault handling that includes:
* **A generic functional architectural pattern** for a logical Fault Handling Agent consisting of Stereotyped sub-functions and how they interconnect and cooperate to jointly process specific Faults.
* **The general principles** for how the Fault Handling Agent will be instantiated over a System of inter-related sub-Systems, each with its associated fault handling functionality, for the purpose of distributed realization.
* **The principles for "runtime" troubleshooting** as the logic of the Fault Handling Agent that deals with:
  * Association of Service Alarms with related Resource Alarms for the purpose of understanding why Services fails, and
  * The advanced correlation and suppression functionality that are capable of "creating" unknown Root Fault based on observed state and fault patterns.
* **Scope and logics of recovery procedures** i.e., back to normal operation.

#### 1.2.1 Notes on Application of Principles
The fault handling functionality defined in this document is of general applicability, but is designed in the realm of networking. It lends itself perfectly well both to network inherent control plane functionality, 
like internal fault detection and recovery, and also as a pattern for realization of management functionality. The latter could be exemplified by different fault management related toolboxes, alarm correlation functions, 
and SON functions, where the recovery logic is hosted by management systems.

Furthermore, the principles are designed for, and aim to guide realization of fault handling functionality that supports the normal operation of a system, i.e. the faults detected and processed by the fault handling 
functionality is part of the normal operational circumstances for the system. Focus is on handling of these "normal" faults and maintaining service delivery at highest possible level for as long time as possible. 
This includes the runtime troubleshooting logic.

Additionally, there are functions designed to support, not primarily the operator, but also product vendors' specialists in troubleshooting and repair activities. 
These are also runtime functions of a system, but with the purpose to generate detailed information that is accurate enough to:
1. Finding Faults of HW that are subject for repair.
2. Finding design flaws that disturbs network operation.

The functions of the Fault Handling Agent may be applied as traditionally and fairly statically parameterized (possibly via management interfaces) functions, 
but also in an automated and highly dynamic context of intelligent control of their specific behaviour.

### 1.3 Purpose
The defined meta-architecture and associated architectural principles described in this document can find different use in the system development process:
* Support of design of distributed solutions for fault handling in high availability and resilient systems, with the ultimate goal of designing a self-healing network system.
* Support of an accurate fault management view of any managed network System to allow for highly efficient FM procedures in operator context.
* A means for functional and logical analysis of fault handling functionality in any system scope.

### 1.4 Intended Audience
* System engineers, Stakeholders, AI/ML Engineer, Software Designers

### 1.5 Readers Guidelines and Document Structure
The Executive Summary aims to give a rough overview and initial understanding of the fundamental concepts and give a glimpse of the idea behind. 
It presents a highly simplified view and a lot of details and formality are left out. Still, it is advised that the reader spend some effort on 
understanding the section, before taking on the main documents.

Chapters 4 and 5 establish a structured approach for a solution to the fault handling problem. It shall be read as a more or less formal specification of 
an architecture pattern for realization of fault handling functionality in terms of distributed Fault Handling Agents, and how it can be applied.

Chapter 6 elaborates on architectural pattern and principles that are required for a realization of good working fault handling functionality.

Chapter 2 lists and explains terms with a specific meaning in this document. When used throughout the document, these terms are spelled with capital first letter when the specific meaning of chapter 2 is to be applied, and small caps when a native English meaning is to be applied.

Chapter 3 provides selected sources of inspiration in the work of establishing the meta-architecture presented in this document, and its application. Moreover, the chapter lists sources of formal definitions that are employed in this document.

---

## 2 Definitions

### 2.1 Acronyms
* **AIS**: Alarm Indication Signal
* **CRC**: Cyclic Redundancy Check
* **DC**: Data Centre
* **FCAPS**: Fault, Configuration, Accounting, Performance, and Security management
* **FHA / FH Agent**: Fault Handling Agent
* **FM**: Fault Management
* **HA**: High Availability
* **LOS**: Loss Of Signal
* **MO**: Managed Object
* **MIB**: Management Information Base
* **MIM**: Management Information Model
* **NFVI**: Network Function Virtualization Infrastructure
* **NFVO**: Network Function Virtualization Orchestration
* **VNFM**: Network Function Virtualization Manager
* **NE**: Network Element
* **NS**: Network Service
* **RC**: Resource Controller
* **SBA**: Service Based Architecture
* **SCTP**: Stream Control Transmission Protocol
* **SLA**: Service Level Agreement
* **SLI**: Service Level Indicators
* **TMN**: Telecom Management Network
* **VIM**: Virtual Infrastructure Manager

### 2.2 Terminology

#### 2.2.1 Abnormal Condition
An Abnormal Condition is a deviation from defined "normal" characteristics or behaviour of an Observation Point. In some context, e.g., in transport chipsets, this is called an anomaly. 
The Abnormal Condition is the representation of a state that is considered as an anomaly of an Observation Point.

#### 2.2.2 Abnormal Condition Cycle
When a Fault detected at an Observation Point goes from dormant to active, the corresponding Abnormal Condition is generated by the observing function, the Abnormal Condition is said to be set. 
When the Fault goes back from being active to become dormant, the Abnormal Condition will be reset. The set of an Abnormal Condition followed by a reset of the same is defined as an Abnormal Condition Cycle.

#### 2.2.3 Alarm
An Alarm is an information entity that provides information that a Managing System may need to act upon pertaining to the overall operational condition of a System or the level of service provided by the System. 
The Alarm contains information about a semi-permanent system disturbance condition, i.e., about a resource/function/service that does not work as expected. 

What is an Alarm?
An Alarm is a specialization of the System Failure applicable in the case when the client System is a Managing System. An Alarm has a number of attributes, of which Alarm Type, MO reference, and Alarm State are mandatory.

#### 2.2.4 Alarm Notification
An Alarm Notification is issued from a Managed System to a Managing System when an Alarm state has changed. When the Alarm state becomes raised, a corresponding raise Alarm Notification will be issued, 
and when the Alarm state becomes ceased, a cease Alarm Notification will be issued.

#### 2.2.5 Alarm State
The Alarm State has the value set of "raised", "ceased", "acknowledged", and "cleared", and indicates where in the Alarm life cycle a specific Alarm instance is. 
In the Managed System an Alarm will become raised when the corresponding disturbance occur, and will be so until the disturbance disappears, when the state becomes ceased. 
In the Managing System on the other hand, the Alarm begins in the state raised, waiting for acknowledgement from the operator or an Alarm cease notification from the Managed System.

#### 2.2.6 Alarm Type
Alarm Type is an attribute of an Alarm and qualifies the Alarm with information about what disturbance that caused the System to Raise the Alarm. Alarm type has values typical to e.g. "Board HW failure", or "Cabinet temperature too high". 
Alarm Type is a specialization of the Error Type attribute, applicable when the client System is a Managing System.

#### 2.2.7 Depender
The Depender is a role and represents the single party of the dependency relation between two entities that "depends on something".

#### 2.2.8 Dependee
The Dependee is a role and represents the single party of the dependency relation between two entities that "something depends on".

#### 2.2.9 Collective State
The Collective State of a System controls—for each point in time—the System's behaviour on each stimulus allowed for that Collective State. 
The Collective State consists of all dynamic information of the System. It is the union of Internal State and Exposed State.

#### 2.2.10 Corrective Action
For each Alarm ideally there should be one (1) Corrective Action that unambiguously identifies the actions needed to:
* **For Failure Alarms**: recover from the System Failure, potentially via a repair ticketing system.
* **For Service Alarm**: limit the consequences of the Service Failure, by engaging the service management level procedures at the operator.

#### 2.2.11 Error
When an (Permanent) Abnormal Condition affects a System's Payload Functionality in a way so that the procedures and tasks carried out by the System deviate from anticipated correct behavior, 
or/and when a discrepancy between wanted Collective State and the actual Collective State is observed, an Error is at hand. An Error is the System's internal manifestation of a Fault and may 
lead to a consecutive Failure. The Error is a structured set of information containing Error Type, state (prevalent, not prevalent), failed resource/component/function instance, and time of appearance.

#### 2.2.12 Error Type
Error Type is an information entity that qualifies an Error with the cause. Its purpose is to reflect the instance agnostic, function/resource related aspects of an Error (informing "why" a component of the System has failed, not "which" component instance).

#### 2.2.13 Exposed State
A sub-set of the information that constitutes the Collective State is visible (explicitly as information entities of the Information Model, or implicitly by being aggregated by those information entities). These will together be referred to as the Exposed State of the System.

#### 2.2.14 External State
Synonym to State.

#### 2.2.15 Failure
The event when a Fault terminates the ability for a System to behave as expected, as observed in the System's environment. After a Failure, the System that has failed cannot be regarded as able to perform as required, i.e. deliver its Service. 
After a Failure, the state of the System is not operational until a recovery procedure brings it back.

#### 2.2.16 Fault
A Fault is the reason for an Error, is a characteristic of a Payload Function, and is inherent of the behaviour of an Observation Point. As long as the Observation Point behaves as expected, 
the Fault is said to be 'dormant', and when the Observation Point exposes any misbehaviour, the Fault is activated.

#### 2.2.17 Fault Handling Agent (FHA / FH Agent)
A FH Agent is a functional archetype supporting the run-time processes needed to deal with Faults, Errors, and Failure, and recovery from the same. 
It defines a set of Stereotype functions with different responsibility in the overall task of fault handling: condition detection, filter, error manifestation, correlation, suppression, recovery, and reporting.

#### 2.2.18 Fault Management
Fault Management denotes functionality that could be analyzed and designed following the pattern of a FHA, and to be applied in a management context.

#### 2.2.19 Fault Thread
The consecutive processing steps as carried out by the FH Agent's sub functions starting Fault activation or when a Fault becomes dormant or disappears. A Fault Thread typically starts when an Observation Point changes its state value.

#### 2.2.20 High Availability (HA)
A System has the characteristics of being HA if it is designed to maintain Service provisioning also during System Failure.

#### 2.2.21 Information Model
An Information Model is an abstraction of information available on a System's border for use and interpretation by any external System. It provides means for unambiguous references to individual information entities available at the Systems' border.

#### 2.2.22 Internal State
The Internal State is the set of all dynamic data maintained internally by the System that is not exposed or visible to the environment.

#### 2.2.23 Managed System
A System with a specific purpose of providing value for the System's owner/user. A Managed System typically contains Payload Functionality along with platform and management agents.

#### 2.2.24 Managing System
A System with the specific purpose of supporting the operational procedures as conducted by a human being and targeting another System, the Managed System.

#### 2.2.25 Managed Object (MO)
A Managed Object is the manager's view of a resource that is subject to management, such as a layer entity, a connection, or an item of physical communications equipment. It is defined in terms of attributes, operations, notifications, and relationships.

#### 2.2.26 Management Information Model (MIM)
A Management Information Model is a collective model describing Managed Object classes and their properties that are independent of any management protocol or bearer of those and useful to describe information exchanged across all interfaces.

#### 2.2.27 Management Information Base (MIB)
A Management Information Base is the set of MO instances and their attribute values as provided by a Managed System at a certain occasion.

#### 2.2.28 Notification
A Notification is a communication entity used to convey information between two peers, agnostic to semantics but concerning syntax.

#### 2.2.29 Observation Point
Observation Point is the generic term for the source of information where a FH Agent may observe an Abnormal Condition (e.g., a SW interface, a HW register, a transmission link element, etc.).

#### 2.2.30 Payload Function
An individual function/resource of a System that is designed to be part of fulfilling the overall purpose with the System.

#### 2.2.31 Payload Functionality
The set of all Payload Functions associated with a specific System.

#### 2.2.32 Permanent Abnormal Condition
An Abnormal Condition is considered as permanent when it exhibits a dynamic behaviour so it cannot uphold its required functionality or performance, and that this situation most likely will not disappear without manual or automatic action from outside the System.

#### 2.2.33 Resource Alarm
If the Alarm corresponds to a system disturbance that needs recovery, automatic (e.g., redundancy switchover) or manual (i.e., repair), it is defined as a Resource Alarm.

#### 2.2.34 Root Fault / Root Cause
Root Fault is the activated Fault that by the FH Agent of a System is judged to be the Fault, among several related Faults activated within a limited time frame, which shall be corrected to recover from, or avoid a Failure.

#### 2.2.36 Root Cause Error
An Error that is the consequence of a Root Fault.

#### 2.2.37 Secondary Fault
Secondary Faults are Faults that appear in a System as consequences of other Faults of the same System and of whom corrections will not lead to system recovery. Secondary Faults shall normally not lead to issuing of Alarms/System Failures.

#### 2.2.38 Service
A Service exists in the relation of a consumer System and a producer System. When the producer System's functionality is exercised for the benefit of the consumer System, it produces a value for the consumer System that is referred to as a Service instance.

#### 2.2.39 Service Alarm
A Service Alarm represents a disturbance in the ability to preserve expected service level, informing the service management function of the operator that the System currently is unable to fulfill agreed service levels to its customers.

#### 2.2.40 Service Level Agreement (SLA)
An SLA exists in the context of Service delivery. It states what the consumer System can expect from a service provider and binds the provider System to deliver its service according to the agreement.

#### 2.2.41 Service Model
A Service Model is a description of a single Service instance, as produced by a producing System for the benefit of a consuming System, used for accessing and supervising the Service Instance.

#### 2.2.42 State
State is an information entity associated with a System and describes the System's overall operational status.

#### 2.2.43 State Notification
A Notification issued by a System when the State of the System has changed.

#### 2.2.44 Stereotype
Templates for functional specifications where each will be instantiated to a specific realization.

#### 2.2.45 System
Any delimited set of instantiated functionalities and/or resources with a specified behaviour that is observable by other Systems.

#### 2.2.46 System Failure
A System Failure is an information entity that is instantiated as a consequence of a Failure, is part of a System's Exposed State, and is used to catch the characteristics of the associated Failure.

## 4 Fault Handling Overview

Every system of consideration may have associated fault handling functions, either inherent by the system's functionality itself, or explicitly designed as an "addition" to the Payload Functionality of the system. The overall duty for the fault handling functionality in relation to its comprising System is to observe the operation of the Payload Functionality, identify anomalies, try to recover Payload Functions, and if that fails, "ask for help" by informing the surroundings by means of the System Failure.

A System could be of any shape: from a small SW procedure or a HW chip, via a sub-system of a network node and the network node itself, to management systems and entire networks. Note that also a human operator personnel or an operational process is considered a System in this aspect.

### 4.1 Fault Handling Agent
This document defines a logical Fault Handling Agent (FHA), with the purpose of being the means for a structural approach to the design of high-quality fault handling logic in a System context. The presence of a complete FH Agent in a System context is a major prerequisite for a System being categorized as HA.

The FH Agent acts with the goal to maintain the operational status of the System. If that fails, the Agent has the responsibility of reporting a System Failure to the System's environment. Fault handling functions generally are part of the control plane. However, in a chain of interconnected Systems with associated FH Agents, at certain points, FH Agents realize Fault Management procedures supporting manual operational processes.

### 4.2 The Three Universe Model
Adapted from the original four-universe model, the Three Universe Model establishes the fundamental domains where fault processing takes place:

1. **Resource Universe**: Where Faults appear as a consequence of anomalies in a resource (logical or physical).
2. **Logical Universe**: Where aspects of the System's logics and how it is affected by Faults are modelled. It owns the internal state and focuses on discrepancies between actual and wanted state.
3. **External Universe**: Where the purpose and usage of the System are modelled and where consumers observe the State of the producer and perceive Service benefits.

The same pattern applies recursively for the consumer System: the Failure of one System becomes the Fault for another, creating an overall fault propagation chain based on inter-system dependencies.

### 4.3 Distribution of Fault Handling Functionality
Along with increased complexity, fault handling functionality must be distributed over different sub-Systems instead of remaining as a centralized block. Rationales include:
* **Divide-and-Conquer**: Creates small, understandable pieces of fault handling problems.
* **Fast Recovery**: Centralized recovery adds control loop delays, whereas distributed loops execute much faster.
* **Reliable Sub-Services**: Local recovery enables maintained Service on higher levels of the overall System.
* **Dynamic Scope**: Control rules remain simple and only grasp over immediate neighbouring systems.

---

## 5 Fault Handling Agent Architecture

### 5.1 Overview
The fault handling functionality of every possible System can be divided into generic sub-functions of an FH Agent. For every Fault, a specific set of sub-functions may be applied, processing the Fault along a **Fault Thread**.

```
   [ Observation Points ]
             |
             v
   [ Condition Detection ]
             |
             v
        [ Filtering ]
             |
             v
   [ Error Manifestation ] <----> [ State Handling ]
             |
      +------+------+
      |             |
      v             v
[ Suppression ] [ Correlation ]
      |             |
      +------+------+
             |
             +---> [ Recovery ] (Internal Local Reconfiguration)
             |
             v
       [ Reporting ] ------> [ System Failure / Alarms to Environment ]
```

* **Condition Detection**: Creates Abnormal Conditions based on indications at the Observation Points.
* **Filtering**: Stabilizes fluctuating metrics into Permanent Abnormal Conditions.
* **Error Manifestation**: Updates the System's internal dynamic state to reflect an erroneous state.
* **Suppression / Correlation**: Identifies the Root Cause. Suppression gates dependent errors; Correlation aggregates multiple errors into a single Root Cause Error token.
* **Recovery**: Initiates local actions (reconfiguration, resets) to isolate/remove the fault.
* **Reporting**: Converts remaining unrecovered Errors into System Failures or Alarms.

### 5.2 Fault Threads
A Fault Thread is the ordered set of consecutive processing steps following a specific event (e.g., fault activation or deactivation). Threads normally appear in a raise/clear pair. 
When a Fault is activated, a raise Fault Thread is started; when it becomes dormant, a clear Fault Thread is started.

#### 5.2.1 Fault Thread Forks
A single observed Abnormal Condition may need to be processed by several Fault Threads with different outcomes (e.g., when both a Resource Alarm and a Service Alarm are derived from the same condition). 
Branching typically happens early at the condition detection stage to allow tailored filtering and processing for each path.

### 5.3 Inter-System Fault Handling
Systems are hierarchically structured as a System-of-Systems. The FH Agent of a sub-System strives to solve problems internally. If it fails, it issues a System Failure to its external environment. 
A superior or dependent System treats this System Failure as an active Fault at an external Observation Point, triggering its own higher-level FH loop. 
This chains local loops into a "super Fault Thread" traversing multiple boundaries.

### 5.4 Functional Stereotypes of the FH Agent Architecture

#### 5.4.1 Condition Detection and Observation Points
Condition detection analyzes the behavior of an Observation Point against a guard criterion. If broken, it sets the Fault state to active and generates an Abnormal Condition containing 
resource type and instance definitions. When normal behavior returns, the condition is withdrawn.

Observation Points are classified as:
* **System Internal**: Internal SW interfaces, HW registers, assertion checks, or timeouts.
* **System External**: Visible information entities of a target Dependee System provided over a Service Model or MIM (Management Information Model).

#### 5.4.2 Filtering
Filters smooth out transient or oscillating faults to produce a stable Permanent Abnormal Condition. Basic models include:
* **Leaking Bucket Filter**: Monitors time density/burst size; triggers when a bucket reaches a raise threshold.
* **Frequency Filter**: Evaluates conditions per second.
* **Counting Filter**: Triggers on a fixed threshold of occurrences; requires external reset.
* **Time Filter**: Triggers when an Abnormal Condition cycle persists uninterrupted for a specific duration (most common).

#### 5.4.3 Error Manifestation
Brings the System into a formal erroneous state, generating an internal structured information entity (Error Type, failed entity instance, timestamp). It acts to contain the fault, isolating data pipelines or flagging internal structures as unreliable to prevent ripple effects.

#### 5.4.4 Suppression
The suppression function uses controlling input Errors to open or close a gating function for an object Error path. If the dynamic pattern of controlling errors matches predefined **suppression rules**, the target object error is blocked from propagating further.

#### 5.4.5 Correlation
Correlation processes a set of input Errors against dynamic **correlation rules**. Instead of gating a path, it suppresses the individual inputs and synthesizes a completely new Root Cause Error. This is crucial for navigating "silent faults" or translating low-level anomalies into actionable system-level error models.

#### 5.4.6 Recovery
The recovery stereotype minimizes service degradation via local control loops:
1. Receives a Root Cause Error.
2. Evaluates internal or external system telemetry.
3. Selects and executes an atomic recovery procedure.
4. Verifies if the error clears; if it persists, it escalates to next-level procedures or passes control to the Reporting block.

#### 5.4.7 Reporting
Exposes unrecovered internal Errors to external systems via specific report classes:
* **System Failure**: General fault presentation for dependent edge nodes.
* **Service Failure**: Maps service degradation/outages within the consumer plane.
* **Service Alarm**: Notifies the operator's service management domain of SLA issues.
* **Resource Alarm**: Dispatches hardware/software resource faults to the maintenance plane.

### 5.5 Function Parameterization and Artificial Intelligence

#### 5.5.1 General Aspects of AI and its Applicability
Advanced fault handling utilizes an AI framework to dynamically manage parameters and rules that control FH Agent stereotypes, moving away from static hard-coded logic or manual operator assignment.

* **Knowledge Bases and Ontologies**: A knowledge base contains a collective set of facts interpreted via a structured vocabulary called an ontology (classes, attributes, relations, cardinality). Ontologies exist hierarchically; higher-level ontologies include lower-level ones, revealing new relations (e.g., matching a shape or color to a topological resource).
* **Data Mining**: A sub-framework that selects, normalizes, analyzes, and concludes new high-order facts or rules from the core knowledge base using multivariate trends and statistical regression.
* **Learning**: Gaining or modifying knowledge. It completes missing facts within the existing ontology layer or dynamically adapts background models when new individual behaviors or network configurations are observed.

#### 5.5.2 FH Agent Parameterization
Distributed FH Agents act as generic engines driven by localized data structures. The strong scope of a sub-system ensures a highly accurate, bounded knowledge base per FH Agent. Instead of feeding parameters manually via an MO interface, the associated local AI block updates guard criteria, time windows, and correlation matrices dynamically.

#### 5.5.3 AI Framework for FH Agents
The AI framework runs parallel to the FH Agent, keeping the runtime execution pipeline clear of training overhead:
* **Knowledge Base Handler**: Accumulates fault logs, state transitions, and topology configurations, translating them into the ontology.
* **Data Mining Sub-functions**: Constantly evaluate the local knowledge base to generate specialized rule structures for specific suppression and correlation blocks.
* **Feedback Loop**: Decisions taken by individual stereotype instances are fed back into the knowledge base, enabling continuous reinforcement of operational experience.

#### 5.5.7 FH Level and Knowledge Scope
Higher system layers naturally possess a wider scope of knowledge, meaning intelligent control loops and deep data mining are best optimized at superior nodes. However, localized, lightweight learning functions remain beneficial at lower levels to manage simple context changes.

### 5.6 Service Outages
SLA violations require bidirectional signaling across system borders:
1. **Producer-Detected**: The producer identifies an internal fault affecting service, flags a Service Failure to the consumer, and starts local recovery. The consumer receives the notification and triggers an internal thread to reroute traffic or switch to a redundant entity.
2. **Consumer-Detected**: The consumer detects a service breakdown at its own external observation point before an announcement is received. It issues an explicit SLA violation message back to the producer, which treats it as an active fault and fires an accelerated recovery loop.

### 5.7 Fault Handling in Relation to State Handling

#### 5.7.1 State Handling Introduction
The state of a system dictates how it behaves when exposed to internal or external stimuli. The **External State** (or Exposed State) is a structured representation accessible by the environment, enabling dependent systems to verify if a service provider can fulfill its obligations.

#### 5.7.2 Categorization of States and System of Systems
* **Internal State**: Bounded variables hidden from external view.
* **Exposed State**: Parameters made visible via the system's Information Model.
* **External State**: Reflected by two main variables defined in ITU-T X.731:
  * **Operational State**: `Enabled` (fully or partly functional) or `Disabled` (completely inoperable).
  * **Availability Status**: A set-value qualifying the operational state (`Degraded`, `Dependent`, or `Failed`).

In a recursive system architecture, a container system's internal state incorporates the full collective states of its sub-systems. The container's logic aggregates and translates these sub-system states to build its own top-level Exposed State.

#### 5.7.4 Relation between Fault Handling and State Handling
1. **State Modifications**: Fault processing steps actively push updates to state handling engines (e.g., setting a system state to `Disabled` when a failure occurs).
2. **State Dependencies**: FH Agent stereotypes query the local state engine to adapt thresholds or select recovery profiles.
3. **External Monitoring**: External states of a Dependee act as direct Observation Points for a Depender's condition detection function.

### 5.8 Runtime Troubleshooting
Runtime troubleshooting defines the real-time interaction between correlation, suppression, and recovery blocks to identify and isolate root causes. It acts as close to the fault as possible (low in the hierarchy) to bound the information flood and keep recovery times fast.

#### 5.8.1 Usage of Suppression for Troubleshooting
When functional entities are arranged in a dependency chain (e.g., a data centre power distribution board feeding server power units, which in turn feed board-level regulators and CPUs), a single root fault propagates upward. 

By linking the External State of a Dependee to the control logic of a Depender's suppression block, all subsequent secondary errors along the upstream chain are gated. The system instantly realizes the fault is external, avoiding an alarm storm and localizing the failure point to the exact segment experiencing the physical outage.

#### 5.8.2 Usage of Correlation for Troubleshooting
When a physical connection like an Ethernet link breaks between two network nodes, both nodes detect an interface breakdown and issue isolated link failure alarms. A superior managing system uses its topological knowledge base to map the correlation rule. It recognizes that simultaneous independent interface failures are mathematically improbable, suppresses both individual node alarms, and isolates the root fault to the shared physical cable resource.

### 5.9 Recovery Procedures
Atomic recovery procedures fall into four primary categories:
1. **Disabling Faulty Resources**: Isolates a persistent hardware defect, forcing a switchover to a standby device.
2. **Reconfiguring Resources**: Modifies operational bounds (e.g., reducing CPU clock speed during over-temperature states or lowering amplifier power).
3. **Resetting**: Forces a defined baseline state on a state machine that has entered a locked or unmapped condition.
4. **Output Adjustment**: Employs error-correcting codes or automated database rollbacks directly within the payload data path.

#### 5.9.1 Recovery Chains
Recovery starts with fast, simple, localized actions close to the fault. If a lower-level sub-system fails to clear an error, it escalates by reporting a System Failure upward. The superior system initiates a wider, more comprehensive (and potentially more disruptive) recovery procedure. This sequential escalation forms a **Recovery Chain** that moves from fine-grained edge corrections to coarse cluster-wide reconfigurations.

#### 5.9.2 Fault Coupled via Recovery
An automated recovery action can inadvertently trigger a secondary fault thread. For example, when a device controller disables a broken transceiver and successfully activates a redundant unit to maintain service, it subsequently registers an active fault of "Missing Hardware Redundancy." This secondary error does not disrupt real-time traffic, but it is reported as a low-priority Resource Alarm to ensure a field technician replaces the broken hardware.

#### 5.9.3 Assisted Recovery
In an assisted recovery model, a lower-level system that cannot fully clear an error executes a partial mitigation. It appends contextual metadata to its upward System Failure report, detailing exactly what portion of the recovery succeeded. This reduces the processing load on the superior system, allowing it to execute targeted completing actions rather than restarting a heavy, blind recovery chain from scratch.

---

## 6 Supporting Architectural Principles

### 6.1 Introduction to Resource Modelling

#### 6.1.1 Architecture Overview
A telecom system is structurally split into a **Traffic Machine** (executing payload functions like routing, switching, and radio processing) and a **Management Agent** (handling external northbound interfaces). 

The Traffic Machine represents its internal components as individual resources (e.g., SCTP links, boards, routing tables). The Management Agent contains a mediation function that translates these raw, hardware-centric resource models into an abstract, clean Management Information Model (MIM) composed of Managed Objects (MOs) for northbound consumption.

#### 6.1.3 Resource Breakdown
Every distinct resource is governed by a **Resource Controller (RC)** paired with a payload function. The RC is responsible for:
* Interacting with adjacent RCs over control plane bindings (handling state updates and fault signals).
* Exposing the standardized RO (Resource Object) interface to the Management Agent.
* Supervising the local payload pipeline, generating localized health metrics, and executing local FH Agent blocks.

#### 6.1.5 Correlation and Suppression Rules Based on Dynamic Bindings
Because network topologies change dynamically at runtime, correlation and suppression rules must not be bound to static, hard-coded resource instances. Instead, rules are written transparently against **dynamic bindings** (roles like `Dependee`). 

When a sub-system queries its dynamic binding path, it applies suppression logic directly to whatever resource instance currently occupies that functional slot. This allows seamless redundancy switchovers and live reconfigurations without requiring modifications to the underlying fault handling logic.

### 6.2 Unified and FCAPS Common Modelling
A highly available system must not maintain independent, disjointed information models for different management functions (e.g., separate configuration, fault, and performance models). Such separations create synchronization errors and block automated cross-domain correlation.

All external systems and autonomous features (like SON healing engines) must interact via a **single, unified Information Model**. This guarantees that an instance identification key used in a Performance Monitoring counter perfectly matches the key in a Fault Management Alarm and a Configuration Management state variable, enabling coherent, multi-dimensional real-time analysis.

---

## Appendix A: Requirements on a System’s Fault Handling Functionality

### I. Introduction
A self-healing system requires a clean operational division between a Healing Sub-system (OSS, SON engines) and a Payload Sub-system. To guarantee successful automated remediation, the interface must adhere to three foundational requirements:
* **Req_1**: The payload system shall expose an Information Model to allow external observation and control on a granularity level relevant for the healing engine.
* **Req_2**: The payload system shall be capable of issuing Notifications whenever it changes its operational or fault state.
* **Req_3**: The complete dynamic status of the payload system shall be accessible by solicitation at any time, matching the structures issued in spontaneous notifications.

### II. Information Accuracy
* **Req_4**: The payload system shall expose **one single consistent Information Model** across all functional boundaries.
* **Req_5**: The Information Model shall provide an all-inclusive and consistent Exposed State across different granularities, from single components to overall system views.
* **Req_6**: Any system shall define its own internal fault handling logic to minimize noise and achieve the highest possible **Failure Notification Accuracy**.

An accurate system strives to eliminate notification storms by calculating root causes locally, ensuring that a single failure event issues precisely one Resource Failure Notification and one or zero Service Notifications.

---

## Appendix B: Application Example – Base Station Transport Functionality

### I. Purpose and Functional Scope
This example targets a technology-transparent Base Station (BTS) transport architecture to illustrate the practical deployment of distributed FH Agents within a multi-layer protocol stack.

### II. Architecture Overview including Distribution
The fault handling architecture maps to four distinct layers:
1. **Local Transport Resources**: Localized filtering and suppression embedded directly within specific Resource Objects (ROs).
2. **Transport Sub-system Level**: Aggregates and correlates faults occurring across disparate transport protocols.
3. **BTS Central Level**: Manages cross-domain correlation between transport breakdowns, hardware failures, and radio plane impacts.
4. **Network Level (EMS/OSS)**: Resolves multi-BTS alarms against global topology maps to isolate external backhaul or routing network failures.

### III. Resource Model for BTS
The transport fragment is structured as a hierarchical dependency tree:

```
[ S1-C / X2-C Endpoints ] ---> [ SCTP Association ] ---> [ SCTP Path ]
                                                                |
                                                                v
[ GTP-U Path Endpoint ] ---------------------------------> [ IP Interface ]
                                                                |
                                                                v
                                                           [ IP Device ]
                                                                |
                                                                v
                                                           [ VLAN RO ]
                                                                |
                                                                v
                                                           [ Eth MAC ]
                                                                |
                                                                v
                                                           [ Eth Transceiver ]
```

### IV. Problem Scenario: Alarm Storm as Consequence of Ethernet Link Failure
* **Problem**: A physical failure at the `Eth Transceiver` layer breaks the entire uplink. In a naive implementation, every single layer up the stack (VLAN, IP, SCTP, S1-C, Cells) simultaneously registers a local failure, blinding the operator with an alarm storm.
* **Solution via Distributed FH Agents**:
  1. The `Eth Transceiver` FH Agent flags a hard failure, setting its operational state to `Disabled`.
  2. The `Eth MAC` resource detects its Dependee is `Disabled`, automatically transitions its own state to `Disabled`, sets its status to `Dependent`, and **suppresses all native MAC layer alarms**.
  3. This dependency flag propagates instantly up the stack to the IP and SCTP layers, gating secondary alarm generation at every stage.
  4. At the top of the stack, the central BTS level FH Agent reads the clean dependency map and issues exactly **one Resource Alarm** (identifying the broken physical port) and **targeted Service Alarms** (e.g., "MME-BTS Control Plane Missing" and "Cell Failure"), instantly isolating the problem for the network operator.

---

## Appendix C: Golden Rules for Design of High Quality FH Functionality

1. **About Divide-and-Conquer**: Apply strict subsidiarity. Solve faults at the lowest possible layer to keep control loops fast and information scopes tightly bounded. If local recovery fails, pass a clean, unpolluted failure token upward.
2. **About Information Modelling**: Ensure absolute, unambiguous resource identification. If Alarms and State variables explicitly point to exact runtime object components, healing engines can select correct recovery profiles without guesswork.
3. **About Unified State**: Stick to a universal state machine standard (like ITU-T X.731). Enforcing uniform behavior and matching value sets across all resources is the single biggest accelerator for background machine learning and data mining algorithms.

---

## Appendix D: Functionality to Support the Troubleshooting Process

Troubleshooting targets extraordinary, non-standard conditions (such as software bugs, design flaws, or hardware degradation) that escape automated recovery and require manual analysis by skilled domain experts.

### I. Logging
A robust log engine must provide high **time accuracy** (microsecond timestamps pulled from a unified system clock at the exact instant an event occurs) 
and absolute **information integrity** (log parameters must map directly to the system's core MIM). It must support dynamic, operator-defined 
**discriminators** to isolate targeted state shifts without modifying the real-time execution speeds of the system.

### II. Performance Monitoring
Performance counters must mirror the structural design of the log engine, maintaining strict architectural alignment with the unified Information Model to allow experts to correlate traffic counters directly against fault timelines.

### III. Tracing
Tracing captures how a system navigates its state space over time, tracking variables or recording call-stack procedures:
* **Recording of State Variables**: Uses a background system library to automatically log changes made to a pre-defined set of critical system variables. The publisher runs on a lower priority than payload threads to maintain real-time neutrality.
* **Recording of Events**: Intercepts low-level execution signals, software traps, exceptions, or raw protocol Service Data Units (SDUs) at the interface plane, maintaining a verifiable execution trail before a failure manifests.

### IV. Post Mortem Dump (PMD)
When a critical software error forces an abrupt system reset, an exception handler captures the exact execution state before memory clear operations. It writes a complete or pre-filtered snapshot of the active memory image and stack pointer history into a non-volatile repository, allowing developers to reconstruct the pre-crash call chain offline.

### V. Debug
Debugging represents the coordinated utilization of logs, code documentation, symbolic tracepoints, and message interception tools. Specialized debug interfaces allow experts to pause internal queues, manipulate inter-process message parameters, and inject mock stimuli to verify edge-case code paths safely.

### VI. DBC_ASSERTS
RAN schedulers run inside strict real-time TTI loops with deadlines, DBC_* can be used wisely so that for a small fault whole operation would not be stopped in customer environment, if happens then it is very annoying for real time.

---

## Appendix E: UML Model - Too critical to realize all  UML design.

The formal UML architecture specifies the structural bindings across five primary logical domains:

1. **Package Overview**: Maps the high-level boundary linkages connecting the System, the FH Agent, the System State, and the Information Model.
2. **System Package**: Formalizes the collaborations and architectural roles assumed by interacting systems (Managed System, Managing System, Depender, and Dependee).
3. **System State Package**: Implements the state machines governing the Collective State, dividing variables into private Internal structures and public Exposed/External fields.
4. **Information Model Package**: Defines the syntax, descriptors, and reference keys used to build the single, unified interface model at the system border.
5. **FH Agent Package**: Sets the concrete class structures, inputs, and output paths for the functional stereotypes (Condition Detection, Filter, Error Manifestation, Suppression, Correlation, Recovery, and Reporting).

---

## Implementation Reference

How the chapters of this specification are realized in the package `fault_handling_agent`
(sources in `src/fault_handling_agent/`, tests in `test/`).

| Chapter | Subject | Source module | Main classes and functions | Tests |
|---|---|---|---|---|
| 2 | Definitions | `models.py`, `information_model.py` | `ObservationPoint`, `AbnormalCondition`, `Error`, `SystemFailure`, `ExternalState`, `FaultThread`, `ManagedObject`, `Notification` | `test_stereotypes.py`, `test_information_model.py` |
| 4 | Fault Handling Overview, Three Universe Model | `agent_system.py`, `models.py` | `FaultHandlingAgent`, `SystemNode` | `test_fault_handling_agent.py`, `test_system_node.py` |
| 5.1 - 5.3 | Fault Threads, forks, inter-System fault handling | `agent_system.py` | `FaultHandlingAgent.process_observation`, `SystemNode.inject_telemetry`, `add_dependee`, `add_subsystem`, `observe_subsystem_failure` | `test_fault_handling_agent.py`, `test_system_node.py` |
| 5.4 | The seven functional Stereotypes | `stereotypes.py` | `ConditionDetection`, `TimeFilter`, `LeakyBucketFilter`, `FrequencyFilter`, `CountingFilter`, `CompositeFilter`, `ErrorManifestation`, `Suppression`, `Correlation`, `Recovery`, `Reporting` | `test_stereotypes.py`, `test_filters.py` |
| 5.5 | Function parameterization and AI | `ai_framework.py`, `timeseries_detector.py` | `KnowledgeBase`, `Ontology`, `KnowledgeBaseHandler`, `DataMiningFunction` and its miners, `OnlineRecoveryBandit`, `AIParameterizationFramework`, `LSTMAutoencoderConditionDetection` | `test_ai_framework.py`, `test_lstm_anomaly_detection.py` |
| 5.6 | Service outages | `agent_system.py`, `information_model.py` | `SystemNode.signal_sla_violation`, `ServiceModel` | `test_system_node.py`, `test_information_model.py` |
| 5.7 | Fault handling in relation to state handling | `models.py`, `agent_system.py` | `ExternalState`, `FaultHandlingAgent._update_system_state` | `test_fault_handling_agent.py`, `test_system_node.py` |
| 5.8 | Runtime trouble shooting | `stereotypes.py`, `agent_system.py` | `Suppression`, `Correlation`, `Recovery` working together in a Fault Thread | `test_system_node.py`, `test_e2e_scenarios.py` |
| 5.9 | Recovery procedures, chains, assisted recovery | `stereotypes.py`, `agent_system.py` | `Recovery`, `RecoveryProcedure`, `RecoveryType`, `SystemFailure.assisted_recovery_info` | `test_stereotypes.py`, `test_system_node.py` |
| 6.1 | Resource modelling, dynamic bindings | `resource_model.py` | `ResourceModel` (`add_resource`, `rebind`) | `test_bts_transport.py` |
| 6.2 | Unified Information Model | `information_model.py` | `InformationModel`, `ManagementInformationModel`, `ServiceModel` | `test_information_model.py` |
| Appendix A | Requirements, Failure Notification Accuracy | `information_model.py`, `accuracy.py` | `StateNotification`, `FailureNotification`, `AlarmNotification`, `issuing_accuracy`, `notification_quality`, `failure_notification_accuracy` | `test_information_model.py`, `test_accuracy.py` |
| Appendix B | Base station transport functionality | `bts_transport.py` | `build_bts_transport`, `BtsTransport` | `test_bts_transport.py`, `test_e2e_scenarios.py` |
| Appendix C | Golden rules | all | one FH Agent per resource; a Managed Object for every Alarm; one External State model for every System | `test_information_model.py` |
| Appendix D | Trouble shooting support | `troubleshooting.py` | `LogService`, `PerformanceCounters`, `TraceRecorder`, `post_mortem_dump` | `test_troubleshooting.py` |
| Appendix E | UML model | package structure | System package -> `agent_system.py`; System State package -> `models.py`; Information Model package -> `information_model.py`; FH Agent package -> `stereotypes.py`, `agent_system.py` | - |
| O-RAN application | Alarm raise, cease and reporting of an O-RAN Radio Unit (O-RAN.WG4.TS.MP.0 clause 11 and Annex A; *Alarm Raise-Cease and Reporting*) | `oran_fm.py` | `OranFaultManagement`, `OranAlarm`, `AlarmDefinition`, `COMMON_ALARMS` | `test_oran_fm.py`, `test_e2e_scenarios.py` |

What is not implemented, and where the implementation deviates from this specification, is
listed in [SPEC_ALIGNMENT.md](SPEC_ALIGNMENT.md), sections 3 and 4; the O-RAN part is in section 6.
