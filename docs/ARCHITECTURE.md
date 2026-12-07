# Architecture of the Fault Handling Agent Implementation

Author: Rajib Dash

This document explains how the Python package `fault_handling_agent` realizes the
specification [Fault Handling Agent Architecture and its Application](<FH AI Agent Architecture and Application(ML Ops).pdf>).
It is written for designers: it shows the structure, the flows and the design decisions.
Section numbers in brackets, e.g. (5.4.2), refer to the specification.

Contents

1. [The idea in one page](#1-the-idea-in-one-page)
2. [Concepts and where they live in the code](#2-concepts-and-where-they-live-in-the-code)
3. [Package structure](#3-package-structure)
4. [The Fault Handling Agent and its Fault Threads](#4-the-fault-handling-agent-and-its-fault-threads)
5. [Filter models](#5-filter-models)
6. [External State](#6-external-state)
7. [Reports and the Alarm life cycle](#7-reports-and-the-alarm-life-cycle)
8. [Fault handling across Systems](#8-fault-handling-across-systems)
9. [Information Model and Notifications](#9-information-model-and-notifications)
10. [AI Framework](#10-ai-framework)
11. [Resource model and the base station example](#11-resource-model-and-the-base-station-example)
12. [Trouble shooting support](#12-trouble-shooting-support)
13. [Deployment as distributed service nodes](#13-deployment-as-distributed-service-nodes)
14. [Class overview](#14-class-overview)
15. [Design decisions](#15-design-decisions)
16. [O-RAN fault management of an O-RU](#16-o-ran-fault-management-of-an-o-ru)

---

## 1. The idea in one page

Traditional fault management collects everything in one operation centre and analyses
it there. That does not scale with network complexity. The specification proposes
**divide and conquer**: every component of the network that can be seen as a System
gets its own Fault Handling Agent (FH Agent), a "micro operation centre" for its own
scope. Each agent has one task:

* recover from any fault within its System if it can;
* otherwise produce failure information that is as accurate as possible, i.e. report
  the **Root Cause** and suppress everything that is only a consequence.

The Failure of one System is a Fault for the Systems that depend on it or supervise
it, so agents chain up to "super Fault Threads" that end where the fault can be solved,
ultimately at a human operator.

![1. The idea in one page](diagrams/architecture-01.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart BT
    R1["Ethernet port<br/>FH Agent"]
    R2["IP device<br/>FH Agent"]
    R3["SCTP path<br/>FH Agent"]
    TR["Transport sub-system<br/>FH Agent"]
    BTS["Base station<br/>FH Agent"]
    OSS["OSS / EMS<br/>FH Agent + AI Framework"]
    OPR(["Human operator"])
    R1 -- "System Failure" --> TR
    R2 -- "System Failure" --> TR
    R3 -- "System Failure" --> TR
    TR -- "System Failure" --> BTS
    BTS -- "Alarm" --> OSS
    OSS -- "Alarm" --> OPR
```

</details>

Read the diagram from the bottom: a failure that an agent could not solve travels
upward and is an observation for the agent on the next level, which tries to recover
with its wider knowledge and means (recovery acts downward, on the level below). Only
what no level can solve reaches the operator as an Alarm. The same agent code runs on
every level; only its parameters differ. Besides this hierarchy, Systems on the same
level depend on each other (the IP device on the Ethernet port, the SCTP path on the IP
device); that relation is shown in section 8.1.

## 2. Concepts and where they live in the code

The Three Universe Model (4.2) gives the three fundamental entities:

![2. Concepts and where they live in the code](diagrams/architecture-02.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
    subgraph RU [Resource universe]
        F["Fault<br/>(active / dormant)<br/>at an Observation Point"]
    end
    subgraph LU [Logical universe]
        E["Error<br/>(prevalent / not prevalent)<br/>System internal"]
    end
    subgraph EU [External universe]
        SF["Failure -> System Failure<br/>visible to other Systems"]
    end
    F -- "manifests as" --> E -- "if not recovered" --> SF
    SF -. "is a Fault for the consumer System" .-> F
```

</details>

| Concept (specification) | Meaning | Code |
|---|---|---|
| Observation Point (2.2.29) | where an abnormal behaviour can be seen: a register, counter, timer, or the State/Alarm of another System | `models.ObservationPoint` |
| Abnormal Condition (2.2.1) | "this Observation Point deviates from normal"; set and reset form a cycle | `models.AbnormalCondition` |
| Permanent Abnormal Condition (2.2.32) | an Abnormal Condition a filter judged stable | `AbnormalCondition.is_permanent` |
| Error, Error Type (2.2.11, 2.2.12) | the System's internal manifestation of the Fault; why a component failed | `models.Error` |
| System Failure (2.2.46) | the Error as exposed at the System's border | `models.SystemFailure` |
| Service Failure, Service Alarm, Resource Alarm (5.4.7) | specializations of System Failure | `models.ReportClass` |
| External State (5.7.3) | operational state + availability status | `models.ExternalState` |
| Fault Thread (2.2.19) | the processing steps from Observation Point to report | `models.FaultThread` |
| Stereotype (2.2.44) | template of a fault handling function | classes in `stereotypes.py` |
| FH Agent (2.2.17) | the Stereotypes of one System working together | `agent_system.FaultHandlingAgent` |
| System, Depender, Dependee (2.2.45, 2.2.7, 2.2.8) | a node in the System of Systems and its relations | `agent_system.SystemNode` |
| Information Model, MO, MIM, MIB, Notification (2.2.21-2.2.28) | what a System exposes | `information_model.py` |
| Knowledge Base, ontology, data mining, learning (5.5) | the AI Framework | `ai_framework.py` |

## 3. Package structure

![3. Package structure](diagrams/architecture-03.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    models["models.py<br/>information entities"]
    stereotypes["stereotypes.py<br/>7 Stereotypes + filters"]
    info["information_model.py<br/>MOs, Notifications"]
    trouble["troubleshooting.py<br/>logs, counters, trace, dump"]
    ai["ai_framework.py<br/>Knowledge Base, mining, learning"]
    agent["agent_system.py<br/>FaultHandlingAgent, SystemNode"]
    ts["timeseries_detector.py<br/>LSTM Autoencoder detector"]
    res["resource_model.py<br/>resources + bindings"]
    bts["bts_transport.py<br/>Appendix B example"]
    oran["oran_fm.py<br/>O-RAN alarm lists"]
    svc["service_node.py<br/>FastAPI + Redis node"]
    e2e["train_and_test.py<br/>verification scenarios"]
    acc["accuracy.py<br/>notification accuracy"]

    stereotypes --> models
    ai --> models
    trouble --> info
    agent --> models
    agent --> stereotypes
    agent --> ai
    agent --> info
    agent --> trouble
    ts --> stereotypes
    res --> agent
    bts --> res
    oran --> agent
    oran --> info
    svc --> agent
    svc --> ts
    e2e --> agent
```

</details>

An arrow means "builds on" (imports). `models.py` has no dependencies and
`agent_system.py` is the hub that connects everything. The modules in the top rows
(`resource_model.py`, `bts_transport.py`, `oran_fm.py`, `service_node.py`,
`train_and_test.py`) are applications of it; they also import `models.py` and `stereotypes.py` directly, which
is not drawn to keep the picture readable. `accuracy.py` stands alone.

## 4. The Fault Handling Agent and its Fault Threads

### 4.1 Raise thread

A new value arrives at an Observation Point (`SystemNode.inject_telemetry`). For every
condition detection function registered on that Observation Point the agent runs:

![4.1 Raise thread](diagrams/architecture-04.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TD
    V([new value at Observation Point]) --> CD{"1 Condition detection:<br/>guard criterion broken?<br/>(state changed)"}
    CD -- "no change" --> PF["filter.poll(now)<br/>time may have passed"]
    CD -- "set / reset" --> FI["2 filter.process(condition)"]
    PF --> PAC{Permanent Abnormal<br/>Condition set or reset?}
    FI --> PAC
    PAC -- no --> END0([done])
    PAC -- yes --> EM["3 Error manifestation:<br/>create or cease the Error"]
    EM --> CH{Errors of the<br/>System changed?}
    CH -- no --> END0
    CH -- "Error ceased" --> CLR(["continue as clear thread<br/>section 4.2"])
    CH -- "Error prevalent" --> SU{"4a Suppression:<br/>Lower layer Service Fault prevalent<br/>or rule matches?"}
    SU -- yes --> HOLD["hold Error<br/>thread ends: suppressed"]
    SU -- no --> CO["4b Correlation:<br/>evaluate rules"]
    CO --> RC{Error replaced by a<br/>Root Cause Error?}
    RC -- yes --> ROOT["Root Cause Error continues,<br/>reports of replaced Errors are ceased"]
    RC -- no --> RE
    ROOT --> RE{"5 Recovery:<br/>run recovery chain"}
    RE -- "a procedure succeeds" --> HEAL["Error not prevalent<br/>thread ends: recovered"]
    RE -- "all fail / none" --> RP["6 Reporting:<br/>raise System Failure<br/>(with assisted recovery info)"]
    HOLD --> ST["update External State"]
    HEAL --> ST
    RP --> ST
    ST --> LEARN["AI Framework observes the thread"]
    LEARN --> OUT([raised / ceased System Failures])
```

</details>

### 4.2 Clear thread

When the Fault becomes dormant the paired clear thread runs:

![4.2 Clear thread](diagrams/architecture-05.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TD
    R([Permanent Abnormal Condition reset]) --> EM["3 Error manifestation:<br/>last cause gone? -> Error ceases"]
    EM --> WAS{Error was held<br/>by suppression?}
    WAS -- yes --> DROP["release it<br/>(it was never reported)"]
    WAS -- no --> CO
    DROP --> CO["4b Correlation:<br/>pattern of a Root Cause Error gone?"]
    CO -- yes --> RCC["cease the Root Cause report,<br/>remaining member Errors are<br/>recovered or reported for themselves"]
    CO -- no --> CEASE
    RCC --> CEASE["6 Reporting: cease the report of the Error<br/>(only if one was raised)"]
    CEASE --> INV["Inverse suppression rules:<br/>release held Errors that are<br/>no longer suppressed"]
    INV --> REL{any released and<br/>still prevalent?}
    REL -- yes --> ESC["correlate, recover or report them"]
    REL -- no --> ST
    ESC --> ST["update External State"]
    ST --> LEARN["AI Framework observes the thread"]
    LEARN --> OUT([raised / ceased System Failures])
```

</details>

Rules that follow from these flows:

* a report is issued only when something **changes** for the environment: a Failure is
  raised once and ceased once; a cease is never issued for a Failure that was never raised;
* a suppressed Error is silent in both directions, unless it outlives the controlling Error;
* an Error caused by several conditions (e.g. two disabled Dependees) ceases when the
  last cause is gone.

### 4.3 Fault Thread forks (5.2.1)

Several detectors on one Observation Point fork the thread at the earliest point, the
condition detection. Each branch has its own filter and Error:

![4.3 Fault Thread forks (5.2.1)](diagrams/architecture-06.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
    OP([Observation Point: loss of signal]) --> D1["detector LOS"] --> F1["no filter"] --> E1["Error EthernetLinkFailure"] --> A1([Resource Alarm])
    OP --> D2["detector LOS service impact"] --> F2["time filter"] --> E2["Error BackhaulServiceLost"] --> A2([Service Alarm])
```

</details>

## 5. Filter models

A filter (5.4.2) turns the set/reset events of one Abnormal Condition into a stable
Permanent Abnormal Condition. All filters share one interface:

* `process(abnormal_condition)` - a set or reset arrives;
* `poll(now)` - only time has passed.

Both return the Permanent Abnormal Condition at the moment it is set or reset.

| Filter | Sets the Permanent Abnormal Condition when ... | Resets it when ... | Typical use |
|---|---|---|---|
| `PassThroughFilter` | the condition is set | the condition is reset | conditions that are stable by nature (failed self test, timeout) |
| `TimeFilter` | the condition has lasted `duration_sec` | the condition has been reset for `reset_duration_sec` (default: at once) | a gauge that briefly crosses its guard |
| `LeakyBucketFilter` | a burst of cycles fills the bucket to `raise_threshold` | the bucket has leaked down to `reset_threshold` | intermittent contact, bursts |
| `FrequencyFilter` | cycles per second in a sliding window reach `raise_frequency` | the frequency falls below `clear_frequency` | oscillating faults |
| `CountingFilter` | the number of cycles reaches `threshold_count` | `external_reset()` is called, or no cycle for `quiet_period_sec` | faults that need a recovery action to clear |
| `CompositeFilter` | any member filter has it set | all members have reset | combinations, e.g. bursts **or** a lasting condition |

Leaky bucket over time (each arrow down is one Abnormal Condition Cycle):

```text
bucket level
   3 |                    raise threshold ------------------------
     |              #
   2 |          #   #  \
     |      #   #   #     \        leak
   1 |      #   #   #        \
 0.5 |- - - # - # - # - - - - - \ - - reset threshold - - - - - -
   0 +------+---+---+------------\-------------------------> time
            ^   ^   ^ set          ^ reset of the
                                     Permanent Abnormal Condition
```

Because time-based filters must be able to act without a new value, the agent calls
`poll` on every observation of the Observation Point, and `SystemNode.poll()` can be
called periodically (the service node does this once per second).

## 6. External State

The External State (5.7.3) is not stored history; it is derived from the prevalent
Errors after every Fault Thread (`FaultHandlingAgent._update_system_state`):

![6. External State](diagrams/architecture-07.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TD
    Q1{"Is any Error prevalent<br/>after the Fault Thread?"}
    Q1 -- "no" --> EN(["ENABLED<br/>availability status: none"])
    Q1 -- "yes" --> Q2{"Are all of them<br/>degrading Errors?"}
    Q2 -- "yes" --> DG(["ENABLED<br/>availability status: degraded"])
    Q2 -- "no" --> Q3{"Is Lower layer Service Fault<br/>one of them?"}
    Q3 -- "yes" --> DP(["DISABLED<br/>availability status: dependent"])
    Q3 -- "no" --> FA(["DISABLED<br/>availability status: failed"])
```

</details>

* A **degrading** Error (registered with `is_degrading=True`) leaves the System operable.
* **Dependent** means the cause is outside: a Dependee is disabled.
* `ExternalState.is_valid()` checks a value against Table 3 of the specification.

A change of the operational state is what the Dependers of a System observe.

## 7. Reports and the Alarm life cycle

The reporting Stereotype (5.4.7) selects the class of report from the receiver and
from whether a Service is affected:

| Receiver | Service affected | Report class |
|---|---|---|
| another System | no | System Failure |
| another System | yes | Service Failure |
| Managing System (`is_managed_boundary=True`) | no | Resource Alarm |
| Managing System | yes | Service Alarm |

Every report keeps the Error Type it was created from (`error_type`), may be translated
to the Alarm Type of the external Information Model (`failure_type_map`) and may carry
a Corrective Action (`corrective_actions`).

Life cycle of an Alarm (2.2.5, Figure 2):

![7. Reports and the Alarm life cycle](diagrams/architecture-08.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
stateDiagram-v2
    [*] --> Raised : Error cannot be recovered
    Raised --> Ceased : alarm deactivated (Error ceased)
    Raised --> Acknowledged : Reporting.acknowledge() by the operator
    Acknowledged --> Cleared : Reporting.clear() after the Corrective Action
    Acknowledged --> Ceased : Error ceased
    Cleared --> Ceased : System has recovered (Error ceased)
    Ceased --> [*] : moved to the history log
```

</details>

`Reporting` keeps the active Failure lists (`active_list(report_class)`), the history
log of ceased reports and an event log of every transition.

## 8. Fault handling across Systems

### 8.1 Dependency: dynamic binding suppression (5.8.1, 6.1.5, Appendix B)

`depender.add_dependee(dependee)` makes the External State of the Dependee an external
Observation Point of the Depender. The sequence for an Ethernet link failure under an
IP interface and a service:

![8.1 Dependency: dynamic binding suppression (5.8.1, 6.1.5, Appendix B)](diagrams/architecture-09.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
sequenceDiagram
    participant T as Telemetry
    participant ETH as Ethernet port
    participant IP as IP interface
    participant S as S1-C service
    participant OSS as Managing System

    T->>ETH: loss of signal
    Note over ETH: Error EthernetLinkFailure, no recovery possible
    ETH->>OSS: Resource Alarm EthernetLinkFailure (Root Cause)
    ETH->>IP: State Notification disabled
    Note over IP: Error Lower layer Service Fault, state disabled and dependent, not reported
    IP->>S: State Notification disabled
    Note over S: Error Lower layer Service Fault is service impacting here
    S->>OSS: Service Alarm
    T->>IP: next hop unreachable
    Note over IP: native Error suppressed because Lower layer Service Fault is prevalent
    T->>ETH: signal restored
    ETH->>OSS: cease Resource Alarm
    ETH->>IP: State Notification enabled
    IP->>S: State Notification enabled
    S->>OSS: cease Service Alarm
```

</details>

Result: two alarms instead of one per layer. The suppression rule never names the
Dependee; it only says "while Lower layer Service Fault is prevalent", so bindings can
be rearranged freely (`ResourceModel.rebind`).

### 8.2 Redundant Dependees (Appendix B, SCTP Association)

With `redundant_dependees=True` the Dependees are judged together through one
Observation Point with the value *(disabled, total)* and two forked detectors:

| Dependees disabled | Error | External State of the Depender |
|---|---|---|
| none | - | enabled |
| some | Lower layer Service Degraded (degrading) | enabled, degraded |
| all | Lower layer Service Fault | disabled, dependent |

A `degraded_filter` (e.g. a one second time filter) keeps a Service from reporting
"degraded" during a cascade in which all Dependees fail one after the other.

### 8.3 Hierarchy: super Fault Threads and recovery chains (5.3, 5.9.1)

`superior.add_subsystem(sub)` plus `superior.observe_subsystem_failure(...)` makes a
System Failure of the sub-System an Observation Point of the superior System:

![8.3 Hierarchy: super Fault Threads and recovery chains (5.3, 5.9.1)](diagrams/architecture-10.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
sequenceDiagram
    participant HW as HW device 1
    participant DC as Device controller
    participant OP as Operator

    Note over HW: HW failure, own recovery chain fails
    HW->>DC: System Failure HWFailure
    Note over DC: Error MissingHWDevice
    alt controller can recover
        DC->>DC: recovery procedure activates standby device
        Note over DC: recovered, nothing reported
    else controller cannot recover
        DC->>OP: Resource Alarm MissingHWDevice
        OP->>HW: Corrective Action replaces the device
    end
    HW->>DC: System Failure ceased
    DC->>OP: Alarm ceased
```

</details>

Within one System the recovery procedures registered for an Error Type form a chain
that is tried in order (`Recovery.attempt_recovery`); what failed steps achieved is
passed on as `assisted_recovery_info` (5.9.3).

### 8.4 Correlation (5.4.5, 5.8.2)

![8.4 Correlation (5.4.5, 5.8.2)](diagrams/architecture-11.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
sequenceDiagram
    participant NE1
    participant NE2
    participant EMS as EMS FH Agent
    participant OP as Operator

    NE1->>EMS: Alarm link failure NE1
    EMS->>OP: Alarm LinkFail_NE1
    NE2->>EMS: Alarm link failure NE2 within the time window
    Note over EMS: rule cable_break matches, Root Cause Error generated
    EMS->>OP: cease LinkFail_NE1
    EMS->>OP: Alarm PhysicalCableBroken
    NE1->>EMS: link failure NE1 ceased
    Note over EMS: pattern gone
    EMS->>OP: cease PhysicalCableBroken
    EMS->>OP: Alarm LinkFail_NE2 (still prevalent, stands for itself)
```

</details>

A rule may also require the Dependees to be in a certain state (6.1.5): "poor incoming
power while the provider is still enabled" is correlated to "broken power cable".

### 8.5 Service outages (5.6)

![8.5 Service outages (5.6)](diagrams/architecture-12.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
sequenceDiagram
    participant C as Consumer
    participant P as Producer

    Note over C: supervises the delivered Service (Service Model, SLIs)
    C->>P: SLA violation (signal_sla_violation)
    Note over P: Observation Point sla_violation, Error SLAViolation (degrading)
    alt producer recovers
        P->>P: recovery procedure
    else producer cannot recover
        P-->>C: System Failure SLAViolation, state enabled and degraded
    end
    C->>P: SLA violation withdrawn
    P-->>C: Failure ceased
```

</details>

## 9. Information Model and Notifications

Every `SystemNode` owns exactly one Information Model (Appendix A, Req_4): a
`ManagementInformationModel` if it reports to a Managing System, else an
`InformationModel`; a `ServiceModel` can be passed in for a Service producer.

![9. Information Model and Notifications](diagrams/architecture-13.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
classDiagram
    class InformationModel {
        +managed_objects
        +notification_log
        +add_managed_object()
        +read(dn)
        +exposed_state()
        +subscribe(callback, discriminator)
        +publish(notification)
    }
    class ManagementInformationModel {
        +mib()
    }
    class ServiceModel {
        +add_service(id, sla)
        +update_sli()
        +violated_slis()
    }
    class ManagedObject {
        +mo_class
        +instance_id
        +attributes
        +relations
        +dn
    }
    class Notification {
        +source_system
        +managed_object
        +event_time
        +sequence_number
    }
    class StateNotification {
        +operational_state
        +availability_status
        +previous_operational_state
    }
    class FailureNotification {
        +is_raise
        +failure
    }
    class AlarmNotification

    InformationModel <|-- ManagementInformationModel
    InformationModel <|-- ServiceModel
    InformationModel "1" o-- "*" ManagedObject
    InformationModel ..> Notification : publishes
    Notification <|-- StateNotification
    Notification <|-- FailureNotification
    FailureNotification <|-- AlarmNotification
```

</details>

What a System publishes (Appendix A, Req_2):

| Event | Notification | Managed Object referenced |
|---|---|---|
| External State changed | `StateNotification` | the System's own MO `System=<id>` |
| System Failure raised or ceased, receiver is another System | `FailureNotification` | the MO of the failed entity |
| ... receiver is a Managing System | `AlarmNotification` | the MO of the failed entity ("an MO for every Alarm") |

Subscribers pass a discriminator that selects what they want (ITU-T X.734). Solicited
access (Req_3): `InformationModel.read(dn)` and `SystemNode.exposed_state()`, which
includes the Exposed State of the sub-Systems (Req_5).

## 10. AI Framework

### 10.1 The learning loop (5.5.3 - 5.5.6)

![10.1 The learning loop (5.5.3 - 5.5.6)](diagrams/architecture-14.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    ST["FH Agent<br/>Stereotypes"]
    SRC["Other sources<br/>telemetry, inventory"]
    subgraph AIF [AI Framework]
        direction TB
        OL["Online learner<br/>Q-values, classifier, co-occurrence"]
        H["Knowledge base handler"]
        KB[("Knowledge Base<br/>facts + ontology")]
        DM["Data mining functions"]
        OL -- "Fault Thread experience" --> KB
        H -- "facts" --> KB
        KB -- "facts" --> DM
        DM -- "new facts:<br/>learned associations" --> KB
    end
    APPLY["apply_ai_parameters()"]
    ST -- "every completed Fault Thread" --> OL
    ST -- "every Abnormal Condition Cycle" --> H
    SRC --> H
    DM -- "rules and parameters" --> APPLY
    OL -- "learned rules,<br/>recovery ranking" --> APPLY
    APPLY -- "guard criteria, filter times,<br/>rules, recovery order" --> ST
```

</details>

Learning (inserting experience) is automatic after every Fault Thread. Pushing the
learned parameters into the Stereotypes is an explicit step, `apply_ai_parameters()`,
so that the moment the agent's behaviour changes is under control.

### 10.2 The data mining process (5.5.1.2)

Every data mining function is a subclass of `DataMiningFunction` and runs the same
five steps:

![10.2 The data mining process (5.5.1.2)](diagrams/architecture-15.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
    S["1 select<br/>relevant facts"] --> N["2 normalize<br/>analysable form"] --> A["3 analyze<br/>findings"] --> C{"4 conclude<br/>reliable?"} -- yes --> G["5 generate<br/>rules / facts"]
    C -- no --> D([discarded])
```

</details>

| Data mining function | For Stereotype | Mines from | Produces |
|---|---|---|---|
| `GuardThresholdMiner` | condition detection | normal telemetry | guard threshold (percentile of normal values) |
| `calibrate_timeseries_detectors` | condition detection | normal sensor time series | trained LSTM Autoencoder and its error threshold |
| `FilterParameterMiner` | filter | Abnormal Condition Cycles that stayed transient | duration of the time filter |
| `SuppressionRuleMiner` | suppression | Fault Threads during Dependee outages | rule (Lower layer Service Fault, Error Type) |
| `CorrelationRuleMiner` | correlation | CONNECTED_TO relations, learned associations | correlation rules |
| `TopologyAssociationMiner` | the Knowledge Base itself | entities that raise the same Error together | relation ASSOCIATED_WITH, fact LearnedAssociation |
| `OnlineRecoveryBandit` | recovery | outcome of recovery procedures | order of the recovery chain (Q-values) |
| `OnlineRecoveryBandit` | correlation, suppression | Errors that occur together, online | proposed rules |

### 10.3 Ontology lifting (5.5.1.1, 5.5.1.3)

The ontology holds the known classes, attributes and relations. Inserting a fact of a
new class, with a new attribute, or a new kind of relation extends it (B U A). Example:
the online learner adds the relation `CORRELATES_WITH` the first time it finds two
Error Types that keep occurring together.

### 10.4 LSTM Autoencoder condition detection

![10.4 LSTM Autoencoder condition detection](diagrams/architecture-16.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    S(["new sample"]) --> W["sliding window<br/>the last N samples"]
    W --> Z["normalize<br/>with the learned mean and deviation"]
    Z --> ENC["LSTM encoder"]
    ENC --> L["latent vector<br/>the bottleneck"]
    L --> DEC["LSTM decoder"]
    DEC --> RW["reproduced window"]
    RW --> ERR["reconstruction error<br/>mean squared difference between<br/>the window and its reproduction"]
    Z --> ERR
    ERR --> G{"error greater than<br/>the learned threshold?"}
    G -- "yes" --> AC(["Abnormal Condition set"])
    G -- "no" --> NOK(["normal"])
```

</details>

Trained on normal data only, the autoencoder reproduces normal waveforms well and
abnormal ones badly, so it detects pattern anomalies that stay inside the normal
minimum and maximum. Because the detector flickers on noise, it is combined with
`CompositeFilter(LeakyBucketFilter, TimeFilter)`.

### 10.5 Root cause classification

`train_root_cause_model` trains a Random Forest on labelled fault episodes
(resource type, Error Type, Dependee state, burst rate, metric deviation);
`predict_root_cause` returns the label and its probability. The online learner
maintains an incremental classifier (stochastic gradient descent) with the labels
ROOT_CAUSE / SUPPRESS_SECONDARY that is updated after every Fault Thread.

## 11. Resource model and the base station example

A resource object is a System of its own with a resource controller that hosts its FH
Agent (6.1.3). `ResourceModel` builds such Systems and their bindings.
`bts_transport.build_bts_transport()` creates the transport resources of a base
station (Appendix B, Figure 54, simplified). An arrow means "depends on": the resource
at the tail of the arrow needs the resource at its head:

![11. Resource model and the base station example](diagrams/architecture-17.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    MME(["Service: MME Control Plane<br/>redundant over the S1-C endpoints"]) --> S1["S1-C EP 1..n"]
    IBC(["Service: Inter BTS Control Plane<br/>redundant over the X2-C endpoints"]) --> X2["X2-C EP 1..n"]
    CELL(["Service: Cell Access<br/>redundant over the GTP-U paths"]) --> GTP["GTP-U Path EP 1..n"]
    S1 --> A1["SCTP Association<br/>redundant over its paths"]
    X2 --> A2["SCTP Association<br/>redundant over its paths"]
    A1 --> P1["SCTP Path 1..m"]
    A2 --> P2["SCTP Path 1..m"]
    GTP --> UDP["UDP Host"]
    OM["OM Channel"] --> IP
    P1 --> IP["IP Device"]
    P2 --> IP
    UDP --> IP
    IP --> VLAN["VLAN Termination"]
    VLAN --> MAC["Ethernet MAC Termination"]
    MAC --> PORT["SFP Port"]
    PORT --> TRX["SFP Transceiver<br/>Ethernet link supervision"]
```

</details>

| Situation | Alarm view |
|---|---|
| Ethernet link fails | Ethernet Link Failure + MME-BTS Control Plane Missing + Inter BTS Control Plane Missing + Cell Failure |
| one SCTP path of an endpoint fails | SCTPPathFailure for that path only |
| all paths of one of two S1-C endpoints fail | the path alarms + MME-BTS Control Plane Degraded |
| all S1-C endpoints lost | the path alarms + MME-BTS Control Plane Missing |
| one of two GTP-U paths fails | GTPUPathFailure + RAB Failure |

For the link failure the Failure Notification Issuing Accuracy (Appendix A) is 1.0:
every issued alarm is valid and no valid alarm is missing.

## 12. Trouble shooting support

Appendix D asks for detailed, consistent, accurately time-stamped information for the
trouble shooter. `troubleshooting.py` provides:

| Function | Class | Notes |
|---|---|---|
| Logging (D.I) | `LogService`, `Log`, `LogRecord` | logs of the Information Model's Notifications, each with a discriminator; records carry the event time and the logged time; logs can be suspended and are bounded |
| Performance monitoring (D.II) | `PerformanceCounters` | counters of conditions, Errors, suppressions, recoveries and reports per FH Agent |
| Tracing (D.III) | `TraceRecorder` | state variables (recorded on change) and events (trace points); off by default |
| Post mortem dump (D.IV) | `post_mortem_dump`, `save_post_mortem_dump` | snapshot of State, Observation Points, Errors, Failures, recent Fault Threads, counters and trace as JSON |

## 13. Deployment as distributed service nodes

`service_node.py` runs one `SystemNode` as a web service. Every node publishes its
State changes and its alarms to Redis; a node subscribes to the State channel and
reacts to the State of the Systems it depends on. The alarm channel is there for any
alarm consumer, e.g. an OSS:

![13. Deployment as distributed service nodes](diagrams/architecture-18.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    TEL(["telemetry source"])
    OPS(["operator"])
    subgraph C1 [container eth-port]
        N1["SystemNode BTS_EthPort_0<br/>role RESOURCE"]
    end
    subgraph C2 [container sctp-path]
        N2["SystemNode BTS_SCTP_Path_0<br/>role PROTOCOL<br/>depends on BTS_EthPort_0"]
    end
    subgraph C3 [container manager]
        N3["SystemNode EMS_NetworkManager<br/>role MANAGER with AI Framework"]
    end
    R[("Redis publish/subscribe<br/>channel fha:state_notifications<br/>channel fha:alarms")]
    EXT(["alarm consumer<br/>e.g. an OSS"])
    TEL -- "HTTP POST /telemetry" --> N1
    OPS -- "HTTP GET /status" --> N1
    OPS -- "HTTP GET /status" --> N2
    OPS -- "HTTP GET /status" --> N3
    N1 -- "publishes its State changes<br/>and its alarms" --> R
    N2 -- "publishes its State changes<br/>and its alarms" --> R
    N3 -- "publishes its State changes<br/>and its alarms" --> R
    R -- "State of its Dependee<br/>BTS_EthPort_0" --> N2
    R -. "fha:alarms" .-> EXT
```

</details>

Each node also runs a background task that polls its time-based filters once per
second. Configuration is by environment variables (see [DELIVERY.md](DELIVERY.md)).

## 14. Class overview

![14. Class overview](diagrams/architecture-19.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
classDiagram
    direction LR
    class SystemNode {
        +system_id
        +external_state
        +dependees
        +dependers
        +sub_systems
        +superior
        +add_dependee()
        +remove_dependee()
        +add_subsystem()
        +observe_subsystem_failure()
        +signal_sla_violation()
        +inject_telemetry()
        +poll()
        +exposed_state()
    }
    class FaultHandlingAgent {
        +observation_points
        +detectors
        +filters
        +thread_history
        +performance
        +register_observation_point()
        +process_observation()
        +poll()
        +apply_ai_parameters()
    }
    class InformationModel {
        +managed_objects
        +read()
        +subscribe()
        +publish()
    }
    class LogService {
        +create_log()
        +records()
    }
    class TraceRecorder {
        +enabled
        +record_state()
        +record_event()
    }
    class AIParameterizationFramework {
        +kb
        +online_learner
        +data_mining_functions
        +observe_fault_thread()
        +run_data_mining()
        +sync_parameters_to_agent()
    }
    SystemNode *-- FaultHandlingAgent : fh_agent
    SystemNode *-- InformationModel : information_model
    SystemNode *-- LogService : log_service
    SystemNode *-- TraceRecorder : trace
    FaultHandlingAgent o-- AIParameterizationFramework : ai_framework, optional
```

</details>

A `SystemNode` refers to other `SystemNode` objects in three roles: its `dependees`
(the Systems it depends on), its `dependers` (the Systems that depend on it) and its
`sub_systems` with their `superior`.

The Stereotypes owned by one FH Agent:

![14. Class overview](diagrams/architecture-20.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
classDiagram
    direction LR
    class FaultHandlingAgent
    class ConditionDetection {
        +guard_fn
        +fault_state
        +evaluate()
    }
    class LSTMAutoencoderConditionDetection {
        +reconstruction_threshold
        +train_baseline()
    }
    class BaseFilter {
        +is_permanent_active
        +process()
        +poll()
    }
    class ErrorManifestation {
        +active_errors
        +manifest()
    }
    class Suppression {
        +rules
        +held
        +should_suppress()
        +release_unsuppressed()
    }
    class Correlation {
        +rules
        +active_roots
        +evaluate()
    }
    class Recovery {
        +procedures
        +attempt_recovery()
    }
    class Reporting {
        +active_failures
        +history_log
        +event_log
        +report()
        +withdraw()
        +acknowledge()
        +clear()
    }
    FaultHandlingAgent *-- ConditionDetection : one per detector
    FaultHandlingAgent *-- BaseFilter : one per condition
    FaultHandlingAgent *-- ErrorManifestation
    FaultHandlingAgent *-- Suppression
    FaultHandlingAgent *-- Correlation
    FaultHandlingAgent *-- Recovery
    FaultHandlingAgent *-- Reporting
    ConditionDetection <|-- LSTMAutoencoderConditionDetection
```

</details>

The filter models:

![14. Class overview](diagrams/architecture-21.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
classDiagram
    direction LR
    class BaseFilter {
        +is_permanent_active
        +process(abnormal_condition)
        +poll(now)
    }
    class PassThroughFilter
    class TimeFilter {
        +duration_sec
        +reset_duration_sec
    }
    class LeakyBucketFilter {
        +leak_rate
        +raise_threshold
        +reset_threshold
        +bucket_level
    }
    class FrequencyFilter {
        +window_sec
        +raise_frequency
        +clear_frequency
    }
    class CountingFilter {
        +threshold_count
        +quiet_period_sec
        +external_reset()
    }
    class CompositeFilter {
        +filters
    }
    BaseFilter <|-- PassThroughFilter
    BaseFilter <|-- TimeFilter
    BaseFilter <|-- LeakyBucketFilter
    BaseFilter <|-- FrequencyFilter
    BaseFilter <|-- CountingFilter
    BaseFilter <|-- CompositeFilter
```

</details>

## 15. Design decisions

1. **One generic agent, behaviour from data.** The Stereotypes are generic classes;
   what a System does is given by the Observation Points, detectors, filters, rules
   and procedures registered with its agent (5.5.2). This is what allows the AI
   Framework to parameterize an agent without changing it.
2. **Event time everywhere.** Observations carry the time they were made
   (`timestamp`); filters, Errors, reports, Notifications and logs use that time, not
   the time of processing (Appendix D). It also makes the behaviour deterministic and
   testable without waiting.
3. **Filters are driven by events and by time.** A filter that depends on durations
   cannot be purely event driven, hence `process` and `poll`.
4. **The Fault state belongs to the condition detection function**, not to the
   Observation Point, so several detectors can observe one point (5.4.1).
5. **Dependency faults are expressed as an Error** ('Lower layer Service Fault') and
   suppression refers to that Error, never to a particular Dependee (6.1.5).
6. **Reports only on change.** The reporting Stereotype returns nothing when the
   environment would learn nothing new. This is what keeps the notification accuracy high.
7. **Learning is automatic, applying is explicit** (`apply_ai_parameters`).
8. **Synchronous propagation in process, publish/subscribe between processes.**
   `SystemNode` propagates State changes by direct calls and returns every System
   Failure that resulted; `service_node` does the same over Redis.

## 16. O-RAN fault management of an O-RU

Module `oran_fm.py` applies the FH Agent to an O-RAN Radio Unit (O-RU). It follows two
documents in this folder:

* [Alarm Raise-Cease and Reporting](<Alarm Raise-Cease and Reporting.pdf>): how the
  alarms of an O-RU come about;
* [O-RAN.WG4.TS.MP.0](O-RAN.WG4.TS.MP.0-R005-v22.00.pdf), clause 11 "Fault management",
  Annex A "Common alarm definition" and the YANG module o-ran-fm (Annex D.2.5): what the
  O-RU shows of its alarms on the management plane (M-Plane).

Clause numbers in this section, e.g. (11.4), refer to the O-RAN specification.

### 16.1 Where it fits

Every system function of the O-RU (fan supervision, port transceiver, synchronisation,
...) has its own FH Agent with all seven Stereotypes. What such an agent cannot solve
by itself it reports. These reports are the Observation Points of the O-RU's **fault
management function**, which is an FH Agent again: it detects the report, maps it to
an alarm and reports the alarm to the O-RU Controller.

![16.1 Where it fits](diagrams/architecture-22.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    subgraph SF ["System function of the O-RU, e.g. fan supervision"]
        direction TB
        D1["Fault detection"] --> E1["Error manifestation<br/>update state"]
        E1 --> S1["Suppression"]
        S1 --> C1["Correlation"]
        C1 --> R1["Recovery<br/>e.g. reset"]
        R1 --> P1["Reporting"]
    end
    subgraph FM ["Fault management function of the O-RU"]
        direction TB
        D2["Fault detection<br/>observe the report"] --> E2["Error manifestation<br/>mapping of alarm"]
        E2 --> P2["Reporting"]
        P2 --> AL[("active-alarm-list<br/>historical-alarm-list")]
    end
    P1 -- "System Failure<br/>raised or ceased" --> D2
    P2 -- "alarm-notif<br/>over the M-Plane" --> CT["O-RU Controller"]
    CT -- "get<br/>alarm list" --> AL
```

</details>

In the code the fault management function is `OranFaultManagement`. Its `node` is a
`SystemNode` whose sub-Systems are the system functions (section 8.3):

| Step in the figure | Code |
|---|---|
| System function with its FH Agent | a `SystemNode` with Observation Points, filters, suppression, recovery procedures |
| The report becomes an Observation Point of fault management | `OranFaultManagement.supervise(system_function, failure_type, definition)`, which uses `SystemNode.observe_subsystem_failure` |
| Mapping of alarm | `OranFaultManagement._on_failure_notification`: the report is looked up in the alarm table (`AlarmDefinition`) and becomes an `OranAlarm` |
| Alarm list | `active_alarms`, `get_active_alarm_list`, `get_historical_alarm_list` |
| Notification to the O-RU Controller | `subscribe` / `unsubscribe`; `attach_controller` if the Controller has an FH Agent of its own |

Because the system functions are ordinary Systems, everything of the previous sections
applies to them. A secondary fault is suppressed where it occurs (section 8.1), a fault
that the system function recovers from is never reported, and so neither becomes an
alarm. The O-RU Controller receives the root cause only.

### 16.2 Raising and clearing an alarm

![16.2 Raising and clearing an alarm](diagrams/architecture-23.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
sequenceDiagram
    participant F as Fan supervision<br/>FH Agent
    participant M as O-RU fault<br/>management
    participant C as O-RU Controller

    C->>M: subscribe to alarm-notif
    C->>M: get active-alarm-list
    M-->>C: alarms raised before
    Note over F: fan stops, recovery fails
    F->>M: System Failure raised
    Note over M: filter, then map to fault-id 5
    M->>M: add to active-alarm-list
    M->>C: alarm-notif, is-cleared false
    Note over F: fan runs again
    F->>M: System Failure ceased
    M->>M: remove from active-alarm-list,<br/>add to historical-alarm-list
    M->>C: alarm-notif, is-cleared true
```

</details>

* The O-RU sends `<alarm-notif>` only when an alarm is added to or removed from the
  active-alarm-list, never for alarms that are already active (11.2). The Controller
  therefore reads the active-alarm-list after it has subscribed (11.1, 11.3).
* A subscription can be limited to some fault severities (11.3). Any number of clients
  can subscribe and read the list; on a shared O-RU there is no access control on fault
  management (19.8).
* The O-RU is expected to keep alarms from toggling unreasonably fast, for example by
  time filtering (Annex A.1). `supervise` takes a filter of section 5 for this, and
  `OranFaultManagement.poll` lets the time pass for it.
* The historical-alarm-list is optional (11.6). It receives every cleared alarm with
  is-cleared set to true; the oldest entries are aged out.

### 16.3 What identifies an alarm

An alarm instance is identified by fault-id, fault-source and fault-severity (11.4).

![16.3 What identifies an alarm](diagrams/architecture-24.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    R(["raise alarm<br/>fault-id, fault-source, fault-severity"]) --> Q1{"same id, source<br/>and severity<br/>already raised?"}
    Q1 -- "yes" --> N1(["nothing changes<br/>no notification"])
    Q1 -- "no" --> Q2{"same id and source<br/>raised with another<br/>severity?"}
    Q2 -- "no" --> A1["add the alarm<br/>notify: is-cleared false"]
    Q2 -- "yes" --> A2["add the new alarm and<br/>clear the previous one<br/>at the same time"]
    A2 --> A3["notify both:<br/>new is-cleared false<br/>previous is-cleared true"]
```

</details>

* The same fault-id can be active for several fault sources, and one fault source can
  have alarms with several fault-ids; they are independent (11.4).
* Of the alarms with the same fault-id and fault-source only one severity is in the
  active-alarm-list at a time (11.4).
* Alarms of severity WARNING are excluded from both alarm lists (11.1). The
  implementation notifies them when they are raised and cleared; this is a reading of
  the specification, see [SPEC_ALIGNMENT.md](SPEC_ALIGNMENT.md), section 6.
* When the element that is the fault-source is deleted, its alarms are removed. This
  counts as clearing and is notified, so that all clients stay aligned (11.1, 11.2):
  `delete_fault_source`. If the element is a supervised system function its supervision
  ends too (`SystemNode.remove_subsystem`), also when a filter would still hold the alarm.
* fault-id is a 16 bit number. The ids of the common alarms are defined in Annex A;
  the range 1000 to 65535 is vendor specific (11.4): `AlarmDefinition.is_vendor_specific`.
* The fault-source names the origin of the alarm (11.4, Annex A.1). Inside the O-RU it
  is the name of an element of the data model (`FAULT_SOURCE_ELEMENTS`); outside it has
  a predefined form, e.g. an antenna line `tx-array-1:0` (`antenna_line_source`) or a
  carrier on an antenna line `tx-array-carrier-1/tx-array-1:0` (`tx_array_carrier_source`).
  Other elements that do not work because of the fault are the affected-objects.

### 16.4 Classes

![16.4 Classes](diagrams/architecture-25.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
classDiagram
    direction TB
    class OranFaultManagement {
        +ru_id
        +node : SystemNode
        +active_alarms
        +supervise(function, failure_type, definition)
        +raise_alarm(fault_id, fault_source, fault_severity)
        +clear_alarm(fault_id, fault_source)
        +delete_fault_source(fault_source)
        +get_active_alarm_list(severities)
        +get_historical_alarm_list()
        +subscribe(callback, severities)
        +unsubscribe(subscription_id)
        +attach_controller(controller, ...)
        +poll(now)
    }
    class OranAlarm {
        +fault_id
        +fault_source
        +fault_severity
        +is_cleared
        +event_time
        +affected_objects
        +fault_text
        +alarm_type
        +fault_name
        +to_dict()
    }
    class AlarmDefinition {
        +fault_id
        +fault_name
        +severities
        +alarm_type
        +sources
        +is_vendor_specific
        +severity_for(reported)
    }
    class SystemNode
    OranFaultManagement "1" o-- "1" SystemNode : node
    OranFaultManagement "1" o-- "*" OranAlarm : alarm lists
    OranFaultManagement "1" o-- "*" AlarmDefinition : alarm table
    SystemNode "1" o-- "*" SystemNode : system functions
```

</details>

`OranAlarm` has the leafs of the YANG module o-ran-fm; `to_dict()` returns them under
their YANG names. The five leafs fault-id, fault-source, fault-severity, is-cleared and
event-time are mandatory and always present (Annex A.1); the optional leafs
(affected-objects, fault-text, probable-cause, specific-problem,
proposed-repair-actions, additional-information, alarm-type, fault-name) are present
when they have a value.

The severity of an alarm comes from the report of the system function (CRITICAL if the
source cannot be used, MINOR if it still works, MAJOR otherwise) and is brought within
what the alarm definition allows by `AlarmDefinition.severity_for`.

### 16.5 The O-RU Controller as the next level

For the O-RU Controller an alarm is a fault to handle on its own level. With
`attach_controller` an alarm becomes an Observation Point of the Controller's FH Agent:
the Controller can correlate it with alarms of other units, start a recovery procedure
of its own (the client recovery action "Reset" of Annex A.1 forces a reset of the
O-RU) or report further. A change of severity does not interrupt the fault for the
Controller.

![16.5 The O-RU Controller as the next level](diagrams/architecture-26.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    SF["System functions<br/>FH Agents"] -- "System Failure" --> FM["O-RU fault management<br/>FH Agent"]
    FM -- "alarm" --> OC["O-RU Controller<br/>FH Agent"]
    OC -- "recovery<br/>e.g. reset the O-RU" --> FM
    OC -- "what it cannot solve" --> NX["next level<br/>e.g. management system"]
```

</details>

### 16.6 The common alarms

`COMMON_ALARMS` holds the common O-RU alarms of Annex A with the columns that identify
them. Their meaning, start and cancel conditions and the informative actions are in the
specification and are not copied into the code or into this document. An alarm that
does not apply to a hardware design or configuration is simply not supervised.

| fault-id | Name | Source | Severities | Alarm type |
|---|---|---|---|---|
| 1 | Unit temperature is high | Module | MAJOR, MINOR | ENVIRONMENTAL-ALARM |
| 2 | Unit dangerously overheating | Module | CRITICAL | ENVIRONMENTAL-ALARM |
| 3 | Ambient temperature violation | Module | MINOR | ENVIRONMENTAL-ALARM |
| 4 | Temperature too low | Module | CRITICAL, MINOR | ENVIRONMENTAL-ALARM |
| 5 | Cooling fan broken | Fan supervision | CRITICAL, MAJOR | EQUIPMENT-ALARM |
| 6 | No fan detected | Fan supervision | MINOR | EQUIPMENT-ALARM |
| 7 | Tuning failure | Antenna line | CRITICAL | EQUIPMENT-ALARM |
| 8 | Filter unit faulty | Antenna line | CRITICAL | EQUIPMENT-ALARM |
| 9 | Transmission quality deteriorated | Antenna line | MAJOR | QUALITY-OF-SERVICE-ALARM |
| 10 | RF Module overvoltage protection faulty | Module | MINOR | EQUIPMENT-ALARM |
| 11 | Configuring failed | Module | CRITICAL | PROCESSING-ERROR-ALARM |
| 12 | Critical file not found | Module | CRITICAL | PROCESSING-ERROR-ALARM |
| 13 | File not found | Module | MAJOR | PROCESSING-ERROR-ALARM |
| 14 | Configuration file corrupted | Module or antenna line | MAJOR | PROCESSING-ERROR-ALARM |
| 15 | Unit out of order | Module | CRITICAL | EQUIPMENT-ALARM |
| 16 | Unit unidentified | Module | MAJOR | PROCESSING-ERROR-ALARM |
| 17 | No external sync source | Module | MAJOR | EQUIPMENT-ALARM |
| 18 | Synchronisation Error | Module | CRITICAL | EQUIPMENT-ALARM |
| 19 | TX out of order | Antenna line | CRITICAL | EQUIPMENT-ALARM |
| 20 | RX out of order | Antenna line | CRITICAL | EQUIPMENT-ALARM |
| 21 | Increased BER detected on the optical connection | Module | MAJOR | QUALITY-OF-SERVICE-ALARM |
| 22 | Post-test failed | Module | CRITICAL | PROCESSING-ERROR-ALARM |
| 23 | FPGA SW update failed | Module | MAJOR | PROCESSING-ERROR-ALARM |
| 24 | Unit blocked | Module | CRITICAL | EQUIPMENT-ALARM |
| 25 | Reset Requested | Module | CRITICAL | EQUIPMENT-ALARM |
| 26 | Power Supply Faulty | Module | CRITICAL, MAJOR, MINOR | EQUIPMENT-ALARM |
| 27 | Power Amplifier faulty | Tx-array and/or antenna line | CRITICAL, MAJOR | EQUIPMENT-ALARM |
| 28 | C/U-plane logical Connection faulty | processing-element | MAJOR | COMMUNICATIONS-ALARM |
| 29 | Transceiver Fault | Module or port transceiver | CRITICAL | EQUIPMENT-ALARM |
| 30 | Interface Fault | Module | CRITICAL, MAJOR | EQUIPMENT-ALARM |
| 31 | Unexpected C/U-plane message content fault | Low-level tx or rx endpoint | MAJOR, MINOR, WARNING | COMMUNICATIONS-ALARM |
| 32 | Triggering failure of antenna calibration | Module | CRITICAL, MAJOR | PROCESSING-ERROR-ALARM |
| 33 | Dying Gasp | Module | CRITICAL | EQUIPMENT-ALARM |
| 34 | Clock source failure | Module | CRITICAL | EQUIPMENT-ALARM |
| 35 | Lost O-DU ID based Supervision | odu-id | MAJOR | COMMUNICATIONS-ALARM |
| 36 | Rx Signal quality deteriorated | Antenna line | MAJOR | QUALITY-OF-SERVICE-ALARM |
| 37 | High IQ Power | Tx-array-carrier per antenna line | CRITICAL, MAJOR | COMMUNICATIONS-ALARM |
| 38 | VSWR high | Antenna line or Connector | MAJOR, MINOR | EQUIPMENT-ALARM |
| 39 | Certificate About to Expire | Module | CRITICAL, MAJOR, MINOR | SECURITY-SERVICE-OR-MECHANISM-VIOLATION |
| 40 | Certificate Expired | Module | CRITICAL | SECURITY-SERVICE-OR-MECHANISM-VIOLATION |
| 41 | Generic Hardware Failure | Module or component | CRITICAL, MAJOR, MINOR | EQUIPMENT-ALARM |
| 42 | Certificate Re-issuance Failed | Module | CRITICAL | SECURITY-SERVICE-OR-MECHANISM-VIOLATION |
| 43 | CRL connection failure | Module | CRITICAL | SECURITY-SERVICE-OR-MECHANISM-VIOLATION |
| 44 | CRL past nextUpdate | Module | CRITICAL | SECURITY-SERVICE-OR-MECHANISM-VIOLATION |
| 45 | Abnormally High Unit Temperature | Module | CRITICAL, MAJOR, MINOR | EQUIPMENT-ALARM |

### 16.7 What is not included

The NETCONF protocol and the YANG/XML encoding, and configured subscriptions towards an
Event-Collector (11.5, clause 18). `subscribe`, `unsubscribe`, `get_active_alarm_list`
and `get_historical_alarm_list` stand for the NETCONF operations create-subscription,
close-session and get. See [SPEC_ALIGNMENT.md](SPEC_ALIGNMENT.md), section 6.
