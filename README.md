# AI and ML Framework Based Fault Handling Agent for 5G/6G

[![CI](https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/workflows/ci.yml/badge.svg)](https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/workflows/ci.yml)

## Delivery package and pipeline

| | Link | Path in the repository |
|---|---|---|
| **Complete delivery archive** (packages, documentation, test reports, container files) | [fault-handling-agent-system-1.0.0-delivery.zip](dist/fault-handling-agent-system-1.0.0-delivery.zip) | `dist/fault-handling-agent-system-1.0.0-delivery.zip` |
| **Installable package** (wheel) | [fault_handling_agent_system-1.0.0-py3-none-any.whl](dist/fault_handling_agent_system-1.0.0-py3-none-any.whl) | `dist/fault_handling_agent_system-1.0.0-py3-none-any.whl` |
| **Source distribution** | [fault_handling_agent_system-1.0.0.tar.gz](dist/fault_handling_agent_system-1.0.0.tar.gz) | `dist/fault_handling_agent_system-1.0.0.tar.gz` |
| **Checksums** (SHA-256) | [SHA256SUMS.txt](dist/SHA256SUMS.txt) | `dist/SHA256SUMS.txt` |
| **CI pipeline: runs and results** | <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/workflows/ci.yml> | - |
| **CI pipeline: definition** | [ci.yml](.github/workflows/ci.yml) | `.github/workflows/ci.yml` |
| **Test report** of the delivered version | [TEST_REPORT.md](reports/TEST_REPORT.md) | `reports/TEST_REPORT.md` |
| **Delivery guide** (build, install, Docker, release) | [DELIVERY.md](docs/DELIVERY.md) | `docs/DELIVERY.md` |

Rebuild the whole delivery with one command: `python build_delivery.py`
(runs the tests, builds the packages, assembles the archive, writes the checksums).
The pipeline compiles, type-checks, tests, packages and runs the containers on every
push and pull request.

## Workflows

The repository has one GitHub Actions workflow, **CI**, defined in
[.github/workflows/ci.yml](.github/workflows/ci.yml). It starts on every push to `main`,
on every pull request and by hand ("Run workflow").

| Workflow link | Where it leads |
|---|---|
| <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions> | All workflows and all runs of the repository |
| <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/workflows/ci.yml> | **CI** workflow: list of runs with their results; the button "Run workflow" starts it by hand |
| <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/workflows/ci.yml?query=branch%3Amain> | CI runs of the branch `main` |
| <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/workflows/ci.yml?query=event%3Apush> | CI runs started by a push |
| <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/workflows/ci.yml?query=event%3Apull_request> | CI runs started by a pull request |
| <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/workflows/ci.yml?query=event%3Aworkflow_dispatch> | CI runs started by hand |
| <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/workflows/ci.yml?query=is%3Afailure> | CI runs that failed |
| <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/blob/main/.github/workflows/ci.yml> | Definition of the workflow on GitHub (in the repository: [ci.yml](.github/workflows/ci.yml)) |
| <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/workflows/ci.yml/badge.svg> | Status badge of the workflow (shown at the top of this file) |
| <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/pulls> | Pull requests; each one shows the result of its CI run under "Checks" |

The jobs of the CI workflow, in the order they run. Each run page (first two links
above) lists them with their logs; the artifacts are at the bottom of the run page.

| Job | Name on GitHub | What it does | Artifact of the run |
|---|---|---|---|
| `test` | Test (Python 3.10), Test (Python 3.12) | byte-compiles the sources, type-checks them with Pyright, runs the test suite with coverage | `test-reports-python-3.10`, `test-reports-python-3.12` (the content of `reports/`) |
| `build` | Build and verify the package | builds the source distribution and the wheel, installs the wheel in a clean environment and runs `fha-verify` from it | `package` (the content of `dist/`) |
| `docker` | Build the image and run the distributed system | builds the container image, starts Redis and three nodes and checks that a link failure disables the dependent node | - |

The links on github.com show content once the workflow file is on the branch `main`
and has run at least once. The flow of the jobs is drawn in [CI loop](#ci-loop).

Author: Rajib Dash

This repository contains the design documents and the Python implementation
(`fault_handling_agent`, version 1.0.0) of the **Fault Handling Agent (FH Agent)**
described in [Fault Handling Agent Architecture and its Application](<docs/FH AI Agent Architecture and Application(ML Ops).pdf>).

## What it is FH Agent?

A network is a System of Systems: ports, protocol layers, boards, network elements,
management systems. Instead of one central fault management function, **every System
gets its own small FH Agent** that

1. Identifies problems within its own scope and limitations,
2. Tries hard to recover from them, and
3. If that fails, reports the **root cause** (and nothing else) to the next level within System.

The output of a lower level agent (a System Failure / Alarm) is an observation for the
agent on the next level, so faults are handled as close to their origin as possible and
only what cannot be solved locally travels upward.

An FH Agent is built from **seven functional Stereotypes**. An optional **AI Framework**
learns from what the agent does and supplies the Stereotypes' parameters and rules.

![What it is](docs/diagrams/readme-01.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    OP(["Observation Points<br/>registers, counters, timers,<br/>State and Alarms of other Systems"])
    OP --> CD["1 Condition detection<br/>guard criterion broken?"]
    CD -- "Abnormal Condition" --> FI["2 Filter<br/>is the condition permanent?"]
    FI -- "Permanent Abnormal Condition" --> EM["3 Error manifestation<br/>the System knows it has an Error"]
    EM -- "Error" --> SU{"4a Suppression<br/>is it only a consequence<br/>of another fault?"}
    SU -- "yes" --> X(["nothing reported<br/>secondary fault"])
    SU -- "no" --> CO["4b Correlation<br/>replace several Errors<br/>by their Root Cause Error"]
    CO -- "Root Cause Error" --> RE{"5 Recovery<br/>can the System<br/>heal itself?"}
    RE -- "yes" --> OK(["System healed<br/>nothing reported"])
    RE -- "no" --> RP["6 Reporting<br/>expose the Root Cause"]
    RP --> SF(["System Failure / Alarm<br/>to the next level"])
```

</details>

The optional AI Framework closes a learning loop around the agent:

![What it is](docs/diagrams/readme-02.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
    AG["FH Agent<br/>7 Stereotypes"] -- "experience of every<br/>Fault Thread" --> KB[("Knowledge<br/>Base")]
    KB --> DM["Data mining<br/>and learning"]
    DM -- "guard criteria, filter times,<br/>rules, recovery order" --> AG
```

</details>

More diagrams and all flows are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Documentation

| Document | Content |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Architecture of the implementation with diagrams: Fault Thread flow, state graphs, class model, sequences, AI Framework loop, deployment |
| [docs/SPEC_ALIGNMENT.md](docs/SPEC_ALIGNMENT.md) | Section by section mapping of the specification to source modules and tests; deviations and what is not implemented |
| [docs/DELIVERY.md](docs/DELIVERY.md) | How to build, test, package, containerize and release the delivery |
| [reports/TEST_REPORT.md](reports/TEST_REPORT.md) | Latest test results and coverage |
| [docs/FH AI Agent Architecture and Application(ML Ops).pdf](<docs/FH AI Agent Architecture and Application(ML Ops).pdf>) | The specification this implementation follows |
| [docs/6G_RAN_Fault_Handling_Design_Specification.md](docs/6G_RAN_Fault_Handling_Design_Specification.md) | Design specification (Markdown) |
| [docs/ML_Architecture_Design.md](docs/ML_Architecture_Design.md) | ML architecture vision, with implementation status |
| [docs/Alarm Raise-Cease and Reporting.pdf](<docs/Alarm Raise-Cease and Reporting.pdf>) | Design of alarm raise, cease and reporting in an O-RAN Radio Unit: the FH Agents of the system functions feed the fault management function, which keeps the alarm list for the O-RU Controller. Implemented in `oran_fm.py` |
| [docs/O-RAN.WG4.TS.MP.0-R005-v22.00.pdf](docs/O-RAN.WG4.TS.MP.0-R005-v22.00.pdf) | O-RAN management plane specification. Its fault management part (clause 11, Annex A, YANG module o-ran-fm) is implemented in `oran_fm.py`; see [docs/SPEC_ALIGNMENT.md](docs/SPEC_ALIGNMENT.md), section 6 |

## Repository structure

```text
.
├── README.md                       # This file collect all details about workflow and what FH Agent
├── pyproject.toml                  # Package metadata, dependencies, tool configuration
├── requirements.txt                # Details about complete development environment
├── MANIFEST.in                     # Shows additional files of the source distribution
├── run_tests.py                    # Runs the test suite and writes reports/
├── build_delivery.py               # Helps to build the complete delivery into dist/
├── Dockerfile                      # Container image of one FH Agent service node
├── docker-compose.yml              # Three nodes + Redis as a distributed system
├── .dockerignore
├── .gitignore
├── AI-ML-Fault_Handling_Agent_Design.code-workspace
├── .vscode/
│   └── settings.json               # Editor settings (interpreter, import paths, pytest)
├── .github/
│   └── workflows/
│       └── ci.yml                  # CI loop: compile, type check, test, build, containers
├── dist/                           # The delivery (built by build_delivery.py)
│   ├── fault-handling-agent-system-1.0.0-delivery.zip   # Yes, complete delivery archive
│   ├── fault_handling_agent_system-1.0.0-py3-none-any.whl   # Yes, installable package
│   ├── fault_handling_agent_system-1.0.0.tar.gz         # Yes, source distribution
│   └── SHA256SUMS.txt              # Checksums of the three files
├── docs/
│   ├── ARCHITECTURE.md             # Details of architecture, diagrams and flows of the implementation
│   ├── SPEC_ALIGNMENT.md           # Specification -> code -> test traceability
│   ├── DELIVERY.md                 # Build, package, container and release guide
│   ├── diagrams/                   # The diagrams of the documentation as PNG images
│   ├── render_diagrams.py          # Renders the Mermaid diagrams to docs/diagrams/
│   ├── 6G_RAN_Fault_Handling_Design_Specification.md # Extraction info from Fault Handling design document
│   ├── ML_Architecture_Design.md   # Extraction info for ML Framework
│   ├── FH AI Agent Architecture and Application(ML Ops).pdf # Full design specification for Fault Handling and management.
│   ├── Alarm Raise-Cease and Reporting.pdf # A try to view difference between FH and FM
│   └── O-RAN.WG4.TS.MP.0-R005-v22.00.pdf # O-RAN M-Plane specification for Fault handling part
├── reports/
│   ├── TEST_REPORT.md              # Summary of the latest test run
│   ├── junit.xml                   # Result of every test case (JUnit XML)
│   ├── coverage.xml                # Line coverage (Cobertura XML)
│   └── test_output.txt             # Complete console output of the test run
├── src/
│   └── fault_handling_agent/       # The Python package built
│       ├── __init__.py             # Public APIs and version
│       ├── models.py               # Information entities (Fault, Error, Failure, State, ...)
│       ├── stereotypes.py          # The 7 functional Stereotypes and the filter models
│       ├── agent_system.py         # FaultHandlingAgent and SystemNode (System of Systems)
│       ├── information_model.py    # Managed Objects, Notifications, event reporting
│       ├── ai_framework.py         # Knowledge Base, data mining, online learning
│       ├── timeseries_detector.py  # LSTM Autoencoder condition detection (PyTorch)
│       ├── resource_model.py       # Resource objects and dynamic bindings
│       ├── bts_transport.py        # Application example: base station transport
│       ├── oran_fm.py              # O-RAN fault management of an O-RU: alarm lists, alarm notifications
│       ├── accuracy.py             # Failure Notification Accuracy measures
│       ├── troubleshooting.py      # Log service, counters, tracing, post mortem dump
│       ├── service_node.py         # One System as a web service (FastAPI + Redis)
│       └── train_and_test.py       # Traning and end-to-end verification scenarios (`fha-verify`)
└── test/
    ├── test_stereotypes.py         # Each Stereotype on its own
    ├── test_filters.py             # The filter models
    ├── test_fault_handling_agent.py  # Fault Threads within one agent
    ├── test_system_node.py         # dependencies, redundancy, hierarchy, service outages
    ├── test_information_model.py   # Managed Objects, Notifications, Exposed State
    ├── test_ai_framework.py        # Knowledge Base, data mining, learning loop
    ├── test_lstm_anomaly_detection.py  # LSTM Autoencoder detector end to end
    ├── test_bts_transport.py       # Alarm storm scenario and resource model
    ├── test_oran_fm.py             # O-RAN alarm lists, notifications, common alarms, mapping from FH Agents
    ├── test_accuracy.py            # Notification accuracy measures
    ├── test_troubleshooting.py     # Logging, counters, tracing, dump
    ├── test_service_node.py        # HTTP interface of the service node
    └── test_e2e_scenarios.py       # The verification scenarios of train_and_test.py
```

Folders created by the tools and not committed: `.venv/` (virtual environment),
`build/`, `.pytest_cache/`.

Every diagram in the documentation is shown as an image, so it is visible in any
Markdown viewer; its Mermaid source is kept in the collapsible block
"Diagram source (Mermaid)" below the image.

## Quick start

Requirements: Python 3.10 or newer (developed and tested with 3.12).

```bash
git clone https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design.git
cd AI-ML-Fault_Handling_Agent_Design

python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -e ".[service,dev]"           # the package (editable) with all tools

fha-verify                                # run the end-to-end verification scenarios
python run_tests.py                       # run all tests, write reports/
```

In VS Code, open the folder (or the `.code-workspace` file) and select the interpreter
`.venv/bin/python`; the workspace settings already point to it.

### Using the library

```python
from fault_handling_agent import ConditionDetection, ObservationPoint, SystemNode

# Two Systems: the IP interface depends on the Ethernet port
eth = SystemNode("EthPort", is_managed_boundary=True)
ip = SystemNode("IPInterface", is_managed_boundary=True)
ip.add_dependee(eth)

# The Ethernet port observes "loss of signal"; the IP interface observes reachability
eth.fh_agent.register_observation_point(
    ObservationPoint("los", "EthPort", "los_bits", current_value=0),
    ConditionDetection("los", "LOS", lambda bits: bits >= 10),
    error_type="EthernetLinkFailure")
ip.fh_agent.register_observation_point(
    ObservationPoint("arp", "IPInterface", "reachable", current_value=True),
    ConditionDetection("arp", "Unreachable", lambda reachable: not reachable),
    error_type="IPInterfaceDown")

alarms = eth.inject_telemetry("los", 10)      # the link fails
print([(a.failed_entity, a.failure_type) for a in alarms])
# [('EthPort', 'EthernetLinkFailure')]        -> one Root Cause Alarm

print(ip.external_state.to_dict())
# {'operational_state': 'disabled', 'availability_status': ['dependent']}

print(ip.inject_telemetry("arp", False))      # the consequence on the IP layer
# []                                          -> suppressed as a secondary fault
```

### Running the base station example (Appendix B of the specification)

```python
from fault_handling_agent.bts_transport import build_bts_transport

bts = build_bts_transport()                   # 28 resources, one FH Agent each
bts.set_ethernet_link(up=False)               # break the backhaul link
print(bts.alarm_view())
# [('BTS1_Cell_Access', 'Cell Failure'),
#  ('BTS1_Inter_BTS_Control_Plane', 'Inter BTS Control Plane Missing'),
#  ('BTS1_MME_Control_Plane', 'MME-BTS Control Plane Missing'),
#  ('BTS1_SFP_Transceiver', 'Ethernet Link Failure')]
```

One link failure, four alarms: the root cause and one per lost Service. No alarm storm.

## Testing and test reports

```bash
python run_tests.py            # all tests + coverage, reports written to reports/
python -m pytest               # tests only
python -m pytest test/test_filters.py -v
pyright                        # static type check of src/ and test/
python -m compileall -q src test run_tests.py build_delivery.py   # byte-compile everything
```

The latest results are in [reports/TEST_REPORT.md](reports/TEST_REPORT.md).
The CI loop runs the same commands and publishes the reports as build artifacts.

## Building the delivery package

```bash
python build_delivery.py          # tests -> packages -> delivery archive -> checksums
```

creates in [`dist/`](dist):

| File | Content |
|---|---|
| [`fault-handling-agent-system-1.0.0-delivery.zip`](dist/fault-handling-agent-system-1.0.0-delivery.zip) | the complete delivery: both packages, documentation with diagrams, the specification, test reports, container files |
| [`fault_handling_agent_system-1.0.0-py3-none-any.whl`](dist/fault_handling_agent_system-1.0.0-py3-none-any.whl) | the installable package (wheel) |
| [`fault_handling_agent_system-1.0.0.tar.gz`](dist/fault_handling_agent_system-1.0.0.tar.gz) | the source distribution: package sources, tests, test reports, Markdown documentation, Dockerfile, docker-compose.yml |
| [`SHA256SUMS.txt`](dist/SHA256SUMS.txt) | SHA-256 checksums; verify with `shasum -a 256 -c SHA256SUMS.txt` |

`python -m build` alone builds only the wheel and the source distribution.

Install the wheel anywhere with

```bash
pip install fault_handling_agent_system-1.0.0-py3-none-any.whl             # core library
pip install "fault_handling_agent_system-1.0.0-py3-none-any.whl[service]"  # + web service node
fha-verify                                                                  # check the installation
```

## Docker image and distributed system

```bash
# Build the image of one FH Agent service node
docker build -t fault-handling-agent:1.0.0 .

# Run one node (needs a reachable Redis for the connection to other nodes)
docker run --rm -p 8000:8000 \
    -e SYSTEM_ID=BTS_EthPort_0 -e ROLE=RESOURCE \
    -e REDIS_URL=redis://host.docker.internal:6379 \
    fault-handling-agent:1.0.0

# Or start Redis and three connected nodes at once
docker compose up --build -d
curl -X POST localhost:8001/telemetry -H 'Content-Type: application/json' \
     -d '{"op_id": "op_eth_los", "value": 10}'        # Ethernet link failure
curl localhost:8002/status                             # the SCTP path is disabled/dependent
docker compose down
```

Details, environment variables and the release checklist are in
[docs/DELIVERY.md](docs/DELIVERY.md).

## CI loop

The workflow [.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every push to
`main`, on every pull request and on demand:

![CI loop](docs/diagrams/readme-03.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
    P([push / pull request]) --> T
    subgraph T [test - Python 3.10 and 3.12]
        direction TB
        C[byte-compile] --> Y[pyright type check] --> U[run_tests.py] --> R[/reports artifact/]
    end
    T --> B
    T --> D
    subgraph B [build]
        direction TB
        W[python -m build] --> I[install wheel in clean venv] --> V[fha-verify] --> A[/package artifact/]
    end
    subgraph D [docker]
        direction TB
        G[docker compose up --build] --> S[link failure via HTTP] --> Q[dependent node is disabled]
    end
```

</details>

Results: <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/workflows/ci.yml>

## Mapping of the specification to the code

| Specification | Implemented in |
|---|---|
| 2.2 Definitions, 4.2 Three Universe Model | `models.py` |
| 5.2 Fault Threads, 5.3 Inter-System fault handling | `agent_system.py` |
| 5.4 The seven Stereotypes, filter models | `stereotypes.py` |
| 5.5 AI Framework: Knowledge Base, data mining, learning | `ai_framework.py`, `timeseries_detector.py` |
| 5.6 Service outages, 5.7 State handling | `agent_system.py`, `models.py`, `information_model.py` |
| 5.8 Runtime trouble shooting, 5.9 Recovery procedures | `stereotypes.py`, `agent_system.py` |
| 6.1 Resource modelling, dynamic bindings | `resource_model.py` |
| 6.2 Information Model, Appendix A requirements | `information_model.py`, `accuracy.py` |
| Appendix B Base station transport example | `bts_transport.py` |
| Appendix D Trouble shooting support | `troubleshooting.py` |
| *Alarm Raise-Cease and Reporting*: system function FH Agents feeding the O-RU fault management function | `oran_fm.py` (`OranFaultManagement.supervise`, `attach_controller`) |
| O-RAN.WG4.TS.MP.0 clause 11 Fault management: alarm lists, alarm notification, subscription, fault sources | `oran_fm.py` (`OranFaultManagement`, `OranAlarm`) |
| O-RAN.WG4.TS.MP.0 Annex A Common alarm definition, YANG module o-ran-fm | `oran_fm.py` (`COMMON_ALARMS`, `AlarmDefinition`, `OranAlarm.to_dict`) |

The complete mapping with tests and deviations is in
[docs/SPEC_ALIGNMENT.md](docs/SPEC_ALIGNMENT.md).

## Things to know and technical debt

Points that anyone who takes this repository further should have in mind. They are
collected here from the other documents; the links lead to the details.

| Part | Content |
|---|---|
| [Where version 1.0.0 stands](#where-version-100-stands) | what was verified, and where |
| [Open points that need a decision or a confirmation](#open-points-that-need-a-decision-or-a-confirmation) | questions for the owner of the code |
| [Limits to remember when using the package](#limits-to-remember-when-using-the-package) | the most important limitations in short |
| [Rules for changing the repository](#rules-for-changing-the-repository) | how to keep sources, reports, packages and documents in step |
| [Technical debt and planned improvements](#technical-debt-and-planned-improvements) | every known limitation with its priority and the improvement proposed for it |

### Where version 1.0.0 stands

| Topic | Status |
|---|---|
| Tests | All tests pass and the type check reports no errors. The numbers of the delivered version are in [reports/TEST_REPORT.md](reports/TEST_REPORT.md). |
| Verified on the development machine | macOS (x86_64) with Python 3.12 only: compile, type check, tests, package build, installation of the wheel in a clean environment and `fha-verify`. |
| Verified by the CI workflow only | Python 3.10, Linux, the container image and the distributed example with Redis. Docker was not available on the development machine, so `Dockerfile` and `docker-compose.yml` have never been run there. |
| First CI run | Passed with all four jobs on 7 December 2026: <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/runs/47816852551> |
| Coverage gap | The Redis paths of `service_node.py` are exercised only by the `docker` job of the CI workflow, not by the test suite. |

### Open points that need a decision or a confirmation

| # | Point | What to do |
|---|---|---|
| 1 | **There is no licence file.** Without one, nobody is granted the right to use, copy or distribute the material. | The owner adds a `LICENSE` file before the package is handed over. |
| 2 | **The O-RAN specification is a third-party document.** [docs/O-RAN.WG4.TS.MP.0-R005-v22.00.pdf](docs/O-RAN.WG4.TS.MP.0-R005-v22.00.pdf) belongs to the O-RAN ALLIANCE and has its own terms of use. It is kept out of the delivery archive on purpose, but it is in this repository. | Check against the terms of the O-RAN ALLIANCE whether the file may stay in a repository that others can read; if not, remove it and refer to the source. |
| 3 | **Alarms of severity WARNING** are notified when they are raised and cleared but are kept in no alarm list. The O-RAN specification excludes them from the lists and does not state the notification explicitly. | Confirm the intended behaviour ([docs/SPEC_ALIGNMENT.md](docs/SPEC_ALIGNMENT.md), section 6.2, row 1). |
| 4 | **Severity of an O-RAN alarm** is derived from the impact of the failure (unusable: CRITICAL, still working: MINOR, otherwise MAJOR) and then brought to the closest severity the alarm definition allows. | Confirm or replace by the conditions of Annex A ([docs/SPEC_ALIGNMENT.md](docs/SPEC_ALIGNMENT.md), section 6.2, rows 2 and 3). |
| 5 | **Failure Notification Quality (Appendix A).** The first factor of the formula is implemented inverted relative to the printed specification, because the printed form cannot stay within the stated range 0..1. | Confirm the intended formula with the author of the specification ([docs/SPEC_ALIGNMENT.md](docs/SPEC_ALIGNMENT.md), section 3, row 1). |

### Limits to remember when using the package

* **It is a reference implementation**, not a product qualified for a live network
  (see [Disclaimer](#disclaimer)).
* **O-RAN: behaviour without the protocol.** `oran_fm.py` implements what the fault
  management function does (alarm lists, notifications, alarm identity). The NETCONF
  protocol, the YANG/XML encoding and configured subscriptions towards an
  Event-Collector are not implemented, so it cannot be connected to a real O-RU
  Controller as it is.
* **O-RAN: the common alarm table is an index.** `COMMON_ALARMS` holds fault-id, name,
  source, severities and alarm type of the 45 common alarms. The start and cancel
  conditions, the filter times and the detection itself are hardware specific and have
  to be connected by the integrator.
* **Learned parameters are applied only on request.** The AI Framework learns after
  every Fault Thread, but the agent changes its behaviour only when
  `apply_ai_parameters()` is called. Learned rules are not validated before that and
  have to be reviewed.
* **Recovery procedures are trusted.** The agent takes the return value of a procedure
  as proof that the Error is gone.
* **The service node is not secured.** The HTTP interface and Redis are used without
  authentication, and a node that starts late misses earlier State changes.
* **Everything is kept in memory.** Knowledge Base, Fault Thread history, logs and the
  historical-alarm-list are lost at restart.

The complete list with priorities and proposed improvements is in
[Technical debt and planned improvements](#technical-debt-and-planned-improvements);
what is not implemented of the specifications is in
[docs/SPEC_ALIGNMENT.md](docs/SPEC_ALIGNMENT.md), sections 4 and 6.3.

### Rules for changing the repository

1. **Work in the project environment.** Create `.venv` as described in
   [Quick start](#quick-start) and run every tool from it. The folder is not committed.
2. **Rebuild before every commit.** `reports/` and `dist/` are committed, so they go out
   of step with the sources unless `python build_delivery.py` is run after the last
   change. It runs the tests, writes the reports, builds the packages and the archive
   and writes the checksums. This also applies to a change of this file, because the
   README is part of the packages.
3. **Check before building:**
   `python -m compileall -q src test run_tests.py build_delivery.py` and `pyright`
   must report no errors. The CI workflow runs the same commands.
4. **Keep to Python 3.10 syntax.** The package declares `requires-python >=3.10`;
   Python 3.10 is tested only by the CI workflow.
5. **Use event time in tests.** Pass explicit timestamps to `inject_telemetry` and let
   time pass with `poll(now)`; do not wait with `sleep`. The LSTM test relies on a
   fixed random seed.
6. **Edit diagrams in their Mermaid source**, never the image. The source is in the
   collapsible block "Diagram source (Mermaid)" below each image. Then run
   `python docs/render_diagrams.py` (needs Node.js, the Mermaid command line tool and a
   browser; see [docs/DELIVERY.md](docs/DELIVERY.md), section 10) and look at the new
   image: long labels are easily cut off or overlap.
7. **A new source module is listed in six places:** the module list and the exports in
   `src/fault_handling_agent/__init__.py`, the repository tree and the mapping table
   in this file, the package diagram in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
   (section 3), [docs/SPEC_ALIGNMENT.md](docs/SPEC_ALIGNMENT.md), and a test module of
   its own in `test/`.
8. **Conventions of the Python files.** Every file starts with a module description
   that names the author; every class, function and test has a description; a test
   names the section of the specification it verifies.
9. **Do not copy text of third-party specifications into the repository.** The common
   alarm table contains only the identifying columns of Annex A for this reason; the
   descriptive text stays in the specification.
10. **A new version number is set in several places:** `__version__` in
    `src/fault_handling_agent/__init__.py`, the image tags in `docker-compose.yml`, the
    comments in `Dockerfile`, and the file names and links in this file and in
    [docs/DELIVERY.md](docs/DELIVERY.md). The release checklist is in
    [docs/DELIVERY.md](docs/DELIVERY.md), section 11.
11. **A new workflow is added to the table in [Workflows](#workflows).** At present
    there is one workflow, CI.

### Technical debt and planned improvements

Known limitations of version 1.0.0, each with the improvement proposed for it.
Priority: **H** should be solved before use in an operational network, **M** improves
robustness or maintainability, **L** is a refinement.

#### Fault Handling Agent

| # | Priority | Technical debt | Consequence | Proposed improvement |
|---|---|---|---|---|
| 1 | H | Recovery procedures are trusted: the agent takes their return value as proof that the Error is gone and does not verify it (specification 5.4.6, step 5). There is no timeout or retry. | A procedure that reports success without removing the fault hides the fault until its condition changes again. | Verify after each procedure that the Observation Point is back to normal, with a timeout; treat a failed verification as a failed step. |
| 2 | H | When a Dependee recovers, native Errors of the Depender that are still prevalent are reported at once. | A short-lived alarm can be raised if the Depender's own symptom clears a moment later. | Hold released Errors for a configurable time (a filter on release) before reporting them. |
| 3 | M | Suppression is not retroactive: an Error that was already reported is not withdrawn when its controlling Error appears afterwards. | Order of arrival matters; a secondary alarm that arrives first stays raised. | Re-evaluate raised reports when a controlling Error becomes prevalent and withdraw the ones that are now secondary. |
| 4 | M | Suppression rules look only at which Errors are prevalent, not at their pattern over a time period (5.4.4). Correlation rules match sets of Errors, not sequences. | Rules that depend on order or timing of Errors cannot be expressed. | Add time-pattern conditions to the rules. |
| 5 | M | One filter per Abnormal Condition type: two detectors that use the same condition type share a filter. | Their cycles are mixed in one filter. | Key filters by detector instance. |
| 6 | M | Redundancy is all-or-nothing per System (`redundant_dependees`). | A System with both mandatory and redundant Dependees, or "k of n" redundancy, cannot be modelled. | Dependee groups with their own policy. |
| 7 | L | The External State values "dependent + failed" and "degraded + failed" of Table 3 are never produced; administrative and usage state are not modelled. | Less precise state for a System that has its own fault during a Dependee outage. | Combine the status values when several kinds of Error are prevalent. |
| 8 | L | Fault propagation between Systems in one process is synchronous and recursive. | Very deep dependency chains are limited by the recursion depth; one slow recovery procedure delays the whole chain. | Queue based propagation. |

#### AI Framework

| # | Priority | Technical debt | Consequence | Proposed improvement |
|---|---|---|---|---|
| 9 | H | Learned rules and parameters are applied without validation: the "conclusion" step of the data mining only checks support counts, and there is no rollback. | A rule learned from unrepresentative data changes the agent's behaviour as soon as `apply_ai_parameters()` is called. | Try out new rules against recorded Fault Threads before applying them; keep the previous parameter set for rollback. |
| 10 | M | The two classifiers are not used for decisions: the incremental classifier is trained after every Fault Thread but never consulted, and the Random Forest model only answers explicit `predict_root_cause` calls. | The learning effort does not yet improve suppression or correlation. | Use the predictions as an additional input of the suppression decision, behind a confidence threshold. |
| 11 | M | The Knowledge Base, the thread history and the logs live in memory and grow without bound; nothing is persisted. | Memory grows in a long-running node; all knowledge is lost at restart. | Bounded stores and a persistent Knowledge Base. |
| 12 | M | The online learner uses wall-clock time for its co-occurrence window and counts every pair in the window, while the rest of the code uses the event time of the observation. | Co-occurrence counts are inflated and depend on processing speed. | Use event time and count each co-occurrence once. |
| 13 | M | Trained models cannot be saved or loaded. The LSTM detector of the service node (role RESOURCE) is created untrained and therefore never reports. | The detector is only effective after `calibrate_timeseries_detectors` has run in the same process. | Model persistence and a training or loading step at start-up of the node. |
| 14 | L | Exploration in the recovery ranking uses the global random generator. | Results are not reproducible unless exploration is switched off. | An injectable, seedable random generator. |
| 15 | L | The AI Framework receives the agent as an untyped object (`Any`) to avoid a circular import. | The type checker cannot check these calls. | A typing protocol for the agent interface. |

#### Service node and deployment

| # | Priority | Technical debt | Consequence | Proposed improvement |
|---|---|---|---|---|
| 16 | H | The HTTP interface has no authentication or authorization, and Redis is used without credentials or encryption. | Anyone who can reach a node can inject telemetry. | Authentication on the API; Redis ACL and TLS. |
| 17 | H | Redis publish/subscribe delivers a message at most once and nodes do not synchronize State at start-up. | A node that starts late or loses its connection misses State changes of its Dependees and keeps a wrong view. | Read the current State of the Dependees at start-up and after reconnecting; or use a persistent stream. |
| 18 | M | The node is a module-level object configured from environment variables at import time. | One node per process; awkward to test and to embed. | An application factory that creates the node from a configuration object. |
| 19 | M | The Redis paths of `service_node.py` are not covered by the local tests (61 % line coverage of that module); they are exercised only by the container job of the CI pipeline. Docker was not available on the development machine. | Regressions in the Redis code show only in CI. | Tests with an in-memory Redis stand-in. |
| 20 | L | Nobody consumes the channel `fha:alarms` in the example system. | The alarms are published but not collected. | An alarm collector service as part of the example. |

#### Packaging, tooling and documentation

| # | Priority | Technical debt | Consequence | Proposed improvement |
|---|---|---|---|---|
| 21 | H | There is no licence file. | The terms of use for a customer are undefined. | The owner adds the licence before distribution. |
| 22 | M | The built packages are committed in `dist/`. | Binary files in the history; they can get out of step with the sources if `build_delivery.py` is not run before a commit. | Publish the packages as release assets built by the CI pipeline. |
| 23 | M | PyTorch is a core dependency although only the LSTM detector needs it. | A large installation for users who do not need the detector. | Move it to an optional extra and import it lazily. |
| 24 | M | Dependencies are given as minimum versions in two places (`pyproject.toml`, `requirements.txt`) without a lock file. | Builds are not reproducible; the two lists can diverge. | One source of truth and a lock file. |
| 25 | M | The tests were run locally on Python 3.12 (macOS); Python 3.10 and Linux are verified only by the CI pipeline. The LSTM test relies on a fixed random seed. | A different PyTorch build could shift the learned threshold. | Wider CI matrix; a tolerance based check of the detector. |
| 26 | L | No linter or formatter is configured; some `# type: ignore` comments on imports remain from an earlier environment. | Style is not enforced. | Add a linter and remove the obsolete comments. |
| 27 | L | The version number also appears in image tags and documentation. | Several places to edit for a release. | Derive them from `__version__` in the build script. |
| 28 | L | The diagram images are rendered by a separate step that needs Node.js and a browser. | Images can lag behind their Mermaid source. | Render in the CI pipeline and fail if an image is out of date. |
| 29 | L | The verification scenarios (`train_and_test.py`) are shipped inside the package. | Test code in the installed package. | Keep `fha-verify` but move the scenarios to a separate module or extra. |

#### Specification

| # | Priority | Technical debt | Consequence | Proposed improvement |
|---|---|---|---|---|
| 30 | M | The formula of the Failure Notification Quality (Appendix A) is implemented with its first factor inverted relative to the printed specification, because the printed form cannot stay within the stated range 0..1. | The measure follows the implementer's reading of the specification. | Confirm the intended formula with the author of the specification and align one of the two. |
| 31 | M | Parts of the specification are not implemented (see [docs/SPEC_ALIGNMENT.md](docs/SPEC_ALIGNMENT.md), section 4), and most of the wider ML vision in [docs/ML_Architecture_Design.md](docs/ML_Architecture_Design.md) is design only. | The implementation covers the Fault Handling Agent and a first AI Framework, not the complete vision. | Follow the roadmap of the ML architecture document. |

#### O-RAN fault management

| # | Priority | Technical debt | Consequence | Proposed improvement |
|---|---|---|---|---|
| 32 | H | The NETCONF protocol and the YANG/XML encoding are not implemented. Subscribing and reading the alarm lists are Python calls; `OranAlarm.to_dict()` gives the leafs under their YANG names. | The fault management function cannot be connected to a real O-RU Controller as it is. | A NETCONF server binding that serves the module o-ran-fm from `OranFaultManagement`. |
| 33 | M | Configured subscriptions towards an Event-Collector (O-RAN clause 11.5 and clause 18) are not implemented. | Only the subscription of a client session is modelled. | Add configured subscriptions that outlive the session, with the notification sent when a subscription ends. |
| 34 | M | The common alarm table holds the fault-id, name, sources, severities and alarm type of the 45 alarms of Annex A, not their start and cancel conditions, filter times and actions. No detection is provided for them. | Each alarm has to be connected to a hardware specific Observation Point and filter by the integrator; nothing checks that this follows Annex A. | Encode the conditions that are generic (for example filter times) and provide detectors where the data model allows it. |
| 35 | M | An alarm of severity WARNING is notified when raised and cleared but kept in no list. The specification excludes it from the lists and does not state the notification explicitly. | The behaviour follows the implementer's reading of clause 11.1 and 11.3. | Confirm the intended behaviour and align. |
| 36 | M | A report of an FH Agent has a fixed severity, so a system function that is supervised cannot change the severity of its alarm. A change of severity (clause 11.4) is only available through `raise_alarm`. | Alarms with several severities (for example temperature thresholds) need one Observation Point per severity or a direct call. | Let a report change its severity and map that change to the alarm. |
| 37 | L | Alarms that depend on an optional feature (fault-id 24 on hardware-state, fault-id 35 on shared O-RU with several O-DUs) are not tied to that feature, and the fault-source is free text that is not checked against the data model. | An integrator can report an alarm the unit should not support, or a source name that does not exist. | Feature flags on the fault management function and validation of the source names. |
| 38 | L | The historical-alarm-list is kept in memory and aged by number of entries only; the service node does not expose the alarm lists. | The history is lost at reset, and the alarm lists are not reachable over HTTP. | Persistence and age-based removal; endpoints for the alarm lists in the service node. |

## Disclaimer

* **Purpose.** This repository is a reference implementation of the architecture
  described in *Fault Handling Agent Architecture and its Application*. It is intended
  for study, evaluation and as a basis for product development. It is not a finished
  product and has not been qualified for use in a live network.
* **No warranty.** The software and the documentation are provided "as is", without
  warranty of any kind, express or implied, including but not limited to fitness for a
  particular purpose, correctness, availability and non-infringement. The author is
  not liable for any damage or loss arising from the use of this material. Anyone who
  uses it in an operational environment is responsible for validating it there.
* **Verification scope.** The stated test results (see
  [reports/TEST_REPORT.md](reports/TEST_REPORT.md)) apply to the delivered version in
  the environment listed in that report. Other Python versions, operating systems,
  dependency versions and deployment environments have to be verified by the user. The
  container image and the distributed example are verified by the CI pipeline, not by
  a production deployment.
* **Learned behaviour.** Rules and parameters produced by the AI Framework (suppression
  and correlation rules, filter times, guard thresholds, recovery order) are derived
  from the data the agent has seen. They must be reviewed before they are applied to a
  network in operation; a wrong rule can hide a real fault or trigger an unsuitable
  recovery action.
* **Simplified examples.** The scenarios, resource models, alarm names and thresholds
  (for instance the base station transport example) are simplified illustrations of
  the principles. They are not a complete model of any real product or network.
* **Scope of the implementation.** Not every part of the specification and of the
  design documents is implemented. What is implemented, what deviates and what is left
  out is listed in [docs/SPEC_ALIGNMENT.md](docs/SPEC_ALIGNMENT.md); the design
  documents in `docs/` also describe ideas that exist as design only.
* **Third-party material.** Standards and specifications referred to or included in
  `docs/` (for example O-RAN, ITU-T, 3GPP, IETF and ETSI documents) remain the property
  of their respective owners and are subject to their own terms of use. They are
  included or cited for reference only. Product and organization names are used for
  identification and do not imply endorsement.
* **Licence.** No licence file is part of this repository yet. Until the owner adds
  one, no right to use, copy, modify or distribute the material is granted beyond what
  the owner agrees to separately.
* **Changes.** The content of this repository, including this file, can change without
  notice; this file is updated together with the code.
