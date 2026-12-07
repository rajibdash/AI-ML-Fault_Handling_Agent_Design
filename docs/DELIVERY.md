# Delivery Guide

Author: Rajib Dash

How to build, test, package, containerize and release the Fault Handling Agent
package (`fault-handling-agent-system`, import name `fault_handling_agent`).

Contents

1. [What is delivered](#1-what-is-delivered)
2. [Prerequisites](#2-prerequisites)
3. [Set up the development environment](#3-set-up-the-development-environment)
4. [Compile and type check](#4-compile-and-type-check)
5. [Run the tests and produce the test reports](#5-run-the-tests-and-produce-the-test-reports)
6. [Build the delivery package](#6-build-the-delivery-package)
7. [Install and verify the package](#7-install-and-verify-the-package)
8. [Build and run the Docker image](#8-build-and-run-the-docker-image)
9. [The CI loop](#9-the-ci-loop)
10. [Regenerate the diagrams](#10-regenerate-the-diagrams)
11. [Release checklist](#11-release-checklist)

---

## 1. What is delivered

All delivery files are in the folder [`dist/`](../dist) of the repository:

| File | Path | Content | Use |
|---|---|---|---|
| Wheel | [`dist/fault_handling_agent_system-1.0.0-py3-none-any.whl`](../dist/fault_handling_agent_system-1.0.0-py3-none-any.whl) | the installable Python package | `pip install` on the target system |
| Source distribution | [`dist/fault_handling_agent_system-1.0.0.tar.gz`](../dist/fault_handling_agent_system-1.0.0.tar.gz) | package sources, tests, test reports, Markdown documentation, Dockerfile, docker-compose.yml | review, rebuild, run the tests |
| Delivery archive | [`dist/fault-handling-agent-system-1.0.0-delivery.zip`](../dist/fault-handling-agent-system-1.0.0-delivery.zip) | everything in one file: both packages, documentation with diagrams, the specification PDF, test reports, container files | hand over to the customer |
| Checksums | [`dist/SHA256SUMS.txt`](../dist/SHA256SUMS.txt) | SHA-256 of the three files above | integrity check |

Layout of the delivery archive:

```text
fault-handling-agent-system-1.0.0/
├── README.md
├── pyproject.toml
├── requirements.txt
├── run_tests.py
├── Dockerfile
├── docker-compose.yml
├── packages/
│   ├── fault_handling_agent_system-1.0.0-py3-none-any.whl
│   └── fault_handling_agent_system-1.0.0.tar.gz
├── docs/
│   ├── ARCHITECTURE.md, SPEC_ALIGNMENT.md, DELIVERY.md
│   ├── 6G_RAN_Fault_Handling_Design_Specification.md, ML_Architecture_Design.md
│   ├── FH AI Agent Architecture and Application(ML Ops).pdf
│   ├── Alarm Raise-Cease and Reporting.pdf
│   └── diagrams/*.png
└── reports/
    ├── TEST_REPORT.md
    ├── junit.xml
    ├── coverage.xml
    └── test_output.txt
```

The O-RAN specification `docs/O-RAN.WG4.TS.MP.0-R005-v22.00.pdf` is not part of the
delivery archive: it is a document of the O-RAN ALLIANCE with its own terms of use and
is obtained from there.

Verify the integrity of received files:

```bash
cd dist
shasum -a 256 -c SHA256SUMS.txt        # Linux: sha256sum -c SHA256SUMS.txt
```

## 2. Prerequisites

| Tool | Version | Needed for |
|---|---|---|
| Python | 3.10 or newer (developed and tested with 3.12) | everything |
| pip | recent | installing packages |
| Docker with Compose v2 | recent | container image and the distributed example (optional) |
| Git | any | getting the sources |

The Python dependencies are declared in [`pyproject.toml`](../pyproject.toml):

| Group | Packages | Installed with |
|---|---|---|
| core | numpy, pandas, scikit-learn, torch | `pip install .` |
| `service` | fastapi, uvicorn, redis, pydantic | `pip install ".[service]"` |
| `dev` | pytest, pytest-cov, httpx, build, pyright | `pip install ".[dev]"` |

[`requirements.txt`](../requirements.txt) lists the complete development environment
in one file for tools that expect it.

## 3. Set up the development environment

```bash
git clone https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design.git
cd AI-ML-Fault_Handling_Agent_Design

python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[service,dev]"
```

`-e` installs the package in editable mode: changes in `src/` take effect at once.

To avoid downloading the large GPU build of PyTorch on Linux, install the CPU build first:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"
```

VS Code: open the repository folder and choose **Python: Select Interpreter** ->
`.venv/bin/python`. The settings in `.vscode/settings.json` point the editor to this
interpreter, add `src/` to the analysis paths and enable pytest.

## 4. Compile and type check

```bash
python -m compileall -q src test run_tests.py build_delivery.py docs/render_diagrams.py   # no output means success
pyright                                                           # static type check, expects "0 errors"
```

`pyright` is configured in `pyproject.toml` (`[tool.pyright]`): it checks `src/` and
`test/` in standard mode.

## 5. Run the tests and produce the test reports

```bash
python run_tests.py
```

runs all tests with coverage measurement and writes the reports to [`reports/`](../reports):

| File | Content |
|---|---|
| [`reports/TEST_REPORT.md`](../reports/TEST_REPORT.md) | summary: result per test module, coverage per source module, environment |
| [`reports/junit.xml`](../reports/junit.xml) | result of every test case in JUnit XML format |
| [`reports/coverage.xml`](../reports/coverage.xml) | line coverage in Cobertura XML format |
| [`reports/test_output.txt`](../reports/test_output.txt) | complete console output |

Other ways to run tests:

```bash
python -m pytest                          # all tests, short output
python -m pytest test/test_filters.py -v  # one module, one line per test
python -m pytest -k suppression           # tests whose name contains "suppression"
fha-verify                                # only the three end-to-end scenarios
```

## 6. Build the delivery package

One command builds everything in section 1:

```bash
python build_delivery.py                  # runs the tests first; stops if one fails
python build_delivery.py --skip-tests     # build only
```

What it does:

![6. Build the delivery package](diagrams/delivery-01.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
    T["run_tests.py<br/>tests + reports/"] --> B["python -m build<br/>wheel + source distribution"] --> Z["delivery archive<br/>packages + docs + reports"] --> H["SHA256SUMS.txt"]
```

</details>

To build only the two Python packages:

```bash
python -m build                           # -> dist/*.whl and dist/*.tar.gz
```

The version is defined in one place, `__version__` in
`src/fault_handling_agent/__init__.py`; `pyproject.toml` and `build_delivery.py` read it
from there.

## 7. Install and verify the package

On the target system (a clean virtual environment is recommended):

```bash
python3 -m venv fha-env && source fha-env/bin/activate
pip install fault_handling_agent_system-1.0.0-py3-none-any.whl               # core library
pip install "fault_handling_agent_system-1.0.0-py3-none-any.whl[service]"    # + web service node

fha-verify                                # runs the end-to-end verification scenarios
python -c "import fault_handling_agent as f; print(f.__version__)"
```

`fha-verify` prints three `PASSED` lines and
`All architectural verification suites passed successfully.`

To run the complete test suite on the target system, unpack the source distribution:

```bash
tar xzf fault_handling_agent_system-1.0.0.tar.gz
cd fault_handling_agent_system-1.0.0
pip install -e ".[service,dev]"
python run_tests.py
```

## 8. Build and run the Docker image

The [`Dockerfile`](../Dockerfile) builds the image of **one FH Agent service node**
(Python 3.12, CPU-only PyTorch, the package with the `service` extra, running as an
unprivileged user, with a health check on `/status`).

```bash
docker build -t fault-handling-agent:1.0.0 .
```

Run a single node:

```bash
docker run --rm -p 8000:8000 \
    -e SYSTEM_ID=BTS_EthPort_0 \
    -e ROLE=RESOURCE \
    -e REDIS_URL=redis://host.docker.internal:6379 \
    fault-handling-agent:1.0.0

curl localhost:8000/status
curl -X POST localhost:8000/telemetry -H 'Content-Type: application/json' \
     -d '{"op_id": "op_eth_los", "value": 10}'
```

Environment variables of a node:

| Variable | Default | Meaning |
|---|---|---|
| `SYSTEM_ID` | `Generic_System_01` | identity of the System this node runs |
| `ROLE` | `RESOURCE` | `RESOURCE` (Ethernet port + temperature sensor), `PROTOCOL` (SCTP path) or `MANAGER` |
| `DEPENDEE_IDS` | empty | comma separated ids of the Systems this System depends on |
| `IS_MANAGED_BOUNDARY` | `true` | `true` if the node reports Alarms to a Managing System |
| `ENABLE_AI` | `false` | `true` to co-deploy the AI Framework |
| `REDIS_URL` | `redis://localhost:6379` | Redis used to exchange State Notifications and alarms |
| `FILTER_POLL_INTERVAL_SEC` | `1.0` | how often time-based filters are evaluated |

HTTP interface of a node:

| Request | Purpose |
|---|---|
| `POST /telemetry` with `{"op_id": ..., "value": ..., "timestamp": optional}` | feed a value to an Observation Point; answers with the External State and the System Failures raised or ceased; 404 for an unknown Observation Point |
| `GET /status` | External State, active Failures, performance counters, AI Framework summary |
| `GET /docs` | interactive API documentation (generated by FastAPI) |

Run the distributed example, Redis and three connected nodes
([`docker-compose.yml`](../docker-compose.yml)):

```bash
docker compose up --build -d

# Break the Ethernet link at the resource node ...
curl -X POST localhost:8001/telemetry -H 'Content-Type: application/json' \
     -d '{"op_id": "op_eth_los", "value": 10}'
# ... and see the dependent SCTP path become disabled/dependent without raising an alarm
curl localhost:8002/status

docker compose logs -f        # follow the nodes
docker compose down           # stop everything
```

| Service | System | Role | URL |
|---|---|---|---|
| `eth-port` | `BTS_EthPort_0` | RESOURCE | <http://localhost:8001> |
| `sctp-path` | `BTS_SCTP_Path_0` (depends on `BTS_EthPort_0`) | PROTOCOL | <http://localhost:8002> |
| `manager` | `EMS_NetworkManager` | MANAGER with AI Framework | <http://localhost:8003> |

To deliver the image itself as a file:

```bash
docker save fault-handling-agent:1.0.0 | gzip > fault-handling-agent-1.0.0-image.tar.gz
docker load < fault-handling-agent-1.0.0-image.tar.gz        # on the target system
```

## 9. The CI loop

Workflow file: [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)
Results: <https://github.com/rajibdash/AI-ML-Fault_Handling_Agent_Design/actions/workflows/ci.yml>
All workflow links are listed in the [README](../README.md#workflows).

It runs on every push to `main`, on every pull request, and on demand
(**Actions -> CI -> Run workflow**).

| Job | Runs on | Steps | Artifacts |
|---|---|---|---|
| `test` | Python 3.10 and 3.12 | install, byte-compile, `pyright`, `python run_tests.py` | `test-reports-python-<version>` (the `reports/` folder) |
| `build` | Python 3.12, after `test` | `python -m build`, install the wheel in a clean environment, `fha-verify` | `package` (the `dist/` folder) |
| `docker` | after `test` | `docker compose up --build`, wait for the three nodes, inject an Ethernet link failure over HTTP, check that the dependent node becomes disabled/dependent | - |

![9. The CI loop](diagrams/delivery-02.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
    P([push / pull request]) --> T["test<br/>compile, type check, tests, reports"]
    T --> B["build<br/>wheel + sdist, install, fha-verify"]
    T --> D["docker<br/>image, 3 nodes + Redis, link failure scenario"]
```

</details>

## 10. Regenerate the diagrams

The diagrams of the documentation are written in Mermaid and rendered to PNG images in
`docs/diagrams/`, so that they are visible in every Markdown viewer. After changing a
diagram source (in the collapsible block below its image), render again:

```bash
npm install -g @mermaid-js/mermaid-cli      # once; provides the command `mmdc`
python docs/render_diagrams.py
```

## 11. Release checklist

1. Set the new version in `src/fault_handling_agent/__init__.py` (`__version__`) and in
   the image tags of `docker-compose.yml`, `Dockerfile` comments and this guide.
2. `python -m compileall -q src test run_tests.py build_delivery.py` and `pyright`: no errors.
3. `python build_delivery.py`: all tests pass, `reports/` and `dist/` are refreshed.
4. Install the wheel in a clean environment and run `fha-verify` (section 7).
5. `docker build` and the compose example work (section 8).
6. Commit, including `reports/` and `dist/`, and push; the CI loop is green.
7. Hand over `dist/fault-handling-agent-system-<version>-delivery.zip` with `dist/SHA256SUMS.txt`.

Not part of the delivery: a `LICENSE` file. The terms under which the customer may use
the software have to be added by the owner of the code before distribution.
