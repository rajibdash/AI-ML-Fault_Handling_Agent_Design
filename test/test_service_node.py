#!/usr/bin/env python3

"""
Author: Rajib Dash
Tests for the service node: one System running as a web service (FastAPI).

The HTTP interface is exercised with FastAPI's test client. The client is created
without starting the application's lifespan, so no Redis server is needed: the node
then processes telemetry locally and publishes nothing.
"""

import pytest
from fastapi.testclient import TestClient

from fault_handling_agent import service_node


@pytest.fixture(scope="module")
def client():
    """
    A test client for a node configured with the role RESOURCE (an Ethernet port with
    a loss-of-signal Observation Point), whatever the environment variables say.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(service_node, "ROLE", "RESOURCE")
        service_node.configure_node_by_role()
        yield TestClient(service_node.app)


def test_telemetry_raises_and_ceases_an_alarm_and_status_reflects_it(client):
    """
    POST /telemetry feeds a value to an Observation Point and answers with the External
    State and the System Failures raised or ceased; GET /status shows the active
    Failures and the performance counters.
    """
    raised = client.post("/telemetry", json={"op_id": "op_eth_los", "value": 10, "timestamp": 100.0})

    assert raised.status_code == 200
    body = raised.json()
    assert body["system_id"] == service_node.SYSTEM_ID
    assert body["external_state"] == {"operational_state": "disabled", "availability_status": ["failed"]}
    failure = body["emitted_failures"][0]
    assert (failure["failure_type"], failure["alarm_state"]) == ("EthernetLinkFailure", "raised")
    assert failure["report_class"] == "resource_alarm"
    assert failure["raise_time"] == 100.0

    status = client.get("/status").json()
    assert status["role"] == "RESOURCE"
    assert [f["failure_type"] for f in status["active_failures"]] == ["EthernetLinkFailure"]
    assert status["performance_counters"]["failures_raised"] == 1
    assert status["ai_framework"] is None  # the AI Framework is not enabled by default

    ceased = client.post("/telemetry", json={"op_id": "op_eth_los", "value": 0, "timestamp": 130.0}).json()

    assert ceased["external_state"] == {"operational_state": "enabled", "availability_status": []}
    assert [(f["failure_type"], f["alarm_state"]) for f in ceased["emitted_failures"]] == [
        ("EthernetLinkFailure", "ceased")
    ]
    assert client.get("/status").json()["active_failures"] == []


def test_telemetry_for_an_unknown_observation_point_is_rejected(client):
    """A value for an Observation Point the node does not have is answered with 404."""
    response = client.post("/telemetry", json={"op_id": "no_such_point", "value": 1})

    assert response.status_code == 404
    assert "no_such_point" in response.json()["detail"]
