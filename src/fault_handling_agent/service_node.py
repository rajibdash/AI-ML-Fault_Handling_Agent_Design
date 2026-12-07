#!/usr/bin/env python3

"""
Author: Rajib Dash
Service Node implementation for the Fault Handling Agent system.

Purpose
-------
`agent_system.py` connects Systems inside one Python process. In a real deployment the
Systems are distributed: each resource, protocol layer or manager runs as its own
service (Section 4.3, distribution of fault handling functionality). This module runs
ONE System (`SystemNode`) as a web service and connects it to the other Systems over
Redis publish/subscribe:

    telemetry source --HTTP POST /telemetry--> this node (FH Agent)
    this node --Redis "fha:state_notifications"--> its Dependers (State Notifications)
    this node --Redis "fha:alarms"--> Managing System (Failure/Alarm Notifications)
    Dependees --Redis "fha:state_notifications"--> this node (their External State is
                                                    an Observation Point here)

Configuration (environment variables)
-------------------------------------
    SYSTEM_ID                 identity of this System           (default Generic_System_01)
    ROLE                      RESOURCE | PROTOCOL | MANAGER     (default RESOURCE)
                              selects the default Observation Points, see
                              `configure_node_by_role`
    DEPENDEE_IDS              comma separated ids of the Systems this System depends on
    IS_MANAGED_BOUNDARY       "true" if the node reports Alarms to a Managing System
    ENABLE_AI                 "true" to co-deploy the AI Framework
    REDIS_URL                 Redis connection                  (default redis://localhost:6379)
    FILTER_POLL_INTERVAL_SEC  how often time-based filters are evaluated (default 1.0)

Run it with:  uvicorn fault_handling_agent.service_node:app --host 0.0.0.0 --port 8000

HTTP interface
--------------
    POST /telemetry  {"op_id": ..., "value": ..., "timestamp": optional}
                     feeds a value to an Observation Point; returns the External State
                     and the System Failures raised or ceased
    GET  /status     returns the External State, the active Failures, the performance
                     counters and a summary of the AI Framework
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import redis.asyncio as aioredis

from .models import AvailabilityStatus, ObservationPoint, OperationalState, SystemFailure
from .stereotypes import CompositeFilter, ConditionDetection, LeakyBucketFilter, TimeFilter
from .timeseries_detector import LSTMAutoencoderConditionDetection
from .agent_system import SystemNode

SYSTEM_ID = os.getenv("SYSTEM_ID", "Generic_System_01")
ROLE = os.getenv("ROLE", "RESOURCE")
DEPENDEE_IDS = [d.strip() for d in os.getenv("DEPENDEE_IDS", "").split(",") if d.strip()]
IS_MANAGED_BOUNDARY = os.getenv("IS_MANAGED_BOUNDARY", "true").lower() == "true"
ENABLE_AI = os.getenv("ENABLE_AI", "false").lower() == "true"
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
FILTER_POLL_INTERVAL_SEC = float(os.getenv("FILTER_POLL_INTERVAL_SEC", "1.0"))

# Redis channels shared by all nodes
STATE_CHANNEL = "fha:state_notifications"
ALARM_CHANNEL = "fha:alarms"

# The System this service runs
node = SystemNode(
    system_id=SYSTEM_ID,
    is_managed_boundary=IS_MANAGED_BOUNDARY,
    enable_ai=ENABLE_AI
)
redis_client: Optional[aioredis.Redis] = None


def configure_node_by_role():
    """
    Configures default Observation Points and Stereotypes based on container role.

    * every role: each id in DEPENDEE_IDS becomes a Dependee. The Dependee runs in
      another service, so it is represented here by a local stand-in `SystemNode`
      whose External State is updated from Redis (see `redis_state_listener`).
    * RESOURCE:  an Ethernet port with a loss-of-signal Observation Point and a noisy
      transceiver temperature sensor watched by an LSTM Autoencoder.
    * PROTOCOL:  an SCTP path with a heartbeat timeout Observation Point.
    * MANAGER:   seeds the Knowledge Base with topology (needs ENABLE_AI).
    """
    # Register remote Dependees as virtual SystemNodes to track their ExternalState via Redis
    for dep_id in DEPENDEE_IDS:
        remote_dep = SystemNode(system_id=dep_id)
        node.add_dependee(remote_dep)

    if ROLE == "RESOURCE":
        op = ObservationPoint("op_eth_los", SYSTEM_ID, "los_bits", current_value=0)
        node.fh_agent.register_observation_point(
            op,
            ConditionDetection("op_eth_los", "LOS", lambda v: v >= 10),
            error_type="EthernetLinkFailure"
        )
        # Also register a noisy sensor Observation Point backed by LSTM Autoencoder
        op_temp = ObservationPoint("op_sfp_temp", SYSTEM_ID, "sfp_temp", current_value=40.0)
        lstm_det = LSTMAutoencoderConditionDetection("op_sfp_temp", "SFPTempAnomaly", window_size=10)
        node.fh_agent.register_observation_point(
            op_temp,
            lstm_det,
            error_type="TransceiverThermalDegradation",
            # Bursts of short anomalies fill the bucket; a lasting anomaly trips the time filter
            filter_obj=CompositeFilter(
                LeakyBucketFilter(leak_rate_per_sec=0.2, raise_threshold=2.0),
                TimeFilter(duration_sec=5.0)
            )
        )

    elif ROLE == "PROTOCOL":
        op = ObservationPoint("op_sctp_hb", SYSTEM_ID, "hb_timeout", current_value=False)
        node.fh_agent.register_observation_point(
            op,
            ConditionDetection("op_sctp_hb", "SCTPTimeout", lambda v: v is True),
            error_type="SCTPPathFailure"
        )

    elif ROLE == "MANAGER" and node.fh_agent.ai_framework:
        # Seed Knowledge Base topology
        kb = node.fh_agent.kb
        if kb is not None:
            kb.add_relation("BTS_EthPort_0", "HOSTS", "BTS_SCTP_Path_0")


async def redis_state_listener():
    """
    Subscribes to Dependee ExternalState updates over Redis Pub/Sub.

    For every State Notification of a System that is a Dependee of this node, the
    stand-in of that Dependee is updated and its operational state is fed to the FH
    Agent as an observation. Runs until cancelled.

    Raises:
        RuntimeError: the Redis client is not initialized.
    """
    client = redis_client
    if client is None:
        raise RuntimeError("Redis client is not initialized")
    pubsub = client.pubsub()
    await pubsub.subscribe(STATE_CHANNEL)
    async for message in pubsub.listen():
        if message["type"] != "message":
            continue
        payload = json.loads(message["data"])
        sender_id = payload.get("system_id")
        if sender_id in node.dependees:
            new_op_state = OperationalState(payload["operational_state"])
            dep_node = node.dependees[sender_id]
            dep_node.external_state.operational_state = new_op_state
            dep_node.external_state.availability_status = {
                AvailabilityStatus(s) for s in payload.get("availability_status", [])
            }
            # Trigger local FaultHandlingAgent evaluation on Dependee state change
            await process_and_publish(SystemNode.dependee_op_id(sender_id), new_op_state)


async def process_and_publish(op_id: str, value: Any, timestamp: Optional[float] = None) -> List[Dict[str, Any]]:
    """
    Feeds a value of an Observation Point to the FH Agent and publishes the outcome.

    Args:
        op_id: the Observation Point.
        value: the newly observed value.
        timestamp: when the value was observed (defaults to now).

    Returns:
        The System Failures raised or ceased, as plain values.

    Raises:
        KeyError: the Observation Point is not registered.
    """
    prev_state = node.external_state.operational_state
    failures = node.inject_telemetry(op_id, value, timestamp)
    return await publish_outcome(prev_state, failures)


async def publish_outcome(prev_state: OperationalState, failures: List[SystemFailure]) -> List[Dict[str, Any]]:
    """
    Publishes what changed to the other Systems over Redis:

    * a State Notification on "fha:state_notifications" if the operational state
      changed, so that the Dependers of this node observe it;
    * one message per raised or ceased System Failure on "fha:alarms".

    Without a Redis connection nothing is published.

    Args:
        prev_state: the operational state before the observation was processed.
        failures: the System Failures raised or ceased.

    Returns:
        The System Failures as plain values, each with the id of this System.
    """
    # Publish ExternalState change to all Dependers over Redis
    if node.external_state.operational_state != prev_state and redis_client:
        state_event = {
            "system_id": SYSTEM_ID,
            **node.external_state.to_dict()
        }
        await redis_client.publish(STATE_CHANNEL, json.dumps(state_event))

    serialized_failures = []
    for f in failures:
        item = {"system_id": SYSTEM_ID, **f.to_dict()}
        serialized_failures.append(item)
        if redis_client:
            await redis_client.publish(ALARM_CHANNEL, json.dumps(item))

    return serialized_failures


async def filter_poll_loop():
    """
    Lets time-based filters set or reset conditions while no telemetry arrives, e.g. a
    time filter whose duration expires or a leaky bucket that drains. Runs every
    FILTER_POLL_INTERVAL_SEC seconds until cancelled.
    """
    while True:
        await asyncio.sleep(FILTER_POLL_INTERVAL_SEC)
        prev_state = node.external_state.operational_state
        await publish_outcome(prev_state, node.poll())


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Start-up and shutdown of the service: configures the node for its role, connects
    to Redis and starts the background tasks; on shutdown stops them and closes Redis.
    """
    global redis_client
    configure_node_by_role()
    redis_client = aioredis.from_url(REDIS_URL, decode_responses=True)
    background_tasks = [
        asyncio.create_task(redis_state_listener()),
        asyncio.create_task(filter_poll_loop())
    ]
    yield
    for task in background_tasks:
        task.cancel()
    if redis_client is not None:
        await redis_client.aclose()


app = FastAPI(title=f"Fault Handling Agent - {SYSTEM_ID}", lifespan=lifespan)


class TelemetryInput(BaseModel):
    """
    Body of POST /telemetry.

    Attributes:
        op_id: the Observation Point the value belongs to.
        value: the observed value.
        timestamp: when the value was observed, in seconds since the epoch.
    """
    op_id: str
    value: Any
    timestamp: Optional[float] = None  # when the value was observed; defaults to now


@app.post("/telemetry")
async def ingest_telemetry(data: TelemetryInput):
    """
    Feeds one observed value to the FH Agent of this node.

    Returns:
        The id and External State of the System and the System Failures that were
        raised or ceased by this value. Responds 404 if the Observation Point is unknown.
    """
    if data.op_id not in node.fh_agent.observation_points:
        raise HTTPException(status_code=404, detail=f"Unknown Observation Point {data.op_id}")
    emitted = await process_and_publish(data.op_id, data.value, data.timestamp)
    return {
        "system_id": SYSTEM_ID,
        "external_state": node.external_state.to_dict(),
        "emitted_failures": emitted
    }


@app.get("/status")
async def get_status():
    """
    Returns the current status of this node: its role, External State, active
    Failures, performance counters and, if the AI Framework is deployed, a summary of
    what it has learned.
    """
    ai_summary = None
    kb = node.fh_agent.kb
    ai_framework = node.fh_agent.ai_framework
    if ai_framework and kb is not None:
        ai_summary = {
            "kb_facts_count": len(kb.facts),
            "ontology_classes": sorted(kb.ontology.classes),
            "ontology_relations": sorted(kb.ontology.relations),
            "discovered_correlation_rules": sorted(ai_framework.discovered_correlation_rules),
            "discovered_suppression_rules": sorted(ai_framework.discovered_suppression_rules)
        }

    return {
        "system_id": SYSTEM_ID,
        "role": ROLE,
        "external_state": node.external_state.to_dict(),
        "active_failures": [
            {
                "failure_type": f.failure_type,
                "failed_entity": f.failed_entity,
                "report_class": f.report_class.value,
                "alarm_state": f.alarm_state.value
            }
            for f in node.fh_agent.reporting.active_failures.values()
        ],
        "performance_counters": node.fh_agent.performance.snapshot(),
        "ai_framework": ai_summary
    }
