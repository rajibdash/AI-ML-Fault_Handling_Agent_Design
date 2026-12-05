#!/usr/bin/env python3

"""Test suite for LSTM Autoencoder-based time-series anomaly detection."""

import numpy as np  # type: ignore[import-not-found]
import sys
from pathlib import Path

# Make the repository root importable when this test is run directly or by an IDE.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Import from the same package used by the detector below.
from src.models import ObservationPoint
from src.stereotypes import LeakyBucketFilter
from src.agent_system import SystemNode

from src.timeseries_detector import LSTMAutoencoderConditionDetection

def generate_noisy_sensor_stream(n_points: int = 300, seed: int = 42) -> np.ndarray:
    """Simulates a periodic cooling/voltage sensor with Gaussian jitter."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 30 * np.pi, n_points)
    clean_signal = 50.0 + 5.0 * np.sin(t)
    noise = rng.normal(0.0, 0.35, size=n_points)
    return clean_signal + noise

def test_lstm_autoencoder_condition_detection():
    print("\n--- TEST: LSTM Autoencoder Time-Series Anomaly Detection ---")
    node = SystemNode("RadioUnit_PA_01", is_managed_boundary=True, enable_ai=True)

    # 1. Populate Knowledge Base with normal noisy sensor history
    normal_history = generate_noisy_sensor_stream(n_points=350)
    kb = node.fh_agent.kb
    assert kb is not None, "AI-enabled agent must have a knowledge base"
    for val in normal_history:
        kb.insert_fact("SensorTimeSeries", {"sensor_value": float(val), "is_fault": False})

    # 2. Register LSTM Autoencoder ConditionDetection + LeakyBucketFilter (Sec 5.4.1 & 5.4.2)
    op_sensor = ObservationPoint("op_pa_current", "RadioUnit_PA_01", "pa_drain_current", current_value=50.0)
    lstm_detector = LSTMAutoencoderConditionDetection(
        op_id="op_pa_current",
        condition_type="PADrainCurrentAnomaly",
        window_size=12,
        n_features=1
    )
    leaky_filter = LeakyBucketFilter(leak_rate_per_sec=0.2, raise_threshold=2.0, reset_threshold=0.5)

    node.fh_agent.register_observation_point(
        op=op_sensor,
        detector=lstm_detector,
        error_type="PowerAmplifierDegradation",
        filter_obj=leaky_filter,
        is_service_impact=True
    )

    # 3. AI Framework trains LSTM baseline & sets dynamic guard criterion
    ai_framework = node.fh_agent.ai_framework
    assert ai_framework is not None, "AI-enabled agent must have an AI framework"
    ai_framework.calibrate_timeseries_detectors(node.fh_agent, metric_col="sensor_value")
    print(f"Learned Reconstruction MSE Guard Threshold: {lstm_detector.reconstruction_threshold:.5f}")

    # 4. Feed normal noisy test stream -> verify zero false positives
    test_normal = generate_noisy_sensor_stream(n_points=40, seed=99)
    false_alarms = []
    for val in test_normal:
        false_alarms.extend(node.inject_telemetry("op_pa_current", float(val)))

    assert len(false_alarms) == 0, f"Unexpected false alarms on normal noisy stream: {len(false_alarms)}"
    print("PASSED: Zero false alarms on normal noisy sensor stream.")

    # 5. Inject subtle frequency/drift anomaly (still within 45–55 min/max bounds, so static guards would miss it!)
    t_anom = np.linspace(0, 6 * np.pi, 20)
    subtle_waveform_fault = 50.0 + 4.5 * np.sin(4.5 * t_anom)  # Abnormal oscillation frequency
    detected_failures = []
    for val in subtle_waveform_fault:
        detected_failures.extend(node.inject_telemetry("op_pa_current", float(val)))

    print(f"Anomaly Reconstruction MSE: {lstm_detector.last_reconstruction_error:.5f}")
    assert len(detected_failures) == 1, "LSTM Autoencoder failed to detect subtle waveform anomaly!"
    assert detected_failures[0].failure_type == "PowerAmplifierDegradation"
    print(f"PASSED: Subtle waveform anomaly caught -> Emitted '{detected_failures[0].failure_type}'")

    # 6. Restore normal waveform -> verify Fault Thread Clear pair
    recovery_stream = generate_noisy_sensor_stream(n_points=30, seed=105)
    clear_events = []
    for val in recovery_stream:
        clear_events.extend(node.inject_telemetry("op_pa_current", float(val)))

    assert any(f.alarm_state.value == "ceased" for f in clear_events), "Agent failed to clear alarm upon recovery!"
    print("PASSED: Alarm ceased automatically when sensor waveform returned to normal baseline.")

if __name__ == "__main__":
    test_lstm_autoencoder_condition_detection()
