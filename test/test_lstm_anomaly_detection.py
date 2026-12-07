#!/usr/bin/env python3

"""
Author: Rajib Dash
Test suite for LSTM Autoencoder-based time-series anomaly detection.

Scenario: the drain current of a radio unit's power amplifier is a noisy periodic
signal. A static min/max guard cannot tell a healthy waveform from a faulty one with
the same amplitude, so the condition detection uses an LSTM Autoencoder that has
learned the normal waveform (Section 5.4.1); its guard criterion is the reconstruction
error. The AI Framework trains it from the Knowledge Base (Section 5.5.5).

Because the detector is fed with noisy data it flickers now and then. A filter
(Section 5.4.2) therefore decides when the Abnormal Condition is permanent: a leaky
bucket catches bursts of short anomalies and a time filter catches a lasting anomaly.

All streams use the same sampling rate (one sample per second of simulated time), so a
"normal" test stream really looks like the training data.
"""

import numpy as np  # type: ignore[import-not-found]
import torch  # type: ignore[import-not-found]

from fault_handling_agent import (
    CompositeFilter, LeakyBucketFilter, ObservationPoint, ReportClass, SystemNode, TimeFilter
)
from fault_handling_agent.timeseries_detector import LSTMAutoencoderConditionDetection

# One oscillation of the healthy signal takes about 23 samples
RADIANS_PER_SAMPLE = 30 * np.pi / 350
SAMPLE_PERIOD_SEC = 1.0


def generate_noisy_sensor_stream(n_points: int = 300, seed: int = 42) -> np.ndarray:
    """
    Simulates a periodic cooling/voltage sensor with Gaussian jitter.

    Args:
        n_points: number of samples. The sampling rate is fixed, so a longer stream
            covers more oscillations rather than sampling them more densely.
        seed: seed of the noise.

    Returns:
        The samples: a sine around 50 with amplitude 5 plus noise.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_points) * RADIANS_PER_SAMPLE
    clean_signal = 50.0 + 5.0 * np.sin(t)
    noise = rng.normal(0.0, 0.35, size=n_points)
    return clean_signal + noise


class SensorFeed:
    """Feeds samples to an Observation Point of a System, one sample per simulated second."""
    def __init__(self, node: SystemNode, op_id: str):
        """
        Args:
            node: the System that owns the Observation Point.
            op_id: the Observation Point to feed.
        """
        self.node = node
        self.op_id = op_id
        self.clock = 0.0

    def feed(self, samples) -> list:
        """Injects the samples in order and returns the System Failures raised or ceased."""
        emitted = []
        for value in samples:
            self.clock += SAMPLE_PERIOD_SEC
            emitted.extend(self.node.inject_telemetry(self.op_id, float(value), timestamp=self.clock))
        return emitted


def test_lstm_autoencoder_condition_detection():
    """
    End-to-end: the AI Framework trains the LSTM Autoencoder on the normal history in the
    Knowledge Base. A normal stream then raises no alarm, a waveform anomaly within the
    normal amplitude raises exactly one Service Alarm, and the alarm ceases when the
    waveform is normal again.
    """
    print("\n--- TEST: LSTM Autoencoder Time-Series Anomaly Detection ---")
    torch.manual_seed(0)  # reproducible model initialisation and training
    node = SystemNode("RadioUnit_PA_01", is_managed_boundary=True, enable_ai=True)

    # 1. Populate Knowledge Base with normal noisy sensor history
    normal_history = generate_noisy_sensor_stream(n_points=350)
    kb = node.fh_agent.kb
    assert kb is not None, "AI-enabled agent must have a knowledge base"
    for val in normal_history:
        kb.insert_fact("SensorTimeSeries", {"sensor_value": float(val), "is_fault": False})

    # 2. Register LSTM Autoencoder ConditionDetection + filter (Sec 5.4.1 & 5.4.2)
    op_sensor = ObservationPoint("op_pa_current", "RadioUnit_PA_01", "pa_drain_current", current_value=50.0)
    lstm_detector = LSTMAutoencoderConditionDetection(
        op_id="op_pa_current",
        condition_type="PADrainCurrentAnomaly",
        window_size=12,
        n_features=1
    )
    anomaly_filter = CompositeFilter(
        LeakyBucketFilter(leak_rate_per_sec=0.2, raise_threshold=2.0, reset_threshold=0.5),
        TimeFilter(duration_sec=5.0)
    )

    node.fh_agent.register_observation_point(
        op=op_sensor,
        detector=lstm_detector,
        error_type="PowerAmplifierDegradation",
        filter_obj=anomaly_filter,
        is_service_impact=True
    )

    # 3. AI Framework trains LSTM baseline & sets dynamic guard criterion
    ai_framework = node.fh_agent.ai_framework
    assert ai_framework is not None, "AI-enabled agent must have an AI framework"
    ai_framework.calibrate_timeseries_detectors(node.fh_agent, metric_col="sensor_value")
    assert lstm_detector.is_trained
    assert any(f["fact_type"] == "LearnedGuardParameter" for f in kb.facts)
    print(f"Learned Reconstruction MSE Guard Threshold: {lstm_detector.reconstruction_threshold:.5f}")

    sensor = SensorFeed(node, "op_pa_current")

    # 4. Feed normal noisy test stream -> verify zero false positives
    false_alarms = sensor.feed(generate_noisy_sensor_stream(n_points=40, seed=99))

    assert len(false_alarms) == 0, f"Unexpected false alarms on normal noisy stream: {len(false_alarms)}"
    print("PASSED: Zero false alarms on normal noisy sensor stream.")

    # 5. Inject subtle frequency/drift anomaly (still within 45-55 min/max bounds, so static guards would miss it!)
    t_anom = np.linspace(0, 6 * np.pi, 20)
    subtle_waveform_fault = 50.0 + 4.5 * np.sin(4.5 * t_anom)  # Abnormal oscillation frequency
    detected_failures = sensor.feed(subtle_waveform_fault)

    print(f"Anomaly Reconstruction MSE: {lstm_detector.last_reconstruction_error:.5f}")
    assert len(detected_failures) == 1, "LSTM Autoencoder failed to detect subtle waveform anomaly!"
    assert detected_failures[0].failure_type == "PowerAmplifierDegradation"
    assert detected_failures[0].report_class == ReportClass.SERVICE_ALARM
    print(f"PASSED: Subtle waveform anomaly caught -> Emitted '{detected_failures[0].failure_type}'")

    # 6. Restore normal waveform -> verify Fault Thread Clear pair
    clear_events = sensor.feed(generate_noisy_sensor_stream(n_points=30, seed=105))

    assert [f.alarm_state.value for f in clear_events] == ["ceased"], "Agent failed to clear alarm upon recovery!"
    assert clear_events[0] is detected_failures[0]
    assert node.fh_agent.reporting.active_failures == {}
    print("PASSED: Alarm ceased automatically when sensor waveform returned to normal baseline.")


if __name__ == "__main__":
    test_lstm_autoencoder_condition_detection()
