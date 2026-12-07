#!/usr/bin/env python3

"""
Author: Rajib Dash
Tests for the basic filter models of the Fault Handling Agent (Section 5.4.2).

A filter turns the Abnormal Conditions of one condition detection function into a
stable Permanent Abnormal Condition. Every test drives a filter with explicit
timestamps (seconds), so the results do not depend on how fast the test runs:

* `process(abnormal_condition)` feeds a set or reset of the Abnormal Condition;
* `poll(now)` lets the filter react to time that has passed without a new input.

Both return the Permanent Abnormal Condition when it is set or reset, else None.
"""

from fault_handling_agent import (
    AbnormalCondition, CompositeFilter, CountingFilter, FrequencyFilter, LeakyBucketFilter,
    PassThroughFilter, TimeFilter
)


def abnormal_condition(is_active: bool, timestamp: float) -> AbnormalCondition:
    """Builds the set (`is_active=True`) or reset of an Abnormal Condition at `timestamp`."""
    return AbnormalCondition(
        ac_id="ac", op_id="op", resource_id="res", condition_type="cond",
        is_active=is_active, timestamp=timestamp
    )


def run_cycle(flt, start: float, length: float = 0.1) -> list:
    """
    Feeds one Abnormal Condition Cycle (a set at `start`, a reset `length` seconds
    later) and returns the Permanent Abnormal Conditions the filter emitted.
    """
    outputs = [
        flt.process(abnormal_condition(True, start)),
        flt.process(abnormal_condition(False, start + length))
    ]
    return [pac for pac in outputs if pac is not None]


# --- Pass-through filter ---

def test_pass_through_filter_forwards_set_and_reset():
    """
    A pass-through filter makes every Abnormal Condition permanent at once and resets it
    with the condition; time has no effect.
    """
    flt = PassThroughFilter()

    raised = flt.process(abnormal_condition(True, 1.0))
    assert raised is not None and raised.is_active and raised.is_permanent

    assert flt.poll(50.0) is None  # time alone changes nothing

    ceased = flt.process(abnormal_condition(False, 60.0))
    assert ceased is not None and not ceased.is_active and ceased.is_permanent


# --- Time filter ---

def test_time_filter_sets_only_after_condition_lasted_for_duration():
    """
    Time filter: the Permanent Abnormal Condition is set exactly when the condition has
    lasted `duration_sec`, keeps the identity of the original condition, is not repeated,
    and is reset together with the condition.
    """
    flt = TimeFilter(duration_sec=2.0)

    assert flt.process(abnormal_condition(True, 0.0)) is None
    assert flt.poll(1.9) is None

    raised = flt.poll(2.0)
    assert raised is not None and raised.is_active and raised.is_permanent
    assert raised.timestamp == 2.0
    assert (raised.op_id, raised.resource_id, raised.condition_type) == ("op", "res", "cond")

    assert flt.poll(3.0) is None  # already set: no repeated output

    ceased = flt.process(abnormal_condition(False, 5.0))
    assert ceased is not None and not ceased.is_active


def test_time_filter_ignores_condition_shorter_than_duration():
    """
    Time filter: a condition shorter than the filter time is ignored, and a later
    condition starts a new timer.
    """
    flt = TimeFilter(duration_sec=2.0)

    assert run_cycle(flt, start=0.0, length=1.0) == []
    assert flt.poll(10.0) is None

    # A new cycle starts its own timer: 1.5 s after the new set is still too short
    assert flt.process(abnormal_condition(True, 20.0)) is None
    assert flt.poll(21.5) is None


def test_time_filter_reset_duration_bridges_short_gaps():
    """
    Time filter with a reset filter time: a short disappearance of the condition does not
    reset the Permanent Abnormal Condition; it is reset once the condition has been gone
    for `reset_duration_sec`.
    """
    flt = TimeFilter(duration_sec=2.0, reset_duration_sec=1.0)
    flt.process(abnormal_condition(True, 0.0))
    assert flt.poll(2.0) is not None

    # The condition disappears for 0.5 s only: the permanent condition stays set
    assert flt.process(abnormal_condition(False, 3.0)) is None
    assert flt.process(abnormal_condition(True, 3.5)) is None

    # It disappears for good: reset once it has been gone for reset_duration_sec
    assert flt.process(abnormal_condition(False, 6.0)) is None
    assert flt.poll(6.9) is None
    ceased = flt.poll(7.0)
    assert ceased is not None and not ceased.is_active


def test_forced_reset_does_not_wait_for_the_reset_filter_time():
    """
    When the observed resource is removed, the Permanent Abnormal Condition is reset at
    once, also if the filter would hold it for a reset filter time. A condition that
    is not permanent has nothing to reset.
    """
    flt = TimeFilter(duration_sec=2.0, reset_duration_sec=60.0)
    assert flt.force_reset(0.5) is None

    flt.process(abnormal_condition(True, 1.0))
    assert flt.poll(3.0) is not None
    assert flt.process(abnormal_condition(False, 4.0)) is None  # held by the reset filter time

    reset = flt.force_reset(5.0)

    assert reset is not None
    assert (reset.is_active, reset.is_permanent, reset.timestamp) == (False, True, 5.0)
    assert not flt.is_permanent_active
    assert flt.force_reset(6.0) is None


# --- Leaky bucket filter ---

def test_leaky_bucket_sets_on_burst_and_resets_when_drained():
    """
    Leaky bucket: three Abnormal Condition Cycles within two seconds fill the bucket to the
    raise threshold; the Permanent Abnormal Condition is reset when the bucket has drained
    to the reset threshold.
    """
    flt = LeakyBucketFilter(leak_rate_per_sec=0.1, raise_threshold=2.5, reset_threshold=0.5)

    assert run_cycle(flt, start=0.0) == []
    assert run_cycle(flt, start=1.0) == []
    burst = run_cycle(flt, start=2.0)  # third cycle within 2 s: level 2.8 >= 2.5
    assert len(burst) == 1 and burst[0].is_active and burst[0].timestamp == 2.0

    assert flt.poll(24.0) is None  # level 0.6: still above the reset threshold
    ceased = flt.poll(26.0)        # level 0.4: drained below the reset threshold
    assert ceased is not None and not ceased.is_active


def test_leaky_bucket_ignores_sparse_cycles():
    """
    Leaky bucket: cycles that are far apart drain away in between and never reach the raise threshold.
    """
    flt = LeakyBucketFilter(leak_rate_per_sec=0.1, raise_threshold=2.5, reset_threshold=0.5)

    # The bucket drains completely between cycles that are 20 s apart
    for start in (0.0, 20.0, 40.0, 60.0):
        assert run_cycle(flt, start) == []


def test_leaky_bucket_counts_a_lasting_condition_once():
    """
    Leaky bucket: it measures the density of cycles, so one lasting condition is a single
    unit and does not set the Permanent Abnormal Condition. Lasting conditions are the job
    of the time filter.
    """
    flt = LeakyBucketFilter(leak_rate_per_sec=0.1, raise_threshold=2.5, reset_threshold=0.5)

    # One long cycle is one unit in the bucket, however long it lasts
    assert flt.process(abnormal_condition(True, 0.0)) is None
    assert flt.poll(5.0) is None
    assert flt.bucket_level < 1.0


# --- Frequency filter ---

def test_frequency_filter_sets_above_and_resets_below_threshold():
    # 3 cycles within 10 s is 0.3 cycles/s
    """
    Frequency filter: set when the cycles per second in the sliding window reach the raise
    frequency, kept between the two thresholds, and reset below the clear frequency.
    """
    flt = FrequencyFilter(window_sec=10.0, raise_frequency=0.3, clear_frequency=0.2)

    assert run_cycle(flt, start=0.0) == []
    assert run_cycle(flt, start=1.0) == []
    raised = run_cycle(flt, start=2.0)
    assert len(raised) == 1 and raised[0].is_active

    assert flt.poll(9.9) is None   # 3 cycles still inside the window
    assert flt.poll(10.5) is None  # 2 cycles = 0.2/s: not yet below clear_frequency
    ceased = flt.poll(11.5)        # 1 cycle = 0.1/s
    assert ceased is not None and not ceased.is_active


def test_frequency_filter_ignores_low_frequency():
    """
    Frequency filter: cycles that never reach the raise frequency within the window are ignored.
    """
    flt = FrequencyFilter(window_sec=10.0, raise_frequency=0.3)

    for start in (0.0, 6.0, 12.0, 18.0):  # never 3 cycles within 10 s
        assert run_cycle(flt, start) == []


# --- Counting filter ---

def test_counting_filter_sets_at_threshold_and_needs_external_reset():
    """
    Counting filter: set when the number of cycles reaches the threshold, whatever their
    spacing; it stays set until `external_reset` is called.
    """
    flt = CountingFilter(threshold_count=3)

    assert run_cycle(flt, start=0.0) == []
    assert run_cycle(flt, start=100.0) == []
    raised = run_cycle(flt, start=200.0)  # spacing does not matter, only the count
    assert len(raised) == 1 and raised[0].is_active

    assert flt.poll(10_000.0) is None  # neither time nor the reset of the condition clears it

    flt.external_reset()
    ceased = flt.poll(10_001.0)
    assert ceased is not None and not ceased.is_active


def test_counting_filter_resets_after_quiet_period():
    """
    Counting filter with a quiet period: reset when no cycle arrives for the quiet period,
    after which counting starts from zero.
    """
    flt = CountingFilter(threshold_count=2, quiet_period_sec=30.0)

    run_cycle(flt, start=0.0)
    assert len(run_cycle(flt, start=5.0)) == 1

    assert flt.poll(34.9) is None
    ceased = flt.poll(35.0)  # 30 s without a new cycle
    assert ceased is not None and not ceased.is_active

    assert run_cycle(flt, start=100.0) == []  # counting starts again from zero


# --- Combination of filter models ---

def test_composite_filter_sets_on_lasting_condition():
    """
    Combined filter: a lasting condition is caught by the time filter member and reset
    together with the condition.
    """
    flt = CompositeFilter(
        LeakyBucketFilter(leak_rate_per_sec=0.1, raise_threshold=2.5, reset_threshold=0.5),
        TimeFilter(duration_sec=5.0)
    )

    assert flt.process(abnormal_condition(True, 0.0)) is None
    assert flt.poll(4.9) is None
    raised = flt.poll(5.0)  # the time filter member trips
    assert raised is not None and raised.is_active

    ceased = flt.process(abnormal_condition(False, 8.0))
    assert ceased is not None and not ceased.is_active


def test_composite_filter_sets_on_burst_and_holds_until_all_members_reset():
    """
    Combined filter: a burst is caught by the leaky bucket member; the Permanent Abnormal
    Condition stays set until every member has reset, here until the bucket has drained.
    """
    flt = CompositeFilter(
        LeakyBucketFilter(leak_rate_per_sec=0.1, raise_threshold=2.5, reset_threshold=0.5),
        TimeFilter(duration_sec=5.0)
    )

    run_cycle(flt, start=0.0)
    run_cycle(flt, start=1.0)
    raised = run_cycle(flt, start=2.0)  # the leaky bucket member trips
    assert len(raised) == 1 and raised[0].is_active

    assert flt.poll(24.0) is None
    ceased = flt.poll(26.0)
    assert ceased is not None and not ceased.is_active
