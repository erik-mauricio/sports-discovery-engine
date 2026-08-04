"""Tests for stage timing and latency aggregation in metrics/latency.py."""

import time

from backend.evaluation.metrics.latency import StageTimer, aggregate_latencies


def test_stage_timer_records_elapsed_time():
    """StageTimer.stage records the elapsed wall-clock time of its block in ms."""
    timer = StageTimer()
    with timer.stage("retrieval"):
        time.sleep(0.01)
    assert timer.stages_ms["retrieval"] >= 10.0


def test_aggregate_latencies_basic_stats():
    """aggregate_latencies computes mean/median/max per stage across samples."""
    samples = [{"retrieval": 10.0}, {"retrieval": 20.0}, {"retrieval": 30.0}]
    summary = aggregate_latencies(samples)
    assert summary["retrieval"]["mean"] == 20.0
    assert summary["retrieval"]["median"] == 20.0
    assert summary["retrieval"]["max"] == 30.0


def test_aggregate_latencies_missing_stage_defaults_to_zero():
    """A sample missing a stage contributes 0.0 for that stage's mean."""
    samples = [{"retrieval": 10.0}, {"fusion": 5.0}]
    summary = aggregate_latencies(samples)
    assert summary["retrieval"]["mean"] == 5.0
    assert summary["fusion"]["mean"] == 2.5


def test_aggregate_latencies_empty_input():
    """An empty sample list yields an empty summary."""
    assert aggregate_latencies([]) == {}
