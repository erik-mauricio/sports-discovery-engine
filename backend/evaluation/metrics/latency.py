"""Per-stage latency measurement and aggregation."""

import time
from contextlib import contextmanager


class StageTimer:
    """Records elapsed wall-clock time (ms) for named stages within one query."""

    def __init__(self) -> None:
        self.stages_ms: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        """Times the wrapped block and records its elapsed ms under `name`."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.stages_ms[name] = (time.perf_counter() - start) * 1000.0


def _percentile(sorted_values: list[float], p: float) -> float:
    """Linear-interpolated percentile p (0-1) of an already-sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    index = p * (len(sorted_values) - 1)
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = index - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction


def aggregate_latencies(samples: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """samples: one dict of {stage_name: ms} per query. Returns per-stage
    mean/median/p95/max, defaulting missing stages to 0.0 for stability."""
    stage_names: set[str] = set()
    for sample in samples:
        stage_names.update(sample.keys())

    summary: dict[str, dict[str, float]] = {}
    for stage in stage_names:
        values = sorted(sample.get(stage, 0.0) for sample in samples)
        if not values:
            summary[stage] = {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
            continue
        summary[stage] = {
            "mean": sum(values) / len(values),
            "median": _percentile(values, 0.5),
            "p95": _percentile(values, 0.95),
            "max": values[-1],
        }
    return summary
