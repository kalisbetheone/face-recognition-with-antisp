"""
Timing & Profiling Utilities
=============================
Đo latency từng trạm — quan trọng cho edge optimization.

Usage:
    with Timer("FAS inference") as t:
        result = model.predict(face)
    print(t.elapsed_ms)

    # Hoặc dùng decorator
    @profile_latency("detector")
    def detect_faces(frame):
        ...
"""

import time
import functools
from collections import defaultdict
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class Timer:
    """Context manager đo thời gian (ms)."""

    def __init__(self, name: str = "", log: bool = False):
        self.name = name
        self.log = log
        self.elapsed_ms: float = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000
        if self.log and self.name:
            logger.debug("%s: %.1fms", self.name, self.elapsed_ms)


class LatencyTracker:
    """
    Track latency stats cho từng trạm.
    In ra summary khi cần.

    Usage:
        tracker = LatencyTracker()
        tracker.record("detector", 12.5)
        tracker.record("fas", 35.2)
        tracker.summary()
    """

    def __init__(self):
        self._data: dict[str, list[float]] = defaultdict(list)

    def record(self, name: str, elapsed_ms: float) -> None:
        self._data[name].append(elapsed_ms)

    def get_stats(self, name: str) -> dict:
        values = self._data.get(name, [])
        if not values:
            return {"count": 0}
        return {
            "count": len(values),
            "mean_ms": sum(values) / len(values),
            "min_ms": min(values),
            "max_ms": max(values),
            "last_ms": values[-1],
        }

    def summary(self) -> str:
        lines = ["=" * 60, "Latency Summary", "=" * 60]
        total_mean = 0.0
        for name in self._data:
            s = self.get_stats(name)
            lines.append(
                f"  {name:<20s}: mean={s['mean_ms']:7.1f}ms  "
                f"min={s['min_ms']:7.1f}ms  max={s['max_ms']:7.1f}ms  "
                f"(n={s['count']})"
            )
            total_mean += s["mean_ms"]
        lines.append(f"  {'TOTAL':<20s}: ~{total_mean:.1f}ms per frame")
        lines.append("=" * 60)
        result = "\n".join(lines)
        logger.info("\n%s", result)
        return result

    def reset(self) -> None:
        self._data.clear()


def profile_latency(name: str, tracker: Optional[LatencyTracker] = None):
    """
    Decorator để auto-profile một function.

    Usage:
        tracker = LatencyTracker()

        @profile_latency("detect", tracker)
        def detect_faces(frame):
            ...
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with Timer(name) as t:
                result = func(*args, **kwargs)
            if tracker is not None:
                tracker.record(name, t.elapsed_ms)
            return result
        return wrapper
    return decorator
