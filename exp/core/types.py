"""
core/types.py — BenchResult dataclass and measure() timing harness.

These are the two primitives used by every experiment module.
"""

import gc
import time
from dataclasses import dataclass, field
from typing import Callable, List

import numpy as np

from exp.config import WARMUP_RUNS, BENCH_ITERATIONS


# ── BenchResult ───────────────────────────────────────────────────────────────

@dataclass
class BenchResult:
    """Timing result for a single (framework, scenario) cell.

    Attributes:
        name:  Human-readable label used in tables and figures.
        times: List of wall-clock seconds, one per measured iteration.
               Warm-up runs are excluded.
    """
    name: str
    times: List[float] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return float(np.mean(self.times)) if self.times else 0.0

    @property
    def std(self) -> float:
        return float(np.std(self.times, ddof=0)) if self.times else 0.0

    def to_dict(self) -> dict:
        return {"__bench__": True, "name": self.name, "times": self.times}

    @classmethod
    def from_dict(cls, d: dict) -> "BenchResult":
        return cls(name=d["name"], times=d["times"])


# ── measure() ─────────────────────────────────────────────────────────────────

def measure(
    func: Callable,
    name: str = "",
    warmup: int = WARMUP_RUNS,
    iterations: int = BENCH_ITERATIONS,
) -> BenchResult:
    """Run *func* and return a BenchResult with wall-clock timings.

    Args:
        func:       Zero-argument callable to benchmark.
        name:       Label stored in BenchResult (e.g. "TsFileDataFrame").
        warmup:     Number of discarded warm-up calls before measurement.
                    Eliminates cold-start cache and JIT effects.
        iterations: Number of timed iterations. Mean ± std are reported.

    Returns:
        BenchResult with `name` and `times` (length == iterations).
    """
    for _ in range(warmup):
        r = func()
        del r
        gc.collect()

    times: List[float] = []
    for _ in range(iterations):
        gc.collect()
        t0 = time.perf_counter()
        r = func()
        t1 = time.perf_counter()
        times.append(t1 - t0)
        del r

    return BenchResult(name=name, times=times)
