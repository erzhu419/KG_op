"""Benchmark suites for Bidirectional Meta-Pruner (v1.2.1).

Uses lazy attribute resolution so Track A (`highspy`-backed 2SP CFLP) and Track S
(synthetic counterexamples) can be imported independently without cross-dependency failures.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "track_a_2sp_cflp",
    "track_s_counterexamples",
]


def __getattr__(name: str) -> Any:
    if name in ("track_a_2sp_cflp", "track_s_counterexamples"):
        return importlib.import_module(f"src.benchmarks.{name}")
    raise AttributeError(f"module 'src.benchmarks' has no attribute {name!r}")
