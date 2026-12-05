"""Benchmark factory for Paper 3 Phase 0 Kill-Gate."""

from __future__ import annotations

from src.benchmarks.base import DualChannelBenchmark, EvalTraceEntry, OracleMeter, hash_array, make_rng
from src.benchmarks.nonpoly_50d import NonPoly50DBenchmark
from src.benchmarks.rover_56d_mf import Rover56DMFBiasBenchmark
from src.benchmarks.stochnet_60d_mf import StochNet60DMFBenchmark


def build_benchmark(domain: str, regime: str, seed: int) -> DualChannelBenchmark:
    if domain in ("CoupledTrig50D", "RotatedRing50D"):
        return NonPoly50DBenchmark(variant=domain, regime=regime, seed=seed)
    if domain == "Rover56D_MF":
        return Rover56DMFBiasBenchmark(regime=regime, seed=seed)
    if domain == "StochNet60D_MF":
        return StochNet60DMFBenchmark(regime=regime, seed=seed)
    raise ValueError(f"Unknown domain={domain!r}")


__all__ = [
    "DualChannelBenchmark",
    "EvalTraceEntry",
    "OracleMeter",
    "NonPoly50DBenchmark",
    "Rover56DMFBiasBenchmark",
    "StochNet60DMFBenchmark",
    "build_benchmark",
    "hash_array",
    "make_rng",
]
