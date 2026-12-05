"""Benchmark interfaces and strict oracle cost-accounting tracker for Paper 3."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def make_rng(seed: int) -> np.random.Generator:
    """Deterministic NumPy Generator from integer seed."""
    return np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)


def hash_array(arr: np.ndarray) -> str:
    """Stable SHA-256 hex digest of a float64 array."""
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


@dataclass
class EvalTraceEntry:
    """Single auditable high-fi evaluation record for anytime equal-cost curves."""

    hi_step: int
    cum_low_calls: int
    f_hi: float
    max_g_hi: float
    sum_pos_g_hi: float
    feasible: bool
    best_feas_obj: Optional[float]
    penalized_best_obj: float
    feasible_utility: float
    gate_non_null_mean: Optional[float] = None


class DualChannelBenchmark(ABC):
    """Abstract high-dimensional constrained black-box benchmark with asymmetric channels.

    Convention (strictly uniform across ALL domains):
      - Decision space: x in [0, 1]^dim
      - Objective: MINIMIZE f_hi(x)
      - Constraints: g_hi,j(x) <= 0 for all j = 0, ..., n_con - 1
      - Low-fidelity channel: cheap noisy/biased/decoy (f_low(x), g_low(x))
      - Infeasible ceiling `f_infeas_ceiling`: fixed pre-registered constant strictly above
        typical feasible objectives so `penalized_best_obj` and `feasible_utility` are
        well-defined on ALL seeds (including infeasible seeds) with zero trajectory peeking.
    """

    name: str
    regime: str
    dim: int
    n_con: int
    seed: int
    f_infeas_ceiling: float
    natural_cost_ratio: float

    @abstractmethod
    def _eval_highfi_impl(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (f_hi [N], G_hi [N, m]) for X in [0, 1]^{N x d}."""

    @abstractmethod
    def _eval_lowfi_impl(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (f_low [N], G_low [N, m]) for X in [0, 1]^{N x d}."""

    def eval_highfi_raw(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = np.clip(np.atleast_2d(np.asarray(X, dtype=np.float64)), 0.0, 1.0)
        if X_arr.shape[1] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got shape {X_arr.shape}")
        f, G = self._eval_highfi_impl(X_arr)
        f_out = np.asarray(f, dtype=np.float64).ravel()
        G_out = np.asarray(G, dtype=np.float64).reshape(len(X_arr), self.n_con)
        if not (np.all(np.isfinite(f_out)) and np.all(np.isfinite(G_out))):
            raise RuntimeError(f"Non-finite high-fi oracle output in {self.name}/{self.regime}")
        return f_out, G_out

    def eval_lowfi_raw(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = np.clip(np.atleast_2d(np.asarray(X, dtype=np.float64)), 0.0, 1.0)
        if X_arr.shape[1] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got shape {X_arr.shape}")
        f, G = self._eval_lowfi_impl(X_arr, rng)
        f_out = np.asarray(f, dtype=np.float64).ravel()
        G_out = np.asarray(G, dtype=np.float64).reshape(len(X_arr), self.n_con)
        if not (np.all(np.isfinite(f_out)) and np.all(np.isfinite(G_out))):
            raise RuntimeError(f"Non-finite low-fi oracle output in {self.name}/{self.regime}")
        return f_out, G_out


@dataclass
class OracleMeter:
    """Fail-closed oracle meter wrapping a DualChannelBenchmark.

    Every optimizer MUST query the benchmark strictly through this meter so exact
    high-fi/low-fi budgets and anytime trajectories are audited identically across arms.
    """

    benchmark: DualChannelBenchmark
    low_rng: np.random.Generator
    max_highfi: int
    max_lowfi: int
    n_highfi_calls: int = 0
    n_lowfi_calls: int = 0
    best_feas_obj: Optional[float] = None
    best_infeas_viol: float = float("inf")
    trace: List[EvalTraceEntry] = field(default_factory=list)

    def eval_highfi(
        self, X: np.ndarray, gate_non_null_mean: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = np.clip(np.atleast_2d(np.asarray(X, dtype=np.float64)), 0.0, 1.0)
        n = len(X_arr)
        if self.n_highfi_calls + n > self.max_highfi:
            raise RuntimeError(
                f"High-fi budget exceeded: {self.n_highfi_calls} + {n} > {self.max_highfi}"
            )
        f, G = self.benchmark.eval_highfi_raw(X_arr)
        ceil_v = float(self.benchmark.f_infeas_ceiling)
        for i in range(n):
            self.n_highfi_calls += 1
            fi = float(f[i])
            gi = G[i]
            max_g = float(np.max(gi))
            sum_pos = float(np.sum(np.maximum(gi, 0.0)))
            is_feas = bool(max_g <= 0.0)
            if is_feas:
                if fi > ceil_v:
                    raise RuntimeError(
                        f"Feasible objective {fi:.4f} exceeded f_infeas_ceiling={ceil_v:.4f} "
                        f"on {self.benchmark.name}/{self.benchmark.regime}!"
                    )
                if self.best_feas_obj is None or fi < self.best_feas_obj:
                    self.best_feas_obj = fi
            else:
                if sum_pos < self.best_infeas_viol:
                    self.best_infeas_viol = sum_pos

            if self.best_feas_obj is not None:
                pen_obj = float(self.best_feas_obj)
                feas_util = max(0.0, ceil_v - float(self.best_feas_obj))
            else:
                pen_obj = ceil_v + float(self.best_infeas_viol)
                feas_util = 0.0

            self.trace.append(
                EvalTraceEntry(
                    hi_step=self.n_highfi_calls,
                    cum_low_calls=self.n_lowfi_calls,
                    f_hi=fi,
                    max_g_hi=max_g,
                    sum_pos_g_hi=sum_pos,
                    feasible=is_feas,
                    best_feas_obj=self.best_feas_obj,
                    penalized_best_obj=pen_obj,
                    feasible_utility=feas_util,
                    gate_non_null_mean=gate_non_null_mean,
                )
            )
        return f, G

    def eval_lowfi(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = np.clip(np.atleast_2d(np.asarray(X, dtype=np.float64)), 0.0, 1.0)
        n = len(X_arr)
        if self.n_lowfi_calls + n > self.max_lowfi:
            raise RuntimeError(
                f"Low-fi budget exceeded: {self.n_lowfi_calls} + {n} > {self.max_lowfi}"
            )
        f, G = self.benchmark.eval_lowfi_raw(X_arr, self.low_rng)
        self.n_lowfi_calls += n
        return f, G

    def snapshot_at_cost(self, total_cost_budget: float, cost_ratio: float) -> Dict[str, Any]:
        """Return exact best metrics achieved within total cost <= total_cost_budget.

        Total cost is measured in high-fi units: n_hi + n_low / cost_ratio.
        """
        best_entry: Optional[EvalTraceEntry] = None
        n_feas_within = 0
        n_hi_within = 0
        for e in self.trace:
            cost = float(e.hi_step) + float(e.cum_low_calls) / float(cost_ratio)
            if cost <= total_cost_budget + 1e-9:
                best_entry = e
                n_hi_within += 1
                if e.feasible:
                    n_feas_within += 1
        if best_entry is None:
            ceil_v = float(self.benchmark.f_infeas_ceiling)
            return {
                "hi_used": 0,
                "low_used": 0,
                "found_any": 0.0,
                "best_feas_obj": None,
                "penalized_best_obj": ceil_v + 10.0,
                "feasible_utility": 0.0,
                "feas_rate": 0.0,
            }
        return {
            "hi_used": best_entry.hi_step,
            "low_used": best_entry.cum_low_calls,
            "found_any": 1.0 if best_entry.best_feas_obj is not None else 0.0,
            "best_feas_obj": best_entry.best_feas_obj,
            "penalized_best_obj": best_entry.penalized_best_obj,
            "feasible_utility": best_entry.feasible_utility,
            "feas_rate": float(n_feas_within) / float(max(n_hi_within, 1)),
        }
