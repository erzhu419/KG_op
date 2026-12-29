"""Shared interface for the development benchmarks.

The event is always a strict exceedance of gamma. A policy matrix uses the
same shock in every column of each row, including any deterministic costs.
"""

from __future__ import annotations

from operator import index
from typing import Literal, NamedTuple, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class TaskSpec(Protocol):
    """Standard-normal shocks, loss observations and analytical comparators."""

    domain: str
    task_id: str
    d: int
    gamma: float
    is_exact_null: bool
    shift_kind: Literal["aligned", "exact_null", "empirical_shift"]

    def evaluate(self, Z: np.ndarray) -> np.ndarray: ...

    def evaluate_policies(self, Z: np.ndarray) -> np.ndarray | None: ...

    def omc_halfspaces(self) -> tuple[np.ndarray, np.ndarray] | None: ...

    def zerosim_proxy_subspace(self, k: int) -> np.ndarray: ...


class TaskSuite(NamedTuple):
    """Separate observed structural changes from independent-complement controls."""

    archive_tasks: list[TaskSpec]
    target_tasks: list[TaskSpec]
    shift_tasks: list[TaskSpec]
    exact_null_tasks: list[TaskSpec]


def validate_draws(Z: np.ndarray, d: int) -> np.ndarray:
    draws = np.asarray(Z, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[1] != d:
        raise ValueError(f"Expected draws with shape (N, {d}), got {draws.shape}")
    if not np.isfinite(draws).all():
        raise ValueError("All shocks must be finite")
    return draws


def validate_rank(k: int, d: int) -> int:
    rank = index(k)
    if not 0 <= rank <= d:
        raise ValueError(f"Rank must lie in [0, {d}]")
    return rank


def verify_zero_local_gradient(task: TaskSpec, eps: float = 0.05) -> float:
    """Return the largest absolute one-sided coordinate slope at the origin.

    Checking both sides separately detects symmetric departures from a flat
    neighborhood that a centered difference would cancel.
    """
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    steps = eps * np.eye(task.d)
    losses = task.evaluate(np.vstack((np.zeros(task.d), steps, -steps)))
    return float(np.max(np.abs(losses[1:] - losses[0])) / eps)


# The domain modules share the protocol and validation helpers above. Importing
# the factories never opens either data source or constructs an operating day.
from .ieee_corrective_opf import make_ieee118_suite
from .kf49_nonlinear import make_kf49_suite
from .supply_recourse import make_supply80_suite

__all__ = [
    "TaskSpec",
    "TaskSuite",
    "make_ieee118_suite",
    "make_kf49_suite",
    "make_supply80_suite",
    "verify_zero_local_gradient",
]
