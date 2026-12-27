"""Public track interface. A call buys one policy on one complete scenario."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, Sequence, runtime_checkable

import numpy as np

Trace = tuple[np.ndarray, np.ndarray]  # seconds and mass (1/N per patient)
WeightedData = Sequence[Sequence[Trace]]  # indexed [policy][scenario]


@dataclass(frozen=True)
class OperationalContext:
    origin_id: str
    split: Literal["source", "dev", "confirmation"]
    menu_size: int
    features: np.ndarray
    feature_names: tuple[str, ...]
    proxy_scores: np.ndarray
    mean_anchor_cols: tuple[int, ...]
    policy_metadata: dict = field(default_factory=dict)
    incumbent_idx: int | None = None

    def __post_init__(self):
        if self.split not in ("source", "dev", "confirmation"):
            raise ValueError("unknown split")
        p = len(self.feature_names)
        if (self.menu_size < 1 or self.features.shape != (self.menu_size, p)
                or len(set(self.feature_names)) != p
                or self.proxy_scores.shape != (self.menu_size,)
                or not np.isfinite(self.proxy_scores).all()):
            raise ValueError("invalid menu, feature IDs or proxy")
        if len(self.mean_anchor_cols) > 2 or any(
                j < 0 or j >= p for j in self.mean_anchor_cols):
            raise ValueError("invalid mean anchors")
        best = int(np.argmin(self.proxy_scores))
        if self.incumbent_idx is not None and self.incumbent_idx != best:
            raise ValueError("incumbent must be first proxy minimizer")
        object.__setattr__(self, "incumbent_idx", best)


@dataclass
class EvalBatchResult:
    scalar_losses: np.ndarray
    weighted_ru_data: WeightedData | None
    aux_metrics: dict
    calls_charged: int
    wall_seconds: float

    def __post_init__(self):
        self.scalar_losses = np.asarray(self.scalar_losses, dtype=np.float64)
        if self.scalar_losses.ndim != 2 or self.calls_charged != self.scalar_losses.size:
            raise ValueError("one call required per policy-scenario pair")
        n, r = self.scalar_losses.shape
        if self.weighted_ru_data is not None and (
                len(self.weighted_ru_data) != n or
                any(len(row) != r for row in self.weighted_ru_data)):
            raise ValueError("weighted data must be indexed [policy][scenario]")


@runtime_checkable
class TrackEvaluator(Protocol):
    """Deadline uses perf_counter_ns. Errors carry completed_calls and wall_seconds."""

    def eval_batch(self, context: OperationalContext, policy_indices: Sequence[int],
                   scenario_keys: Sequence[int], *,
                   mode: str = "scalar_or_weighted",
                   deadline_ns: int | None = None) -> EvalBatchResult:
        ...
