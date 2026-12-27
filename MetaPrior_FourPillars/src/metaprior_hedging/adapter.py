"""Scalar-path interface for the shared race.

Scenario IDs may be plain scalar keys (using the evaluator's replay), explicit
(replay, scenario) pairs, or (ISO origin, replay, scenario) triples. Namespaces
for selection, independent truth panels, etc. belong in the scenario key.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from time import perf_counter, perf_counter_ns, process_time

import numpy as np

from . import data_custodian as data
from .menu_and_features import build_menu, fit_reference
from .simulator import simulate_batch


@dataclass(frozen=True)
class OperationalContext:
    origin_id: str
    split: str
    menu_size: int
    features: np.ndarray
    feature_names: tuple[str, ...]
    proxy_scores: np.ndarray
    incumbent_idx: int
    mean_anchor_cols: tuple[int, ...]
    policy_metadata: dict


@dataclass(frozen=True)
class EvalBatchResult:
    scalar_losses: np.ndarray
    weighted_ru_data: None
    aux_metrics: dict
    calls_charged: int
    wall_seconds: float


def frozen_reference(panel, baskets):
    keep = (panel.dates >= np.datetime64("1990-01-01")) & (
        panel.dates < np.datetime64("1998-01-01")
    )
    return fit_reference(panel.rows[keep], baskets)


def book_outcomes(paths):
    """Buy-and-hold daily returns, maximum drawdowns and terminal losses."""
    values = np.cumprod(1.0 + paths[:, :, :49], axis=1).mean(axis=2)
    level = np.column_stack([np.ones(len(paths)), values])
    daily = np.diff(level, axis=1) / level[:, :-1]
    dd = 1 - level / np.maximum.accumulate(level, axis=1)
    return daily.ravel(), dd.max(axis=1), 1 - level[:, -1]


def build_context(panel, origin, reference=None):
    """Build features and choose the protected action before any rollout."""
    if origin.split == "confirmation":
        raise PermissionError("Confirmation is sealed")
    data.guard_origin(origin.origin_id)
    if origin.split not in ("source", "dev"):
        raise ValueError("Only source and development menus are defined")
    past = data.history(panel, origin)
    if reference is None:
        reference = frozen_reference(panel, data.frozen_baskets(panel))
    menu = build_menu(past, reference)
    return OperationalContext(
        origin.origin_id, origin.split, len(menu.policies), menu.features,
        menu.feature_names, menu.proxy_scores, menu.incumbent_idx,
        menu.mean_anchor_cols,
        {**menu.metadata, "policies": menu.policies, "static_idx": menu.static_idx,
         "mandatory_indices": (menu.static_idx, menu.static_idx + 1, menu.static_idx + 2)},
    )


def sampled_paths(past, origin_id, replay, scenario_keys, block_mean=10, *,
                  vol_filter=data.VOL_FILTER):
    """One shared row-index stream per scenario, independent of policy order."""
    draws = _scenario_indices(origin_id, replay, scenario_keys, block_mean)
    return data.resample(past, draws, vol_filter=vol_filter)


def _scenario_indices(origin_id, replay, scenario_keys, block_mean, deadline_ns=None):
    data.guard_origin(origin_id)

    def indices(key):
        r = replay
        if isinstance(key, (tuple, list)):
            if len(key) == 3:
                requested, r, key = key
                data.guard_origin(requested)
                if requested != origin_id:
                    raise ValueError("Scenario key belongs to a different origin")
            elif len(key) == 2:
                r, key = key
            else:
                raise ValueError("Expected (replay, scenario) or (origin, replay, scenario)")
        return r, key

    pairs = [indices(key) for key in scenario_keys]
    return data.bootstrap_panel(origin_id, pairs, block_mean, deadline_ns=deadline_ns)


class TrackEvaluator:
    """Keep input history outside the shared context and expose only legal views."""

    track = "hedging"

    def __init__(self, panel, *, replay=0, block_mean=10, vol_filter=data.VOL_FILTER, maint_frac=0.20,
                 cost_multiplier=1.0):
        self._panel = panel
        self.synthetic = panel.metadata.get("synthetic", False)
        self.baskets = data.frozen_baskets(panel)
        self.reference = frozen_reference(panel, self.baskets)
        self.replay = replay
        self.block_mean = block_mean
        self.vol_filter = vol_filter
        self.maint_frac = maint_frac
        self.cost_multiplier = cost_multiplier
        self._origins = {}
        self._filtered = {}

    def context(self, origin):
        start, tick = perf_counter(), process_time()
        context = build_context(self._panel, origin, self.reference)
        # Only deterministic as-of inputs are common setup. Every path index,
        # simulated trajectory and policy score is generated during evaluation.
        self._prepare_window(context)
        context.policy_metadata.update(setup_seconds=perf_counter() - start,
                                       setup_cpu_seconds=process_time() - tick)
        return context

    def stressed(self, name):
        """Change one ledger term, preserving the frozen forecast and scenario keys."""
        variant = copy(self)
        if name == "double_cost":
            variant.cost_multiplier *= 2
        elif name == "maint_25":
            variant.maint_frac = .25
        else:
            raise ValueError(f"Unknown ledger stress {name}")
        return variant

    @staticmethod
    def historical_enumeration():
        """Financial timed G1 entrant, constructed only for selection."""
        from .planning import TimedHistoricalEnumeration
        return TimedHistoricalEnumeration()

    def trailing_vol(self, context):
        # The source cutoff uses the same 60-session buy-and-hold book.
        daily, _, _ = book_outcomes(self.window(context)[None, -60:])
        return float(daily.std(ddof=1))

    def window(self, context):
        """Public inputs for direct controls, under the same five-session embargo."""
        if context.split == "confirmation":
            raise PermissionError("Confirmation is sealed")
        data.guard_origin(context.origin_id)
        if context.split not in ("source", "dev"):
            raise ValueError("Invalid context split")
        if context.split not in self._origins:
            self._origins[context.split] = {
                o.origin_id: o for o in data.origins(self._panel, context.split)
            }
        origin = self._origins[context.split].get(context.origin_id)
        if origin is None:
            raise ValueError("Context does not match the custodian calendar")
        view = data.history(self._panel, origin).copy()
        view.setflags(write=False)
        return view

    def _prepare_window(self, context):
        past = self.window(context)
        rows = data.filter_window(past, vol_filter=self.vol_filter)
        rows.setflags(write=False)
        self._filtered[context.split, context.origin_id, self.vol_filter] = rows
        return rows

    def eval_batch(self, context, policy_indices, scenario_keys, *,
                   mode="scalar_or_weighted", deadline_ns=None) -> EvalBatchResult:
        """Return path losses and per-policy averages over the charged scenarios."""
        start = perf_counter()
        completed = 0
        try:
            if mode != "scalar_or_weighted":
                raise ValueError("Hedging exposes only the scalar loss law")
            if context.split == "confirmation":
                raise PermissionError("Confirmation is sealed")
            data.guard_origin(context.origin_id)
            if deadline_ns is not None and perf_counter_ns() >= deadline_ns:
                raise TimeoutError("hedging batch deadline")
            idx = np.asarray(list(policy_indices))
            keys = list(scenario_keys)
            if (idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx)
                    or np.any(idx >= context.menu_size) or np.any(idx < 0) or not keys):
                raise ValueError("Expected legal policy indices and a nonempty panel")
            past = self._filtered.get((context.split, context.origin_id, self.vol_filter))
            if past is None:
                past = self._prepare_window(context)
            draws = _scenario_indices(context.origin_id, self.replay, keys,
                                      self.block_mean, deadline_ns)
            stats = simulate_batch(
                context.policy_metadata["policies"][idx], past[draws], self.baskets,
                initial_rf=past[-1, -1], maint_frac=self.maint_frac,
                cost_multiplier=self.cost_multiplier, deadline_ns=deadline_ns,
            )
            completed = len(idx) * len(keys)
            loss = stats["loss_bp"]
            metrics = {
                "max_drawdown_bp": stats["max_drawdown_bp"].mean(axis=1),
                "turnover": stats["turnover"].mean(axis=1),
                "mean_pnl_bp": -loss.mean(axis=1),
                "margin_breach_rate": stats["margin_breach"].mean(axis=1),
                "voluntary_stop_rate": stats["voluntary_stop"].mean(axis=1),
                "mandate_shortfall": stats["mandate_shortfall"].mean(axis=1),
            }
            if deadline_ns is not None and perf_counter_ns() >= deadline_ns:
                raise TimeoutError("hedging batch deadline")
            return EvalBatchResult(loss, None, metrics, completed, perf_counter() - start)
        except Exception as exc:
            exc.completed_calls = completed + getattr(exc, "completed_calls", 0)
            exc.wall_seconds = perf_counter() - start
            raise
