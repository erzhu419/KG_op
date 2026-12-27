"""Scalar-path interface for the shared race. No dependency on the race package.

Scenario IDs may be plain scalar keys (using the evaluator's replay), explicit
(replay, scenario) pairs, or (ISO origin, replay, scenario) triples. Namespaces
for selection, independent truth panels, etc. belong in the scenario key.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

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


def build_context(panel, origin, reference=None, *, allow_confirmation=False):
    """Build features and choose the protected action before any rollout."""
    if origin.split == "confirmation":
        raise PermissionError("Confirmation is sealed")
    data.guard_origin(origin.origin_id, allow_confirmation=allow_confirmation)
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
        {**menu.metadata, "policies": menu.policies, "static_idx": menu.static_idx},
    )


def sampled_paths(past, origin_id, replay, scenario_keys, block_mean=10):
    """One shared row-index stream per scenario, independent of policy order."""
    data.guard_origin(origin_id)
    if past.shape != (1260, 55):
        raise ValueError("Expected a 1,260-vector embargoed window")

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
        return data.bootstrap_indices(origin_id, r, key, block_mean=block_mean)

    return past[np.stack([indices(key) for key in scenario_keys])]


class TrackEvaluator:
    """Keep input history outside the shared context and expose only legal views."""

    def __init__(self, panel, *, replay=0, block_mean=10, maint_frac=0.20,
                 cost_multiplier=1.0, allow_confirmation=False):
        if allow_confirmation:
            raise PermissionError("This build cannot unseal confirmation")
        self._panel = panel
        self.baskets = data.frozen_baskets(panel)
        self.reference = frozen_reference(panel, self.baskets)
        self.replay = replay
        self.block_mean = block_mean
        self.maint_frac = maint_frac
        self.cost_multiplier = cost_multiplier
        self._origins = {}

    def context(self, origin):
        return build_context(self._panel, origin, self.reference)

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

    def eval_batch(self, context, policy_indices, scenario_keys) -> EvalBatchResult:
        """Return path losses and per-policy averages over the charged scenarios."""
        start = perf_counter()
        past = self.window(context)
        idx = np.asarray(list(policy_indices))
        keys = list(scenario_keys)
        if (idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx)
                or np.any(idx >= context.menu_size) or np.any(idx < 0) or not keys):
            raise ValueError("Expected legal policy indices and a nonempty panel")
        paths = sampled_paths(past, context.origin_id, self.replay, keys, self.block_mean)
        stats = simulate_batch(
            context.policy_metadata["policies"][idx], paths, self.baskets,
            initial_rf=past[-1, -1], maint_frac=self.maint_frac,
            cost_multiplier=self.cost_multiplier,
        )
        loss = stats["loss_bp"]
        metrics = {
            "max_drawdown_bp": stats["max_drawdown_bp"].mean(axis=1),
            "turnover": stats["turnover"].mean(axis=1),
            "mean_pnl_bp": -loss.mean(axis=1),
            "margin_breach_rate": stats["margin_breach"].mean(axis=1),
            "voluntary_stop_rate": stats["voluntary_stop"].mean(axis=1),
            "mandate_shortfall": stats["mandate_shortfall"].mean(axis=1),
        }
        return EvalBatchResult(loss, None, metrics, len(idx) * len(keys),
                               perf_counter() - start)
