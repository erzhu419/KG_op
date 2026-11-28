"""L1 Stalagmite: Equivariant item+global parametric conditional law + low-rank residual subspace.

Implements v1.2.1 contracts (P0-4, P0-7):
- Permutation-equivariant per-item + global predictor for binary logits and continuous means
  when item_features align with decision coordinates, with invariant global fallback otherwise.
- Common-latent low-rank residual subspace with rank explicitly capped by
  min(max_rank, n_train - 1, latent_dim).
- Strict SamplingSemantics reporting (BASE_GENERATOR vs EXACT_CONDITIONAL_REJECTION vs
  PROJECTED_PUSHFORWARD vs REPAIRED_PUSHFORWARD).
- Damped online target update reporting effective_n, variance_ratio, and collapse_warning.
"""

from __future__ import annotations
from dataclasses import replace

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.core.interfaces import (
    CostBreakdown,
    CutDomain,
    CutGeometry,
    RepairResult,
    SampleResult,
    SamplingSemantics,
    StalagmiteModel,
    StructuredContext,
)


def extract_invariant_context_features(context: StructuredContext) -> np.ndarray:
    """Compute generation-time permutation-invariant context summary phi_inv(C).

    Uses only pre-decision context fields (global_features and symmetric statistics of
    item_features), strictly respecting Red Line 2 (never using post-policy summary psi_C(x)).
    """
    parts: List[np.ndarray] = []
    gf = np.asarray(context.global_features, dtype=np.float64).ravel()
    if gf.size > 0:
        parts.append(gf)

    itf = np.asarray(context.item_features, dtype=np.float64)
    if itf.ndim == 2 and itf.shape[0] > 0 and itf.shape[1] > 0:
        parts.extend(
            [
                np.mean(itf, axis=0),
                np.std(itf, axis=0),
                np.min(itf, axis=0),
                np.max(itf, axis=0),
                np.quantile(itf, 0.25, axis=0),
                np.quantile(itf, 0.75, axis=0),
            ]
        )
    elif itf.size > 0:
        parts.append(itf.ravel())

    parts.append(
        np.array(
            [float(context.d_bin), float(context.d_cont), float(context.dim)],
            dtype=np.float64,
        )
    )
    return np.concatenate(parts, axis=0)


def has_tied_item_features(item_features: np.ndarray, decimals: int = 12) -> bool:
    """Return True if any two item feature rows are identical after rounding to `decimals`."""
    itf = np.asarray(item_features, dtype=np.float64)
    if itf.ndim != 2 or itf.shape[0] <= 1:
        return False
    rounded = np.round(itf, decimals=decimals)
    unique_rows = np.unique(rounded, axis=0)
    return int(unique_rows.shape[0]) < int(rounded.shape[0])


def canonical_item_permutation(
    item_features: np.ndarray, *, strict_unique: bool = False, decimals: int = 12
) -> np.ndarray:
    """Return permutation sigma sorting item rows lexicographically in ascending order.

    Strictly permutation-invariant when item feature rows are distinct at `decimals`
    precision. If rows tie, ties break by original index order; pass `strict_unique=True`
    to explicitly reject tied inputs instead of silently breaking permutation invariance.
    """
    itf = np.asarray(item_features, dtype=np.float64)
    if itf.ndim != 2 or itf.shape[0] <= 1:
        return np.arange(itf.shape[0] if itf.ndim == 2 else 0, dtype=np.int64)
    if strict_unique and has_tied_item_features(itf, decimals=decimals):
        raise ValueError(
            "Tied or rounded-equal item_features rows detected: canonical sort permutation "
            "is order-dependent on tied items."
        )
    rounded = np.round(itf, decimals=decimals)
    keys = [rounded[:, col] for col in range(rounded.shape[1] - 1, -1, -1)]
    return np.lexsort(keys).astype(np.int64)


def apply_sampling_mode(
    raw_draw_fn: Callable[[int, np.random.Generator], np.ndarray],
    context: StructuredContext,
    n: int,
    rng: np.random.Generator,
    cut_domain: Optional[CutDomain],
    mode: str,
    repair_fn: Optional[Callable[[StructuredContext, np.ndarray, float], RepairResult]],
    max_rejection_factor: int = 64,
    repair_budget: float = 1.0,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> SampleResult:
    """Shared honest post-processing & SamplingSemantics router (v1.2.1 P0-4)."""
    t0 = time.perf_counter()
    norm_mode = mode.strip().lower()
    meta: Dict[str, Any] = dict(extra_metadata or {})

    if n <= 0:
        raise ValueError(f"Sample count n must be >= 1, got {n}")

    # 1. Pure base generator Q(x | C): NEVER claim conditioning on R(C).
    if norm_mode in ("base", "base_generator") and repair_fn is None:
        samples = raw_draw_fn(n, rng)
        wall = time.perf_counter() - t0
        meta["generation_sec"] = wall
        return SampleResult(
            samples=samples,
            sampling_semantics=SamplingSemantics.BASE_GENERATOR,
            wall_sec=wall,
            accepted_ratio=None,
            metadata=meta,
        )

    # 2. Exact rejection sampling against cut_domain: Q(x | C, x in R(C)).
    if norm_mode in ("rejection", "exact_rejection", "exact_conditional_rejection"):
        if cut_domain is None:
            samples = raw_draw_fn(n, rng)
            wall = time.perf_counter() - t0
            meta["generation_sec"] = wall
            return SampleResult(
                samples=samples,
                sampling_semantics=SamplingSemantics.BASE_GENERATOR,
                wall_sec=wall,
                accepted_ratio=1.0,
                metadata=meta,
            )

        if getattr(cut_domain, "geometry", None) == CutGeometry.FULL_DOMAIN:
            samples = raw_draw_fn(n, rng)
            if all(cut_domain.contains(row) for row in samples):
                wall = time.perf_counter() - t0
                meta["generation_sec"] = wall
                meta["total_proposals"] = n
                return SampleResult(
                    samples=samples,
                    sampling_semantics=SamplingSemantics.EXACT_CONDITIONAL_REJECTION,
                    wall_sec=wall,
                    accepted_ratio=1.0,
                    metadata=meta,
                )

        accepted: List[np.ndarray] = []
        examined_until_n = 0
        total_batch_accepted = 0
        total_batch_drawn = 0
        max_draws = max(n, n * max_rejection_factor)
        batch_size = max(n, min(64, max_draws))
        while len(accepted) < n and total_batch_drawn < max_draws:
            k_draw = min(batch_size, max_draws - total_batch_drawn)
            cand_batch = raw_draw_fn(k_draw, rng)
            total_batch_drawn += k_draw
            for row in cand_batch:
                if len(accepted) < n:
                    examined_until_n += 1
                if cut_domain.contains(row):
                    total_batch_accepted += 1
                    if len(accepted) < n:
                        accepted.append(row.copy())

        accepted_ratio = float(total_batch_accepted) / float(max(total_batch_drawn, 1))
        haldane_rho = (
            float(len(accepted) - 1) / float(examined_until_n - 1)
            if (len(accepted) >= n and n >= 2 and examined_until_n >= 2)
            else None
        )
        meta["requested_n"] = int(n)
        meta["examined_until_n"] = int(examined_until_n)
        meta["total_batch_accepted"] = int(total_batch_accepted)
        meta["total_batch_drawn"] = int(total_batch_drawn)
        meta["haldane_rho_hat"] = haldane_rho
        meta["haldane_condition"] = "conditional_on_non_truncated_completion"
        meta["empirical_run_acceptance_ratio"] = accepted_ratio
        meta["accepted_count"] = int(len(accepted))

        if len(accepted) == n:
            samples = np.stack(accepted, axis=0)
            wall = time.perf_counter() - t0
            meta["generation_sec"] = wall
            meta["effective_cost_per_returned_sample"] = wall / max(1, len(accepted))
            meta["rejection_exhausted"] = False
            return SampleResult(
                samples=samples,
                sampling_semantics=SamplingSemantics.EXACT_CONDITIONAL_REJECTION,
                wall_sec=wall,
                accepted_ratio=accepted_ratio,
                metadata=meta,
            )

        # Honest fallback when rejection budget is exhausted: never mislabel fallback draws!
        need = n - len(accepted)
        fallback_raw = raw_draw_fn(need, rng)
        proj_sec = 0.0
        rep_sec = 0.0
        fallback_rows: List[np.ndarray] = []
        used_repair = False
        fallback_proj_receipts: List[Dict[str, Any]] = []
        for row in fallback_raw:
            p_res = cut_domain.project_continuous(row)
            proj_sec += p_res.wall_sec
            cur = p_res.x_proj
            if context.d_bin > 0 or not cut_domain.contains(cur):
                r_res = cut_domain.repair_discrete(cur, budget=repair_budget)
                rep_sec += r_res.wall_sec
                cur = r_res.solution
                used_repair = True
            if repair_fn is not None:
                r2 = repair_fn(context, cur, repair_budget)
                rep_sec += r2.wall_sec
                cur = r2.solution
                used_repair = True
            in_dom = bool(cut_domain.contains(cur))
            fallback_proj_receipts.append(
                {
                    "status": p_res.status,
                    "residual": float(p_res.residual),
                    "iterations": int(p_res.iterations),
                    "in_domain": in_dom,
                }
            )
            fallback_rows.append(cur)

        all_rows = accepted + fallback_rows
        samples = np.stack(all_rows, axis=0)
        wall = time.perf_counter() - t0
        meta["rejection_exhausted"] = True
        meta["projection_sec"] = proj_sec
        meta["repair_sec"] = rep_sec
        meta["projection_receipts"] = fallback_proj_receipts
        meta["n_failed_projections"] = sum(
            1
            for r in fallback_proj_receipts
            if r["status"] in ("failed", "max_iter") or not r["in_domain"]
        )
        meta["all_in_domain"] = all(r["in_domain"] for r in fallback_proj_receipts)
        meta["effective_cost_per_returned_sample"] = wall / max(1, int(samples.shape[0]))
        semantics = (
            SamplingSemantics.REPAIRED_PUSHFORWARD
            if used_repair
            else SamplingSemantics.PROJECTED_PUSHFORWARD
        )
        return SampleResult(
            samples=samples,
            sampling_semantics=semantics,
            wall_sec=wall,
            accepted_ratio=accepted_ratio,
            metadata=meta,
        )

    # 3. Continuous projection pushforward (Pi_R)_# Q.
    if norm_mode in ("project", "projected", "projected_pushforward") and repair_fn is None:
        raw_samples = raw_draw_fn(n, rng)
        if cut_domain is None:
            wall = time.perf_counter() - t0
            return SampleResult(
                samples=raw_samples,
                sampling_semantics=SamplingSemantics.BASE_GENERATOR,
                wall_sec=wall,
                accepted_ratio=None,
                metadata=meta,
            )
        proj_rows: List[np.ndarray] = []
        proj_sec = 0.0
        max_res = 0.0
        projection_receipts: List[Dict[str, Any]] = []
        for row in raw_samples:
            p_res = cut_domain.project_continuous(row)
            proj_sec += p_res.wall_sec
            max_res = max(max_res, float(p_res.residual))
            in_domain = bool(cut_domain.contains(p_res.x_proj))
            projection_receipts.append(
                {
                    "status": p_res.status,
                    "residual": float(p_res.residual),
                    "iterations": int(p_res.iterations),
                    "in_domain": in_domain,
                }
            )
            proj_rows.append(p_res.x_proj)
        wall = time.perf_counter() - t0
        meta["projection_sec"] = proj_sec
        meta["max_projection_residual"] = max_res
        meta["projection_receipts"] = projection_receipts
        meta["n_failed_projections"] = sum(
            1
            for r in projection_receipts
            if r["status"] in ("failed", "max_iter") or not r["in_domain"]
        )
        meta["all_in_domain"] = all(r["in_domain"] for r in projection_receipts)
        return SampleResult(
            samples=np.stack(proj_rows, axis=0),
            sampling_semantics=SamplingSemantics.PROJECTED_PUSHFORWARD,
            wall_sec=wall,
            accepted_ratio=None,
            metadata=meta,
        )

    # 4. Repaired pushforward (discrete cut repair and/or problem feasibility repair).
    if norm_mode in ("repair", "repaired", "repaired_pushforward") or repair_fn is not None:
        raw_samples = raw_draw_fn(n, rng)
        rep_rows: List[np.ndarray] = []
        proj_sec = 0.0
        rep_sec = 0.0
        distances: List[float] = []
        obj_bounds: List[float] = []
        projection_receipts: List[Dict[str, Any]] = []
        for row in raw_samples:
            cur = row
            p_res = None
            if cut_domain is not None:
                p_res = cut_domain.project_continuous(cur)
                proj_sec += p_res.wall_sec
                cur = p_res.x_proj
                if context.d_bin > 0:
                    d_res = cut_domain.repair_discrete(cur, budget=repair_budget)
                    rep_sec += d_res.wall_sec
                    cur = d_res.solution
            if repair_fn is not None:
                f_res = repair_fn(context, cur, repair_budget)
                rep_sec += f_res.wall_sec
                cur = f_res.solution
                distances.append(float(f_res.distance_moved))
                if f_res.objective_delta_bound is not None:
                    obj_bounds.append(float(f_res.objective_delta_bound))
            if cut_domain is not None and p_res is not None:
                in_dom = bool(cut_domain.contains(cur))
                projection_receipts.append(
                    {
                        "status": p_res.status,
                        "residual": float(p_res.residual),
                        "iterations": int(p_res.iterations),
                        "in_domain": in_dom,
                    }
                )
            rep_rows.append(cur)
        wall = time.perf_counter() - t0
        meta["projection_sec"] = proj_sec
        meta["repair_sec"] = rep_sec
        if cut_domain is not None:
            meta["projection_receipts"] = projection_receipts
            meta["n_failed_projections"] = sum(
                1
                for r in projection_receipts
                if r["status"] in ("failed", "max_iter") or not r["in_domain"]
            )
            meta["all_in_domain"] = all(r["in_domain"] for r in projection_receipts)
        if distances:
            meta["mean_repair_distance_moved"] = float(np.mean(distances))
        if obj_bounds:
            meta["mean_repair_objective_delta_bound"] = float(np.mean(obj_bounds))
        return SampleResult(
            samples=np.stack(rep_rows, axis=0),
            sampling_semantics=SamplingSemantics.REPAIRED_PUSHFORWARD,
            wall_sec=wall,
            accepted_ratio=None,
            metadata=meta,
        )

    raise ValueError(
        f"Unsupported sampling mode {mode!r}; expected 'base', 'rejection', 'project', or 'repair'."
    )


@dataclass
class _OnlineTargetAdapter:
    mean_z: np.ndarray
    scale_multiplier: float
    effective_n: float
    variance_ratio: float
    collapse_warning: float


class L1ParametricLaw(StalagmiteModel):
    """Equivariant item+global parametric conditional law + low-rank residual subspace."""

    name: str = "L1_ParametricLaw"

    def __init__(
        self,
        max_rank: int = 8,
        ridge_alpha: float = 1.0,
        min_std: float = 0.03,
        online_shrinkage: float = 0.5,
        temperature: float = 1.0,
        max_rejection_factor: int = 64,
    ) -> None:
        if max_rank < 0:
            raise ValueError(f"max_rank must be >= 0, got {max_rank}")
        self.max_rank = int(max_rank)
        self.ridge_alpha = float(ridge_alpha)
        self.min_std = float(min_std)
        self.online_shrinkage = float(online_shrinkage)
        self.temperature = float(temperature)
        self.max_rejection_factor = int(max_rejection_factor)

        self._fitted: bool = False
        self._use_custom_codec: bool = False
        self._encode_fn: Optional[Callable[[StructuredContext, np.ndarray], np.ndarray]] = None
        self._decode_fn: Optional[
            Callable[[StructuredContext, np.ndarray, np.random.Generator], np.ndarray]
        ] = None
        self._stats_to_native_fn: Optional[Callable] = None
        self._equivariant_item_mode: bool = False
        self.effective_rank: int = 0
        self.latent_dim: int = 0

        # Standardization for global invariant context features
        self._phi_mean: Optional[np.ndarray] = None
        self._phi_std: Optional[np.ndarray] = None

        # Equivariant item-level regression weights
        self._item_x_mean: Optional[np.ndarray] = None
        self._item_x_std: Optional[np.ndarray] = None
        self._w_item_bin: Optional[np.ndarray] = None
        self._w_item_cont: Optional[np.ndarray] = None

        # Global regression weights (for custom codec or non-item-aligned spaces)
        self._w_global: Optional[np.ndarray] = None

        # Low-rank residual factor F (shape: (latent_dim, effective_rank)) and diagonal floor
        self._residual_factors: Optional[np.ndarray] = None
        self._residual_diag_std: Optional[np.ndarray] = None
        self._prior_mean_var: float = 1.0

        # Instance-scoped online target state (prevents cross-instance leakage)
        self._online_adapters: Dict[str, _OnlineTargetAdapter] = {}

    @staticmethod
    def _is_item_aligned(context: StructuredContext) -> bool:
        itf = np.asarray(context.item_features)
        if itf.ndim != 2 or itf.shape[0] == 0:
            return False
        m = itf.shape[0]
        return (context.d_bin in (0, m)) and (context.d_cont in (0, m)) and (context.dim > 0)

    @staticmethod
    def _build_item_design(context: StructuredContext) -> np.ndarray:
        """Build per-item equivariant feature matrix Xi(C) of shape (m, p_eq)."""
        itf = np.asarray(context.item_features, dtype=np.float64)
        m = itf.shape[0]
        mean_itf = np.broadcast_to(np.mean(itf, axis=0, keepdims=True), itf.shape)
        std_itf = np.broadcast_to(np.std(itf, axis=0, keepdims=True), itf.shape)
        gf = np.asarray(context.global_features, dtype=np.float64).ravel()
        cols = [np.ones((m, 1), dtype=np.float64), itf, mean_itf, std_itf]
        if gf.size > 0:
            cols.append(np.broadcast_to(gf.reshape(1, -1), (m, gf.size)))
        return np.concatenate(cols, axis=1)

    @staticmethod
    def _native_to_latent(
        context: StructuredContext, x: np.ndarray, canonicalize_items: bool
    ) -> np.ndarray:
        """Map x in X(C) to unconstrained/normalized latent coordinates z.

        Binary coords map via smoothed log-odds in [-3, 3]; continuous coords normalize to [0, 1].
        When canonicalize_items=True, items are ordered by canonical_item_permutation(C).
        """
        arr = np.asarray(x, dtype=np.float64).ravel()
        lb, ub = context.bounds
        lb = np.asarray(lb, dtype=np.float64).ravel()
        ub = np.asarray(ub, dtype=np.float64).ravel()
        span = np.maximum(ub - lb, 1e-12)

        if canonicalize_items:
            perm = canonical_item_permutation(context.item_features)
            parts: List[np.ndarray] = []
            if context.d_bin > 0:
                b_vals = np.clip(arr[context.bin_indices][perm], 0.0, 1.0)
                b_smooth = 0.90 * b_vals + 0.05
                parts.append(np.log(b_smooth / (1.0 - b_smooth)))
            if context.d_cont > 0:
                c_idx = context.cont_indices
                c_norm = np.clip((arr[c_idx] - lb[c_idx]) / span[c_idx], 0.0, 1.0)[perm]
                parts.append(c_norm)
            return np.concatenate(parts, axis=0)

        z = np.empty(context.dim, dtype=np.float64)
        if context.d_bin > 0:
            b_idx = context.bin_indices
            b_smooth = 0.90 * np.clip(arr[b_idx], 0.0, 1.0) + 0.05
            z[b_idx] = np.log(b_smooth / (1.0 - b_smooth))
        if context.d_cont > 0:
            c_idx = context.cont_indices
            z[c_idx] = np.clip((arr[c_idx] - lb[c_idx]) / span[c_idx], 0.0, 1.0)
        return z

    @staticmethod
    def _latent_to_native(
        context: StructuredContext,
        z: np.ndarray,
        rng: np.random.Generator,
        canonicalize_items: bool,
        stochastic_binary: bool = True,
    ) -> np.ndarray:
        """Decode latent z back to native decision vector x in X(C)."""
        z_arr = np.asarray(z, dtype=np.float64).ravel()
        lb, ub = context.bounds
        lb = np.asarray(lb, dtype=np.float64).ravel()
        ub = np.asarray(ub, dtype=np.float64).ravel()
        span = np.maximum(ub - lb, 1e-12)
        out = np.empty(context.dim, dtype=np.float64)

        if canonicalize_items:
            perm = canonical_item_permutation(context.item_features)
            inv_perm = np.argsort(perm)
            offset = 0
            if context.d_bin > 0:
                m = context.d_bin
                logits_canon = np.clip(z_arr[offset : offset + m], -20.0, 20.0)
                probs_canon = 1.0 / (1.0 + np.exp(-logits_canon))
                if stochastic_binary:
                    # Draw in canonical order before inv_perm so stochastic sampling is bit-equivariant
                    b_canon = (rng.random(m) < probs_canon).astype(np.float64)
                else:
                    b_canon = (probs_canon >= 0.5).astype(np.float64)
                out[context.bin_indices] = b_canon[inv_perm]
                offset += m
            if context.d_cont > 0:
                m = context.d_cont
                c_canon = np.clip(z_arr[offset : offset + m], 0.0, 1.0)
                c_native = c_canon[inv_perm]
                c_idx = context.cont_indices
                out[c_idx] = lb[c_idx] + c_native * span[c_idx]
            return out

        if context.d_bin > 0:
            b_idx = context.bin_indices
            logits = np.clip(z_arr[b_idx], -20.0, 20.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            if stochastic_binary:
                out[b_idx] = (rng.random(b_idx.size) < probs).astype(np.float64)
            else:
                out[b_idx] = (probs >= 0.5).astype(np.float64)
        if context.d_cont > 0:
            c_idx = context.cont_indices
            c_norm = np.clip(z_arr[c_idx], 0.0, 1.0)
            out[c_idx] = lb[c_idx] + c_norm * span[c_idx]
        return out

    def _fit_ridge(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Fit ridge regression with unpenalized intercept in column 0."""
        p = X.shape[1]
        reg = self.ridge_alpha * np.eye(p, dtype=np.float64)
        reg[0, 0] = 1e-8
        lhs = X.T @ X + reg
        rhs = X.T @ Y
        return np.linalg.solve(lhs, rhs)

    def fit(
        self,
        contexts: List[StructuredContext],
        solutions: List[np.ndarray],
        encode_fn: Optional[Callable[[StructuredContext, np.ndarray], np.ndarray]] = None,
        rng: Optional[np.random.Generator] = None,
        decode_fn: Optional[
            Callable[[StructuredContext, np.ndarray, np.random.Generator], np.ndarray]
        ] = None,
        stats_to_native_fn: Optional[Callable] = None,
    ) -> CostBreakdown:
        t0 = time.perf_counter()
        if len(contexts) != len(solutions) or len(contexts) == 0:
            raise ValueError("contexts and solutions must be non-empty and equal length")

        n_train = len(contexts)
        self._online_adapters.clear()
        self._use_custom_codec = encode_fn is not None
        self._encode_fn = encode_fn
        self._stats_to_native_fn = stats_to_native_fn
        if decode_fn is not None:
            self._decode_fn = decode_fn

        if self._use_custom_codec:
            self._equivariant_item_mode = False
            z_list = [
                np.asarray(encode_fn(c, s), dtype=np.float64).ravel()  # type: ignore[misc]
                for c, s in zip(contexts, solutions)
            ]
        else:
            all_aligned = all(self._is_item_aligned(c) for c in contexts)
            self._equivariant_item_mode = all_aligned
            z_list = [
                self._native_to_latent(c, s, canonicalize_items=all_aligned)
                for c, s in zip(contexts, solutions)
            ]

        # Fit parametric mean predictor
        if self._equivariant_item_mode:
            raw_designs = [self._build_item_design(c) for c in contexts]
            stacked = np.vstack(raw_designs)
            # Standardize non-intercept columns
            feat_cols = stacked[:, 1:]
            self._item_x_mean = np.mean(feat_cols, axis=0)
            self._item_x_std = np.maximum(np.std(feat_cols, axis=0), 1e-6)

            norm_designs = [
                np.concatenate(
                    [d[:, :1], (d[:, 1:] - self._item_x_mean) / self._item_x_std], axis=1
                )
                for d in raw_designs
            ]
            X_all = np.vstack(norm_designs)

            if contexts[0].d_bin > 0:
                y_bin_targets = []
                for c, s in zip(contexts, solutions):
                    b_vals = np.clip(np.asarray(s, dtype=np.float64)[c.bin_indices], 0.0, 1.0)
                    b_smooth = 0.90 * b_vals + 0.05
                    y_bin_targets.append(np.log(b_smooth / (1.0 - b_smooth)))
                Y_bin = np.concatenate(y_bin_targets, axis=0)[:, None]
                self._w_item_bin = self._fit_ridge(X_all, Y_bin).ravel()
            else:
                self._w_item_bin = None

            if contexts[0].d_cont > 0:
                y_cont_targets = []
                for c, s in zip(contexts, solutions):
                    lb, ub = c.bounds
                    c_idx = c.cont_indices
                    span = np.maximum(ub[c_idx] - lb[c_idx], 1e-12)
                    c_norm = np.clip((np.asarray(s, dtype=np.float64)[c_idx] - lb[c_idx]) / span, 0.0, 1.0)
                    y_cont_targets.append(c_norm)
                Y_cont = np.concatenate(y_cont_targets, axis=0)[:, None]
                self._w_item_cont = self._fit_ridge(X_all, Y_cont).ravel()
            else:
                self._w_item_cont = None
        else:
            phis = np.stack([extract_invariant_context_features(c) for c in contexts], axis=0)
            self._phi_mean = np.mean(phis, axis=0)
            self._phi_std = np.maximum(np.std(phis, axis=0), 1e-6)
            X_phi = np.concatenate(
                [np.ones((n_train, 1), dtype=np.float64), (phis - self._phi_mean) / self._phi_std],
                axis=1,
            )
            Z_mat = np.stack(z_list, axis=0)
            self._w_global = self._fit_ridge(X_phi, Z_mat)

        # Fit common-latent low-rank residual subspace when latent dimensions match
        same_latent_dim = len({z.size for z in z_list}) == 1
        if same_latent_dim:
            Z_mat = np.stack(z_list, axis=0)
            self.latent_dim = int(Z_mat.shape[1])
            pred_means = np.stack([self._predict_latent_mean(c) for c in contexts], axis=0)
            residuals = Z_mat - pred_means

            # Explicit rank cap required by v1.2.1 spec: min(max_rank, n_train - 1, latent_dim)
            capped_rank = min(self.max_rank, max(0, n_train - 1), self.latent_dim)
            self.effective_rank = int(capped_rank)

            if capped_rank > 0:
                denom = np.sqrt(float(max(n_train - 1, 1)))
                _, s_vals, vt = np.linalg.svd(residuals / denom, full_matrices=False)
                top_s = s_vals[:capped_rank]
                top_vt = vt[:capped_rank, :]
                self._residual_factors = top_vt.T * top_s[None, :]  # (latent_dim, capped_rank)
                approx_cov_diag = np.sum(self._residual_factors ** 2, axis=1)
                emp_var = np.var(residuals, axis=0, ddof=1 if n_train > 1 else 0)
                rem_var = np.maximum(emp_var - approx_cov_diag, self.min_std ** 2)
                self._residual_diag_std = np.sqrt(rem_var)
            else:
                self._residual_factors = np.zeros((self.latent_dim, 0), dtype=np.float64)
                emp_std = np.std(residuals, axis=0) if n_train > 1 else np.full(self.latent_dim, 0.15)
                self._residual_diag_std = np.maximum(emp_std, self.min_std)
        else:
            self.latent_dim = int(z_list[0].size)
            self.effective_rank = 0
            self._residual_factors = np.zeros((0, 0), dtype=np.float64)
            all_res = np.concatenate(
                [z - self._predict_latent_mean(c) for c, z in zip(contexts, z_list)], axis=0
            )
            scalar_std = float(max(np.std(all_res), self.min_std))
            self._residual_diag_std = np.array([scalar_std], dtype=np.float64)

        if self._residual_factors is not None and self._residual_factors.size > 0:
            total_var = np.sum(self._residual_factors ** 2, axis=1) + (self._residual_diag_std ** 2)
        else:
            total_var = self._residual_diag_std ** 2  # type: ignore[operator]
        self._prior_mean_var = float(max(np.mean(total_var), 1e-12))

        self._fitted = True
        fit_sec = time.perf_counter() - t0
        return CostBreakdown(wall_sec=fit_sec, offline_fit_sec=fit_sec)

    def _predict_latent_mean(self, context: StructuredContext) -> np.ndarray:
        """Predict conditional mean in the canonical/common latent space."""
        if self._equivariant_item_mode and self._is_item_aligned(context):
            raw_d = self._build_item_design(context)
            norm_d = np.concatenate(
                [raw_d[:, :1], (raw_d[:, 1:] - self._item_x_mean) / self._item_x_std],  # type: ignore[operator]
                axis=1,
            )
            perm = canonical_item_permutation(context.item_features)
            parts: List[np.ndarray] = []
            if context.d_bin > 0 and self._w_item_bin is not None:
                logits_native = norm_d @ self._w_item_bin
                parts.append(logits_native[perm])
            if context.d_cont > 0 and self._w_item_cont is not None:
                cont_native = np.clip(norm_d @ self._w_item_cont, 0.0, 1.0)
                parts.append(cont_native[perm])
            return np.concatenate(parts, axis=0)

        assert self._w_global is not None and self._phi_mean is not None and self._phi_std is not None
        phi = extract_invariant_context_features(context)
        x_phi = np.concatenate(
            [np.ones(1, dtype=np.float64), (phi - self._phi_mean) / self._phi_std], axis=0
        )
        return x_phi @ self._w_global

    def predict_marginal_stats(self, context: StructuredContext, stats_to_native_fn: Optional[Callable] = None) -> Dict[str, np.ndarray]:
        """Return equivariant native-space binary probabilities and continuous means/stds."""
        if not self._fitted:
            raise RuntimeError("L1ParametricLaw must be fitted before predict_marginal_stats()")

        mean_z = self._predict_latent_mean(context)
        adapter = self._online_adapters.get(context.instance_id)
        scale_mult = 1.0
        if adapter is not None and adapter.mean_z.size == mean_z.size:
            mean_z = adapter.mean_z
            scale_mult = adapter.scale_multiplier

        if self._residual_factors is not None and self._residual_factors.shape[0] == mean_z.size:
            var_z = np.sum(self._residual_factors ** 2, axis=1) + (self._residual_diag_std ** 2)  # type: ignore[operator]
            std_z = np.sqrt(np.maximum(var_z, self.min_std ** 2)) * scale_mult
        else:
            scalar_std = float(self._residual_diag_std[0]) * scale_mult  # type: ignore[index]
            std_z = np.full(mean_z.size, scalar_std, dtype=np.float64)

        if self._use_custom_codec:
            codec = stats_to_native_fn or self._stats_to_native_fn
            if codec is None:
                raise ValueError("custom encode_fn requires stats_to_native_fn")
            return codec(context, mean_z, std_z)

        lb, ub = context.bounds
        span = np.maximum(ub - lb, 1e-12)

        if self._equivariant_item_mode and self._is_item_aligned(context):
            perm = canonical_item_permutation(context.item_features)
            inv_perm = np.argsort(perm)
            offset = 0
            bin_prob = np.zeros(context.d_bin, dtype=np.float64)
            cont_mean = np.zeros(context.d_cont, dtype=np.float64)
            cont_std = np.zeros(context.d_cont, dtype=np.float64)
            if context.d_bin > 0:
                m = context.d_bin
                logits = np.clip(mean_z[offset : offset + m], -20.0, 20.0)[inv_perm]
                bin_prob = 1.0 / (1.0 + np.exp(-logits))
                offset += m
            if context.d_cont > 0:
                m = context.d_cont
                c_idx = context.cont_indices
                c_norm = np.clip(mean_z[offset : offset + m], 0.0, 1.0)[inv_perm]
                c_std_norm = std_z[offset : offset + m][inv_perm]
                cont_mean = lb[c_idx] + c_norm * span[c_idx]
                cont_std = np.maximum(c_std_norm * span[c_idx], self.min_std * span[c_idx])
            return {"bin_prob": bin_prob, "cont_mean": cont_mean, "cont_std": cont_std}

        bin_prob = np.zeros(context.d_bin, dtype=np.float64)
        cont_mean = np.zeros(context.d_cont, dtype=np.float64)
        cont_std = np.zeros(context.d_cont, dtype=np.float64)
        if context.d_bin > 0 and mean_z.size == context.dim:
            b_idx = context.bin_indices
            bin_prob = 1.0 / (1.0 + np.exp(-np.clip(mean_z[b_idx], -20.0, 20.0)))
        if context.d_cont > 0 and mean_z.size == context.dim:
            c_idx = context.cont_indices
            cont_mean = lb[c_idx] + np.clip(mean_z[c_idx], 0.0, 1.0) * span[c_idx]
            cont_std = np.maximum(std_z[c_idx] * span[c_idx], self.min_std * span[c_idx])
        return {"bin_prob": bin_prob, "cont_mean": cont_mean, "cont_std": cont_std}

    def sample(
        self,
        context: StructuredContext,
        n: int,
        rng: np.random.Generator,
        cut_domain: Optional[CutDomain] = None,
        mode: str = "base",
        decode_fn: Optional[
            Callable[[StructuredContext, np.ndarray, np.random.Generator], np.ndarray]
        ] = None,
        repair_fn: Optional[Callable[[StructuredContext, np.ndarray, float], RepairResult]] = None,
    ) -> SampleResult:
        sample_start = time.perf_counter()
        if not self._fitted:
            raise RuntimeError("L1ParametricLaw must be fitted before sample()")
        eff_decode_fn = decode_fn if decode_fn is not None else self._decode_fn
        if self._use_custom_codec and eff_decode_fn is None:
            raise ValueError("decode_fn must be provided when L1ParametricLaw was fitted with encode_fn")

        mean_z = self._predict_latent_mean(context)
        adapter = self._online_adapters.get(context.instance_id)
        scale_mult = 1.0
        if adapter is not None and adapter.mean_z.size == mean_z.size:
            mean_z = adapter.mean_z
            scale_mult = adapter.scale_multiplier

        d_z = mean_z.size
        has_matched_factors = (
            self._residual_factors is not None and self._residual_factors.shape[0] == d_z
        )

        def _raw_draw(k: int, local_rng: np.random.Generator) -> np.ndarray:
            if has_matched_factors:
                r = self._residual_factors.shape[1]  # type: ignore[union-attr]
                eps_low = local_rng.standard_normal((k, r)) if r > 0 else np.zeros((k, 0))
                low_part = eps_low @ self._residual_factors.T if r > 0 else 0.0  # type: ignore[union-attr]
                diag_part = local_rng.standard_normal((k, d_z)) * self._residual_diag_std[None, :]  # type: ignore[index]
                z_draws = mean_z[None, :] + scale_mult * (low_part + diag_part)
            else:
                s_std = float(self._residual_diag_std[0]) * scale_mult  # type: ignore[index]
                z_draws = mean_z[None, :] + local_rng.standard_normal((k, d_z)) * s_std

            if eff_decode_fn is not None:
                return np.stack([eff_decode_fn(context, row, local_rng) for row in z_draws], axis=0)
            return np.stack(
                [
                    self._latent_to_native(
                        context,
                        row,
                        local_rng,
                        canonicalize_items=self._equivariant_item_mode
                        and self._is_item_aligned(context),
                        stochastic_binary=True,
                    )
                    for row in z_draws
                ],
                axis=0,
            )

        result = apply_sampling_mode(
            raw_draw_fn=_raw_draw,
            context=context,
            n=n,
            rng=rng,
            cut_domain=cut_domain,
            mode=mode,
            repair_fn=repair_fn,
            max_rejection_factor=self.max_rejection_factor,
            extra_metadata={
                "model": self.name,
                "effective_rank": self.effective_rank,
                "equivariant_item_mode": self._equivariant_item_mode,
            },
        )
        total_wall = time.perf_counter() - sample_start
        synced_meta = dict(result.metadata)
        n_ret = int(result.samples.shape[0])
        synced_meta["effective_cost_per_returned_sample"] = (
            total_wall / float(n_ret) if n_ret > 0 else float(np.inf)
        )
        return replace(result, wall_sec=total_wall, metadata=synced_meta)

    def update_online(
        self,
        context: StructuredContext,
        verified_solutions: List[np.ndarray],
        objectives: List[float],
        encode_fn: Optional[Callable[[StructuredContext, np.ndarray], np.ndarray]] = None,
    ) -> Dict[str, float]:
        if not self._fitted:
            raise RuntimeError("L1ParametricLaw must be fitted before update_online()")
        if len(verified_solutions) != len(objectives):
            raise ValueError("verified_solutions and objectives must have the same length")
        if len(verified_solutions) == 0:
            return {"effective_n": 0.0, "variance_ratio": 1.0, "collapse_warning": 0.0}

        prior_mean = self._predict_latent_mean(context)
        eff_encode_fn = encode_fn if encode_fn is not None else self._encode_fn
        if eff_encode_fn is not None:
            z_obs = np.stack(
                [np.asarray(eff_encode_fn(context, x), dtype=np.float64).ravel() for x in verified_solutions],
                axis=0,
            )
        else:
            z_obs = np.stack(
                [
                    self._native_to_latent(
                        context,
                        x,
                        canonicalize_items=self._equivariant_item_mode
                        and self._is_item_aligned(context),
                    )
                    for x in verified_solutions
                ],
                axis=0,
            )

        obj_arr = np.asarray(objectives, dtype=np.float64)
        finite_mask = np.isfinite(obj_arr)
        if not np.any(finite_mask):
            return {"effective_n": 0.0, "variance_ratio": 1.0, "collapse_warning": 1.0}

        z_obs = z_obs[finite_mask]
        obj_arr = obj_arr[finite_mask]
        shifted = obj_arr - np.min(obj_arr)
        scale = max(float(np.std(obj_arr)), 1e-6) * max(self.temperature, 1e-6)
        log_w = -shifted / scale
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w /= np.sum(w)

        effective_n = float(1.0 / max(np.sum(w ** 2), 1e-12))
        target_mean = np.sum(w[:, None] * z_obs, axis=0)
        target_var = np.sum(w[:, None] * ((z_obs - target_mean[None, :]) ** 2), axis=0)

        # Damped shrinkage weight
        lam = float(self.online_shrinkage * (effective_n / (effective_n + 4.0)))
        post_mean = (1.0 - lam) * prior_mean + lam * target_mean

        raw_var_ratio = float(np.mean(target_var) / max(self._prior_mean_var, 1e-12))
        blended_var_ratio = (1.0 - lam) * 1.0 + lam * max(raw_var_ratio, 0.0)

        collapse_flag = (
            1.0
            if (len(obj_arr) >= 2 and effective_n < 1.5) or blended_var_ratio < 0.08
            else 0.0
        )
        clamped_var_ratio = max(blended_var_ratio, 0.10 if collapse_flag > 0.5 else 0.04)
        scale_mult = float(np.sqrt(clamped_var_ratio))

        self._online_adapters[context.instance_id] = _OnlineTargetAdapter(
            mean_z=post_mean,
            scale_multiplier=scale_mult,
            effective_n=effective_n,
            variance_ratio=clamped_var_ratio,
            collapse_warning=collapse_flag,
        )
        return {
            "effective_n": effective_n,
            "variance_ratio": float(clamped_var_ratio),
            "collapse_warning": collapse_flag,
        }

    def reset_online(self, instance_id: Optional[str] = None) -> None:
        if instance_id is None:
            self._online_adapters.clear()
        else:
            self._online_adapters.pop(instance_id, None)
