"""Concrete explicit geometric CutDomain implementations (v1.2.1 §2.3 & §3.3).

Implements:
- FullDomainCut (CutGeometry.FULL_DOMAIN, SamplingSemantics.BOX_UNIFORM)
- MixedBoxCutDomain (CutGeometry.MIXED_INTEGER or BOX) with explicit q_b < 0.5 empty
  binary allowed set detection and pre-registered deterministic fallback
- ContinuousPolytopeCutDomain (CutGeometry.CONTINUOUS_POLYTOPE) with Dykstra alternating
  projection and honest SamplingSemantics (PROJECTED_PUSHFORWARD / APPROXIMATE_HIT_AND_RUN)
- UnionOfBoxesCutDomain (CutGeometry.UNION_OF_BOXES) with frozen K-mode union, same-mode
  joint score S(C,x) = min_{m<=K} S_m(C,x), nearest-mode projection, and honest semantics.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.core.interfaces import (
    CutDomain,
    CutGeometry,
    ProjectionResult,
    ProtectedReferenceRule,
    RepairResult,
    SampleResult,
    SamplingSemantics,
    StructuredContext,
)
from .calibration import evaluate_mixed_score, joint_thresholds


def _extract_subvector(
    vec: Optional[np.ndarray], indices: np.ndarray, full_dim: int, name: str
) -> np.ndarray:
    if vec is None:
        raise ValueError(f"{name} is required when coordinate group is non-empty")
    arr = np.asarray(vec, dtype=float)
    if arr.shape == (indices.size,):
        return arr.copy()
    if arr.shape == (full_dim,):
        return arr[indices].copy()
    raise ValueError(
        f"{name} must have shape ({indices.size},) or ({full_dim},), got {arr.shape}"
    )


class FullDomainCut(CutDomain):
    """Unpruned full context domain X(C) (q_hat = +inf fallback or unpruned baseline)."""

    def __init__(
        self,
        context: StructuredContext,
        protected_reference_rule: ProtectedReferenceRule = ProtectedReferenceRule.SET_EPSILON_NEAR_OPT,
        lipschitz_j: Optional[float] = None,
    ) -> None:
        self.context = context
        self.geometry = CutGeometry.FULL_DOMAIN
        self.protected_reference_rule = protected_reference_rule
        self.sampling_semantics = SamplingSemantics.BOX_UNIFORM
        self.lipschitz_j = lipschitz_j

        lb, ub = context.bounds
        self.lb = np.asarray(lb, dtype=float).copy()
        self.ub = np.asarray(ub, dtype=float).copy()
        if self.lb.shape != (context.dim,) or self.ub.shape != (context.dim,):
            raise ValueError("context.bounds must match (context.dim,)")
        if np.any(self.lb > self.ub):
            raise ValueError("context lower bounds exceed upper bounds")

        self.binary_allowed_sets: Dict[int, List[int]] = {}
        for j in context.bin_indices.tolist():
            allowed = [b for b in (0, 1) if self.lb[j] - 1e-9 <= b <= self.ub[j] + 1e-9]
            if not allowed:
                raise ValueError(f"Binary coordinate {j} has no valid {0,1} in context bounds")
            self.binary_allowed_sets[int(j)] = allowed

    def contains(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        arr = np.asarray(x, dtype=float)
        if arr.shape != (self.context.dim,) or not np.all(np.isfinite(arr)):
            return False
        if np.any(arr < self.lb - tol) or np.any(arr > self.ub + tol):
            return False
        for j, allowed in self.binary_allowed_sets.items():
            if min(abs(arr[j] - float(b)) for b in allowed) > tol:
                return False
        return True

    def project_continuous(self, x: np.ndarray) -> ProjectionResult:
        t0 = time.perf_counter()
        arr = np.asarray(x, dtype=float).copy()
        if arr.shape != (self.context.dim,):
            raise ValueError(f"Expected shape ({self.context.dim},), got {arr.shape}")
        c_idx = self.context.cont_indices
        if c_idx.size > 0:
            arr[c_idx] = np.clip(arr[c_idx], self.lb[c_idx], self.ub[c_idx])
        elapsed = time.perf_counter() - t0
        return ProjectionResult(
            x_proj=arr,
            residual=0.0,
            iterations=1,
            status="exact",
            wall_sec=elapsed,
        )

    def sample(self, n: int, rng: np.random.Generator) -> SampleResult:
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        t0 = time.perf_counter()
        out = np.zeros((n, self.context.dim), dtype=float)
        c_idx = self.context.cont_indices
        if c_idx.size > 0 and n > 0:
            out[:, c_idx] = rng.uniform(
                self.lb[c_idx], self.ub[c_idx], size=(n, c_idx.size)
            )
        for j, allowed in self.binary_allowed_sets.items():
            if n > 0:
                if len(allowed) == 1:
                    out[:, j] = float(allowed[0])
                else:
                    out[:, j] = rng.choice(allowed, size=n).astype(float)
        elapsed = time.perf_counter() - t0
        return SampleResult(
            samples=out,
            sampling_semantics=SamplingSemantics.BOX_UNIFORM,
            wall_sec=elapsed,
            accepted_ratio=1.0,
            metadata={"geometry": self.geometry.value},
        )

    def repair_discrete(self, x: np.ndarray, budget: float = 1.0) -> RepairResult:
        t0 = time.perf_counter()
        arr = np.asarray(x, dtype=float)
        if arr.shape != (self.context.dim,):
            raise ValueError(f"Expected shape ({self.context.dim},), got {arr.shape}")
        sol = arr.copy()
        c_idx = self.context.cont_indices
        if c_idx.size > 0:
            sol[c_idx] = np.clip(sol[c_idx], self.lb[c_idx], self.ub[c_idx])
        for j, allowed in self.binary_allowed_sets.items():
            best_b = min(allowed, key=lambda b: (abs(sol[j] - float(b)), b))
            sol[j] = float(best_b)
        dist = float(np.linalg.norm(sol - arr))
        obj_delta = (
            float(self.lipschitz_j) * dist if self.lipschitz_j is not None else None
        )
        elapsed = time.perf_counter() - t0
        return RepairResult(
            solution=sol,
            status="feasible",
            distance_moved=dist,
            objective_delta_bound=obj_delta,
            wall_sec=elapsed,
        )

    def export_solver_constraints(self) -> Dict[str, Any]:
        fixed = {
            j: allowed[0]
            for j, allowed in self.binary_allowed_sets.items()
            if len(allowed) == 1
        }
        return {
            "geometry": self.geometry.value,
            "is_full_domain": True,
            "lb": self.lb.copy(),
            "ub": self.ub.copy(),
            "binary_allowed_sets": {j: list(v) for j, v in self.binary_allowed_sets.items()},
            "fixed_binaries": fixed,
            "A_ub": None,
            "b_ub": None,
        }

    def log_volume_and_fixing(self) -> Dict[str, float]:
        n_bin = self.context.d_bin
        n_fixed = sum(1 for v in self.binary_allowed_sets.values() if len(v) == 1)
        return {
            "log_volume_ratio": 0.0,
            "volume_ratio": 1.0,
            "binary_fixing_fraction": float(n_fixed) / float(n_bin) if n_bin > 0 else 0.0,
            "n_fixed_binaries": float(n_fixed),
            "n_empty_binaries": 0.0,
        }


class MixedBoxCutDomain(CutDomain):
    """Axis-aligned continuous box + set-defined binary fixing B_j(C) (v1.2.1 §2.3).

    Explicitly handles q_b >= 1.0, 0.5 <= q_b < 1.0, and q_b < 0.5 where
    B_j(C) = {b in {0,1} : |b - q_hat_j(C)| <= q_b} can be EMPTY, flagging
    empty_binary_coords and applying a pre-registered deterministic fallback.
    """

    VALID_EMPTY_FALLBACKS = (
        "relax_to_nearest_or_full",
        "relax_to_nearest",
        "fallback_full_domain",
        "relax_coord_to_full",
    )

    def __init__(
        self,
        context: StructuredContext,
        q_hat: float,
        q_prob_bin: Optional[np.ndarray] = None,
        mu_cont: Optional[np.ndarray] = None,
        sigma_cont: Optional[np.ndarray] = None,
        a_b: float = 1.0,
        a_c: float = 1.0,
        scale_floor: float = 1e-6,
        empty_binary_fallback: str = "relax_to_nearest_or_full",
        protected_reference_rule: ProtectedReferenceRule = ProtectedReferenceRule.SET_EPSILON_NEAR_OPT,
        lipschitz_j: Optional[float] = None,
    ) -> None:
        if empty_binary_fallback not in self.VALID_EMPTY_FALLBACKS:
            raise ValueError(
                f"Unknown empty_binary_fallback={empty_binary_fallback!r}; "
                f"expected one of {self.VALID_EMPTY_FALLBACKS}"
            )
        self.context = context
        self.q_hat = float(q_hat)
        self.a_b = float(a_b)
        self.a_c = float(a_c)
        self.scale_floor = float(scale_floor)
        self.empty_binary_fallback = empty_binary_fallback
        self.protected_reference_rule = protected_reference_rule
        self.lipschitz_j = lipschitz_j

        self.geometry = (
            CutGeometry.MIXED_INTEGER if context.d_bin > 0 else CutGeometry.BOX
        )
        # Pure continuous box supports exact BOX_UNIFORM; mixed-integer uses discrete repair
        self.sampling_semantics = (
            SamplingSemantics.BOX_UNIFORM
            if context.d_bin == 0
            else SamplingSemantics.REPAIRED_PUSHFORWARD
        )

        self.q_b, self.q_c = joint_thresholds(
            self.q_hat, self.a_b, self.a_c, scale_floor=self.scale_floor
        )

        ctx_lb, ctx_ub = context.bounds
        self.ctx_lb = np.asarray(ctx_lb, dtype=float).copy()
        self.ctx_ub = np.asarray(ctx_ub, dtype=float).copy()
        if self.ctx_lb.shape != (context.dim,) or self.ctx_ub.shape != (context.dim,):
            raise ValueError("context.bounds must match (context.dim,)")

        b_idx = context.bin_indices
        c_idx = context.cont_indices
        self.q_prob_bin = (
            _extract_subvector(q_prob_bin, b_idx, context.dim, "q_prob_bin")
            if b_idx.size > 0
            else np.zeros(0, dtype=float)
        )
        self.mu_cont = (
            _extract_subvector(mu_cont, c_idx, context.dim, "mu_cont")
            if c_idx.size > 0
            else np.zeros(0, dtype=float)
        )
        self.sigma_cont = (
            _extract_subvector(sigma_cont, c_idx, context.dim, "sigma_cont")
            if c_idx.size > 0
            else np.zeros(0, dtype=float)
        )

        self.raw_binary_allowed_sets: Dict[int, List[int]] = {}
        self.binary_allowed_sets: Dict[int, List[int]] = {}
        self.empty_binary_coords: List[int] = []
        self.empty_continuous_coords: List[int] = []
        self.fell_back_to_full_domain: bool = False

        for local_k, j_raw in enumerate(b_idx.tolist()):
            j = int(j_raw)
            ctx_valid = [
                b for b in (0, 1) if self.ctx_lb[j] - 1e-9 <= b <= self.ctx_ub[j] + 1e-9
            ]
            if not ctx_valid:
                raise ValueError(f"Binary coordinate {j} has no valid {0,1} in context bounds")
            q_j = float(self.q_prob_bin[local_k])
            if self.q_b >= 1.0 or np.isinf(self.q_b):
                raw_allowed = list(ctx_valid)
            else:
                raw_allowed = [
                    b for b in ctx_valid if abs(float(b) - q_j) <= self.q_b + 1e-12
                ]
            self.raw_binary_allowed_sets[j] = list(raw_allowed)
            if len(raw_allowed) == 0:
                self.empty_binary_coords.append(j)

        self.had_empty_binary_sets: bool = len(self.empty_binary_coords) > 0
        self.fallback_applied: Optional[str] = (
            self.empty_binary_fallback if self.had_empty_binary_sets else None
        )

        self.lb_cut = self.ctx_lb.copy()
        self.ub_cut = self.ctx_ub.copy()

        if self.had_empty_binary_sets and self.empty_binary_fallback == "fallback_full_domain":
            self.fell_back_to_full_domain = True
            for j in b_idx.tolist():
                jj = int(j)
                self.binary_allowed_sets[jj] = [
                    b for b in (0, 1) if self.ctx_lb[jj] - 1e-9 <= b <= self.ctx_ub[jj] + 1e-9
                ]
        else:
            for local_k, j_raw in enumerate(b_idx.tolist()):
                j = int(j_raw)
                raw_allowed = self.raw_binary_allowed_sets[j]
                if len(raw_allowed) > 0:
                    self.binary_allowed_sets[j] = list(raw_allowed)
                else:
                    ctx_valid = [
                        b
                        for b in (0, 1)
                        if self.ctx_lb[j] - 1e-9 <= b <= self.ctx_ub[j] + 1e-9
                    ]
                    q_j = float(self.q_prob_bin[local_k])
                    if self.empty_binary_fallback == "relax_coord_to_full":
                        self.binary_allowed_sets[j] = list(ctx_valid)
                    else:
                        # "relax_to_nearest_or_full" / "relax_to_nearest"
                        d0 = abs(0.0 - q_j)
                        d1 = abs(1.0 - q_j)
                        if abs(d0 - d1) <= 1e-12 or len(ctx_valid) == 1:
                            self.binary_allowed_sets[j] = list(ctx_valid)
                        elif d0 < d1 and 0 in ctx_valid:
                            self.binary_allowed_sets[j] = [0]
                        elif 1 in ctx_valid:
                            self.binary_allowed_sets[j] = [1]
                        else:
                            self.binary_allowed_sets[j] = list(ctx_valid)

            if c_idx.size > 0 and not np.isinf(self.q_c):
                eff_sigma = np.maximum(self.sigma_cont, self.scale_floor)
                half_w = self.q_c * eff_sigma
                raw_lb = np.maximum(self.ctx_lb[c_idx], self.mu_cont - half_w)
                raw_ub = np.minimum(self.ctx_ub[c_idx], self.mu_cont + half_w)
                for local_l, c_raw in enumerate(c_idx.tolist()):
                    col = int(c_raw)
                    if raw_lb[local_l] > raw_ub[local_l] + 1e-12:
                        self.empty_continuous_coords.append(col)
                        if self.empty_binary_fallback == "fallback_full_domain":
                            self.fell_back_to_full_domain = True
                        else:
                            clamped = float(
                                np.clip(
                                    self.mu_cont[local_l],
                                    self.ctx_lb[col],
                                    self.ctx_ub[col],
                                )
                            )
                            raw_lb[local_l] = clamped
                            raw_ub[local_l] = clamped
                    elif raw_lb[local_l] > raw_ub[local_l]:
                        mid = 0.5 * (raw_lb[local_l] + raw_ub[local_l])
                        raw_lb[local_l] = mid
                        raw_ub[local_l] = mid
                if self.fell_back_to_full_domain:
                    for j in b_idx.tolist():
                        self.binary_allowed_sets[int(j)] = [b for b in (0, 1) if self.ctx_lb[int(j)] - 1e-9 <= b <= self.ctx_ub[int(j)] + 1e-9]
                    self.lb_cut = self.ctx_lb.copy()
                    self.ub_cut = self.ctx_ub.copy()
                else:
                    self.lb_cut[c_idx] = raw_lb
                    self.ub_cut[c_idx] = raw_ub

        for j, allowed in self.binary_allowed_sets.items():
            self.lb_cut[j] = float(min(allowed))
            self.ub_cut[j] = float(max(allowed))

    def rebuild_with_q_hat(self, new_q_hat: float) -> "MixedBoxCutDomain":
        """Construct a MixedBoxCutDomain with identical frozen predictor parameters and new q_hat."""
        return MixedBoxCutDomain(
            context=self.context,
            q_hat=new_q_hat,
            q_prob_bin=self.q_prob_bin.copy() if self.context.d_bin > 0 else None,
            mu_cont=self.mu_cont.copy() if self.context.d_cont > 0 else None,
            sigma_cont=self.sigma_cont.copy() if self.context.d_cont > 0 else None,
            a_b=self.a_b,
            a_c=self.a_c,
            scale_floor=self.scale_floor,
            empty_binary_fallback=self.empty_binary_fallback,
            protected_reference_rule=self.protected_reference_rule,
            lipschitz_j=self.lipschitz_j,
        )

    def evaluate_score(self, x: np.ndarray) -> float:
        """Evaluate frozen joint nonconformity score S(C, x) for this box mode."""
        return evaluate_mixed_score(
            context=self.context,
            x=x,
            q_prob_bin=self.q_prob_bin if self.context.d_bin > 0 else None,
            mu_cont=self.mu_cont if self.context.d_cont > 0 else None,
            sigma_cont=self.sigma_cont if self.context.d_cont > 0 else None,
            a_b=self.a_b,
            a_c=self.a_c,
            scale_floor=self.scale_floor,
        )

    def contains(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        arr = np.asarray(x, dtype=float)
        if arr.shape != (self.context.dim,) or not np.all(np.isfinite(arr)):
            return False
        c_idx = self.context.cont_indices
        if c_idx.size > 0:
            if np.any(arr[c_idx] < self.lb_cut[c_idx] - tol) or np.any(
                arr[c_idx] > self.ub_cut[c_idx] + tol
            ):
                return False
        for j, allowed in self.binary_allowed_sets.items():
            if min(abs(arr[j] - float(b)) for b in allowed) > tol:
                return False
        return True

    def project_continuous(self, x: np.ndarray) -> ProjectionResult:
        t0 = time.perf_counter()
        arr = np.asarray(x, dtype=float).copy()
        if arr.shape != (self.context.dim,):
            raise ValueError(f"Expected shape ({self.context.dim},), got {arr.shape}")
        c_idx = self.context.cont_indices
        if c_idx.size > 0:
            arr[c_idx] = np.clip(arr[c_idx], self.lb_cut[c_idx], self.ub_cut[c_idx])
        elapsed = time.perf_counter() - t0
        return ProjectionResult(
            x_proj=arr,
            residual=0.0,
            iterations=1,
            status="exact",
            wall_sec=elapsed,
        )

    def repair_discrete(self, x: np.ndarray, budget: float = 1.0) -> RepairResult:
        t0 = time.perf_counter()
        arr = np.asarray(x, dtype=float)
        if arr.shape != (self.context.dim,):
            raise ValueError(f"Expected shape ({self.context.dim},), got {arr.shape}")
        sol = arr.copy()
        c_idx = self.context.cont_indices
        if c_idx.size > 0:
            sol[c_idx] = np.clip(sol[c_idx], self.lb_cut[c_idx], self.ub_cut[c_idx])
        for j, allowed in self.binary_allowed_sets.items():
            best_b = min(allowed, key=lambda b: (abs(sol[j] - float(b)), b))
            sol[j] = float(best_b)
        dist = float(np.linalg.norm(sol - arr))
        obj_delta = (
            float(self.lipschitz_j) * dist if self.lipschitz_j is not None else None
        )
        elapsed = time.perf_counter() - t0
        return RepairResult(
            solution=sol,
            status="feasible",
            distance_moved=dist,
            objective_delta_bound=obj_delta,
            wall_sec=elapsed,
        )

    def sample(self, n: int, rng: np.random.Generator) -> SampleResult:
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        t0 = time.perf_counter()
        out = np.zeros((n, self.context.dim), dtype=float)
        c_idx = self.context.cont_indices
        if c_idx.size > 0 and n > 0:
            out[:, c_idx] = rng.uniform(
                self.lb_cut[c_idx], self.ub_cut[c_idx], size=(n, c_idx.size)
            )
        if self.context.d_bin == 0:
            elapsed = time.perf_counter() - t0
            return SampleResult(
                samples=out,
                sampling_semantics=SamplingSemantics.BOX_UNIFORM,
                wall_sec=elapsed,
                accepted_ratio=1.0,
                metadata={"geometry": self.geometry.value},
            )

        # Mixed-integer: draw continuous proposals in [0, 1] and repair onto B_j(C)
        b_idx = self.context.bin_indices
        if n > 0:
            raw_bin = rng.uniform(0.0, 1.0, size=(n, b_idx.size))
            out[:, b_idx] = raw_bin
            for i in range(n):
                out[i] = self.repair_discrete(out[i]).solution
        elapsed = time.perf_counter() - t0
        return SampleResult(
            samples=out,
            sampling_semantics=SamplingSemantics.REPAIRED_PUSHFORWARD,
            wall_sec=elapsed,
            accepted_ratio=1.0,
            metadata={
                "geometry": self.geometry.value,
                "had_empty_binary_sets": self.had_empty_binary_sets,
                "empty_binary_coords": list(self.empty_binary_coords),
                "fallback_applied": self.fallback_applied,
            },
        )

    def export_solver_constraints(self) -> Dict[str, Any]:
        fixed = {
            j: allowed[0]
            for j, allowed in self.binary_allowed_sets.items()
            if len(allowed) == 1
        }
        return {
            "geometry": self.geometry.value,
            "is_full_domain": self.fell_back_to_full_domain,
            "lb": self.lb_cut.copy(),
            "ub": self.ub_cut.copy(),
            "binary_allowed_sets": {j: list(v) for j, v in self.binary_allowed_sets.items()},
            "fixed_binaries": fixed,
            "empty_binary_coords": list(self.empty_binary_coords),
            "fallback_applied": self.fallback_applied,
            "A_ub": None,
            "b_ub": None,
        }

    def log_volume_and_fixing(self) -> Dict[str, float]:
        c_idx = self.context.cont_indices
        log_vol_ratio = 0.0
        if c_idx.size > 0:
            ctx_span = self.ctx_ub[c_idx] - self.ctx_lb[c_idx]
            cut_span = np.maximum(self.ub_cut[c_idx] - self.lb_cut[c_idx], 0.0)
            active = ctx_span > 0.0
            if np.any(active):
                ratios = np.maximum(cut_span[active] / ctx_span[active], 1e-300)
                log_vol_ratio = float(np.sum(np.log(ratios)))
        vol_ratio = float(np.exp(max(log_vol_ratio, -700.0)))
        n_bin = self.context.d_bin
        n_fixed = sum(1 for v in self.binary_allowed_sets.values() if len(v) == 1)
        return {
            "log_volume_ratio": log_vol_ratio,
            "volume_ratio": vol_ratio,
            "binary_fixing_fraction": float(n_fixed) / float(n_bin) if n_bin > 0 else 0.0,
            "n_fixed_binaries": float(n_fixed),
            "n_empty_binaries": float(len(self.empty_binary_coords)),
        }


class ContinuousPolytopeCutDomain(CutDomain):
    """Explicit linear polytope {x in [lb, ub] : A_ub x <= b_ub} with Dykstra projection.

    Never claims SamplingSemantics.BOX_UNIFORM or EXACT_CONDITIONAL_REJECTION for
    projected or Hit-and-Run samples.
    """

    VALID_SAMPLING_MODES = ("projected_pushforward", "hit_and_run")

    def __init__(
        self,
        context: StructuredContext,
        A_ub: np.ndarray,
        b_ub: np.ndarray,
        lb: Optional[np.ndarray] = None,
        ub: Optional[np.ndarray] = None,
        sampling_mode: str = "projected_pushforward",
        max_proj_iter: int = 300,
        proj_tol: float = 1e-9,
        hit_and_run_burnin: int = 20,
        hit_and_run_thin: int = 5,
        protected_reference_rule: ProtectedReferenceRule = ProtectedReferenceRule.SET_EPSILON_NEAR_OPT,
    ) -> None:
        if context.d_bin > 0:
            raise ValueError(
                "ContinuousPolytopeCutDomain requires pure continuous context (d_bin == 0)"
            )
        if sampling_mode not in self.VALID_SAMPLING_MODES:
            raise ValueError(
                f"Honest SamplingSemantics violation: sampling_mode={sampling_mode!r} not in "
                f"{self.VALID_SAMPLING_MODES} (never claim box_uniform or exact_conditional_rejection)"
            )
        self.context = context
        self.geometry = CutGeometry.CONTINUOUS_POLYTOPE
        self.protected_reference_rule = protected_reference_rule
        self.sampling_mode = sampling_mode
        self.sampling_semantics = (
            SamplingSemantics.PROJECTED_PUSHFORWARD
            if sampling_mode == "projected_pushforward"
            else SamplingSemantics.APPROXIMATE_HIT_AND_RUN
        )
        self.max_proj_iter = int(max_proj_iter)
        self.proj_tol = float(proj_tol)
        self.hit_and_run_burnin = int(hit_and_run_burnin)
        self.hit_and_run_thin = int(max(1, hit_and_run_thin))

        ctx_lb, ctx_ub = context.bounds
        self.ctx_lb = np.asarray(ctx_lb, dtype=float).copy()
        self.ctx_ub = np.asarray(ctx_ub, dtype=float).copy()
        self.lb = (
            np.maximum(self.ctx_lb, np.asarray(lb, dtype=float))
            if lb is not None
            else self.ctx_lb.copy()
        )
        self.ub = (
            np.minimum(self.ctx_ub, np.asarray(ub, dtype=float))
            if ub is not None
            else self.ctx_ub.copy()
        )
        if np.any(self.lb > self.ub):
            raise ValueError("Polytope box bounds have lb > ub")

        A_arr = np.asarray(A_ub, dtype=float)
        b_arr = np.asarray(b_ub, dtype=float)
        if A_arr.ndim != 2 or A_arr.shape[1] != context.dim:
            raise ValueError(
                f"A_ub must have shape (m, {context.dim}), got {A_arr.shape}"
            )
        if b_arr.shape != (A_arr.shape[0],):
            raise ValueError(
                f"b_ub must have shape ({A_arr.shape[0]},), got {b_arr.shape}"
            )
        self.A_ub = A_arr.copy()
        self.b_ub = b_arr.copy()
        self._row_norm_sq = np.sum(self.A_ub * self.A_ub, axis=1)

    def _constraint_residual(self, x: np.ndarray) -> float:
        box_viol = max(
            float(np.max(np.maximum(0.0, self.lb - x))),
            float(np.max(np.maximum(0.0, x - self.ub))),
        )
        if self.A_ub.shape[0] == 0:
            return box_viol
        lin_viol = float(np.max(np.maximum(0.0, self.A_ub @ x - self.b_ub)))
        return max(box_viol, lin_viol)

    def contains(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        arr = np.asarray(x, dtype=float)
        if arr.shape != (self.context.dim,) or not np.all(np.isfinite(arr)):
            return False
        return self._constraint_residual(arr) <= tol

    def project_continuous(self, x: np.ndarray) -> ProjectionResult:
        """Euclidean projection onto {z in [lb, ub] : A_ub z <= b_ub} via Boyle-Dykstra."""
        t0 = time.perf_counter()
        arr = np.asarray(x, dtype=float)
        if arr.shape != (self.context.dim,):
            raise ValueError(f"Expected shape ({self.context.dim},), got {arr.shape}")

        if not np.all(np.isfinite(arr)):
            elapsed = time.perf_counter() - t0
            return ProjectionResult(
                x_proj=np.clip(np.nan_to_num(arr), self.lb, self.ub),
                residual=float(np.inf),
                iterations=0,
                status="failed",
                wall_sec=elapsed,
            )

        m = self.A_ub.shape[0]
        if m == 0:
            proj = np.clip(arr, self.lb, self.ub)
            elapsed = time.perf_counter() - t0
            return ProjectionResult(
                x_proj=proj,
                residual=0.0,
                iterations=1,
                status="exact",
                wall_sec=elapsed,
            )

        if self._constraint_residual(arr) <= self.proj_tol:
            elapsed = time.perf_counter() - t0
            return ProjectionResult(
                x_proj=arr.copy(),
                residual=float(self._constraint_residual(arr)),
                iterations=1,
                status="exact",
                wall_sec=elapsed,
            )

        z = arr.copy()
        p_box = np.zeros_like(z)
        p_half = np.zeros((m, self.context.dim), dtype=float)

        status = "max_iter"
        iters_done = 0
        for it in range(1, self.max_proj_iter + 1):
            iters_done = it
            z_cycle_start = z.copy()

            # Set 0: box [lb, ub]
            y = z + p_box
            z_next = np.clip(y, self.lb, self.ub)
            p_box = y - z_next
            z = z_next

            # Sets 1..m: halfspaces a_i^T z <= b_i
            for i in range(m):
                nsq = self._row_norm_sq[i]
                if nsq <= 1e-24:
                    if -self.b_ub[i] > self.proj_tol:
                        elapsed = time.perf_counter() - t0
                        return ProjectionResult(
                            x_proj=z,
                            residual=float(-self.b_ub[i]),
                            iterations=it,
                            status="failed",
                            wall_sec=elapsed,
                        )
                    continue
                y = z + p_half[i]
                viol = float(np.dot(self.A_ub[i], y) - self.b_ub[i])
                if viol > 0.0:
                    z_next = y - (viol / nsq) * self.A_ub[i]
                else:
                    z_next = y
                p_half[i] = y - z_next
                z = z_next

            res = self._constraint_residual(z)
            step = float(np.max(np.abs(z - z_cycle_start)))
            if res <= self.proj_tol and step <= self.proj_tol:
                status = "converged"
                break

        final_res = float(self._constraint_residual(z))
        if status == "max_iter" and not np.isfinite(final_res):
            status = "failed"
        elapsed = time.perf_counter() - t0
        return ProjectionResult(
            x_proj=z,
            residual=final_res,
            iterations=iters_done,
            status=status,
            wall_sec=elapsed,
        )

    def repair_discrete(self, x: np.ndarray, budget: float = 1.0) -> RepairResult:
        proj = self.project_continuous(x)
        dist = float(np.linalg.norm(proj.x_proj - np.asarray(x, dtype=float)))
        ok = proj.status in ("exact", "converged") and proj.residual <= max(1e-6, self.proj_tol * 100.0)
        return RepairResult(
            solution=proj.x_proj,
            status="feasible" if ok else "failed",
            distance_moved=dist,
            objective_delta_bound=None,
            wall_sec=proj.wall_sec,
        )

    def sample(self, n: int, rng: np.random.Generator) -> SampleResult:
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        t0 = time.perf_counter()
        d = self.context.dim
        if n == 0:
            return SampleResult(
                samples=np.zeros((0, d), dtype=float),
                sampling_semantics=self.sampling_semantics,
                wall_sec=time.perf_counter() - t0,
                accepted_ratio=None,
            )

        if self.sampling_mode == "projected_pushforward":
            raw = rng.uniform(self.lb, self.ub, size=(n, d))
            out = np.zeros_like(raw)
            max_res = 0.0
            total_iters = 0
            for i in range(n):
                pr = self.project_continuous(raw[i])
                out[i] = pr.x_proj
                max_res = max(max_res, pr.residual)
                total_iters += pr.iterations
            elapsed = time.perf_counter() - t0
            return SampleResult(
                samples=out,
                sampling_semantics=SamplingSemantics.PROJECTED_PUSHFORWARD,
                wall_sec=elapsed,
                accepted_ratio=None,
                metadata={
                    "max_projection_residual": max_res,
                    "total_projection_iterations": total_iters,
                },
            )

        # Approximate Hit-and-Run inside {x in [lb, ub] : A_ub x <= b_ub}
        center_proj = self.project_continuous(0.5 * (self.lb + self.ub))
        curr = center_proj.x_proj.copy()
        out = np.zeros((n, d), dtype=float)
        total_steps = self.hit_and_run_burnin + n * self.hit_and_run_thin
        collected = 0
        for step in range(total_steps):
            u = rng.normal(size=d)
            norm_u = float(np.linalg.norm(u))
            if norm_u <= 1e-15:
                u = np.zeros(d, dtype=float)
                u[0] = 1.0
            else:
                u /= norm_u

            t_min = -np.inf
            t_max = np.inf
            # Box chord
            for j in range(d):
                if abs(u[j]) > 1e-15:
                    t1 = (self.lb[j] - curr[j]) / u[j]
                    t2 = (self.ub[j] - curr[j]) / u[j]
                    t_min = max(t_min, min(t1, t2))
                    t_max = min(t_max, max(t1, t2))
            # Halfspace chord A (curr + t u) <= b
            Au = self.A_ub @ u
            slack = self.b_ub - (self.A_ub @ curr)
            for i in range(self.A_ub.shape[0]):
                if Au[i] > 1e-15:
                    t_max = min(t_max, float(slack[i] / Au[i]))
                elif Au[i] < -1e-15:
                    t_min = max(t_min, float(slack[i] / Au[i]))

            if np.isfinite(t_min) and np.isfinite(t_max) and t_max >= t_min:
                t_draw = float(rng.uniform(t_min, t_max))
                curr = np.clip(curr + t_draw * u, self.lb, self.ub)

            if step >= self.hit_and_run_burnin and (
                (step - self.hit_and_run_burnin) % self.hit_and_run_thin == 0
            ):
                out[collected] = curr
                collected += 1
                if collected >= n:
                    break

        elapsed = time.perf_counter() - t0
        return SampleResult(
            samples=out,
            sampling_semantics=SamplingSemantics.APPROXIMATE_HIT_AND_RUN,
            wall_sec=elapsed,
            accepted_ratio=None,
            metadata={"burnin": self.hit_and_run_burnin, "thin": self.hit_and_run_thin},
        )

    def export_solver_constraints(self) -> Dict[str, Any]:
        return {
            "geometry": self.geometry.value,
            "is_full_domain": False,
            "lb": self.lb.copy(),
            "ub": self.ub.copy(),
            "binary_allowed_sets": {},
            "fixed_binaries": {},
            "A_ub": self.A_ub.copy(),
            "b_ub": self.b_ub.copy(),
        }

    def log_volume_and_fixing(self) -> Dict[str, float]:
        ctx_span = self.ctx_ub - self.ctx_lb
        cut_span = np.maximum(self.ub - self.lb, 0.0)
        active = ctx_span > 0.0
        log_box_upper = (
            float(np.sum(np.log(np.maximum(cut_span[active] / ctx_span[active], 1e-300))))
            if np.any(active)
            else 0.0
        )
        return {
            "log_volume_ratio": log_box_upper,
            "volume_ratio_upper_bound": float(np.exp(max(log_box_upper, -700.0))),
            "binary_fixing_fraction": 0.0,
            "n_linear_inequalities": float(self.A_ub.shape[0]),
        }


class UnionOfBoxesCutDomain(CutDomain):
    """Union of K frozen mode boxes R(C) = U_{m=1..K} R_m(C) (v1.2.1 §2.3 & §3.3).

    Uses same-mode joint nonconformity score S(C, x) = min_{m <= K} S_m(C, x),
    preventing cross-mode coordinate mixing.
    """

    def __init__(
        self,
        modes: Sequence[MixedBoxCutDomain],
        mode_weights: Optional[Sequence[float]] = None,
        protected_reference_rule: ProtectedReferenceRule = ProtectedReferenceRule.SET_EPSILON_NEAR_OPT,
        lipschitz_j: Optional[float] = None,
    ) -> None:
        if len(modes) == 0:
            raise ValueError("UnionOfBoxesCutDomain requires at least K >= 1 mode boxes")
        first_ctx = modes[0].context
        for m in modes[1:]:
            if m.context.dim != first_ctx.dim or not np.array_equal(
                m.context.variable_types, first_ctx.variable_types
            ):
                raise ValueError("All modes in UnionOfBoxesCutDomain must share context layout")

        self.modes: List[MixedBoxCutDomain] = list(modes)
        self.context = first_ctx
        self.geometry = CutGeometry.UNION_OF_BOXES
        self.protected_reference_rule = protected_reference_rule
        self.lipschitz_j = lipschitz_j

        if mode_weights is None:
            w = np.full(len(self.modes), 1.0 / float(len(self.modes)), dtype=float)
        else:
            w = np.asarray(mode_weights, dtype=float)
            if w.shape != (len(self.modes),) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
                raise ValueError("mode_weights must be non-negative of length K with positive sum")
            w = w / float(np.sum(w))
        self.mode_weights = w

        # Honest semantics: mixture of overlapping boxes is BASE_GENERATOR (never BOX_UNIFORM);
        # if discrete coordinates require repair, REPAIRED_PUSHFORWARD.
        self.sampling_semantics = (
            SamplingSemantics.REPAIRED_PUSHFORWARD
            if self.context.d_bin > 0
            else SamplingSemantics.BASE_GENERATOR
        )

    @property
    def num_modes(self) -> int:
        return len(self.modes)

    def rebuild_with_q_hat(self, new_q_hat: float) -> "UnionOfBoxesCutDomain":
        """Rebuild all K frozen mode boxes at a widened joint quantile new_q_hat."""
        return UnionOfBoxesCutDomain(
            modes=[m.rebuild_with_q_hat(new_q_hat) for m in self.modes],
            mode_weights=self.mode_weights.copy(),
            protected_reference_rule=self.protected_reference_rule,
            lipschitz_j=self.lipschitz_j,
        )

    def evaluate_score(self, x: np.ndarray) -> float:
        """Compute same-mode joint score S(C, x) = min_{m <= K} S_m(C, x) (P0-2)."""
        return float(min(m.evaluate_score(x) for m in self.modes))

    def contains(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        return any(m.contains(x, tol=tol) for m in self.modes)

    def project_continuous(self, x: np.ndarray) -> ProjectionResult:
        """Project continuous coordinates onto the nearest mode box in Euclidean norm."""
        t0 = time.perf_counter()
        arr = np.asarray(x, dtype=float)
        if arr.shape != (self.context.dim,):
            raise ValueError(f"Expected shape ({self.context.dim},), got {arr.shape}")
        c_idx = self.context.cont_indices
        best_proj: Optional[np.ndarray] = None
        best_dist = np.inf
        for m in self.modes:
            pr = m.project_continuous(arr)
            d_c = (
                float(np.linalg.norm(pr.x_proj[c_idx] - arr[c_idx]))
                if c_idx.size > 0
                else 0.0
            )
            if d_c < best_dist - 1e-15:
                best_dist = d_c
                best_proj = pr.x_proj
        assert best_proj is not None
        elapsed = time.perf_counter() - t0
        return ProjectionResult(
            x_proj=best_proj,
            residual=0.0,
            iterations=len(self.modes),
            status="exact",
            wall_sec=elapsed,
        )

    def repair_discrete(self, x: np.ndarray, budget: float = 1.0) -> RepairResult:
        t0 = time.perf_counter()
        arr = np.asarray(x, dtype=float)
        best_sol: Optional[np.ndarray] = None
        best_dist = np.inf
        for m in self.modes:
            rep = m.repair_discrete(arr, budget=budget)
            if rep.distance_moved < best_dist - 1e-15:
                best_dist = rep.distance_moved
                best_sol = rep.solution
        assert best_sol is not None
        obj_delta = (
            float(self.lipschitz_j) * best_dist if self.lipschitz_j is not None else None
        )
        elapsed = time.perf_counter() - t0
        return RepairResult(
            solution=best_sol,
            status="feasible",
            distance_moved=best_dist,
            objective_delta_bound=obj_delta,
            wall_sec=elapsed,
        )

    def sample(self, n: int, rng: np.random.Generator) -> SampleResult:
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        t0 = time.perf_counter()
        d = self.context.dim
        out = np.zeros((n, d), dtype=float)
        mode_Assignments = (
            rng.choice(len(self.modes), size=n, p=self.mode_weights)
            if n > 0
            else np.zeros(0, dtype=int)
        )
        for m_idx, mode in enumerate(self.modes):
            sel = np.flatnonzero(mode_Assignments == m_idx)
            if sel.size > 0:
                out[sel] = mode.sample(int(sel.size), rng).samples
        elapsed = time.perf_counter() - t0
        return SampleResult(
            samples=out,
            sampling_semantics=self.sampling_semantics,
            wall_sec=elapsed,
            accepted_ratio=1.0,
            metadata={
                "geometry": self.geometry.value,
                "num_modes": len(self.modes),
                "mode_counts": [
                    int(np.sum(mode_Assignments == idx)) for idx in range(len(self.modes))
                ],
            },
        )

    def export_solver_constraints(self) -> Dict[str, Any]:
        mode_specs = [m.export_solver_constraints() for m in self.modes]
        union_allowed: Dict[int, List[int]] = {}
        fixed_globally: Dict[int, int] = {}
        for j in self.context.bin_indices.tolist():
            jj = int(j)
            combined = sorted({b for m in self.modes for b in m.binary_allowed_sets[jj]})
            union_allowed[jj] = combined
            if len(combined) == 1:
                fixed_globally[jj] = combined[0]
        return {
            "geometry": self.geometry.value,
            "is_full_domain": any(m.fell_back_to_full_domain for m in self.modes),
            "num_modes": len(self.modes),
            "modes": mode_specs,
            "union_binary_allowed_sets": union_allowed,
            "fixed_binaries": fixed_globally,
        }

    def log_volume_and_fixing(self) -> Dict[str, float]:
        mode_logs = [m.log_volume_and_fixing() for m in self.modes]
        sum_vol_upper = min(1.0, float(sum(ml["volume_ratio"] for ml in mode_logs)))
        log_vol_upper = float(np.log(max(sum_vol_upper, 1e-300)))
        n_bin = self.context.d_bin
        n_fixed = 0
        for j in self.context.bin_indices.tolist():
            combined = {b for m in self.modes for b in m.binary_allowed_sets[int(j)]}
            if len(combined) == 1:
                n_fixed += 1
        return {
            "log_volume_ratio": log_vol_upper,
            "volume_ratio_upper_bound": sum_vol_upper,
            "binary_fixing_fraction": float(n_fixed) / float(n_bin) if n_bin > 0 else 0.0,
            "n_fixed_binaries": float(n_fixed),
            "num_modes": float(len(self.modes)),
        }


def apply_cut_sampling_strategy(
    base_draw_fn: Callable[[int, np.random.Generator], np.ndarray],
    cut_domain: CutDomain,
    n: int,
    rng: np.random.Generator,
    strategy: str = "rejection",
    max_rejection_batches: int = 100,
    batch_multiplier: int = 4,
) -> SampleResult:
    """Apply an explicit region interaction strategy to a base generator Q(x|C) (P0-4).

    Strategies:
    - 'base': ignores cut_domain -> SamplingSemantics.BASE_GENERATOR
    - 'projection': projects continuous coords onto cut_domain -> PROJECTED_PUSHFORWARD
      (or REPAIRED_PUSHFORWARD if discrete repair also moves coordinates)
    - 'rejection': exact acceptance-rejection keeping x in cut_domain ->
      SamplingSemantics.EXACT_CONDITIONAL_REJECTION (never conflated with projection!)
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    t0 = time.perf_counter()

    if strategy == "base":
        pts = np.asarray(base_draw_fn(n, rng), dtype=float)
        return SampleResult(
            samples=pts,
            sampling_semantics=SamplingSemantics.BASE_GENERATOR,
            wall_sec=time.perf_counter() - t0,
            accepted_ratio=1.0,
            metadata={"strategy": "base"},
        )

    if strategy == "projection":
        raw = np.asarray(base_draw_fn(n, rng), dtype=float)
        out = np.zeros_like(raw)
        used_discrete_repair = False
        projection_receipts = []
        for i in range(n):
            pr = cut_domain.project_continuous(raw[i])
            cand = pr.x_proj
            if not cut_domain.contains(cand):
                rep = cut_domain.repair_discrete(cand)
                if rep.distance_moved > 1e-12:
                    used_discrete_repair = True
                cand = rep.solution
            in_domain = bool(cut_domain.contains(cand))
            projection_receipts.append({"status": pr.status, "residual": pr.residual, "iterations": pr.iterations, "in_domain": in_domain})
            out[i] = cand
        sem = (
            SamplingSemantics.REPAIRED_PUSHFORWARD
            if used_discrete_repair
            else SamplingSemantics.PROJECTED_PUSHFORWARD
        )
        return SampleResult(
            samples=out,
            sampling_semantics=sem,
            wall_sec=time.perf_counter() - t0,
            accepted_ratio=None,
            metadata={"strategy": "projection", "projection_receipts": projection_receipts, "n_failed_projections": sum(r["status"] in ("failed", "max_iter") or not r["in_domain"] for r in projection_receipts), "all_in_domain": all(r["in_domain"] for r in projection_receipts)},
        )

    if strategy == "rejection":
        if n == 0:
            raw0 = np.asarray(base_draw_fn(0, rng), dtype=float)
            return SampleResult(
                samples=raw0,
                sampling_semantics=SamplingSemantics.EXACT_CONDITIONAL_REJECTION,
                wall_sec=time.perf_counter() - t0,
                accepted_ratio=1.0,
                metadata={"strategy": "rejection", "total_proposals": 0},
            )
        accepted: List[np.ndarray] = []
        examined_until_n = 0
        total_batch_accepted = 0
        total_batch_drawn = 0
        failed_batches = 0
        batch_sz = max(n * max(1, batch_multiplier), 16)
        for _ in range(max_rejection_batches):
            proposals = np.asarray(base_draw_fn(batch_sz, rng), dtype=float)
            total_batch_drawn += int(proposals.shape[0])
            got_any = False
            for row in proposals:
                if len(accepted) < n:
                    examined_until_n += 1
                if cut_domain.contains(row):
                    total_batch_accepted += 1
                    got_any = True
                    if len(accepted) < n:
                        accepted.append(row.copy())
            if not got_any:
                failed_batches += 1
            if len(accepted) >= n:
                break

        # The stopped run ratio is descriptive; Haldane is conditional on completion.
        acc_ratio = float(total_batch_accepted) / float(max(1, total_batch_drawn))
        haldane_rho = (
            float(len(accepted) - 1) / float(examined_until_n - 1)
            if (len(accepted) >= n and n >= 2 and examined_until_n >= 2)
            else None
        )
        samples_arr = (
            np.vstack(accepted[:n])
            if len(accepted) > 0
            else np.zeros((0, getattr(cut_domain, "context").dim), dtype=float)
        )
        wall = time.perf_counter() - t0
        return SampleResult(
            samples=samples_arr,
            sampling_semantics=SamplingSemantics.EXACT_CONDITIONAL_REJECTION,
            wall_sec=wall,
            accepted_ratio=acc_ratio,
            metadata={
                "strategy": "rejection",
                "requested_n": n,
                "accepted_n": int(samples_arr.shape[0]),
                "examined_until_n": examined_until_n,
                "total_batch_accepted": total_batch_accepted,
                "total_batch_drawn": total_batch_drawn,
                "haldane_rho_hat": haldane_rho,
                "haldane_condition": "conditional_on_non_truncated_completion",
                "empirical_run_acceptance_ratio": acc_ratio,
                "effective_cost_per_returned_sample": wall / max(1, samples_arr.shape[0]),
                "failed_batches": failed_batches,
            },
        )

    raise ValueError(
        f"Unknown strategy={strategy!r}; expected 'base', 'projection', or 'rejection'"
    )


def estimate_region_mass(base_draw_fn: Callable, cut_domain: CutDomain, n_samples: int, rng: np.random.Generator) -> Dict[str, Any]:
    """Estimate region mass with an independent fixed-size sample."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    draws = np.asarray(base_draw_fn(n_samples, rng))
    if len(draws) != n_samples:
        raise ValueError("base_draw_fn returned the wrong sample count")
    accepted = sum(bool(cut_domain.contains(x)) for x in draws)
    return {"rho_hat": accepted / n_samples, "n_samples": n_samples, "accepted_n": accepted}
