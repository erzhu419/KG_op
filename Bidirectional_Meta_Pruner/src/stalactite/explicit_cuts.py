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

import hashlib
import json
import math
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
from .calibration import (
    compute_binary_aggregate_score,
    evaluate_mixed_score,
    joint_thresholds,
)


def _canonical_float_hex(val: float) -> str:
    """Return canonical IEEE-754 hex string normalizing -0.0 -> +0.0."""
    f = float(val)
    if math.isnan(f):
        raise ValueError("Cannot canonicalize NaN in domain_signature")
    if f == 0.0:
        f = 0.0
    if math.isinf(f):
        return "+inf" if f > 0.0 else "-inf"
    return f.hex()


def _canonicalize_json_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, str, int)):
        return val
    if isinstance(val, (float, np.floating)):
        return _canonical_float_hex(float(val))
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.ndarray):
        return [_canonicalize_json_value(x) for x in val.tolist()]
    if isinstance(val, dict):
        return {str(k): _canonicalize_json_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if isinstance(val, (list, tuple)):
        return [_canonicalize_json_value(v) for v in val]
    return str(val)


def _canonicalize_linear_rows(
    A_ub: Optional[np.ndarray], b_ub: Optional[np.ndarray], tol: float = 1e-15
) -> List[List[Any]]:
    """Canonicalize linear inequalities A_ub x <= b_ub into scale-normalized sorted rows."""
    if A_ub is None or b_ub is None:
        return []
    A_arr = np.asarray(A_ub, dtype=np.float64)
    b_arr = np.asarray(b_ub, dtype=np.float64).ravel()
    if A_arr.ndim != 2 or A_arr.shape[0] == 0:
        return []
    if b_arr.shape[0] != A_arr.shape[0]:
        raise ValueError(f"A_ub rows {A_arr.shape[0]} != b_ub length {b_arr.shape[0]}")

    rows_set = set()
    rows_out: List[List[Any]] = []
    for r_idx in range(A_arr.shape[0]):
        row = A_arr[r_idx].copy()
        rhs = float(b_arr[r_idx])
        row[np.abs(row) <= tol] = 0.0
        scale = float(np.max(np.abs(row))) if row.size > 0 else 0.0
        if scale > 0.0:
            row = row / scale
            rhs = rhs / scale
        nz = [
            (int(c), _canonical_float_hex(float(row[c])))
            for c in range(row.size)
            if abs(float(row[c])) > tol
        ]
        if not nz and rhs >= -tol:
            continue
        key = (tuple(nz), _canonical_float_hex(rhs))
        if key not in rows_set:
            rows_set.add(key)
            rows_out.append([[[c, h] for c, h in nz], _canonical_float_hex(rhs)])

    rows_out.sort(key=lambda item: (item[0], item[1]))
    return rows_out


def compute_domain_signature(domain: CutDomain) -> Dict[str, Any]:
    """Compute canonical domain_signature (GPT-6 Pro Round-3 P1-2).

    Captures:
      1. context/coordinate semantics (instance_hash, dim, variable_types, semantic_coordinate_map)
      2. exact binary allowed sets B_j(C)
      3. actual clipped continuous bounds [lb_c, ub_c]
      4. canonical aggregate linear constraint rows A_ub x <= b_ub
    Two domains that export the exact same feasible set representation produce bit-identical
    signatures regardless of differing unclipped q_hat scalars or wrapper class names.
    """
    ctx = getattr(domain, "context", None)
    if ctx is None:
        raise ValueError(f"CutDomain {type(domain).__name__} lacks StructuredContext")

    ctx_sem = {
        "instance_hash": str(ctx.instance_hash),
        "dim": int(ctx.dim),
        "variable_types": [str(t) for t in ctx.variable_types.tolist()],
        "semantic_coordinate_map": _canonicalize_json_value(ctx.semantic_coordinate_map),
    }

    if isinstance(domain, UnionOfBoxesCutDomain):
        mode_sigs = [compute_domain_signature(m) for m in domain.modes]
        if len(mode_sigs) == 1:
            return mode_sigs[0]
        mode_sigs_sorted = sorted(
            mode_sigs,
            key=lambda s: json.dumps(s, sort_keys=True, separators=(",", ":")),
        )
        return {
            "signature_version": "bmp_domain_sig_v1",
            "is_union": True,
            "context_semantics": ctx_sem,
            "modes": mode_sigs_sorted,
        }

    spec = domain.export_solver_constraints()
    ctx_lb, ctx_ub = ctx.bounds
    lb = (
        np.asarray(spec["lb"], dtype=np.float64).ravel()
        if spec.get("lb") is not None
        else np.asarray(ctx_lb, dtype=np.float64).ravel()
    )
    ub = (
        np.asarray(spec["ub"], dtype=np.float64).ravel()
        if spec.get("ub") is not None
        else np.asarray(ctx_ub, dtype=np.float64).ravel()
    )

    bin_allowed_raw = spec.get("binary_allowed_sets", {})
    bin_allowed_canon: List[List[Any]] = []
    for j in sorted(int(x) for x in ctx.bin_indices.tolist()):
        if isinstance(bin_allowed_raw, dict) and j in bin_allowed_raw:
            allowed = sorted({int(b) for b in bin_allowed_raw[j]})
        else:
            allowed = [b for b in (0, 1) if lb[j] - 1e-9 <= b <= ub[j] + 1e-9]
        bin_allowed_canon.append([j, allowed])

    cont_bounds_canon: List[List[Any]] = []
    for c in sorted(int(x) for x in ctx.cont_indices.tolist()):
        c_lb = float(max(float(ctx_lb[c]), float(lb[c])))
        c_ub = float(min(float(ctx_ub[c]), float(ub[c])))
        cont_bounds_canon.append([c, _canonical_float_hex(c_lb), _canonical_float_hex(c_ub)])

    agg_rows = _canonicalize_linear_rows(spec.get("A_ub"), spec.get("b_ub"))

    return {
        "signature_version": "bmp_domain_sig_v1",
        "is_union": False,
        "context_semantics": ctx_sem,
        "binary_allowed_sets": bin_allowed_canon,
        "continuous_bounds": cont_bounds_canon,
        "aggregate_constraint_rows": agg_rows,
    }


def compute_domain_signature_hash(domain: CutDomain) -> str:
    """Return canonical SHA-256 hex digest of `compute_domain_signature(domain)`."""
    sig = compute_domain_signature(domain)
    canon = json.dumps(sig, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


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

    def domain_signature(self) -> Dict[str, Any]:
        return compute_domain_signature(self)

    def domain_signature_hash(self) -> str:
        return compute_domain_signature_hash(self)


_MONOTONE_NEAREST_UNION_STRATEGIES = frozenset(
    ("monotone_nearest_union", "relax_to_nearest_or_full", "relax_to_nearest")
)


def _nearest_binary_set(
    q_j: float, ctx_valid: Sequence[int], tie_tol: float = 1e-12
) -> List[int]:
    """Fixed nearest binary subset N_j(p_j) independent of q_hat (GPT-6 Pro §2 P1-A)."""
    valid = sorted({int(b) for b in ctx_valid})
    if len(valid) <= 1:
        return valid
    d0 = abs(0.0 - float(q_j))
    d1 = abs(1.0 - float(q_j))
    if abs(d0 - d1) <= tie_tol:
        return valid
    if d0 < d1:
        return [0] if 0 in valid else valid
    return [1] if 1 in valid else valid


def _nearest_int_interval(
    mu_val: float, max_int: int, tie_tol: float = 1e-12
) -> Tuple[int, int]:
    """Fixed nearest integer interval [l_N, u_N] in [0, max_int] independent of q_hat (GPT-6 Pro §2 P1-A)."""
    mu = float(mu_val)
    lo_n = max(0, min(int(max_int), int(math.floor(mu))))
    hi_n = max(0, min(int(max_int), int(math.ceil(mu))))
    d_lo = abs(mu - float(lo_n))
    d_hi = abs(float(hi_n) - mu)
    if d_lo < d_hi - tie_tol:
        return (lo_n, lo_n)
    if d_hi < d_lo - tie_tol:
        return (hi_n, hi_n)
    return (lo_n, hi_n)


def _union_int_interval(
    raw_lb: int, raw_ub: int, nearest_lb: int, nearest_ub: int
) -> Tuple[int, int]:
    """Monotone union hull of raw integer interval and fixed nearest interval [l_N, u_N]."""
    if raw_lb > raw_ub:
        return (int(nearest_lb), int(nearest_ub))
    return (int(min(raw_lb, nearest_lb)), int(max(raw_ub, nearest_ub)))


class MixedBoxCutDomain(CutDomain):
    """Axis-aligned continuous box + set-defined binary fixing B_j(C) (v1.2.1 §2.3).

    Explicitly handles q_b >= 1.0, 0.5 <= q_b < 1.0, and q_b < 0.5 where
    B_j(C) = {b in {0,1} : |b - q_hat_j(C)| <= q_b} can be EMPTY, flagging
    empty_binary_coords and applying a pre-registered deterministic monotone union rule
    A_bar(q) = A_raw(q) U N (GPT-6 Pro §2 P1-A).
    """

    VALID_EMPTY_FALLBACKS = (
        "monotone_nearest_union",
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
        empty_binary_fallback: str = "monotone_nearest_union",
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
            use_monotone_union = self.empty_binary_fallback in _MONOTONE_NEAREST_UNION_STRATEGIES
            for local_k, j_raw in enumerate(b_idx.tolist()):
                j = int(j_raw)
                raw_allowed = self.raw_binary_allowed_sets[j]
                ctx_valid = [
                    b
                    for b in (0, 1)
                    if self.ctx_lb[j] - 1e-9 <= b <= self.ctx_ub[j] + 1e-9
                ]
                q_j = float(self.q_prob_bin[local_k])
                if use_monotone_union:
                    # Strictly universal monotone union closure: A_bar(q) = A_raw(q) U N (P1-A)
                    nearest_set = _nearest_binary_set(q_j, ctx_valid)
                    self.binary_allowed_sets[j] = sorted(set(raw_allowed) | set(nearest_set))
                elif len(raw_allowed) > 0:
                    self.binary_allowed_sets[j] = list(raw_allowed)
                else:
                    # Legacy "relax_coord_to_full" (explicit opt-in only)
                    self.binary_allowed_sets[j] = list(ctx_valid)

            if c_idx.size > 0 and not np.isinf(self.q_c):
                eff_sigma = np.maximum(self.sigma_cont, self.scale_floor)
                half_w = self.q_c * eff_sigma
                raw_lb = np.maximum(self.ctx_lb[c_idx], self.mu_cont - half_w)
                raw_ub = np.minimum(self.ctx_ub[c_idx], self.mu_cont + half_w)
                for local_l, c_raw in enumerate(c_idx.tolist()):
                    col = int(c_raw)
                    clamped = float(
                        np.clip(
                            self.mu_cont[local_l],
                            self.ctx_lb[col],
                            self.ctx_ub[col],
                        )
                    )
                    if raw_lb[local_l] > raw_ub[local_l] + 1e-12:
                        self.empty_continuous_coords.append(col)
                        if self.empty_binary_fallback == "fallback_full_domain":
                            self.fell_back_to_full_domain = True
                        else:
                            raw_lb[local_l] = clamped
                            raw_ub[local_l] = clamped
                    elif raw_lb[local_l] > raw_ub[local_l]:
                        if use_monotone_union:
                            raw_lb[local_l] = clamped
                            raw_ub[local_l] = clamped
                        else:
                            mid = 0.5 * (raw_lb[local_l] + raw_ub[local_l])
                            raw_lb[local_l] = mid
                            raw_ub[local_l] = mid
                    elif use_monotone_union:
                        # Union hull with fixed nearest clamped point preserves universal monotonicity
                        raw_lb[local_l] = min(float(raw_lb[local_l]), clamped)
                        raw_ub[local_l] = max(float(raw_ub[local_l]), clamped)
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

    def domain_signature(self) -> Dict[str, Any]:
        return compute_domain_signature(self)

    def domain_signature_hash(self) -> str:
        return compute_domain_signature_hash(self)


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

    def domain_signature(self) -> Dict[str, Any]:
        return compute_domain_signature(self)

    def domain_signature_hash(self) -> str:
        return compute_domain_signature_hash(self)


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

    def domain_signature(self) -> Dict[str, Any]:
        return compute_domain_signature(self)

    def domain_signature_hash(self) -> str:
        return compute_domain_signature_hash(self)


class BinaryAggregateCutDomain(CutDomain):
    """Binary-only (Y) or Binary+Pair+Total (YA) single-witness jointly-calibrated CutDomain.

    Implements GPT-6 Pro Round-3 §4.2–4.3:
    - Never restricts continuous coordinates beyond physical context bounds (NO uncalibrated e-box!).
    - Single calibrated quantile q_hat governs individual binary sets B_j(C), disjoint public
      facility pair bounds L_p <= y_i + y_j <= U_p, and total cardinality L_T <= sum_j y_j <= U_T.
    - Monotone relaxation (`rebuild_with_q_hat(q_new)` for q_new >= q_hat) widens ALL individual
      and aggregate rows simultaneously; `q_hat = +inf` removes ALL learned constraints so
      `domain_signature()` matches `FullDomainCut(context)`.
    - Exports exact linear inequalities `A_ub, b_ub` for HiGHS MILP and computes exact binary
      combinatorial domain cardinality via 1D dynamic programming over disjoint pairs.
    """

    VALID_EMPTY_FALLBACKS = (
        "monotone_nearest_union",
        "relax_to_nearest_or_full",
        "relax_to_nearest",
        "fallback_full_domain",
        "relax_coord_to_full",
    )

    def __init__(
        self,
        context: StructuredContext,
        q_hat: float,
        q_prob_bin: np.ndarray,
        *,
        pairs: Sequence[Tuple[int, int]] = (),
        include_total: bool = False,
        s_ind: float = 1.0,
        s_pair: float = 1.0,
        s_total: float = 1.0,
        scale_floor: float = 1e-6,
        empty_binary_fallback: str = "monotone_nearest_union",
        protected_reference_rule: ProtectedReferenceRule = ProtectedReferenceRule.SET_EPSILON_NEAR_OPT,
        lipschitz_j: Optional[float] = None,
    ) -> None:
        if context.d_bin <= 0:
            raise ValueError("BinaryAggregateCutDomain requires context.d_bin > 0")
        if empty_binary_fallback not in self.VALID_EMPTY_FALLBACKS:
            raise ValueError(
                f"Unknown empty_binary_fallback={empty_binary_fallback!r}; "
                f"expected one of {self.VALID_EMPTY_FALLBACKS}"
            )
        if scale_floor <= 0.0 or s_ind <= 0.0 or s_pair <= 0.0 or s_total <= 0.0:
            raise ValueError("scale_floor, s_ind, s_pair, s_total must all be > 0")
        if math.isnan(float(q_hat)) or float(q_hat) < 0.0:
            raise ValueError(f"q_hat must be >= 0 or +inf, got {q_hat}")

        self.context = context
        self.q_hat = float(q_hat)
        self.include_total = bool(include_total)
        self.s_ind = float(s_ind)
        self.s_pair = float(s_pair)
        self.s_total = float(s_total)
        self.scale_floor = float(scale_floor)
        self.empty_binary_fallback = empty_binary_fallback
        self.protected_reference_rule = protected_reference_rule
        self.lipschitz_j = lipschitz_j
        self.geometry = CutGeometry.MIXED_INTEGER
        self.sampling_semantics = SamplingSemantics.REPAIRED_PUSHFORWARD

        ctx_lb, ctx_ub = context.bounds
        self.ctx_lb = np.asarray(ctx_lb, dtype=np.float64).copy()
        self.ctx_ub = np.asarray(ctx_ub, dtype=np.float64).copy()
        if self.ctx_lb.shape != (context.dim,) or self.ctx_ub.shape != (context.dim,):
            raise ValueError("context.bounds must match (context.dim,)")

        self.bin_indices = context.bin_indices.copy()
        self.cont_indices = context.cont_indices.copy()
        self.d_bin = int(self.bin_indices.size)
        self.q_prob_bin = _extract_subvector(
            q_prob_bin, self.bin_indices, context.dim, "q_prob_bin"
        )

        # Validate & store disjoint pairs in local binary index space 0..d_bin-1
        clean_pairs: List[Tuple[int, int]] = []
        seen_members: set[int] = set()
        for pair in pairs:
            i, j = int(pair[0]), int(pair[1])
            if not (0 <= i < self.d_bin and 0 <= j < self.d_bin and i != j):
                raise ValueError(f"Invalid pair {(i, j)} for d_bin={self.d_bin}")
            if i in seen_members or j in seen_members:
                raise ValueError(f"Pairs must be disjoint; duplicate facility in {(i, j)}")
            seen_members.add(i)
            seen_members.add(j)
            clean_pairs.append((min(i, j), max(i, j)))
        clean_pairs.sort()
        self.pairs: Tuple[Tuple[int, int], ...] = tuple(clean_pairs)

        eff_s_ind = max(self.s_ind, self.scale_floor)
        eff_s_pair = max(self.s_pair, self.scale_floor)
        eff_s_total = max(self.s_total, self.scale_floor)

        self.q_ind = float(np.inf) if math.isinf(self.q_hat) else float(self.q_hat * eff_s_ind)
        self.q_pair = float(np.inf) if math.isinf(self.q_hat) else float(self.q_hat * eff_s_pair)
        self.q_total = float(np.inf) if math.isinf(self.q_hat) else float(self.q_hat * eff_s_total)

        self.raw_binary_allowed_sets: Dict[int, List[int]] = {}
        self.binary_allowed_sets: Dict[int, List[int]] = {}
        self.empty_binary_coords: List[int] = []
        self.empty_aggregate_constraints: List[str] = []
        self.fell_back_to_full_domain: bool = bool(math.isinf(self.q_hat))

        # 1) Individual binary sets B_j(C)
        for local_k, j_raw in enumerate(self.bin_indices.tolist()):
            j = int(j_raw)
            ctx_valid = [
                b for b in (0, 1) if self.ctx_lb[j] - 1e-9 <= b <= self.ctx_ub[j] + 1e-9
            ]
            if not ctx_valid:
                raise ValueError(f"Binary coordinate {j} has no valid {{0,1}} in context bounds")
            q_j = float(self.q_prob_bin[local_k])
            if math.isinf(self.q_ind) or self.q_ind >= 1.0:
                raw_allowed = list(ctx_valid)
            else:
                raw_allowed = [
                    b for b in ctx_valid if abs(float(b) - q_j) <= self.q_ind + 1e-12
                ]
            self.raw_binary_allowed_sets[j] = list(raw_allowed)
            if len(raw_allowed) == 0:
                self.empty_binary_coords.append(j)

        self.had_empty_binary_sets: bool = len(self.empty_binary_coords) > 0
        self.fallback_applied: Optional[str] = (
            self.empty_binary_fallback if self.had_empty_binary_sets else None
        )

        # 2) Pair aggregate integer intervals [L_p, U_p]
        raw_pair_bounds: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for i_loc, j_loc in self.pairs:
            if math.isinf(self.q_hat):
                raw_pair_bounds[(i_loc, j_loc)] = (0, 2)
            else:
                mu_p = float(self.q_prob_bin[i_loc] + self.q_prob_bin[j_loc])
                lb_p = max(0, int(math.ceil(mu_p - self.q_pair - 1e-9)))
                ub_p = min(2, int(math.floor(mu_p + self.q_pair + 1e-9)))
                if lb_p > ub_p:
                    self.empty_aggregate_constraints.append(f"pair_{i_loc}_{j_loc}")
                raw_pair_bounds[(i_loc, j_loc)] = (lb_p, ub_p)

        # 3) Total cardinality integer interval [L_T, U_T]
        raw_total_bounds: Tuple[int, int] = (0, self.d_bin)
        if self.include_total and not math.isinf(self.q_hat):
            mu_t = float(np.sum(self.q_prob_bin))
            lb_t = max(0, int(math.ceil(mu_t - self.q_total - 1e-9)))
            ub_t = min(self.d_bin, int(math.floor(mu_t + self.q_total + 1e-9)))
            if lb_t > ub_t:
                self.empty_aggregate_constraints.append("total_cardinality")
            raw_total_bounds = (lb_t, ub_t)

        if (
            (self.had_empty_binary_sets or len(self.empty_aggregate_constraints) > 0)
            and self.empty_binary_fallback == "fallback_full_domain"
        ):
            self.fell_back_to_full_domain = True
            self.fallback_applied = "fallback_full_domain"

        # Continuous coordinates NEVER shrink beyond physical context bounds!
        self.lb_cut = self.ctx_lb.copy()
        self.ub_cut = self.ctx_ub.copy()
        self.pair_bounds: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.total_bounds: Tuple[int, int] = (0, self.d_bin)

        if self.fell_back_to_full_domain:
            for j_raw in self.bin_indices.tolist():
                j = int(j_raw)
                self.binary_allowed_sets[j] = [
                    b for b in (0, 1) if self.ctx_lb[j] - 1e-9 <= b <= self.ctx_ub[j] + 1e-9
                ]
            for pair in self.pairs:
                self.pair_bounds[pair] = (0, 2)
            self.total_bounds = (0, self.d_bin)
        else:
            use_monotone_union = self.empty_binary_fallback in _MONOTONE_NEAREST_UNION_STRATEGIES
            for local_k, j_raw in enumerate(self.bin_indices.tolist()):
                j = int(j_raw)
                raw_allowed = self.raw_binary_allowed_sets[j]
                ctx_valid = [
                    b for b in (0, 1) if self.ctx_lb[j] - 1e-9 <= b <= self.ctx_ub[j] + 1e-9
                ]
                q_j = float(self.q_prob_bin[local_k])
                if use_monotone_union:
                    # Strictly universal monotone union closure: A_bar(q) = A_raw(q) U N (P1-A)
                    nearest_set = _nearest_binary_set(q_j, ctx_valid)
                    self.binary_allowed_sets[j] = sorted(set(raw_allowed) | set(nearest_set))
                elif len(raw_allowed) > 0:
                    self.binary_allowed_sets[j] = list(raw_allowed)
                else:
                    self.binary_allowed_sets[j] = list(ctx_valid)

            for pair, (lb_p, ub_p) in raw_pair_bounds.items():
                if lb_p > ub_p:
                    self.fallback_applied = self.empty_binary_fallback
                if use_monotone_union:
                    mu_p = float(self.q_prob_bin[pair[0]] + self.q_prob_bin[pair[1]])
                    n_lb, n_ub = _nearest_int_interval(mu_p, 2)
                    self.pair_bounds[pair] = _union_int_interval(lb_p, ub_p, n_lb, n_ub)
                elif lb_p > ub_p:
                    self.pair_bounds[pair] = (0, 2)
                else:
                    self.pair_bounds[pair] = (lb_p, ub_p)

            lb_t, ub_t = raw_total_bounds
            if self.include_total:
                if lb_t > ub_t:
                    self.fallback_applied = self.empty_binary_fallback
                if use_monotone_union:
                    mu_t = float(np.sum(self.q_prob_bin))
                    n_lt, n_ut = _nearest_int_interval(mu_t, self.d_bin)
                    self.total_bounds = _union_int_interval(lb_t, ub_t, n_lt, n_ut)
                elif lb_t > ub_t:
                    self.total_bounds = (0, self.d_bin)
                else:
                    self.total_bounds = (lb_t, ub_t)
            else:
                self.total_bounds = (0, self.d_bin)

        for j, allowed in self.binary_allowed_sets.items():
            self.lb_cut[j] = float(min(allowed))
            self.ub_cut[j] = float(max(allowed))

        # Assemble exact non-trivial linear inequality rows A_ub x <= b_ub
        a_rows: List[np.ndarray] = []
        b_vals: List[float] = []
        if not self.fell_back_to_full_domain:
            for (i_loc, j_loc), (lb_p, ub_p) in sorted(self.pair_bounds.items()):
                col_i = int(self.bin_indices[i_loc])
                col_j = int(self.bin_indices[j_loc])
                if lb_p > 0:
                    r = np.zeros(self.context.dim, dtype=np.float64)
                    r[col_i] = -1.0
                    r[col_j] = -1.0
                    a_rows.append(r)
                    b_vals.append(float(-lb_p))
                if ub_p < 2:
                    r = np.zeros(self.context.dim, dtype=np.float64)
                    r[col_i] = 1.0
                    r[col_j] = 1.0
                    a_rows.append(r)
                    b_vals.append(float(ub_p))
            if self.include_total:
                lb_t, ub_t = self.total_bounds
                if lb_t > 0:
                    r = np.zeros(self.context.dim, dtype=np.float64)
                    r[self.bin_indices] = -1.0
                    a_rows.append(r)
                    b_vals.append(float(-lb_t))
                if ub_t < self.d_bin:
                    r = np.zeros(self.context.dim, dtype=np.float64)
                    r[self.bin_indices] = 1.0
                    a_rows.append(r)
                    b_vals.append(float(ub_t))

        if a_rows:
            self.A_ub: Optional[np.ndarray] = np.vstack(a_rows)
            self.b_ub: Optional[np.ndarray] = np.asarray(b_vals, dtype=np.float64)
        else:
            self.A_ub = None
            self.b_ub = None

        self._n_feasible_binary_patterns: int = self._count_feasible_binary_patterns()

    def _count_feasible_binary_patterns(self) -> int:
        """Exact count of feasible binary patterns y in R_y(C) via 1D DP over disjoint pairs."""
        # dp[s] = number of partial binary assignments with sum == s
        dp: Dict[int, int] = {0: 1}
        paired_locals: set[int] = set()
        for i_loc, j_loc in self.pairs:
            paired_locals.add(i_loc)
            paired_locals.add(j_loc)
            lb_p, ub_p = self.pair_bounds[(i_loc, j_loc)]
            col_i = int(self.bin_indices[i_loc])
            col_j = int(self.bin_indices[j_loc])
            sum_counts: Dict[int, int] = {}
            for bi in self.binary_allowed_sets[col_i]:
                for bj in self.binary_allowed_sets[col_j]:
                    s_ij = bi + bj
                    if lb_p <= s_ij <= ub_p:
                        sum_counts[s_ij] = sum_counts.get(s_ij, 0) + 1
            next_dp: Dict[int, int] = {}
            for prev_s, prev_c in dp.items():
                for add_s, add_c in sum_counts.items():
                    next_dp[prev_s + add_s] = next_dp.get(prev_s + add_s, 0) + prev_c * add_c
            dp = next_dp
            if not dp:
                return 0

        for loc in range(self.d_bin):
            if loc in paired_locals:
                continue
            col_k = int(self.bin_indices[loc])
            next_dp = {}
            for prev_s, prev_c in dp.items():
                for bk in self.binary_allowed_sets[col_k]:
                    next_dp[prev_s + bk] = next_dp.get(prev_s + bk, 0) + prev_c
            dp = next_dp
            if not dp:
                return 0

        lb_t, ub_t = self.total_bounds if self.include_total else (0, self.d_bin)
        return int(sum(cnt for s_val, cnt in dp.items() if lb_t <= s_val <= ub_t))

    def rebuild_with_q_hat(self, new_q_hat: float) -> "BinaryAggregateCutDomain":
        """Monotonically rebuild BinaryAggregateCutDomain widening ALL rows at new_q_hat."""
        return BinaryAggregateCutDomain(
            context=self.context,
            q_hat=float(new_q_hat),
            q_prob_bin=self.q_prob_bin.copy(),
            pairs=self.pairs,
            include_total=self.include_total,
            s_ind=self.s_ind,
            s_pair=self.s_pair,
            s_total=self.s_total,
            scale_floor=self.scale_floor,
            empty_binary_fallback=self.empty_binary_fallback,
            protected_reference_rule=self.protected_reference_rule,
            lipschitz_j=self.lipschitz_j,
        )

    def is_superset_of(self, other: CutDomain, tol: float = 1e-9) -> bool:
        """Exact geometric superset check self >= other on compatible contexts."""
        other_ctx = getattr(other, "context", None)
        if other_ctx is None:
            return False
        if (
            self.context.dim != other_ctx.dim
            or not np.array_equal(self.context.variable_types, other_ctx.variable_types)
            or self.context.instance_hash != other_ctx.instance_hash
            or self.context.semantic_coordinate_map != other_ctx.semantic_coordinate_map
        ):
            return False

        other_spec = other.export_solver_constraints()
        if self.cont_indices.size > 0:
            o_lb_raw = other_spec.get("lb")
            o_ub_raw = other_spec.get("ub")
            if o_lb_raw is not None and o_ub_raw is not None:
                o_lb_arr = np.asarray(o_lb_raw, dtype=np.float64).ravel()
                o_ub_arr = np.asarray(o_ub_raw, dtype=np.float64).ravel()
                if np.any(self.ctx_lb[self.cont_indices] > o_lb_arr[self.cont_indices] + tol):
                    return False
                if np.any(self.ctx_ub[self.cont_indices] < o_ub_arr[self.cont_indices] - tol):
                    return False
            else:
                o_ctx_lb, o_ctx_ub = other_ctx.bounds
                if np.any(self.ctx_lb[self.cont_indices] > np.asarray(o_ctx_lb)[self.cont_indices] + tol):
                    return False
                if np.any(self.ctx_ub[self.cont_indices] < np.asarray(o_ctx_ub)[self.cont_indices] - tol):
                    return False

        other_bin = other_spec.get("binary_allowed_sets")
        if other_bin is None:
            other_bin = other_spec.get("union_binary_allowed_sets", {})
        for j, self_allowed in self.binary_allowed_sets.items():
            o_allowed = other_bin.get(j, [0, 1])
            if not set(o_allowed).issubset(set(self_allowed)):
                return False

        if self.A_ub is None:
            return True

        if isinstance(other, BinaryAggregateCutDomain):
            for pair, (self_lb, self_ub) in self.pair_bounds.items():
                if self_lb <= 0 and self_ub >= 2:
                    continue
                o_lb, o_ub = other.pair_bounds.get(pair, (0, 2))
                if self_lb > o_lb or self_ub < o_ub:
                    return False
            if self.include_total:
                s_lt, s_ut = self.total_bounds
                if s_lt > 0 or s_ut < self.d_bin:
                    o_lt, o_ut = other.total_bounds if other.include_total else (0, self.d_bin)
                    if s_lt > o_lt or s_ut < o_ut:
                        return False
            return True

        return False

    def evaluate_score(self, x: np.ndarray) -> float:
        arr = np.asarray(x, dtype=np.float64).ravel()
        if arr.shape != (self.context.dim,):
            raise ValueError(f"Expected x of shape ({self.context.dim},), got {arr.shape}")
        return compute_binary_aggregate_score(
            arr[self.bin_indices],
            self.q_prob_bin,
            pairs=self.pairs,
            include_total=self.include_total,
            s_ind=self.s_ind,
            s_pair=self.s_pair,
            s_total=self.s_total,
            scale_floor=self.scale_floor,
        )

    def contains_binary(self, y_bin: np.ndarray, tol: float = 1e-9) -> bool:
        """Check whether binary vector y_bin (len d_bin) satisfies B_j(C) and all aggregate rows."""
        yb = np.asarray(y_bin, dtype=np.float64).ravel()
        if yb.shape != (self.d_bin,) or not np.all(np.isfinite(yb)):
            return False
        for local_k, j_raw in enumerate(self.bin_indices.tolist()):
            allowed = self.binary_allowed_sets[int(j_raw)]
            if min(abs(yb[local_k] - float(b)) for b in allowed) > tol:
                return False
        for (i_loc, j_loc), (lb_p, ub_p) in self.pair_bounds.items():
            s_p = float(yb[i_loc] + yb[j_loc])
            if s_p < float(lb_p) - tol or s_p > float(ub_p) + tol:
                return False
        if self.include_total:
            s_t = float(np.sum(yb))
            lb_t, ub_t = self.total_bounds
            if s_t < float(lb_t) - tol or s_t > float(ub_t) + tol:
                return False
        return True

    def contains(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        arr = np.asarray(x, dtype=np.float64).ravel()
        if arr.shape != (self.context.dim,) or not np.all(np.isfinite(arr)):
            return False
        if self.cont_indices.size > 0:
            if np.any(arr[self.cont_indices] < self.ctx_lb[self.cont_indices] - tol) or np.any(
                arr[self.cont_indices] > self.ctx_ub[self.cont_indices] + tol
            ):
                return False
        if not self.contains_binary(arr[self.bin_indices], tol=tol):
            return False
        if self.A_ub is not None and self.b_ub is not None:
            if np.any(self.A_ub @ arr > self.b_ub + tol):
                return False
        return True

    def project_continuous(self, x: np.ndarray) -> ProjectionResult:
        t0 = time.perf_counter()
        arr = np.asarray(x, dtype=np.float64).copy()
        if arr.shape != (self.context.dim,):
            raise ValueError(f"Expected shape ({self.context.dim},), got {arr.shape}")
        if self.cont_indices.size > 0:
            arr[self.cont_indices] = np.clip(
                arr[self.cont_indices],
                self.ctx_lb[self.cont_indices],
                self.ctx_ub[self.cont_indices],
            )
        return ProjectionResult(
            x_proj=arr,
            residual=0.0,
            iterations=1,
            status="exact",
            wall_sec=time.perf_counter() - t0,
        )

    def repair_discrete(self, x: np.ndarray, budget: float = 1.0) -> RepairResult:
        """Repair x onto B_j(C), pair bounds, and total cardinality bounds."""
        _ = budget
        t0 = time.perf_counter()
        arr = np.asarray(x, dtype=np.float64).ravel()
        if arr.shape != (self.context.dim,):
            raise ValueError(f"Expected shape ({self.context.dim},), got {arr.shape}")
        sol = arr.copy()
        if self.cont_indices.size > 0:
            sol[self.cont_indices] = np.clip(
                sol[self.cont_indices],
                self.ctx_lb[self.cont_indices],
                self.ctx_ub[self.cont_indices],
            )

        y_raw = arr[self.bin_indices]
        y_cur = np.zeros(self.d_bin, dtype=np.int64)
        free_mask = np.zeros(self.d_bin, dtype=bool)
        for loc, j_raw in enumerate(self.bin_indices.tolist()):
            allowed = self.binary_allowed_sets[int(j_raw)]
            free_mask[loc] = len(allowed) > 1
            best_b = min(allowed, key=lambda b: (abs(float(y_raw[loc]) - float(b)), b))
            y_cur[loc] = int(best_b)

        # Satisfy pair bounds greedily with minimum distance to raw y
        for (i_loc, j_loc), (lb_p, ub_p) in self.pair_bounds.items():
            col_i = int(self.bin_indices[i_loc])
            col_j = int(self.bin_indices[j_loc])
            best_pair: Optional[Tuple[int, int]] = None
            best_cost = math.inf
            for bi in self.binary_allowed_sets[col_i]:
                for bj in self.binary_allowed_sets[col_j]:
                    if lb_p <= bi + bj <= ub_p:
                        c_val = abs(float(y_raw[i_loc]) - float(bi)) + abs(
                            float(y_raw[j_loc]) - float(bj)
                        )
                        if c_val < best_cost - 1e-12:
                            best_cost = c_val
                            best_pair = (bi, bj)
            if best_pair is not None:
                y_cur[i_loc], y_cur[j_loc] = best_pair

        # Satisfy total cardinality bounds while preserving individual and pair bounds
        if self.include_total:
            lb_t, ub_t = self.total_bounds
            pair_of: Dict[int, Tuple[int, int]] = {}
            for pair in self.pairs:
                pair_of[pair[0]] = pair
                pair_of[pair[1]] = pair

            def _can_flip(loc: int, target_val: int) -> bool:
                if not free_mask[loc] or y_cur[loc] == target_val:
                    return False
                if loc in pair_of:
                    p = pair_of[loc]
                    other = p[1] if p[0] == loc else p[0]
                    new_sum = int(target_val + y_cur[other])
                    p_lb, p_ub = self.pair_bounds[p]
                    return p_lb <= new_sum <= p_ub
                return True

            while int(np.sum(y_cur)) < lb_t:
                cands = [loc for loc in range(self.d_bin) if _can_flip(loc, 1)]
                if not cands:
                    break
                pick = max(cands, key=lambda loc: (float(y_raw[loc]), float(self.q_prob_bin[loc])))
                y_cur[pick] = 1

            while int(np.sum(y_cur)) > ub_t:
                cands = [loc for loc in range(self.d_bin) if _can_flip(loc, 0)]
                if not cands:
                    break
                pick = min(cands, key=lambda loc: (float(y_raw[loc]), float(self.q_prob_bin[loc])))
                y_cur[pick] = 0

        sol[self.bin_indices] = y_cur.astype(np.float64)
        ok = bool(self.contains(sol, tol=1e-9))
        dist = float(np.linalg.norm(sol - arr))
        obj_delta = float(self.lipschitz_j) * dist if self.lipschitz_j is not None else None
        return RepairResult(
            solution=sol,
            status="feasible" if ok else "failed",
            distance_moved=dist,
            objective_delta_bound=obj_delta,
            wall_sec=time.perf_counter() - t0,
        )

    def sample(self, n: int, rng: np.random.Generator) -> SampleResult:
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        t0 = time.perf_counter()
        out = np.zeros((n, self.context.dim), dtype=np.float64)
        if n > 0:
            if self.cont_indices.size > 0:
                out[:, self.cont_indices] = rng.uniform(
                    self.ctx_lb[self.cont_indices],
                    self.ctx_ub[self.cont_indices],
                    size=(n, self.cont_indices.size),
                )
            raw_bin = rng.uniform(0.0, 1.0, size=(n, self.d_bin))
            out[:, self.bin_indices] = raw_bin
            for i in range(n):
                out[i] = self.repair_discrete(out[i]).solution
        return SampleResult(
            samples=out,
            sampling_semantics=SamplingSemantics.REPAIRED_PUSHFORWARD,
            wall_sec=time.perf_counter() - t0,
            accepted_ratio=1.0,
            metadata={
                "geometry": self.geometry.value,
                "n_aggregate_rows": int(0 if self.A_ub is None else self.A_ub.shape[0]),
            },
        )

    def export_solver_constraints(self) -> Dict[str, Any]:
        fixed = {
            j: allowed[0]
            for j, allowed in self.binary_allowed_sets.items()
            if len(allowed) == 1
        }
        has_any_pruning = (
            len(fixed) > 0
            or (self.A_ub is not None and self.A_ub.shape[0] > 0)
        )
        return {
            "geometry": self.geometry.value,
            "is_full_domain": bool(self.fell_back_to_full_domain or not has_any_pruning),
            "lb": self.lb_cut.copy(),
            "ub": self.ub_cut.copy(),
            "binary_allowed_sets": {j: list(v) for j, v in self.binary_allowed_sets.items()},
            "fixed_binaries": fixed,
            "empty_binary_coords": list(self.empty_binary_coords),
            "empty_aggregate_constraints": list(self.empty_aggregate_constraints),
            "fallback_applied": self.fallback_applied,
            "pairs": [list(p) for p in self.pairs],
            "pair_bounds": {f"{p[0]}_{p[1]}": list(b) for p, b in sorted(self.pair_bounds.items())},
            "include_total": self.include_total,
            "total_bounds": list(self.total_bounds),
            "A_ub": self.A_ub.copy() if self.A_ub is not None else None,
            "b_ub": self.b_ub.copy() if self.b_ub is not None else None,
        }

    def log_volume_and_fixing(self) -> Dict[str, float]:
        n_fixed = sum(1 for v in self.binary_allowed_sets.values() if len(v) == 1)
        n_rows = int(0 if self.A_ub is None else self.A_ub.shape[0])
        n_pair_active = sum(1 for (lp, up) in self.pair_bounds.values() if lp > 0 or up < 2)
        n_pair_at_least_one = sum(1 for (lp, _up) in self.pair_bounds.values() if lp >= 1)
        n_pair_exact_one = sum(1 for (lp, up) in self.pair_bounds.values() if lp == 1 and up == 1)
        n_pair_at_most_one = sum(1 for (_lp, up) in self.pair_bounds.values() if up <= 1)
        total_patterns = 1 << self.d_bin
        n_feas = self._n_feasible_binary_patterns
        comb_ratio = float(n_feas) / float(total_patterns) if total_patterns > 0 else 1.0
        log2_red = (
            float(self.d_bin) - math.log2(float(n_feas))
            if n_feas > 0
            else float(self.d_bin)
        )
        return {
            "log_volume_ratio": 0.0,  # Continuous box untouched (physical bounds only)
            "volume_ratio": 1.0,
            "binary_fixing_fraction": float(n_fixed) / float(self.d_bin),
            "n_fixed_binaries": float(n_fixed),
            "n_empty_binaries": float(len(self.empty_binary_coords)),
            "n_aggregate_rows": float(n_rows),
            "n_active_pair_constraints": float(n_pair_active),
            "n_pair_at_least_one": float(n_pair_at_least_one),
            "n_pair_exact_one": float(n_pair_exact_one),
            "n_pair_at_most_one": float(n_pair_at_most_one),
            "total_cardinality_lb": float(self.total_bounds[0]),
            "total_cardinality_ub": float(self.total_bounds[1]),
            "n_feasible_binary_patterns": float(n_feas),
            "binary_combinatorial_retention_ratio": comb_ratio,
            "binary_combinatorial_pruned_fraction": 1.0 - comb_ratio,
            "binary_combinatorial_log2_reduction": log2_red,
        }

    def domain_signature(self) -> Dict[str, Any]:
        return compute_domain_signature(self)

    def domain_signature_hash(self) -> str:
        return compute_domain_signature_hash(self)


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
