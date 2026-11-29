"""Monotone meta-region relaxation tracker and deterministic hard-cut authorization guard.

Implements v1.2.1 Theorem 3' §4.1–4.2 contracts:
- Freezes initial conformal region R_meta^(0) and permits ONLY monotone expansions
  R_meta^(k) >= R_meta^(k-1) >= R_meta^(0), preserving initial marginal retention
  >= 1 - delta_cut at zero extra delta_cut cost.
- Rejects any non-monotone shrinkage or online center/scale drift that fails subset inclusion.
- Enforces 4-state VerificationResult hard-exclusion guard: NOT_CERTIFIED, NUMERICAL_FAILURE,
  non-deterministic validity, or insufficient VerificationScope NEVER authorize hard cuts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from src.core.interfaces import (
    CutDomain,
    VerificationResult,
    VerificationScope,
)
from .explicit_cuts import (
    BinaryAggregateCutDomain,
    ContinuousPolytopeCutDomain,
    FullDomainCut,
    MixedBoxCutDomain,
    UnionOfBoxesCutDomain,
)


@dataclass(frozen=True)
class HardExclusionRecord:
    """Audit record for an authorized deterministic hard exclusion cut."""

    certificate_id: str
    target_scope: VerificationScope
    source_scope: VerificationScope
    excluded_point_or_pattern: Optional[np.ndarray]
    reason: str


def _mixed_box_is_subset(
    inner: MixedBoxCutDomain, outer: MixedBoxCutDomain, tol: float = 1e-9
) -> bool:
    if inner.context.dim != outer.context.dim:
        return False
    c_idx = inner.context.cont_indices
    if c_idx.size > 0:
        if np.any(outer.lb_cut[c_idx] > inner.lb_cut[c_idx] + tol):
            return False
        if np.any(outer.ub_cut[c_idx] < inner.ub_cut[c_idx] - tol):
            return False
    for j, inner_allowed in inner.binary_allowed_sets.items():
        outer_allowed = outer.binary_allowed_sets.get(j, [])
        if not set(inner_allowed).issubset(set(outer_allowed)):
            return False
    return True


def is_superset_domain(
    candidate_outer: CutDomain,
    reference_inner: CutDomain,
    anchor_points: Optional[Sequence[np.ndarray]] = None,
    tol: float = 1e-9,
) -> bool:
    """Verify exact geometric inclusion candidate_outer >= reference_inner plus anchor checks."""
    if anchor_points is not None:
        for pt in anchor_points:
            if reference_inner.contains(pt, tol=tol) and not candidate_outer.contains(
                pt, tol=tol
            ):
                return False

    if candidate_outer is reference_inner:
        return True

    inner_ctx = getattr(reference_inner, "context", None)
    outer_ctx = getattr(candidate_outer, "context", None)
    if inner_ctx is not None and outer_ctx is not None:
        if inner_ctx.dim != outer_ctx.dim:
            return False
        if not np.array_equal(inner_ctx.variable_types, outer_ctx.variable_types):
            return False
        if inner_ctx.instance_hash != outer_ctx.instance_hash:
            return False
        if inner_ctx.semantic_coordinate_map != outer_ctx.semantic_coordinate_map:
            return False

    if isinstance(candidate_outer, FullDomainCut):
        if inner_ctx is not None and outer_ctx is not None:
            in_lb, in_ub = inner_ctx.bounds
            if np.any(candidate_outer.lb > np.asarray(in_lb) + tol):
                return False
            if np.any(candidate_outer.ub < np.asarray(in_ub) - tol):
                return False
        return True

    if isinstance(reference_inner, FullDomainCut):
        # A proper sub-family domain covers FullDomainCut iff its bounds & binary sets match X(C)
        if isinstance(candidate_outer, BinaryAggregateCutDomain):
            return candidate_outer.is_superset_of(reference_inner, tol=tol)
        if isinstance(candidate_outer, MixedBoxCutDomain):
            c_idx = reference_inner.context.cont_indices
            if c_idx.size > 0:
                if np.any(candidate_outer.lb_cut[c_idx] > reference_inner.lb[c_idx] + tol):
                    return False
                if np.any(candidate_outer.ub_cut[c_idx] < reference_inner.ub[c_idx] - tol):
                    return False
            for j, ref_allowed in reference_inner.binary_allowed_sets.items():
                if not set(ref_allowed).issubset(
                    set(candidate_outer.binary_allowed_sets.get(j, []))
                ):
                    return False
            return True
        return False

    if isinstance(candidate_outer, BinaryAggregateCutDomain):
        return candidate_outer.is_superset_of(reference_inner, tol=tol)

    if isinstance(reference_inner, BinaryAggregateCutDomain) and isinstance(
        candidate_outer, MixedBoxCutDomain
    ):
        c_idx = reference_inner.context.cont_indices
        if c_idx.size > 0:
            if np.any(candidate_outer.lb_cut[c_idx] > reference_inner.ctx_lb[c_idx] + tol):
                return False
            if np.any(candidate_outer.ub_cut[c_idx] < reference_inner.ctx_ub[c_idx] - tol):
                return False
        for j, ref_allowed in reference_inner.binary_allowed_sets.items():
            if not set(ref_allowed).issubset(
                set(candidate_outer.binary_allowed_sets.get(j, []))
            ):
                return False
        return True

    if isinstance(reference_inner, MixedBoxCutDomain) and isinstance(
        candidate_outer, MixedBoxCutDomain
    ):
        return _mixed_box_is_subset(reference_inner, candidate_outer, tol=tol)

    if isinstance(reference_inner, MixedBoxCutDomain) and isinstance(
        candidate_outer, UnionOfBoxesCutDomain
    ):
        return any(
            _mixed_box_is_subset(reference_inner, mode, tol=tol)
            for mode in candidate_outer.modes
        )

    if isinstance(reference_inner, UnionOfBoxesCutDomain) and isinstance(
        candidate_outer, UnionOfBoxesCutDomain
    ):
        return all(
            any(_mixed_box_is_subset(in_mode, out_mode, tol=tol) for out_mode in candidate_outer.modes)
            for in_mode in reference_inner.modes
        )

    if isinstance(reference_inner, UnionOfBoxesCutDomain) and isinstance(
        candidate_outer, MixedBoxCutDomain
    ):
        return all(
            _mixed_box_is_subset(in_mode, candidate_outer, tol=tol)
            for in_mode in reference_inner.modes
        )

    if isinstance(reference_inner, ContinuousPolytopeCutDomain) and isinstance(
        candidate_outer, ContinuousPolytopeCutDomain
    ):
        if np.any(candidate_outer.lb > reference_inner.lb + tol):
            return False
        if np.any(candidate_outer.ub < reference_inner.ub - tol):
            return False
        if (
            candidate_outer.A_ub.shape == reference_inner.A_ub.shape
            and np.array_equal(candidate_outer.A_ub, reference_inner.A_ub)
        ):
            return bool(np.all(candidate_outer.b_ub >= reference_inner.b_ub - tol))
        return False

    return False


@dataclass
class MonotoneRegionTracker:
    """Enforces monotone expansion R_meta^(k) >= R_meta^(0) and deterministic hard-cut guards."""

    initial_domain: CutDomain
    initial_q_hat: float = float(np.inf)
    anchor_witnesses: List[np.ndarray] = field(default_factory=list)
    tol: float = 1e-9

    def __post_init__(self) -> None:
        self.current_domain: CutDomain = self.initial_domain
        self.current_q_hat: float = float(self.initial_q_hat)
        self.expansion_count: int = 0
        self.extra_delta_cut_spent: float = 0.0
        self.expansion_history: List[Dict[str, Any]] = []
        self.authorized_hard_exclusions: List[HardExclusionRecord] = []
        self.rejected_hard_exclusions: List[Dict[str, Any]] = []
        self._seed_characteristic_anchors(self.initial_domain)

    def _seed_characteristic_anchors(self, domain: CutDomain) -> None:
        """Record deterministic corner/center witnesses from domain to cross-check inclusion."""
        if isinstance(domain, MixedBoxCutDomain):
            pt_low = domain.lb_cut.copy()
            pt_high = domain.ub_cut.copy()
            for j, allowed in domain.binary_allowed_sets.items():
                pt_low[j] = float(min(allowed))
                pt_high[j] = float(max(allowed))
            self.register_anchor_points([pt_low, pt_high, 0.5 * (pt_low + pt_high)])
        elif isinstance(domain, BinaryAggregateCutDomain):
            anchors: List[np.ndarray] = []
            c_idx = domain.cont_indices
            b_idx = domain.bin_indices
            mid_pt = 0.5 * (domain.ctx_lb + domain.ctx_ub)
            mid_pt[b_idx] = domain.q_prob_bin
            low_pt = domain.ctx_lb.copy()
            low_pt[b_idx] = 0.0
            high_pt = domain.ctx_ub.copy()
            high_pt[b_idx] = 1.0
            for raw_cand in (mid_pt, low_pt, high_pt):
                rep = domain.repair_discrete(raw_cand)
                if rep.status == "feasible" and domain.contains(rep.solution, tol=self.tol):
                    if not any(np.allclose(rep.solution, old, atol=self.tol) for old in anchors):
                        anchors.append(rep.solution)
            if anchors:
                self.register_anchor_points(anchors)
        elif isinstance(domain, UnionOfBoxesCutDomain):
            for mode in domain.modes:
                self._seed_characteristic_anchors(mode)
        elif isinstance(domain, FullDomainCut):
            pt_low = domain.lb.copy()
            pt_high = domain.ub.copy()
            for j, allowed in domain.binary_allowed_sets.items():
                pt_low[j] = float(min(allowed))
                pt_high[j] = float(max(allowed))
            self.register_anchor_points([pt_low, pt_high])
        elif isinstance(domain, ContinuousPolytopeCutDomain):
            pr = domain.project_continuous(0.5 * (domain.lb + domain.ub))
            if domain.contains(pr.x_proj, tol=self.tol * 10.0):
                self.register_anchor_points([pr.x_proj])

    def register_anchor_points(self, points: Sequence[np.ndarray]) -> None:
        """Register additional points inside current_domain that must remain covered forever."""
        for p in points:
            arr = np.asarray(p, dtype=float).copy()
            if self.current_domain.contains(arr, tol=self.tol):
                self.anchor_witnesses.append(arr)

    def expand_to_domain(
        self,
        new_domain: CutDomain,
        new_q_hat: Optional[float] = None,
        reason: str = "monotone_expansion",
    ) -> CutDomain:
        """Update R_meta^(k) -> new_domain only if R_meta^(k+1) >= R_meta^(k) >= R_meta^(0)."""
        if new_q_hat is not None and float(new_q_hat) < self.current_q_hat - self.tol:
            raise ValueError(
                f"Non-monotone threshold update rejected: {new_q_hat} < {self.current_q_hat}"
            )
        if not is_superset_domain(
            new_domain, self.current_domain, self.anchor_witnesses, tol=self.tol
        ):
            raise ValueError(
                "Monotone invariant violated: candidate region does not contain current R_meta^(k)"
            )
        if not is_superset_domain(
            new_domain, self.initial_domain, self.anchor_witnesses, tol=self.tol
        ):
            raise ValueError(
                "Monotone invariant violated: candidate region does not contain initial R_meta^(0)"
            )

        prev_q = self.current_q_hat
        if new_q_hat is not None:
            self.current_q_hat = float(new_q_hat)
        self.current_domain = new_domain
        self.expansion_count += 1
        self._seed_characteristic_anchors(new_domain)
        self.expansion_history.append(
            {
                "step": self.expansion_count,
                "prev_q_hat": prev_q,
                "new_q_hat": self.current_q_hat,
                "new_geometry": new_domain.geometry.value,
                "reason": reason,
                "extra_delta_cut_spent": 0.0,
            }
        )
        return self.current_domain

    def widen_threshold(
        self, new_q_hat: float, reason: str = "threshold_widening"
    ) -> CutDomain:
        """Monotonically widen calibrated quantile q_hat (or fall back to FullDomainCut at +inf)."""
        nq = float(new_q_hat)
        if nq < self.current_q_hat - self.tol:
            raise ValueError(
                f"Cannot shrink q_hat from {self.current_q_hat} to {nq} in MonotoneRegionTracker"
            )
        ctx = getattr(self.current_domain, "context", None)
        if np.isinf(nq):
            if ctx is None:
                raise ValueError("Cannot construct FullDomainCut without StructuredContext")
            return self.expand_to_domain(
                FullDomainCut(
                    ctx,
                    protected_reference_rule=self.current_domain.protected_reference_rule,
                ),
                new_q_hat=float(np.inf),
                reason=reason,
            )

        if isinstance(self.current_domain, MixedBoxCutDomain):
            rebuilt = self.current_domain.rebuild_with_q_hat(nq)
            return self.expand_to_domain(rebuilt, new_q_hat=nq, reason=reason)
        if isinstance(self.current_domain, BinaryAggregateCutDomain):
            rebuilt_ba = self.current_domain.rebuild_with_q_hat(nq)
            return self.expand_to_domain(rebuilt_ba, new_q_hat=nq, reason=reason)
        if isinstance(self.current_domain, UnionOfBoxesCutDomain):
            rebuilt_u = self.current_domain.rebuild_with_q_hat(nq)
            return self.expand_to_domain(rebuilt_u, new_q_hat=nq, reason=reason)
        if isinstance(self.current_domain, FullDomainCut):
            return self.expand_to_domain(self.current_domain, new_q_hat=nq, reason=reason)

        raise TypeError(
            f"widen_threshold requires MixedBoxCutDomain, BinaryAggregateCutDomain, "
            f"UnionOfBoxesCutDomain, or FullDomainCut; got {type(self.current_domain)!r}"
        )

    def fallback_to_full_domain(self, reason: str = "full_domain_fallback") -> FullDomainCut:
        """Monotonically relax R_meta^(k) to the entire context domain X(C)."""
        ctx = getattr(self.current_domain, "context", None)
        if ctx is None:
            raise ValueError("Current domain has no StructuredContext for FullDomainCut")
        full_dom = FullDomainCut(
            ctx, protected_reference_rule=self.current_domain.protected_reference_rule
        )
        res = self.expand_to_domain(full_dom, new_q_hat=float(np.inf), reason=reason)
        assert isinstance(res, FullDomainCut)
        return res

    def try_add_hard_exclusion(
        self,
        verification_result: VerificationResult,
        target_scope: VerificationScope,
        excluded_point_or_pattern: Optional[np.ndarray] = None,
        reason: str = "",
        *,
        target_instance_hash: Optional[str] = None,
        region_contains_fn: Optional[Callable[..., bool]] = None,
        bin_indices: Optional[np.ndarray] = None,
    ) -> bool:
        """Authorize a hard exclusion cut ONLY when PROVEN_INFEASIBLE + DETERMINISTIC + provenance/scope ok."""
        ctx = getattr(self.current_domain, "context", None)
        domain_hash = getattr(ctx, "instance_hash", None) if ctx is not None else None
        if domain_hash is None and ctx is not None and isinstance(getattr(ctx, "metadata", None), dict):
            domain_hash = ctx.metadata.get("instance_hash")
        # Never allow caller-provided target_instance_hash to override a mismatching domain hash
        if domain_hash is not None and target_instance_hash is not None and target_instance_hash != domain_hash:
            eff_hash = "__instance_hash_conflict__"
        else:
            eff_hash = domain_hash if domain_hash is not None else target_instance_hash
        eff_bin_indices = (
            bin_indices
            if bin_indices is not None
            else (ctx.bin_indices if ctx is not None else None)
        )
        authorized = (
            excluded_point_or_pattern is not None
            and eff_hash != "__instance_hash_conflict__"
            and verification_result.authorizes_hard_exclusion(
                target_scope,
                target_instance_hash=eff_hash,
                target_subject=excluded_point_or_pattern,
                region_contains_fn=region_contains_fn,
                bin_indices=eff_bin_indices,
            )
        )
        if not authorized:
            self.rejected_hard_exclusions.append(
                {
                    "certificate_id": verification_result.certificate_id,
                    "decision": verification_result.decision.value,
                    "validity_kind": verification_result.validity_kind.value,
                    "source_scope": verification_result.scope.value,
                    "target_scope": target_scope.value,
                    "reason": reason or "unauthorized_by_4state_contract",
                }
            )
            return False

        pattern_copy = (
            np.asarray(excluded_point_or_pattern, dtype=float).copy()
            if excluded_point_or_pattern is not None
            else None
        )
        self.authorized_hard_exclusions.append(
            HardExclusionRecord(
                certificate_id=verification_result.certificate_id,
                target_scope=target_scope,
                source_scope=verification_result.scope,
                excluded_point_or_pattern=pattern_copy,
                reason=reason or "deterministic_proven_infeasible",
            )
        )
        return True

    def is_excluded_by_hard_cuts(
        self,
        x: np.ndarray,
        bin_indices: Optional[np.ndarray] = None,
        tol: float = 0.0,
    ) -> bool:
        """Check whether x exactly matches any authorized deterministic hard exclusion record.

        Point and binary-configuration certificates require exact finite coordinate equality
        (`np.array_equal`); neighborhood exclusion requires a region-level certificate.
        """
        _ = tol
        arr = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(arr)):
            return False
        for rec in self.authorized_hard_exclusions:
            if rec.excluded_point_or_pattern is None:
                continue
            pat = np.asarray(rec.excluded_point_or_pattern, dtype=float)
            if not np.all(np.isfinite(pat)):
                continue
            if rec.target_scope == VerificationScope.FULL_POINT:
                if pat.shape == arr.shape and bool(np.array_equal(arr, pat)):
                    return True
            elif rec.target_scope == VerificationScope.BINARY_CONFIGURATION:
                if bin_indices is not None and pat.size == bin_indices.size:
                    if bool(np.array_equal(arr[bin_indices], pat)):
                        return True
                elif pat.shape == arr.shape and bin_indices is not None:
                    if bool(np.array_equal(arr[bin_indices], pat[bin_indices])):
                        return True
        return False
