"""Frozen Dynamic Bidirectional Protocol, Exogenous Innovation Provenance, RegionBoundLedger,
Mandatory Static/Portfolio/NN Controls, and Spatial-Redistribution Active OOD Transform.

Implements GPT-6 Pro Round-4 Review §§4.1–4.6 & §§6.2–6.4:
- Frozen scorer `(S_0, p_0, scales, P(C), r_cut=0.01, q_0)` NEVER refitted online.
- Unified absolute deadline `D = t_0 + 30.0s` (learning cap `24.0s`, protected `B_0 = 6.0s`
  that learning NEVER borrows):
    - Epoch 0 (`0–4s`): initial generation -> LP completion (quota 4: 2 unfiltered probes + 2 in-region)
      -> restricted MILP (`region_epoch=0`).
    - Epoch 1 (`4–12s`): online update `Q_t` (`L2N.update_online` on verified feasible candidates,
      billed inside window) + monotone `q_t` check -> LP completion (quota 6: 2 unfiltered probes + 4 in-region)
      -> restricted MILP (`region_epoch=1`).
    - Epoch 2 (`12–24s`): second online update + monotone `q_t` check -> LP completion (quota 6:
      2 unfiltered probes + 4 in-region) -> restricted MILP (`region_epoch=2`).
    - Protected `B_0` (`24–30s`): independent full-domain HiGHS branch (ZERO learning warm-start,
      identical seed/init/6s budget across comparable arms) guaranteeing pathwise `J_out <= J_{B_0, actual}`.
- Cross-boundary expansion & annealing triggers (§4.3):
    - Verified feasible out-of-region probe improving current in-region incumbent by relative margin >= 1e-3:
      `q_{t+1} = max(q_t, S_0(C, y_probe))` via `MonotoneRegionTracker.widen_threshold`.
    - Prior epoch had NO >= 1e-3 relative improvement AND proposal rejection rate >= 75%:
      set `q_{t+1} = +inf` (`fallback_to_full_domain`), never tightening again.
    - ZERO access to `L_ref`, true optimum, ex-post regret, or confirmation labels inside online arms!
- Exogenous innovation vs generator state provenance (§4.4):
    - Deterministic seed `(target_id, archive_id, epoch, proposal_idx)` decoupled from mutable generator
      state; NEVER reuses pre-cached pre-update proposals.
    - Logs per proposal: `innovation_id, generator_state_hash, proposal_id, raw_candidate_hash,
      region_epoch, domain_signature`.
- Programmatic bound invalidation (`RegionBoundLedger`, §4.5):
    - Keys every lower bound by `(region_epoch, bound_scope)`.
    - On expansion `R_t -> R_{t+1}`, explicitly marks epoch `t`'s restricted lower bound INVALID for
      epoch `t+1` (raises `ValueError` if queried), carries forward old feasible incumbent as warm-start,
      preserves historical already-achieved `T_{stat,2%}` certificates, and allows `B_0`'s `global` lower
      bound across all epochs.
- Controls (§4.6 & §6.2):
    - `Dynamic-RQ`
    - `Epoch-Matched Static-RQ`
    - `Monolithic Static-RQ`
    - `Cut/Gen Portfolio` (12s Cut-Only + 12s Gen+LPComp + 6s protected B_0)
    - `Nearest-Context + LPComp` (train-archive retrieval + LPComp + full-domain MILP)
- Spatial-Redistribution Active OOD Transform (§6.3):
    - `apply_spatial_redistribution_ood(inst, target_id)` preserving exact total demand per scenario.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.benchmarks.track_a_2sp_cflp import (
    TrackACFLPInstance,
    build_structured_context,
    check_first_stage_residuals,
)
from src.benchmarks.track_a_phase1a_adapter import (
    exact_vector_hash,
    first_hit_from_events,
    solve_fixed_y_lp_completion,
    solve_milp_with_discovery,
)
from src.core.config import make_rng
from src.core.interfaces import CostBreakdown, CutDomain, StructuredContext
from src.stalactite.calibration import (
    compute_binary_aggregate_score,
    derive_public_facility_pairs,
)
from src.stalactite.explicit_cuts import (
    BinaryAggregateCutDomain,
    FullDomainCut,
    compute_domain_signature_hash,
)
from src.stalactite.monotone_relaxation import MonotoneRegionTracker
from src.stalagmite.l1_parametric_law import (
    canonical_item_permutation,
    extract_invariant_context_features,
)

# ---------------------------------------------------------------------------
# Frozen Round-5 / Phase 1B Protocol Constants (GPT-6 Pro §§4.2–4.3, 6.1–6.3)
# ---------------------------------------------------------------------------

TOTAL_HORIZON_SEC: float = 30.0
LEARNING_CAP_SEC: float = 24.0
PROTECTED_B0_SEC: float = 6.0
# Round-7A empirical cluster calibration (478 B_0-arm runs under node002/node004 load):
# HiGHS teardown overshoot past cutoff had median +0.103s, P99 +0.629s, max +0.870s.
# Setting 2.00s (learning work cutoff = 22.00s, >= 2.3x observed max) symmetrically across
# all four B_0-protected arms guarantees zero pre-B_0 24.0s boundary violations.
LEARNING_TEARDOWN_BUFFER_SEC: float = 2.00
FROZEN_EPOCH_WINDOWS: Tuple[Tuple[float, float], ...] = (
    (0.0, 4.0),
    (4.0, 12.0),
    (12.0, 24.0),
)
FROZEN_EPOCH_LP_QUOTAS: Tuple[int, ...] = (4, 6, 6)
FROZEN_EPOCH_UNFILTERED_PROBES: Tuple[int, ...] = (2, 2, 2)
IMPROVEMENT_REL_MARGIN: float = 1e-3
ANNEAL_REJECTION_THRESHOLD: float = 0.75
FROZEN_R_CUT: float = 0.01
FROZEN_R_TARGET: float = 0.02
FROZEN_MIP_REL_GAP: float = 1e-4
SPATIAL_OOD_N_REGIONS: int = 6
SPATIAL_OOD_IN_REGION_WEIGHT: float = 1.6
SPATIAL_OOD_OUT_REGION_WEIGHT: float = 0.88


def _det_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 31) - 1)


def _exog_seed(
    target_id: str,
    archive_id: str,
    epoch: int,
    proposal_idx: int,
    salt: str = "bmp_r5_exog_innov_v1",
) -> int:
    key = f"{salt}|{target_id}|{archive_id}|ep{int(epoch)}|p{int(proposal_idx)}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _censor_rel_time(rel_t: float, horizon_sec: float) -> float:
    if not math.isfinite(rel_t):
        return math.inf
    if rel_t > float(horizon_sec):
        return math.inf
    return max(0.0, float(rel_t))


def _mono_to_arm_rel(
    t_mono: Optional[float], t_arm0: float, deadline_mono: float, horizon_sec: float
) -> float:
    if t_mono is None:
        return math.inf
    tm = float(t_mono)
    if not math.isfinite(tm) or tm > float(deadline_mono):
        return math.inf
    return _censor_rel_time(tm - t_arm0, horizon_sec)


def compute_learning_work_cutoff(
    *,
    t_arm0: float,
    learning_cap_sec: float,
    teardown_buffer_sec: float = LEARNING_TEARDOWN_BUFFER_SEC,
) -> float:
    """Compute strict monotone final learning cutoff `learn_deadline - teardown_buffer_sec` (R5-2).

    NEVER relaxes back toward `learn_deadline` when remaining time is smaller than the buffer.
    All final-stage learning actions (generation, LP completion, online update, Epoch-2 MILP,
    Monolithic MILP, and Portfolio last MILP) share this single cutoff and skip starting new
    work once `now >= learning_work_cutoff - 0.01`.
    """
    learn_deadline = float(t_arm0) + float(learning_cap_sec)
    buf = max(0.0, float(teardown_buffer_sec))
    return float(learn_deadline - buf)


def _is_available_within_deadline(t_mono: Optional[float], deadline_mono: float) -> bool:
    if t_mono is None:
        return False
    tm = float(t_mono)
    return bool(math.isfinite(tm) and tm <= float(deadline_mono))


def _domain_is_effectively_full(domain: CutDomain, ctx: StructuredContext) -> bool:
    if isinstance(domain, FullDomainCut):
        return True
    full_sig = compute_domain_signature_hash(FullDomainCut(ctx))
    return compute_domain_signature_hash(domain) == full_sig


def _clone_generator_for_arm(generator: Any, instance_id: str) -> Any:
    """Deep-clone generator so online updates in Dynamic-RQ NEVER mutate frozen base models."""
    torch.set_num_threads(1)
    cloned = copy.deepcopy(generator)
    if hasattr(cloned, "reset_online"):
        cloned.reset_online(instance_id)
    return cloned


# ---------------------------------------------------------------------------
# 1. Spatial-Redistribution Active OOD Transform (GPT-6 Pro §6.3)
# ---------------------------------------------------------------------------


def select_spatial_ood_region(target_id: str, n_regions: int = SPATIAL_OOD_N_REGIONS) -> int:
    """Deterministically select region g = int(sha256(target_id).hexdigest(), 16) % n_regions."""
    if int(n_regions) <= 0:
        raise ValueError(f"n_regions must be >= 1, got {n_regions}")
    return int(hashlib.sha256(str(target_id).encode("utf-8")).hexdigest(), 16) % int(n_regions)


def apply_spatial_redistribution_ood(
    inst: TrackACFLPInstance,
    target_id: str,
    *,
    n_regions: int = SPATIAL_OOD_N_REGIONS,
    in_region_weight: float = SPATIAL_OOD_IN_REGION_WEIGHT,
    out_region_weight: float = SPATIAL_OOD_OUT_REGION_WEIGHT,
    override_instance_id: Optional[str] = None,
) -> TrackACFLPInstance:
    """GPT-6 Pro §6.3 Active Spatial-Redistribution OOD Transform with exact demand conservation.

    - Selects region `g = int(hashlib.sha256(target_id.encode()).hexdigest(), 16) % n_regions`.
    - Sets `w_j = 1.6` for customers `j` in region `g`, and `w_j = 0.88` for `j not in g`.
    - Renormalizes per scenario: `d'_sj = d_sj * w_j * (sum_k d_sk) / (sum_k d_sk * w_k)`.
    - Asserts exact total demand conservation per scenario (relative error <= 1e-11).
    """
    nr = int(n_regions)
    if nr <= 0:
        raise ValueError(f"n_regions must be >= 1, got {nr}")
    if inst.n_cust % nr != 0:
        raise ValueError(
            f"n_cust={inst.n_cust} must be divisible by n_regions={nr} for spatial OOD transform"
        )
    w_in = float(in_region_weight)
    w_out = float(out_region_weight)
    if not (math.isfinite(w_in) and math.isfinite(w_out) and w_in > 0.0 and w_out > 0.0):
        raise ValueError(f"Weights must be finite positive, got w_in={w_in}, w_out={w_out}")

    g = select_spatial_ood_region(target_id, n_regions=nr)
    cust_per_region = inst.n_cust // nr
    customer_region = np.repeat(np.arange(nr, dtype=np.int32), cust_per_region)
    weights = np.where(customer_region == g, w_in, w_out).astype(np.float64)

    orig_demands = np.asarray(inst.demands, dtype=np.float64)
    if orig_demands.shape != (inst.n_scen, inst.n_cust) or not np.all(np.isfinite(orig_demands)):
        raise ValueError("Instance demands must be finite with shape (n_scen, n_cust)")

    orig_totals = np.sum(orig_demands, axis=1, keepdims=True)  # (S, 1)
    weighted = orig_demands * weights[None, :]
    weighted_totals = np.sum(weighted, axis=1, keepdims=True)
    if np.any(weighted_totals <= 0.0):
        raise ValueError("Non-positive weighted scenario demand total encountered")

    new_demands = weighted * (orig_totals / weighted_totals)

    # Exact total demand conservation check per scenario
    new_totals = np.sum(new_demands, axis=1)
    abs_err = np.abs(new_totals - orig_totals.ravel())
    rel_err = abs_err / np.maximum(np.abs(orig_totals.ravel()), 1e-12)
    max_abs_err = float(np.max(abs_err))
    max_rel_err = float(np.max(rel_err))
    if not math.isfinite(max_rel_err) or max_rel_err > 1e-11:
        raise AssertionError(
            f"Spatial OOD total-demand conservation violated: max_rel_err={max_rel_err:.3e}"
        )

    new_meta = dict(inst.metadata or {})
    new_meta.update(
        {
            "ood_transform": "spatial_redistribution_v1",
            "ood_source_target_id": str(target_id),
            "ood_n_regions": nr,
            "ood_region_g": int(g),
            "ood_in_region_weight": w_in,
            "ood_out_region_weight": w_out,
            "ood_max_abs_total_demand_err": max_abs_err,
            "ood_max_rel_total_demand_err": max_rel_err,
            "ood_region_customer_indices": np.flatnonzero(customer_region == g).tolist(),
        }
    )

    out_id = override_instance_id or f"{inst.instance_id}_ood_spatial_g{g}"
    return TrackACFLPInstance(
        instance_id=out_id,
        n_fac=int(inst.n_fac),
        n_cust=int(inst.n_cust),
        n_scen=int(inst.n_scen),
        fixed_cost=inst.fixed_cost.copy(),
        expansion_cost=inst.expansion_cost.copy(),
        base_capacity=inst.base_capacity.copy(),
        max_expansion=inst.max_expansion.copy(),
        ship_cost=inst.ship_cost.copy(),
        demands=new_demands,
        scenario_probs=inst.scenario_probs.copy(),
        penalty_unmet=float(inst.penalty_unmet),
        facility_coords=inst.facility_coords.copy(),
        customer_coords=inst.customer_coords.copy(),
        metadata=new_meta,
    )


# ---------------------------------------------------------------------------
# 2. Frozen Scorer Spec & Protocol Config (GPT-6 Pro §§4.1–4.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DynamicProtocolConfig:
    """Frozen schedule and threshold parameters for Dynamic-RQ & static/portfolio controls."""

    total_horizon_sec: float = TOTAL_HORIZON_SEC
    learning_cap_sec: float = LEARNING_CAP_SEC
    b0_budget_sec: float = PROTECTED_B0_SEC
    epoch_windows: Tuple[Tuple[float, float], ...] = FROZEN_EPOCH_WINDOWS
    epoch_lp_quotas: Tuple[int, ...] = FROZEN_EPOCH_LP_QUOTAS
    epoch_unfiltered_probes: Tuple[int, ...] = FROZEN_EPOCH_UNFILTERED_PROBES
    max_rejection_draws_per_epoch: int = 64
    improvement_rel_margin: float = IMPROVEMENT_REL_MARGIN
    anneal_rejection_rate_threshold: float = ANNEAL_REJECTION_THRESHOLD
    r_cut: float = FROZEN_R_CUT
    r_target: float = FROZEN_R_TARGET
    mip_rel_gap: float = FROZEN_MIP_REL_GAP
    portfolio_cut_budget_sec: float = 12.0
    portfolio_gen_budget_sec: float = 12.0
    portfolio_gen_lp_quota: int = 16
    nn_lp_quota: int = 16
    teardown_buffer_sec: float = LEARNING_TEARDOWN_BUFFER_SEC

    def __post_init__(self) -> None:
        if self.total_horizon_sec <= 0.0:
            raise ValueError("total_horizon_sec must be > 0")
        if self.learning_cap_sec < 0.0 or self.b0_budget_sec < 0.0:
            raise ValueError("learning_cap_sec and b0_budget_sec must be >= 0")
        if not math.isfinite(self.teardown_buffer_sec) or self.teardown_buffer_sec < 0.0:
            raise ValueError("teardown_buffer_sec must be finite and >= 0")
        if self.learning_cap_sec + self.b0_budget_sec > self.total_horizon_sec + 1e-9:
            raise ValueError(
                f"learning_cap_sec ({self.learning_cap_sec}) + b0_budget_sec ({self.b0_budget_sec}) "
                f"exceeds total_horizon_sec ({self.total_horizon_sec})"
            )
        if not (
            len(self.epoch_windows)
            == len(self.epoch_lp_quotas)
            == len(self.epoch_unfiltered_probes)
        ) or len(self.epoch_windows) == 0:
            raise ValueError("Epoch windows, LP quotas, and probe counts must have equal positive length")
        prev_end = 0.0
        for (ws, we), q, p in zip(
            self.epoch_windows, self.epoch_lp_quotas, self.epoch_unfiltered_probes
        ):
            if ws < prev_end - 1e-12 or we <= ws:
                raise ValueError(f"Invalid epoch window ({ws}, {we}) following {prev_end}")
            if we > self.learning_cap_sec + 1e-9:
                raise ValueError(
                    f"Epoch window end {we} exceeds learning_cap_sec {self.learning_cap_sec} "
                    f"(learning MUST NOT borrow from protected B_0!)"
                )
            if p < 0 or q < p:
                raise ValueError(f"Require 0 <= unfiltered_probes ({p}) <= lp_quota ({q})")
            prev_end = we
        if self.portfolio_cut_budget_sec + self.portfolio_gen_budget_sec > self.learning_cap_sec + 1e-9:
            raise ValueError("Portfolio cut + gen budgets exceed learning_cap_sec")


class FrozenScorerSpec:
    """Immutable pre-search scorer `(S_0, p_0, scales, P(C), r_cut, q_0)`.

    Online search NEVER refits `p_0`, scales, or `P(C)`. The underlying probability array is
    marked read-only and fingerprinted via SHA-256 to guarantee immutability programmatically.
    """

    VALID_GEOMETRIES = ("Y", "YP", "YA")

    def __init__(
        self,
        *,
        geometry_tag: str,
        q_prob_bin: np.ndarray,
        pairs: Sequence[Tuple[int, int]] = (),
        include_total: bool = False,
        s_ind: float = 1.0,
        s_pair: float = 1.0,
        s_total: float = 1.0,
        q_0: float = float(np.inf),
        r_cut: float = FROZEN_R_CUT,
        r_target: float = FROZEN_R_TARGET,
    ) -> None:
        tag = str(geometry_tag).upper()
        if tag not in self.VALID_GEOMETRIES:
            raise ValueError(f"geometry_tag must be in {self.VALID_GEOMETRIES}, got {geometry_tag!r}")
        qp = np.ascontiguousarray(np.asarray(q_prob_bin, dtype=np.float64).ravel().copy())
        if qp.size == 0 or not np.all(np.isfinite(qp)):
            raise ValueError("q_prob_bin must be non-empty and finite")
        qp.setflags(write=False)

        self._geometry_tag = tag
        self._q_prob_bin = qp
        self._pairs: Tuple[Tuple[int, int], ...] = (
            () if tag == "Y" else tuple(sorted((min(int(a), int(b)), max(int(a), int(b))) for a, b in pairs))
        )
        self._include_total = bool(include_total) if tag == "YA" else False
        self._s_ind = float(1.0 if tag == "Y" else s_ind)
        self._s_pair = float(1.0 if tag == "Y" else s_pair)
        self._s_total = float(1.0 if tag != "YA" else s_total)
        self._q_0 = float(q_0)
        self._r_cut = float(r_cut)
        self._r_target = float(r_target)
        self._fingerprint = self._compute_fingerprint()

    @classmethod
    def from_l1_and_geometry(
        cls,
        *,
        geometry_tag: str,
        inst: TrackACFLPInstance,
        ctx: StructuredContext,
        l1_model: Any,
        q_0: float,
        s_ind: float = 1.0,
        s_pair: float = 1.0,
        s_total: float = 1.0,
        r_cut: float = FROZEN_R_CUT,
        r_target: float = FROZEN_R_TARGET,
    ) -> "FrozenScorerSpec":
        tag = str(geometry_tag).upper()
        st = l1_model.predict_marginal_stats(ctx)
        pairs = () if tag == "Y" else derive_public_facility_pairs(facility_coords=inst.facility_coords)
        return cls(
            geometry_tag=tag,
            q_prob_bin=np.asarray(st["bin_prob"], dtype=np.float64),
            pairs=pairs,
            include_total=(tag == "YA"),
            s_ind=1.0 if tag == "Y" else float(s_ind),
            s_pair=1.0 if tag == "Y" else float(s_pair),
            s_total=1.0 if tag != "YA" else float(s_total),
            q_0=float(q_0),
            r_cut=float(r_cut),
            r_target=float(r_target),
        )

    @property
    def geometry_tag(self) -> str:
        return self._geometry_tag

    @property
    def q_prob_bin(self) -> np.ndarray:
        return self._q_prob_bin

    @property
    def pairs(self) -> Tuple[Tuple[int, int], ...]:
        return self._pairs

    @property
    def include_total(self) -> bool:
        return self._include_total

    @property
    def s_ind(self) -> float:
        return self._s_ind

    @property
    def s_pair(self) -> float:
        return self._s_pair

    @property
    def s_total(self) -> float:
        return self._s_total

    @property
    def q_0(self) -> float:
        return self._q_0

    @property
    def r_cut(self) -> float:
        return self._r_cut

    @property
    def r_target(self) -> float:
        return self._r_target

    def _compute_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self._geometry_tag.encode("utf-8"))
        h.update(self._q_prob_bin.tobytes())
        h.update(repr(self._pairs).encode("utf-8"))
        h.update(
            repr(
                (
                    self._include_total,
                    self._s_ind,
                    self._s_pair,
                    self._s_total,
                    "inf" if math.isinf(self._q_0) else round(self._q_0, 12),
                    round(self._r_cut, 12),
                    round(self._r_target, 12),
                )
            ).encode("utf-8")
        )
        return h.hexdigest()[:24]

    def fingerprint(self) -> str:
        cur = self._compute_fingerprint()
        if cur != self._fingerprint:
            raise RuntimeError("FrozenScorerSpec mutated during online search!")
        return cur

    def evaluate_score(self, y_or_x: np.ndarray) -> float:
        arr = np.asarray(y_or_x, dtype=np.float64).ravel()
        d_bin = int(self._q_prob_bin.size)
        y_bin = arr[:d_bin] if arr.size >= d_bin else arr
        return compute_binary_aggregate_score(
            y_bin,
            self._q_prob_bin,
            pairs=self._pairs,
            include_total=self._include_total,
            s_ind=self._s_ind,
            s_pair=self._s_pair,
            s_total=self._s_total,
        )

    def build_domain(
        self, context: StructuredContext, q_hat: Optional[float] = None
    ) -> BinaryAggregateCutDomain:
        eff_q = self._q_0 if q_hat is None else float(q_hat)
        return BinaryAggregateCutDomain(
            context=context,
            q_hat=eff_q,
            q_prob_bin=self._q_prob_bin.copy(),
            pairs=self._pairs,
            include_total=self._include_total,
            s_ind=self._s_ind,
            s_pair=self._s_pair,
            s_total=self._s_total,
            empty_binary_fallback="monotone_nearest_union",
        )


# ---------------------------------------------------------------------------
# 3. Programmatic Bound Invalidation: RegionBoundLedger (GPT-6 Pro §4.5)
# ---------------------------------------------------------------------------


@dataclass
class BoundEntry:
    region_epoch: int
    bound_scope: str  # "restricted_epoch" | "global"
    dual_bound: float
    domain_signature_hash: str
    source: str
    is_active: bool = True
    invalidated_by_epoch: Optional[int] = None
    invalidation_reason: Optional[str] = None


@dataclass(frozen=True)
class HistoricalCertificateRecord:
    cert_kind: str  # "stat_target" | "global_2pct"
    region_epoch: int
    bound_scope: str
    domain_signature_hash: str
    achieved_primal_U: float
    achieved_dual_L: float
    t_cert_rel_sec: float
    r_cut: float
    r_target: float


class RegionBoundLedger:
    """Enforces GPT-6 Pro §4.5 bound-scope safety across monotone region expansions.

    - Every lower bound is keyed by `(region_epoch, bound_scope)`.
    - On expansion `R_t -> R_{t+1}`, epoch `t` (and all earlier restricted epochs) are marked
      explicitly INVALID for `bound_scope == "restricted_epoch"`. Querying an invalidated or
      mismatched restricted lower bound raises `ValueError` programmatically!
    - Carries forward old feasible incumbent as warm-start across expansions (`R_{t+1} >= R_t`).
    - Preserves historical already-achieved `T_{stat,2%}` certificates.
    - Allows `B_0` / full-domain `global` lower bounds across ALL epochs.
    """

    VALID_SCOPES = ("restricted_epoch", "global")

    def __init__(self) -> None:
        self.current_epoch: int = 0
        self.epoch_meta: Dict[int, Dict[str, Any]] = {}
        self.bounds: Dict[Tuple[int, str], BoundEntry] = {}
        self.invalidated_epochs: Dict[int, Dict[str, Any]] = {}
        self.expansion_events: List[Dict[str, Any]] = []
        self.historical_stat_certificates: List[HistoricalCertificateRecord] = []
        self.global_certificates: List[HistoricalCertificateRecord] = []
        self.best_incumbent_x: Optional[np.ndarray] = None
        self.best_incumbent_obj: float = math.inf
        self.best_incumbent_epoch: Optional[int] = None
        self.best_incumbent_source: Optional[str] = None

    def register_epoch(
        self,
        region_epoch: int,
        domain_signature_hash: str,
        q_hat: float,
        is_full_domain: bool,
    ) -> None:
        ep = int(region_epoch)
        self.epoch_meta[ep] = {
            "region_epoch": ep,
            "domain_signature_hash": str(domain_signature_hash),
            "q_hat": float(q_hat),
            "is_full_domain": bool(is_full_domain),
        }
        self.current_epoch = max(self.current_epoch, ep)

    def update_incumbent(
        self,
        x: Optional[np.ndarray],
        obj: float,
        *,
        region_epoch: int,
        source: str,
    ) -> bool:
        if x is None or not math.isfinite(float(obj)):
            return False
        if float(obj) < self.best_incumbent_obj - 1e-9:
            self.best_incumbent_x = np.asarray(x, dtype=np.float64).ravel().copy()
            self.best_incumbent_obj = float(obj)
            self.best_incumbent_epoch = int(region_epoch)
            self.best_incumbent_source = str(source)
            return True
        return False

    def record_lower_bound(
        self,
        region_epoch: int,
        bound_scope: str,
        dual_bound: float,
        *,
        domain_signature_hash: str,
        source: str = "milp",
    ) -> None:
        scope = str(bound_scope)
        if scope not in self.VALID_SCOPES:
            raise ValueError(f"bound_scope must be in {self.VALID_SCOPES}, got {bound_scope!r}")
        ep = int(region_epoch)
        db = float(dual_bound)
        if not math.isfinite(db) or abs(db) > 1e18:
            return
        if scope == "restricted_epoch" and ep in self.invalidated_epochs:
            raise ValueError(
                f"Cannot record restricted_epoch lower bound into already-invalidated epoch={ep}"
            )
        key = (ep, scope)
        existing = self.bounds.get(key)
        if existing is not None and existing.domain_signature_hash == str(domain_signature_hash):
            if db > existing.dual_bound:
                existing.dual_bound = db
                existing.source = str(source)
        else:
            self.bounds[key] = BoundEntry(
                region_epoch=ep,
                bound_scope=scope,
                dual_bound=db,
                domain_signature_hash=str(domain_signature_hash),
                source=str(source),
                is_active=True,
            )

    def on_region_expansion(
        self,
        *,
        old_epoch: int,
        new_epoch: int,
        new_domain_signature_hash: str,
        new_q_hat: float,
        new_is_full_domain: bool,
        reason: str,
    ) -> Dict[str, Any]:
        old_ep = int(old_epoch)
        new_ep = int(new_epoch)
        if new_ep <= old_ep:
            raise ValueError(f"new_epoch ({new_ep}) must be strictly greater than old_epoch ({old_ep})")

        invalidated_now: List[int] = []
        # Invalidate old_ep and any earlier epochs for restricted_epoch lower bounds!
        all_prior_epochs = set(self.epoch_meta.keys()) | {old_ep}
        for ep in sorted(all_prior_epochs):
            if ep < new_ep:
                if ep not in self.invalidated_epochs:
                    self.invalidated_epochs[ep] = {
                        "invalidated_by_epoch": new_ep,
                        "reason": str(reason),
                    }
                    invalidated_now.append(ep)
                key = (ep, "restricted_epoch")
                if key in self.bounds:
                    self.bounds[key].is_active = False
                    self.bounds[key].invalidated_by_epoch = new_ep
                    self.bounds[key].invalidation_reason = str(reason)

        self.register_epoch(new_ep, new_domain_signature_hash, new_q_hat, new_is_full_domain)
        event = {
            "old_epoch": old_ep,
            "new_epoch": new_ep,
            "new_domain_signature_hash": str(new_domain_signature_hash),
            "new_q_hat": float(new_q_hat) if math.isfinite(new_q_hat) else "+inf",
            "new_is_full_domain": bool(new_is_full_domain),
            "reason": str(reason),
            "invalidated_restricted_epochs": invalidated_now,
            "carried_warmstart_obj": (
                self.best_incumbent_obj if math.isfinite(self.best_incumbent_obj) else "+inf"
            ),
            "preserved_historical_stat_certs": len(self.historical_stat_certificates),
        }
        self.expansion_events.append(event)
        return event

    def get_bound(
        self,
        source_epoch: int,
        bound_scope: str,
        *,
        query_epoch: Optional[int] = None,
    ) -> float:
        """Retrieve a lower bound keyed by `(source_epoch, bound_scope)` for `query_epoch`.

        Raises `ValueError` if a `restricted_epoch` bound was invalidated by a region expansion
        or if queried for a different `query_epoch`! Always allows `global` bounds across epochs.
        """
        scope = str(bound_scope)
        if scope not in self.VALID_SCOPES:
            raise ValueError(f"Unknown bound_scope={bound_scope!r}")
        src_ep = int(source_epoch)
        q_ep = self.current_epoch if query_epoch is None else int(query_epoch)
        key = (src_ep, scope)

        if scope == "restricted_epoch":
            if src_ep in self.invalidated_epochs:
                inv = self.invalidated_epochs[src_ep]
                raise ValueError(
                    f"Restricted lower bound for region_epoch={src_ep} is INVALID for "
                    f"query_epoch={q_ep}: invalidated by expansion to epoch "
                    f"{inv['invalidated_by_epoch']} ({inv['reason']})."
                )
            if src_ep != q_ep:
                # Only allow same-epoch or identical domain signature if never expanded
                src_sig = self.epoch_meta.get(src_ep, {}).get("domain_signature_hash")
                q_sig = self.epoch_meta.get(q_ep, {}).get("domain_signature_hash")
                if src_sig is None or q_sig is None or src_sig != q_sig:
                    raise ValueError(
                        f"Restricted lower bound from region_epoch={src_ep} cannot be used "
                        f"for different region_epoch={q_ep} (domain mismatch or expansion)."
                    )
            if key not in self.bounds:
                raise KeyError(f"No lower bound recorded for key={key}")
            entry = self.bounds[key]
            if not entry.is_active:
                raise ValueError(
                    f"Restricted lower bound for region_epoch={src_ep} is marked inactive."
                )
            return float(entry.dual_bound)

        # scope == "global": valid across ALL epochs!
        if key not in self.bounds:
            raise KeyError(f"No global lower bound recorded for key={key}")
        return float(self.bounds[key].dual_bound)

    def best_valid_lower_bound(
        self, query_epoch: Optional[int] = None
    ) -> Tuple[float, Optional[str], Optional[int]]:
        """Return `(best_L, bound_scope, source_epoch)` using ONLY valid bounds for `query_epoch`."""
        q_ep = self.current_epoch if query_epoch is None else int(query_epoch)
        best_l = -math.inf
        best_scope: Optional[str] = None
        best_src: Optional[int] = None

        for (src_ep, scope), entry in self.bounds.items():
            if scope == "global":
                if entry.dual_bound > best_l:
                    best_l = float(entry.dual_bound)
                    best_scope = "global"
                    best_src = src_ep
            elif scope == "restricted_epoch":
                if src_ep in self.invalidated_epochs or not entry.is_active:
                    continue
                if src_ep == q_ep:
                    if entry.dual_bound > best_l:
                        best_l = float(entry.dual_bound)
                        best_scope = "restricted_epoch"
                        best_src = src_ep
        return best_l, best_scope, best_src

    def record_stat_certificate(
        self,
        *,
        region_epoch: int,
        bound_scope: str,
        domain_signature_hash: str,
        achieved_primal_U: float,
        achieved_dual_L: float,
        t_cert_rel_sec: float,
        r_cut: float,
        r_target: float,
    ) -> HistoricalCertificateRecord:
        """Record an achieved `T_{stat,2%}` certificate (preserved even across later expansions)."""
        ep = int(region_epoch)
        scope = str(bound_scope)
        if scope == "restricted_epoch" and ep in self.invalidated_epochs:
            raise ValueError(
                f"Cannot establish new restricted stat certificate on already-invalidated epoch={ep}"
            )
        u_val = float(achieved_primal_U)
        l_val = float(achieved_dual_L)
        if not (math.isfinite(u_val) and math.isfinite(l_val) and l_val >= 0.0):
            raise ValueError(f"Invalid bounds for certificate: U={u_val}, L={l_val}")
        ratio = (1.0 + float(r_target)) / (1.0 + float(r_cut)) if scope == "restricted_epoch" else (1.0 + float(r_target))
        if u_val > ratio * l_val + 1e-9:
            raise ValueError(
                f"Bounds U={u_val}, L={l_val} do not satisfy stat target ratio={ratio:.8f}"
            )
        rec = HistoricalCertificateRecord(
            cert_kind="stat_target",
            region_epoch=ep,
            bound_scope=scope,
            domain_signature_hash=str(domain_signature_hash),
            achieved_primal_U=u_val,
            achieved_dual_L=l_val,
            t_cert_rel_sec=float(t_cert_rel_sec),
            r_cut=float(r_cut),
            r_target=float(r_target),
        )
        self.historical_stat_certificates.append(rec)
        return rec

    def record_global_certificate(
        self,
        *,
        region_epoch: int,
        domain_signature_hash: str,
        achieved_primal_U: float,
        achieved_dual_L: float,
        t_cert_rel_sec: float,
        r_target: float = FROZEN_R_TARGET,
    ) -> HistoricalCertificateRecord:
        u_val = float(achieved_primal_U)
        l_val = float(achieved_dual_L)
        if not (math.isfinite(u_val) and math.isfinite(l_val) and l_val >= 0.0):
            raise ValueError(f"Invalid bounds for global certificate: U={u_val}, L={l_val}")
        if u_val > (1.0 + float(r_target)) * l_val + 1e-9:
            raise ValueError(
                f"Bounds U={u_val}, L={l_val} do not satisfy global target 1+{r_target}"
            )
        rec = HistoricalCertificateRecord(
            cert_kind="global_2pct",
            region_epoch=int(region_epoch),
            bound_scope="global",
            domain_signature_hash=str(domain_signature_hash),
            achieved_primal_U=u_val,
            achieved_dual_L=l_val,
            t_cert_rel_sec=float(t_cert_rel_sec),
            r_cut=0.0,
            r_target=float(r_target),
        )
        self.global_certificates.append(rec)
        return rec

    def earliest_stat_certificate(self) -> Optional[HistoricalCertificateRecord]:
        if not self.historical_stat_certificates:
            return None
        return min(self.historical_stat_certificates, key=lambda r: r.t_cert_rel_sec)

    def earliest_global_certificate(self) -> Optional[HistoricalCertificateRecord]:
        if not self.global_certificates:
            return None
        return min(self.global_certificates, key=lambda r: r.t_cert_rel_sec)

    def export_audit(self) -> Dict[str, Any]:
        return {
            "current_epoch": int(self.current_epoch),
            "invalidated_restricted_epochs": {
                str(k): dict(v) for k, v in sorted(self.invalidated_epochs.items())
            },
            "expansion_events": list(self.expansion_events),
            "recorded_bounds": [
                {
                    "region_epoch": int(e.region_epoch),
                    "bound_scope": str(e.bound_scope),
                    "dual_bound": float(e.dual_bound),
                    "domain_signature_hash": str(e.domain_signature_hash),
                    "source": str(e.source),
                    "is_active": bool(e.is_active),
                    "invalidated_by_epoch": e.invalidated_by_epoch,
                    "invalidation_reason": e.invalidation_reason,
                }
                for (_, _), e in sorted(self.bounds.items())
            ],
            "historical_stat_certificates": [
                {
                    "region_epoch": int(c.region_epoch),
                    "bound_scope": str(c.bound_scope),
                    "domain_signature_hash": str(c.domain_signature_hash),
                    "achieved_primal_U": float(c.achieved_primal_U),
                    "achieved_dual_L": float(c.achieved_dual_L),
                    "t_cert_rel_sec": float(c.t_cert_rel_sec),
                    "r_cut": float(c.r_cut),
                    "r_target": float(c.r_target),
                }
                for c in self.historical_stat_certificates
            ],
            "global_certificates": [
                {
                    "region_epoch": int(c.region_epoch),
                    "bound_scope": str(c.bound_scope),
                    "domain_signature_hash": str(c.domain_signature_hash),
                    "achieved_primal_U": float(c.achieved_primal_U),
                    "achieved_dual_L": float(c.achieved_dual_L),
                    "t_cert_rel_sec": float(c.t_cert_rel_sec),
                    "r_target": float(c.r_target),
                }
                for c in self.global_certificates
            ],
        }


# ---------------------------------------------------------------------------
# 4. Exogenous Innovation vs Mutable Generator State Provenance (§4.4)
# ---------------------------------------------------------------------------


def compute_generator_state_hash(generator: Any, context: StructuredContext) -> str:
    """Compute exact SHA-256 fingerprint of live generator state for `context.instance_id`.

    Captures BOTH frozen base weights/statistics AND live mutable online adapter state
    (`_online_adapters[context.instance_id]`), so `update_online` immediately mutates the hash.
    """
    h = hashlib.sha256()
    h.update(type(generator).__name__.encode("utf-8"))
    h.update(str(getattr(generator, "name", "")).encode("utf-8"))

    # Base model arrays (L2NeuralCFM / L1ParametricLaw)
    for attr in ("_z_mean", "_z_std", "_basis_r", "_phi_mean", "_phi_std"):
        val = getattr(generator, attr, None)
        if val is not None:
            arr = np.ascontiguousarray(np.asarray(val, dtype=np.float64))
            h.update(attr.encode("utf-8"))
            h.update(arr.tobytes())

    vel_net = getattr(generator, "_velocity_net", None)
    if vel_net is not None and hasattr(vel_net, "state_dict"):
        for k, tensor in sorted(vel_net.state_dict().items()):
            h.update(k.encode("utf-8"))
            h.update(tensor.detach().cpu().numpy().astype(np.float32, copy=False).tobytes())

    # Live mutable online adapter state for this target
    adapters = getattr(generator, "_online_adapters", None)
    if isinstance(adapters, dict):
        ad = adapters.get(context.instance_id)
        if ad is None:
            h.update(b"adapter:none")
        else:
            h.update(b"adapter:active:")
            for f_name in (
                "prior_center_flow",
                "target_mean_flow",
                "scale_multiplier",
                "blend_weight",
                "effective_n",
                "variance_ratio",
                "collapse_warning",
                "center",
                "scale",
            ):
                if hasattr(ad, f_name):
                    fv = getattr(ad, f_name)
                    arr = np.ascontiguousarray(np.asarray(fv, dtype=np.float64))
                    h.update(f_name.encode("utf-8"))
                    h.update(arr.tobytes())
    elif hasattr(generator, "state_fingerprint"):
        h.update(str(generator.state_fingerprint(context)).encode("utf-8"))
    else:
        h.update(b"adapter:unsupported")

    return h.hexdigest()[:24]


class ExogenousInnovationGeneratorStream:
    """Decouples exogenous per-proposal innovations `(target_id, archive_id, epoch, idx)` from
    mutable generator state `Q_t` (GPT-6 Pro §4.4).

    CRITICAL CONTRACT:
    - NEVER caches pre-update proposals across calls or epochs!
    - Each `draw_proposal(epoch, proposal_idx, ...)` constructs a fresh RNG seeded purely from
      `(salt, target_id, archive_id, epoch, proposal_idx)` and transforms that exogenous innovation
      through the CURRENT live `generator` state `Q_t`.
    - Logs all 6 mandatory provenance keys:
      `innovation_id, generator_state_hash, proposal_id, raw_candidate_hash, region_epoch, domain_signature`.
    """

    def __init__(
        self,
        generator: Any,
        context: StructuredContext,
        *,
        target_id: str,
        archive_id: str = "arch_0",
        salt: str = "bmp_r5_exog_innov_v1",
    ) -> None:
        self.generator = generator
        self.context = context
        self.target_id = str(target_id)
        self.archive_id = str(archive_id)
        self.salt = str(salt)

    def innovation_id(self, epoch: int, proposal_idx: int) -> str:
        return f"{self.target_id}|{self.archive_id}|ep{int(epoch)}|p{int(proposal_idx):05d}"

    def current_state_hash(self) -> str:
        return compute_generator_state_hash(self.generator, self.context)

    def draw_proposal(
        self,
        *,
        epoch: int,
        proposal_idx: int,
        region_epoch: int,
        domain_signature: str,
    ) -> Dict[str, Any]:
        innov_id = self.innovation_id(epoch, proposal_idx)
        seed = _exog_seed(
            self.target_id, self.archive_id, int(epoch), int(proposal_idx), salt=self.salt
        )
        rng_innov = make_rng(seed)
        state_hash = self.current_state_hash()

        t0 = time.perf_counter()
        sr = self.generator.sample(
            self.context, n=1, rng=rng_innov, cut_domain=None, mode="base"
        )
        gen_sec = time.perf_counter() - t0
        raw_x = np.asarray(sr.samples[0], dtype=np.float64).ravel().copy()
        y_bin = np.round(np.clip(raw_x[self.context.bin_indices], 0.0, 1.0))

        raw_hash = exact_vector_hash(raw_x)
        y_hash = exact_vector_hash(y_bin)
        prop_id = f"{innov_id}|st_{state_hash[:8]}"

        return {
            "innovation_id": innov_id,
            "innovation_seed": int(seed),
            "generator_state_hash": state_hash,
            "proposal_id": prop_id,
            "raw_candidate_hash": raw_hash,
            "y_candidate_hash": y_hash,
            "epoch": int(epoch),
            "proposal_idx": int(proposal_idx),
            "region_epoch": int(region_epoch),
            "domain_signature": str(domain_signature),
            "gen_sec": float(max(gen_sec, float(sr.wall_sec))),
            "raw_x": raw_x,
            "y_bin": y_bin,
        }


# ---------------------------------------------------------------------------
# 5. Cross-Boundary Expansion & Annealing Trigger Logic (GPT-6 Pro §4.3)
# ---------------------------------------------------------------------------


def decide_monotone_region_update(
    *,
    current_q_hat: float,
    scorer: FrozenScorerSpec,
    best_in_region_obj_before_epoch: float,
    best_in_region_obj_after_epoch: float,
    prior_epoch_milp_status: str,
    out_of_region_probes: Sequence[Tuple[np.ndarray, float]],
    proposal_rejection_rate: float,
    improvement_rel_margin: float = IMPROVEMENT_REL_MARGIN,
    anneal_rejection_rate_threshold: float = ANNEAL_REJECTION_THRESHOLD,
) -> Dict[str, Any]:
    """Pure deterministic monotone region-update rule (GPT-6 Pro §4.3).

    NEVER receives `L_ref`, true optimum, ex-post regret, or confirmation labels.
    Returns an audit dictionary with keys:
      `action` in `{"keep", "widen_probe", "anneal_full_domain", "infeasible_full_domain"}`,
      `new_q_hat`, `reason`, `trigger_probe_score`, `trigger_probe_obj`, `epoch_improved`,
      `epoch_rel_improvement`, `proposal_rejection_rate`.
    """
    cur_q = float(current_q_hat)
    rej_rate = float(proposal_rejection_rate)

    if math.isinf(cur_q):
        return {
            "action": "keep",
            "new_q_hat": math.inf,
            "reason": "already_full_domain_never_tighten",
            "trigger_probe_score": None,
            "trigger_probe_obj": None,
            "epoch_improved": None,
            "epoch_rel_improvement": None,
            "proposal_rejection_rate": rej_rate,
        }

    if str(prior_epoch_milp_status) == "infeasible":
        return {
            "action": "infeasible_full_domain",
            "new_q_hat": math.inf,
            "reason": "restricted_milp_infeasible_fallback_full_domain",
            "trigger_probe_score": None,
            "trigger_probe_obj": None,
            "epoch_improved": False,
            "epoch_rel_improvement": 0.0,
            "proposal_rejection_rate": rej_rate,
        }

    u_before = float(best_in_region_obj_before_epoch)
    u_after = float(best_in_region_obj_after_epoch)
    if not math.isfinite(u_after):
        epoch_improved = False
        epoch_rel_imp = 0.0
    elif not math.isfinite(u_before):
        epoch_improved = True
        epoch_rel_imp = math.inf
    else:
        epoch_rel_imp = (u_before - u_after) / max(abs(u_before), 1e-12)
        epoch_improved = bool(epoch_rel_imp >= float(improvement_rel_margin) - 1e-12)

    # Trigger 1: Verified feasible out-of-region probe improving current in-region incumbent >= 1e-3
    best_improving_probe: Optional[Tuple[np.ndarray, float, float]] = None
    for x_p, obj_p in out_of_region_probes:
        op = float(obj_p)
        if not math.isfinite(op):
            continue
        improves = False
        if not math.isfinite(u_after):
            improves = True
        else:
            rel_gain = (u_after - op) / max(abs(u_after), 1e-12)
            improves = bool(rel_gain >= float(improvement_rel_margin) - 1e-12)
        if improves:
            if best_improving_probe is None or op < best_improving_probe[1]:
                sc_p = float(scorer.evaluate_score(x_p))
                best_improving_probe = (x_p, op, sc_p)

    if best_improving_probe is not None:
        _, probe_obj, probe_score = best_improving_probe
        new_q = max(cur_q, float(probe_score))
        return {
            "action": "widen_probe",
            "new_q_hat": new_q,
            "reason": "cross_boundary_probe_improvement",
            "trigger_probe_score": float(probe_score),
            "trigger_probe_obj": float(probe_obj),
            "epoch_improved": epoch_improved,
            "epoch_rel_improvement": epoch_rel_imp,
            "proposal_rejection_rate": rej_rate,
        }

    # Trigger 2: Prior epoch had NO >= 1e-3 relative improvement AND rejection rate >= 75% -> +inf
    if (not epoch_improved) and (rej_rate >= float(anneal_rejection_rate_threshold) - 1e-12):
        return {
            "action": "anneal_full_domain",
            "new_q_hat": math.inf,
            "reason": "stagnation_and_high_rejection_rate_anneal_full_domain",
            "trigger_probe_score": None,
            "trigger_probe_obj": None,
            "epoch_improved": False,
            "epoch_rel_improvement": epoch_rel_imp,
            "proposal_rejection_rate": rej_rate,
        }

    return {
        "action": "keep",
        "new_q_hat": cur_q,
        "reason": "no_expansion_trigger",
        "trigger_probe_score": None,
        "trigger_probe_obj": None,
        "epoch_improved": epoch_improved,
        "epoch_rel_improvement": epoch_rel_imp,
        "proposal_rejection_rate": rej_rate,
    }


# ---------------------------------------------------------------------------
# 6. Shared Helpers: Protected B_0 Branch & Pathwise Output Selection
# ---------------------------------------------------------------------------


def _run_protected_b0_branch(
    *,
    inst: TrackACFLPInstance,
    ctx: StructuredContext,
    b0_seed: int,
    b0_budget_sec: float,
    arm_deadline: float,
    t_arm0: float,
    horizon_sec: float,
    mip_rel_gap: float,
    r_target: float,
    bound_ledger: RegionBoundLedger,
    b0_epoch_tag: int,
) -> Dict[str, Any]:
    """Run independent protected full-domain B_0 branch with strict 6s reservation & arm deadline (R5-2).

    Captures ONE timestamp `t_b0_start = time.perf_counter()` and verifies:
      `t_b0_start + b0_budget_sec <= arm_deadline`.
    - If violated, refuses to salvage post-deadline credit: marks `budget_contract_failed=True`,
      `budget_contract_failure_reason="b0_6s_reservation_violated_before_start"`,
      `valid_30s_service_result=False`, and returns cleanly with `b0_primal_solution=None`,
      `b0_primal_obj=math.inf`, `b0_t_available_monotonic=None`.
    - If satisfied, executes the full `b0_budget_sec` branch with `deadline_monotonic = min(t_b0_start + b0_budget_sec, arm_deadline)`.
    """
    t_b0_start = time.perf_counter()
    b0_budget = float(b0_budget_sec)
    arm_dl = float(arm_deadline)
    b0_deadline = t_b0_start + b0_budget
    b0_start_rel = t_b0_start - float(t_arm0)
    b0_deadline_rel = b0_deadline - float(t_arm0)
    b0_reservation_ok = bool(
        math.isfinite(b0_budget)
        and math.isfinite(arm_dl)
        and (b0_deadline <= arm_dl)
    )

    if not b0_reservation_ok:
        obs_b0 = max(0.0, time.perf_counter() - t_b0_start)
        return {
            "b0_seed": int(b0_seed),
            "b0_budget_sec": b0_budget,
            "b0_start_rel_sec": float(b0_start_rel),
            "b0_deadline_rel_sec": float(b0_deadline_rel),
            "b0_reservation_ok": False,
            "budget_contract_failed": True,
            "budget_contract_failure_reason": "b0_6s_reservation_violated_before_start",
            "valid_30s_service_result": False,
            "b0_observed_wall_sec": float(obs_b0),
            "b0_solver_run_sec": 0.0,
            "b0_status": "budget_contract_failed",
            "b0_warmstart_attempted": False,
            "b0_is_restricted_domain": False,
            "b0_bound_scope": "global",
            "b0_primal_obj": math.inf,
            "b0_primal_solution": None,
            "b0_primal_hash": None,
            "b0_t_available_monotonic": None,
            "b0_dual_bound": -math.inf,
            "b0_dual_t_available_monotonic": None,
            "b0_actual_gap": math.inf,
            "b0_mip_node_count": 0,
            "b0_events_rel": [],
            "b0_t_cert_global_2pct": math.inf,
            "b0_delivered_global_2pct": False,
        }

    eff_b0_deadline = min(b0_deadline, arm_dl)
    eff_b0_deadline_rel = eff_b0_deadline - float(t_arm0)
    full_sig = compute_domain_signature_hash(FullDomainCut(ctx))

    b0_rec, b0_tel = solve_milp_with_discovery(
        inst,
        time_limit=b0_budget,
        mip_rel_gap=float(mip_rel_gap),
        random_seed=int(b0_seed),
        warmstart_x=None,  # ZERO learning warm-start!
        cut_constraints=None,
        is_restricted_domain=False,
        r_cut=0.0,
        r_target=float(r_target),
        region_epoch=int(b0_epoch_tag),
        deadline_monotonic=eff_b0_deadline,
    )
    assert b0_rec.warmstart_attempted is False
    assert b0_rec.is_restricted_domain is False

    # Record B_0's global lower bound into RegionBoundLedger ONLY if available <= arm_deadline!
    b0_dual = float(b0_tel["achieved_dual_L"])
    b0_dual_t_avail = b0_tel.get("dual_t_available_monotonic")
    b0_dual_in_budget = bool(
        math.isfinite(b0_dual)
        and abs(b0_dual) < 1e18
        and _is_available_within_deadline(b0_dual_t_avail, arm_dl)
    )
    if b0_dual_in_budget:
        bound_ledger.record_lower_bound(
            region_epoch=int(b0_epoch_tag),
            bound_scope="global",
            dual_bound=b0_dual,
            domain_signature_hash=full_sig,
            source="protected_b0_branch",
        )
    else:
        b0_dual = -math.inf
        b0_dual_t_avail = None

    b0_t_avail = b0_tel.get("primal_t_available_monotonic")
    b0_valid_primal = bool(
        b0_rec.primal_solution is not None
        and math.isfinite(float(b0_rec.primal_value))
        and b0_tel.get("domain_subject_ok", False)
        and b0_tel.get("primal_within_deadline", False)
        and _is_available_within_deadline(b0_t_avail, arm_dl)
    )
    b0_obj = float(b0_rec.primal_value) if b0_valid_primal else math.inf
    b0_sol = (
        b0_rec.primal_solution.copy()
        if (b0_valid_primal and b0_rec.primal_solution is not None)
        else None
    )
    b0_t_avail_out = float(b0_t_avail) if (b0_valid_primal and b0_t_avail is not None) else None

    b0_pre = float(b0_tel["build_sec"]) + float(b0_tel["warmstart_prep_sec"])
    b0_events_rel: List[Tuple[float, float]] = []
    for ev_t, ev_u in b0_tel.get("incumbent_events", []):
        rel_t = _censor_rel_time(b0_start_rel + b0_pre + float(ev_t), horizon_sec)
        if math.isfinite(rel_t) and math.isfinite(float(ev_u)):
            b0_events_rel.append((rel_t, float(ev_u)))

    t_g2 = _mono_to_arm_rel(
        b0_tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_dl, horizon_sec
    )
    delivered_g2 = bool(
        b0_tel.get("delivered_global_2pct_within_deadline")
        and math.isfinite(t_g2)
        and b0_valid_primal
        and b0_dual_in_budget
    )
    if delivered_g2:
        try:
            bound_ledger.record_global_certificate(
                region_epoch=int(b0_epoch_tag),
                domain_signature_hash=full_sig,
                achieved_primal_U=b0_obj,
                achieved_dual_L=b0_dual,
                t_cert_rel_sec=t_g2,
                r_target=r_target,
            )
            bound_ledger.record_stat_certificate(
                region_epoch=int(b0_epoch_tag),
                bound_scope="global",
                domain_signature_hash=full_sig,
                achieved_primal_U=b0_obj,
                achieved_dual_L=b0_dual,
                t_cert_rel_sec=t_g2,
                r_cut=0.0,
                r_target=r_target,
            )
        except ValueError:
            pass

    return {
        "b0_seed": int(b0_seed),
        "b0_budget_sec": b0_budget,
        "b0_start_rel_sec": float(b0_start_rel),
        "b0_deadline_rel_sec": float(eff_b0_deadline_rel),
        "b0_reservation_ok": True,
        "budget_contract_failed": False,
        "budget_contract_failure_reason": None,
        "valid_30s_service_result": True,
        "b0_observed_wall_sec": float(b0_tel["observed_wall_sec"]),
        "b0_solver_run_sec": float(b0_tel["solver_run_sec"]),
        "b0_status": str(b0_rec.status),
        "b0_warmstart_attempted": False,
        "b0_is_restricted_domain": False,
        "b0_bound_scope": "global",
        "b0_primal_obj": b0_obj,
        "b0_primal_solution": b0_sol,
        "b0_primal_hash": exact_vector_hash(b0_sol),
        "b0_t_available_monotonic": b0_t_avail_out,
        "b0_dual_bound": b0_dual,
        "b0_dual_t_available_monotonic": (
            float(b0_dual_t_avail) if (b0_dual_in_budget and b0_dual_t_avail is not None) else None
        ),
        "b0_actual_gap": float(b0_tel["actual_gap"]) if (b0_valid_primal and b0_dual_in_budget) else math.inf,
        "b0_mip_node_count": int(b0_tel["mip_node_count"]),
        "b0_events_rel": b0_events_rel,
        "b0_t_cert_global_2pct": t_g2,
        "b0_delivered_global_2pct": delivered_g2,
    }


def _select_pathwise_protected_output(
    *,
    inst: TrackACFLPInstance,
    learn_sol: Optional[np.ndarray],
    learn_obj: float,
    learn_source: str,
    b0_sol: Optional[np.ndarray],
    b0_obj: float,
    learn_t_available_monotonic: Optional[float] = None,
    b0_t_available_monotonic: Optional[float] = None,
    arm_deadline: Optional[float] = None,
    b0_reservation_ok: bool = True,
) -> Dict[str, Any]:
    """Enforce pathwise protection `J_out = min(J_learn, J_{B_0, actual}) <= J_{B_0, actual}`
    STRICTLY over candidates available at `t_available_monotonic <= arm_deadline` (R5-2).
    """
    enforce_deadline = arm_deadline is not None
    arm_dl = float(arm_deadline) if arm_deadline is not None else math.inf

    learn_has_candidate = bool(learn_sol is not None and math.isfinite(float(learn_obj)))
    learn_time_ok = (
        _is_available_within_deadline(learn_t_available_monotonic, arm_dl)
        if enforce_deadline
        else True
    )
    learn_rejected_late = bool(learn_has_candidate and enforce_deadline and (not learn_time_ok))
    l_ok = False
    if learn_has_candidate and learn_time_ok:
        f_res, i_res = check_first_stage_residuals(inst, learn_sol)  # type: ignore[arg-type]
        l_ok = bool(f_res <= 1e-6 and i_res <= 1e-6)
    eff_l_obj = float(learn_obj) if l_ok else math.inf

    b0_has_candidate = bool(b0_sol is not None and math.isfinite(float(b0_obj)))
    b0_time_ok = (
        bool(b0_reservation_ok and _is_available_within_deadline(b0_t_available_monotonic, arm_dl))
        if enforce_deadline
        else bool(b0_reservation_ok)
    )
    b0_rejected_late = bool(b0_has_candidate and enforce_deadline and (not b0_time_ok))
    b_ok = False
    if b0_has_candidate and b0_time_ok:
        f_res, i_res = check_first_stage_residuals(inst, b0_sol)  # type: ignore[arg-type]
        b_ok = bool(f_res <= 1e-6 and i_res <= 1e-6)
    eff_b_obj = float(b0_obj) if b_ok else math.inf

    if eff_l_obj <= eff_b_obj and math.isfinite(eff_l_obj):
        out_sol = learn_sol.copy()  # type: ignore[union-attr]
        out_obj = eff_l_obj
        out_src = str(learn_source)
        out_t_avail = (
            float(learn_t_available_monotonic) if learn_t_available_monotonic is not None else None
        )
    elif math.isfinite(eff_b_obj):
        out_sol = b0_sol.copy()  # type: ignore[union-attr]
        out_obj = eff_b_obj
        out_src = "protected_b0_branch"
        out_t_avail = (
            float(b0_t_available_monotonic) if b0_t_available_monotonic is not None else None
        )
    else:
        out_sol = None
        out_obj = math.inf
        out_src = "none"
        out_t_avail = None

    if math.isfinite(eff_b_obj) and out_obj > eff_b_obj + 1e-9:
        raise AssertionError(
            f"Pathwise B_0 protection violated: J_out={out_obj} > J_B0_actual={eff_b_obj}"
        )

    return {
        "J_learn": eff_l_obj,
        "J_b0_actual": eff_b_obj,
        "J_out": out_obj,
        "final_primal_value": out_obj,
        "final_primal_solution": out_sol,
        "output_solution": out_sol,
        "output_solution_hash": exact_vector_hash(out_sol),
        "output_source": out_src,
        "output_t_available_monotonic": out_t_avail,
        "learn_t_available_monotonic": (
            float(learn_t_available_monotonic)
            if (l_ok and learn_t_available_monotonic is not None)
            else None
        ),
        "b0_t_available_monotonic": (
            float(b0_t_available_monotonic)
            if (b_ok and b0_t_available_monotonic is not None)
            else None
        ),
        "learn_rejected_post_deadline": learn_rejected_late,
        "b0_rejected_post_deadline": b0_rejected_late,
        "b0_pathwise_protected": bool(
            b0_reservation_ok and ((not math.isfinite(eff_b_obj)) or (out_obj <= eff_b_obj + 1e-9))
        ),
    }


def _merge_incumbent_events(events: Sequence[Tuple[float, float]]) -> List[List[float]]:
    """Sort by timestamp and keep strictly improving monotone envelope."""
    valid = [(float(t), float(u)) for t, u in events if math.isfinite(t) and math.isfinite(u)]
    valid.sort(key=lambda pair: (pair[0], pair[1]))
    out: List[List[float]] = []
    best = math.inf
    for t_val, u_val in valid:
        if u_val < best - 1e-9:
            best = u_val
            out.append([round(t_val, 6), float(u_val)])
    return out


# ---------------------------------------------------------------------------
# 7. Core Epoch-Structured Engine for Dynamic-RQ & Epoch-Matched Static-RQ
# ---------------------------------------------------------------------------


def _run_epoch_structured_rq_arm(
    *,
    arm_name: str,
    dynamic_enabled: bool,
    inst: TrackACFLPInstance,
    ctx: StructuredContext,
    scorer: FrozenScorerSpec,
    base_generator: Any,
    target_id: str,
    archive_id: str,
    base_seed: int,
    config: DynamicProtocolConfig,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    scorer_fp_before = scorer.fingerprint()
    t_arm0 = time.perf_counter()
    arm_deadline = t_arm0 + float(config.total_horizon_sec)
    learn_deadline = t_arm0 + float(config.learning_cap_sec)
    learning_work_cutoff = compute_learning_work_cutoff(
        t_arm0=t_arm0,
        learning_cap_sec=config.learning_cap_sec,
        teardown_buffer_sec=config.teardown_buffer_sec,
    )

    # Clone generator so online updates NEVER mutate shared frozen base model
    gen_model = _clone_generator_for_arm(base_generator, ctx.instance_id)
    stream = ExogenousInnovationGeneratorStream(
        gen_model, ctx, target_id=target_id, archive_id=archive_id
    )

    dom_0 = scorer.build_domain(ctx, q_hat=scorer.q_0)
    tracker = MonotoneRegionTracker(initial_domain=dom_0, initial_q_hat=scorer.q_0)
    bound_ledger = RegionBoundLedger()
    dom_0_sig = compute_domain_signature_hash(dom_0)
    dom_0_full = _domain_is_effectively_full(dom_0, ctx)
    bound_ledger.register_epoch(0, dom_0_sig, scorer.q_0, dom_0_full)

    ledger = CostBreakdown()
    proposal_log: List[Dict[str, Any]] = []
    epoch_summaries: List[Dict[str, Any]] = []
    update_events: List[Dict[str, Any]] = []
    trigger_events: List[Dict[str, Any]] = []
    all_incumbent_events: List[Tuple[float, float]] = []

    # Verified feasible feedback pool (deduplicated by exact_vector_hash) for online Q_t updates
    verified_pool_by_hash: Dict[str, Tuple[np.ndarray, float]] = {}

    def _add_verified_feedback(
        x_vec: Optional[np.ndarray],
        obj_val: float,
        t_available_monotonic: Optional[float],
    ) -> None:
        if x_vec is None or not math.isfinite(float(obj_val)):
            return
        if not _is_available_within_deadline(t_available_monotonic, arm_deadline):
            return
        arr = np.asarray(x_vec, dtype=np.float64).ravel()
        f_r, i_r = check_first_stage_residuals(inst, arr)
        if f_r <= 1e-6 and i_r <= 1e-6:
            xh = exact_vector_hash(arr)
            if xh is not None and (
                xh not in verified_pool_by_hash or float(obj_val) < verified_pool_by_hash[xh][1]
            ):
                verified_pool_by_hash[xh] = (arr.copy(), float(obj_val))

    best_any_x: Optional[np.ndarray] = None
    best_any_obj: float = math.inf
    best_any_source: str = "none"
    best_any_t_avail: Optional[float] = None

    best_in_region_x: Optional[np.ndarray] = None
    best_in_region_obj: float = math.inf

    prev_epoch_start_in_region_obj = math.inf
    prev_epoch_milp_status = "not_run"
    prev_epoch_rejection_rate = 0.0
    prev_epoch_out_of_region_probes: List[Tuple[np.ndarray, float]] = []
    prev_epoch_domain_solved_optimal = False
    prev_epoch_domain_sig = dom_0_sig
    total_milp_nodes = 0
    total_lp_completed = 0
    total_unfiltered_probes_completed = 0
    first_update_wall_rel: Optional[float] = None

    for ep_idx, ((win_start, win_end), lp_quota, n_probes) in enumerate(
        zip(config.epoch_windows, config.epoch_lp_quotas, config.epoch_unfiltered_probes)
    ):
        ep_start_mono = time.perf_counter()
        # R5-2: Unified monotone learning_work_cutoff clamps EVERY action in the final learning stage!
        # NEVER falls back to full learn_deadline (24.0s) when remaining time is smaller than buffer.
        ep_deadline = min(t_arm0 + float(win_end), learning_work_cutoff)
        state_hash_before_update = stream.current_state_hash()
        update_sec = 0.0
        update_stats: Optional[Dict[str, Any]] = None
        trigger_decision: Optional[Dict[str, Any]] = None
        expansion_receipt: Optional[Dict[str, Any]] = None

        # --- Start of Epoch 1 & Epoch 2: Online Q_t update + Monotone q_t check (Dynamic-RQ ONLY) ---
        if ep_idx > 0 and dynamic_enabled and time.perf_counter() < ep_deadline - 0.01:
            # 1) Online update of Q_t on verified feasible candidates (billed inside window!)
            if len(verified_pool_by_hash) > 0 and hasattr(gen_model, "update_online"):
                t_up0 = time.perf_counter()
                sols_fb = [v[0] for v in verified_pool_by_hash.values()]
                objs_fb = [v[1] for v in verified_pool_by_hash.values()]
                up_metrics = gen_model.update_online(ctx, sols_fb, objs_fb)
                update_sec = time.perf_counter() - t_up0
                ledger.wall_sec += update_sec
                if first_update_wall_rel is None:
                    first_update_wall_rel = time.perf_counter() - t_arm0
                state_hash_after_update = stream.current_state_hash()
                update_stats = {
                    "epoch": int(ep_idx),
                    "n_verified_feedback": int(len(sols_fb)),
                    "update_wall_sec": float(update_sec),
                    "state_hash_before": state_hash_before_update,
                    "state_hash_after": state_hash_after_update,
                    "state_hash_mutated": bool(state_hash_after_update != state_hash_before_update),
                    "metrics": {k: float(v) for k, v in up_metrics.items()},
                }
                update_events.append(update_stats)

            # 2) Monotone q_t expansion / 75%-rejection annealing check (ZERO access to L_ref!)
            trigger_decision = decide_monotone_region_update(
                current_q_hat=tracker.current_q_hat,
                scorer=scorer,
                best_in_region_obj_before_epoch=prev_epoch_start_in_region_obj,
                best_in_region_obj_after_epoch=best_in_region_obj,
                prior_epoch_milp_status=prev_epoch_milp_status,
                out_of_region_probes=prev_epoch_out_of_region_probes,
                proposal_rejection_rate=prev_epoch_rejection_rate,
                improvement_rel_margin=config.improvement_rel_margin,
                anneal_rejection_rate_threshold=config.anneal_rejection_rate_threshold,
            )
            trigger_events.append({"epoch": int(ep_idx), **trigger_decision})

            act = trigger_decision["action"]
            if act == "widen_probe":
                new_q = float(trigger_decision["new_q_hat"])
                tracker.widen_threshold(new_q, reason=str(trigger_decision["reason"]))
            elif act in ("anneal_full_domain", "infeasible_full_domain"):
                tracker.fallback_to_full_domain(reason=str(trigger_decision["reason"]))

        active_dom = tracker.current_domain
        active_sig = compute_domain_signature_hash(active_dom)
        active_is_full = _domain_is_effectively_full(active_dom, ctx)
        active_q = float(tracker.current_q_hat)

        if ep_idx > 0:
            if active_sig != prev_epoch_domain_sig or (
                trigger_decision is not None
                and trigger_decision["action"] in ("widen_probe", "anneal_full_domain", "infeasible_full_domain")
            ):
                expansion_receipt = bound_ledger.on_region_expansion(
                    old_epoch=ep_idx - 1,
                    new_epoch=ep_idx,
                    new_domain_signature_hash=active_sig,
                    new_q_hat=active_q,
                    new_is_full_domain=active_is_full,
                    reason=str(trigger_decision["reason"]) if trigger_decision else "region_expanded",
                )
                prev_epoch_domain_solved_optimal = False
            else:
                bound_ledger.register_epoch(ep_idx, active_sig, active_q, active_is_full)

        # Re-evaluate best_in_region under active_dom (e.g. an improving probe now inside R_t!)
        best_in_region_x = None
        best_in_region_obj = math.inf
        for x_fb, o_fb in verified_pool_by_hash.values():
            if active_dom.contains(x_fb, tol=1e-6) and o_fb < best_in_region_obj - 1e-9:
                best_in_region_obj = float(o_fb)
                best_in_region_x = x_fb.copy()
        if best_in_region_x is not None:
            bound_ledger.update_incumbent(
                best_in_region_x,
                best_in_region_obj,
                region_epoch=ep_idx,
                source=f"epoch{ep_idx}_carried_or_admitted",
            )
        ep_start_in_region_obj = best_in_region_obj

        # --- Proposal Generation + LP Completion within Epoch Window ---
        # First `n_probes` slots: UNFILTERED cross-boundary raw probes (NEVER filtered by R_t!)
        # Remaining `lp_quota - n_probes` slots: IN-REGION candidates accepted by R_t
        ep_out_of_region_probes: List[Tuple[np.ndarray, float]] = []
        ep_lp_completed = 0
        ep_probes_completed = 0
        ep_in_region_lp_completed = 0
        ep_screened_for_in_region = 0
        ep_rejected_for_in_region = 0
        ep_new_in_region_incumbent = False
        lp_sec_ep = 0.0
        gen_sec_ep = 0.0

        # (a) Unfiltered cross-boundary raw probes (proposal_idx = 0 .. n_probes - 1)
        for p_idx in range(int(n_probes)):
            if time.perf_counter() >= ep_deadline - 0.01:
                break
            prop = stream.draw_proposal(
                epoch=ep_idx,
                proposal_idx=p_idx,
                region_epoch=ep_idx,
                domain_signature=active_sig,
            )
            gen_sec_ep += float(prop["gen_sec"])
            ledger.generation_sec += float(prop["gen_sec"])
            y_bin = prop["y_bin"]
            in_reg = bool(active_is_full or active_dom.contains_binary(y_bin, tol=1e-6))

            lp_res = solve_fixed_y_lp_completion(
                inst,
                y_bin,
                deadline_monotonic=ep_deadline,
            )
            lp_sec = float(lp_res["wall_sec"])
            lp_sec_ep += lp_sec
            ledger.add(lp_res["cost_ledger"])
            ep_lp_completed += 1
            ep_probes_completed += 1
            total_lp_completed += 1
            total_unfiltered_probes_completed += 1

            lp_t_avail = lp_res.get("t_available_monotonic")
            lp_ok = bool(
                lp_res["status_ok"]
                and lp_res["solution"] is not None
                and _is_available_within_deadline(lp_t_avail, arm_deadline)
            )
            lp_obj = float(lp_res["objective"]) if lp_ok else math.inf
            if lp_ok and lp_res["solution"] is not None:
                sol_x = np.asarray(lp_res["solution"], dtype=np.float64).ravel()
                _add_verified_feedback(sol_x, lp_obj, lp_t_avail)
                t_rel = _mono_to_arm_rel(lp_t_avail, t_arm0, arm_deadline, config.total_horizon_sec)
                if math.isfinite(t_rel):
                    all_incumbent_events.append((t_rel, lp_obj))
                if lp_obj < best_any_obj - 1e-9:
                    best_any_obj = lp_obj
                    best_any_x = sol_x.copy()
                    best_any_source = f"epoch{ep_idx}_unfiltered_probe_lpcomp"
                    best_any_t_avail = float(lp_t_avail)  # type: ignore[arg-type]
                if in_reg and active_dom.contains(sol_x, tol=1e-6):
                    if lp_obj < best_in_region_obj - 1e-9:
                        best_in_region_obj = lp_obj
                        best_in_region_x = sol_x.copy()
                        ep_new_in_region_incumbent = True
                        bound_ledger.update_incumbent(
                            sol_x, lp_obj, region_epoch=ep_idx, source=f"epoch{ep_idx}_probe_in_R"
                        )
                else:
                    ep_out_of_region_probes.append((sol_x.copy(), lp_obj))

            proposal_log.append(
                {
                    "innovation_id": prop["innovation_id"],
                    "generator_state_hash": prop["generator_state_hash"],
                    "proposal_id": prop["proposal_id"],
                    "raw_candidate_hash": prop["raw_candidate_hash"],
                    "y_candidate_hash": prop["y_candidate_hash"],
                    "region_epoch": int(ep_idx),
                    "domain_signature": active_sig,
                    "epoch": int(ep_idx),
                    "proposal_idx": int(p_idx),
                    "is_unfiltered_probe": True,
                    "in_region": in_reg,
                    "lp_completed": True,
                    "lp_status_ok": lp_ok,
                    "objective": lp_obj if math.isfinite(lp_obj) else None,
                    "gen_sec": float(prop["gen_sec"]),
                    "lp_sec": lp_sec,
                }
            )

        # (b) In-region candidates (proposal_idx = n_probes, n_probes + 1, ...)
        in_region_target = int(lp_quota) - int(n_probes)
        next_p_idx = int(n_probes)
        while (
            ep_in_region_lp_completed < in_region_target
            and ep_screened_for_in_region < int(config.max_rejection_draws_per_epoch)
        ):
            if time.perf_counter() >= ep_deadline - 0.01:
                break
            prop = stream.draw_proposal(
                epoch=ep_idx,
                proposal_idx=next_p_idx,
                region_epoch=ep_idx,
                domain_signature=active_sig,
            )
            next_p_idx += 1
            gen_sec_ep += float(prop["gen_sec"])
            ledger.generation_sec += float(prop["gen_sec"])
            y_bin = prop["y_bin"]
            in_reg = bool(active_is_full or active_dom.contains_binary(y_bin, tol=1e-6))
            ep_screened_for_in_region += 1

            if not in_reg:
                ep_rejected_for_in_region += 1
                # Log up to first 16 rejected provenance rows per epoch to keep summary compact
                if ep_rejected_for_in_region <= 16:
                    proposal_log.append(
                        {
                            "innovation_id": prop["innovation_id"],
                            "generator_state_hash": prop["generator_state_hash"],
                            "proposal_id": prop["proposal_id"],
                            "raw_candidate_hash": prop["raw_candidate_hash"],
                            "y_candidate_hash": prop["y_candidate_hash"],
                            "region_epoch": int(ep_idx),
                            "domain_signature": active_sig,
                            "epoch": int(ep_idx),
                            "proposal_idx": int(prop["proposal_idx"]),
                            "is_unfiltered_probe": False,
                            "in_region": False,
                            "lp_completed": False,
                            "lp_status_ok": None,
                            "objective": None,
                            "gen_sec": float(prop["gen_sec"]),
                            "lp_sec": 0.0,
                        }
                    )
                continue

            lp_res = solve_fixed_y_lp_completion(
                inst,
                y_bin,
                deadline_monotonic=ep_deadline,
            )
            lp_sec = float(lp_res["wall_sec"])
            lp_sec_ep += lp_sec
            ledger.add(lp_res["cost_ledger"])
            ep_lp_completed += 1
            ep_in_region_lp_completed += 1
            total_lp_completed += 1

            lp_t_avail = lp_res.get("t_available_monotonic")
            lp_ok = bool(
                lp_res["status_ok"]
                and lp_res["solution"] is not None
                and _is_available_within_deadline(lp_t_avail, arm_deadline)
            )
            lp_obj = float(lp_res["objective"]) if lp_ok else math.inf
            if lp_ok and lp_res["solution"] is not None:
                sol_x = np.asarray(lp_res["solution"], dtype=np.float64).ravel()
                _add_verified_feedback(sol_x, lp_obj, lp_t_avail)
                t_rel = _mono_to_arm_rel(lp_t_avail, t_arm0, arm_deadline, config.total_horizon_sec)
                if math.isfinite(t_rel):
                    all_incumbent_events.append((t_rel, lp_obj))
                if lp_obj < best_any_obj - 1e-9:
                    best_any_obj = lp_obj
                    best_any_x = sol_x.copy()
                    best_any_source = f"epoch{ep_idx}_in_region_lpcomp"
                    best_any_t_avail = float(lp_t_avail)  # type: ignore[arg-type]
                if active_dom.contains(sol_x, tol=1e-6) and lp_obj < best_in_region_obj - 1e-9:
                    best_in_region_obj = lp_obj
                    best_in_region_x = sol_x.copy()
                    ep_new_in_region_incumbent = True
                    bound_ledger.update_incumbent(
                        sol_x, lp_obj, region_epoch=ep_idx, source=f"epoch{ep_idx}_in_region_lpcomp"
                    )

            proposal_log.append(
                {
                    "innovation_id": prop["innovation_id"],
                    "generator_state_hash": prop["generator_state_hash"],
                    "proposal_id": prop["proposal_id"],
                    "raw_candidate_hash": prop["raw_candidate_hash"],
                    "y_candidate_hash": prop["y_candidate_hash"],
                    "region_epoch": int(ep_idx),
                    "domain_signature": active_sig,
                    "epoch": int(ep_idx),
                    "proposal_idx": int(prop["proposal_idx"]),
                    "is_unfiltered_probe": False,
                    "in_region": True,
                    "lp_completed": True,
                    "lp_status_ok": lp_ok,
                    "objective": lp_obj if math.isfinite(lp_obj) else None,
                    "gen_sec": float(prop["gen_sec"]),
                    "lp_sec": lp_sec,
                }
            )

        ep_rejection_rate = (
            float(ep_rejected_for_in_region) / float(ep_screened_for_in_region)
            if ep_screened_for_in_region > 0
            else 0.0
        )

        # --- Restricted (or Full-Domain if annealed) MILP inside Epoch Window ---
        milp_status = "skipped_already_optimal_same_domain"
        milp_wall = 0.0
        milp_nodes = 0
        milp_primal = math.inf
        milp_dual = -math.inf
        milp_gap = math.inf
        milp_bound_scope = "global" if active_is_full else "restricted_epoch"
        milp_t_stat_rel = math.inf
        milp_t_g2_rel = math.inf
        milp_ws_accepted: Optional[bool] = None

        need_milp = (not prev_epoch_domain_solved_optimal) or ep_new_in_region_incumbent
        now_pre_milp = time.perf_counter()
        # R5-2: ep_deadline is ALREADY clamped by learning_work_cutoff; NEVER relax back to 24.0s!
        ep_milp_deadline = ep_deadline
        rem_milp = ep_milp_deadline - now_pre_milp
        if need_milp and rem_milp > 0.01:
            t_milp_start_rel = now_pre_milp - t_arm0
            milp_seed = _det_seed("bmp_r5_epoch_milp", inst.instance_id, base_seed, f"ep{ep_idx}")
            ws_x = (
                best_in_region_x
                if (best_in_region_x is not None and active_dom.contains(best_in_region_x, tol=1e-6))
                else None
            )
            m_rec, m_tel = solve_milp_with_discovery(
                inst,
                time_limit=float(rem_milp),
                mip_rel_gap=float(config.mip_rel_gap),
                random_seed=milp_seed,
                warmstart_x=ws_x,
                cut_constraints=None if active_is_full else active_dom,
                is_restricted_domain=not active_is_full,
                r_cut=0.0 if active_is_full else float(config.r_cut),
                r_target=float(config.r_target),
                region_epoch=int(ep_idx),
                deadline_monotonic=ep_milp_deadline,
            )
            milp_status = str(m_rec.status)
            milp_wall = float(m_tel["observed_wall_sec"])
            milp_nodes = int(m_tel["mip_node_count"])
            milp_primal = float(m_tel["achieved_primal_U"])
            milp_dual = float(m_tel["achieved_dual_L"])
            milp_gap = float(m_tel["actual_gap"])
            milp_bound_scope = str(m_tel["bound_scope"])
            milp_ws_accepted = m_tel.get("warmstart_accepted")
            total_milp_nodes += milp_nodes
            ledger.oracle_calls += 1
            ledger.subsolve_sec += milp_wall

            m_dual_t_avail = m_tel.get("dual_t_available_monotonic")
            if (
                math.isfinite(milp_dual)
                and abs(milp_dual) < 1e18
                and _is_available_within_deadline(m_dual_t_avail, arm_deadline)
            ):
                bound_ledger.record_lower_bound(
                    region_epoch=int(ep_idx),
                    bound_scope=milp_bound_scope,
                    dual_bound=milp_dual,
                    domain_signature_hash=active_sig,
                    source=f"epoch{ep_idx}_milp",
                )

            m_pre = float(m_tel["build_sec"]) + float(m_tel["warmstart_prep_sec"])
            for ev_t, ev_u in m_tel.get("incumbent_events", []):
                rel_t = _censor_rel_time(t_milp_start_rel + m_pre + float(ev_t), config.total_horizon_sec)
                if math.isfinite(rel_t) and math.isfinite(float(ev_u)):
                    all_incumbent_events.append((rel_t, float(ev_u)))

            m_primal_t_avail = m_tel.get("primal_t_available_monotonic")
            if (
                m_rec.primal_solution is not None
                and math.isfinite(float(m_rec.primal_value))
                and m_tel.get("domain_subject_ok", False)
                and m_tel.get("primal_within_deadline", False)
                and _is_available_within_deadline(m_primal_t_avail, arm_deadline)
            ):
                sol_m = m_rec.primal_solution.copy()
                val_m = float(m_rec.primal_value)
                _add_verified_feedback(sol_m, val_m, m_primal_t_avail)
                if val_m < best_any_obj - 1e-9:
                    best_any_obj = val_m
                    best_any_x = sol_m.copy()
                    best_any_source = f"epoch{ep_idx}_milp_incumbent"
                    best_any_t_avail = float(m_primal_t_avail)  # type: ignore[arg-type]
                if active_dom.contains(sol_m, tol=1e-6) and val_m < best_in_region_obj - 1e-9:
                    best_in_region_obj = val_m
                    best_in_region_x = sol_m.copy()
                    bound_ledger.update_incumbent(
                        sol_m, val_m, region_epoch=ep_idx, source=f"epoch{ep_idx}_milp"
                    )

            # Check P1-B certificate delivery strictly within deadline
            milp_t_stat_rel = _mono_to_arm_rel(
                m_tel.get("t_cert_stat_target_monotonic"),
                t_arm0,
                arm_deadline,
                config.total_horizon_sec,
            )
            milp_t_g2_rel = _mono_to_arm_rel(
                m_tel.get("t_cert_global_2pct_monotonic"),
                t_arm0,
                arm_deadline,
                config.total_horizon_sec,
            )
            if (
                m_tel.get("delivered_stat_within_deadline")
                and math.isfinite(milp_t_stat_rel)
                and math.isfinite(milp_primal)
                and math.isfinite(milp_dual)
                and _is_available_within_deadline(m_dual_t_avail, arm_deadline)
                and _is_available_within_deadline(m_primal_t_avail, arm_deadline)
            ):
                try:
                    bound_ledger.record_stat_certificate(
                        region_epoch=int(ep_idx),
                        bound_scope=milp_bound_scope,
                        domain_signature_hash=active_sig,
                        achieved_primal_U=milp_primal,
                        achieved_dual_L=milp_dual,
                        t_cert_rel_sec=milp_t_stat_rel,
                        r_cut=0.0 if active_is_full else float(config.r_cut),
                        r_target=float(config.r_target),
                    )
                except ValueError:
                    pass
            if (
                active_is_full
                and m_tel.get("delivered_global_2pct_within_deadline")
                and math.isfinite(milp_t_g2_rel)
                and math.isfinite(milp_primal)
                and math.isfinite(milp_dual)
                and _is_available_within_deadline(m_dual_t_avail, arm_deadline)
                and _is_available_within_deadline(m_primal_t_avail, arm_deadline)
            ):
                try:
                    bound_ledger.record_global_certificate(
                        region_epoch=int(ep_idx),
                        domain_signature_hash=active_sig,
                        achieved_primal_U=milp_primal,
                        achieved_dual_L=milp_dual,
                        t_cert_rel_sec=milp_t_g2_rel,
                        r_target=float(config.r_target),
                    )
                except ValueError:
                    pass

            prev_epoch_domain_solved_optimal = bool(
                milp_status == "optimal"
                and (
                    m_tel.get("terminated_within_deadline", False)
                    or m_tel.get("in_budget_proven_optimal", False)
                )
            )
        elif need_milp:
            milp_status = "deadline_exhausted_before_solve"

        ep_wall = time.perf_counter() - ep_start_mono
        epoch_summaries.append(
            {
                "epoch": int(ep_idx),
                "window_sec": [float(win_start), float(win_end)],
                "region_epoch": int(ep_idx),
                "q_hat": float(active_q) if math.isfinite(active_q) else "+inf",
                "domain_signature": active_sig,
                "is_full_domain": bool(active_is_full),
                "generator_state_hash": stream.current_state_hash(),
                "update_performed": bool(update_stats is not None),
                "update_sec": float(update_sec),
                "trigger_decision": trigger_decision,
                "expansion_receipt": expansion_receipt,
                "lp_completed": int(ep_lp_completed),
                "probes_completed": int(ep_probes_completed),
                "in_region_lp_completed": int(ep_in_region_lp_completed),
                "in_region_screened": int(ep_screened_for_in_region),
                "in_region_rejected": int(ep_rejected_for_in_region),
                "proposal_rejection_rate": float(ep_rejection_rate),
                "n_out_of_region_probes": int(len(ep_out_of_region_probes)),
                "gen_sec": float(gen_sec_ep),
                "lp_sec": float(lp_sec_ep),
                "milp_status": milp_status,
                "milp_wall_sec": float(milp_wall),
                "milp_nodes": int(milp_nodes),
                "milp_bound_scope": milp_bound_scope,
                "milp_primal_U": milp_primal if math.isfinite(milp_primal) else "+inf",
                "milp_dual_L": milp_dual if math.isfinite(milp_dual) else "-inf",
                "milp_actual_gap": milp_gap if math.isfinite(milp_gap) else "+inf",
                "milp_warmstart_accepted": milp_ws_accepted,
                "best_in_region_obj_start": (
                    ep_start_in_region_obj if math.isfinite(ep_start_in_region_obj) else "+inf"
                ),
                "best_in_region_obj_end": (
                    best_in_region_obj if math.isfinite(best_in_region_obj) else "+inf"
                ),
                "epoch_wall_sec": float(ep_wall),
            }
        )

        prev_epoch_start_in_region_obj = ep_start_in_region_obj
        prev_epoch_milp_status = milp_status
        prev_epoch_rejection_rate = ep_rejection_rate
        prev_epoch_out_of_region_probes = ep_out_of_region_probes
        prev_epoch_domain_sig = active_sig

    learning_wall_sec = time.perf_counter() - t_arm0

    # --- Protected B_0 Branch (24–30s, ZERO warm-start, identical seed across comparable arms) ---
    b0_seed = _det_seed("bmp_r5_protected_b0", inst.instance_id, base_seed)
    b0_epoch_tag = len(config.epoch_windows)
    b0_res = _run_protected_b0_branch(
        inst=inst,
        ctx=ctx,
        b0_seed=b0_seed,
        b0_budget_sec=config.b0_budget_sec,
        arm_deadline=arm_deadline,
        t_arm0=t_arm0,
        horizon_sec=config.total_horizon_sec,
        mip_rel_gap=config.mip_rel_gap,
        r_target=config.r_target,
        bound_ledger=bound_ledger,
        b0_epoch_tag=b0_epoch_tag,
    )
    all_incumbent_events.extend(b0_res["b0_events_rel"])
    total_milp_nodes += int(b0_res["b0_mip_node_count"])
    if b0_res["b0_reservation_ok"]:
        ledger.oracle_calls += 1
    ledger.subsolve_sec += float(b0_res["b0_observed_wall_sec"])

    pathwise = _select_pathwise_protected_output(
        inst=inst,
        learn_sol=best_any_x,
        learn_obj=best_any_obj,
        learn_source=best_any_source,
        b0_sol=b0_res["b0_primal_solution"],
        b0_obj=b0_res["b0_primal_obj"],
        learn_t_available_monotonic=best_any_t_avail,
        b0_t_available_monotonic=b0_res["b0_t_available_monotonic"],
        arm_deadline=arm_deadline,
        b0_reservation_ok=b0_res["b0_reservation_ok"],
    )

    observed_wall_sec = time.perf_counter() - t_arm0
    ledger.wall_sec = observed_wall_sec
    scorer_fp_after = scorer.fingerprint()
    if scorer_fp_before != scorer_fp_after:
        raise RuntimeError("Frozen scorer mutated during arm execution!")

    earliest_stat = bound_ledger.earliest_stat_certificate()
    earliest_g2 = bound_ledger.earliest_global_certificate()
    t_stat_2pct = earliest_stat.t_cert_rel_sec if earliest_stat is not None else math.inf
    t_g2_2pct = earliest_g2.t_cert_rel_sec if earliest_g2 is not None else math.inf
    stat_before_first_update = bool(
        earliest_stat is not None
        and (
            earliest_stat.region_epoch == 0
            or (first_update_wall_rel is not None and earliest_stat.t_cert_rel_sec <= first_update_wall_rel)
        )
    )

    # Distinct state hashes observed across epochs
    ep_state_hashes = [e["generator_state_hash"] for e in epoch_summaries]
    state_hash_mutated_after_ep0 = bool(
        len(ep_state_hashes) >= 2 and any(h != ep_state_hashes[0] for h in ep_state_hashes[1:])
    )

    return {
        "arm_name": str(arm_name),
        "dynamic_enabled": bool(dynamic_enabled),
        "online_feedback_active": bool(dynamic_enabled),
        "geometry_tag": scorer.geometry_tag,
        "target_id": str(target_id),
        "archive_id": str(archive_id),
        "scorer_fingerprint": scorer_fp_after,
        "scorer_immutable_ok": bool(scorer_fp_before == scorer_fp_after),
        "initial_q_hat": float(scorer.q_0) if math.isfinite(scorer.q_0) else "+inf",
        "final_q_hat": float(tracker.current_q_hat) if math.isfinite(tracker.current_q_hat) else "+inf",
        "monotone_expansion_count": int(tracker.expansion_count),
        "extra_delta_cut_spent": float(tracker.extra_delta_cut_spent),
        "expansion_history": list(tracker.expansion_history),
        "epoch_state_hashes": ep_state_hashes,
        "generator_state_hash_mutated_after_ep0": state_hash_mutated_after_ep0,
        "update_events": update_events,
        "trigger_events": trigger_events,
        "epoch_summaries": epoch_summaries,
        "proposal_provenance": proposal_log,
        "bound_ledger_audit": bound_ledger.export_audit(),
        "bound_ledger": bound_ledger,
        "region_tracker": tracker,
        "total_lp_completed": int(total_lp_completed),
        "total_unfiltered_probes_completed": int(total_unfiltered_probes_completed),
        "total_milp_nodes": int(total_milp_nodes),
        "learning_wall_sec": float(learning_wall_sec),
        "observed_wall_sec": float(observed_wall_sec),
        "total_horizon_sec": float(config.total_horizon_sec),
        "learning_cap_sec": float(config.learning_cap_sec),
        "learning_work_cutoff_rel_sec": float(learning_work_cutoff - t_arm0),
        "b0_budget_sec": float(config.b0_budget_sec),
        "b0_reservation_ok": bool(b0_res["b0_reservation_ok"]),
        "b0_start_rel_sec": float(b0_res["b0_start_rel_sec"]),
        "b0_deadline_rel_sec": float(b0_res["b0_deadline_rel_sec"]),
        "budget_contract_failed": bool(b0_res["budget_contract_failed"]),
        "budget_contract_failure_reason": b0_res["budget_contract_failure_reason"],
        "valid_30s_service_result": bool(b0_res["valid_30s_service_result"]),
        "b0_audit": {k: v for k, v in b0_res.items() if k != "b0_primal_solution"},
        "J_learn": pathwise["J_learn"],
        "J_b0_actual": pathwise["J_b0_actual"],
        "J_out": pathwise["J_out"],
        "final_primal_value": pathwise["J_out"],
        "final_primal_solution": pathwise["output_solution"],
        "output_solution": pathwise["output_solution"],
        "output_solution_hash": pathwise["output_solution_hash"],
        "output_source": pathwise["output_source"],
        "output_t_available_monotonic": pathwise["output_t_available_monotonic"],
        "output_t_available_rel_sec": _mono_to_arm_rel(
            pathwise["output_t_available_monotonic"],
            t_arm0,
            arm_deadline,
            config.total_horizon_sec,
        ),
        "b0_pathwise_protected": pathwise["b0_pathwise_protected"],
        "T_stat_2pct": float(t_stat_2pct),
        "delivered_stat_2pct": bool(math.isfinite(t_stat_2pct)),
        "stat_cert_epoch": earliest_stat.region_epoch if earliest_stat is not None else None,
        "stat_cert_bound_scope": earliest_stat.bound_scope if earliest_stat is not None else None,
        "stat_cert_before_first_update": stat_before_first_update,
        "T_global_2pct": float(t_g2_2pct),
        "delivered_global_2pct": bool(math.isfinite(t_g2_2pct)),
        "early_stop_stat_wall_sec": float(t_stat_2pct if math.isfinite(t_stat_2pct) else observed_wall_sec),
        "incumbent_events": _merge_incumbent_events(all_incumbent_events),
        "cost_ledger": ledger,
    }


def run_dynamic_rq_arm(
    *,
    inst: TrackACFLPInstance,
    ctx: StructuredContext,
    scorer: FrozenScorerSpec,
    base_generator: Any,
    target_id: str,
    archive_id: str = "arch_0",
    base_seed: int = 0,
    config: Optional[DynamicProtocolConfig] = None,
) -> Dict[str, Any]:
    """Run Frozen Dynamic-RQ arm (GPT-6 Pro §4.1–§4.5)."""
    return _run_epoch_structured_rq_arm(
        arm_name="Dynamic-RQ",
        dynamic_enabled=True,
        inst=inst,
        ctx=ctx,
        scorer=scorer,
        base_generator=base_generator,
        target_id=target_id,
        archive_id=archive_id,
        base_seed=base_seed,
        config=config or DynamicProtocolConfig(),
    )


def run_epoch_matched_static_rq_arm(
    *,
    inst: TrackACFLPInstance,
    ctx: StructuredContext,
    scorer: FrozenScorerSpec,
    base_generator: Any,
    target_id: str,
    archive_id: str = "arch_0",
    base_seed: int = 0,
    config: Optional[DynamicProtocolConfig] = None,
) -> Dict[str, Any]:
    """Run Mandatory Epoch-Matched Static-RQ Control (GPT-6 Pro §4.6).

    EXACT same `0–4s / 4–12s / 12–24s` windows, restarts, `4+6+6` LP quota (`2` unfiltered probes/epoch),
    exogenous innovation seeds, and protected `6s` `B_0`, WITHOUT updating `R` or `Q`.
    """
    return _run_epoch_structured_rq_arm(
        arm_name="Epoch-Matched Static-RQ",
        dynamic_enabled=False,
        inst=inst,
        ctx=ctx,
        scorer=scorer,
        base_generator=base_generator,
        target_id=target_id,
        archive_id=archive_id,
        base_seed=base_seed,
        config=config or DynamicProtocolConfig(),
    )


def run_monolithic_static_rq_arm(
    *,
    inst: TrackACFLPInstance,
    ctx: StructuredContext,
    scorer: FrozenScorerSpec,
    base_generator: Any,
    target_id: str,
    archive_id: str = "arch_0",
    base_seed: int = 0,
    config: Optional[DynamicProtocolConfig] = None,
) -> Dict[str, Any]:
    """Run Mandatory Monolithic Static-RQ Control (GPT-6 Pro §4.6).

    Fixed `R_0, Q_0`, single continuous `24s` learning run (`16` LP completions incl. `6` unfiltered
    probes paired with epoch probe seeds) + protected `6s` `B_0`.
    """
    cfg = config or DynamicProtocolConfig()
    torch.set_num_threads(1)
    scorer_fp_before = scorer.fingerprint()
    t_arm0 = time.perf_counter()
    arm_deadline = t_arm0 + float(cfg.total_horizon_sec)
    learn_deadline = t_arm0 + float(cfg.learning_cap_sec)
    learning_work_cutoff = compute_learning_work_cutoff(
        t_arm0=t_arm0,
        learning_cap_sec=cfg.learning_cap_sec,
        teardown_buffer_sec=cfg.teardown_buffer_sec,
    )

    gen_model = _clone_generator_for_arm(base_generator, ctx.instance_id)
    stream = ExogenousInnovationGeneratorStream(
        gen_model, ctx, target_id=target_id, archive_id=archive_id
    )

    dom_0 = scorer.build_domain(ctx, q_hat=scorer.q_0)
    dom_0_sig = compute_domain_signature_hash(dom_0)
    dom_0_full = _domain_is_effectively_full(dom_0, ctx)
    bound_ledger = RegionBoundLedger()
    bound_ledger.register_epoch(0, dom_0_sig, scorer.q_0, dom_0_full)

    ledger = CostBreakdown()
    proposal_log: List[Dict[str, Any]] = []
    all_incumbent_events: List[Tuple[float, float]] = []

    best_any_x: Optional[np.ndarray] = None
    best_any_obj = math.inf
    best_any_source = "none"
    best_any_t_avail: Optional[float] = None
    best_in_region_x: Optional[np.ndarray] = None
    best_in_region_obj = math.inf

    total_lp = 0
    total_probes = 0
    total_in_region_lp = 0
    total_in_region_target = int(sum(q - p for q, p in zip(cfg.epoch_lp_quotas, cfg.epoch_unfiltered_probes)))

    # (a) Exact 6 unfiltered probes matching the 3 epochs' (ep, 0..n_probes-1) innovation seeds
    for ep_idx, n_probes in enumerate(cfg.epoch_unfiltered_probes):
        for p_idx in range(int(n_probes)):
            if time.perf_counter() >= learning_work_cutoff - 0.01:
                break
            prop = stream.draw_proposal(
                epoch=ep_idx,
                proposal_idx=p_idx,
                region_epoch=0,
                domain_signature=dom_0_sig,
            )
            ledger.generation_sec += float(prop["gen_sec"])
            y_bin = prop["y_bin"]
            in_reg = bool(dom_0_full or dom_0.contains_binary(y_bin, tol=1e-6))

            lp_res = solve_fixed_y_lp_completion(inst, y_bin, deadline_monotonic=learning_work_cutoff)
            ledger.add(lp_res["cost_ledger"])
            total_lp += 1
            total_probes += 1
            lp_t_avail = lp_res.get("t_available_monotonic")
            lp_ok = bool(
                lp_res["status_ok"]
                and lp_res["solution"] is not None
                and _is_available_within_deadline(lp_t_avail, arm_deadline)
            )
            lp_obj = float(lp_res["objective"]) if lp_ok else math.inf
            if lp_ok and lp_res["solution"] is not None:
                sol_x = np.asarray(lp_res["solution"], dtype=np.float64).ravel()
                t_rel = _mono_to_arm_rel(lp_t_avail, t_arm0, arm_deadline, cfg.total_horizon_sec)
                if math.isfinite(t_rel):
                    all_incumbent_events.append((t_rel, lp_obj))
                if lp_obj < best_any_obj - 1e-9:
                    best_any_obj = lp_obj
                    best_any_x = sol_x.copy()
                    best_any_source = "monolithic_unfiltered_probe_lpcomp"
                    best_any_t_avail = float(lp_t_avail)  # type: ignore[arg-type]
                if in_reg and dom_0.contains(sol_x, tol=1e-6) and lp_obj < best_in_region_obj - 1e-9:
                    best_in_region_obj = lp_obj
                    best_in_region_x = sol_x.copy()
                    bound_ledger.update_incumbent(sol_x, lp_obj, region_epoch=0, source="monolithic_probe_in_R")

            proposal_log.append(
                {
                    "innovation_id": prop["innovation_id"],
                    "generator_state_hash": prop["generator_state_hash"],
                    "proposal_id": prop["proposal_id"],
                    "raw_candidate_hash": prop["raw_candidate_hash"],
                    "y_candidate_hash": prop["y_candidate_hash"],
                    "region_epoch": 0,
                    "domain_signature": dom_0_sig,
                    "epoch": int(ep_idx),
                    "proposal_idx": int(p_idx),
                    "is_unfiltered_probe": True,
                    "in_region": in_reg,
                    "lp_completed": True,
                    "lp_status_ok": lp_ok,
                    "objective": lp_obj if math.isfinite(lp_obj) else None,
                    "gen_sec": float(prop["gen_sec"]),
                    "lp_sec": float(lp_res["wall_sec"]),
                }
            )

    # (b) Remaining 10 in-region candidates
    screened = 0
    rejected = 0
    max_draws = int(cfg.max_rejection_draws_per_epoch) * len(cfg.epoch_windows)
    next_idx = int(cfg.epoch_unfiltered_probes[0])
    while total_in_region_lp < total_in_region_target and screened < max_draws:
        if time.perf_counter() >= learning_work_cutoff - 0.01:
            break
        prop = stream.draw_proposal(
            epoch=0,
            proposal_idx=next_idx,
            region_epoch=0,
            domain_signature=dom_0_sig,
        )
        next_idx += 1
        screened += 1
        ledger.generation_sec += float(prop["gen_sec"])
        y_bin = prop["y_bin"]
        in_reg = bool(dom_0_full or dom_0.contains_binary(y_bin, tol=1e-6))
        if not in_reg:
            rejected += 1
            continue
        lp_res = solve_fixed_y_lp_completion(inst, y_bin, deadline_monotonic=learning_work_cutoff)
        ledger.add(lp_res["cost_ledger"])
        total_lp += 1
        total_in_region_lp += 1
        lp_t_avail = lp_res.get("t_available_monotonic")
        lp_ok = bool(
            lp_res["status_ok"]
            and lp_res["solution"] is not None
            and _is_available_within_deadline(lp_t_avail, arm_deadline)
        )
        lp_obj = float(lp_res["objective"]) if lp_ok else math.inf
        if lp_ok and lp_res["solution"] is not None:
            sol_x = np.asarray(lp_res["solution"], dtype=np.float64).ravel()
            t_rel = _mono_to_arm_rel(lp_t_avail, t_arm0, arm_deadline, cfg.total_horizon_sec)
            if math.isfinite(t_rel):
                all_incumbent_events.append((t_rel, lp_obj))
            if lp_obj < best_any_obj - 1e-9:
                best_any_obj = lp_obj
                best_any_x = sol_x.copy()
                best_any_source = "monolithic_in_region_lpcomp"
                best_any_t_avail = float(lp_t_avail)  # type: ignore[arg-type]
            if dom_0.contains(sol_x, tol=1e-6) and lp_obj < best_in_region_obj - 1e-9:
                best_in_region_obj = lp_obj
                best_in_region_x = sol_x.copy()
                bound_ledger.update_incumbent(sol_x, lp_obj, region_epoch=0, source="monolithic_in_region_lpcomp")

        proposal_log.append(
            {
                "innovation_id": prop["innovation_id"],
                "generator_state_hash": prop["generator_state_hash"],
                "proposal_id": prop["proposal_id"],
                "raw_candidate_hash": prop["raw_candidate_hash"],
                "y_candidate_hash": prop["y_candidate_hash"],
                "region_epoch": 0,
                "domain_signature": dom_0_sig,
                "epoch": 0,
                "proposal_idx": int(prop["proposal_idx"]),
                "is_unfiltered_probe": False,
                "in_region": True,
                "lp_completed": True,
                "lp_status_ok": lp_ok,
                "objective": lp_obj if math.isfinite(lp_obj) else None,
                "gen_sec": float(prop["gen_sec"]),
                "lp_sec": float(lp_res["wall_sec"]),
            }
        )

    # (c) Single continuous restricted MILP within unified learning_work_cutoff (NEVER relaxes to 24.0s!)
    now_mono = time.perf_counter()
    mono_milp_deadline = learning_work_cutoff
    rem_milp = mono_milp_deadline - now_mono
    total_milp_nodes = 0
    milp_status = "deadline_exhausted_before_solve"
    if rem_milp > 0.01:
        t_m0_rel = now_mono - t_arm0
        milp_seed = _det_seed("bmp_r5_epoch_milp", inst.instance_id, base_seed, "ep0")
        ws_x = (
            best_in_region_x
            if (best_in_region_x is not None and dom_0.contains(best_in_region_x, tol=1e-6))
            else None
        )
        m_rec, m_tel = solve_milp_with_discovery(
            inst,
            time_limit=float(rem_milp),
            mip_rel_gap=float(cfg.mip_rel_gap),
            random_seed=milp_seed,
            warmstart_x=ws_x,
            cut_constraints=None if dom_0_full else dom_0,
            is_restricted_domain=not dom_0_full,
            r_cut=0.0 if dom_0_full else float(cfg.r_cut),
            r_target=float(cfg.r_target),
            region_epoch=0,
            deadline_monotonic=mono_milp_deadline,
        )
        milp_status = str(m_rec.status)
        total_milp_nodes += int(m_tel["mip_node_count"])
        ledger.oracle_calls += 1
        ledger.subsolve_sec += float(m_tel["observed_wall_sec"])

        m_dual = float(m_tel["achieved_dual_L"])
        m_primal = float(m_tel["achieved_primal_U"])
        m_scope = str(m_tel["bound_scope"])
        m_dual_t_avail = m_tel.get("dual_t_available_monotonic")
        if (
            math.isfinite(m_dual)
            and abs(m_dual) < 1e18
            and _is_available_within_deadline(m_dual_t_avail, arm_deadline)
        ):
            bound_ledger.record_lower_bound(
                region_epoch=0,
                bound_scope=m_scope,
                dual_bound=m_dual,
                domain_signature_hash=dom_0_sig,
                source="monolithic_milp",
            )
        m_pre = float(m_tel["build_sec"]) + float(m_tel["warmstart_prep_sec"])
        for ev_t, ev_u in m_tel.get("incumbent_events", []):
            rel_t = _censor_rel_time(t_m0_rel + m_pre + float(ev_t), cfg.total_horizon_sec)
            if math.isfinite(rel_t) and math.isfinite(float(ev_u)):
                all_incumbent_events.append((rel_t, float(ev_u)))
        m_primal_t_avail = m_tel.get("primal_t_available_monotonic")
        if (
            m_rec.primal_solution is not None
            and math.isfinite(float(m_rec.primal_value))
            and m_tel.get("domain_subject_ok", False)
            and m_tel.get("primal_within_deadline", False)
            and _is_available_within_deadline(m_primal_t_avail, arm_deadline)
        ):
            val_m = float(m_rec.primal_value)
            if val_m < best_any_obj - 1e-9:
                best_any_obj = val_m
                best_any_x = m_rec.primal_solution.copy()
                best_any_source = "monolithic_milp_incumbent"
                best_any_t_avail = float(m_primal_t_avail)  # type: ignore[arg-type]

        t_stat_rel = _mono_to_arm_rel(
            m_tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_deadline, cfg.total_horizon_sec
        )
        t_g2_rel = _mono_to_arm_rel(
            m_tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_deadline, cfg.total_horizon_sec
        )
        if (
            m_tel.get("delivered_stat_within_deadline")
            and math.isfinite(t_stat_rel)
            and _is_available_within_deadline(m_dual_t_avail, arm_deadline)
            and _is_available_within_deadline(m_primal_t_avail, arm_deadline)
        ):
            try:
                bound_ledger.record_stat_certificate(
                    region_epoch=0,
                    bound_scope=m_scope,
                    domain_signature_hash=dom_0_sig,
                    achieved_primal_U=m_primal,
                    achieved_dual_L=m_dual,
                    t_cert_rel_sec=t_stat_rel,
                    r_cut=0.0 if dom_0_full else float(cfg.r_cut),
                    r_target=float(cfg.r_target),
                )
            except ValueError:
                pass
        if (
            dom_0_full
            and m_tel.get("delivered_global_2pct_within_deadline")
            and math.isfinite(t_g2_rel)
            and _is_available_within_deadline(m_dual_t_avail, arm_deadline)
            and _is_available_within_deadline(m_primal_t_avail, arm_deadline)
        ):
            try:
                bound_ledger.record_global_certificate(
                    region_epoch=0,
                    domain_signature_hash=dom_0_sig,
                    achieved_primal_U=m_primal,
                    achieved_dual_L=m_dual,
                    t_cert_rel_sec=t_g2_rel,
                    r_target=float(cfg.r_target),
                )
            except ValueError:
                pass

    learning_wall_sec = time.perf_counter() - t_arm0

    # (d) Protected B_0 (identical b0_seed & 6s budget)
    b0_seed = _det_seed("bmp_r5_protected_b0", inst.instance_id, base_seed)
    b0_res = _run_protected_b0_branch(
        inst=inst,
        ctx=ctx,
        b0_seed=b0_seed,
        b0_budget_sec=cfg.b0_budget_sec,
        arm_deadline=arm_deadline,
        t_arm0=t_arm0,
        horizon_sec=cfg.total_horizon_sec,
        mip_rel_gap=cfg.mip_rel_gap,
        r_target=cfg.r_target,
        bound_ledger=bound_ledger,
        b0_epoch_tag=1,
    )
    all_incumbent_events.extend(b0_res["b0_events_rel"])
    total_milp_nodes += int(b0_res["b0_mip_node_count"])
    if b0_res["b0_reservation_ok"]:
        ledger.oracle_calls += 1
    ledger.subsolve_sec += float(b0_res["b0_observed_wall_sec"])

    pathwise = _select_pathwise_protected_output(
        inst=inst,
        learn_sol=best_any_x,
        learn_obj=best_any_obj,
        learn_source=best_any_source,
        b0_sol=b0_res["b0_primal_solution"],
        b0_obj=b0_res["b0_primal_obj"],
        learn_t_available_monotonic=best_any_t_avail,
        b0_t_available_monotonic=b0_res["b0_t_available_monotonic"],
        arm_deadline=arm_deadline,
        b0_reservation_ok=b0_res["b0_reservation_ok"],
    )

    observed_wall_sec = time.perf_counter() - t_arm0
    ledger.wall_sec = observed_wall_sec
    scorer_fp_after = scorer.fingerprint()
    earliest_stat = bound_ledger.earliest_stat_certificate()
    earliest_g2 = bound_ledger.earliest_global_certificate()
    t_stat_2pct = earliest_stat.t_cert_rel_sec if earliest_stat is not None else math.inf
    t_g2_2pct = earliest_g2.t_cert_rel_sec if earliest_g2 is not None else math.inf

    return {
        "arm_name": "Monolithic Static-RQ",
        "dynamic_enabled": False,
        "online_feedback_active": False,
        "geometry_tag": scorer.geometry_tag,
        "target_id": str(target_id),
        "archive_id": str(archive_id),
        "scorer_fingerprint": scorer_fp_after,
        "scorer_immutable_ok": bool(scorer_fp_before == scorer_fp_after),
        "initial_q_hat": float(scorer.q_0) if math.isfinite(scorer.q_0) else "+inf",
        "final_q_hat": float(scorer.q_0) if math.isfinite(scorer.q_0) else "+inf",
        "monotone_expansion_count": 0,
        "extra_delta_cut_spent": 0.0,
        "epoch_state_hashes": [stream.current_state_hash()],
        "generator_state_hash_mutated_after_ep0": False,
        "milp_status": milp_status,
        "proposal_provenance": proposal_log,
        "bound_ledger_audit": bound_ledger.export_audit(),
        "bound_ledger": bound_ledger,
        "total_lp_completed": int(total_lp),
        "total_unfiltered_probes_completed": int(total_probes),
        "in_region_screened": int(screened),
        "in_region_rejected": int(rejected),
        "total_milp_nodes": int(total_milp_nodes),
        "learning_wall_sec": float(learning_wall_sec),
        "observed_wall_sec": float(observed_wall_sec),
        "total_horizon_sec": float(cfg.total_horizon_sec),
        "learning_cap_sec": float(cfg.learning_cap_sec),
        "learning_work_cutoff_rel_sec": float(learning_work_cutoff - t_arm0),
        "b0_budget_sec": float(cfg.b0_budget_sec),
        "b0_reservation_ok": bool(b0_res["b0_reservation_ok"]),
        "b0_start_rel_sec": float(b0_res["b0_start_rel_sec"]),
        "b0_deadline_rel_sec": float(b0_res["b0_deadline_rel_sec"]),
        "budget_contract_failed": bool(b0_res["budget_contract_failed"]),
        "budget_contract_failure_reason": b0_res["budget_contract_failure_reason"],
        "valid_30s_service_result": bool(b0_res["valid_30s_service_result"]),
        "b0_audit": {k: v for k, v in b0_res.items() if k != "b0_primal_solution"},
        "J_learn": pathwise["J_learn"],
        "J_b0_actual": pathwise["J_b0_actual"],
        "J_out": pathwise["J_out"],
        "final_primal_value": pathwise["J_out"],
        "final_primal_solution": pathwise["output_solution"],
        "output_solution": pathwise["output_solution"],
        "output_solution_hash": pathwise["output_solution_hash"],
        "output_source": pathwise["output_source"],
        "output_t_available_monotonic": pathwise["output_t_available_monotonic"],
        "output_t_available_rel_sec": _mono_to_arm_rel(
            pathwise["output_t_available_monotonic"],
            t_arm0,
            arm_deadline,
            cfg.total_horizon_sec,
        ),
        "b0_pathwise_protected": pathwise["b0_pathwise_protected"],
        "T_stat_2pct": float(t_stat_2pct),
        "delivered_stat_2pct": bool(math.isfinite(t_stat_2pct)),
        "stat_cert_epoch": earliest_stat.region_epoch if earliest_stat is not None else None,
        "stat_cert_bound_scope": earliest_stat.bound_scope if earliest_stat is not None else None,
        "stat_cert_before_first_update": bool(math.isfinite(t_stat_2pct)),
        "T_global_2pct": float(t_g2_2pct),
        "delivered_global_2pct": bool(math.isfinite(t_g2_2pct)),
        "early_stop_stat_wall_sec": float(t_stat_2pct if math.isfinite(t_stat_2pct) else observed_wall_sec),
        "incumbent_events": _merge_incumbent_events(all_incumbent_events),
        "cost_ledger": ledger,
    }


# ---------------------------------------------------------------------------
# 8. Fixed Half-Half Cut/Gen Portfolio & Nearest-Context + LPComp (§6.2)
# ---------------------------------------------------------------------------


def run_cut_gen_portfolio_arm(
    *,
    inst: TrackACFLPInstance,
    ctx: StructuredContext,
    scorer: FrozenScorerSpec,
    base_generator: Any,
    target_id: str,
    archive_id: str = "arch_0",
    base_seed: int = 0,
    config: Optional[DynamicProtocolConfig] = None,
) -> Dict[str, Any]:
    """Fixed half-half learning budget portfolio: 12s Cut-Only + 12s Gen+LPComp + 6s protected B_0."""
    cfg = config or DynamicProtocolConfig()
    torch.set_num_threads(1)
    scorer_fp_before = scorer.fingerprint()
    t_arm0 = time.perf_counter()
    arm_deadline = t_arm0 + float(cfg.total_horizon_sec)
    learn_deadline = t_arm0 + float(cfg.learning_cap_sec)
    learning_work_cutoff = compute_learning_work_cutoff(
        t_arm0=t_arm0,
        learning_cap_sec=cfg.learning_cap_sec,
        teardown_buffer_sec=cfg.teardown_buffer_sec,
    )
    cut_deadline = min(t_arm0 + float(cfg.portfolio_cut_budget_sec), learning_work_cutoff)

    dom_0 = scorer.build_domain(ctx, q_hat=scorer.q_0)
    dom_0_sig = compute_domain_signature_hash(dom_0)
    dom_0_full = _domain_is_effectively_full(dom_0, ctx)
    full_sig = compute_domain_signature_hash(FullDomainCut(ctx))

    bound_ledger = RegionBoundLedger()
    bound_ledger.register_epoch(0, dom_0_sig, scorer.q_0, dom_0_full)
    ledger = CostBreakdown()
    all_incumbent_events: List[Tuple[float, float]] = []

    best_any_x: Optional[np.ndarray] = None
    best_any_obj = math.inf
    best_any_source = "none"
    best_any_t_avail: Optional[float] = None
    total_nodes = 0

    # Half 1 (0–12s): R_0 Cut-Only restricted MILP
    t_c0_rel = time.perf_counter() - t_arm0
    rem_cut = cut_deadline - time.perf_counter()
    cut_status = "deadline_exhausted_before_solve"
    if rem_cut > 0.01:
        c_rec, c_tel = solve_milp_with_discovery(
            inst,
            time_limit=float(rem_cut),
            mip_rel_gap=float(cfg.mip_rel_gap),
            random_seed=_det_seed("bmp_r5_portfolio_cut", inst.instance_id, base_seed),
            warmstart_x=None,
            cut_constraints=None if dom_0_full else dom_0,
            is_restricted_domain=not dom_0_full,
            r_cut=0.0 if dom_0_full else float(cfg.r_cut),
            r_target=float(cfg.r_target),
            region_epoch=0,
            deadline_monotonic=cut_deadline,
        )
        cut_status = str(c_rec.status)
        total_nodes += int(c_tel["mip_node_count"])
        ledger.oracle_calls += 1
        ledger.subsolve_sec += float(c_tel["observed_wall_sec"])
        c_dual = float(c_tel["achieved_dual_L"])
        c_primal = float(c_tel["achieved_primal_U"])
        c_scope = str(c_tel["bound_scope"])
        c_dual_t_avail = c_tel.get("dual_t_available_monotonic")
        if (
            math.isfinite(c_dual)
            and abs(c_dual) < 1e18
            and _is_available_within_deadline(c_dual_t_avail, arm_deadline)
        ):
            bound_ledger.record_lower_bound(
                0, c_scope, c_dual, domain_signature_hash=dom_0_sig, source="portfolio_cut_half"
            )
        c_pre = float(c_tel["build_sec"]) + float(c_tel["warmstart_prep_sec"])
        for ev_t, ev_u in c_tel.get("incumbent_events", []):
            rt = _censor_rel_time(t_c0_rel + c_pre + float(ev_t), cfg.total_horizon_sec)
            if math.isfinite(rt) and math.isfinite(float(ev_u)):
                all_incumbent_events.append((rt, float(ev_u)))
        c_primal_t_avail = c_tel.get("primal_t_available_monotonic")
        if (
            c_rec.primal_solution is not None
            and math.isfinite(float(c_rec.primal_value))
            and c_tel.get("domain_subject_ok", False)
            and c_tel.get("primal_within_deadline", False)
            and _is_available_within_deadline(c_primal_t_avail, arm_deadline)
            and float(c_rec.primal_value) < best_any_obj - 1e-9
        ):
            best_any_obj = float(c_rec.primal_value)
            best_any_x = c_rec.primal_solution.copy()
            best_any_source = "portfolio_cut_half"
            best_any_t_avail = float(c_primal_t_avail)  # type: ignore[arg-type]
        t_st = _mono_to_arm_rel(
            c_tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_deadline, cfg.total_horizon_sec
        )
        if (
            c_tel.get("delivered_stat_within_deadline")
            and math.isfinite(t_st)
            and _is_available_within_deadline(c_dual_t_avail, arm_deadline)
            and _is_available_within_deadline(c_primal_t_avail, arm_deadline)
        ):
            try:
                bound_ledger.record_stat_certificate(
                    region_epoch=0,
                    bound_scope=c_scope,
                    domain_signature_hash=dom_0_sig,
                    achieved_primal_U=c_primal,
                    achieved_dual_L=c_dual,
                    t_cert_rel_sec=t_st,
                    r_cut=0.0 if dom_0_full else float(cfg.r_cut),
                    r_target=float(cfg.r_target),
                )
            except ValueError:
                pass

    # Half 2 (12–24s): Full-Domain Q_0 + LPComp + Full-Domain MILP clamped by unified learning_work_cutoff!
    gen_model = _clone_generator_for_arm(base_generator, ctx.instance_id)
    stream = ExogenousInnovationGeneratorStream(
        gen_model, ctx, target_id=target_id, archive_id=archive_id
    )
    gen_deadline = min(time.perf_counter() + float(cfg.portfolio_gen_budget_sec), learning_work_cutoff)
    best_gen_x: Optional[np.ndarray] = None
    best_gen_obj = math.inf
    lp_done = 0
    for p_idx in range(int(cfg.portfolio_gen_lp_quota)):
        if time.perf_counter() >= gen_deadline - 0.01:
            break
        prop = stream.draw_proposal(
            epoch=0, proposal_idx=p_idx, region_epoch=1, domain_signature=full_sig
        )
        ledger.generation_sec += float(prop["gen_sec"])
        lp_res = solve_fixed_y_lp_completion(inst, prop["y_bin"], deadline_monotonic=gen_deadline)
        ledger.add(lp_res["cost_ledger"])
        lp_done += 1
        lp_t_avail = lp_res.get("t_available_monotonic")
        if (
            lp_res["status_ok"]
            and lp_res["solution"] is not None
            and _is_available_within_deadline(lp_t_avail, arm_deadline)
        ):
            sol_x = np.asarray(lp_res["solution"], dtype=np.float64).ravel()
            lp_obj = float(lp_res["objective"])
            rt = _mono_to_arm_rel(lp_t_avail, t_arm0, arm_deadline, cfg.total_horizon_sec)
            if math.isfinite(rt):
                all_incumbent_events.append((rt, lp_obj))
            if lp_obj < best_gen_obj - 1e-9:
                best_gen_obj = lp_obj
                best_gen_x = sol_x.copy()
            if lp_obj < best_any_obj - 1e-9:
                best_any_obj = lp_obj
                best_any_x = sol_x.copy()
                best_any_source = "portfolio_gen_lpcomp"
                best_any_t_avail = float(lp_t_avail)  # type: ignore[arg-type]

    gen_milp_status = "deadline_exhausted_before_solve"
    rem_gen = gen_deadline - time.perf_counter()
    if rem_gen > 0.01:
        t_g0_rel = time.perf_counter() - t_arm0
        g_rec, g_tel = solve_milp_with_discovery(
            inst,
            time_limit=float(rem_gen),
            mip_rel_gap=float(cfg.mip_rel_gap),
            random_seed=_det_seed("bmp_r5_portfolio_gen", inst.instance_id, base_seed),
            warmstart_x=best_gen_x,
            cut_constraints=None,
            is_restricted_domain=False,
            r_cut=0.0,
            r_target=float(cfg.r_target),
            region_epoch=1,
            deadline_monotonic=gen_deadline,
        )
        gen_milp_status = str(g_rec.status)
        total_nodes += int(g_tel["mip_node_count"])
        ledger.oracle_calls += 1
        ledger.subsolve_sec += float(g_tel["observed_wall_sec"])
        g_dual = float(g_tel["achieved_dual_L"])
        g_primal = float(g_tel["achieved_primal_U"])
        g_dual_t_avail = g_tel.get("dual_t_available_monotonic")
        if (
            math.isfinite(g_dual)
            and abs(g_dual) < 1e18
            and _is_available_within_deadline(g_dual_t_avail, arm_deadline)
        ):
            bound_ledger.record_lower_bound(
                1, "global", g_dual, domain_signature_hash=full_sig, source="portfolio_gen_half"
            )
        g_pre = float(g_tel["build_sec"]) + float(g_tel["warmstart_prep_sec"])
        for ev_t, ev_u in g_tel.get("incumbent_events", []):
            rt = _censor_rel_time(t_g0_rel + g_pre + float(ev_t), cfg.total_horizon_sec)
            if math.isfinite(rt) and math.isfinite(float(ev_u)):
                all_incumbent_events.append((rt, float(ev_u)))
        g_primal_t_avail = g_tel.get("primal_t_available_monotonic")
        if (
            g_rec.primal_solution is not None
            and math.isfinite(float(g_rec.primal_value))
            and g_tel.get("domain_subject_ok", False)
            and g_tel.get("primal_within_deadline", False)
            and _is_available_within_deadline(g_primal_t_avail, arm_deadline)
            and float(g_rec.primal_value) < best_any_obj - 1e-9
        ):
            best_any_obj = float(g_rec.primal_value)
            best_any_x = g_rec.primal_solution.copy()
            best_any_source = "portfolio_gen_milp"
            best_any_t_avail = float(g_primal_t_avail)  # type: ignore[arg-type]
        t_g2 = _mono_to_arm_rel(
            g_tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_deadline, cfg.total_horizon_sec
        )
        if (
            g_tel.get("delivered_global_2pct_within_deadline")
            and math.isfinite(t_g2)
            and _is_available_within_deadline(g_dual_t_avail, arm_deadline)
            and _is_available_within_deadline(g_primal_t_avail, arm_deadline)
        ):
            try:
                bound_ledger.record_global_certificate(
                    region_epoch=1,
                    domain_signature_hash=full_sig,
                    achieved_primal_U=g_primal,
                    achieved_dual_L=g_dual,
                    t_cert_rel_sec=t_g2,
                    r_target=float(cfg.r_target),
                )
                bound_ledger.record_stat_certificate(
                    region_epoch=1,
                    bound_scope="global",
                    domain_signature_hash=full_sig,
                    achieved_primal_U=g_primal,
                    achieved_dual_L=g_dual,
                    t_cert_rel_sec=t_g2,
                    r_cut=0.0,
                    r_target=float(cfg.r_target),
                )
            except ValueError:
                pass

    learning_wall_sec = time.perf_counter() - t_arm0

    # Protected B_0 (24–30s)
    b0_seed = _det_seed("bmp_r5_protected_b0", inst.instance_id, base_seed)
    b0_res = _run_protected_b0_branch(
        inst=inst,
        ctx=ctx,
        b0_seed=b0_seed,
        b0_budget_sec=cfg.b0_budget_sec,
        arm_deadline=arm_deadline,
        t_arm0=t_arm0,
        horizon_sec=cfg.total_horizon_sec,
        mip_rel_gap=cfg.mip_rel_gap,
        r_target=cfg.r_target,
        bound_ledger=bound_ledger,
        b0_epoch_tag=2,
    )
    all_incumbent_events.extend(b0_res["b0_events_rel"])
    total_nodes += int(b0_res["b0_mip_node_count"])
    if b0_res["b0_reservation_ok"]:
        ledger.oracle_calls += 1
    ledger.subsolve_sec += float(b0_res["b0_observed_wall_sec"])

    pathwise = _select_pathwise_protected_output(
        inst=inst,
        learn_sol=best_any_x,
        learn_obj=best_any_obj,
        learn_source=best_any_source,
        b0_sol=b0_res["b0_primal_solution"],
        b0_obj=b0_res["b0_primal_obj"],
        learn_t_available_monotonic=best_any_t_avail,
        b0_t_available_monotonic=b0_res["b0_t_available_monotonic"],
        arm_deadline=arm_deadline,
        b0_reservation_ok=b0_res["b0_reservation_ok"],
    )

    observed_wall_sec = time.perf_counter() - t_arm0
    ledger.wall_sec = observed_wall_sec
    earliest_stat = bound_ledger.earliest_stat_certificate()
    earliest_g2 = bound_ledger.earliest_global_certificate()
    t_stat = earliest_stat.t_cert_rel_sec if earliest_stat is not None else math.inf
    t_g2 = earliest_g2.t_cert_rel_sec if earliest_g2 is not None else math.inf

    return {
        "arm_name": "Cut/Gen Portfolio",
        "dynamic_enabled": False,
        "online_feedback_active": False,
        "geometry_tag": scorer.geometry_tag,
        "target_id": str(target_id),
        "archive_id": str(archive_id),
        "scorer_fingerprint": scorer.fingerprint(),
        "scorer_immutable_ok": bool(scorer.fingerprint() == scorer_fp_before),
        "cut_half_status": cut_status,
        "gen_half_status": gen_milp_status,
        "total_lp_completed": int(lp_done),
        "total_milp_nodes": int(total_nodes),
        "learning_wall_sec": float(learning_wall_sec),
        "observed_wall_sec": float(observed_wall_sec),
        "total_horizon_sec": float(cfg.total_horizon_sec),
        "learning_cap_sec": float(cfg.learning_cap_sec),
        "learning_work_cutoff_rel_sec": float(learning_work_cutoff - t_arm0),
        "b0_budget_sec": float(cfg.b0_budget_sec),
        "b0_reservation_ok": bool(b0_res["b0_reservation_ok"]),
        "b0_start_rel_sec": float(b0_res["b0_start_rel_sec"]),
        "b0_deadline_rel_sec": float(b0_res["b0_deadline_rel_sec"]),
        "budget_contract_failed": bool(b0_res["budget_contract_failed"]),
        "budget_contract_failure_reason": b0_res["budget_contract_failure_reason"],
        "valid_30s_service_result": bool(b0_res["valid_30s_service_result"]),
        "b0_audit": {k: v for k, v in b0_res.items() if k != "b0_primal_solution"},
        "bound_ledger_audit": bound_ledger.export_audit(),
        "bound_ledger": bound_ledger,
        "J_learn": pathwise["J_learn"],
        "J_b0_actual": pathwise["J_b0_actual"],
        "J_out": pathwise["J_out"],
        "final_primal_value": pathwise["J_out"],
        "final_primal_solution": pathwise["output_solution"],
        "output_solution": pathwise["output_solution"],
        "output_solution_hash": pathwise["output_solution_hash"],
        "output_source": pathwise["output_source"],
        "output_t_available_monotonic": pathwise["output_t_available_monotonic"],
        "output_t_available_rel_sec": _mono_to_arm_rel(
            pathwise["output_t_available_monotonic"],
            t_arm0,
            arm_deadline,
            cfg.total_horizon_sec,
        ),
        "b0_pathwise_protected": pathwise["b0_pathwise_protected"],
        "T_stat_2pct": float(t_stat),
        "delivered_stat_2pct": bool(math.isfinite(t_stat)),
        "T_global_2pct": float(t_g2),
        "delivered_global_2pct": bool(math.isfinite(t_g2)),
        "early_stop_stat_wall_sec": float(t_stat if math.isfinite(t_stat) else observed_wall_sec),
        "incumbent_events": _merge_incumbent_events(all_incumbent_events),
        "cost_ledger": ledger,
    }


def run_nearest_context_lpcomp_arm(
    *,
    inst: TrackACFLPInstance,
    ctx: StructuredContext,
    archive_contexts: Sequence[StructuredContext],
    archive_solutions: Sequence[np.ndarray],
    target_id: str,
    archive_id: str = "arch_0",
    base_seed: int = 0,
    config: Optional[DynamicProtocolConfig] = None,
) -> Dict[str, Any]:
    """Nearest-Context Retrieval in Archive + Metered LPComp + Full-Domain MILP (GPT-6 Pro §6.2).

    Uses standardized invariant pre-decision context features (`extract_invariant_context_features`)
    to retrieve nearest archive tasks and permutation-equivariantly maps their binary decisions
    onto target facilities via `canonical_item_permutation`.
    """
    if len(archive_contexts) != len(archive_solutions) or len(archive_contexts) == 0:
        raise ValueError("archive_contexts and archive_solutions must be non-empty and equal length")

    cfg = config or DynamicProtocolConfig()
    torch.set_num_threads(1)
    t_arm0 = time.perf_counter()
    arm_deadline = t_arm0 + float(cfg.total_horizon_sec)
    ledger = CostBreakdown()
    all_incumbent_events: List[Tuple[float, float]] = []

    t_ret0 = time.perf_counter()
    phi_arch = np.stack([extract_invariant_context_features(c) for c in archive_contexts], axis=0)
    phi_mean = np.mean(phi_arch, axis=0)
    phi_std = np.maximum(np.std(phi_arch, axis=0), 1e-6)
    phi_arch_norm = (phi_arch - phi_mean[None, :]) / phi_std[None, :]
    phi_tgt_norm = (extract_invariant_context_features(ctx) - phi_mean) / phi_std
    dists = np.linalg.norm(phi_arch_norm - phi_tgt_norm[None, :], axis=1)
    nn_order = np.argsort(dists, kind="mergesort").tolist()

    inv_perm_target = np.argsort(canonical_item_permutation(ctx.item_features))
    seen_y: set[str] = set()
    retrieved_candidates: List[Tuple[int, float, np.ndarray]] = []
    for idx in nn_order:
        src_ctx = archive_contexts[idx]
        src_sol = np.asarray(archive_solutions[idx], dtype=np.float64).ravel()
        src_perm = canonical_item_permutation(src_ctx.item_features)
        y_src = np.round(np.clip(src_sol[src_ctx.bin_indices], 0.0, 1.0))
        y_mapped = y_src[src_perm][inv_perm_target]
        yh = exact_vector_hash(y_mapped)
        if yh is not None and yh not in seen_y:
            seen_y.add(yh)
            retrieved_candidates.append((int(idx), float(dists[idx]), y_mapped))
            if len(retrieved_candidates) >= int(cfg.nn_lp_quota):
                break
    ret_sec = time.perf_counter() - t_ret0
    ledger.generation_sec += ret_sec

    best_x: Optional[np.ndarray] = None
    best_obj = math.inf
    best_t_avail: Optional[float] = None
    lp_done = 0
    for src_idx, _dist, y_cand in retrieved_candidates:
        if time.perf_counter() >= arm_deadline - 0.01:
            break
        lp_res = solve_fixed_y_lp_completion(inst, y_cand, deadline_monotonic=arm_deadline)
        ledger.add(lp_res["cost_ledger"])
        lp_done += 1
        lp_t_avail = lp_res.get("t_available_monotonic")
        if (
            lp_res["status_ok"]
            and lp_res["solution"] is not None
            and _is_available_within_deadline(lp_t_avail, arm_deadline)
        ):
            sol_x = np.asarray(lp_res["solution"], dtype=np.float64).ravel()
            val = float(lp_res["objective"])
            rt = _mono_to_arm_rel(lp_t_avail, t_arm0, arm_deadline, cfg.total_horizon_sec)
            if math.isfinite(rt):
                all_incumbent_events.append((rt, val))
            if val < best_obj - 1e-9:
                best_obj = val
                best_x = sol_x.copy()
                best_t_avail = float(lp_t_avail)  # type: ignore[arg-type]

    rem_milp = arm_deadline - time.perf_counter()
    milp_status = "deadline_exhausted_before_solve"
    milp_nodes = 0
    t_g2 = math.inf
    delivered_g2 = False
    if rem_milp > 0.01:
        t_m0_rel = time.perf_counter() - t_arm0
        m_rec, m_tel = solve_milp_with_discovery(
            inst,
            time_limit=float(rem_milp),
            mip_rel_gap=float(cfg.mip_rel_gap),
            random_seed=_det_seed("bmp_r5_nn_milp", inst.instance_id, base_seed),
            warmstart_x=best_x,
            cut_constraints=None,
            is_restricted_domain=False,
            r_cut=0.0,
            r_target=float(cfg.r_target),
            region_epoch=0,
            deadline_monotonic=arm_deadline,
        )
        milp_status = str(m_rec.status)
        milp_nodes = int(m_tel["mip_node_count"])
        ledger.oracle_calls += 1
        ledger.subsolve_sec += float(m_tel["observed_wall_sec"])
        m_pre = float(m_tel["build_sec"]) + float(m_tel["warmstart_prep_sec"])
        for ev_t, ev_u in m_tel.get("incumbent_events", []):
            rt = _censor_rel_time(t_m0_rel + m_pre + float(ev_t), cfg.total_horizon_sec)
            if math.isfinite(rt) and math.isfinite(float(ev_u)):
                all_incumbent_events.append((rt, float(ev_u)))
        m_primal_t_avail = m_tel.get("primal_t_available_monotonic")
        if (
            m_rec.primal_solution is not None
            and math.isfinite(float(m_rec.primal_value))
            and m_tel.get("domain_subject_ok", False)
            and m_tel.get("primal_within_deadline", False)
            and _is_available_within_deadline(m_primal_t_avail, arm_deadline)
            and float(m_rec.primal_value) < best_obj - 1e-9
        ):
            best_obj = float(m_rec.primal_value)
            best_x = m_rec.primal_solution.copy()
            best_t_avail = float(m_primal_t_avail)  # type: ignore[arg-type]
        t_g2 = _mono_to_arm_rel(
            m_tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_deadline, cfg.total_horizon_sec
        )
        delivered_g2 = bool(m_tel.get("delivered_global_2pct_within_deadline") and math.isfinite(t_g2))

    observed_wall_sec = time.perf_counter() - t_arm0
    ledger.wall_sec = observed_wall_sec
    return {
        "arm_name": "Nearest-Context + LPComp",
        "dynamic_enabled": False,
        "online_feedback_active": False,
        "target_id": str(target_id),
        "archive_id": str(archive_id),
        "n_archive_tasks": int(len(archive_contexts)),
        "n_unique_nn_retrieved": int(len(retrieved_candidates)),
        "nearest_neighbor_distances": [round(d, 6) for _, d, _ in retrieved_candidates[:5]],
        "retrieval_sec": float(ret_sec),
        "total_lp_completed": int(lp_done),
        "milp_status": milp_status,
        "total_milp_nodes": int(milp_nodes),
        "observed_wall_sec": float(observed_wall_sec),
        "J_out": best_obj,
        "final_primal_value": best_obj,
        "final_primal_solution": best_x,
        "output_solution": best_x,
        "output_solution_hash": exact_vector_hash(best_x),
        "output_t_available_monotonic": best_t_avail,
        "output_t_available_rel_sec": _mono_to_arm_rel(
            best_t_avail, t_arm0, arm_deadline, cfg.total_horizon_sec
        ),
        "T_stat_2pct": float(t_g2),
        "delivered_stat_2pct": delivered_g2,
        "T_global_2pct": float(t_g2),
        "delivered_global_2pct": delivered_g2,
        "early_stop_stat_wall_sec": float(t_g2 if delivered_g2 else observed_wall_sec),
        "incumbent_events": _merge_incumbent_events(all_incumbent_events),
        "cost_ledger": ledger,
    }


# ---------------------------------------------------------------------------
# 9. Ex-Post Audit Helpers (NEVER passed to online arms!)
# ---------------------------------------------------------------------------


def evaluate_ex_post_discovery(
    arm_result: Dict[str, Any],
    l_ref: float,
    *,
    horizon_sec: float = TOTAL_HORIZON_SEC,
    rel_tol: float = 0.02,
) -> Dict[str, Any]:
    """Compute ex-post `T_K_2pct` and `rel_gap_to_L_ref` strictly AFTER arm termination."""
    lr = float(l_ref)
    j_out = float(arm_result.get("J_out", math.inf))
    events = arm_result.get("incumbent_events", [])
    if math.isfinite(lr) and lr > 0.0:
        thresh = (1.0 + float(rel_tol)) * lr
        raw_tk = first_hit_from_events(events, thresh)
        tk = _censor_rel_time(raw_tk, horizon_sec)
        rel_gap = max(0.0, (j_out - lr) / lr) if math.isfinite(j_out) else math.inf
    else:
        tk = math.inf
        rel_gap = math.inf
    return {
        "T_K_2pct": float(tk),
        "hit_K_2pct": bool(math.isfinite(tk)),
        "rel_gap_to_L_ref": float(rel_gap),
    }


def compare_dynamic_vs_static_provenance(
    dynamic_res: Dict[str, Any],
    static_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Audit exogenous innovation coupling between Dynamic-RQ and Epoch-Matched Static-RQ (§4.4).

    Verifies:
    - Epoch 0 shared `innovation_id`s have identical `generator_state_hash` and identical `raw_candidate_hash`.
    - Epoch 1+ shared `innovation_id`s have mutated `generator_state_hash` in Dynamic-RQ and
      measures exact `raw_candidate_hash` & `y_candidate_hash` divergence rates!
    """
    dyn_by_id = {p["innovation_id"]: p for p in dynamic_res.get("proposal_provenance", [])}
    sta_by_id = {p["innovation_id"]: p for p in static_res.get("proposal_provenance", [])}
    shared_ids = sorted(set(dyn_by_id.keys()) & set(sta_by_id.keys()))

    ep0_matched = 0
    ep0_state_identical = 0
    ep0_raw_identical = 0
    ep0_y_identical = 0

    post_ep0_matched = 0
    post_ep0_state_mutated = 0
    post_ep0_raw_diverged = 0
    post_ep0_y_diverged = 0

    for iid in shared_ids:
        dp = dyn_by_id[iid]
        sp = sta_by_id[iid]
        if int(dp["epoch"]) == 0:
            ep0_matched += 1
            if dp["generator_state_hash"] == sp["generator_state_hash"]:
                ep0_state_identical += 1
            if dp["raw_candidate_hash"] == sp["raw_candidate_hash"]:
                ep0_raw_identical += 1
            if dp["y_candidate_hash"] == sp["y_candidate_hash"]:
                ep0_y_identical += 1
        else:
            post_ep0_matched += 1
            if dp["generator_state_hash"] != sp["generator_state_hash"]:
                post_ep0_state_mutated += 1
            if dp["raw_candidate_hash"] != sp["raw_candidate_hash"]:
                post_ep0_raw_diverged += 1
            if dp["y_candidate_hash"] != sp["y_candidate_hash"]:
                post_ep0_y_diverged += 1

    return {
        "n_shared_innovation_ids": int(len(shared_ids)),
        "epoch0_matched": int(ep0_matched),
        "epoch0_state_hash_identical": int(ep0_state_identical),
        "epoch0_raw_hash_identical": int(ep0_raw_identical),
        "epoch0_y_hash_identical": int(ep0_y_identical),
        "epoch0_bit_identical_ok": bool(
            ep0_matched > 0
            and ep0_state_identical == ep0_matched
            and ep0_raw_identical == ep0_matched
            and ep0_y_identical == ep0_matched
        ),
        "post_epoch0_matched": int(post_ep0_matched),
        "post_epoch0_state_hash_mutated": int(post_ep0_state_mutated),
        "post_epoch0_raw_hash_diverged": int(post_ep0_raw_diverged),
        "post_epoch0_y_hash_diverged": int(post_ep0_y_diverged),
        "post_epoch0_state_mutation_ok": bool(
            post_ep0_matched > 0 and post_ep0_state_mutated == post_ep0_matched
        ),
        "post_epoch0_raw_divergence_ok": bool(post_ep0_raw_diverged > 0),
        "post_epoch0_y_divergence_rate": (
            float(post_ep0_y_diverged) / float(post_ep0_matched) if post_ep0_matched > 0 else 0.0
        ),
        "post_epoch0_raw_divergence_rate": (
            float(post_ep0_raw_diverged) / float(post_ep0_matched) if post_ep0_matched > 0 else 0.0
        ),
    }
