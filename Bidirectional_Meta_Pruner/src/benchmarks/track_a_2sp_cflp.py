"""Track A Benchmark: Finite-Support 2-Stage Stochastic CFLP with Continuous LP Recourse.

Implements v1.2.1 contracts (P0-1, P0-4, P0-5, P0-7, GPT-6 Pro §4.2):
- First-stage decisions: binary facility opening y_i in {0, 1} + continuous capacity expansion
  u_i in [0, u_i^max], coupled via 0 <= u_i <= u_i^max * y_i (d_bin = n_fac, d_cont = n_fac).
- Second-stage recourse (s = 1..S): continuous transportation LP meeting customer demands d_{j,s}
  with shipping costs c_{i,j} and unmet-demand penalty M_pen (complete recourse for every valid
  first-stage decision).
- Permutation-equivariant StructuredContext builder, canonical codec (`encode_solution`,
  `decode_solution`), and `repair_candidate` reporting strictly distinct `distance_moved` (L2 norm)
  and `objective_delta_bound` (exact dual-derived Lipschitz cost upper bound, P0-7).
- Single-threaded (`threads = 1`) `highspy` solver wrapper:
  - `solve_full_milp` & `solve_full_milp_with_telemetry` with verified `setSolution` logging
    separating `api_call_ok`, `candidate_feasible`, `warmstart_accepted`, and `warmstart_improved`.
  - `solve_restricted_milp` explicitly flagging `is_restricted_domain=True`.
  - `verify_first_stage_lp_recourse` solving S continuous transportation LPs deterministically.
  - `find_epsilon_opt_witness` (P0-1) finding & verifying a primal witness in
    K_i(epsilon_opt) = {x in F_i : J_i(x) <= L_i + epsilon_opt} and NEVER returning a score-MIP
    dual lower bound.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import tempfile
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple, Union

import highspy
import numpy as np
from scipy import sparse

from src.core.interfaces import (
    CostBreakdown,
    CutDomain,
    RepairResult,
    StructuredContext,
    TruthRecord,
    ValidityKind,
    VerificationDecision,
    VerificationResult,
    VerificationScope,
)
from src.stalagmite.l1_parametric_law import (
    canonical_item_permutation,
    has_tied_item_features,
)


def get_highspy_version() -> str:
    """Return exact installed highspy / HiGHS version string."""
    try:
        pkg_ver = importlib.metadata.version("highspy")
    except importlib.metadata.PackageNotFoundError:
        pkg_ver = "unknown"
    h = highspy.Highs()
    core_ver = h.version() if hasattr(h, "version") else pkg_ver
    return str(core_ver if core_ver else pkg_ver)


def _sha256_arrays(*arrays: np.ndarray, prefix: str = "") -> str:
    h = hashlib.sha256()
    if prefix:
        h.update(prefix.encode("utf-8"))
    for arr in arrays:
        contig = np.ascontiguousarray(np.round(np.asarray(arr, dtype=np.float64), decimals=12))
        h.update(str(contig.shape).encode("utf-8"))
        h.update(contig.tobytes())
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class TrackACFLPInstance:
    """Finite-support 2-stage stochastic capacitated facility location instance."""

    instance_id: str
    n_fac: int
    n_cust: int
    n_scen: int
    fixed_cost: np.ndarray  # (n_fac,)
    expansion_cost: np.ndarray  # (n_fac,)
    base_capacity: np.ndarray  # (n_fac,)
    max_expansion: np.ndarray  # (n_fac,)
    ship_cost: np.ndarray  # (n_fac, n_cust)
    demands: np.ndarray  # (n_scen, n_cust)
    scenario_probs: np.ndarray  # (n_scen,)
    penalty_unmet: float
    facility_coords: np.ndarray  # (n_fac, 2)
    customer_coords: np.ndarray  # (n_cust, 2)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return 2 * self.n_fac

    @property
    def instance_hash(self) -> str:
        return _sha256_arrays(
            self.fixed_cost,
            self.expansion_cost,
            self.base_capacity,
            self.max_expansion,
            self.ship_cost,
            np.array([self.penalty_unmet], dtype=np.float64),
            prefix=f"cflp_n{self.n_fac}_m{self.n_cust}",
        )

    @property
    def scenario_hash(self) -> str:
        return _sha256_arrays(
            self.demands,
            self.scenario_probs,
            prefix=f"scen_s{self.n_scen}",
        )


def generate_track_a_instance(
    instance_id: str,
    n_fac: int = 12,
    n_cust: int = 24,
    n_scen: int = 8,
    seed: int = 101,
    family_regime: str = "balanced",
) -> TrackACFLPInstance:
    """Generate a deterministic, nontrivial 2-stage stochastic CFLP instance.

    Separates structural network generation stream from scenario demand stream so the exact
    same 12-facility network can be evaluated at S=8 and S=32 scenarios cleanly.
    family_regime scales capacity proportionally to demand.
    """
    net_rng = np.random.default_rng(seed)
    scen_rng = np.random.default_rng(seed + 7919)

    # Spatial layout with 3 regional demand clusters to induce multimodal hub configurations
    hub_centers = net_rng.uniform(0.15, 0.85, size=(3, 2))
    fac_clusters = net_rng.integers(0, 3, size=n_fac)
    facility_coords = np.clip(
        hub_centers[fac_clusters] + net_rng.normal(0.0, 0.16, size=(n_fac, 2)), 0.0, 1.0
    )

    cust_clusters = net_rng.integers(0, 3, size=n_cust)
    customer_coords = np.clip(
        hub_centers[cust_clusters] + net_rng.normal(0.0, 0.14, size=(n_cust, 2)), 0.0, 1.0
    )

    dist_mat = np.linalg.norm(
        facility_coords[:, None, :] - customer_coords[None, :, :], axis=-1
    )
    congestion_mult = net_rng.uniform(0.90, 1.15, size=(n_fac, n_cust))
    ship_cost = 12.0 + 42.0 * dist_mat * congestion_mult

    # Nominal customer demand profile
    base_demand = net_rng.uniform(8.0, 22.0, size=n_cust)
    if family_regime == "high_demand":
        base_demand *= 1.25
    elif family_regime == "low_demand":
        base_demand *= 0.80
    mean_total_demand = float(np.sum(base_demand))

    # Facility capacities & cost tradeoffs (large high-fixed-cost hubs vs nimble local sites)
    tier = net_rng.uniform(0.0, 1.0, size=n_fac)
    avg_cap = (1.55 * mean_total_demand) / float(n_fac)
    base_capacity = avg_cap * (0.65 + 0.85 * tier)
    max_expansion = base_capacity * net_rng.uniform(0.45, 0.75, size=n_fac)

    # Economies of scale create nontrivial LP-relaxation fractionality & branching work
    fixed_cost = 95.0 + 1.85 * base_capacity * net_rng.uniform(0.88, 1.14, size=n_fac)
    expansion_cost = net_rng.uniform(2.6, 4.1, size=n_fac) * (1.12 - 0.25 * tier)

    # Correlated scenario demand shocks: macro factor + regional cluster factor + customer noise
    macro_shock = scen_rng.lognormal(mean=0.0, sigma=0.14, size=(n_scen, 1))
    cluster_shocks = scen_rng.lognormal(mean=0.0, sigma=0.16, size=(n_scen, 3))
    idio_noise = scen_rng.lognormal(mean=0.0, sigma=0.10, size=(n_scen, n_cust))

    demands = np.empty((n_scen, n_cust), dtype=np.float64)
    for s in range(n_scen):
        reg_mult = cluster_shocks[s, cust_clusters]
        demands[s, :] = np.maximum(1.0, base_demand * macro_shock[s, 0] * reg_mult * idio_noise[s, :])

    scenario_probs = np.full(n_scen, 1.0 / float(n_scen), dtype=np.float64)
    penalty_unmet = 160.0

    return TrackACFLPInstance(
        instance_id=instance_id,
        n_fac=n_fac,
        n_cust=n_cust,
        n_scen=n_scen,
        fixed_cost=fixed_cost,
        expansion_cost=expansion_cost,
        base_capacity=base_capacity,
        max_expansion=max_expansion,
        ship_cost=ship_cost,
        demands=demands,
        scenario_probs=scenario_probs,
        penalty_unmet=penalty_unmet,
        facility_coords=facility_coords,
        customer_coords=customer_coords,
        metadata={"seed": seed, "family_regime": family_regime},
    )


def build_structured_context(instance: TrackACFLPInstance) -> StructuredContext:
    """Build generation-time permutation-equivariant StructuredContext phi(C).

    Strictly pre-decision: uses only ex-ante cost, capacity, shipping, and demand statistics.
    """
    p = instance.scenario_probs
    mean_cust_d = p @ instance.demands  # (n_cust,)
    var_cust_d = p @ ((instance.demands - mean_cust_d[None, :]) ** 2)
    std_cust_d = np.sqrt(np.maximum(var_cust_d, 0.0))
    d_tot = max(float(np.sum(mean_cust_d)), 1e-9)
    cust_share = mean_cust_d / d_tot
    vol_share = std_cust_d / d_tot

    item_features = np.column_stack(
        [
            instance.fixed_cost / d_tot,
            instance.expansion_cost,
            instance.base_capacity / d_tot,
            instance.max_expansion / d_tot,
            instance.fixed_cost / np.maximum(instance.base_capacity, 1e-9),
            instance.ship_cost @ cust_share,
            np.min(instance.ship_cost, axis=1),
            np.quantile(instance.ship_cost, 0.25, axis=1),
            np.median(instance.ship_cost, axis=1),
            instance.ship_cost @ vol_share,
        ]
    )

    scen_totals = np.sum(instance.demands, axis=1)
    scen_std = float(np.sqrt(np.sum(p * ((scen_totals - d_tot) ** 2))))
    scen_q90 = float(np.quantile(scen_totals, 0.90))
    global_features = np.array(
        [
            float(instance.n_fac),
            float(instance.n_cust),
            float(instance.n_scen),
            d_tot,
            scen_std / d_tot,
            scen_q90 / d_tot,
            float(np.sum(instance.base_capacity)) / d_tot,
            float(instance.penalty_unmet),
        ],
        dtype=np.float64,
    )

    variable_types = np.array(["bin"] * instance.n_fac + ["cont"] * instance.n_fac)
    lb = np.zeros(2 * instance.n_fac, dtype=np.float64)
    ub = np.concatenate(
        [np.ones(instance.n_fac, dtype=np.float64), instance.max_expansion.astype(np.float64)]
    )

    return StructuredContext(
        instance_id=instance.instance_id,
        global_features=global_features,
        item_features=item_features,
        variable_types=variable_types,
        bounds=(lb, ub),
        masks={"active_facilities": np.ones(instance.n_fac, dtype=bool)},
        edge_features_or_incidence=instance.ship_cost.copy(),
        semantic_coordinate_map={
            "bin_opening_slice": (0, instance.n_fac),
            "cont_expansion_slice": (instance.n_fac, 2 * instance.n_fac),
            "unordered_facilities": True,
        },
        metadata={
            "n_fac": instance.n_fac,
            "n_cust": instance.n_cust,
            "n_scen": instance.n_scen,
            "fixed_cost": instance.fixed_cost.copy(),
            "expansion_cost": instance.expansion_cost.copy(),
            "base_capacity": instance.base_capacity.copy(),
            "max_expansion": instance.max_expansion.copy(),
            "penalty_unmet": float(instance.penalty_unmet),
            "instance_hash": instance.instance_hash,
            "scenario_hash": instance.scenario_hash,
        },
    )


def permute_solution(x: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Permute a Track A first-stage vector x = (y, u) according to facility permutation `perm`."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    m = perm.size
    if arr.size != 2 * m:
        raise ValueError(f"Expected vector of length {2 * m}, got {arr.size}")
    return np.concatenate([arr[:m][perm], arr[m:][perm]], axis=0)


def permute_instance(instance: TrackACFLPInstance, perm: np.ndarray) -> TrackACFLPInstance:
    """Return an isomorphic TrackACFLPInstance with facilities reordered by `perm`."""
    p = np.asarray(perm, dtype=np.int64)
    if p.size != instance.n_fac or sorted(p.tolist()) != list(range(instance.n_fac)):
        raise ValueError("Invalid facility permutation")
    return TrackACFLPInstance(
        instance_id=f"{instance.instance_id}_perm",
        n_fac=instance.n_fac,
        n_cust=instance.n_cust,
        n_scen=instance.n_scen,
        fixed_cost=instance.fixed_cost[p].copy(),
        expansion_cost=instance.expansion_cost[p].copy(),
        base_capacity=instance.base_capacity[p].copy(),
        max_expansion=instance.max_expansion[p].copy(),
        ship_cost=instance.ship_cost[p, :].copy(),
        demands=instance.demands.copy(),
        scenario_probs=instance.scenario_probs.copy(),
        penalty_unmet=instance.penalty_unmet,
        facility_coords=instance.facility_coords[p, :].copy(),
        customer_coords=instance.customer_coords.copy(),
        metadata={**instance.metadata, "permuted": True},
    )


def create_demand_stress_instance(base_instance: TrackACFLPInstance, demand_multiplier: float = 1.25) -> TrackACFLPInstance:
    """Freeze the network and scale only scenario demand."""
    if not np.isfinite(demand_multiplier) or demand_multiplier <= 0:
        raise ValueError("demand_multiplier must be finite and positive")
    return replace(base_instance, demands=base_instance.demands.copy() * demand_multiplier)


def track_a_latent_stats_to_native(
    context: StructuredContext,
    mean_z: np.ndarray,
    std_z: np.ndarray,
    *,
    strict_unique: bool = False,
) -> Dict[str, np.ndarray]:
    """Map canonical Track A latent marginal stats back to native facility order."""
    m = context.d_bin
    mz = np.asarray(mean_z, dtype=np.float64).ravel()
    sz = np.asarray(std_z, dtype=np.float64).ravel()
    if context.d_cont != m or mz.size != 2 * m or sz.size != 2 * m:
        raise ValueError("Track A statistics require two coordinates per facility")
    inv_perm = np.argsort(
        canonical_item_permutation(context.item_features, strict_unique=strict_unique)
    )
    lb_c = np.asarray(context.bounds[0], dtype=np.float64)[context.cont_indices]
    ub_c = np.asarray(context.bounds[1], dtype=np.float64)[context.cont_indices]
    span = np.maximum(ub_c - lb_c, 1e-12)
    logits = np.clip(mz[:m][inv_perm], -20.0, 20.0)
    return {
        "bin_prob": 1.0 / (1.0 + np.exp(-logits)),
        "cont_mean": lb_c + np.clip(mz[m:][inv_perm], 0.0, 1.0) * span,
        "cont_std": np.maximum(sz[m:][inv_perm] * span, 1e-6 * span),
    }


def encode_solution(
    context: StructuredContext, x: np.ndarray, *, strict_unique: bool = False
) -> np.ndarray:
    """Frozen canonical encoder (C, x) -> z in R^{2 * n_fac}.

    Sorts facilities by canonical lexicographic item_features order. Strictly
    permutation-invariant (`encode_solution(pi(C), pi(x)) == encode_solution(C, x)`)
    whenever item_features rows are distinct at 12-decimal precision (checkable via
    `has_tied_item_features`); on tied rows, pass `strict_unique=True` to reject.
    """
    arr = np.asarray(x, dtype=np.float64).ravel()
    m = context.d_bin
    if context.d_cont != m or arr.size != 2 * m:
        raise ValueError(f"Track A encode_solution expects d_bin == d_cont == m, got {arr.size}")

    perm = canonical_item_permutation(context.item_features, strict_unique=strict_unique)
    lb, ub = context.bounds
    u_max = np.maximum(ub[m:], 1e-12)

    y_canon = np.clip(arr[:m][perm], 0.0, 1.0)
    y_smooth = 0.90 * y_canon + 0.05
    z_bin = np.log(y_smooth / (1.0 - y_smooth))

    u_canon = np.clip(arr[m:] / u_max, 0.0, 1.0)[perm]
    return np.concatenate([z_bin, u_canon], axis=0)


def decode_solution(
    context: StructuredContext,
    z: np.ndarray,
    rng: np.random.Generator,
    *,
    strict_unique: bool = False,
) -> np.ndarray:
    """Frozen canonical decoder (C, z) -> x in {0,1}^m x prod_i [0, u_i^max].

    Strictly permutation-equivariant (`decode_solution(pi(C), z, rng) == pi(decode_solution(C, z, rng))`)
    whenever item_features rows are distinct at 12-decimal precision; pass `strict_unique=True`
    to reject tied rows. Exact round-trip identity on any mixed-box point x in {0,1}^m x prod_i [0, u_i^max].
    """
    z_arr = np.asarray(z, dtype=np.float64).ravel()
    m = context.d_bin
    if z_arr.size != 2 * m:
        raise ValueError(f"Expected latent z of length {2 * m}, got {z_arr.size}")

    perm = canonical_item_permutation(context.item_features, strict_unique=strict_unique)
    inv_perm = np.argsort(perm)
    _, ub = context.bounds
    u_max = np.maximum(ub[m:], 0.0)

    y_canon = (z_arr[:m] >= 0.0).astype(np.float64)
    u_norm_canon = np.clip(z_arr[m:], 0.0, 1.0)

    y_native = y_canon[inv_perm]
    u_native = u_norm_canon[inv_perm] * u_max
    return np.concatenate([y_native, u_native], axis=0)


def repair_candidate(
    context: StructuredContext, raw_x: np.ndarray, budget: float = 1.0
) -> RepairResult:
    """Repair raw candidate x to satisfy bounds, binary integrality, and 0 <= u_i <= u_i^max y_i.

    Explicitly separates geometric `distance_moved` (L2 decision-space norm) from
    `objective_delta_bound` (exact Lipschitz cost upper bound in dollars derived from recourse
    LP dual shadow-price bounds in [-M_pen, 0], fulfilling P0-7).
    """
    t0 = time.perf_counter()
    raw = np.asarray(raw_x, dtype=np.float64).ravel()
    m = context.d_bin
    lb, ub = context.bounds
    if raw.size != 2 * m:
        raise ValueError(f"Expected candidate length {2 * m}, got {raw.size}")

    y_raw = raw[:m]
    u_raw = raw[m:]
    u_max = np.maximum(ub[m:], 0.0)

    y_rep = (np.clip(y_raw, 0.0, 1.0) >= 0.5).astype(np.float64)
    u_rep = np.clip(u_raw, 0.0, u_max)

    # Enforce structural coupling 0 <= u_i <= u_i^max * y_i
    # If budget > 0 and metadata has cost parameters, decide whether opening facility i or
    # zeroing expansion u_i has smaller upper-bound cost perturbation when u_raw_i is large.
    meta = context.metadata or {}
    fixed_cost = np.asarray(meta.get("fixed_cost", np.ones(m)), dtype=np.float64)
    exp_cost = np.asarray(meta.get("expansion_cost", np.ones(m)), dtype=np.float64)
    base_cap = np.asarray(meta.get("base_capacity", np.ones(m)), dtype=np.float64)
    m_pen = float(meta.get("penalty_unmet", 160.0))

    for i in range(m):
        if y_rep[i] < 0.5 and u_rep[i] > 0.0:
            if budget > 0.0 and y_raw[i] > 0.35 and fixed_cost[i] < m_pen * u_rep[i] * 0.25:
                y_rep[i] = 1.0
            else:
                u_rep[i] = 0.0

    repaired = np.concatenate([y_rep, u_rep], axis=0)
    dist_moved = float(np.linalg.norm(repaired - raw, ord=2))

    # Exact dual-based Lipschitz upper bound on objective increase (units: cost dollars):
    # Raising y_i costs at most f_i * dy_+; lowering y_i loses base_cap_i * dy_- capacity
    # costing at most M_pen * base_cap_i * dy_-; raising u_i costs c_exp_i * du_+; lowering u_i
    # loses du_- capacity costing at most M_pen * du_-.
    dy = y_rep - y_raw
    du = u_rep - u_raw
    obj_delta_bound = float(
        np.sum(
            fixed_cost * np.maximum(dy, 0.0)
            + (m_pen * base_cap) * np.maximum(-dy, 0.0)
            + exp_cost * np.maximum(du, 0.0)
            + m_pen * np.maximum(-du, 0.0)
        )
    )

    wall = time.perf_counter() - t0
    return RepairResult(
        solution=repaired,
        status="feasible",
        distance_moved=dist_moved,
        objective_delta_bound=obj_delta_bound,
        wall_sec=wall,
    )


def check_first_stage_residuals(
    instance: TrackACFLPInstance, x_first_stage: np.ndarray
) -> Tuple[float, float]:
    """Return (feasibility_residual, integrality_residual) for first-stage x = (y, u)."""
    arr = np.asarray(x_first_stage, dtype=np.float64).ravel()
    m = instance.n_fac
    if arr.size != 2 * m:
        return (np.inf, np.inf)
    y = arr[:m]
    u = arr[m:]

    lb_viol = np.maximum(0.0, -arr)
    ub_vec = np.concatenate([np.ones(m, dtype=np.float64), instance.max_expansion])
    ub_viol = np.maximum(0.0, arr - ub_vec)
    coupling_viol = np.maximum(0.0, u - instance.max_expansion * y)

    feas_res = float(max(np.max(lb_viol), np.max(ub_viol), np.max(coupling_viol)))
    int_res = float(np.max(np.abs(y - np.round(y))))
    return feas_res, int_res


def _solve_recourse_lps_fast(
    instance: TrackACFLPInstance,
    y: np.ndarray,
    u: np.ndarray,
    return_vectors: bool = False,
) -> Tuple[bool, float, float, Optional[np.ndarray]]:
    """Solve all S continuous transportation recourse LPs on 1 thread using warm simplex."""
    n_fac = instance.n_fac
    n_cust = instance.n_cust
    n_scen = instance.n_scen
    n_flow = n_fac * n_cust
    n_cols = n_flow + n_cust
    inf = highspy.kHighsInf

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("primal_feasibility_tolerance", 1e-8)
    h.setOptionValue("dual_feasibility_tolerance", 1e-8)

    col_cost = np.concatenate(
        [instance.ship_cost.ravel(), np.full(n_cust, instance.penalty_unmet, dtype=np.float64)]
    )
    col_lb = np.zeros(n_cols, dtype=np.float64)
    col_ub = np.full(n_cols, inf, dtype=np.float64)
    h.addVars(n_cols, col_lb, col_ub)
    h.changeColsCost(n_cols, np.arange(n_cols, dtype=np.int32), col_cost)

    # Build static constraint matrix once:
    # Rows 0..n_fac-1: sum_j w_{i,j} <= cap_i
    # Rows n_fac..n_fac+n_cust-1: sum_i w_{i,j} + v_j == d_{j,s}
    cap_rhs = np.maximum(0.0, instance.base_capacity * y + u)
    row_lb = np.concatenate([np.full(n_fac, -inf, dtype=np.float64), instance.demands[0]])
    row_ub = np.concatenate([cap_rhs, instance.demands[0]])

    rows_idx: List[int] = []
    cols_idx: List[int] = []
    vals: List[float] = []
    for i in range(n_fac):
        base = i * n_cust
        for j in range(n_cust):
            rows_idx.append(i)
            cols_idx.append(base + j)
            vals.append(1.0)
    for j in range(n_cust):
        r = n_fac + j
        for i in range(n_fac):
            rows_idx.append(r)
            cols_idx.append(i * n_cust + j)
            vals.append(1.0)
        rows_idx.append(r)
        cols_idx.append(n_flow + j)
        vals.append(1.0)

    csr = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float64), (rows_idx, cols_idx)),
        shape=(n_fac + n_cust, n_cols),
    )
    h.addRows(
        n_fac + n_cust,
        row_lb,
        row_ub,
        int(csr.nnz),
        csr.indptr.astype(np.int32),
        csr.indices.astype(np.int32),
        csr.data,
    )

    demand_row_indices = np.arange(n_fac, n_fac + n_cust, dtype=np.int32)
    expected_recourse = 0.0
    max_lp_infeas = 0.0
    recourse_vecs: Optional[List[np.ndarray]] = [] if return_vectors else None

    for s in range(n_scen):
        if s > 0:
            d_s = instance.demands[s]
            h.changeRowsBounds(n_cust, demand_row_indices, d_s, d_s)
        st = h.run()
        m_status = h.getModelStatus()
        if st != highspy.HighsStatus.kOk or m_status != highspy.HighsModelStatus.kOptimal:
            return False, np.inf, np.inf, None
        info = h.getInfo()
        expected_recourse += float(instance.scenario_probs[s]) * float(
            info.objective_function_value
        )
        max_lp_infeas = max(max_lp_infeas, float(max(0.0, info.max_primal_infeasibility)))
        if recourse_vecs is not None:
            sol_val = np.asarray(h.getSolution().col_value, dtype=np.float64)
            recourse_vecs.append(sol_val)

    packed = np.concatenate(recourse_vecs, axis=0) if recourse_vecs is not None else None
    return True, expected_recourse, max_lp_infeas, packed


def verify_first_stage_lp_recourse(
    instance: TrackACFLPInstance,
    x_first_stage: np.ndarray,
    feas_tol: float = 1e-6,
    int_tol: float = 1e-6,
) -> VerificationResult:
    """Deterministically verify a first-stage decision (y, u) via exact S-scenario LP recourse."""
    t0 = time.perf_counter()
    arr = np.asarray(x_first_stage, dtype=np.float64).ravel()
    feas_res, int_res = check_first_stage_residuals(instance, arr)
    cert_seed = _sha256_arrays(arr, prefix=f"ver_{instance.instance_hash}_{instance.scenario_hash}")

    if feas_res > feas_tol or int_res > int_tol:
        wall = time.perf_counter() - t0
        ledger = CostBreakdown(
            oracle_calls=1,
            verification_samples=0,
            wall_sec=wall,
            verification_sec=wall,
        )
        return VerificationResult(
            decision=VerificationDecision.PROVEN_INFEASIBLE,
            validity_kind=ValidityKind.DETERMINISTIC,
            scope=VerificationScope.FULL_POINT,
            objective_interval=(np.inf, np.inf),
            risk_level=0.0,
            sample_count=0,
            certificate_id=f"infeas_{cert_seed}",
            cost_ledger=ledger,
            metadata={
                "feasibility_residual": feas_res,
                "integrality_residual": int_res,
                "reason": "first_stage_constraint_or_integrality_violation",
                "threads": 1,
            },
            instance_hash=instance.instance_hash,
            subject_payload=arr.copy(),
        )

    m = instance.n_fac
    y = np.round(arr[:m])
    u = arr[m:]
    first_stage_cost = float(np.dot(instance.fixed_cost, y) + np.dot(instance.expansion_cost, u))

    ok, exp_recourse, max_lp_infeas, _ = _solve_recourse_lps_fast(
        instance, y, u, return_vectors=False
    )
    wall = time.perf_counter() - t0

    if not ok:
        ledger = CostBreakdown(
            oracle_calls=1,
            verification_samples=instance.n_scen,
            wall_sec=wall,
            verification_sec=wall,
            failed_retries=1,
        )
        return VerificationResult(
            decision=VerificationDecision.NUMERICAL_FAILURE,
            validity_kind=ValidityKind.DETERMINISTIC,
            scope=VerificationScope.FULL_POINT,
            objective_interval=(np.inf, np.inf),
            risk_level=0.0,
            sample_count=instance.n_scen,
            certificate_id=f"numfail_{cert_seed}",
            cost_ledger=ledger,
            metadata={"feasibility_residual": feas_res, "integrality_residual": int_res, "threads": 1},
            instance_hash=instance.instance_hash,
            subject_payload=arr.copy(),
        )

    total_obj = first_stage_cost + exp_recourse
    ledger = CostBreakdown(
        oracle_calls=1,
        verification_samples=instance.n_scen,
        wall_sec=wall,
        verification_sec=wall,
    )
    return VerificationResult(
        decision=VerificationDecision.VERIFIED_FEASIBLE,
        validity_kind=ValidityKind.DETERMINISTIC,
        scope=VerificationScope.FULL_POINT,
        objective_interval=(total_obj, total_obj),
        risk_level=0.0,
        sample_count=instance.n_scen,
        certificate_id=f"det_ok_{cert_seed}",
        cost_ledger=ledger,
        metadata={
            "first_stage_cost": first_stage_cost,
            "expected_recourse_cost": exp_recourse,
            "feasibility_residual": max(feas_res, max_lp_infeas),
            "integrality_residual": int_res,
            "threads": 1,
        },
        instance_hash=instance.instance_hash,
        subject_payload=arr.copy(),
    )


def _extract_cut_spec(
    cut_constraints: Optional[Union[CutDomain, Dict[str, Any]]]
) -> Optional[Dict[str, Any]]:
    if cut_constraints is None:
        return None
    if isinstance(cut_constraints, CutDomain):
        return cut_constraints.export_solver_constraints()
    if isinstance(cut_constraints, dict):
        return cut_constraints
    raise TypeError(f"Unsupported cut_constraints type: {type(cut_constraints)}")


def _build_extensive_milp(
    instance: TrackACFLPInstance,
    time_limit: float = 30.0,
    mip_rel_gap: float = 1e-4,
    cut_spec: Optional[Dict[str, Any]] = None,
    log_path: Optional[str] = None,
) -> Tuple[highspy.Highs, np.ndarray, bool]:
    """Construct extensive-form 2SP CFLP MILP in HiGHS with threads=1."""
    n_fac = instance.n_fac
    n_cust = instance.n_cust
    n_scen = instance.n_scen
    d_first = 2 * n_fac
    n_scen_block = n_fac * n_cust + n_cust
    n_cols = d_first + n_scen * n_scen_block
    inf = highspy.kHighsInf

    h = highspy.Highs()
    h.setOptionValue("threads", 1)
    h.setOptionValue("log_to_console", False)
    if log_path is not None:
        h.setOptionValue("output_flag", True)
        h.setOptionValue("log_file", log_path)
    else:
        h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", float(mip_rel_gap))
    h.setOptionValue("primal_feasibility_tolerance", 1e-7)
    h.setOptionValue("mip_feasibility_tolerance", 1e-6)

    col_lb = np.zeros(n_cols, dtype=np.float64)
    col_ub = np.full(n_cols, inf, dtype=np.float64)
    col_ub[:n_fac] = 1.0
    col_ub[n_fac:d_first] = instance.max_expansion

    empty_binary_infeasible = False
    if cut_spec is not None:
        if "lb" in cut_spec and cut_spec["lb"] is not None:
            c_lb = np.asarray(cut_spec["lb"], dtype=np.float64).ravel()
            col_lb[: c_lb.size] = np.maximum(col_lb[: c_lb.size], c_lb)
        if "ub" in cut_spec and cut_spec["ub"] is not None:
            c_ub = np.asarray(cut_spec["ub"], dtype=np.float64).ravel()
            col_ub[: c_ub.size] = np.minimum(col_ub[: c_ub.size], c_ub)
        bin_allowed = cut_spec.get("binary_allowed_sets")
        if bin_allowed is None:
            bin_allowed = cut_spec.get("binary_allowed")
        if bin_allowed is not None:
            items_iter = (
                bin_allowed.items()
                if isinstance(bin_allowed, dict)
                else enumerate(bin_allowed)
            )
            for j, allowed in items_iter:
                jj = int(j)
                allowed_set = {int(v) for v in allowed}
                if len(allowed_set) == 0:
                    empty_binary_infeasible = True
                elif allowed_set == {0}:
                    col_ub[jj] = min(col_ub[jj], 0.0)
                elif allowed_set == {1}:
                    col_lb[jj] = max(col_lb[jj], 1.0)

    col_cost = np.zeros(n_cols, dtype=np.float64)
    col_cost[:n_fac] = instance.fixed_cost
    col_cost[n_fac:d_first] = instance.expansion_cost
    flat_ship = instance.ship_cost.ravel()
    for s in range(n_scen):
        prob = float(instance.scenario_probs[s])
        start = d_first + s * n_scen_block
        col_cost[start : start + n_fac * n_cust] = prob * flat_ship
        col_cost[start + n_fac * n_cust : start + n_scen_block] = prob * instance.penalty_unmet

    h.addVars(n_cols, col_lb, col_ub)
    h.changeColsCost(n_cols, np.arange(n_cols, dtype=np.int32), col_cost)
    bin_cols = np.arange(n_fac, dtype=np.int32)
    h.changeColsIntegrality(
        n_fac,
        bin_cols,
        np.full(n_fac, int(highspy.HighsVarType.kInteger), dtype=np.int32),
    )

    # Assemble all rows in vectorized COO -> CSR
    # 1) Coupling rows (n_fac): -u_max_i * y_i + u_i <= 0
    r_coup = np.repeat(np.arange(n_fac, dtype=np.int32), 2)
    c_coup = np.empty(2 * n_fac, dtype=np.int32)
    c_coup[0::2] = np.arange(n_fac, dtype=np.int32)
    c_coup[1::2] = np.arange(n_fac, d_first, dtype=np.int32)
    v_coup = np.empty(2 * n_fac, dtype=np.float64)
    v_coup[0::2] = -instance.max_expansion
    v_coup[1::2] = 1.0
    lb_coup = np.full(n_fac, -inf, dtype=np.float64)
    ub_coup = np.zeros(n_fac, dtype=np.float64)

    # 2) Scenario capacity rows (n_scen * n_fac): -K_i y_i - u_i + sum_j w_{i,j,s} <= 0
    n_cap_rows = n_scen * n_fac
    row_offset_cap = n_fac
    cap_r_list: List[np.ndarray] = []
    cap_c_list: List[np.ndarray] = []
    cap_v_list: List[np.ndarray] = []
    fac_idx = np.arange(n_fac, dtype=np.int32)
    flow_local_r = np.repeat(fac_idx, n_cust)
    flow_local_c = np.arange(n_fac * n_cust, dtype=np.int32)

    for s in range(n_scen):
        r_base = row_offset_cap + s * n_fac
        s_col_base = d_first + s * n_scen_block
        cap_r_list.extend([r_base + fac_idx, r_base + fac_idx, r_base + flow_local_r])
        cap_c_list.extend([fac_idx, n_fac + fac_idx, s_col_base + flow_local_c])
        cap_v_list.extend(
            [
                -instance.base_capacity,
                -np.ones(n_fac, dtype=np.float64),
                np.ones(n_fac * n_cust, dtype=np.float64),
            ]
        )

    lb_cap = np.full(n_cap_rows, -inf, dtype=np.float64)
    ub_cap = np.zeros(n_cap_rows, dtype=np.float64)

    # 3) Scenario demand rows (n_scen * n_cust): sum_i w_{i,j,s} + v_{j,s} == d_{j,s}
    n_dem_rows = n_scen * n_cust
    row_offset_dem = row_offset_cap + n_cap_rows
    dem_r_list: List[np.ndarray] = []
    dem_c_list: List[np.ndarray] = []
    dem_v_list: List[np.ndarray] = []
    cust_idx = np.arange(n_cust, dtype=np.int32)
    # For customer j, flow column for facility i is i * n_cust + j
    dem_flow_r = np.repeat(cust_idx, n_fac)
    dem_flow_c = (np.tile(fac_idx, n_cust) * n_cust) + np.repeat(cust_idx, n_fac)

    for s in range(n_scen):
        r_base = row_offset_dem + s * n_cust
        s_col_base = d_first + s * n_scen_block
        slack_base = s_col_base + n_fac * n_cust
        dem_r_list.extend([r_base + dem_flow_r, r_base + cust_idx])
        dem_c_list.extend([s_col_base + dem_flow_c, slack_base + cust_idx])
        dem_v_list.extend(
            [np.ones(n_fac * n_cust, dtype=np.float64), np.ones(n_cust, dtype=np.float64)]
        )

    lb_dem = instance.demands.ravel().copy()
    ub_dem = instance.demands.ravel().copy()

    all_r = [r_coup] + cap_r_list + dem_r_list
    all_c = [c_coup] + cap_c_list + dem_c_list
    all_v = [v_coup] + cap_v_list + dem_v_list
    row_lb_parts = [lb_coup, lb_cap, lb_dem]
    row_ub_parts = [ub_coup, ub_cap, ub_dem]
    total_rows = row_offset_dem + n_dem_rows

    # 4) Optional linear cut inequalities A_ub x <= b_ub on first-stage variables
    if cut_spec is not None:
        A_ub = cut_spec.get("A_ub")
        b_ub = cut_spec.get("b_ub")
        if A_ub is not None and b_ub is not None:
            A_arr = np.asarray(A_ub, dtype=np.float64)
            b_arr = np.asarray(b_ub, dtype=np.float64).ravel()
            if A_arr.ndim == 2 and A_arr.shape[0] > 0:
                nz_r, nz_c = np.nonzero(A_arr)
                all_r.append(total_rows + nz_r.astype(np.int32))
                all_c.append(nz_c.astype(np.int32))
                all_v.append(A_arr[nz_r, nz_c])
                row_lb_parts.append(np.full(A_arr.shape[0], -inf, dtype=np.float64))
                row_ub_parts.append(b_arr)
                total_rows += A_arr.shape[0]

    if empty_binary_infeasible:
        # Explicit infeasible row 1*y_0 <= -1 so solver deterministically proves infeasibility
        all_r.append(np.array([total_rows], dtype=np.int32))
        all_c.append(np.array([0], dtype=np.int32))
        all_v.append(np.array([1.0], dtype=np.float64))
        row_lb_parts.append(np.array([1.0], dtype=np.float64))
        row_ub_parts.append(np.array([0.0], dtype=np.float64))
        total_rows += 1

    csr = sparse.csr_matrix(
        (np.concatenate(all_v), (np.concatenate(all_r), np.concatenate(all_c))),
        shape=(total_rows, n_cols),
    )
    h.addRows(
        total_rows,
        np.concatenate(row_lb_parts),
        np.concatenate(row_ub_parts),
        int(csr.nnz),
        csr.indptr.astype(np.int32),
        csr.indices.astype(np.int32),
        csr.data,
    )
    return h, col_cost, empty_binary_infeasible


def _build_warmstart_full_vector(
    instance: TrackACFLPInstance, warmstart_x: np.ndarray, candidate_feasible: bool
) -> np.ndarray:
    """Extend first-stage warmstart_x (len 2*n_fac) to full extensive-form column vector."""
    arr = np.asarray(warmstart_x, dtype=np.float64).ravel()
    d_first = 2 * instance.n_fac
    n_scen_block = instance.n_fac * instance.n_cust + instance.n_cust
    n_cols = d_first + instance.n_scen * n_scen_block
    if arr.size == n_cols:
        return arr.copy()
    if arr.size != d_first:
        raise ValueError(f"warmstart_x must have length {d_first} or {n_cols}, got {arr.size}")

    if candidate_feasible:
        y = np.round(arr[: instance.n_fac])
        u = arr[instance.n_fac :]
        ok, _, _, rec_vec = _solve_recourse_lps_fast(instance, y, u, return_vectors=True)
        if ok and rec_vec is not None:
            return np.concatenate([np.concatenate([y, u]), rec_vec], axis=0)

    # For infeasible candidates, complete recourse trivially via unmet-demand slacks so HiGHS
    # evaluates the exact supplied first-stage candidate (and logs exact violations honestly).
    rec_blocks: List[np.ndarray] = []
    zeros_flow = np.zeros(instance.n_fac * instance.n_cust, dtype=np.float64)
    for s in range(instance.n_scen):
        rec_blocks.append(zeros_flow)
        rec_blocks.append(instance.demands[s].copy())
    return np.concatenate([arr] + rec_blocks, axis=0)


def _check_cut_satisfaction(
    x_first: np.ndarray, cut_spec: Optional[Dict[str, Any]], tol: float = 1e-6
) -> bool:
    if cut_spec is None:
        return True
    if "lb" in cut_spec and cut_spec["lb"] is not None:
        lb = np.asarray(cut_spec["lb"], dtype=np.float64).ravel()
        if np.any(x_first[: lb.size] < lb - tol):
            return False
    if "ub" in cut_spec and cut_spec["ub"] is not None:
        ub = np.asarray(cut_spec["ub"], dtype=np.float64).ravel()
        if np.any(x_first[: ub.size] > ub + tol):
            return False
    bin_allowed = cut_spec.get("binary_allowed_sets")
    if bin_allowed is None:
        bin_allowed = cut_spec.get("binary_allowed")
    if bin_allowed is not None:
        items_iter = (
            bin_allowed.items()
            if isinstance(bin_allowed, dict)
            else enumerate(bin_allowed)
        )
        for j, allowed in items_iter:
            jj = int(j)
            if len(allowed) == 0:
                return False
            if not any(abs(x_first[jj] - float(v)) <= tol for v in allowed):
                return False
    A_ub = cut_spec.get("A_ub")
    b_ub = cut_spec.get("b_ub")
    if A_ub is not None and b_ub is not None:
        A_arr = np.asarray(A_ub, dtype=np.float64)
        b_arr = np.asarray(b_ub, dtype=np.float64).ravel()
        if A_arr.ndim == 2 and A_arr.shape[0] > 0:
            if np.any(A_arr @ x_first > b_arr + tol):
                return False
    return True


def _solve_milp_core(
    instance: TrackACFLPInstance,
    time_limit: float = 30.0,
    mip_rel_gap: float = 1e-4,
    warmstart_x: Optional[np.ndarray] = None,
    cut_constraints: Optional[Union[CutDomain, Dict[str, Any]]] = None,
    is_restricted_domain: bool = False,
    baseline_cold_record: Optional[TruthRecord] = None,
    baseline_cold_nodes: Optional[int] = None,
    auto_compare_cold: bool = False,
) -> Tuple[TruthRecord, Dict[str, Any]]:
    """Core single-threaded HiGHS MILP solve returning (TruthRecord, telemetry)."""
    cut_spec = _extract_cut_spec(cut_constraints)

    # If warm-starting without a precomputed cold baseline, obtain deterministic cold reference first
    cold_ref = baseline_cold_record
    cold_nodes_ref = baseline_cold_nodes
    if warmstart_x is not None and cold_ref is None and auto_compare_cold:
        cold_ref, cold_tel = _solve_milp_core(
            instance=instance,
            time_limit=time_limit,
            mip_rel_gap=mip_rel_gap,
            warmstart_x=None,
            cut_constraints=cut_constraints,
            is_restricted_domain=is_restricted_domain,
            baseline_cold_record=None,
            auto_compare_cold=False,
        )
        cold_nodes_ref = int(cold_tel.get("mip_node_count", 0))

    log_fd, log_path = tempfile.mkstemp(prefix="highs_bmp_", suffix=".log")
    os.close(log_fd)

    try:
        t0 = time.perf_counter()
        h, _, _ = _build_extensive_milp(
            instance=instance,
            time_limit=time_limit,
            mip_rel_gap=mip_rel_gap,
            cut_spec=cut_spec,
            log_path=log_path,
        )
        _, threads_val = h.getOptionValue("threads")

        warmstart_attempted = warmstart_x is not None
        api_call_ok: Optional[bool] = None
        api_return_status: Optional[str] = None
        candidate_feasible: Optional[bool] = None
        warmstart_accepted: Optional[bool] = None
        warmstart_improved: Optional[bool] = None
        cand_feas_res: Optional[float] = None
        cand_int_res: Optional[float] = None
        warmstart_prep_sec = 0.0

        if warmstart_x is not None:
            tw0 = time.perf_counter()
            ws_arr = np.asarray(warmstart_x, dtype=np.float64).ravel()
            cand_feas_res, cand_int_res = check_first_stage_residuals(
                instance, ws_arr[: 2 * instance.n_fac]
            )
            cut_ok = _check_cut_satisfaction(ws_arr[: 2 * instance.n_fac], cut_spec, tol=1e-6)
            candidate_feasible = bool(
                cand_feas_res <= 1e-6 and cand_int_res <= 1e-6 and cut_ok
            )
            full_ws = _build_warmstart_full_vector(instance, ws_arr, candidate_feasible)
            sol_in = highspy.HighsSolution()
            sol_in.col_value = full_ws.tolist()
            st_ws = h.setSolution(sol_in)
            api_return_status = str(st_ws)
            api_call_ok = bool(st_ws == highspy.HighsStatus.kOk)
            warmstart_prep_sec = time.perf_counter() - tw0

        incumbent_pool: List[np.ndarray] = []
        callback_error_count = 0

        def _capture_incumbent(event: Any) -> None:
            nonlocal callback_error_count
            try:
                raw_sol = getattr(getattr(event, "data_out", None), "mip_solution", None)
                if raw_sol is None:
                    return
                sol = np.asarray(raw_sol[: 2 * instance.n_fac], dtype=float).copy()
                if (
                    sol.size == 2 * instance.n_fac
                    and np.all(np.isfinite(sol))
                    and not any(np.array_equal(sol, old) for old in incumbent_pool)
                ):
                    incumbent_pool.append(sol)
                    del incumbent_pool[:-32]
            except Exception:
                callback_error_count += 1

        try:
            h.cbMipImprovingSolution.subscribe(_capture_incumbent)
            callback_registered_ok = True
        except Exception:
            callback_registered_ok = False
        run_st = h.run()
        solve_wall_sec = time.perf_counter() - t0
        model_status = h.getModelStatus()
        info = h.getInfo()
        sol_out = h.getSolution()

        # Flush & detach log file before reading
        h.setOptionValue("log_file", "")
        with open(log_path, "r", encoding="utf-8", errors="replace") as lf:
            log_text = lf.read()
    finally:
        if os.path.exists(log_path):
            try:
                os.remove(log_path)
            except OSError:
                pass

    # Parse HiGHS warm-start telemetry lines
    ws_log_lines = [
        ln.strip()
        for ln in log_text.splitlines()
        if any(
            kw in ln.lower()
            for kw in (
                "assessing feasibility of mip solution",
                "mip start solution is feasible",
                "infeasibilities",
                "attempting to find feasible solution by solving lp",
            )
        )
    ]
    highs_assessed_exact_feasible = any(
        "assessing feasibility of mip solution" in ln.lower() and ln.lower().endswith(": feasible")
        for ln in ws_log_lines
    )
    highs_mip_start_feasible = any(
        "mip start solution is feasible" in ln.lower() for ln in ws_log_lines
    )
    highs_lp_heuristic_recovered = any(
        "attempting to find feasible solution by solving lp" in ln.lower() for ln in ws_log_lines
    ) and highs_mip_start_feasible

    if warmstart_attempted:
        # Strict acceptance: API succeeded, candidate itself was feasible, and HiGHS assessed it feasible
        warmstart_accepted = bool(
            api_call_ok and candidate_feasible and highs_assessed_exact_feasible and highs_mip_start_feasible
        )

    # Map solver status
    if model_status == highspy.HighsModelStatus.kOptimal:
        status_str = "optimal"
    elif model_status == highspy.HighsModelStatus.kTimeLimit:
        status_str = "time_limit"
    elif model_status == highspy.HighsModelStatus.kInfeasible:
        status_str = "infeasible"
    else:
        status_str = "unknown" if run_st == highspy.HighsStatus.kOk else "unknown"

    has_primal = bool(
        sol_out.value_valid
        and len(sol_out.col_value) >= 2 * instance.n_fac
        and status_str != "infeasible"
    )

    if has_primal:
        full_col = np.asarray(sol_out.col_value, dtype=np.float64)
        primal_x = full_col[: 2 * instance.n_fac].copy()
        primal_val = float(info.objective_function_value)
        dual_bd = float(info.mip_dual_bound)
        raw_gap = float(info.mip_gap)
        if not np.isfinite(raw_gap):
            denom = max(abs(primal_val), 1e-12)
            mip_gap = abs(primal_val - dual_bd) / denom if np.isfinite(dual_bd) else np.inf
        else:
            mip_gap = raw_gap
        f_res_1, i_res_1 = check_first_stage_residuals(instance, primal_x)
        # Preserve non-finite HiGHS residual metrics as +inf (unknown/unverified), never 0.0!
        h_infeas = (
            float(info.max_primal_infeasibility)
            if np.isfinite(info.max_primal_infeasibility)
            else np.inf
        )
        h_int = (
            float(info.max_integrality_violation)
            if np.isfinite(info.max_integrality_violation)
            else np.inf
        )
        feas_res = max(f_res_1, max(0.0, h_infeas))
        int_res = max(i_res_1, max(0.0, h_int))
    else:
        primal_x = None
        primal_val = np.inf
        dual_bd = np.inf if status_str == "infeasible" else float(getattr(info, "mip_dual_bound", -np.inf))
        mip_gap = np.inf
        # Without a valid primal solution, residuals are unknown (+inf), never 0.0!
        feas_res = np.inf
        int_res = np.inf

    if primal_x is not None and not any(np.array_equal(primal_x, x) for x in incumbent_pool):
        incumbent_pool.append(primal_x.copy())

    mip_nodes = int(max(0, getattr(info, "mip_node_count", 0)))

    if warmstart_attempted and cold_ref is not None:
        improved_primal = bool(
            np.isfinite(primal_val) and primal_val < cold_ref.primal_value - 1e-6
        )
        improved_nodes = bool(
            cold_nodes_ref is not None and mip_nodes < cold_nodes_ref
        )
        improved_time = bool(solve_wall_sec < cold_ref.verification_cost * 0.98)
        warmstart_improved = bool(
            warmstart_accepted and (improved_primal or improved_nodes or improved_time)
        )

    record = TruthRecord(
        instance_hash=instance.instance_hash,
        scenario_hash=instance.scenario_hash,
        solver_name="HiGHS",
        solver_version=get_highspy_version(),
        status=status_str,
        primal_value=primal_val,
        dual_bound=dual_bd,
        mip_gap=mip_gap,
        feasibility_residual=feas_res,
        integrality_residual=int_res,
        optimality_tolerance=float(mip_rel_gap),
        verification_cost=solve_wall_sec,
        primal_solution=primal_x,
        warmstart_attempted=warmstart_attempted,
        warmstart_accepted=warmstart_accepted,
        warmstart_improved=warmstart_improved,
        is_restricted_domain=bool(is_restricted_domain),
    )

    telemetry: Dict[str, Any] = {
        "callback_registered_ok": callback_registered_ok,
        "callback_error_count": callback_error_count,
        "incumbent_pool": incumbent_pool,
        "threads": int(threads_val),
        "mip_node_count": mip_nodes,
        "solve_wall_sec": solve_wall_sec,
        "warmstart_prep_sec": warmstart_prep_sec,
        "api_call_ok": api_call_ok,
        "api_return_status": api_return_status,
        "candidate_feasible": candidate_feasible,
        "candidate_feasibility_residual": cand_feas_res,
        "candidate_integrality_residual": cand_int_res,
        "highs_assessed_exact_feasible": highs_assessed_exact_feasible if warmstart_attempted else None,
        "highs_mip_start_feasible": highs_mip_start_feasible if warmstart_attempted else None,
        "highs_lp_heuristic_recovered": highs_lp_heuristic_recovered if warmstart_attempted else None,
        "warmstart_accepted": warmstart_accepted,
        "warmstart_improved": warmstart_improved,
        "cold_wall_sec": cold_ref.verification_cost if cold_ref is not None else None,
        "cold_nodes": cold_nodes_ref,
        "cold_primal_value": cold_ref.primal_value if cold_ref is not None else None,
        "warmstart_log_lines": ws_log_lines,
        "is_restricted_domain": bool(is_restricted_domain),
    }
    return record, telemetry


def solve_full_milp(
    instance: TrackACFLPInstance,
    time_limit: float = 30.0,
    mip_rel_gap: float = 1e-4,
    warmstart_x: Optional[np.ndarray] = None,
    baseline_cold_record: Optional[TruthRecord] = None,
    baseline_cold_nodes: Optional[int] = None,
    auto_compare_cold: bool = False,
) -> TruthRecord:
    """Solve full-domain 2SP CFLP MILP via HiGHS (`threads=1`, `is_restricted_domain=False`)."""
    record, _ = _solve_milp_core(
        instance=instance,
        time_limit=time_limit,
        mip_rel_gap=mip_rel_gap,
        warmstart_x=warmstart_x,
        cut_constraints=None,
        is_restricted_domain=False,
        baseline_cold_record=baseline_cold_record,
        baseline_cold_nodes=baseline_cold_nodes,
        auto_compare_cold=auto_compare_cold,
    )
    return record


def solve_full_milp_with_telemetry(
    instance: TrackACFLPInstance,
    time_limit: float = 30.0,
    mip_rel_gap: float = 1e-4,
    warmstart_x: Optional[np.ndarray] = None,
    baseline_cold_record: Optional[TruthRecord] = None,
    baseline_cold_nodes: Optional[int] = None,
    auto_compare_cold: bool = False,
) -> Tuple[TruthRecord, Dict[str, Any]]:
    """Solve full-domain 2SP CFLP MILP and return `(TruthRecord, warmstart_and_solver_telemetry)`."""
    return _solve_milp_core(
        instance=instance,
        time_limit=time_limit,
        mip_rel_gap=mip_rel_gap,
        warmstart_x=warmstart_x,
        cut_constraints=None,
        is_restricted_domain=False,
        baseline_cold_record=baseline_cold_record,
        baseline_cold_nodes=baseline_cold_nodes,
        auto_compare_cold=auto_compare_cold,
    )


def solve_restricted_milp(
    instance: TrackACFLPInstance,
    cut_constraints: Union[CutDomain, Dict[str, Any]],
    time_limit: float = 30.0,
    mip_rel_gap: float = 1e-4,
    warmstart_x: Optional[np.ndarray] = None,
) -> TruthRecord:
    """Solve restricted-domain MILP with `is_restricted_domain=True` (never global dual bound)."""
    record, _ = _solve_milp_core(
        instance=instance,
        time_limit=time_limit,
        mip_rel_gap=mip_rel_gap,
        warmstart_x=warmstart_x,
        cut_constraints=cut_constraints,
        is_restricted_domain=True,
        baseline_cold_record=None,
        auto_compare_cold=False,
    )
    return record


def evaluate_surrogate_score(
    x: np.ndarray,
    score_linear_weights: Union[np.ndarray, Dict[str, Any]],
) -> float:
    """Evaluate linear or joint mixed-supremum surrogate nonconformity score S(C_i, x)."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    if isinstance(score_linear_weights, dict):
        m = int(score_linear_weights["bin_pred"].size)
        y = arr[:m]
        u = arr[m:]
        q_hat = np.asarray(score_linear_weights["bin_pred"], dtype=np.float64)
        mu_hat = np.asarray(score_linear_weights["cont_pred"], dtype=np.float64)
        sig_hat = np.maximum(
            np.asarray(score_linear_weights["cont_scale"], dtype=np.float64),
            float(score_linear_weights.get("scale_floor", 1e-6)),
        )
        a_b = max(float(score_linear_weights.get("a_b", 1.0)), 1e-6)
        a_c = max(float(score_linear_weights.get("a_c", 1.0)), 1e-6)
        s_bin = float(np.max(np.abs(y - q_hat))) / a_b
        s_cont = float(np.max(np.abs(u - mu_hat) / sig_hat)) / a_c
        return max(s_bin, s_cont)

    w = np.asarray(score_linear_weights, dtype=np.float64).ravel()
    if w.size != arr.size:
        raise ValueError(f"score_linear_weights length {w.size} != solution length {arr.size}")
    return float(np.dot(w, arr))


def find_epsilon_opt_witness(
    instance: TrackACFLPInstance,
    truth_record: TruthRecord,
    score_linear_weights: Union[np.ndarray, Dict[str, Any]],
    epsilon_opt: Optional[float] = None,
    time_limit: float = 10.0,
    *,
    relative_gap_r: Optional[float] = None,
    incumbent_pool: Optional[List[np.ndarray]] = None,
    run_score_mip: bool = True,
) -> Dict[str, Any]:
    """Construct verified primal witness in inner set K_i(epsilon_opt) or K_r(C) (v1.2.2 P0-1).

    Inner set:
    - Additive rule: K_i(epsilon_opt) = {x in F_i : J_i(x) <= L_i + epsilon_opt}
    - Relative rule: K_r(C_i) = {x in F_i : J_i(x) <= (1 + r) L_i} (with L_i >= 0)
    where L_i is the full-problem global dual lower bound `truth_record.dual_bound`.

    Non-negotiable P0-1 guarantees:
    1. Rejects instance_hash / scenario_hash mismatches and restricted-domain TruthRecords.
    2. Screens incumbent pool + fallback primal and optionally runs a time-capped score-MIP
       (skipping score-MIP in Pool-only mode when `run_score_mip=False` or `time_limit <= 0`).
    3. Independently verifies every candidate's feasibility and objective via exact LP recourse.
    4. NEVER returns or substitutes the score-MIP dual lower bound! If no verified witness is
       found, marks `status="unknown"` and returns `score_upper_bound=np.inf`.
    """
    if truth_record.instance_hash != instance.instance_hash or truth_record.scenario_hash != instance.scenario_hash:
        raise ValueError("truth record does not match instance and scenario")
    if truth_record.is_restricted_domain:
        raise ValueError(
            "P0-1 violation prevented: cannot construct K_i(epsilon_opt) from a restricted-domain TruthRecord!"
        )
    if relative_gap_r is not None and epsilon_opt is not None:
        raise ValueError("Specify at most one of epsilon_opt or relative_gap_r")

    t0 = time.perf_counter()
    L_i = float(truth_record.dual_bound)
    U_i = float(truth_record.primal_value)

    if relative_gap_r is not None:
        if not np.isfinite(relative_gap_r) or float(relative_gap_r) < 0.0:
            raise ValueError("relative_gap_r must be finite and nonnegative")
        if np.isfinite(L_i) and L_i < 0.0:
            raise ValueError("relative_gap_r requires a nonnegative lower bound L_i >= 0")
        quality_rule: Dict[str, Any] = {
            "type": "relative_gap_r",
            "relative_gap_r": float(relative_gap_r),
        }
        eff_epsilon = float(relative_gap_r) * L_i if np.isfinite(L_i) else np.nan
    else:
        if epsilon_opt is None or not np.isfinite(epsilon_opt) or float(epsilon_opt) < 0.0:
            raise ValueError("epsilon_opt must be finite and nonnegative")
        eff_epsilon = float(epsilon_opt)
        quality_rule = {"type": "epsilon_opt", "epsilon_opt": eff_epsilon}

    def _json_default(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)

    score_hash = hashlib.sha256(
        json.dumps(score_linear_weights, default=_json_default, sort_keys=True).encode()
    ).hexdigest()
    receipt: Dict[str, Any] = {
        "instance_hash": instance.instance_hash,
        "scenario_hash": instance.scenario_hash,
        "score_model_hash": score_hash,
        "full_lower_bound": L_i,
        "declared_quality_rule": quality_rule,
        "pool_size": len(incumbent_pool or []),
        "eligible_pool_size": 0,
        "fallback_score": np.inf,
        "pool_score": np.inf,
        "short_mip_score": np.inf,
        "final_score": np.inf,
        "score_mip_status": "not_run",
        "requested_cap": float(time_limit),
        "witness_hash": None,
        "verification_receipt": None,
    }

    if not np.isfinite(L_i):
        wall = time.perf_counter() - t0
        return {
            **receipt,
            "status": "unknown",
            "witness_valid": False,
            "incumbent_proves_nonempty": False,
            "witness_x": None,
            "witness_objective": np.inf,
            "objective_budget_upper": np.inf,
            "score_upper_bound": np.inf,
            "used_score_mip_dual_bound": False,
            "offline_witness_sec": wall,
            "cost_ledger": CostBreakdown(wall_sec=wall, offline_witness_sec=wall),
        }

    obj_budget = L_i + eff_epsilon
    lp_safety_margin = 1e-6 if eff_epsilon >= 1e-5 else 0.0
    mip_obj_rhs = obj_budget - lp_safety_margin
    incumbent_proves_nonempty = bool(
        np.isfinite(L_i)
        and np.isfinite(U_i)
        and np.isfinite(truth_record.feasibility_residual)
        and np.isfinite(truth_record.integrality_residual)
        and truth_record.feasibility_residual <= 1e-6
        and truth_record.integrality_residual <= 1e-6
        and U_i <= obj_budget
    )

    d_first = 2 * instance.n_fac
    candidates_to_check: List[Tuple[str, np.ndarray]] = []
    ran_mip_oracle = False

    if run_score_mip and float(time_limit) > 0.0:
        h, orig_col_cost, _ = _build_extensive_milp(
            instance=instance,
            time_limit=time_limit,
            mip_rel_gap=1e-4,
            cut_spec=None,
            log_path=None,
        )
        n_cols = orig_col_cost.size
        inf = highspy.kHighsInf

        nz_idx = np.flatnonzero(np.abs(orig_col_cost) > 0.0).astype(np.int32)
        h.addRow(-inf, mip_obj_rhs, int(nz_idx.size), nz_idx, orig_col_cost[nz_idx])
        h.changeColsCost(
            n_cols, np.arange(n_cols, dtype=np.int32), np.zeros(n_cols, dtype=np.float64)
        )

        has_epigraph_col = False
        if isinstance(score_linear_weights, dict):
            has_epigraph_col = True
            tau_col = n_cols
            h.addVar(0.0, inf)
            h.changeColCost(tau_col, 1.0)

            m = instance.n_fac
            q_hat = np.asarray(score_linear_weights["bin_pred"], dtype=np.float64)
            mu_hat = np.asarray(score_linear_weights["cont_pred"], dtype=np.float64)
            sig_hat = np.maximum(
                np.asarray(score_linear_weights["cont_scale"], dtype=np.float64),
                float(score_linear_weights.get("scale_floor", 1e-6)),
            )
            a_b = max(float(score_linear_weights.get("a_b", 1.0)), 1e-6)
            a_c = max(float(score_linear_weights.get("a_c", 1.0)), 1e-6)

            for j in range(m):
                h.addRow(
                    -inf,
                    float(q_hat[j]),
                    2,
                    np.array([j, tau_col], dtype=np.int32),
                    np.array([1.0, -a_b]),
                )
                h.addRow(
                    -inf,
                    float(-q_hat[j]),
                    2,
                    np.array([j, tau_col], dtype=np.int32),
                    np.array([-1.0, -a_b]),
                )
                denom_c = float(a_c * sig_hat[j])
                u_col = m + j
                h.addRow(
                    -inf,
                    float(mu_hat[j]),
                    2,
                    np.array([u_col, tau_col], dtype=np.int32),
                    np.array([1.0, -denom_c]),
                )
                h.addRow(
                    -inf,
                    float(-mu_hat[j]),
                    2,
                    np.array([u_col, tau_col], dtype=np.int32),
                    np.array([-1.0, -denom_c]),
                )
        else:
            w = np.asarray(score_linear_weights, dtype=np.float64).ravel()
            if w.size != d_first:
                raise ValueError(f"Expected linear weight vector of length {d_first}, got {w.size}")
            h.changeColsCost(d_first, np.arange(d_first, dtype=np.int32), w)

        if incumbent_proves_nonempty and truth_record.primal_solution is not None:
            full_inc = _build_warmstart_full_vector(instance, truth_record.primal_solution, True)
            if has_epigraph_col:
                init_tau = evaluate_surrogate_score(
                    truth_record.primal_solution, score_linear_weights
                )
                full_inc = np.append(full_inc, init_tau)
            ws_sol = highspy.HighsSolution()
            ws_sol.col_value = full_inc.tolist()
            h.setSolution(ws_sol)

        h.run()
        ran_mip_oracle = True
        sol_out = h.getSolution()
        m_status = h.getModelStatus()
        receipt["score_mip_status"] = str(m_status)
        if (
            sol_out.value_valid
            and len(sol_out.col_value) >= d_first
            and m_status != highspy.HighsModelStatus.kInfeasible
        ):
            cand = np.asarray(sol_out.col_value[:d_first], dtype=np.float64)
            cand[: instance.n_fac] = np.round(cand[: instance.n_fac])
            candidates_to_check.append(("short_mip", cand))
    else:
        receipt["score_mip_status"] = "skipped_pool_only"

    if incumbent_proves_nonempty and truth_record.primal_solution is not None:
        candidates_to_check.append(
            ("fallback", np.asarray(truth_record.primal_solution, dtype=np.float64).copy())
        )
    candidates_to_check.extend(
        ("pool", np.asarray(x, dtype=np.float64).copy()) for x in (incumbent_pool or [])
    )

    best_witness: Optional[np.ndarray] = None
    best_score = np.inf
    best_obj = np.inf
    internal_ver_ledger = CostBreakdown()
    verified_cache: Dict[Tuple[Tuple[int, ...], bytes], Tuple[np.ndarray, VerificationResult]] = {}

    for candidate_source, cand in candidates_to_check:
        cand_arr = np.ascontiguousarray(cand, dtype=np.float64).ravel()
        if cand_arr.size != d_first or not np.all(np.isfinite(cand_arr)):
            continue
        # Exact raw IEEE-754 float64 key (canonicalizing only -0.0 -> +0.0, zero rounding!)
        cand_exact = np.ascontiguousarray(np.where(cand_arr == 0.0, 0.0, cand_arr), dtype=np.float64)
        cand_key = (cand_exact.shape, cand_exact.tobytes())
        cached = verified_cache.get(cand_key)
        if cached is not None and np.array_equal(cached[0], cand_exact):
            ver = cached[1]
        else:
            ver = verify_first_stage_lp_recourse(instance, cand_exact)
            verified_cache[cand_key] = (cand_exact.copy(), ver)
            internal_ver_ledger.add(ver.cost_ledger)
        ver_feas = float(ver.metadata.get("feasibility_residual", np.inf))
        ver_int = float(ver.metadata.get("integrality_residual", np.inf))
        subject_ok = False
        if ver.subject_payload is not None:
            subj = np.asarray(ver.subject_payload, dtype=np.float64).ravel()
            if subj.shape == cand_exact.shape and np.all(np.isfinite(subj)):
                subj_canon = np.where(subj == 0.0, 0.0, subj)
                subject_ok = bool(np.array_equal(subj_canon, cand_exact))
        conservative_obj = float(ver.objective_interval[1]) + (
            1e-7 if eff_epsilon >= 1e-5 else 0.0
        )
        if (
            ver.decision == VerificationDecision.VERIFIED_FEASIBLE
            and subject_ok
            and np.isfinite(ver_feas)
            and np.isfinite(ver_int)
            and ver_feas <= 1e-7
            and ver_int <= 1e-7
            and float(ver.objective_interval[1]) <= obj_budget
            and conservative_obj <= obj_budget
        ):
            sc = evaluate_surrogate_score(cand_exact, score_linear_weights)
            if candidate_source == "pool":
                receipt["eligible_pool_size"] += 1
            score_key = candidate_source + "_score"
            receipt[score_key] = min(receipt[score_key], float(sc))
            if sc < best_score:
                exact_hash = hashlib.sha256(cand_exact.tobytes()).hexdigest()[:16]
                receipt["verification_receipt"] = {
                    "certificate_id": ver.certificate_id,
                    "decision": ver.decision.value,
                    "objective_interval": list(ver.objective_interval),
                    "feasibility_residual": ver_feas,
                    "integrality_residual": ver_int,
                    "subject_hash_exact": exact_hash,
                }
                best_score = sc
                best_witness = cand_exact.copy()
                best_obj = float(ver.objective_interval[1])

    wall = time.perf_counter() - t0
    witness_ledger = CostBreakdown(
        oracle_calls=(1 if ran_mip_oracle else 0) + internal_ver_ledger.oracle_calls,
        verification_samples=internal_ver_ledger.verification_samples,
        wall_sec=wall,
        verification_sec=internal_ver_ledger.verification_sec,
        offline_witness_sec=wall,
        failed_retries=internal_ver_ledger.failed_retries,
    )
    if best_witness is None:
        return {
            **receipt,
            "status": "unknown",
            "witness_valid": False,
            "incumbent_proves_nonempty": incumbent_proves_nonempty,
            "witness_x": None,
            "witness_objective": np.inf,
            "objective_budget_upper": obj_budget,
            "score_upper_bound": np.inf,
            "used_score_mip_dual_bound": False,
            "offline_witness_sec": wall,
            "cost_ledger": witness_ledger,
        }

    receipt["final_score"] = float(best_score)
    receipt["witness_hash"] = hashlib.sha256(
        np.ascontiguousarray(best_witness, dtype=np.float64).tobytes()
    ).hexdigest()[:16]
    return {
        **receipt,
        "status": "verified",
        "witness_valid": True,
        "incumbent_proves_nonempty": incumbent_proves_nonempty,
        "witness_x": best_witness,
        "witness_objective": best_obj,
        "objective_budget_upper": obj_budget,
        "score_upper_bound": float(best_score),
        "used_score_mip_dual_bound": False,
        "offline_witness_sec": wall,
        "cost_ledger": witness_ledger,
    }
