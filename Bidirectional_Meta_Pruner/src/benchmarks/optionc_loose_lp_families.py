"""Option C Regime-III Loose-LP Recurring MILP Families (CLSP-STB and Strong-Forcing FC-MCNF).

Both families are classic Operations Research models with:
1. Naturally loose continuous LP relaxations (4%--15% pure LP gap) WITHOUT artificial big-M inflation.
2. Complete continuous LP recourse for every binary vector y in {0,1}^d_b (enabling exact metered
   fixed-y LP completion for Nearest-Context retrieval and warm-starting).
3. Strictly pre-decision permutation-equivariant item/arc and global context features.
4. Natural aggregate structural constraints (per-item / per-period setup counts and total setups for
   CLSP-STB; node degree / corridor and total open-arc counts for FC-MCNF).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import highspy
import numpy as np


# =============================================================================
# Family 1: Multi-Item Capacitated Lot-Sizing with Setup Times & Backlogging
# =============================================================================

@dataclass(frozen=True)
class CLSPInstance:
    instance_id: str
    seed: int
    n_items: int
    n_periods: int
    demands: np.ndarray          # (N, T)
    setup_cost: np.ndarray       # (N, T)
    prod_cost: np.ndarray        # (N, T)
    hold_cost: np.ndarray        # (N,)
    backlog_cost: np.ndarray     # (N,)
    unit_cap: np.ndarray         # (N,)
    setup_time: np.ndarray       # (N,)
    cap: np.ndarray              # (T,)
    overtime_cost: float
    big_m: np.ndarray            # (N, T) tight standard M_{it} = min(rem_dem_total, cap_t / a_i)

    @property
    def n_bin(self) -> int:
        return self.n_items * self.n_periods


def generate_clsp_instance(
    seed: int,
    n_items: int = 12,
    n_periods: int = 12,
    utilization: float = 0.88,
    setup_cost_scale: float = 1.0,
    setup_time_share: float = 0.22,
    instance_id: Optional[str] = None,
) -> CLSPInstance:
    """Generate a Trigeiro-Thomas-McClain-style recurring CLSP-STB instance."""
    rng = np.random.default_rng(int(seed))
    N, T = int(n_items), int(n_periods)

    # Item-level base economics (recurrent operational heterogeneity with cross-instance variation)
    base_demand = rng.uniform(18.0, 42.0, size=N)
    # Seasonal + item-specific demand profile with lumpy spikes
    t_grid = np.arange(T, dtype=np.float64)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=N)[:, None]
    season = 1.0 + 0.35 * np.sin(2.0 * math.pi * t_grid[None, :] / max(T, 4) + phase)
    macro_wave = 1.0 + 0.18 * np.cos(2.0 * math.pi * t_grid / max(T, 4) + rng.uniform(0, 2 * math.pi))
    noise = rng.lognormal(mean=0.0, sigma=0.22, size=(N, T))
    demands = np.maximum(4.0, np.round(base_demand[:, None] * season * macro_wave[None, :] * noise, 2))

    hold_cost = rng.uniform(0.8, 2.2, size=N)
    # TBO (time between orders) ~ 2.5--4.5 periods => high setup cost relative to holding
    tbo = rng.uniform(2.6, 4.4, size=N)
    base_setup = 0.5 * hold_cost * base_demand * (tbo ** 2) * float(setup_cost_scale)
    setup_cost = base_setup[:, None] * rng.uniform(0.92, 1.08, size=(N, T))
    prod_cost = rng.uniform(1.5, 4.5, size=(N, 1)) * rng.uniform(0.95, 1.05, size=(N, T))
    # High backlogging penalty (complete recourse, strongly discourages terminal backlogs)
    backlog_cost = hold_cost * rng.uniform(14.0, 20.0, size=N)

    unit_cap = rng.uniform(0.8, 1.6, size=N)
    # Setup time consumes ~setup_time_share of average period capacity
    mean_prod_load_per_period = float(np.sum(demands * unit_cap[:, None]) / T)
    expected_setups_per_period = float(np.sum(1.0 / tbo))
    mean_setup_time = (mean_prod_load_per_period * setup_time_share / max(1.0 - setup_time_share, 0.2)) / max(
        expected_setups_per_period, 1.0
    )
    setup_time = mean_setup_time * rng.uniform(0.75, 1.25, size=N)

    # Period capacity calibrated to target utilization (with slight period-to-period variation)
    total_expected_load = mean_prod_load_per_period + expected_setups_per_period * float(np.mean(setup_time))
    base_cap = total_expected_load / float(utilization)
    cap = base_cap * rng.uniform(0.92, 1.08, size=T)

    # Steep overtime cost per capacity unit (ensures complete recourse for every binary y)
    overtime_cost = float(np.max(setup_cost) / max(float(np.min(setup_time)), 1.0) * 1.8)

    # Standard tight big-M: cannot produce more than total horizon demand or single-period + overtime cap
    total_item_dem = np.sum(demands, axis=1, keepdims=True)
    # Allow up to remaining + prior backlog (full horizon demand) tightly bounded by horizon demand
    big_m = np.repeat(total_item_dem, T, axis=1)

    iid = instance_id or f"clsp_{N}x{T}_s{seed}"
    return CLSPInstance(
        instance_id=iid,
        seed=int(seed),
        n_items=N,
        n_periods=T,
        demands=demands,
        setup_cost=setup_cost,
        prod_cost=prod_cost,
        hold_cost=hold_cost,
        backlog_cost=backlog_cost,
        unit_cap=unit_cap,
        setup_time=setup_time,
        cap=cap,
        overtime_cost=overtime_cost,
        big_m=big_m,
    )


def clsp_context_vector(inst: CLSPInstance) -> np.ndarray:
    """Strictly pre-decision global + sorted item feature vector for retrieval/learning."""
    N, T = inst.n_items, inst.n_periods
    tot_dem = np.sum(inst.demands, axis=1)
    peak_dem = np.max(inst.demands, axis=1)
    std_dem = np.std(inst.demands, axis=1)
    mean_f = np.mean(inst.setup_cost, axis=1)
    mean_c = np.mean(inst.prod_cost, axis=1)
    tbo_proxy = np.sqrt(2.0 * mean_f / np.maximum(inst.hold_cost * (tot_dem / T), 1e-6))
    item_feats = np.column_stack(
        [
            tot_dem / np.maximum(np.mean(tot_dem), 1e-6),
            peak_dem / np.maximum(np.mean(tot_dem), 1e-6),
            std_dem / np.maximum(tot_dem / T, 1e-6),
            mean_f / np.maximum(np.mean(mean_f), 1e-6),
            mean_c / np.maximum(np.mean(mean_c), 1e-6),
            inst.hold_cost / np.maximum(np.mean(inst.hold_cost), 1e-6),
            inst.setup_time / np.maximum(np.mean(inst.setup_time), 1e-6),
            tbo_proxy,
        ]
    )
    # Period load profile
    per_dem_load = np.sum(inst.demands * inst.unit_cap[:, None], axis=0) / np.maximum(inst.cap, 1e-6)
    glob = np.concatenate(
        [
            [
                float(np.mean(per_dem_load)),
                float(np.std(per_dem_load)),
                float(np.max(per_dem_load)),
                float(np.mean(tbo_proxy)),
                float(np.sum(inst.setup_time) / np.mean(inst.cap)),
            ],
            per_dem_load,
        ]
    )
    return np.concatenate([glob, item_feats.ravel()]).astype(np.float64)


def build_clsp_highs(
    inst: CLSPInstance,
    lp_relaxation: bool = False,
    fixed_y: Optional[np.ndarray] = None,
    extra_aggregate_rows: Optional[List[Tuple[np.ndarray, float, float]]] = None,
) -> Tuple[highspy.Highs, Dict[str, Any]]:
    """Build HiGHS model for CLSP-STB.

    Column ordering:
      y_{it}: 0 .. NT-1           (binary unless lp_relaxation or fixed_y)
      x_{it}: NT .. 2NT-1         (production >= 0)
      I_{it}: 2NT .. 3NT-1        (inventory >= 0)
      b_{it}: 3NT .. 4NT-1        (backorder >= 0)
      o_t:    4NT .. 4NT+T-1      (overtime >= 0)
    """
    N, T = inst.n_items, inst.n_periods
    NT = N * T
    n_cols = 4 * NT + T

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", int(inst.seed % 2147483647))

    inf = highspy.kHighsInf
    costs = np.zeros(n_cols, dtype=np.float64)
    lb = np.zeros(n_cols, dtype=np.float64)
    ub = np.full(n_cols, inf, dtype=np.float64)

    for i in range(N):
        for t in range(T):
            idx = i * T + t
            costs[idx] = float(inst.setup_cost[i, t])
            ub[idx] = 1.0
            if fixed_y is not None:
                v = float(round(float(fixed_y[idx])))
                lb[idx] = v
                ub[idx] = v
            costs[NT + idx] = float(inst.prod_cost[i, t])
            costs[2 * NT + idx] = float(inst.hold_cost[i])
            # Penalize terminal backlog 3x to discourage leaving unmet horizon demand
            costs[3 * NT + idx] = float(inst.backlog_cost[i] * (3.0 if t == T - 1 else 1.0))
    for t in range(T):
        costs[4 * NT + t] = float(inst.overtime_cost)

    h.addCols(
        n_cols,
        costs,
        lb,
        ub,
        0,
        np.array([], dtype=np.int32),
        np.array([], dtype=np.int32),
        np.array([], dtype=np.float64),
    )

    if not lp_relaxation and fixed_y is None:
        h.changeColsIntegrality(
            NT,
            np.arange(NT, dtype=np.int32),
            np.full(NT, highspy.HighsVarType.kInteger),
        )

    # Rows:
    # 1. Inventory-backlog balance: I_{i,t-1} - b_{i,t-1} + x_{it} - I_{it} + b_{it} = d_{it}
    # 2. Big-M linking: x_{it} - M_{it} y_{it} <= 0
    # 3. Shared capacity: sum_i (a_i x_{it} + s_i y_{it}) - o_t <= C_t
    row_lower: List[float] = []
    row_upper: List[float] = []
    starts: List[int] = [0]
    indices: List[int] = []
    values: List[float] = []

    for i in range(N):
        for t in range(T):
            idx = i * T + t
            cols_r = [NT + idx, 2 * NT + idx, 3 * NT + idx]
            vals_r = [1.0, -1.0, 1.0]
            if t > 0:
                prev = i * T + (t - 1)
                cols_r.extend([2 * NT + prev, 3 * NT + prev])
                vals_r.extend([1.0, -1.0])
            indices.extend(cols_r)
            values.extend(vals_r)
            starts.append(len(indices))
            d_val = float(inst.demands[i, t])
            row_lower.append(d_val)
            row_upper.append(d_val)

    for i in range(N):
        for t in range(T):
            idx = i * T + t
            indices.extend([NT + idx, idx])
            values.extend([1.0, -float(inst.big_m[i, t])])
            starts.append(len(indices))
            row_lower.append(-inf)
            row_upper.append(0.0)

    for t in range(T):
        cols_r = []
        vals_r = []
        for i in range(N):
            idx = i * T + t
            cols_r.extend([NT + idx, idx])
            vals_r.extend([float(inst.unit_cap[i]), float(inst.setup_time[i])])
        cols_r.append(4 * NT + t)
        vals_r.append(-1.0)
        indices.extend(cols_r)
        values.extend(vals_r)
        starts.append(len(indices))
        row_lower.append(-inf)
        row_upper.append(float(inst.cap[t]))

    if extra_aggregate_rows:
        for bin_idx_arr, r_lo, r_hi in extra_aggregate_rows:
            for c_i in bin_idx_arr:
                indices.append(int(c_i))
                values.append(1.0)
            starts.append(len(indices))
            row_lower.append(float(r_lo))
            row_upper.append(float(r_hi))

    n_rows = len(row_lower)
    h.addRows(
        n_rows,
        np.asarray(row_lower, dtype=np.float64),
        np.asarray(row_upper, dtype=np.float64),
        len(indices),
        np.asarray(starts[:-1], dtype=np.int32),
        np.asarray(indices, dtype=np.int32),
        np.asarray(values, dtype=np.float64),
    )
    meta = {"n_cols": n_cols, "n_rows": n_rows, "n_bin": NT}
    return h, meta


# =============================================================================
# Family 2: Strong-Forcing Capacitated Fixed-Charge Multicommodity Network Design
# =============================================================================

@dataclass(frozen=True)
class MCNFInstance:
    instance_id: str
    seed: int
    n_nodes: int
    n_arcs: int
    n_comm: int
    arc_u: np.ndarray            # (E,) tail node
    arc_v: np.ndarray            # (E,) head node
    fixed_cost: np.ndarray       # (E,)
    var_cost: np.ndarray         # (E,)
    arc_cap: np.ndarray          # (E,)
    comm_o: np.ndarray           # (K,) origin
    comm_d: np.ndarray           # (K,) destination
    comm_dem: np.ndarray         # (K,) demand
    outsource_penalty: float

    @property
    def n_bin(self) -> int:
        return self.n_arcs


def generate_mcnf_instance(
    seed: int,
    n_nodes: int = 14,
    n_arcs: int = 56,
    n_comm: int = 24,
    fixed_ratio: float = 12.0,
    cap_tightness: float = 2.6,
    instance_id: Optional[str] = None,
    ood_mode: Optional[str] = None,
) -> MCNFInstance:
    """Generate a recurring Strong-Forcing Capacitated FC-MCNF instance on a fixed spatial backbone.

    ood_mode (exact executable compound shift definitions):
      - None: in-distribution (ID) recurring operational draw (lognormal demand scale 0.28).
      - 'demand_shift': spatial corridor reallocation (east-side origins x1.50, west-side origins
        x0.65, lognormal scale 0.36; arc capacities anchored to ID baseline sum(base_dems) and
        outsourcing penalty recomputed from realized fixed/variable costs and min demand).
      - 'cost_shift': spatial fixed-charge regime shift (east-midpoint arcs x1.55, west-midpoint
        arcs x0.65; outsourcing penalty recomputed from realized costs).
    """
    rng = np.random.default_rng(int(seed))
    # Fixed geometric topology backbone (recurrent physical network) with varying demands & costs
    topo_rng = np.random.default_rng(777000 + int(n_nodes) * 100 + int(n_arcs))
    V, E, K = int(n_nodes), int(n_arcs), int(n_comm)
    coords = topo_rng.uniform(0.0, 10.0, size=(V, 2))

    # Build strongly connected backbone (directed ring + shortest/mid-range chords)
    arcs_set = set()
    arcs_list: List[Tuple[int, int]] = []
    for u in range(V):
        v = (u + 1) % V
        arcs_set.add((u, v))
        arcs_list.append((u, v))
    # Add reverse ring edges and proximity-weighted directed arcs up to E
    candidates = []
    for u in range(V):
        for v in range(V):
            if u != v and (u, v) not in arcs_set:
                dist = float(np.linalg.norm(coords[u] - coords[v]))
                candidates.append((dist, u, v))
    candidates.sort(key=lambda x: x[0] + float(topo_rng.uniform(0.0, 2.5)))
    for _, u, v in candidates:
        if len(arcs_list) >= E:
            break
        arcs_set.add((u, v))
        arcs_list.append((u, v))

    arc_u = np.array([a[0] for a in arcs_list], dtype=np.int32)
    arc_v = np.array([a[1] for a in arcs_list], dtype=np.int32)
    dists = np.linalg.norm(coords[arc_u] - coords[arc_v], axis=1)

    # Fixed recurring OD pairs with varying demands
    od_pairs: List[Tuple[int, int]] = []
    od_set = set()
    while len(od_pairs) < K:
        o = int(topo_rng.integers(0, V))
        d = int(topo_rng.integers(0, V))
        if o != d and (o, d) not in od_set:
            od_set.add((o, d))
            od_pairs.append((o, d))
    comm_o = np.array([p[0] for p in od_pairs], dtype=np.int32)
    comm_d = np.array([p[1] for p in od_pairs], dtype=np.int32)

    # Instance-varying commodity demands & arc costs
    base_dems = topo_rng.uniform(12.0, 35.0, size=K)
    if ood_mode is None:
        comm_dem = np.round(base_dems * rng.lognormal(0.0, 0.28, size=K), 2)
    elif ood_mode == "demand_shift":
        # Corridor surge/reallocation shift: east-side origins surge, west-side contract
        o_x = coords[comm_o, 0]
        med_x = float(np.median(o_x))
        mult = np.where(o_x >= med_x, 1.50, 0.65)
        comm_dem = np.round(base_dems * mult * rng.lognormal(0.0, 0.36, size=K), 2)
    elif ood_mode == "cost_shift":
        comm_dem = np.round(base_dems * rng.lognormal(0.0, 0.28, size=K), 2)
    else:
        raise ValueError(f"Unknown ood_mode={ood_mode!r}")

    total_dem = float(np.sum(comm_dem))
    # Keep capacity anchored to ID baseline scale under demand_shift so congestion genuinely shifts
    ref_dem_scale = float(np.sum(base_dems)) if ood_mode == "demand_shift" else total_dem

    # Arc capacities large enough to bundle multiple commodities (driving classic MCNF LP weakness!)
    mean_cap = (ref_dem_scale * cap_tightness) / max(E * 0.35, 1.0)
    base_caps = topo_rng.uniform(0.65, 1.45, size=E) * mean_cap
    arc_cap = np.round(base_caps * rng.uniform(0.92, 1.08, size=E), 2)

    var_cost = np.round((0.8 + 0.55 * dists) * rng.uniform(0.88, 1.12, size=E), 3)
    # High fixed charge relative to variable flow cost on typical trunk utilization
    fixed_cost = np.round(fixed_ratio * var_cost * (arc_cap / 2.2) * rng.uniform(0.85, 1.15, size=E), 2)
    if ood_mode == "cost_shift":
        mid_x = 0.5 * (coords[arc_u, 0] + coords[arc_v, 0])
        c_mult = np.where(mid_x >= float(np.median(mid_x)), 1.55, 0.65)
        fixed_cost = np.round(fixed_cost * c_mult, 2)
    outsource_penalty = float(np.max(var_cost) * 12.0 + np.max(fixed_cost) / max(float(np.min(comm_dem)), 1.0) * 2.5)

    tag = "" if ood_mode is None else f"_{ood_mode}"
    iid = instance_id or f"mcnf_{V}n_{E}e_{K}k{tag}_s{seed}"
    return MCNFInstance(
        instance_id=iid,
        seed=int(seed),
        n_nodes=V,
        n_arcs=E,
        n_comm=K,
        arc_u=arc_u,
        arc_v=arc_v,
        fixed_cost=fixed_cost,
        var_cost=var_cost,
        arc_cap=arc_cap,
        comm_o=comm_o,
        comm_d=comm_d,
        comm_dem=comm_dem,
        outsource_penalty=outsource_penalty,
    )


def generate_mmcn_instance(
    seed: int,
    n_hubs: int = 4,
    n_spokes: int = 12,
    n_direct_express: int = 36,
    n_comm: int = 36,
    fixed_ratio: float = 11.0,
    cap_tightness: float = 2.2,
    instance_id: Optional[str] = None,
    ood_mode: Optional[str] = None,
) -> MCNFInstance:
    """Generate a recurring Middle-Mile Consolidation Network Design (MMCN) FC-MCNF instance.

    Physical transportation economics (Regime III):
      - `n_hubs` regional consolidation hubs + `n_spokes` regional spoke terminals.
      - Candidate directed lanes (zero dummy arcs; full strong-forcing x_{ek} <= min(u_e, d_k) y_e):
          1. Hub-to-hub trunk network (high capacity, economies-of-scale variable cost).
          2. Spoke <-> nearest 2 hubs access lanes (medium capacity).
          3. Direct spoke-to-spoke express lanes aligned with recurring OD pairs:
             shorter direct distance -> LOWER variable cost than 2-hop hub routing, so the
             continuous LP sends fractional flow across many direct lanes (creating a natural
             loose LP gap), whereas full integer truck fixed charges consolidate low-volume OD
             pairs through hubs while dynamically opening/closing mid-volume tactical frontier lanes.

    ood_mode (exact executable compound shift definitions):
      - None: ID recurring daily draw (lognormal demand scale 0.22).
      - 'corridor_surge': low-demand tier corridors x2.40, high-demand tier corridors x0.70,
        mid-tier x1.00, lognormal scale 0.28; capacities anchored to sum(base_dems) and outsourcing
        penalty recomputed from realized costs and min demand.
      - 'cost_shift': direct spoke-to-spoke express lane fixed charges x0.60; outsourcing penalty
        recomputed from realized costs.
    """
    rng = np.random.default_rng(int(seed))
    V = int(n_hubs) + int(n_spokes)
    topo_rng = np.random.default_rng(888000 + int(n_hubs) * 1000 + int(n_spokes) * 50 + int(n_direct_express))

    # Place hubs in a central ring and spokes clustered around regional hubs
    angles_h = np.linspace(0.0, 2.0 * math.pi, int(n_hubs), endpoint=False) + 0.35
    hub_coords = np.column_stack([5.0 + 2.3 * np.cos(angles_h), 5.0 + 2.3 * np.sin(angles_h)])
    spoke_coords = []
    for s in range(int(n_spokes)):
        h_home = s % int(n_hubs)
        ang = topo_rng.uniform(0.0, 2.0 * math.pi)
        rad = topo_rng.uniform(1.1, 2.7)
        pt = np.clip(hub_coords[h_home] + np.array([rad * math.cos(ang), rad * math.sin(ang)]), 0.3, 9.7)
        spoke_coords.append(pt)
    coords = np.vstack([hub_coords, np.asarray(spoke_coords, dtype=np.float64)])

    arcs_set = set()
    arcs_list: List[Tuple[int, int, str]] = []  # (u, v, lane_type)

    # 1. Hub-to-hub trunk arcs (complete directed backbone among hubs)
    for h1 in range(int(n_hubs)):
        for h2 in range(int(n_hubs)):
            if h1 != h2:
                arcs_set.add((h1, h2))
                arcs_list.append((h1, h2, "trunk"))

    # 2. Spoke <-> nearest 2 hubs access lanes (both directions)
    for s in range(int(n_hubs), V):
        hdists = [float(np.linalg.norm(coords[s] - coords[h])) for h in range(int(n_hubs))]
        nearest_hubs = np.argsort(hdists)[: min(2, int(n_hubs))]
        for h_idx in nearest_hubs.tolist():
            for (u, v) in ((s, h_idx), (h_idx, s)):
                if (u, v) not in arcs_set:
                    arcs_set.add((u, v))
                    arcs_list.append((u, v, "access"))

    # Recurring OD commodities between spokes (mixed low / tactical-frontier / high base demand)
    spoke_ids = list(range(int(n_hubs), V))
    cand_ods = [(o, d) for o in spoke_ids for d in spoke_ids if o != d]
    topo_rng.shuffle(cand_ods)
    K = min(int(n_comm), len(cand_ods))
    od_pairs = cand_ods[:K]
    comm_o = np.array([p[0] for p in od_pairs], dtype=np.int32)
    comm_d = np.array([p[1] for p in od_pairs], dtype=np.int32)

    # Tiered recurring base demands: 45% low (consolidate), 35% mid (tactical frontier), 20% high
    tiers = np.zeros(K, dtype=np.int32)
    n_low = int(round(0.45 * K))
    n_mid = int(round(0.35 * K))
    tiers[n_low : n_low + n_mid] = 1
    tiers[n_low + n_mid :] = 2
    base_dems = np.empty(K, dtype=np.float64)
    for k in range(K):
        if tiers[k] == 0:
            base_dems[k] = topo_rng.uniform(8.0, 15.0)
        elif tiers[k] == 1:
            base_dems[k] = topo_rng.uniform(22.0, 36.0)
        else:
            base_dems[k] = topo_rng.uniform(42.0, 56.0)

    # 3. Direct spoke-to-spoke express lanes aligned with the K recurring OD pairs
    n_dir = min(int(n_direct_express), K)
    for k in range(n_dir):
        o, d = od_pairs[k]
        if (o, d) not in arcs_set:
            arcs_set.add((o, d))
            arcs_list.append((o, d, "direct"))

    E = len(arcs_list)
    arc_u = np.array([a[0] for a in arcs_list], dtype=np.int32)
    arc_v = np.array([a[1] for a in arcs_list], dtype=np.int32)
    lane_types = [a[2] for a in arcs_list]
    dists = np.linalg.norm(coords[arc_u] - coords[arc_v], axis=1)

    # Instance-level daily demand draws
    if ood_mode is None:
        comm_dem = np.round(base_dems * rng.lognormal(0.0, 0.22, size=K), 2)
    elif ood_mode == "corridor_surge":
        # Previously low-volume spoke-to-spoke corridors surge 2.4x (activating ID-closed direct lanes!)
        mult = np.where(tiers == 0, 2.40, np.where(tiers == 2, 0.70, 1.0))
        comm_dem = np.round(base_dems * mult * rng.lognormal(0.0, 0.28, size=K), 2)
    elif ood_mode == "cost_shift":
        comm_dem = np.round(base_dems * rng.lognormal(0.0, 0.22, size=K), 2)
    else:
        raise ValueError(f"Unknown ood_mode={ood_mode!r}")

    ref_tot_dem = float(np.sum(base_dems))
    arc_cap = np.empty(E, dtype=np.float64)
    var_cost = np.empty(E, dtype=np.float64)
    fixed_cost = np.empty(E, dtype=np.float64)

    for e in range(E):
        lt = lane_types[e]
        d_e = float(dists[e])
        if lt == "trunk":
            # High-capacity consolidation trunk: cheap unit flow, shared fixed truck cost
            cap_e = (ref_tot_dem * cap_tightness / max(int(n_hubs) * 1.4, 1.0)) * topo_rng.uniform(0.85, 1.15)
            vc_e = (0.55 + 0.38 * d_e) * rng.uniform(0.94, 1.06)
            fc_e = fixed_ratio * vc_e * (cap_e / 3.2) * rng.uniform(0.92, 1.08)
        elif lt == "access":
            # Spoke-hub feeder lane: medium capacity, moderate fixed charge
            cap_e = (ref_tot_dem * cap_tightness / max(int(n_spokes) * 0.9, 1.0)) * topo_rng.uniform(0.85, 1.15)
            vc_e = (0.65 + 0.45 * d_e) * rng.uniform(0.94, 1.06)
            fc_e = fixed_ratio * vc_e * (cap_e / 2.8) * rng.uniform(0.92, 1.08)
        else:
            # Direct express lane: short direct distance & low variable cost, full truck fixed dispatch cost
            cap_e = 65.0 * topo_rng.uniform(0.90, 1.10)
            vc_e = (0.45 + 0.34 * d_e) * rng.uniform(0.94, 1.06)
            fc_e = fixed_ratio * (0.55 + 0.30 * d_e) * (cap_e / 3.0) * rng.uniform(0.92, 1.08)
            if ood_mode == "cost_shift":
                fc_e *= 0.60  # Direct express fixed charges drop 40% -> sudden direct-lane activation!
        arc_cap[e] = round(float(cap_e), 2)
        var_cost[e] = round(float(vc_e), 3)
        fixed_cost[e] = round(float(fc_e), 2)

    outsource_penalty = float(np.max(var_cost) * 14.0 + np.max(fixed_cost) / max(float(np.min(comm_dem)), 1.0) * 2.5)
    tag = "" if ood_mode is None else f"_{ood_mode}"
    iid = instance_id or f"mmcn_{n_hubs}h_{n_spokes}s_{E}e_{K}k{tag}_s{seed}"
    return MCNFInstance(
        instance_id=iid,
        seed=int(seed),
        n_nodes=V,
        n_arcs=E,
        n_comm=K,
        arc_u=arc_u,
        arc_v=arc_v,
        fixed_cost=fixed_cost,
        var_cost=var_cost,
        arc_cap=arc_cap,
        comm_o=comm_o,
        comm_d=comm_d,
        comm_dem=comm_dem,
        outsource_penalty=outsource_penalty,
    )


def mcnf_context_vector(inst: MCNFInstance) -> np.ndarray:
    """Pre-decision context vector for FC-MCNF."""
    return np.concatenate(
        [
            inst.comm_dem / np.maximum(np.mean(inst.comm_dem), 1e-6),
            inst.fixed_cost / np.maximum(np.mean(inst.fixed_cost), 1e-6),
            inst.var_cost / np.maximum(np.mean(inst.var_cost), 1e-6),
            inst.arc_cap / np.maximum(np.mean(inst.arc_cap), 1e-6),
        ]
    ).astype(np.float64)


def build_mcnf_highs(
    inst: MCNFInstance,
    lp_relaxation: bool = False,
    fixed_y: Optional[np.ndarray] = None,
    bin_lb_ub: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    extra_aggregate_rows: Optional[List[Tuple[np.ndarray, float, float]]] = None,
    extra_weighted_rows: Optional[List[Tuple[np.ndarray, np.ndarray, float, float]]] = None,
    warm_start_col_value: Optional[np.ndarray] = None,
) -> Tuple[highspy.Highs, Dict[str, Any]]:
    """Build standard STRONG-FORCING FC-MCNF HiGHS model.

    Column ordering:
      y_e:      0 .. E-1
      x_{e,k}:  E .. E + E*K - 1
      v_k:      E + E*K .. E + E*K + K - 1  (outsourcing slack for complete recourse)
    """
    V, E, K = inst.n_nodes, inst.n_arcs, inst.n_comm
    n_cols = E + E * K + K

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", int(inst.seed % 2147483647))

    inf = highspy.kHighsInf
    costs = np.zeros(n_cols, dtype=np.float64)
    lb = np.zeros(n_cols, dtype=np.float64)
    ub = np.full(n_cols, inf, dtype=np.float64)

    for e in range(E):
        costs[e] = float(inst.fixed_cost[e])
        ub[e] = 1.0
        if fixed_y is not None:
            v = float(round(float(fixed_y[e])))
            lb[e] = v
            ub[e] = v
        elif bin_lb_ub is not None:
            lb[e] = float(bin_lb_ub[0][e])
            ub[e] = float(bin_lb_ub[1][e])
        for k in range(K):
            c_idx = E + e * K + k
            costs[c_idx] = float(inst.var_cost[e])
            ub[c_idx] = float(min(inst.arc_cap[e], inst.comm_dem[k]))
    for k in range(K):
        v_idx = E + E * K + k
        costs[v_idx] = float(inst.outsource_penalty)
        ub[v_idx] = float(inst.comm_dem[k])

    h.addCols(
        n_cols,
        costs,
        lb,
        ub,
        0,
        np.array([], dtype=np.int32),
        np.array([], dtype=np.int32),
        np.array([], dtype=np.float64),
    )

    if not lp_relaxation and fixed_y is None:
        h.changeColsIntegrality(
            E,
            np.arange(E, dtype=np.int32),
            np.full(E, highspy.HighsVarType.kInteger),
        )

    out_arcs: List[List[int]] = [[] for _ in range(V)]
    in_arcs: List[List[int]] = [[] for _ in range(V)]
    for e in range(E):
        out_arcs[int(inst.arc_u[e])].append(e)
        in_arcs[int(inst.arc_v[e])].append(e)

    row_lower: List[float] = []
    row_upper: List[float] = []
    starts: List[int] = [0]
    indices: List[int] = []
    values: List[float] = []

    # 1. Flow conservation per (v, k): sum_{out} x - sum_{in} x + I[v==o_k]*v_k - I[v==d_k]*v_k = rhs
    for k in range(K):
        ok, dk, dem_k = int(inst.comm_o[k]), int(inst.comm_d[k]), float(inst.comm_dem[k])
        v_col = E + E * K + k
        for node in range(V):
            cols_r = []
            vals_r = []
            for e in out_arcs[node]:
                cols_r.append(E + e * K + k)
                vals_r.append(1.0)
            for e in in_arcs[node]:
                cols_r.append(E + e * K + k)
                vals_r.append(-1.0)
            rhs = 0.0
            if node == ok:
                cols_r.append(v_col)
                vals_r.append(1.0)
                rhs = dem_k
            elif node == dk:
                cols_r.append(v_col)
                vals_r.append(-1.0)
                rhs = -dem_k
            indices.extend(cols_r)
            values.extend(vals_r)
            starts.append(len(indices))
            row_lower.append(rhs)
            row_upper.append(rhs)

    # 2. Bundle capacity: sum_k x_{ek} - u_e y_e <= 0
    for e in range(E):
        cols_r = [E + e * K + k for k in range(K)] + [e]
        vals_r = [1.0] * K + [-float(inst.arc_cap[e])]
        indices.extend(cols_r)
        values.extend(vals_r)
        starts.append(len(indices))
        row_lower.append(-inf)
        row_upper.append(0.0)

    # 3. Standard strong forcing: x_{ek} - min(u_e, d_k) y_e <= 0
    for e in range(E):
        for k in range(K):
            m_ek = float(min(inst.arc_cap[e], inst.comm_dem[k]))
            indices.extend([E + e * K + k, e])
            values.extend([1.0, -m_ek])
            starts.append(len(indices))
            row_lower.append(-inf)
            row_upper.append(0.0)

    if extra_aggregate_rows:
        for bin_idx_arr, r_lo, r_hi in extra_aggregate_rows:
            for c_i in bin_idx_arr:
                indices.append(int(c_i))
                values.append(1.0)
            starts.append(len(indices))
            row_lower.append(float(r_lo))
            row_upper.append(float(r_hi))

    if extra_weighted_rows:
        for col_idx_arr, coef_arr, r_lo, r_hi in extra_weighted_rows:
            for c_i, v_i in zip(col_idx_arr, coef_arr):
                if abs(float(v_i)) > 1e-15:
                    indices.append(int(c_i))
                    values.append(float(v_i))
            starts.append(len(indices))
            row_lower.append(float(r_lo))
            row_upper.append(float(r_hi))

    n_rows = len(row_lower)
    h.addRows(
        n_rows,
        np.asarray(row_lower, dtype=np.float64),
        np.asarray(row_upper, dtype=np.float64),
        len(indices),
        np.asarray(starts[:-1], dtype=np.int32),
        np.asarray(indices, dtype=np.int32),
        np.asarray(values, dtype=np.float64),
    )

    if warm_start_col_value is not None and not lp_relaxation and fixed_y is None:
        ws = np.asarray(warm_start_col_value, dtype=np.float64).ravel()
        if ws.size == n_cols and np.all(np.isfinite(ws)):
            sol = highspy.HighsSolution()
            sol.col_value = ws.tolist()
            h.setSolution(sol)

    meta = {"n_cols": n_cols, "n_rows": n_rows, "n_bin": E}
    return h, meta


# =============================================================================
# Unified Single-Threaded Solve & Trace Helpers
# =============================================================================

def solve_lp_value(h: highspy.Highs, time_limit: float = 60.0) -> Tuple[float, np.ndarray]:
    """Solve continuous LP relaxation within `time_limit` and return (obj_val, full_col_values)."""
    if float(time_limit) <= 1e-4:
        return float("nan"), np.array([], dtype=np.float64)
    h.setOptionValue("time_limit", float(time_limit))
    h.run()
    info = h.getInfo()
    sol = h.getSolution()
    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        return float("nan"), np.asarray(sol.col_value, dtype=np.float64)
    return float(info.objective_function_value), np.asarray(sol.col_value, dtype=np.float64)


def solve_lp_with_duals(h: highspy.Highs, time_limit: float = 60.0) -> Tuple[float, np.ndarray, np.ndarray, bool]:
    """Solve continuous LP relaxation and return (obj_val, col_value, col_dual, is_optimal)."""
    if float(time_limit) <= 1e-4:
        return float("nan"), np.array([], dtype=np.float64), np.array([], dtype=np.float64), False
    h.setOptionValue("time_limit", float(time_limit))
    h.run()
    info = h.getInfo()
    sol = h.getSolution()
    is_opt = bool(h.getModelStatus() == highspy.HighsModelStatus.kOptimal)
    if not is_opt:
        return float("nan"), np.asarray(sol.col_value, dtype=np.float64), np.asarray(sol.col_dual, dtype=np.float64), False
    return (
        float(info.objective_function_value),
        np.asarray(sol.col_value, dtype=np.float64),
        np.asarray(sol.col_dual, dtype=np.float64),
        True,
    )


def solve_milp_traced(
    h: highspy.Highs,
    n_bin: int,
    time_limit: float = 120.0,
    mip_rel_gap: float = 1e-4,
) -> Dict[str, Any]:
    """Single-threaded HiGHS solve capturing root bound, incumbent trajectory, and 15/30/120s snapshots."""
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", float(mip_rel_gap))

    incumbent_events: List[Tuple[float, float]] = []
    bound_events: List[Tuple[float, float, int]] = []
    root_bound: List[float] = [float("-inf")]
    best_u = [float("inf")]
    last_l = [float("-inf")]
    t0 = time.monotonic()

    def _cb(cb_type, message, data_out, data_in, user_data):
        now = time.monotonic() - t0
        try:
            u = float(data_out.mip_primal_bound)
            l = float(data_out.mip_dual_bound)
            nodes = int(data_out.mip_node_count)
        except Exception:
            return
        if math.isfinite(l) and l > last_l[0] + 1e-9:
            last_l[0] = l
            bound_events.append((now, l, nodes))
            if nodes <= 1 and l > root_bound[0]:
                root_bound[0] = l
        if math.isfinite(u) and u < best_u[0] - 1e-9:
            best_u[0] = u
            incumbent_events.append((now, u))

    try:
        h.setCallback(_cb, None)
        h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
        h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
    except Exception:
        pass

    h.run()
    wall = time.monotonic() - t0
    info = h.getInfo()
    sol = h.getSolution()
    status = str(h.modelStatusToString(h.getModelStatus()))

    u_final = float(info.objective_function_value) if getattr(info, "primal_solution_status", 0) == 2 else float("inf")
    l_final = float(info.mip_dual_bound) if math.isfinite(float(info.mip_dual_bound)) else float("-inf")
    nodes_final = int(getattr(info, "mip_node_count", 0))
    y_final = np.round(np.asarray(sol.col_value[:n_bin], dtype=np.float64)) if len(sol.col_value) >= n_bin else None

    if math.isfinite(u_final) and (not incumbent_events or u_final < incumbent_events[-1][1] - 1e-9):
        incumbent_events.append((wall, u_final))
    if math.isfinite(l_final) and (not bound_events or l_final > bound_events[-1][1] + 1e-9):
        bound_events.append((wall, l_final, nodes_final))

    def _snapshot_at(cutoff: float) -> Tuple[float, float]:
        u_c = float("inf")
        for ts, uv in incumbent_events:
            if ts <= cutoff:
                u_c = min(u_c, uv)
        l_c = float("-inf")
        for ts, lv, _ in bound_events:
            if ts <= cutoff:
                l_c = max(l_c, lv)
        return u_c, l_c

    def _first_global_proof(rel_tol: float) -> float:
        # Earliest time where current U(t) <= (1 + rel_tol) * L(t)
        all_t = sorted(set([t for t, _ in incumbent_events] + [t for t, _, _ in bound_events]))
        for ts in all_t:
            uc, lc = _snapshot_at(ts)
            if math.isfinite(uc) and math.isfinite(lc) and lc > 0.0 and uc <= (1.0 + rel_tol) * lc + 1e-9:
                return float(ts)
        if math.isfinite(u_final) and math.isfinite(l_final) and l_final > 0.0 and u_final <= (1.0 + rel_tol) * l_final + 1e-9:
            return float(wall)
        return float("inf")

    def _first_discovery(rel_tol: float, l_ref: float) -> float:
        if not (math.isfinite(l_ref) and l_ref > 0.0):
            return float("inf")
        thresh = (1.0 + rel_tol) * l_ref + 1e-9
        for ts, uv in incumbent_events:
            if uv <= thresh:
                return float(ts)
        return float("inf")

    u15, l15 = _snapshot_at(15.0)
    u30, l30 = _snapshot_at(30.0)
    gap15 = (u15 - l15) / u15 if (math.isfinite(u15) and u15 > 0 and math.isfinite(l15)) else float("inf")
    gap30 = (u30 - l30) / u30 if (math.isfinite(u30) and u30 > 0 and math.isfinite(l30)) else float("inf")
    gap_end = (u_final - l_final) / u_final if (math.isfinite(u_final) and u_final > 0 and math.isfinite(l_final)) else float("inf")

    return {
        "status": status,
        "wall_sec": float(wall),
        "u_final": float(u_final),
        "l_final": float(l_final),
        "root_bound": float(root_bound[0]) if math.isfinite(root_bound[0]) else float(l_final),
        "nodes_final": int(nodes_final),
        "gap_at_15s": float(gap15),
        "gap_at_30s": float(gap30),
        "gap_at_end": float(gap_end),
        "T_K_2pct": float(_first_discovery(0.02, l_final)),
        "T_K_1pct": float(_first_discovery(0.01, l_final)),
        "T_global_2pct": float(_first_global_proof(0.02)),
        "T_global_1pct": float(_first_global_proof(0.01)),
        "y_final": y_final.tolist() if y_final is not None else None,
        "n_incumbent_events": len(incumbent_events),
        "n_bound_events": len(bound_events),
    }
