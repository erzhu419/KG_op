"""Standalone Track A Native Hardness Pilot Instance Generator & Extensive-Form Builder.

Implements GPT-6 Pro §2.2–2.3 specification for the 48-instance native hardness pilot:
- 100% standalone module importing ONLY `numpy`, `scipy`, `highspy`, and Python stdlib
  (zero imports from `src.*` or `track_a_2sp_cflp.py` to guarantee zero cross-worker conflict).
- Problem scale: `I = 24` facilities, `J = 48` customers, `S = 32` scenarios
  (`24` binary opening `y_i`, `24` continuous expansion `u_i`, extensive form `38,448` cols,
  `2,328` rows).
- Regional spatial & near-substitute structure:
  - `6` spatial regions, `8` customers and `4` facilities per region (`2` near-substitute pairs
    per region).
  - For each facility pair, generates a shared regional location, capacity, cost, and route
    congestion prototype, then applies non-identical perturbations of magnitude `xi` (spatial
    perturbation scaled by regional radius `r_reg`, relative capacity & cost trade-off
    perturbations of magnitude `xi`) so paired facilities are neither identical duplicates nor
    trivially dominated across all customers and cost margins.
- Exact 2^3 = 8 factorial family cells x 6 independent seeds = 48 independent instances:
  - `gamma in {1.15, 1.35}`: exact finite-scenario normalized total base capacity ratio
    `gamma = sum_i K_i / (sum_s p_s sum_j d_{js})` normalized AFTER scenario demands are
    generated so realized `gamma` matches target to `< 1e-12` (`<< 1e-9`).
  - `max_expansion`: `e_bar_i = 0.20 * K_i`.
  - `lambda_F in {1.0, 2.5}`: fixed-cost multiplier on `95.0 + 1.85 * K_i * noise_i`.
  - `xi in {0.03, 0.12}`: pairwise perturbation strength for near-substitute pairs.
  - Shipping cost `12.0 + 42.0 * distance * congestion` and `penalty_unmet = 160.0`.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import highspy
import numpy as np
from scipy import sparse

GAMMA_LEVELS: Tuple[float, ...] = (1.15, 1.35)
LAMBDA_F_LEVELS: Tuple[float, ...] = (1.0, 2.5)
XI_LEVELS: Tuple[float, ...] = (0.03, 0.12)
PILOT_REPLICATES_PER_CELL: int = 6
PILOT_BASE_SEED: int = 20261100


def get_highspy_version() -> str:
    """Return exact installed highspy / HiGHS version string."""
    try:
        pkg_ver = importlib.metadata.version("highspy")
    except importlib.metadata.PackageNotFoundError:
        pkg_ver = "unknown"
    h = highspy.Highs()
    core_ver = h.version() if hasattr(h, "version") else pkg_ver
    return str(core_ver if core_ver else pkg_ver)


def sha256_arrays(*arrays: np.ndarray, prefix: str = "") -> str:
    """Compute deterministic 16-hex SHA-256 over rounded float64 arrays."""
    h = hashlib.sha256()
    if prefix:
        h.update(prefix.encode("utf-8"))
    for arr in arrays:
        contig = np.ascontiguousarray(np.round(np.asarray(arr, dtype=np.float64), decimals=12))
        h.update(str(contig.shape).encode("utf-8"))
        h.update(contig.tobytes())
    return h.hexdigest()[:16]


def format_cell_id(gamma: float, lambda_F: float, xi: float) -> str:
    """Return canonical string identifier for a (gamma, lambda_F, xi) factorial cell."""
    g_str = f"{gamma:.2f}".replace(".", "p")
    lf_str = f"{lambda_F:.1f}".replace(".", "p")
    xi_str = f"{xi:.2f}".replace(".", "p")
    return f"g{g_str}_lF{lf_str}_xi{xi_str}"


def build_pilot_48_manifest(base_seed: int = PILOT_BASE_SEED) -> List[Dict[str, Any]]:
    """Build deterministic manifest of all 48 independent pilot instances (8 cells x 6 seeds)."""
    manifest: List[Dict[str, Any]] = []
    cell_idx = 0
    inst_idx = 0
    for gamma in GAMMA_LEVELS:
        for lambda_F in LAMBDA_F_LEVELS:
            for xi in XI_LEVELS:
                cell_id = format_cell_id(gamma, lambda_F, xi)
                for rep in range(PILOT_REPLICATES_PER_CELL):
                    # Distinct independent seed per (cell, rep) so all 48 instances are independent
                    seed = int(base_seed + 1000 * cell_idx + rep)
                    instance_id = f"pilot24_{cell_id}_rep{rep:02d}"
                    manifest.append(
                        {
                            "instance_index": inst_idx,
                            "cell_index": cell_idx,
                            "replicate_index": rep,
                            "instance_id": instance_id,
                            "cell_id": cell_id,
                            "gamma": float(gamma),
                            "lambda_F": float(lambda_F),
                            "xi": float(xi),
                            "seed": seed,
                            "n_fac": 24,
                            "n_cust": 48,
                            "n_scen": 32,
                            "n_regions": 6,
                        }
                    )
                    inst_idx += 1
                cell_idx += 1
    return manifest


@dataclass(frozen=True)
class TrackAPilotInstance:
    """Standalone 2-stage stochastic CFLP instance for the 24/48/32 native hardness pilot."""

    instance_id: str
    cell_id: str
    n_fac: int
    n_cust: int
    n_scen: int
    n_regions: int
    gamma_target: float
    gamma_realized: float
    lambda_F: float
    xi: float
    seed: int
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
    facility_region: np.ndarray  # (n_fac,)
    facility_pair_id: np.ndarray  # (n_fac,)
    customer_region: np.ndarray  # (n_cust,)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return 2 * self.n_fac

    @property
    def expected_total_demand(self) -> float:
        return float(self.scenario_probs @ np.sum(self.demands, axis=1))

    @property
    def instance_hash(self) -> str:
        return sha256_arrays(
            self.fixed_cost,
            self.expansion_cost,
            self.base_capacity,
            self.max_expansion,
            self.ship_cost,
            np.array([self.penalty_unmet], dtype=np.float64),
            prefix=f"cflp_pilot_n{self.n_fac}_m{self.n_cust}",
        )

    @property
    def scenario_hash(self) -> str:
        return sha256_arrays(
            self.demands,
            self.scenario_probs,
            prefix=f"scen_pilot_s{self.n_scen}",
        )


def verify_pairwise_non_dominance(instance: TrackAPilotInstance, tol: float = 1e-9) -> Dict[str, Any]:
    """Verify that every near-substitute facility pair is neither identical nor trivially dominated."""
    n_pairs = instance.n_fac // 2
    min_coord_dist = np.inf
    min_rel_cap_diff = np.inf
    dominated_pairs: List[int] = []
    duplicate_pairs: List[int] = []

    for p_id in range(n_pairs):
        i_a = 2 * p_id
        i_b = 2 * p_id + 1
        c_dist = float(np.linalg.norm(instance.facility_coords[i_a] - instance.facility_coords[i_b]))
        rel_cap = abs(float(instance.base_capacity[i_a] - instance.base_capacity[i_b])) / max(
            0.5 * float(instance.base_capacity[i_a] + instance.base_capacity[i_b]), 1e-12
        )
        min_coord_dist = min(min_coord_dist, c_dist)
        min_rel_cap_diff = min(min_rel_cap_diff, rel_cap)

        if c_dist <= tol and rel_cap <= tol:
            duplicate_pairs.append(p_id)

        # Facility u trivially dominates v if u has >= capacity, >= max_expansion, <= fixed_cost,
        # <= expansion_cost, and <= shipping cost for EVERY customer simultaneously.
        a_dom_b = (
            instance.base_capacity[i_a] >= instance.base_capacity[i_b] - tol
            and instance.max_expansion[i_a] >= instance.max_expansion[i_b] - tol
            and instance.fixed_cost[i_a] <= instance.fixed_cost[i_b] + tol
            and instance.expansion_cost[i_a] <= instance.expansion_cost[i_b] + tol
            and bool(np.all(instance.ship_cost[i_a, :] <= instance.ship_cost[i_b, :] + tol))
        )
        b_dom_a = (
            instance.base_capacity[i_b] >= instance.base_capacity[i_a] - tol
            and instance.max_expansion[i_b] >= instance.max_expansion[i_a] - tol
            and instance.fixed_cost[i_b] <= instance.fixed_cost[i_a] + tol
            and instance.expansion_cost[i_b] <= instance.expansion_cost[i_a] + tol
            and bool(np.all(instance.ship_cost[i_b, :] <= instance.ship_cost[i_a, :] + tol))
        )
        if a_dom_b or b_dom_a:
            dominated_pairs.append(p_id)

    return {
        "n_pairs": n_pairs,
        "non_duplicate_ok": len(duplicate_pairs) == 0,
        "non_dominated_ok": len(dominated_pairs) == 0,
        "duplicate_pairs": duplicate_pairs,
        "dominated_pairs": dominated_pairs,
        "min_pair_coord_distance": float(min_coord_dist),
        "min_pair_rel_capacity_diff": float(min_rel_cap_diff),
    }


def generate_track_a_pilot_instance(
    instance_id: str,
    gamma: float = 1.15,
    lambda_F: float = 1.0,
    xi: float = 0.03,
    seed: int = PILOT_BASE_SEED,
    n_fac: int = 24,
    n_cust: int = 48,
    n_scen: int = 32,
    n_regions: int = 6,
    cell_id: Optional[str] = None,
) -> TrackAPilotInstance:
    """Generate a standalone 24/48/32 Track A instance per GPT-6 Pro §2.2."""
    if n_fac % (2 * n_regions) != 0:
        raise ValueError(f"n_fac={n_fac} must be divisible by 2*n_regions={2 * n_regions}")
    if n_cust % n_regions != 0:
        raise ValueError(f"n_cust={n_cust} must be divisible by n_regions={n_regions}")
    if gamma <= 0.0 or lambda_F <= 0.0 or xi <= 0.0:
        raise ValueError(f"Invalid parameters gamma={gamma}, lambda_F={lambda_F}, xi={xi}")

    net_rng = np.random.default_rng(int(seed))
    scen_rng = np.random.default_rng(int(seed) + 79191)

    pairs_per_region = n_fac // (2 * n_regions)  # 2 pairs per region for 24/6
    cust_per_region = n_cust // n_regions  # 8 customers per region for 48/6
    regional_radius = 0.11

    # 1) Well-separated 6 regional anchors on a 3x2 grid in [0, 1]^2 + seed jitter
    if n_regions == 6:
        base_anchors = np.array(
            [
                [0.20, 0.26],
                [0.50, 0.24],
                [0.80, 0.26],
                [0.20, 0.74],
                [0.50, 0.76],
                [0.80, 0.74],
            ],
            dtype=np.float64,
        )
        region_centers = np.clip(
            base_anchors + net_rng.uniform(-0.04, 0.04, size=(n_regions, 2)),
            0.12,
            0.88,
        )
    else:
        angles = np.linspace(0.0, 2.0 * np.pi, n_regions, endpoint=False)
        base_anchors = np.column_stack([0.5 + 0.30 * np.cos(angles), 0.5 + 0.30 * np.sin(angles)])
        region_centers = np.clip(
            base_anchors + net_rng.uniform(-0.04, 0.04, size=(n_regions, 2)),
            0.12,
            0.88,
        )

    # 2) Regional customer coordinates & nominal demand
    customer_region = np.repeat(np.arange(n_regions, dtype=np.int32), cust_per_region)
    customer_coords = np.empty((n_cust, 2), dtype=np.float64)
    for r in range(n_regions):
        sl = slice(r * cust_per_region, (r + 1) * cust_per_region)
        customer_coords[sl, :] = np.clip(
            region_centers[r] + net_rng.normal(0.0, regional_radius, size=(cust_per_region, 2)),
            0.02,
            0.98,
        )
    base_demand = net_rng.uniform(8.0, 22.0, size=n_cust)

    # 3) Near-substitute facility pairs (2 pairs per region -> 4 facilities per region)
    facility_coords = np.empty((n_fac, 2), dtype=np.float64)
    facility_region = np.empty(n_fac, dtype=np.int32)
    facility_pair_id = np.empty(n_fac, dtype=np.int32)
    raw_cap_weights = np.empty(n_fac, dtype=np.float64)
    fixed_noise = np.empty(n_fac, dtype=np.float64)
    expansion_cost = np.empty(n_fac, dtype=np.float64)
    congestion_mult = np.empty((n_fac, n_cust), dtype=np.float64)

    for r in range(n_regions):
        reg_angle_0 = float(net_rng.uniform(0.0, 2.0 * np.pi))
        for p in range(pairs_per_region):
            pair_id = r * pairs_per_region + p
            i_a = 2 * pair_id
            i_b = i_a + 1
            facility_region[i_a] = r
            facility_region[i_b] = r
            facility_pair_id[i_a] = pair_id
            facility_pair_id[i_b] = pair_id

            # Shared regional pair prototype location
            p_angle = reg_angle_0 + (2.0 * np.pi * float(p) / float(pairs_per_region))
            proto_offset = 0.52 * regional_radius * np.array(
                [np.cos(p_angle), np.sin(p_angle)], dtype=np.float64
            ) + net_rng.normal(0.0, 0.12 * regional_radius, size=2)
            loc_proto = np.clip(region_centers[r] + proto_offset, 0.05, 0.95)

            # Non-identical spatial perturbations scaled by regional_radius * xi on opposite sides
            # of loc_proto so neither facility dominates shipping distances across all customers
            split_theta = float(net_rng.uniform(0.0, 2.0 * np.pi))
            u_dir = np.array([np.cos(split_theta), np.sin(split_theta)], dtype=np.float64)
            u_orth = np.array([-np.sin(split_theta), np.cos(split_theta)], dtype=np.float64)
            step_a = xi * regional_radius * float(net_rng.uniform(0.75, 1.25))
            step_b = xi * regional_radius * float(net_rng.uniform(0.75, 1.25))
            orth_b = 0.35 * xi * regional_radius * float(net_rng.uniform(-1.0, 1.0))

            facility_coords[i_a] = np.clip(loc_proto + step_a * u_dir, 0.01, 0.99)
            facility_coords[i_b] = np.clip(loc_proto - step_b * u_dir + orth_b * u_orth, 0.01, 0.99)

            # Shared pair capacity & cost prototypes (p=0 larger hub prototype, p=1 agile site prototype)
            tier_proto = (
                float(net_rng.uniform(0.45, 0.95))
                if (p % 2 == 0)
                else float(net_rng.uniform(0.08, 0.58))
            )
            w_cap_proto = 0.65 + 0.85 * tier_proto
            f_noise_proto = float(net_rng.uniform(0.92, 1.10))
            c_exp_proto = float(net_rng.uniform(2.6, 4.1)) * (1.12 - 0.25 * tier_proto)
            cong_proto = net_rng.uniform(0.92, 1.12, size=n_cust)

            # Relative perturbations of magnitude xi with opposite trade-off signs across
            # capacity vs unit fixed/expansion costs so neither facility is trivially dominated
            sign_flip = 1.0 if float(net_rng.uniform()) < 0.5 else -1.0
            rel_cap_a = sign_flip * xi * float(net_rng.uniform(0.45, 1.00))
            rel_cap_b = -sign_flip * xi * float(net_rng.uniform(0.45, 1.00))
            raw_cap_weights[i_a] = w_cap_proto * (1.0 + rel_cap_a)
            raw_cap_weights[i_b] = w_cap_proto * (1.0 + rel_cap_b)

            # Member with larger capacity gets slightly higher fixed-cost factor OR higher expansion cost
            rel_fn_a = sign_flip * xi * float(net_rng.uniform(0.35, 0.95))
            rel_fn_b = -sign_flip * xi * float(net_rng.uniform(0.35, 0.95))
            fixed_noise[i_a] = f_noise_proto * (1.0 + rel_fn_a)
            fixed_noise[i_b] = f_noise_proto * (1.0 + rel_fn_b)

            rel_exp_a = sign_flip * xi * float(net_rng.uniform(0.35, 0.95))
            rel_exp_b = -sign_flip * xi * float(net_rng.uniform(0.35, 0.95))
            expansion_cost[i_a] = c_exp_proto * (1.0 + rel_exp_a)
            expansion_cost[i_b] = c_exp_proto * (1.0 + rel_exp_b)

            cong_pert_a = 1.0 + net_rng.uniform(-0.75 * xi, 0.75 * xi, size=n_cust)
            cong_pert_b = 1.0 + net_rng.uniform(-0.75 * xi, 0.75 * xi, size=n_cust)
            congestion_mult[i_a, :] = np.clip(cong_proto * cong_pert_a, 0.88, 1.18)
            congestion_mult[i_b, :] = np.clip(cong_proto * cong_pert_b, 0.88, 1.18)

    dist_mat = np.linalg.norm(
        facility_coords[:, None, :] - customer_coords[None, :, :], axis=-1
    )
    ship_cost = 12.0 + 42.0 * dist_mat * congestion_mult

    # 4) Correlated finite-support scenario demands (macro + 6-region shock + idiosyncratic noise)
    macro_shock = scen_rng.lognormal(mean=0.0, sigma=0.14, size=(n_scen, 1))
    region_shocks = scen_rng.lognormal(mean=0.0, sigma=0.16, size=(n_scen, n_regions))
    idio_noise = scen_rng.lognormal(mean=0.0, sigma=0.10, size=(n_scen, n_cust))

    demands = np.empty((n_scen, n_cust), dtype=np.float64)
    for s in range(n_scen):
        reg_mult = region_shocks[s, customer_region]
        demands[s, :] = np.maximum(
            1.0, base_demand * macro_shock[s, 0] * reg_mult * idio_noise[s, :]
        )
    scenario_probs = np.full(n_scen, 1.0 / float(n_scen), dtype=np.float64)

    # 5) EXACT finite-scenario normalization of base_capacity AFTER generating demands:
    #    gamma = sum_i K_i / (sum_s p_s sum_j d_{js})
    expected_total_demand = float(scenario_probs @ np.sum(demands, axis=1))
    target_total_cap = float(gamma) * expected_total_demand
    base_capacity = raw_cap_weights * (target_total_cap / float(np.sum(raw_cap_weights)))
    gamma_realized = float(np.sum(base_capacity)) / expected_total_demand
    if abs(gamma_realized - float(gamma)) >= 1e-9:
        raise AssertionError(
            f"Realized gamma={gamma_realized:.15f} differs from target={gamma:.15f}"
        )

    # 6) Max expansion e_bar_i = 0.20 K_i and fixed cost lambda_F * (95.0 + 1.85 * K_i * noise_i)
    max_expansion = 0.20 * base_capacity
    fixed_cost = float(lambda_F) * (95.0 + 1.85 * base_capacity * fixed_noise)
    penalty_unmet = 160.0

    resolved_cell = cell_id if cell_id is not None else format_cell_id(gamma, lambda_F, xi)
    inst = TrackAPilotInstance(
        instance_id=instance_id,
        cell_id=resolved_cell,
        n_fac=n_fac,
        n_cust=n_cust,
        n_scen=n_scen,
        n_regions=n_regions,
        gamma_target=float(gamma),
        gamma_realized=float(gamma_realized),
        lambda_F=float(lambda_F),
        xi=float(xi),
        seed=int(seed),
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
        facility_region=facility_region,
        facility_pair_id=facility_pair_id,
        customer_region=customer_region,
        metadata={
            "regional_radius": regional_radius,
            "expected_total_demand": expected_total_demand,
            "gamma_abs_error": abs(gamma_realized - float(gamma)),
        },
    )

    pair_audit = verify_pairwise_non_dominance(inst)
    if not (pair_audit["non_duplicate_ok"] and pair_audit["non_dominated_ok"]):
        raise AssertionError(f"Pairwise non-dominance check failed for {instance_id}: {pair_audit}")

    return inst


def check_first_stage_residuals(
    instance: TrackAPilotInstance, x_first_stage: np.ndarray
) -> Tuple[float, float]:
    """Return (feasibility_residual, integrality_residual) for first-stage x = (y, u)."""
    arr = np.asarray(x_first_stage, dtype=np.float64).ravel()
    m = instance.n_fac
    if arr.size != 2 * m or not np.all(np.isfinite(arr)):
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


def build_extensive_form_milp(
    instance: TrackAPilotInstance,
    time_limit: float = 60.0,
    mip_rel_gap: float = 1e-4,
    random_seed: int = 0,
    log_path: Optional[str] = None,
) -> Tuple[highspy.Highs, np.ndarray, Dict[str, int]]:
    """Construct standalone extensive-form 2SP CFLP MILP in HiGHS (`threads = 1`).

    For `(I, J, S) = (24, 48, 32)`:
      - Columns = `2 * 24 + 32 * (24 * 48 + 48) = 38,448`
      - Rows    = `24 + 32 * 24 + 32 * 48 = 2,328`
    """
    n_fac = instance.n_fac
    n_cust = instance.n_cust
    n_scen = instance.n_scen
    d_first = 2 * n_fac
    n_scen_block = n_fac * n_cust + n_cust
    n_cols = d_first + n_scen * n_scen_block
    inf = highspy.kHighsInf

    h = highspy.Highs()
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", int(random_seed) % 2147483647)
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

    # 1) First-stage coupling rows (n_fac): -max_expansion_i * y_i + u_i <= 0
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

    total_rows = row_offset_dem + n_dem_rows
    csr = sparse.csr_matrix(
        (
            np.concatenate([v_coup] + cap_v_list + dem_v_list),
            (
                np.concatenate([r_coup] + cap_r_list + dem_r_list),
                np.concatenate([c_coup] + cap_c_list + dem_c_list),
            ),
        ),
        shape=(total_rows, n_cols),
    )
    h.addRows(
        total_rows,
        np.concatenate([lb_coup, lb_cap, lb_dem]),
        np.concatenate([ub_coup, ub_cap, ub_dem]),
        int(csr.nnz),
        csr.indptr.astype(np.int32),
        csr.indices.astype(np.int32),
        csr.data,
    )

    dims = {
        "n_cols": int(h.getNumCol()),
        "n_rows": int(h.getNumRow()),
        "nnz": int(h.getNumNz()),
        "n_binary": int(n_fac),
        "n_first_stage_cont": int(n_fac),
    }
    return h, col_cost, dims
