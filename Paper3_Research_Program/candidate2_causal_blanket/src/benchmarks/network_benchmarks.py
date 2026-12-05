"""High-Dimensional Constrained Network Simulation Benchmarks for Candidate 2 (`Safe-CB-FNSCBO`).

Implements two realistic constrained network domains (`SupplyNet60D`, `TrafficGrid64D`), each
with three regimes (`R1_ExactGraph`, `R2_HiddenSpillover`, `R3_ScrambledGraph`):
  - Objective: MAXIMIZE `f_obj` subject to `all(g_exp <= 0)` and `all(g_cheap <= 0)`.
  - Zero-cost intermediate subsystem states `y_nodes` (dimensionless O(1) stress/delay indices).
  - Exact composite map `Phi(x, y_nodes) -> (f_obj, g_exp)` matching simulator outputs to `< 1e-12`
    in both scalar and vectorized batch modes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats.qmc import Sobol

ALL_DOMAINS: Tuple[str, ...] = ("SupplyNet60D", "TrafficGrid64D")
ALL_REGIMES: Tuple[str, ...] = ("R1_ExactGraph", "R2_HiddenSpillover", "R3_ScrambledGraph")
C2_CELLS: Tuple[Tuple[str, str], ...] = tuple(
    (dom, reg) for dom in ALL_DOMAINS for reg in ALL_REGIMES
)


def _softplus_scaled(z: np.ndarray, beta: float = 4.0) -> np.ndarray:
    """Overflow-safe smooth hinge `log(1 + exp(beta * z)) / beta`."""
    with np.errstate(over="ignore", under="ignore"):
        return np.logaddexp(0.0, beta * z) / beta


def _smooth_max(Z: np.ndarray, tau: float = 0.12, axis: int = 1) -> np.ndarray:
    """Overflow-safe smooth maximum `tau * log(mean(exp(Z / tau)))`."""
    scaled = Z / tau
    m = np.max(scaled, axis=axis, keepdims=True)
    with np.errstate(over="ignore", under="ignore"):
        lse = m[:, 0] + np.log(np.mean(np.exp(scaled - m), axis=axis))
    return tau * lse


def _top_k_mean(Z: np.ndarray, k: int) -> np.ndarray:
    """Exact Rockafellar-Uryasev discrete CVaR (mean of top-k largest entries per row)."""
    part = np.partition(Z, Z.shape[1] - k, axis=1)
    return np.mean(part[:, -k:], axis=1)


def sobol_unit_points(dim: int, n: int, seed: int) -> np.ndarray:
    """Warning-free scrambled Sobol sample of exact size `n` in `[0, 1]^dim`."""
    if n <= 0:
        return np.empty((0, dim), dtype=np.float64)
    m = max(1, int(math.ceil(math.log2(max(n, 2)))))
    pts = Sobol(d=int(dim), scramble=True, seed=int(seed) & 0x7FFFFFFF).random_base2(m)
    return pts[:n].copy()


@dataclass(frozen=True)
class CausalBlanketGraphSpec:
    """Declared DAG and causal-blanket specification for one `(domain, regime)`."""

    domain: str
    regime: str
    dim: int
    n_nodes: int
    topo_order: Tuple[int, ...]
    topo_pos: Tuple[int, ...]
    local_x_idx: Tuple[Tuple[int, ...], ...]
    local_parent_nodes: Tuple[Tuple[int, ...], ...]
    expanded_x_idx: Tuple[Tuple[int, ...], ...]
    expanded_parent_nodes: Tuple[Tuple[int, ...], ...]
    spillover_nodes: Tuple[int, ...]
    expanded_spillover_nodes: Tuple[int, ...]
    ambient_spillover_nodes: Tuple[int, ...]
    clean_nodes: Tuple[int, ...]

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "regime": self.regime,
            "dim": self.dim,
            "n_nodes": self.n_nodes,
            "topo_order": list(self.topo_order),
            "topo_pos": list(self.topo_pos),
            "local_x_idx": [list(t) for t in self.local_x_idx],
            "local_parent_nodes": [list(t) for t in self.local_parent_nodes],
            "expanded_x_idx": [list(t) for t in self.expanded_x_idx],
            "expanded_parent_nodes": [list(t) for t in self.expanded_parent_nodes],
            "spillover_nodes": list(self.spillover_nodes),
            "expanded_spillover_nodes": list(self.expanded_spillover_nodes),
            "ambient_spillover_nodes": list(self.ambient_spillover_nodes),
            "clean_nodes": list(self.clean_nodes),
        }


def _build_graph_spec_from_declared(
    domain: str,
    regime: str,
    dim: int,
    n_nodes: int,
    topo_order: Sequence[int],
    local_x_idx: Sequence[Sequence[int]],
    local_parent_nodes: Sequence[Sequence[int]],
    *,
    expanded_spillover_nodes: Sequence[int] = (),
    ambient_spillover_nodes: Sequence[int] = (),
) -> CausalBlanketGraphSpec:
    """Construct validated `CausalBlanketGraphSpec` with strictly acyclic 2-hop expanded blankets."""
    topo = tuple(int(v) for v in topo_order)
    if len(topo) != n_nodes or set(topo) != set(range(n_nodes)):
        raise ValueError(f"Invalid topo_order={topo}")
    pos = [0] * n_nodes
    for idx, v in enumerate(topo):
        pos[v] = idx
    topo_pos = tuple(pos)

    loc_x = tuple(tuple(sorted(int(i) for i in local_x_idx[v])) for v in range(n_nodes))
    loc_pa = tuple(
        tuple(sorted((int(u) for u in local_parent_nodes[v]), key=lambda u: topo_pos[u]))
        for v in range(n_nodes)
    )
    for v in range(n_nodes):
        for u in loc_pa[v]:
            if topo_pos[u] >= topo_pos[v]:
                raise ValueError(f"Cycle/illegality in local_parent_nodes for node {v}: parent {u}")

    exp_x_list: List[Tuple[int, ...]] = []
    exp_pa_list: List[Tuple[int, ...]] = []
    for v in range(n_nodes):
        pv = topo_pos[v]
        pa_set = set(loc_pa[v])
        for u in loc_pa[v]:
            pa_set.update(loc_pa[u])
        for p_prev in range(max(0, pv - 2), pv):
            pa_set.add(topo[p_prev])
        pa_sorted = tuple(sorted(pa_set, key=lambda u: topo_pos[u]))
        for u in pa_sorted:
            if topo_pos[u] >= pv:
                raise ValueError(f"Expanded parent {u} violates topological order at node {v}")

        x_set = set(loc_x[v])
        for u in loc_pa[v]:
            x_set.update(loc_x[u])
        if pv >= 1:
            x_set.update(loc_x[topo[pv - 1]])
        exp_x_list.append(tuple(sorted(x_set)))
        exp_pa_list.append(pa_sorted)

    exp_sp = tuple(int(v) for v in expanded_spillover_nodes)
    amb_sp = tuple(int(v) for v in ambient_spillover_nodes)
    sp_all = tuple(sorted(set(exp_sp) | set(amb_sp)))
    clean = tuple(v for v in range(n_nodes) if v not in set(sp_all))
    return CausalBlanketGraphSpec(
        domain=domain,
        regime=regime,
        dim=dim,
        n_nodes=n_nodes,
        topo_order=topo,
        topo_pos=topo_pos,
        local_x_idx=loc_x,
        local_parent_nodes=loc_pa,
        expanded_x_idx=tuple(exp_x_list),
        expanded_parent_nodes=tuple(exp_pa_list),
        spillover_nodes=sp_all,
        expanded_spillover_nodes=exp_sp,
        ambient_spillover_nodes=amb_sp,
        clean_nodes=clean,
    )


class NetworkSimulationBenchmark:
    """Base interface for high-dimensional constrained network simulation benchmarks."""

    domain: str
    regime: str
    dim: int
    n_nodes: int
    n_exp_con: int = 3
    n_cheap_con: int = 1
    f_ref_low: float
    f_ref_high: float
    graph_spec: CausalBlanketGraphSpec

    def eval_cheap_batch(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def simulate_nodes_batch(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def eval_phi_batch(self, X: np.ndarray, Y_nodes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def eval_cheap(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            return self.eval_cheap_batch(arr[None, :])[0]
        return self.eval_cheap_batch(arr)

    def Phi(self, X: np.ndarray, Y_nodes: np.ndarray) -> Tuple[Any, np.ndarray]:
        x_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(Y_nodes, dtype=np.float64)
        if x_arr.ndim == 1 and y_arr.ndim == 1:
            f_b, g_b = self.eval_phi_batch(x_arr[None, :], y_arr[None, :])
            return float(f_b[0]), g_b[0]
        if x_arr.ndim == 2 and y_arr.ndim == 2:
            return self.eval_phi_batch(x_arr, y_arr)
        raise ValueError(f"Shape mismatch in Phi: X={x_arr.shape}, Y_nodes={y_arr.shape}")

    def evaluate_batch(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X_arr = np.clip(np.atleast_2d(np.asarray(X, dtype=np.float64)), 0.0, 1.0)
        if X_arr.shape[1] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {X_arr.shape}")
        Y_nodes = self.simulate_nodes_batch(X_arr)
        f_obj, g_exp = self.eval_phi_batch(X_arr, Y_nodes)
        g_cheap = self.eval_cheap_batch(X_arr)
        return f_obj, g_exp, g_cheap, Y_nodes

    def evaluate(self, X: np.ndarray) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            f_b, ge_b, gc_b, y_b = self.evaluate_batch(arr[None, :])
            return float(f_b[0]), ge_b[0], gc_b[0], y_b[0]
        return self.evaluate_batch(arr)

    def normalize_utility(self, f_val: float) -> float:
        denom = float(self.f_ref_high) - float(self.f_ref_low)
        return float(np.clip((float(f_val) - float(self.f_ref_low)) / denom, 0.0, 1.0))


def sobol_cheap_feasible_points(
    benchmark: NetworkSimulationBenchmark,
    n_points: int,
    seed: int = 20261205,
) -> np.ndarray:
    """ deterministically draw `n_points` scrambled Sobol points satisfying `g_cheap(x) <= 0`."""
    if n_points <= 0:
        return np.empty((0, benchmark.dim), dtype=np.float64)
    collected: List[np.ndarray] = []
    total = 0
    batch_m = max(8, int(math.ceil(math.log2(max(n_points * 3, 256)))))
    attempt = 0
    while total < n_points and attempt < 16:
        pts = Sobol(
            d=benchmark.dim,
            scramble=True,
            seed=(int(seed) * 131 + attempt * 9973) & 0x7FFFFFFF,
        ).random_base2(batch_m)
        gc = benchmark.eval_cheap_batch(pts)[:, 0]
        ok = pts[gc <= 0.0]
        if len(ok) > 0:
            collected.append(ok)
            total += len(ok)
        attempt += 1
    if total < n_points:
        raise RuntimeError(f"Could not collect {n_points} cheap-feasible Sobol points (got {total})")
    return np.vstack(collected)[:n_points].copy()


class SupplyNet60D(NetworkSimulationBenchmark):
    """3-Tier 60D Constrained Supply Network (`M = 10` nodes, 6 local variables per node)."""

    domain = "SupplyNet60D"
    dim = 60
    n_nodes = 10

    _TRUE_PARENTS: Tuple[Tuple[int, ...], ...] = (
        (), (), (), (),
        (0, 1), (1, 2), (2, 3),
        (4, 5), (4, 6), (5, 6),
    )
    # Scrambled R3 derangement: reverse-echelon topological order + shifted disjoint variable blocks
    _R3_TOPO: Tuple[int, ...] = (9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
    _R3_BLOCK_FOR_NODE: Tuple[int, ...] = (7, 8, 9, 4, 0, 3, 1, 2, 5, 6)
    _R3_PARENTS: Tuple[Tuple[int, ...], ...] = (
        (6, 5), (7, 4), (8, 5), (9, 7),
        (9, 8), (9, 7), (8, 7),
        (), (), (),
    )

    _ANCHORS: Dict[str, Tuple[float, float]] = {
        "R1_ExactGraph": (0.42, 1.26),
        "R2_HiddenSpillover": (0.38, 1.22),
        "R3_ScrambledGraph": (0.42, 1.26),
    }

    def __init__(self, regime: str = "R1_ExactGraph") -> None:
        if regime not in ALL_REGIMES:
            raise ValueError(f"Unknown regime={regime!r}")
        self.regime = regime
        self.f_ref_low, self.f_ref_high = self._ANCHORS[regime]
        true_blocks = tuple(tuple(range(6 * v, 6 * (v + 1))) for v in range(10))
        if regime == "R1_ExactGraph":
            self.graph_spec = _build_graph_spec_from_declared(
                self.domain, regime, self.dim, self.n_nodes, range(10), true_blocks, self._TRUE_PARENTS
            )
        elif regime == "R2_HiddenSpillover":
            self.graph_spec = _build_graph_spec_from_declared(
                self.domain,
                regime,
                self.dim,
                self.n_nodes,
                range(10),
                true_blocks,
                self._TRUE_PARENTS,
                expanded_spillover_nodes=(6, 7, 8),
                ambient_spillover_nodes=(9,),
            )
        else:
            scr_blocks = tuple(true_blocks[self._R3_BLOCK_FOR_NODE[v]] for v in range(10))
            self.graph_spec = _build_graph_spec_from_declared(
                self.domain, regime, self.dim, self.n_nodes, self._R3_TOPO, scr_blocks, self._R3_PARENTS
            )

    def eval_cheap_batch(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        U = X_arr.reshape(len(X_arr), 10, 6)
        wc_node = (
            0.34 * U[:, :, 0]
            + 0.30 * U[:, :, 1]
            + 0.22 * U[:, :, 2]
            + 0.14 * U[:, :, 4]
            + 0.12 * U[:, :, 0] * U[:, :, 1]
        )
        # Mean per-node working-capital load ~0.53 on U(0,1); cap at 5.55 (~64% uniform pass rate)
        g_c = (np.sum(wc_node, axis=1) - 5.55) * 0.5
        return g_c[:, None]

    def simulate_nodes_batch(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        N = len(X_arr)
        U = X_arr.reshape(N, 10, 6)
        Y = np.empty((N, 10), dtype=np.float64)

        plant_targets = ((0.62, 0.58), (0.54, 0.66), (0.68, 0.52), (0.48, 0.64))
        dem_plant = (0.72, 0.76, 0.74, 0.70)
        for v in range(4):
            u = U[:, v, :]
            t3, t4 = plant_targets[v]
            eff_cap = 0.50 * u[:, 0] + 0.58 * u[:, 1] + 0.32 * u[:, 2] + 0.28 * u[:, 0] * u[:, 4]
            coord_pen = (
                0.85 * (u[:, 1] - 0.72 * u[:, 0] - 0.14) ** 2
                + 0.65 * (u[:, 3] - t3) ** 2
                + 0.60 * (u[:, 5] - 0.62 * u[:, 2] - 0.18) ** 2
                + 0.55 * (u[:, 4] - t4) ** 2
            )
            shortage = _softplus_scaled(dem_plant[v] - eff_cap, beta=5.0)
            Y[:, v] = 0.35 + 1.15 * shortage + 0.75 * coord_pen - 0.28 * eff_cap

        dc_specs = ((4, 0, 1, 0.54, 0.46, 0.56), (5, 1, 2, 0.48, 0.52, 0.62), (6, 2, 3, 0.52, 0.48, 0.58))
        for v, p1, p2, w1, w2, target_pool in dc_specs:
            u = U[:, v, :]
            y_in = w1 * Y[:, p1] + w2 * Y[:, p2] + 0.32 * (Y[:, p1] - Y[:, p2]) ** 2
            buf = 0.46 * u[:, 0] + 0.44 * u[:, 1] + 0.38 * u[:, 2] + 0.26 * u[:, 4] * u[:, 5]
            surge = _softplus_scaled(y_in + 0.18 - buf, beta=4.5)
            mismatch = (
                0.75 * (u[:, 3] - target_pool) ** 2
                + 0.70 * (u[:, 5] - np.clip(0.25 + 0.55 * y_in, 0.1, 0.9)) ** 2
                + 0.50 * (u[:, 1] - 0.75 * u[:, 0] - 0.12) ** 2
            )
            yv = 0.22 + 0.92 * surge + 0.55 * surge ** 2 + 0.62 * mismatch + 0.22 * y_in - 0.18 * buf
            if self.regime == "R2_HiddenSpillover" and v == 6:
                # Lateral transshipment cannibalization from DC 5 + Plant 2 batching shock
                u5 = U[:, 5, :]
                u2 = U[:, 2, :]
                sp6 = (
                    0.46 * _softplus_scaled(Y[:, 5] - 0.55 * u[:, 2] - 0.25, beta=4.5)
                    + 0.38 * (u5[:, 3] - u[:, 3]) ** 2
                    + 0.28 * np.sin(2.4 * u2[:, 1] - 1.6 * u5[:, 0])
                    - 0.14
                )
                yv = yv + sp6
            Y[:, v] = yv

        ret_specs = ((7, 4, 5, 0.55, 0.45, 0.60), (8, 4, 6, 0.46, 0.54, 0.52), (9, 5, 6, 0.50, 0.50, 0.58))
        for v, p1, p2, w1, w2, target_split in ret_specs:
            u = U[:, v, :]
            y_dc = w1 * Y[:, p1] + w2 * Y[:, p2] + 0.36 * _softplus_scaled(np.abs(Y[:, p1] - Y[:, p2]) - 0.12, beta=5.0)
            local_shield = 0.48 * u[:, 0] + 0.42 * u[:, 1] + 0.40 * u[:, 2] + 0.30 * u[:, 3] * u[:, 4]
            stockout = _softplus_scaled(y_dc + 0.24 - local_shield, beta=4.5)
            ops_pen = (
                0.72 * (u[:, 3] - target_split) ** 2
                + 0.68 * (u[:, 5] - np.clip(0.20 + 0.60 * y_dc, 0.1, 0.95)) ** 2
                + 0.48 * (u[:, 2] - 0.68 * u[:, 4] - 0.10) ** 2
            )
            yv = 0.18 + 0.95 * stockout + 0.58 * stockout ** 2 + 0.60 * ops_pen + 0.24 * y_dc - 0.16 * local_shield
            if self.regime == "R2_HiddenSpillover":
                if v == 7:
                    # 2-hop grandparent Plant 1 + parent DC 4/5 direct allocation spillover (in Expanded Blanket 7)
                    yv = (
                        yv
                        + 0.44 * _softplus_scaled(Y[:, 1] - 0.60 * U[:, 4, 0] - 0.20, beta=4.5)
                        + 0.38 * (U[:, 4, 3] - U[:, 5, 3]) ** 2
                        - 0.13
                    )
                elif v == 8:
                    # Lateral retail substitution from Retail 7 + DC 6 surge interaction (in Expanded Blanket 8)
                    yv = (
                        yv
                        + 0.48 * _softplus_scaled(Y[:, 7] - 0.55 * u[:, 0] - 0.22, beta=4.5)
                        + 0.36 * (U[:, 7, 1] - U[:, 6, 2]) ** 2
                        - 0.14
                    )
                elif v == 9:
                    # Long-range cross-network raw-material shock from Plant 0 (OUTSIDE Expanded Blanket 9!)
                    u0 = U[:, 0, :]
                    shock9 = (
                        0.62 * (u0[:, 0] - 0.72) ** 2
                        + 0.52 * _softplus_scaled(0.68 - 0.65 * u0[:, 1] - 0.45 * u0[:, 4], beta=5.0)
                        - 0.15
                    )
                    yv = yv + shock9
            Y[:, v] = yv
        return Y

    def eval_phi_batch(self, X: np.ndarray, Y_nodes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Y_arr = np.atleast_2d(np.asarray(Y_nodes, dtype=np.float64))
        U = X_arr.reshape(len(X_arr), 10, 6)

        node_w = np.array([0.06, 0.06, 0.06, 0.06, 0.10, 0.10, 0.10, 0.16, 0.15, 0.15], dtype=np.float64)
        weighted_stress = Y_arr @ node_w
        retail_bonus = np.mean(np.tanh(0.85 - Y_arr[:, 7:10]), axis=1)
        op_cost = np.mean(
            0.26 * U[:, :, 0] ** 2
            + 0.24 * U[:, :, 1] ** 2
            + 0.30 * U[:, :, 2] ** 2
            + 0.14 * U[:, :, 4] ** 2,
            axis=1,
        )
        f_obj = 1.45 - 1.55 * weighted_stress + 0.55 * retail_bonus - 0.85 * op_cost

        # g_exp[0]: Regional 80%-CVaR backlog cap (top-2 of 10 scaled regional backlogs)
        cvar_scales = np.array([0.82, 0.82, 0.82, 0.82, 0.94, 0.94, 0.94, 1.06, 1.06, 1.06], dtype=np.float64)
        g0 = _top_k_mean(Y_arr * cvar_scales[None, :], k=2) - 0.86

        # g_exp[1]: Downstream retail service shortfall squared-hinge cap
        ret_excess = np.maximum(Y_arr[:, 7:10] - 0.52, 0.0)
        g1 = np.sum(ret_excess ** 2, axis=1) * 2.2 - 0.19

        # g_exp[2]: Upstream-downstream DC-to-retail bottleneck cascade smooth-max cap
        edges = np.column_stack([
            0.46 * Y_arr[:, 4] + 0.64 * Y_arr[:, 7] + 0.14 * U[:, 7, 2] ** 2,
            0.46 * Y_arr[:, 5] + 0.64 * Y_arr[:, 7] + 0.14 * U[:, 5, 2] ** 2,
            0.46 * Y_arr[:, 4] + 0.64 * Y_arr[:, 8] + 0.14 * U[:, 8, 2] ** 2,
            0.46 * Y_arr[:, 6] + 0.64 * Y_arr[:, 8] + 0.14 * U[:, 6, 2] ** 2,
            0.46 * Y_arr[:, 5] + 0.64 * Y_arr[:, 9] + 0.14 * U[:, 9, 2] ** 2,
            0.46 * Y_arr[:, 6] + 0.64 * Y_arr[:, 9] + 0.14 * U[:, 9, 0] ** 2,
        ])
        g2 = _smooth_max(edges, tau=0.10) - 0.94
        return f_obj, np.column_stack([g0, g1, g2])


class TrafficGrid64D(NetworkSimulationBenchmark):
    """Directed 3-Tier 64D Urban Arterial Traffic Network (`M = 8` corridors, 8 local variables each)."""

    domain = "TrafficGrid64D"
    dim = 64
    n_nodes = 8

    _TRUE_PARENTS: Tuple[Tuple[int, ...], ...] = (
        (), (), (),
        (0, 1), (1, 2), (1, 2),
        (3, 4), (4, 5),
    )
    _R3_TOPO: Tuple[int, ...] = (7, 6, 5, 4, 3, 2, 1, 0)
    _R3_BLOCK_FOR_NODE: Tuple[int, ...] = (5, 6, 7, 1, 0, 2, 4, 3)
    _R3_PARENTS: Tuple[Tuple[int, ...], ...] = (
        (5, 4), (6, 3), (7, 4),
        (7, 6), (7, 5), (7, 6),
        (), (),
    )

    _ANCHORS: Dict[str, Tuple[float, float]] = {
        "R1_ExactGraph": (0.50, 1.32),
        "R2_HiddenSpillover": (0.46, 1.28),
        "R3_ScrambledGraph": (0.50, 1.32),
    }

    def __init__(self, regime: str = "R1_ExactGraph") -> None:
        if regime not in ALL_REGIMES:
            raise ValueError(f"Unknown regime={regime!r}")
        self.regime = regime
        self.f_ref_low, self.f_ref_high = self._ANCHORS[regime]
        true_blocks = tuple(tuple(range(8 * v, 8 * (v + 1))) for v in range(8))
        if regime == "R1_ExactGraph":
            self.graph_spec = _build_graph_spec_from_declared(
                self.domain, regime, self.dim, self.n_nodes, range(8), true_blocks, self._TRUE_PARENTS
            )
        elif regime == "R2_HiddenSpillover":
            self.graph_spec = _build_graph_spec_from_declared(
                self.domain,
                regime,
                self.dim,
                self.n_nodes,
                range(8),
                true_blocks,
                self._TRUE_PARENTS,
                expanded_spillover_nodes=(5, 6),
                ambient_spillover_nodes=(7,),
            )
        else:
            scr_blocks = tuple(true_blocks[self._R3_BLOCK_FOR_NODE[v]] for v in range(8))
            self.graph_spec = _build_graph_spec_from_declared(
                self.domain, regime, self.dim, self.n_nodes, self._R3_TOPO, scr_blocks, self._R3_PARENTS
            )

    def eval_cheap_batch(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        U = X_arr.reshape(len(X_arr), 8, 8)
        green_budget = (
            0.30 * U[:, :, 0]
            + 0.30 * U[:, :, 1]
            + 0.20 * U[:, :, 5]
            + 0.20 * U[:, :, 6]
            + 0.12 * U[:, :, 0] * U[:, :, 1]
        )
        # Mean per-corridor green-allocation load ~0.53 on U(0,1); cap at 4.46 (~63% uniform pass rate)
        g_c = (np.sum(green_budget, axis=1) - 4.46) * 0.5
        return g_c[:, None]

    def simulate_nodes_batch(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        N = len(X_arr)
        U = X_arr.reshape(N, 8, 8)
        Y = np.empty((N, 8), dtype=np.float64)

        entry_offsets = ((0.56, 0.62, 0.54), (0.64, 0.58, 0.50), (0.52, 0.66, 0.58))
        base_vol = (0.74, 0.78, 0.72)
        for v in range(3):
            u = U[:, v, :]
            off_t, met_t, gat_t = entry_offsets[v]
            dis_cap = 0.44 * u[:, 0] + 0.44 * u[:, 1] + 0.26 * u[:, 6] + 0.24 * u[:, 0] * u[:, 4]
            vc_ratio = np.clip((base_vol[v] + 0.16 * u[:, 4]) / np.maximum(0.32 + dis_cap, 0.25), 0.2, 2.2)
            bpr = 0.22 * (vc_ratio ** 4)
            platoon_pen = (
                0.75 * (u[:, 3] - (off_t + 0.22 * (u[:, 2] - 0.5))) ** 2
                + 0.58 * (u[:, 4] - met_t) ** 2
                + 0.52 * (u[:, 7] - gat_t) ** 2
                + 0.55 * _softplus_scaled(u[:, 0] + u[:, 5] - 1.18, beta=5.0)
            )
            Y[:, v] = 0.24 + bpr + 0.68 * platoon_pen - 0.16 * dis_cap

        col_specs = (
            (3, 0, 1, 0.54, 0.46, 0.58, 0.52),
            (4, 1, 2, 0.50, 0.50, 0.62, 0.56),
            (5, 1, 2, 0.42, 0.58, 0.48, 0.60),
        )
        for v, p1, p2, w1, w2, off_t, fl_t in col_specs:
            u = U[:, v, :]
            platoon_in = w1 * Y[:, p1] + w2 * Y[:, p2] + 0.26 * np.tanh(Y[:, p1] - Y[:, p2]) ** 2
            dis_cap = 0.42 * u[:, 0] + 0.42 * u[:, 1] + 0.32 * u[:, 6] + 0.24 * u[:, 2] * u[:, 7]
            vc = np.clip((0.48 + 0.46 * np.tanh(0.85 * platoon_in)) / np.maximum(0.36 + dis_cap, 0.30), 0.2, 1.65)
            bpr = 0.18 * (vc ** 4)
            spill = _softplus_scaled(platoon_in + 0.14 - dis_cap, beta=4.5)
            spill_sat = spill / (1.0 + 0.35 * spill)
            wave_pen = (
                0.74 * (u[:, 3] - np.clip(off_t + 0.30 * (platoon_in - 0.55), 0.05, 0.95)) ** 2
                + 0.56 * (u[:, 5] - fl_t) ** 2
                + 0.48 * (u[:, 4] - 0.62 * u[:, 7] - 0.15) ** 2
            )
            yv = 0.20 + bpr + 0.85 * spill_sat + 0.60 * wave_pen + 0.20 * platoon_in - 0.15 * dis_cap
            if self.regime == "R2_HiddenSpillover" and v == 5:
                # Parallel-arterial queue spillback from Collector 4 + Entry 2 phase offset (in Expanded Blanket 5)
                yv = (
                    yv
                    + 0.46 * _softplus_scaled(Y[:, 4] - 0.55 * u[:, 6] - 0.22, beta=4.5)
                    + 0.36 * (U[:, 4, 3] - U[:, 2, 3]) ** 2
                    - 0.12
                )
            Y[:, v] = yv

        exit_specs = ((6, 3, 4, 0.52, 0.48, 0.55), (7, 4, 5, 0.48, 0.52, 0.60))
        for v, p1, p2, w1, w2, off_t in exit_specs:
            u = U[:, v, :]
            arr_load = w1 * Y[:, p1] + w2 * Y[:, p2] + 0.30 * _softplus_scaled(np.abs(Y[:, p1] - Y[:, p2]) - 0.10, beta=5.0)
            dis_cap = 0.44 * u[:, 0] + 0.44 * u[:, 1] + 0.34 * u[:, 6] + 0.26 * u[:, 4] * u[:, 7]
            vc = np.clip((0.50 + 0.48 * np.tanh(0.85 * arr_load)) / np.maximum(0.36 + dis_cap, 0.30), 0.2, 1.65)
            bpr = 0.18 * (vc ** 4)
            queue_ov = _softplus_scaled(arr_load + 0.18 - dis_cap, beta=4.5)
            queue_sat = queue_ov / (1.0 + 0.35 * queue_ov)
            coord_pen = (
                0.76 * (u[:, 3] - np.clip(off_t + 0.32 * (arr_load - 0.55), 0.05, 0.95)) ** 2
                + 0.58 * (u[:, 2] - 0.65 * u[:, 0] - 0.12) ** 2
                + 0.50 * (u[:, 5] - 0.48) ** 2
            )
            yv = 0.18 + bpr + 0.90 * queue_sat + 0.58 * coord_pen + 0.22 * arr_load - 0.15 * dis_cap
            if self.regime == "R2_HiddenSpillover":
                if v == 6:
                    # Cross-corridor spillback from Collector 5 + Collector 3 offset (in Expanded Blanket 6)
                    yv = (
                        yv
                        + 0.48 * _softplus_scaled(Y[:, 5] - 0.55 * u[:, 1] - 0.22, beta=4.5)
                        + 0.34 * (U[:, 5, 0] - U[:, 3, 3]) ** 2
                        - 0.12
                    )
                elif v == 7:
                    # Long-range cross-town perimeter routing shock from Entry 0 (OUTSIDE Expanded Blanket 7!)
                    u0 = U[:, 0, :]
                    shock7 = (
                        0.60 * (u0[:, 4] - 0.68) ** 2
                        + 0.50 * _softplus_scaled(0.66 - 0.62 * u0[:, 0] - 0.45 * u0[:, 1], beta=5.0)
                        - 0.14
                    )
                    yv = yv + shock7
            Y[:, v] = yv
        return Y

    def eval_phi_batch(self, X: np.ndarray, Y_nodes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Y_arr = np.atleast_2d(np.asarray(Y_nodes, dtype=np.float64))
        U = X_arr.reshape(len(X_arr), 8, 8)

        cor_w = np.array([0.08, 0.08, 0.08, 0.13, 0.13, 0.13, 0.19, 0.18], dtype=np.float64)
        mean_delay = Y_arr @ cor_w
        exit_prog_bonus = np.mean(np.tanh(0.82 - Y_arr[:, 5:8]), axis=1)
        holdback_cost = np.mean(
            0.24 * U[:, :, 0] ** 2
            + 0.24 * U[:, :, 1] ** 2
            + 0.26 * (1.0 - U[:, :, 4]) ** 2
            + 0.22 * U[:, :, 6] ** 2,
            axis=1,
        )
        f_obj = 1.48 - 1.58 * mean_delay + 0.56 * exit_prog_bonus - 0.82 * holdback_cost

        # g_exp[0]: Arterial gridlock smooth-max cap across all 8 corridors
        g0 = _smooth_max(Y_arr, tau=0.10) - 0.70

        # g_exp[1]: Tail-corridor equity CVaR cap (top-2 of 8 equity-weighted corridor delays)
        eq_w = np.array([0.85, 0.85, 0.85, 0.96, 0.96, 1.02, 1.08, 1.08], dtype=np.float64)
        g1 = _top_k_mean(Y_arr * eq_w[None, :], k=2) - 0.73

        # g_exp[2]: Exit-corridor overflow squared-hinge cap + perimeter metering queue bound
        ex_ov = np.maximum(Y_arr[:, 5:8] - 0.50, 0.0)
        meter_q = np.mean((1.0 - U[:, :3, 4]) ** 2, axis=1)
        g2 = np.sum(ex_ov ** 2, axis=1) * 2.2 + 0.12 * meter_q - 0.15
        return f_obj, np.column_stack([g0, g1, g2])


def build_c2_benchmark(domain: str, regime: str) -> NetworkSimulationBenchmark:
    """Factory returning a configured `NetworkSimulationBenchmark` instance."""
    if domain == "SupplyNet60D":
        return SupplyNet60D(regime=regime)
    if domain == "TrafficGrid64D":
        return TrafficGrid64D(regime=regime)
    raise ValueError(f"Unsupported Candidate 2 domain={domain!r}")


def compute_benchmark_calibration_summary(
    domain: str,
    regime: str,
    n_sobol: int = 2000,
    seed: int = 20261205,
) -> Dict[str, Any]:
    """Compute deterministic 2000-point cheap-feasible Sobol calibration diagnostics."""
    bench = build_c2_benchmark(domain, regime)
    X_sob = sobol_cheap_feasible_points(bench, n_sobol, seed=seed)
    f_obj, g_exp, g_cheap, Y_nodes = bench.evaluate_batch(X_sob)
    f_phi, g_phi = bench.Phi(X_sob, Y_nodes)
    phi_err = float(max(np.max(np.abs(f_obj - f_phi)), np.max(np.abs(g_exp - g_phi))))
    feas_mask = np.all(g_exp <= 0.0, axis=1) & np.all(g_cheap <= 0.0, axis=1)
    feas_frac = float(np.mean(feas_mask))
    f_feas = f_obj[feas_mask] if np.any(feas_mask) else np.empty(0, dtype=np.float64)
    return {
        "domain": domain,
        "regime": regime,
        "n_sobol": int(n_sobol),
        "feasible_fraction": feas_frac,
        "phi_max_abs_err": phi_err,
        "y_nodes_mean": float(np.mean(Y_nodes)),
        "y_nodes_mean_std": float(np.mean(np.std(Y_nodes, axis=0))),
        "g_exp_q15": np.percentile(g_exp, 15, axis=0).round(4).tolist(),
        "g_exp_q50": np.percentile(g_exp, 50, axis=0).round(4).tolist(),
        "f_feas_min": float(np.min(f_feas)) if len(f_feas) > 0 else float("nan"),
        "f_feas_p20": float(np.percentile(f_feas, 20)) if len(f_feas) > 0 else float("nan"),
        "f_feas_median": float(np.median(f_feas)) if len(f_feas) > 0 else float("nan"),
        "f_feas_max_sobol": float(np.max(f_feas)) if len(f_feas) > 0 else float("nan"),
        "f_ref_low": float(bench.f_ref_low),
        "f_ref_high": float(bench.f_ref_high),
    }


if __name__ == "__main__":
    import json

    for dom_k, reg_k in C2_CELLS:
        print(json.dumps(compute_benchmark_calibration_summary(dom_k, reg_k)))
