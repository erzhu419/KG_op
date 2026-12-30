"""Study 2 operating days and common-shock calibration.

Both simulators return *incremental* losses. Add task.premiums once, after
computing policy CVaRs. No carrying charge enters a trigger or a pilot.
"""

from __future__ import annotations

import hashlib
import re
import warnings
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse.csgraph import connected_components, shortest_path


CASE57_SHA256 = "aa3b48f7cbaade2afd69cb3790ef72be981db8494dcef9277bee460f754bdb22"
BRACKETS = {"2A_rare": (.02, .60), "2A_common": (.05, .90)}
BANDS = {"2A_rare": (.015, .035), "2A_common": (.25, .35),
         "2B_supply120_nl": (.015, .035)}
CALIBRATION_DRAWS = {"2A_rare": 2048, "2A_common": 2048, "2B_supply120_nl": 16384}


def _draws(Z, d):
    Z = np.asarray(Z, float)
    if Z.ndim != 2 or Z.shape[1] != d:
        raise ValueError(f"Expected a finite (n, {d}) matrix")
    finite = np.isfinite(Z)
    if not finite.all():
        error = ValueError(f"Expected a finite (n, {d}) matrix")
        error.scenario = int(np.argwhere(~finite)[0, 0])
        raise error
    return Z


def _proxy(rows, k):
    if not 0 <= k <= rows.shape[1]:
        raise ValueError("Proxy rank exceeds dimension")
    return np.linalg.eigh(rows.T @ rows)[1][:, ::-1][:, :k].copy()


@dataclass(frozen=True)
class Grid:
    bus: np.ndarray
    gen: np.ndarray
    branch: np.ndarray
    gencost: np.ndarray
    source_sha256: str
    base_mva: float
    ends: np.ndarray
    Cg: np.ndarray
    PTDF: np.ndarray
    f_shift: np.ndarray
    flow_min_ang: np.ndarray
    flow_max_ang: np.ndarray
    active: np.ndarray
    L_heat: np.ndarray
    zones: np.ndarray
    outage: tuple = ()

    @property
    def rateA(self):
        return self.branch[:, 5]

    @property
    def Pmin(self):
        return self.gen[:, 9]

    @property
    def Pmax(self):
        return self.gen[:, 8]

    @cached_property
    def n2_grid(self):
        return _topology_n2(self)


def _table(text, name, width):
    match = re.search(r"\bmpc\." + name + r"\s*=\s*\[(.*?)\]", text, re.S)
    if match is None:
        raise ValueError(f"Missing MATPOWER {name}")
    rows = [[float(x) for x in re.split(r"[\s,]+", row.strip().strip(","))]
            for row in re.split(r"[;\n]", match[1]) if row.strip()]
    if not rows or min(map(len, rows)) < width:
        raise ValueError(f"Incomplete MATPOWER {name}")
    data = np.array(rows)
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite MATPOWER {name}")
    return data


def _grid(bus, gen, branch, cost, digest, base_mva, outage=()):
    ids = {v: i for i, v in enumerate(bus[:, 0])}
    if len(ids) != len(bus) or any(v <= 0 or not v.is_integer() for v in ids):
        raise ValueError("Bus IDs must be unique positive integers")
    if (bus[:, 1] == 3).sum() != 1:
        raise ValueError("Expected one reference bus")
    try:
        ends = np.array([(ids[a], ids[b]) for a, b in branch[:, :2]], dtype=int)
        sources = np.array([ids[a] for a in gen[:, 0]], dtype=int)
    except KeyError as exc:
        raise ValueError("Unknown generator or circuit bus") from exc
    if not len(gen) or np.any(gen[:, 8] < gen[:, 9]):
        raise ValueError("Invalid generator limits")
    if (not len(branch) or np.any(branch[:, 3] <= 0) or np.any(branch[:, 5] <= 0)
            or np.any(branch[:, 8] < 0) or np.any(ends[:, 0] == ends[:, 1])):
        raise ValueError("Invalid branch, reactance, tap, or thermal rating")
    eye = np.eye(len(bus))
    i, j = ends.T
    adj = np.zeros_like(eye)
    adj[i, j] = adj[j, i] = 1
    if connected_components(adj, directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected DC grid")
    incidence = eye[i] - eye[j]
    tap = np.where(branch[:, 8] == 0, 1., branch[:, 8])
    b = 1 / (branch[:, 3] * tap)
    keep = bus[:, 1] != 3
    Bf = b[:, None] * incidence[:, keep]
    PTDF = np.zeros_like(incidence)
    PTDF[:, keep] = np.linalg.solve(incidence[:, keep].T @ Bf, Bf.T).T
    # makeBdc branch and bus injections in MW, with angles in radians.
    pfinj = -base_mva * b * np.deg2rad(branch[:, 9])
    f_shift = pfinj - PTDF @ (incidence.T @ pfinj)
    # The physical flow includes the phase shift once, with makeBdc's
    # negative sign. ±360 are the unbounded MATPOWER endpoints.
    fmin = base_mva * b * np.deg2rad(branch[:, 11] - branch[:, 9])
    fmax = base_mva * b * np.deg2rad(branch[:, 12] - branch[:, 9])
    fmin[branch[:, 11] == -360] = -np.inf
    fmax[branch[:, 12] == 360] = np.inf

    active = np.flatnonzero(bus[:, 2] > 0)
    if not len(active):
        raise ValueError("No positive demand")
    norm = 1 / np.sqrt(adj.sum(axis=1))
    heat = expm(-2.5 * (eye - adj * np.outer(norm, norm)))[np.ix_(active, active)]
    L = np.linalg.cholesky(heat / np.sqrt(np.outer(heat.diagonal(), heat.diagonal())))
    # Assign generator buses in bus-number terciles, then assign all other
    # buses to their nearest generator by hop count with the same tie order.
    anchors = np.unique(sources)
    anchors = anchors[np.argsort(bus[anchors, 0])]
    closest = shortest_path(adj, directed=False, unweighted=True,
                            indices=anchors).argmin(axis=0)
    zones = 3 * closest // len(anchors)
    return Grid(bus, gen, branch, cost, digest, base_mva, ends, eye[:, sources],
                PTDF, f_shift, fmin, fmax, active, L, zones, outage)


def load_study2_pglib_case(path, expected_sha256=None):
    """Authenticate before parsing numeric MATPOWER v2 arrays, never execute .m."""
    path = Path(path)
    if any("case300" in p.name.lower() or p.suffix.lower() != ".m"
           for p in (path, path.resolve())):
        raise PermissionError("Outside the Study 2 MATPOWER source class")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("MATPOWER SHA-256 mismatch")
    text = re.sub(r"%[^\n]*", "", raw.decode("utf-8-sig"))
    text = re.sub(r"\.\.\.\s*\n", " ", text)
    match = re.search(r"\bmpc\.baseMVA\s*=\s*([\d.eE+-]+)\s*;", text)
    if match is None or not 0 < float(match[1]) < np.inf:
        raise ValueError("Invalid baseMVA")
    bus = _table(text, "bus", 13)
    gen = _table(text, "gen", 10)
    lines = _table(text, "branch", 13)
    if lines.shape[1] != 13 or np.any((lines[:, 11] < -360) | (lines[:, 12] > 360)
                                      | (lines[:, 11] >= lines[:, 12])):
        raise ValueError("Invalid MATPOWER ANGMIN/ANGMAX limits")
    # An unpriced case uses identical unit marginal costs.
    if re.search(r"\bmpc\.gencost\s*=", text):
        cost = _table(text, "gencost", 5)
        if len(cost) not in (len(gen), 2 * len(gen)):
            raise ValueError("Unmatched generator costs")
        cost = cost[:len(gen)]
    else:
        cost = np.tile([2., 0, 0, 2, 1, 0], (len(gen), 1))
    online = gen[:, 7] > 0
    if np.any(gen[online, 8] < gen[online, 9]):
        raise ValueError("Inverted active power bounds")
    # Retain dispatchable loads, exclude zero-MW synchronous condensers.
    online &= (gen[:, 8] != 0) | (gen[:, 9] != 0)
    return _grid(bus, gen[online], lines[lines[:, 10] > 0], cost[online],
                 digest, float(match[1]))


def topology_n2(grid):
    """Share one deterministic outage grid across tasks on this case."""
    return grid.n2_grid


def _topology_n2(grid):
    """Remove two highly connected circuits. Never rank by capacity or flows."""
    if grid.outage:
        raise ValueError("Outage already applied")
    degree = np.bincount(grid.ends.ravel())
    # Prefer disjoint, high-minimum-degree endpoints, then high total degree.
    def priority(pair):
        ends = grid.ends[list(pair)].ravel()
        return -len(set(ends)), -min(degree[ends]), -sum(degree[ends]), pair

    for pair in sorted(combinations(range(len(grid.ends)), 2), key=priority):
        adj = np.zeros((len(grid.bus), len(grid.bus)))
        i, j = np.delete(grid.ends, pair, axis=0).T
        adj[i, j] = 1
        if connected_components(adj, directed=False, return_labels=False) == 1:
            return _grid(grid.bus, grid.gen, np.delete(grid.branch, pair, axis=0),
                         grid.gencost, grid.source_sha256, grid.base_mva, pair)
    raise ValueError("No connectivity-preserving N-2 outage")


def _marginal_costs(grid):
    """Linear DC dispatch bids at the middle of each generator interval."""
    bids = []
    for row, mid in zip(grid.gencost, (grid.Pmin + grid.Pmax) / 2):
        n = int(row[3])
        if n != row[3] or n < 1:
            raise ValueError("Invalid NCOST")
        if row[0] == 2 and len(row) >= 4 + n:
            bids.append(np.polyval(np.polyder(row[4:4+n]), mid))
        elif row[0] == 1 and n >= 2 and len(row) >= 4 + 2*n:
            x, y = row[4:4+2*n].reshape(n, 2).T
            if (np.diff(x) <= 0).any():
                raise ValueError("Invalid piecewise generator bids")
            idx = np.clip(np.searchsorted(x, mid) - 1, 0, n - 2)
            bids.append((np.diff(y) / np.diff(x))[idx])
        else:
            raise ValueError("Unsupported MATPOWER bid")
    return np.array(bids)


# name, engine, unit-box coordinates, presolve, internal feasibility tolerance
_ATTEMPTS = (
    ("primary", "highs", False, True, 1e-8),
    ("primary_ds", "highs-ds", False, False, 1e-8),
    ("scaled", "highs", True, True, 1e-8),
    ("scaled_ipm", "highs-ipm", True, False, 1e-8),
    ("final_ds", "highs-ds", True, False, 1e-6),
)


def _ledger():
    ledger = dict(fallback_attempts=0, unresolved=0, max_balance_mw=0.,
                  max_bound_mw=0., max_line_mw=0., max_dual_gap=0.,
                  max_residual_mw=0., aggregate_shortfalls=0, witnesses=0)
    for stage in ("dispatch", "corrective"):
        for name, *_ in _ATTEMPTS:
            ledger[f"{stage}_{name}_attempts"] = 0
            ledger[f"{stage}_{name}_accepted"] = 0
    return ledger


def _record(ledger, key, value):
    ledger[key] = max(ledger[key], float(value))


def _solve(c, A, rhs, eq, total, lo, hi, ledger, threshold=None):
    """Box-constrained LP with one power balance and bounded overload.

    Reconstruct an original-unit primal and a Lagrangian lower bound from
    every successful attempt. The final relaxed solver tolerance does not
    license a threshold-straddling classification.
    """
    corrective = threshold is not None
    stage = "corrective" if corrective else "dispatch"
    last = "No feasible solution"
    for name, method, scaled, presolve, tol in _ATTEMPTS:
        ledger[f"{stage}_{name}_attempts"] += 1
        ledger["fallback_attempts"] += int(name != "primary")
        if scaled:
            origin = lo
            span = hi - lo
            matrix = A * span
            scale = np.maximum(1., np.max(np.abs(matrix), axis=1))
            balance = max(1., eq @ span)
            aub = matrix / scale[:, None]
            bub = (rhs - A @ lo) / scale
            aeq, beq = eq * span / balance, (total - eq @ lo) / balance
            bounds = (0., 1.)
        else:
            scale, balance = 1., 1.
            origin, span = 0., 1.
            aub, bub, aeq, beq = A, rhs, eq, total
            bounds = np.column_stack((lo, hi))
        # SciPy forwards native options to HiGHS with an OptimizeWarning.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", r"Unrecognized options detected: .*'threads': 1",
                                    OptimizeWarning)
            res = linprog(c * span, aub, bub, aeq[None, :], [beq], bounds,
                          method=method, options=dict(presolve=presolve, threads=1,
                          primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol))
        if not res.success:
            last = res.message
            continue
        x = origin + span * res.x
        y = np.minimum(res.ineqlin.marginals / scale, 0.)
        v = res.eqlin.marginals[0] / balance
        # Infimum of the Lagrangian over the original box. This bound
        # remains valid for approximate multipliers of the proper sign.
        rc = c - y @ A - v * eq
        dual = y @ rhs + v * total + np.minimum(rc * lo, rc * hi).sum()
        if not (np.isfinite(x).all() and np.isfinite(dual)):
            last = "Non-finite primal or dual"
            continue
        bal = abs(eq @ x - total)
        line = max(0., (A @ x - rhs).max())
        bound = np.maximum(lo - x, x - hi).clip(min=0)
        gen_error = bound[:-1].max() if corrective else bound.max()
        gap = abs(c @ x - dual)
        residual = max(bal, line, gen_error)
        for key, value in (("balance_mw", bal), ("line_mw", line),
                           ("bound_mw", gen_error), ("dual_gap", gap),
                           ("residual_mw", residual)):
            _record(ledger, "max_" + key, value)
        if residual > tol or bound.max() > tol or gap > tol * max(1., abs(c @ x)):
            last = f"Residual {residual:g} or dual gap {gap:g} exceeds tolerance"
            continue
        if corrective:
            # Restore balance within the ramp box and recompute a feasible
            # peak overload directly. Compare the entire primal-dual interval.
            pg = np.clip(x[:-1], lo[:-1], hi[:-1])
            delta = total - pg.sum()
            room = (hi[:-1] - pg) if delta > 0 else (pg - lo[:-1])
            if room.sum() > 0:
                pg += np.sign(delta) * room * min(1., abs(delta) / room.sum())
            peak = max(0., ((A[:, :-1] @ pg - rhs) / -A[:, -1]).max())
            if (abs(pg.sum() - total) > 1e-8 or abs(peak - dual) > tol * max(1., peak)
                    or (peak > threshold and dual <= threshold)):
                last = f"Unresolved overload interval [{dual:g}, {peak:g}]"
                continue
            x = np.r_[pg, peak]
        ledger[f"{stage}_{name}_accepted"] += 1
        return x
    ledger["unresolved"] += 1
    raise RuntimeError(f"{stage} failed after HiGHS retries. {last}. Ledger {ledger}")


@dataclass(frozen=True)
class Reserve:
    name: str
    lower: np.ndarray
    upper: np.ndarray
    ratings: np.ndarray
    premium: float
    penalty: np.ndarray
    carrying: np.ndarray


class OPFTask:
    """One fixed dispatch. Signed affine net loads permit net injections.

    Loss units are equivalent outage costs. Aggregate imbalance incurs a
    fixed interruption and a per-MW charge. Within aggregate limits the
    recourse LP minimizes peak zonal overload cost. Thermal overload
    above 5% or any violation of an angle bound incurs blackout loss.
    All feasibility witnesses are policy-specific.
    """
    gamma = 0.
    is_exact_null = False
    threshold = .05

    def __init__(self, grid, demand, bids, rel_sigma=.2, task_id="opf", domain="2A_rare",
                 critical_mix=None):
        self.grid, self.Pd, self.cost = grid, demand, bids
        self.task_id, self.domain = task_id, domain
        self.shift_kind = "empirical_shift" if grid.outage else "aligned"
        self.solver = _ledger()
        self.d = len(grid.active)
        self.G = grid.PTDF @ grid.Cg
        self._load = grid.PTDF @ demand - grid.f_shift
        cap = .92 * grid.rateA
        upper = np.minimum(cap, grid.flow_max_ang)
        lower = np.maximum(-cap, grid.flow_min_ang)
        self.pg0 = _solve(bids, np.vstack((self.G, -self.G)),
                          np.r_[upper + self._load, -lower - self._load],
                          np.ones(len(bids)), demand.sum(), grid.Pmin, grid.Pmax, self.solver)
        self.flow0 = self.G @ self.pg0 - self._load
        self._unit_shock = demand[grid.active, None] * grid.L_heat
        self._zone_map = np.eye(3)[grid.zones]
        self._zone_mw = demand @ self._zone_map
        # Relative value of interrupted load in each region. Ordinary
        # customers account for 10% of exposure even on a concentrated day.
        self.exposure = np.ones(3) if critical_mix is None else .1 + 2.7 * critical_mix
        self.rel_sigma = rel_sigma
        self.policies = self._reserves()
        self.premiums = np.array([p.premium for p in self.policies])

    @property
    def shock(self):
        return self.rel_sigma * self._unit_shock

    def _reserves(self):
        grid = self.grid
        gz = grid.zones[grid.Cg.argmax(axis=0)]
        span = grid.Pmax - grid.Pmin

        def margin(fraction, room, zone):
            # Reassign up to a third of outside MW to local generators.
            # Match total committed MW *after* clipping at physical limits.
            base = np.minimum(fraction * span, room)
            if zone is not None:
                outside = np.where(gz != zone, base, 0.)
                inside = np.where(gz == zone, np.minimum(room - base, .20 * span), 0.)
                moved = min(outside.sum() / 3, inside.sum())
                if moved > 0:
                    base += moved * (inside / inside.sum() - outside / outside.sum())
            return base

        def contract(name, down, up, price, penalty, zone=None):
            lo = self.pg0 - margin(down, self.pg0 - grid.Pmin, zone)
            hi = self.pg0 + margin(up, grid.Pmax - self.pg0, zone)
            carrying = np.broadcast_to(price, (3,)) * self._zone_mw / 1250.
            return Reserve(name, lo, hi, grid.rateA, float(carrying.sum()),
                           np.broadcast_to(penalty, (3,)), carrying)

        out = [contract("standard", .19, .19, 0., 20.)]
        # A local interruptible-load agreement trades a higher retainer
        # in one zone for lower compensation per interrupted MW there.
        for zone, local in enumerate(np.eye(3)):
            out.append(contract(f"zone-{zone+1}", .19, .19, 12. + 48. * local,
                                22. - 20. * local, zone))
        out.extend((contract("fast-up", .185, .24, 65., 19.),
                    contract("firm", .21, .21, 300., 20.)))
        return tuple(out)

    def zerosim_proxy_subspace(self, k):
        participation = self.grid.Pmax / self.grid.Pmax.sum()
        slope = ((self.G @ participation)[:, None] -
                 self.grid.PTDF[:, self.grid.active]) @ self.shock
        return _proxy(slope / (self.grid.rateA - np.abs(self.flow0))[:, None], k)

    def _blackout(self, policy, load, totals, exposure):
        lo, hi, rate = policy.lower, policy.upper, policy.ratings
        shortage = np.maximum(0., np.maximum(lo.sum() - totals, totals - hi.sum()))
        loss = np.where(shortage > 0, 100 + (exposure @ policy.penalty) * shortage, 0.)
        idx = np.flatnonzero(shortage == 0)
        self.solver["aggregate_shortfalls"] += len(totals) - len(idx)
        if not len(idx):
            return loss

        # Interpolate toward the appropriate endpoint of this ramp box.
        # A feasible point below the threshold certifies zero loss even
        # when there is no feasible dispatch at the nameplate ratings.
        delta = totals[idx] - self.pg0.sum()
        direction = np.where((delta >= 0)[:, None], hi - self.pg0, lo - self.pg0)
        room = direction.sum(axis=1)
        frac = np.divide(delta, room, out=np.zeros_like(delta), where=room != 0.)
        pg = np.clip(self.pg0 + frac[:, None] * direction, lo, hi)
        # The thermal allowance does not relax ANGMIN or ANGMAX.
        upper = np.minimum(rate * (1. + self.threshold), self.grid.flow_max_ang)
        lower = np.maximum(-rate * (1. + self.threshold), self.grid.flow_min_ang)
        # Transfer generation away from the largest signed overload. This
        # is only a witness search. Every unresolved row goes to HiGHS.
        for _ in range(10):
            flow = pg @ self.G.T - load[idx]
            excess = np.maximum(flow - upper, lower - flow)
            worst = excess.argmax(axis=1)
            row = np.arange(len(idx))
            active = excess[row, worst] > 0.
            if np.any(abs(pg.sum(axis=1) - totals[idx]) > 1e-8):
                break
            self.solver["witnesses"] += len(idx) - int(active.sum())
            idx = idx[active]
            if not len(idx):
                return loss
            row = row[active]
            j = worst[active]
            pg = pg[active]
            g = self.G[j] * np.where(flow[row, j] > upper[j], 1., -1.)[:, None]
            down = np.where(pg > lo, g, -np.inf).argmax(axis=1)
            up = np.where(pg < hi, g, np.inf).argmin(axis=1)
            i = np.arange(len(idx))
            relief = g[i, down] - g[i, up]
            room = np.minimum(pg[i, down] - lo[down], hi[up] - pg[i, up])
            step = np.divide(1.1 * excess[row, j], relief, out=np.zeros(len(idx)),
                             where=relief > 0)
            transfer = np.minimum(room, step)
            if not (transfer > 0).any():
                break
            pg[i, down] -= transfer
            pg[i, up] += transfer
            np.clip(pg, lo, hi, out=pg)

        # Minimize the peak priced excess, charged to the receiving
        # zone in each direction. At t = threshold the bounds are exactly
        # lower and upper. A larger t certifies a service interruption.
        c = np.r_[np.zeros(len(lo)), 1.]
        src, dst = self.grid.zones[self.grid.ends].T
        scale = np.tile(rate, 2) * 20. / policy.penalty[np.r_[dst, src]]
        A = np.column_stack((np.vstack((self.G, -self.G)), -scale))
        limits = np.r_[upper, -lower] - self.threshold * scale
        envelope = np.tile(np.abs(self.G) @ np.maximum(np.abs(lo), np.abs(hi)), 2)
        for i in idx:
            rhs = limits + np.r_[load[i], -load[i]]
            ub = 1 + max(0., ((envelope - rhs) / scale).max())
            try:
                peak = _solve(c, A, rhs, 1. - c, totals[i], np.r_[lo, 0.],
                              np.r_[hi, ub], self.solver, self.threshold)[-1]
            except Exception as exc:
                exc.scenario = int(i)
                raise
            if peak > self.threshold:
                loss[i] = 100. + 1000. * peak
        return loss

    def _evaluate(self, Z, policies):
        Z = _draws(Z, self.d)
        out = np.empty((len(Z), len(policies)))
        for start in range(0, len(Z), 2048):
            s = slice(start, start + 2048)
            delta = Z[s] @ self.shock.T
            totals = self.Pd.sum() + delta.sum(axis=1)
            load = self._load + delta @ self.grid.PTDF[:, self.grid.active].T
            # Both unmet demand and forced curtailment incur charges
            # pro rata to the magnitude of each zone's exposed net load.
            mw = self._zone_mw + delta @ self._zone_map[self.grid.active]
            exposure = np.abs(mw) * self.exposure
            norm = exposure.sum(axis=1, keepdims=True)
            exposure = np.divide(exposure, norm, out=np.full_like(exposure, 1./3), where=norm > 0)
            for j, policy in enumerate(policies):
                try:
                    out[s, j] = self._blackout(policy, load, totals, exposure)
                except Exception as exc:
                    exc.policy = j
                    if hasattr(exc, "scenario"):
                        exc.scenario += start
                    raise
        return out

    def evaluate(self, Z):
        return self._evaluate(Z, self.policies[:1])[:, 0]

    def evaluate_policies(self, Z):
        """Six independent feasibility checks on each row, excluding premiums."""
        return self._evaluate(Z, self.policies)


@dataclass(frozen=True)
class Stocking:
    name: str
    supplier: float
    hub: float
    bypass: float
    k1: float
    k2: float
    premium: float


# Equal investment buys 16 units on one bottleneck or 8 on both.
# Local stock bypasses both cuts but carries a higher holding cost.
STOCKING = (
    Stocking("base", 0., 0., 2., 30., 38., 0.),
    Stocking("upstream", 16., 0., 2., 30., 38., 96.),
    Stocking("port", 0., 16., 2., 30., 38., 96.),
    Stocking("balanced", 8., 8., 2., 30., 38., 96.),
    Stocking("express", 0., 0., 2., 55., 65., 130.),
    Stocking("local", 0., 0., 16., 25., 32., 420.),
)


@lru_cache(maxsize=1)
def _supply_geometry():
    # Factor 0..1 is weather, 2..13 are storms, 14..19 are commodity
    # corridors shared across regions on both coasts. Each facility has
    # its own independent capacity or demand innovation as well.
    i = np.arange(120)
    coast, region, node = i // 60, i // 10, i % 10
    factors = np.zeros((120, 20))
    factors[i, coast] = .36
    factors[i, 2 + region] = .48
    factors[:, 14:] = .02  # weak exposure even outside the two main corridors
    factors[i, 14 + (node + region) % 6] = .32
    factors[i, 14 + (node + region + 2) % 6] = .15
    corr = factors @ factors.T + np.diag((.72 + .02 * node) ** 2)
    corr /= np.sqrt(np.outer(corr.diagonal(), corr.diagonal()))
    L = np.linalg.cholesky(corr)
    # An orthogonal change of the independent input coordinates prevents
    # the triangular factor's row order from assigning coast 0 only the
    # first 60 inputs. Fixed, independent of tasks and archive outcomes.
    frame, _ = np.linalg.qr(np.random.default_rng(120_062).standard_normal((120, 120)))
    shock = L @ frame
    for arr in (corr, L, shock):
        arr.setflags(write=False)
    return corr, L, shock


def expedite_cost(u, k1, k2):
    """Primal optimum of the three-tier LP plus regional overtime.

    An exchange from a dearer to an available cheaper tier strictly
    decreases cost. Thus the first two tiers saturate in order. Regional
    epigraph variables have breakpoints at 8 and 18 and slopes .5, 2.5,
    5.5. All tiers charge per unit of flow.
    """
    u = np.asarray(u, float)
    if (u.ndim != 2 or u.shape[1] != 6 or min(k1, k2) < 0 or not np.isfinite([k1, k2]).all()):
        raise ValueError("Expected nonnegative finite deficits and tier capacities")
    invalid = (u < 0) | ~np.isfinite(u)
    if invalid.any():
        error = ValueError("Expected nonnegative finite deficits")
        error.scenario = int(np.argwhere(invalid)[0, 0])
        raise error
    total = u.sum(axis=1)
    e1 = np.minimum(total, k1)
    e2 = np.minimum(total - e1, k2)
    e3 = total - e1 - e2
    overtime = .5 * u + 2 * np.maximum(0., u - 8) + 3 * np.maximum(0., u - 18)
    return 1.5 * e1 + 4 * e2 + 12 * e3 + overtime.sum(axis=1)


class Supply120Task:
    """A six-region coast with a shared emergency shipping contract.

    Each region has four supplier arcs into a common pool, three parallel
    port arcs, and a local reserve bypass from an independent stockpile.
    Markets share a terminal. Saturating the smaller of the two serial
    cuts and using the bypass achieves the min cut exactly. Emergency
    shipments cover every residual demand, including extreme realizations.
    """
    d = 120
    domain = "2B_supply120_nl"
    gamma = 0.
    is_exact_null = False
    policies = STOCKING

    def __init__(self, seed=0, c0=0., coast=0, task_id="supply"):
        if coast not in (0, 1) or not 0 <= c0 < np.inf:
            raise ValueError("Invalid coast or loss threshold")
        self.coast, self.c0, self.task_id = coast, c0, task_id
        self.shift_kind = "empirical_shift" if coast else "aligned"
        self.solver = {}
        self.premiums = np.array([p.premium for p in self.policies])
        self.corr, self.L_120, self.shock = _supply_geometry()
        self._active = self.shock[coast * 60:(coast + 1) * 60]
        rng = np.random.default_rng(seed)
        bottleneck = rng.uniform(-.10, .10)
        # Seasonal orders and relative upstream/port availability are
        # decided before shocks and held fixed when the coast is reversed.
        capacity = np.r_[np.full(4, 106. * (1 + bottleneck) / 4),
                         np.full(3, 106. * (1 - bottleneck) / 3),
                         np.full(3, rng.uniform(95., 103.) / 3)]
        self.profile = capacity * rng.uniform(.93, 1.07, (6, 10))
        self._sd = self.profile * np.array([-.14] * 4 + [-.13] * 3 + [.11] * 3)

    def zerosim_proxy_subspace(self, k):
        # Linearized demand-minus-cut margins for both candidate cuts.
        rows = self._active.reshape(6, 10, self.d) * self._sd[..., None]
        orders = rows[:, 7:].sum(axis=1)
        return _proxy(np.vstack((orders - rows[:, :4].sum(axis=1),
                                  orders - rows[:, 4:7].sum(axis=1))), k)

    def _network(self, Z):
        eps = (_draws(Z, self.d) @ self._active.T).reshape(-1, 6, 10)
        nodes = np.maximum(0., self.profile + self._sd * eps)
        return (nodes[:, :, :4].sum(axis=2), nodes[:, :, 4:7].sum(axis=2),
                nodes[:, :, 7:].sum(axis=2))

    @staticmethod
    def _shortage(network, p):
        supply, port, demand = network
        capacity = np.minimum(supply + p.supplier, port + p.hub) + p.bypass
        return np.maximum(0., demand - capacity)

    def deficits(self, Z, policy=0):
        return self._shortage(self._network(Z), self.policies[policy])

    def _cost(self, network, policy):
        p = self.policies[policy]
        try:
            return expedite_cost(self._shortage(network, p), p.k1, p.k2)
        except Exception as exc:
            exc.policy = policy
            raise

    def recourse_cost(self, Z, policy=0):
        return self._cost(self._network(Z), policy)

    def evaluate(self, Z):
        return np.maximum(0., self.recourse_cost(Z) - self.c0)

    def evaluate_policies(self, Z):
        """Common network realization for all six actions, excluding premiums."""
        network = self._network(Z)
        costs = [self._cost(network, j) for j in range(len(self.policies))]
        return np.maximum(0., np.column_stack(costs) - self.c0)


def _stream(regime, seed, index, component):
    # Pair rare/common operating days. Keep the two domains independent.
    return np.random.SeedSequence([seed, 2 if regime in BRACKETS else 3, index, component])


def task_identifier(regime, seed, index, shift=False):
    return f"{regime}-{seed}-{index}" + ("-shift" if shift else "")


def make_task(regime, seed, index, calibration=None, *, grid=None, shift=False):
    """Use the registered seed for each stream and a stable within-stream index."""
    if regime not in BANDS:
        raise ValueError("Unregistered regime")
    if calibration is not None:
        if calibration["seed"] == seed or calibration["regime"] != regime:
            raise ValueError("Calibration reuse or regime mismatch")
    task_id = task_identifier(regime, seed, index, shift)
    stream = _stream(regime, seed, index, 0)
    if regime == "2B_supply120_nl":
        c0 = calibration["c0"] if calibration is not None else 0.
        return Supply120Task(stream, c0, int(shift), task_id)
    if grid is None or (not shift and grid.outage):
        raise ValueError("Expected the intact Study 2 grid")
    if calibration is not None and calibration["grid_sha256"] != grid.source_sha256:
        raise ValueError("Calibration grid mismatch")
    if shift and not grid.outage:
        grid = topology_n2(grid)
    rng = np.random.default_rng(stream)
    # Keep operating profiles invariant to outages. Physical circuit order
    # and intact bus order remain fixed. Shunt conductance enters in MW.
    scale = rng.uniform(.92, 1.01)
    demand = grid.bus[:, 2] * scale * rng.uniform(.92, 1.08, len(grid.bus)) + grid.bus[:, 4]
    bids = _marginal_costs(grid) * np.exp(rng.normal(0., .12, len(grid.gen)))
    sigma = calibration["rel_sigma"] if calibration is not None else .2
    # The day-ahead composition of critical demand can be concentrated
    # geographically. It remains fixed across shocks, regimes and outages.
    critical_mix = rng.dirichlet(np.full(3, .25))
    return OPFTask(grid, demand, bids, sigma, task_id, regime, critical_mix)


def evaluate_for_prepare(task, z, evaluate, progress):
    """Count completed policy/scenario pairs, including a partially solved batch."""
    progress["task_id"] = task.task_id

    def opf_count():
        # These three disjoint classifications cover every resolved OPF row.
        return (task.solver["aggregate_shortfalls"] + task.solver["witnesses"]
                + sum(task.solver[f"corrective_{name}_accepted"] for name, *_ in _ATTEMPTS))

    before = opf_count() if task.solver else 0
    try:
        loss = evaluate(z)
    except BaseException as exc:
        # Supply evaluates a full vector for each policy in order.
        partial = opf_count() - before if task.solver else getattr(exc, "policy", 0) * len(z)
        progress["completed_policy_evaluations"] += partial
        raise
    progress["completed_policy_evaluations"] += loss.size
    return loss


def _calibrate_sigma(tasks, shocks, regime, progress=None):
    """Upper endpoint of a bracket no wider than 1e-6 in relative sigma.

    Zero loss is membership in a convex projection containing base demand.
    For fixed dispatch and affine net load, each shock therefore has at
    most one transition. Never redraw a shock or clip a negative net load.
    """
    if progress is None:
        progress = dict(completed_policy_evaluations=0)
    left, right = BRACKETS[regime]
    target = BANDS[regime][0]
    history = []

    def events(sigma):
        progress.update(sub_stage="calibration_bisection", bisection_sigma=sigma)
        rows = []
        for task, z in zip(tasks, shocks):
            task.rel_sigma = sigma
            rows.append(evaluate_for_prepare(task, z, task.evaluate, progress) > 0)
        progress["task_id"] = None
        hits = np.array(rows)
        history.append(dict(sigma=sigma, rate=float(hits.mean())))
        return hits

    def check_monotone(violations, where):
        if np.any(violations):
            day, scenario = np.argwhere(violations)[0]
            progress.update(task_id=tasks[day].task_id, scenario=int(scenario))
            raise RuntimeError(f"Nonmonotone load response {where}")

    lower, upper = events(left), events(right)
    check_monotone(lower & ~upper, "at calibration endpoints")
    if lower.mean() >= target:
        right = left
        upper = lower
    elif upper.mean() >= target:
        for _ in range(24):
            if right - left <= 1e-6:
                break
            mid = (left + right) / 2.
            hits = events(mid)
            check_monotone((lower & ~hits) | (hits & ~upper), "in calibration bracket")
            if hits.mean() >= target:
                right, upper = mid, hits
            else:
                left, lower = mid, hits
    for task in tasks:
        task.rel_sigma = right
    return dict(rel_sigma=right, bracket=[left, right], history=history), upper


def _tail_mean(x):
    """Empirical 99% RU value with fractional boundary mass on the draw axis."""
    mass = x.shape[-2] / 100.
    k = int(np.ceil(mass))
    top = np.partition(x, -k, axis=-2)[..., -k:, :]
    return (top.sum(axis=-2) - (k - mass) * top[..., 0, :]) / mass


def _policy_check(loss, premium, stream, smoke):
    values = _tail_mean(loss) + premium
    win = int(values.argmin())
    gap = float(np.sort(values)[1] - values[win])
    # Simultaneous within-day paired bootstrap bands for all 15 contrasts.
    # Keep policy outcomes together on every resampled calibration row.
    rng = np.random.default_rng(stream)
    deviations = []
    for _ in range(1 if smoke else 32):
        idx = rng.integers(len(loss), size=(32, len(loss)))
        err = _tail_mean(loss[idx]) + premium - values
        deviations.extend(np.ptp(err, axis=1))
    radius = float(np.quantile(deviations, .95))
    return dict(cvar_99=values.tolist(), winner=win, gap=gap,
                paired_simultaneous_ci95_half_width=radius, resolved=gap > radius)


def calibrate(regime, seed, *, grid=None, n_days=8, draws=None, smoke=False, progress=None):
    """Freeze a disjoint eight-day calibration bank and evaluate all policies.

    The scale for decision contrasts is 2% of the mean daily policy-zero
    CVaR, with a one-cost-unit floor on the denominator before scaling.
    Smoke runs are always ineligible, regardless of the resulting rate.
    """
    if progress is None:
        progress = {}
    progress.setdefault("completed_policy_evaluations", 0)
    progress.update(regime=regime, sub_stage="calibration", task_id=None, bisection_sigma=None)
    expected = CALIBRATION_DRAWS[regime]
    draws = expected if draws is None else draws
    if n_days <= 0 or draws <= 0 or (not smoke and (n_days, draws) != (8, expected)):
        raise ValueError(f"The registered calibration bank has 8 days of {expected} draws")
    tasks, shocks = [], []
    for i in range(n_days):
        progress.update(sub_stage="calibration_dispatch", task_id=task_identifier(regime, seed, i))
        task = make_task(regime, seed, i, grid=grid)
        tasks.append(task)
        progress.update(sub_stage="calibration_shocks")
        shocks.append(np.random.default_rng(_stream(regime, seed, i, 1)).standard_normal((draws, task.d)))
    progress.update(task_id=None)
    report = dict(regime=regime, seed=seed, n_days=n_days, draws=draws,
                  task_ids=[t.task_id for t in tasks],
                  shock_sha256=[hashlib.sha256(z.astype("<f8").tobytes()).hexdigest()
                                for z in shocks])
    if regime in BRACKETS:
        fit, hits = _calibrate_sigma(tasks, shocks, regime, progress)
        report.update(fit, grid_sha256=grid.source_sha256)
        passes = len(fit["history"])
    else:
        # Use a fixed central quantile of baseline costs on calibration
        # rows only. Strict exceedance keeps the threshold atom at zero.
        progress.update(sub_stage="calibration_threshold")
        costs = np.array([evaluate_for_prepare(t, z, t.recourse_cost, progress)
                          for t, z in zip(tasks, shocks)])
        progress.update(task_id=None)
        c0 = float(np.quantile(costs, .975, method="linear"))
        for t in tasks:
            t.c0 = c0
        hits = costs > c0
        report["c0"] = c0
        passes = 1
    audits = []
    progress.update(sub_stage="calibration_policies", bisection_sigma=None)
    for i, (task, z) in enumerate(zip(tasks, shocks)):
        loss = evaluate_for_prepare(task, z, task.evaluate_policies, progress)
        if not np.array_equal(loss[:, 0] > 0., hits[i]):
            raise RuntimeError("Policy-zero event changed on calibration replay")
        audits.append(_policy_check(loss, task.premiums, _stream(regime, seed, i, 2), smoke))
    progress.update(sub_stage="calibration_validation", task_id=None)
    low, high = BANDS[regime]
    rate = float(hits.mean())
    tolerance = .02 * max(1., float(np.mean([audit["cvar_99"][0] for audit in audits])))
    winners = [audit["winner"] for audit in audits]
    solver = {}
    for key in tasks[0].solver:
        aggregate = max if key.startswith("max_") else sum
        solver[key] = aggregate(task.solver[key] for task in tasks)
    resolved_winners = {day["winner"] for day in audits if day["resolved"]}
    valid = low <= rate <= high and len(resolved_winners) >= 2
    report.update(rate=rate, rates=hits.mean(axis=1).tolist(), band=list(BANDS[regime]),
                  winners=winners, winner_diversity=len(set(winners)), tolerance=tolerance,
                  policies=audits, solver=solver, resolved_winners=sorted(resolved_winners),
                  valid=valid, eligible=valid and not smoke,
                  scenario_rows=(passes + 1) * n_days * draws,
                  policy_calls=(passes + 6) * n_days * draws)
    progress.setdefault("calibration_ledgers", {})[regime] = report
    if not smoke and not valid:
        raise RuntimeError(f"Calibration out of band or insufficient resolved winners. {report}")
    return report
