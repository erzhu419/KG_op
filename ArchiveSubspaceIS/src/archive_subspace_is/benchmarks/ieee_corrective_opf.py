"""IEEE-118 day-ahead dispatch and real-time corrective DC optimal power flow.

Power is in MW. With balanced net injections and zero phase shifts, baseMVA
cancels from the power transfer distribution factors (PTDF). The unweighted
heat kernel uses a simple graph, but each physical circuit has its own thermal
constraint in both dispatch problems.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog

from . import TaskSuite, validate_draws, validate_rank

CASE118_PATH = Path(__file__).resolve().parents[3] / "data" / "pglib_opf_case118_ieee.m"
CASE118_SHA256 = "b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78"
CASE57_SHA256 = "aa3b48f7cbaade2afd69cb3790ef72be981db8494dcef9277bee460f754bdb22"


@dataclass(frozen=True)
class Grid:
    """In-service case in MATPOWER order, with only active real-power units."""

    bus: np.ndarray
    gen: np.ndarray
    branch: np.ndarray
    gencost: np.ndarray
    active: np.ndarray
    Cg: np.ndarray
    PTDF: np.ndarray
    Corr_heat: np.ndarray
    L_heat: np.ndarray
    source_sha256: str

    @property
    def corr_heat_sha256(self) -> str:
        """Digest the actual, unrounded correlation in row-major little-endian f8."""
        # IEEE-118, SciPy 1.13.1 and single-threaded OpenBLAS produced
        # ab0a12079cf16d921a3b55ea4d5cecfa0fe74049783023bba9540d6bcc4015d9.
        # Other matrix exponential implementations can differ in the last bit.
        return hashlib.sha256(self.Corr_heat.astype("<f8", copy=False).tobytes()).hexdigest()

    @property
    def Pmin(self) -> np.ndarray:
        return self.gen[:, 9]

    @property
    def Pmax(self) -> np.ndarray:
        return self.gen[:, 8]

    @property
    def rateA(self) -> np.ndarray:
        return self.branch[:, 5]


def _table(source: str, name: str) -> np.ndarray:
    block = re.search(r"mpc\." + name + r"\s*=\s*\[(.*?)\];", source, re.S)
    if block is None:
        raise ValueError(f"Missing MATPOWER table {name}")
    rows = re.sub(r"%[^\n]*", "", block[1]).split(";")
    return np.array([np.fromstring(row.strip(), sep=" ") for row in rows if row.strip()])


def _grid(bus, gen, branch, gencost, digest) -> Grid:
    indices = {int(key): i for i, key in enumerate(bus[:, 0])}
    start, end = np.array([[indices[int(key)] for key in col] for col in branch[:, :2].T])
    eye = np.eye(len(bus))
    Cg = eye[:, [indices[int(key)] for key in gen[:, 0]]]
    incidence = eye[start] - eye[end]
    tap = np.where(branch[:, 8] == 0, 1.0, branch[:, 8])
    if np.any(branch[:, 9] != 0) or np.any(branch[:, 5] <= 0):
        raise ValueError("Expected positive ratings and zero phase shifts")
    Bf = incidence / (branch[:, 3] * tap)[:, None]
    nonref = bus[:, 1] != 3
    Bred = (incidence.T @ Bf)[np.ix_(nonref, nonref)]
    PTDF = np.zeros_like(Bf)
    PTDF[:, nonref] = np.linalg.solve(Bred, Bf[:, nonref].T).T

    adjacency = np.zeros_like(eye)
    adjacency[start, end] = adjacency[end, start] = 1.0
    inv = 1.0 / np.sqrt(adjacency.sum(axis=0))
    laplacian = eye - inv[:, None] * adjacency * inv[None, :]
    active = np.flatnonzero(bus[:, 2] > 0)
    heat = expm(-2.5 * laplacian)[np.ix_(active, active)]
    corr = heat / np.sqrt(np.outer(heat.diagonal(), heat.diagonal()))
    if np.linalg.eigvalsh(corr)[0] <= 0.01:
        raise ValueError("Heat correlation failed its strict eigenvalue floor")
    return Grid(bus, gen, branch, gencost, active, Cg, PTDF, corr, np.linalg.cholesky(corr), digest)


def load_pglib_case(
    path: str | Path = CASE118_PATH, *, allow_sealed_confirmation: bool = False
) -> Grid:
    """Check the split before opening the file, then authenticate before parsing."""
    path = Path(path)
    if (
        allow_sealed_confirmation
        or "case300" in path.name.lower()
        or "case300" in path.resolve().name.lower()
    ):
        raise PermissionError("IEEE-300 is sealed for confirmation")
    hasher = hashlib.sha256()
    data = bytearray()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
            data.extend(chunk)
    digest = hasher.hexdigest()
    if digest not in (CASE118_SHA256, CASE57_SHA256):
        raise PermissionError("PGLib case SHA-256 is not authorized for development")
    source = data.decode("utf-8")
    bus, gen, branch, cost = (_table(source, name) for name in ("bus", "gen", "branch", "gencost"))
    active_gen = (gen[:, 7] > 0) & (gen[:, 8] > 0)
    branch = branch[branch[:, 10] > 0]
    expected = (118, 99, 19, 186) if digest == CASE118_SHA256 else (57, 42, 4, 80)
    if (len(bus), (bus[:, 2] > 0).sum(), active_gen.sum(), len(branch)) != expected:
        raise ValueError("Unexpected development case dimensions")
    return _grid(bus, gen[active_gen], branch, cost[active_gen], digest)


def _maintenance(grid: Grid) -> Grid:
    """Maintain the largest combined rating on two disjoint 345 kV ties.

    Require at least two remaining connections at each affected substation.
    The selection depends only on nameplate data and the intact topology.
    """
    ends = grid.branch[:, :2].astype(int)
    degree = np.bincount(ends.ravel())
    substations = grid.bus[grid.bus[:, 9] == 345, 0]
    eligible = np.isin(ends, substations) & (degree[ends] >= 3)
    pairs = combinations(np.flatnonzero(eligible.all(axis=1)), 2)
    disjoint = [(i, j) for i, j in pairs if len(set(ends[i]) | set(ends[j])) == 4]
    outage = max(disjoint, key=lambda ij: grid.rateA[ij[0]] + grid.rateA[ij[1]])
    remaining = np.delete(grid.branch, outage, axis=0)
    return _grid(grid.bus, grid.gen, remaining, grid.gencost, grid.source_sha256)


def _day_ahead(grid: Grid, Pd: np.ndarray, cost: np.ndarray) -> np.ndarray:
    G = grid.PTDF @ grid.Cg
    load = grid.PTDF @ Pd
    cap = 0.92 * grid.rateA
    result = linprog(
        cost,
        A_ub=np.vstack((G, -G)),
        b_ub=np.r_[cap + load, cap - load],
        A_eq=np.ones((1, len(cost))),
        b_eq=[Pd.sum()],
        bounds=np.column_stack((grid.Pmin, grid.Pmax)),
        method="highs",
        options={"threads": 1},
    )
    if not result.success:
        raise RuntimeError(f"Day-ahead dispatch failed. {result.message}")
    return result.x


def _unresolved(G, rhs, lower, upper, totals):
    """Certify optimal t=0 in batches using feasible, balanced redispatches.

    Start at the same fractional position in every ramp interval. On the most
    overloaded signed line, transfer output from the highest to the lowest
    available shift factor. The step includes a 25% cushion to avoid cycling
    between nearly binding lines. Each transfer preserves balance and bounds.
    Only a feasible point certifies optimality, since t is bounded below by
    zero. All remaining rows go to the LP solver regardless of progress.
    """
    span = upper - lower
    fractions = span / span.sum() if span.any() else span
    pg = lower + (totals - lower.sum())[:, None] * fractions
    # Clipping removes roundoff at a binding generator limit. Check power
    # balance again after clipping, allowing only summation roundoff in MW.
    tolerance = len(lower) * np.finfo(float).eps * np.abs(upper).sum()
    unresolved = np.ones(len(totals), dtype=bool)
    pending = np.arange(len(totals))
    for _ in range(16):
        np.clip(pg, lower, upper, out=pg)
        balanced = np.abs(pg.sum(axis=1) - totals[pending]) <= tolerance
        excess = pg @ G.T - rhs[pending]
        worst = excess.max(axis=1, initial=-np.inf)
        active = worst > 0.0
        unresolved[pending] = active | ~balanced
        pending = pending[active]
        if not len(pending) or not span.any():
            break
        pg = pg[active]
        factors = G[excess[active].argmax(axis=1)]
        down = np.where(pg > lower, factors, -np.inf).argmax(axis=1)
        up = np.where(pg < upper, factors, np.inf).argmin(axis=1)
        i = np.arange(len(pending))
        relief = factors[i, down] - factors[i, up]
        room = np.minimum(pg[i, down] - lower[down], upper[up] - pg[i, up])
        step = np.divide(1.25 * worst[active], relief, out=np.zeros_like(room), where=relief > 0)
        transfer = np.minimum(room, step)
        pg[i, down] -= transfer
        pg[i, up] += transfer
    return np.flatnonzero(unresolved)


def _peak_overloads(G, ratings, lower, upper, load_flows, totals):
    """Solve the exact min-max LP with a single matrix per batch of violations.

    For any pg in its ramp box, G pg lies between G mid +/- abs(G) radius.
    Drop a signed constraint only if it holds even at t=0 for every such pg
    and every demand in the batch. This bound needs no statistical cutoff.
    """
    center = G @ ((upper + lower) * 0.5)
    width = np.abs(G) @ ((upper - lower) * 0.5)
    pos = center + width >= ratings + load_flows.min(axis=0)
    neg = -center + width >= ratings - load_flows.max(axis=0)
    values = np.zeros(len(totals))
    signed = np.vstack((G[pos], -G[neg]))
    rhs = np.column_stack((ratings[pos] + load_flows[:, pos], ratings[neg] - load_flows[:, neg]))
    pending = _unresolved(signed, rhs, lower, upper, totals)
    if not len(pending):
        return values

    # Reuse all arrays across the batch. Only the thermal RHS and the power
    # balance RHS change with demand. The last variable is peak overload t.
    cost = np.r_[np.zeros(len(lower)), 1.0]
    A = np.column_stack((signed, -np.r_[ratings[pos], ratings[neg]]))
    balance = (1.0 - cost)[None, :]
    bounds = np.vstack((np.column_stack((lower, upper)), [0.0, np.inf]))
    for i in pending:
        result = linprog(
            cost, A, rhs[i], balance, totals[i : i + 1], bounds,
            method="highs", options={"threads": 1},
        )
        if not result.success:
            raise RuntimeError(f"Corrective dispatch failed. {result.message}")
        values[i] = result.fun
    return values


@dataclass(frozen=True)
class Reinforcement:
    """An upfront MW-equivalent premium, reserve limits and dynamic line ratings."""

    cost: float
    lower: np.ndarray
    upper: np.ndarray
    ratings: np.ndarray


class IEEE118Task:
    """One fixed operating day with variable real-time demand.

    A policy incurs a severe blackout loss above its fixed premium if aggregate
    demand is outside its ramp bounds or the minimum peak thermal overload t
    exceeds sev_thresh (5% by default). A balanced dispatch with 0 < t <= 5%
    at the default threshold violates a thermal limit but pays only the premium.
    """

    domain = "ieee118"
    d = 99
    gamma = 0.0
    is_exact_null = False
    omc_trigger_covers_aggregate_bounds = True
    omc_trigger_covers_severe_blackouts = True
    omc_trigger_covers_all_thermal_infeasibilities = False
    omc_defensive_alpha = 0.10

    def __init__(
        self,
        task_id: str,
        grid: Grid,
        Pd: np.ndarray,
        cost: np.ndarray,
        *,
        shift_kind: str = "aligned",
        rel_sigma: float = 0.20,
        ramp_frac: float = 0.26,
        sev_thresh: float = 0.05,
        near_tie: bool = False,
    ):
        self.task_id = task_id
        self.grid = grid
        self.shift_kind = shift_kind
        self.Pd, self.cost = Pd, cost
        self.rel_sigma, self.ramp_frac, self.sev_thresh = rel_sigma, ramp_frac, sev_thresh
        self.pg0 = _day_ahead(grid, Pd, cost)
        self._G = grid.PTDF @ grid.Cg
        self._load = grid.PTDF @ Pd
        self.flow0 = self._G @ self.pg0 - self._load
        self._shock = rel_sigma * Pd[grid.active, None] * grid.L_heat
        self._agc_flow = self._G @ grid.Pmax / grid.Pmax.sum()
        # Each MW of demand at bus j is offset by the same AGC participation mix.
        self.flow_slope = (self._agc_flow[:, None] - grid.PTDF[:, grid.active]) @ self._shock
        self.policies = self._reinforcements(near_tie)

    def _reinforcements(self, near_tie):
        grid = self.grid
        # Rank by day-ahead utilization. For ties at the dispatch cap prefer
        # corridors with larger flow uncertainty as a fraction of their rating.
        utilization = np.round(np.abs(self.flow0) / grid.rateA, 9)
        volatility = np.linalg.norm(self.flow_slope, axis=1) / grid.rateA
        hot = np.lexsort((-volatility, -utilization))
        buses = grid.gen[:, 0]
        # Premium, generator zone (bus range), extra ramp fraction relative to
        # existing reserves, number of instrumented lines, and DLR increment.
        plans = [
            (0.0, 0, 0, 0.00, 0, 0.00),
            (6.0, 100, 110, 0.05, 1, 0.05),
            (11.0, 100, 118, 0.10, 1, 0.10),
            (18.0, 89, 118, 0.08, 2, 0.08),
            (44.0, 65, 118, 0.10, 3, 0.10),
            (68.0, 46, 118, 0.10, 5, 0.10),
        ]
        if near_tie:
            # Competitive bids for almost the same wide-area reserve service.
            plans[-2:] = [(14.0, 46, 118, 0.099, 5, 0.10), (14.1, 46, 118, 0.100, 5, 0.10)]
        policies = []
        for premium, first, last, extra, count, dlr in plans:
            zone = (first <= buses) & (buses <= last)
            ramp = self.ramp_frac * grid.Pmax * (1 + extra * zone)
            ratings = grid.rateA.copy()
            ratings[hot[:count]] *= 1 + dlr
            policies.append(
                Reinforcement(
                    premium,
                    np.maximum(grid.Pmin, self.pg0 - ramp),
                    np.minimum(grid.Pmax, self.pg0 + ramp),
                    ratings,
                )
            )
        return tuple(policies)

    def omc_halfspaces(self) -> tuple[np.ndarray, np.ndarray]:
        """Cover every severe blackout (policy loss > policy.cost) across all six policies.

        Reinforcements expand the base ramp box and weakly raise line ratings.
        A base dispatch within the severity threshold therefore suffices for
        every policy. The union used by omc_structural_trigger_is can exclude
        mild overloads. The omc_structural_trigger_defensive comparator mixes
        in 10% nominal Gaussian draws, giving full support on R^99.

        Keep both signed AGC triggers first. AGC can violate generator limits
        even when demand is in the box. For each sign of the demand change,
        interpolate from pg0 to the corresponding box endpoint. A positive
        thermal loss requires this balanced dispatch to exceed (1 + severity)
        times a rating. Outside the AGC union this also requires a discrepancy
        exceeding severity times that rating. Either necessary condition covers
        the line, so use the one with smaller Gaussian mass. The last two rows
        cover aggregate demand above and below the ramp box.
        """
        change = self._shock.sum(axis=0)
        sigma = np.linalg.norm(change)
        if sigma == 0:
            return np.empty((0, self.d)), np.empty(0)
        demand = change / sigma
        policy = self.policies[0]
        ratings = policy.ratings
        norms = np.linalg.norm(self.flow_slope, axis=1)
        agc = self.flow_slope / norms[:, None]
        directions = [agc, -agc]
        thresholds = [(ratings - self.flow0) / norms, (ratings + self.flow0) / norms]
        aggregate = []
        gap = self.sev_thresh * ratings
        for sign, bound in ((1, policy.upper), (-1, policy.lower)):
            room = sign * (bound.sum() - self.Pd.sum())
            # Small conservative cushion prevents floating-point rounding misses
            # at the exact aggregate ramp-box boundary in undefended OMC.
            aggregate.append(room / sigma - 1e-9)
            if room <= 0:
                continue
            slope_diff = self._G @ (sign * (bound - self.pg0) / room) - self._agc_flow
            possible = room * np.abs(slope_diff) > gap
            diff = slope_diff[possible]
            side = np.sign(sign * diff)
            slope = self.flow_slope[possible] + diff[:, None] * change
            sd = np.linalg.norm(slope, axis=1)
            margin = (ratings + gap)[possible] - side * self.flow0[possible]
            thermal = np.divide(margin, sd, out=np.full_like(sd, np.inf), where=sd > 0)
            discrepancy = gap[possible] / (np.abs(diff) * sigma)
            use_demand = discrepancy > thermal
            if use_demand.any():
                # All discrepancy halfspaces here have the same normal.
                directions.append(sign * demand)
                thresholds.append([discrepancy[use_demand].min()])
            use_line = ~use_demand & (sd > 0)
            directions.append(slope[use_line] * (side[use_line] / sd[use_line])[:, None])
            thresholds.append(thermal[use_line])
        return np.vstack([*directions, demand, -demand]), np.concatenate([*thresholds, aggregate])

    def _margin_sensitivities(self):
        return self.flow_slope / (self.grid.rateA - np.abs(self.flow0))[:, None]

    def zerosim_proxy_subspace(self, k: int) -> np.ndarray:
        k = validate_rank(k, self.d)
        return np.linalg.svd(self._margin_sensitivities(), full_matrices=False)[2][:k].T

    def _blackout(self, policy, load_flows, totals):
        """Return severe blackout loss excluding the premium, zero for mild overloads."""
        # AGC is a sampling trigger only. Every balanced row goes through
        # the batched feasible-witness check and, if needed, the corrective LP.
        shed = np.maximum(totals - policy.upper.sum(), 0) + np.maximum(policy.lower.sum() - totals, 0)
        loss = 100.0 + 20.0 * shed
        solve = shed == 0
        if solve.any():
            t = _peak_overloads(
                self._G,
                policy.ratings,
                policy.lower,
                policy.upper,
                load_flows[solve],
                totals[solve],
            )
            loss[solve] = np.where(t > self.sev_thresh, 100.0 + 1000.0 * t, 0.0)
        return loss

    def _evaluate(self, Z, policies):
        Z = validate_draws(Z, self.d)
        losses = np.empty((len(Z), len(policies)))
        # Keep working storage bounded even for large reference runs.
        for start in range(0, len(Z), 4096):
            chunk = slice(start, start + 4096)
            delta = Z[chunk] @ self._shock.T
            total_change = delta.sum(axis=1)
            totals = self.Pd.sum() + total_change
            load = self._load + delta @ self.grid.PTDF[:, self.grid.active].T
            base = self._blackout(policies[0], load, totals)
            losses[chunk, 0] = policies[0].cost + base
            if len(policies) > 1:
                # Every expansion contains the base dispatch box and weakly
                # increases ratings. Its optimal t cannot exceed the base t.
                at_risk = base > 0
                scenarios = load[at_risk], totals[at_risk]
                for j, policy in enumerate(policies[1:], 1):
                    column = losses[chunk, j]
                    column.fill(policy.cost)
                    column[at_risk] += self._blackout(policy, *scenarios)
        return losses

    def evaluate(self, Z: np.ndarray) -> np.ndarray:
        return self._evaluate(Z, self.policies[:1])[:, 0]

    def evaluate_policies(self, Z: np.ndarray) -> np.ndarray:
        """Return each policy's fixed premium plus severe blackout loss."""
        return self._evaluate(Z, self.policies)


@dataclass(frozen=True)
class IEEEExactNull:
    """A radial two-factor stress independent of the declared archive coordinates.

    For a fixed archive basis Q, the two orthogonal residual coordinates are
    independent of Q.T @ Z. Their squared norm is chi-square with two degrees
    of freedom. This control makes no independence claim for the N-2 grid.
    """

    task_id: str
    p_null: float
    archive_basis: np.ndarray
    V_adv: np.ndarray
    _proxy: np.ndarray
    domain = "ieee118"
    d = 99
    gamma = 0.0
    is_exact_null = True
    shift_kind = "exact_null"

    def analytical_truth(self) -> dict:
        # Conditional on a hit the chi-square excess is exponential with
        # mean two. For p < 1% the rest of the upper tail is an atom at zero.
        ratio = self.p_null / 0.01
        cvar = 120.0 * min(1.0, ratio) + 20.0 * np.log(max(1.0, ratio))
        return dict(p_true=self.p_null, cvar_99_true=float(cvar))

    def evaluate(self, Z: np.ndarray) -> np.ndarray:
        residual = validate_draws(Z, self.d) @ self.V_adv.T
        excess = np.square(residual).sum(axis=1) + 2.0 * np.log(self.p_null)
        return np.where(excess > 0, 100.0 + 10.0 * excess, 0.0)

    def evaluate_policies(self, Z: np.ndarray) -> None:
        validate_draws(Z, self.d)
        return None

    def omc_halfspaces(self) -> tuple[np.ndarray, np.ndarray]:
        return np.vstack((self.V_adv, -self.V_adv)), np.full(4, np.sqrt(-np.log(self.p_null)))

    def zerosim_proxy_subspace(self, k: int) -> np.ndarray:
        return self._proxy[:, : validate_rank(k, self.d)].copy()


def _null_tasks(days, archive_basis):
    # The default archive coordinates use the manifest's maximum rank. Pass
    # the fitted archive projection explicitly when certifying a learned basis.
    sensitivity = np.vstack([day._margin_sensitivities() for day in days])
    gram = sensitivity.T @ sensitivity
    proxy = np.linalg.eigh(gram)[1][:, ::-1]
    Q = proxy[:, :8] if archive_basis is None else np.asarray(archive_basis, dtype=float)
    if (
        Q.ndim != 2
        or Q.shape[0] != 99
        or Q.shape[1] > 97
        or not np.allclose(Q.T @ Q, np.eye(Q.shape[1]), rtol=0, atol=1e-12)
    ):
        raise ValueError(
            "Expected an orthonormal IEEE archive basis with at least two residual dimensions"
        )
    # Retain the strongest two PTDF contrasts in the residual space. Selecting
    # arbitrary columns of a full QR would favor individual bus coordinates.
    residual = np.linalg.qr(Q, mode="complete")[0][:, Q.shape[1] :]
    modes = np.linalg.eigh(residual.T @ gram @ residual)[1][:, -2:]
    adv = (residual @ modes).T
    return [IEEEExactNull(f"ieee118-null-{p:.3f}", p, Q, adv, proxy) for p in (0.005, 0.010, 0.020)]


def make_ieee118_suite(
    seed: int = 2026,
    n_archive: int = 12,
    n_targets: int = 12,
    *,
    cost_sd: float = 0.08,
    near_tie: bool = False,
    archive_basis: np.ndarray | None = None,
    path: str | Path = CASE118_PATH,
) -> TaskSuite:
    """Generate independent daily regimes and pair each target with its N-2 day.

    Pass a fitted (99, k) archive_basis to make the exact controls independent
    of those specific archive scores. The default uses the first eight pooled
    PTDF sensitivity modes of the archive, or nominal dispatch for an empty archive.
    """
    if n_archive < 0 or n_targets < 0 or not np.isfinite(cost_sd) or cost_sd < 0:
        raise ValueError("Counts and cost dispersion must be nonnegative")
    grid = load_pglib_case(path)
    if grid.source_sha256 != CASE118_SHA256:
        raise PermissionError("The IEEE-118 study requires the pinned case118 file")
    outage = _maintenance(grid)
    archives, targets, shifts = [], [], []
    streams = np.random.SeedSequence(seed).spawn(2)
    for stream, label, count, tasks in zip(
        streams, ("archive", "target"), (n_archive, n_targets), (archives, targets)
    ):
        rng = np.random.default_rng(stream)
        for i in range(count):
            scale = rng.uniform(0.96, 1.04)
            Pd = grid.bus[:, 2] * scale * rng.uniform(0.96, 1.04, len(grid.bus))
            cost = grid.gencost[:, 5] * np.exp(rng.normal(0.0, cost_sd, len(grid.gen)))
            tasks.append(IEEE118Task(f"ieee118-{label}-{i}", grid, Pd, cost, near_tie=near_tie))
            if tasks is targets:
                shifts.append(
                    IEEE118Task(
                        f"ieee118-n2-{i}",
                        outage,
                        Pd,
                        cost,
                        shift_kind="empirical_shift",
                        near_tie=near_tie,
                    )
                )
    reference = archives or [IEEE118Task("nominal", grid, grid.bus[:, 2], grid.gencost[:, 5])]
    return TaskSuite(archives, targets, shifts, _null_tasks(reference, archive_basis))
