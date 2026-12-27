"""Deterministic, outcome-free EMS menu and Q1–Q3 2021 feature dictionary.

The proxy is an explicit planning approximation, in seconds. Its assumptions
are independent local availability, two backup zones and reduced pressure on
reserved units. The simulator never enters the optimization or feature fit.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import date

import numpy as np

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

from metaprior_sivar.streams import rng
from metaprior_sivar.types import OperationalContext
from .data_custodian import EMSData, guard_year

ZONES = 24
BLOCK = 512
MENU_SIZE = 4 * BLOCK
FAMILIES = ("coverage", "workload", "neighbor", "space_filling")
GLOBALS = ("nearest_coverage", "second_coverage", "uncovered_8min", "uncovered_12min",
           "largest_deficit", "second_deficit", "backup_capacity", "relocation_trigger")
ANCHORS = ("largest_deficit", "second_coverage")


def _one_thread():
    # Also bound interactive use, where NumPy may already have initialized BLAS.
    if threadpool_limits is None:
        return nullcontext()
    return threadpool_limits(limits=1, user_api="blas")


class CoverageProxy:
    """Additive expected coverage and queuing score with exact integral optimizer.

    A unit sees the average of local and pooled utilization. Reserved units
    face the source high-priority share of that pressure. Approximate a call
    reaching a busy local area by its two shortest external backup ETAs. If
    both backup units are busy, approximate the next release by an exponential
    race. Charge the ordinary mix its full override delay when only protected
    units remain. Idle relocation is outside this static approximation, so
    the lowest legal trigger wins its ties.
    """

    def __init__(self, data: EMSData, workload: np.ndarray, fleet: int):
        if (fleet <= ZONES or workload.shape != (ZONES,) or workload.sum() <= 0
                or not np.isfinite(workload).all() or (workload < 0).any()):
            raise ValueError("expected 24 nonnegative workloads and at least one mobile unit")
        self.fleet = fleet
        self.weight = workload / workload.sum()
        self.work = workload / 480
        self.busy = np.clip(self.work.sum() / fleet, .01, .99)
        demand = data.demand
        self.high = np.divide(demand[:, 1], demand.sum(1),
                              out=np.full(ZONES, demand[:, 1].sum() / demand.sum()),
                              where=demand.sum(1) > 0).clip(.01, .99)
        self.service = 60 * np.sum(data.busy_minutes *
                                   np.column_stack((1 - self.high, self.high)), axis=1)
        self.travel = data.travel_seconds * data.hour_factor[8:16].mean() * data.area_factor
        self.residuals = np.sort(data.travel_residuals)
        self.local = np.diag(self.travel)
        backup = self.travel.copy()
        np.fill_diagonal(backup, np.inf)
        self.first, self.second = np.maximum(np.sort(backup, axis=0)[:2], self.local)

    def availability(self, n, r, zone=slice(None)):
        """Return probabilities of no unreserved idle unit, zero and one idle unit."""
        b = np.clip(.5 * (self.busy + self.work[zone] / n), .01, .99)
        br = self.high[zone] * b
        # Extremely large colocated fleets can have numerically zero outage.
        with np.errstate(under="ignore"):
            ordinary_busy = b ** (n - r)
            none = ordinary_busy * br ** r
            one = none * ((n - r) * (1 - b) / b + r * (1 - br) / br)
        return ordinary_busy, none, one

    def cost(self, n, r, zone=slice(None)):
        ordinary, none, one = self.availability(n, r, zone)
        local = self.local[zone]
        delta = self.first[zone] - local
        nearest = local + delta * none
        backup = local + delta * (none + one) + (self.second[zone] - self.first[zone]) * none
        queue = none * self.busy ** 2 * self.service[zone] / (n + 2)
        override = (1 - self.high[zone]) * 600 * (ordinary - none)
        return self.weight[zone] * (.75 * nearest + .25 * backup + queue + override)

    def score(self, rows):
        return self.cost(rows[:, :24], rows[:, 24:48]).sum(axis=1)

    def solve(self):
        """Minimize over every feasible stock and reserve, using units above the floor."""
        extra = self.fleet - ZONES
        grid = np.arange(extra + 1)
        # Bellman state is total extras assigned up to this zone.
        previous = grid[:, None] - grid
        value = np.where(grid == 0, 0., np.inf)
        take = np.empty((ZONES, extra + 1), dtype=int)
        reserve = np.zeros((ZONES, extra + 2), dtype=int)
        stock = grid[:, None] + 1
        protected = np.arange(extra + 2)
        for j in range(ZONES):
            cost = self.cost(stock, np.minimum(protected, stock), j)
            reserve[j, 1:] = cost.argmin(axis=1)
            candidates = np.where(previous >= 0, value[previous], np.inf) + cost.min(axis=1)
            take[j] = candidates.argmin(axis=1)
            value = candidates[grid, take[j]]
        optimum = np.empty(ZONES, dtype=int)
        for j in reversed(range(ZONES)):
            a = take[j, extra]
            optimum[j] = a + 1
            extra -= a
        return optimum, reserve


def _apportion(weights, fleet):
    """Hamilton's method on the mobile stock, breaking ties in zone order."""
    quota = (fleet - ZONES) * weights / weights.sum(axis=1, keepdims=True)
    whole = np.floor(quota).astype(int)
    order = np.argsort(whole - quota, axis=1, kind="stable")
    missing = fleet - ZONES - whole.sum(axis=1)
    i, k = np.where(np.arange(ZONES) < missing[:, None])
    whole[i, order[i, k]] += 1
    return whole + 1


def _neighbors(row):
    """Feasible single stock transfers and single reserve changes."""
    n, r = row[:24], row[24:48]
    donor, recipient = np.where((n[:, None] > 1) & ~np.eye(ZONES, dtype=bool))
    swaps = np.tile(row, (len(donor), 1))
    k = np.arange(len(swaps))
    swaps[k, donor] -= 1
    swaps[k, recipient] += 1
    swaps[k, ZONES + donor] = np.minimum(r[donor], n[donor] - 1)
    changes = np.tile(row, (2 * ZONES, 1))
    changes[np.arange(48), 24 + np.arange(48) % 24] += np.repeat((-1, 1), 24)
    legal = np.all((changes[:, 24:48] >= 0) & (changes[:, 24:48] <= n), axis=1)
    return swaps, changes[legal]


def _menu(proxy, origin_id):
    """Generate four equally sized families. Deduplication preserves first occurrence."""
    gen = rng("p4v2", "ems", origin_id, 0, "menu")
    optimal, reserve = proxy.solve()
    zones = np.arange(ZONES)
    incumbent = np.r_[optimal, reserve[zones, optimal], 1]
    swaps, _ = _neighbors(incumbent)
    neighbor = swaps[proxy.score(swaps).argmin()]
    nominal = _apportion(proxy.weight[None], proxy.fleet)[0]
    status_quo = np.r_[nominal, np.zeros(ZONES, dtype=int), 2]
    seen = {row.tobytes() for row in (incumbent, neighbor, status_quo)}
    blocks = [[incumbent], [status_quo], [neighbor], []]

    def fill(family, candidates):
        for row in candidates:
            key = row.tobytes()
            if key not in seen:
                blocks[family].append(row)
                seen.add(key)
                if len(blocks[family]) == BLOCK:
                    return

    # Rank a fixed stream of nearby stock allocations with optimized reserves.
    # Allow randomized reserves in replenishment batches for very small fleets.
    for batch in range(32):
        n = _apportion(optimal * gen.lognormal(0, .35, (3 * BLOCK, ZONES)), proxy.fleet)
        r = gen.integers(n + 1) if batch else reserve[zones, n]
        candidates = np.column_stack((n, r, np.ones(len(n), dtype=int)))
        fill(0, candidates[np.argsort(proxy.score(candidates), kind="stable")])
        if len(blocks[0]) == BLOCK:
            break

    for family in (1, 3):
        for _ in range(32):
            if family == 1:
                weights = proxy.weight * gen.lognormal(0, .3, (BLOCK, ZONES))
            else:
                # Latin hypercube transformed to exponential spacings on the simplex.
                u = (gen.random((BLOCK, ZONES)).argsort(axis=0) + .5) / BLOCK
                weights = -np.log(u)
            n = _apportion(weights, proxy.fleet)
            r = gen.binomial(n, .2) if family == 1 else gen.integers(n + 1)
            fill(family, np.column_stack((n, r, gen.integers(1, 4, BLOCK))))
            if len(blocks[family]) == BLOCK:
                break

    for row in blocks[0]:
        swaps, changes = _neighbors(row)
        candidates = np.vstack((swaps, changes))
        fill(2, candidates[np.argsort(proxy.score(candidates), kind="stable")])
        if len(blocks[2]) == BLOCK:
            break
    if any(len(block) != BLOCK for block in blocks):
        raise ValueError("unable to fill all four distinct EMS policy families")
    return np.vstack(blocks).astype(np.int32)


def _global_features(proxy, n, r, trigger, slack):
    """Network coverage by independent unit availability, including spillover."""
    _, none, one = proxy.availability(n, r)
    # Integrate the first two idle-unit ETA survival functions over sorted
    # directed distances. No available car incurs a further override interval.
    # A zone gather returns contiguous policy columns. Match this layout
    # throughout all 24 updates, then restore row-major reductions below.
    none, one = np.asfortranarray(none), np.asfortranarray(one)
    nearest, second = np.zeros(n.shape, order="F"), np.zeros(n.shape, order="F")
    eight, twelve = np.zeros(n.shape, order="F"), np.zeros(n.shape, order="F")
    p0, p1 = np.ones(n.shape, order="F"), np.zeros(n.shape, order="F")
    prev = 0.
    for zone in proxy.travel.argsort(axis=0, kind="stable"):
        eta = proxy.travel[zone, np.arange(ZONES)]
        q0, q1 = none[:, zone], one[:, zone]
        nearest += p0 * (eta - prev)
        second += (p0 + p1) * (eta - prev)
        # Conditional on the first available zone, integrate its on-scene
        # delay over the empirical incident residual law from Q1–Q3.
        first = p0 * (1 - q0)
        for target, seconds in ((eight, 480), (twelve, 720)):
            below = np.searchsorted(proxy.residuals, seconds / eta, side="right")
            target += first * (1 - below / len(proxy.residuals))
        p1 = p1 * q0 + p0 * q1
        p0 *= q0
        prev = eta
    nearest += 600 * p0
    second += 600 * (p0 + p1)
    deficits = np.maximum(-np.partition(slack, 1, axis=1)[:, :2], 0.)
    cross = (proxy.travel <= 720) & ~np.eye(ZONES, dtype=bool)
    # Weight uncovered demand by priority mix. The planning windows are
    # eight minutes for high priority and twelve for ordinary incidents.
    high = proxy.weight * proxy.high
    ordinary = proxy.weight * (1 - proxy.high)
    nearest, second, eight, twelve, none, p0 = map(
        np.ascontiguousarray, (nearest, second, eight, twelve, none, p0))
    return np.column_stack((
        nearest @ proxy.weight, second @ proxy.weight,
        (eight + p0) @ high / high.sum(), (twelve + p0) @ ordinary / ordinary.sum(),
        deficits, (1 - none) @ (cross @ proxy.weight), trigger))


def _raw(proxy, links, rows):
    n, r, trigger = rows[:, :24], rows[:, 24:48], rows[:, 48]
    slack = n - proxy.weight * proxy.fleet
    i, j = np.asarray(links).T
    return np.column_stack((slack, r / n, slack[:, i] * slack[:, j],
                            _global_features(proxy, n, r, trigger, slack)))


def feature_names(links):
    return (tuple(f"slack_{i:02d}" for i in range(ZONES))
            + tuple(f"reserve_{i:02d}" for i in range(ZONES))
            + tuple(f"corridor_{i:02d}_{j:02d}" for i, j in links) + GLOBALS)


def _residualize(raw, links, coefficients=None):
    x = raw.copy()
    fits = []
    for k, (i, j) in enumerate(links):
        design = np.column_stack((np.ones(len(x)), raw[:, i], raw[:, j]))
        if coefficients is None:
            if np.linalg.cond(design) > 1e6:
                raise ValueError("ill-conditioned corridor parents in 2021 reference")
            beta = np.linalg.lstsq(design, raw[:, 48+k], rcond=1e-6)[0]
        else:
            beta = coefficients[k]
        x[:, 48+k] -= design @ beta
        fits.append(beta)
    return x, np.array(fits)


def _retain(x):
    """Deterministic prefix QR. Skip a column if its addition breaks a guard."""
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    active = np.flatnonzero((np.ptp(x, axis=0) > 0)
                            & (scale >= 1e-6 * np.sqrt(np.mean(x*x, axis=0))))
    while len(active):
        r = np.linalg.qr((x[:, active] - center[active]) / scale[active], mode="r")
        # A full-rank prefix has relative residual |R_jj| / sqrt(menu size).
        weak = abs(r.diagonal()) < 1e-6 * np.sqrt(len(x))
        if not weak.any() and np.linalg.cond(r) <= 1e6:
            return active, center[active], scale[active]
        reject = next(j for j in range(len(active))
                      if weak[j] or np.linalg.cond(r[:j+1, :j+1]) > 1e6)
        active = np.delete(active, reject)
    raise ValueError("no supported EMS features")


@dataclass(frozen=True)
class FeatureReference:
    links: tuple[tuple[int, int], ...]
    coefficients: np.ndarray
    keep: np.ndarray
    center: np.ndarray
    scale: np.ndarray

    @property
    def names(self):
        names = feature_names(self.links)
        return tuple(names[i] for i in self.keep)

    def transform(self, raw):
        x, _ = _residualize(raw, self.links, self.coefficients)
        return (x[:, self.keep] - self.center) / self.scale


def fit_reference(data: EMSData) -> FeatureReference:
    """Fit once using the source calibration period, never target menus or outcomes."""
    proxy = CoverageProxy(data, data.workload, data.fleet)
    with _one_thread(), np.errstate(under="ignore"):
        raw = _raw(proxy, data.corridors, _menu(proxy, "2021-Q1-Q3"))
        x, coefficients = _residualize(raw, data.corridors)
        keep, center, scale = _retain(x)
    for a in (coefficients, keep, center, scale):
        a.flags.writeable = False
    return FeatureReference(data.corridors, coefficients, keep, center, scale)


def _diagnostics(features, reference):
    x = features - features.mean(axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    rank = int(np.sum(s >= s[0] * 1e-6))
    mass = s**2 / np.sum(s**2)
    raw_names, kept = feature_names(reference.links), set(reference.names)
    return {
        "raw_count": len(raw_names), "rank": rank,
        "dropped": [name for name in raw_names if name not in kept],
        "condition_number": float(s[0] / s[-1]) if s[-1] else None,
        "singular_values": s.tolist(), "effective_dimension": float(1 / (mass @ mass)),
        "max_leverage": float(np.max((u[:, :rank] ** 2).sum(axis=1)) + 1 / len(x)),
    }


def build_context(data: EMSData, origin_id: str, *, fleet: int | None = None,
                  reference: FeatureReference | None = None) -> OperationalContext:
    year = date.fromisoformat(origin_id).year
    guard_year(year)
    split = "source" if year <= 2022 else "dev"
    library = data.library(origin_id)
    if reference is None:
        reference = fit_reference(data)
    if reference.links != data.corridors:
        raise ValueError("feature reference belongs to a different corridor graph")
    proxy = CoverageProxy(data, library.workload, data.fleet if fleet is None else fleet)
    with _one_thread(), np.errstate(under="ignore"):
        rows = _menu(proxy, origin_id)
        scores = proxy.score(rows)
        features = reference.transform(_raw(proxy, data.corridors, rows))
        diagnostics = _diagnostics(features, reference)
    names = reference.names
    groups = {}
    for i, j in data.corridors:
        left, right = f"slack_{i:02d}", f"slack_{j:02d}"
        if left in names and right in names:
            a, b = names.index(left), names.index(right)
            groups.setdefault(a, {a}).add(b)
            groups.setdefault(b, {b}).add(a)
    meta = {
        "feature_groups": tuple(tuple(sorted(g)) for g in groups.values()),
        "stock": rows[:, :24].copy(), "reserve": rows[:, 24:48].copy(),
        "trigger": rows[:, 48].copy(), "fleet": proxy.fleet,
        # Never expose later monthly QA totals to an earlier decision.
        "model": replace(data, days={d.date: d for d in library.days}, audit={},
                         staged_directory=None),
        "library": library,
        "family": np.repeat(FAMILIES, BLOCK), "links": data.corridors,
        "status_quo_idx": BLOCK, "mandatory_indices": (BLOCK,), "neighbor_idx": 2*BLOCK,
        "reference": reference, "diagnostics": diagnostics,
    }
    return OperationalContext(origin_id, split, MENU_SIZE, features, names, scores,
                              tuple(names.index(name) for name in ANCHORS), meta)
