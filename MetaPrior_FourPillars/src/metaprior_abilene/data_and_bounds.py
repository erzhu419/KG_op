"""Source custody, exact congestion bounds and causal Abilene routing policies."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import tarfile
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from metaprior_sivar.metrics import cvar

ARCHIVE = "directed-abilene-zhang-5min-over-6months-ALL.tgz"
CUTOFF = int(datetime(2004, 6, 15, tzinfo=timezone.utc).timestamp())
HISTORY = 96
BLOCK = 64
MAX_CHANGES = 16


def iso(timestamp):
    return datetime.fromtimestamp(int(timestamp), timezone.utc).isoformat(timespec="seconds")


def require_source(timestamps):
    """All timestamps are UTC seconds. The reserve boundary itself is sealed."""
    if np.any(np.asarray(timestamps) >= CUTOFF):
        raise PermissionError("Abilene future reserve is sealed from 2004-06-15 inclusive")


def read_topology(path):
    """Read only native NODES and installed LINKS. Stop at the final closure."""
    names, links = [], []
    section = None
    with Path(path).open("rb") as stream:
        for line in stream:
            fields = line.split()
            if not fields or fields[0].startswith(b"#"):
                continue
            if section is None:
                if fields[0] in (b"NODES", b"LINKS"):
                    section = fields[0]
                elif fields[0] == b"DEMANDS":
                    raise ValueError("missing topology sections")
            elif fields[0] == b")":
                if section == b"LINKS":
                    break
                section = None
            elif section == b"NODES":
                names.append(fields[0].decode())
            else:
                links.append((fields[2].decode(), fields[3].decode(), float(fields[5])))
        else:
            raise ValueError("incomplete topology")
    index = {name: i for i, name in enumerate(names)}
    if len(index) != len(names) or not links:
        raise ValueError("invalid topology")
    cap = np.zeros((len(names), len(names)))
    for u, v, capacity in links:
        i, j = index[u], index[v]
        if i == j or cap[i, j] or not (0 < capacity < np.inf):
            raise ValueError("invalid or duplicate installed link")
        cap[i, j] = cap[j, i] = capacity
    return tuple(names), cap


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def contiguous_runs(timestamps):
    """Yield slices of consecutive five-minute samples, rejecting broken clocks."""
    times = np.asarray(timestamps)
    if not len(times):
        return
    steps = np.diff(times)
    if np.any(steps <= 0) or np.any(steps % 300):
        raise ValueError("timestamps must strictly increase on the five-minute grid")
    start = 0
    for stop in np.flatnonzero(steps > 300) + 1:
        yield slice(start, int(stop))
        start = int(stop)
    yield slice(start, len(times))


def gap_intervals(timestamps):
    """Half-open intervals of missing observations, including metadata-only gaps."""
    return [(int(timestamps[r.start - 1]) + 300, int(timestamps[r.start]))
            for r in contiguous_runs(timestamps) if r.start]


def verify_outages(readme, gaps):
    dates = re.findall(r"^\s*(\d\d\.\d\d\.2004)(?: +\.\.\. +(\d\d\.\d\d\.2004))? *$",
                       Path(readme).read_text(), re.MULTILINE)
    if len(dates) != 4:
        raise ValueError("expected four documented outages in abilene-rm.txt")

    def midnight(day):
        return int(datetime.strptime(day, "%d.%m.%Y").replace(tzinfo=timezone.utc).timestamp())

    for first, last in dates:
        if not any(a <= midnight(first) and midnight(last or first) + 86400 <= b
                   for a, b in gaps):
            raise ValueError(f"outage beginning {first} is not covered by archive gaps")


def _source_matrix(xml, index, timestamp):
    require_source(timestamp)
    matrix = np.zeros((len(index), len(index)))
    demands = ET.fromstring(xml).find("{*}demands")
    if demands is None:
        raise ValueError("missing demands in XML")
    for od in demands:
        # The three fields are in schema order. Missing OD elements mean zero.
        source, target, value = od
        if not (source.tag.endswith("source") and target.tag.endswith("target")
                and value.tag.endswith("demandValue")):
            raise ValueError("unexpected demand schema")
        i, j = index[source.text.strip()], index[target.text.strip()]
        if i == j or matrix[i, j]:
            raise ValueError("duplicate or loop demand")
        matrix[i, j] = float(value.text)
    return matrix


def _read_archive(path, names):
    index = {name: i for i, name in enumerate(names)}
    timeline, source = [], []
    # Only timestamp metadata is inspected for sealed members. Archive order
    # is not chronological, so sort on XML time, independently of file names.
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".xml"):
                continue
            stream = archive.extractfile(member)
            header = stream.read(512)
            match = re.search(rb"<time>\s*(\d{8}-\d{4})\s*</time>", header)
            if not match:
                raise ValueError(f"missing XML timestamp in {member.name}")
            stamp = datetime.strptime(match[1].decode(), "%Y%m%d-%H%M")
            timestamp = int(stamp.replace(tzinfo=timezone.utc).timestamp())
            timeline.append(timestamp)
            if timestamp < CUTOFF:
                source.append((timestamp, _source_matrix(header + stream.read(), index, timestamp)))
    times = np.sort(np.asarray(timeline, dtype=np.int64))
    gap_intervals(times)  # also detects duplicates before writing any cache
    source.sort(key=lambda pair: pair[0])
    return times, np.stack([matrix for _, matrix in source])


@dataclass(frozen=True)
class SourceData:
    node_names: tuple[str, ...]
    cap_matrix: np.ndarray
    timestamps_epoch_s: np.ndarray
    demands: np.ndarray
    total_matrices: int
    gaps: list
    sha256: dict

    def at(self, timestamp):
        require_source(timestamp)
        i = self.timestamps_epoch_s.searchsorted(timestamp)
        if i == len(self.demands) or self.timestamps_epoch_s[i] != timestamp:
            raise KeyError(timestamp)
        return self.demands[i]


def load_source(data_dir):
    """Hash raw input bytes, caching source values and full clock metadata only."""
    root = Path(data_dir)
    names, cap = read_topology(root / "abilene.txt")
    hashes = {name: _sha256(root / name) for name in ("abilene.txt", ARCHIVE)}
    key = hashlib.sha256("".join(hashes.values()).encode()).hexdigest()[:16]
    cache = root / ".cache" / f"abilene_parsed_{key}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            times = saved["archive_timestamps_epoch_s"]
            stamps, matrices = saved["timestamps_epoch_s"], saved["demands"]
            if tuple(saved["node_names"]) != names or not np.array_equal(stamps, times[times < CUTOFF]):
                raise ValueError("inconsistent source cache")
    else:
        cache.parent.mkdir(exist_ok=True)
        times, matrices = _read_archive(root / ARCHIVE, names)
        stamps = times[times < CUTOFF]
    require_source(stamps)
    if matrices.shape != (len(stamps), len(names), len(names)) or not (
            np.isfinite(matrices).all() and matrices.min() >= 0):
        raise ValueError("invalid source demand data")
    gaps = gap_intervals(times)
    if not cache.exists():
        # Uncompressed NPZ for fast reload. Publish only a complete cache.
        with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
            np.savez(tmp, node_names=names, timestamps_epoch_s=stamps,
                     archive_timestamps_epoch_s=times, demands=matrices)
        Path(tmp.name).replace(cache)
    return SourceData(names, cap, stamps, matrices, len(times), gaps, hashes)


def epoch_runs(timestamps, matrices):
    """Group from each run start, dropping only incomplete trailing triples."""
    require_source(timestamps)
    if len(timestamps) != len(matrices):
        raise ValueError("mismatched timestamps and matrices")
    for run in contiguous_runs(timestamps):
        stop = run.stop - (run.stop - run.start) % 3
        if stop > run.start:
            rows = matrices[run.start:stop]
            yield timestamps[run.start:stop:3], rows.reshape(-1, 3, *rows.shape[1:])


def blocks(length, start=0):
    """Called separately within each run, with start=HISTORY for scored blocks."""
    for i in range(start, length - BLOCK + 1, BLOCK):
        yield slice(i, i + BLOCK)


@lru_cache(maxsize=8)
def _cut_weights(n, cap_bytes):
    cap = np.frombuffer(cap_bytes, float).reshape(n, n)
    inside = ((np.arange(1, 2**n - 1)[:, None] >> np.arange(n)) & 1).astype(float)
    crossing = (inside[:, :, None] * (1 - inside[:, None, :])).reshape(len(inside), -1)
    capacity = crossing @ cap.ravel()
    if (capacity <= 0).any():
        raise ValueError("disconnected network")
    return crossing / capacity[:, None]


def cut_lower_bound(D_batch, cap_matrix):
    """All directed cuts, including both orientations even for shared capacity."""
    cap = np.asarray(cap_matrix, float)
    demands = np.asarray(D_batch, float)
    weights = _cut_weights(len(cap), cap.tobytes())
    flat = demands.reshape(-1, cap.size)
    result = np.empty(len(flat))
    # Chunk to avoid materializing a T x 4094 array for the entire archive.
    for i in range(0, len(flat), 256):
        ratios = np.einsum("ti,ci->tc", flat[i:i+256], weights, optimize=True)
        result[i:i+256] = ratios.max(axis=1)
    return result.reshape(demands.shape[:-2])


def _resources(cap, model):
    """Map arcs in row-major order to directed arcs or shared physical links."""
    if model not in ("directed", "undirected"):
        raise ValueError("unknown capacity model")
    if not np.array_equal(cap, cap.T) or np.any(np.diag(cap)) or np.any(cap < 0):
        raise ValueError("expected symmetric installed link capacities")
    u, v = np.nonzero(cap if model == "directed" else np.triu(cap))
    resource = np.full(cap.shape, -1)
    resource[u, v] = np.arange(len(u))
    if model == "undirected":
        resource[v, u] = resource[u, v]
    return resource, cap[u, v]


# The CLI sets the HiGHS thread count explicitly before any solver invocation.
LP_OPTIONS = {"presolve": False, "primal_feasibility_tolerance": 1e-9,
              "dual_feasibility_tolerance": 1e-9}


def _solve(c, A_ub, b_ub, A_eq, b_eq):
    result = linprog(c, A_ub, b_ub, A_eq, b_eq, method="highs", options=LP_OPTIONS)
    if result.status == 4:  # Retry numerical difficulties with presolve.
        result = linprog(c, A_ub, b_ub, A_eq, b_eq, method="highs",
                         options={**LP_OPTIONS, "presolve": True})
    if not result.success:
        raise RuntimeError(f"min-congestion LP failed: {result.message}")
    return result


class SourceLP:
    """One flow per source. Decomposing it into sink paths recovers OD flows."""

    def __init__(self, cap, model):
        n = len(cap)
        resource, capacities = _resources(cap, model)
        u, v = np.nonzero(cap)
        incidence = (np.eye(n)[u] - np.eye(n)[v]).T
        capacity_use = np.eye(len(capacities))[resource[u, v]].T
        self.A_eq = sparse.hstack([sparse.kron(sparse.eye(n), incidence),
                                   np.zeros((n*n, 1))], format="csc")
        self.A_ub = sparse.csc_matrix(np.column_stack([
            np.tile(capacity_use, n), -capacities]))
        self.b_ub = np.zeros(len(capacities))
        self.c = np.r_[np.zeros(n * len(u)), 1.]

    def solve(self, D):
        rhs = -np.asarray(D, float)
        np.fill_diagonal(rhs, 0)
        np.fill_diagonal(rhs, -rhs.sum(axis=1))
        return _solve(self.c, self.A_ub, self.b_ub, self.A_eq, rhs.ravel()).fun


def mcf_lp_lower_bound(D, cap_matrix, model="directed"):
    return SourceLP(np.asarray(cap_matrix, float), model).solve(D)


def _all_paths(cap):
    # Enumeration is tractable on this graph (cycle rank four).
    neighbors = [np.flatnonzero(row).tolist() for row in cap]
    by_od = {(i, j): [] for i in range(len(cap)) for j in range(len(cap)) if i != j}

    def visit(path):
        for v in neighbors[path[-1]]:
            if v not in path:
                extension = (*path, v)
                by_od[path[0], v].append(extension)
                visit(extension)

    for i in range(len(cap)):
        visit((i,))
    for paths in by_od.values():
        if not paths:
            raise ValueError("disconnected network")
        paths.sort(key=lambda path: (len(path), path))
    return by_od


class Paths:
    """Resource incidence columns grouped by row-major OD, then hops and nodes."""

    def __init__(self, cap, model, stretch=None):
        resource, self.capacities = _resources(cap, model)
        by_od = _all_paths(cap)
        self.od = tuple(np.array(x) for x in zip(*by_od))
        self.nodes = []
        first, owner = [], []
        for i, paths in enumerate(by_od.values()):
            first.append(len(owner))
            for path in paths:
                if stretch is None or len(path) <= len(paths[0]) + stretch:
                    self.nodes.append(path)
                    owner.append(i)
        self.owner = np.array(owner)
        self.min_hop = np.array(first)
        self.incidence = np.zeros((len(self.capacities), len(owner)))
        for j, path in enumerate(self.nodes):
            self.incidence[resource[path[:-1], path[1:]], j] = 1
        costs = (self.capacities.max() / self.capacities) @ self.incidence
        stops = [*first[1:], len(owner)]
        self.inv_cap = np.array([a + costs[a:b].argmin() for a, b in zip(first, stops)])

    def od_demands(self, matrices):
        return matrices[..., self.od[0], self.od[1]]


class PathLP:
    """One simplex of path fractions per OD, shared across input intervals.

    Nonnegative edge loads allow cycle deletion, so all simple paths suffice
    for the unrestricted bound. The rounded proxy uses its own limited menu.
    """

    def __init__(self, paths, intervals):
        self.paths = paths
        self.intervals = intervals
        size = len(paths.owner)
        n_od = len(paths.min_hop)
        self.A_eq = sparse.csc_matrix((np.ones(size), (paths.owner, np.arange(size))),
                                      shape=(n_od, size + 1))
        self.b_eq = np.ones(n_od)
        # Reuse CSC indexing. Each nonzero in a path column is that OD's
        # demand in the corresponding interval. The lambda column is fixed.
        limits = np.tile(paths.capacities, intervals)
        self.A_ub = sparse.csc_matrix(np.column_stack([
            np.tile(paths.incidence, (intervals, 1)), -limits]))
        self.b_ub = np.zeros(len(limits))
        self.c = np.r_[np.zeros(size), 1.]
        count = self.A_ub.indptr[-2]
        interval = self.A_ub.indices[:count] // len(paths.capacities)
        owner = np.repeat(paths.owner, np.diff(self.A_ub.indptr[:-1]))
        self.coefficients = interval * n_od + owner

    def optimize(self, d):
        if d.shape != (self.intervals, len(self.b_eq)):
            raise ValueError("incorrect number of intervals or ODs")
        self.A_ub.data[:len(self.coefficients)] = d.ravel()[self.coefficients]
        return _solve(self.c, self.A_ub, self.b_ub, self.A_eq, self.b_eq)


class ConstantLP(PathLP):
    def __init__(self, cap, model, stretch=None):
        super().__init__(Paths(cap, model, stretch), 3)

    def solve(self, epoch):
        return self.optimize(self.paths.od_demands(epoch)).fun


def constant_lp_lower_bound(epoch, cap_matrix, model="directed"):
    return ConstantLP(np.asarray(cap_matrix, float), model).solve(epoch)


def epoch_bounds(epochs, cap, model):
    """Solve every five-minute source LP, including the lookback epochs."""
    cuts = cut_lower_bound(epochs, cap)
    lp = SourceLP(cap, model)
    restricted = ConstantLP(cap, model, stretch=1)
    full = ConstantLP(cap, model)
    adaptive = np.empty_like(cuts)
    fixed = np.empty(len(epochs))
    certified = 0
    for i, epoch in enumerate(epochs):
        adaptive[i] = [lp.solve(d) for d in epoch]
        lower = adaptive[i].max()
        # A feasible common routing attaining the adaptive optimum proves
        # optimality even over unrestricted paths. Otherwise solve all paths.
        upper = restricted.solve(epoch)
        if abs(upper - lower) <= 1e-12:
            fixed[i] = lower
            certified += 1
        else:
            fixed[i] = full.solve(epoch)
    if (np.any(cuts > adaptive + 1e-9) or
            np.any(adaptive.max(axis=1) > fixed + 1e-9)):
        raise ArithmeticError("cut / LP / fixed LP order violation")
    # An unsplittable OD must put its full rate on at least one link.
    # Even the widest link therefore incurs at least D_st / max(C).
    # Intersect this floor with the fixed LP pointwise, before taking RU.
    largest_od = full.paths.od_demands(epochs).max(axis=(1, 2))
    unsplittable = np.maximum(fixed, largest_od / cap.max())
    return {"cut": cuts.max(axis=1), "lp": adaptive.max(axis=1),
            "lp_const": fixed, "unsplittable": unsplittable}, certified


PROXIES = ("ospf_min_hop", "ospf_inv_cap", "causal_last_epoch_greedy",
           "causal_trailing_mean_greedy", "causal_trailing_p95_greedy",
           "causal_trailing_cvar_greedy", "causal_last_epoch_greedy_chg16",
           "causal_trailing_cvar_greedy_chg16")
CANDIDATES = ("recent_hour_chg16", "last_p95_blend_chg16")
BOUNDS = ("cut", "lp", "lp_const", "unsplittable")


def _best_cvar_move(loads, delta, demand, tail, score, tol):
    """Lazy steepest descent using the old five tail atoms as a lower bound."""
    slots = (tail[:, None] * 3 + np.arange(3)).ravel()
    trial = loads[:, slots] + delta[:, :, None] * demand[:, None, slots]
    peaks = trial.max(axis=1).reshape(-1, 5, 3).max(axis=2)
    z = peaks.min(axis=1)
    lower = z + (peaks - z[:, None]).sum(axis=1) / (.05 * HISTORY)
    best = None
    threshold = score - tol
    for i in lower.argsort(kind="stable"):
        if lower[i] > score + tol:
            break
        # The tail can change. Only an exact full-history score can win.
        trial = loads + delta[i, :, None] * demand[i]
        peaks = trial.max(axis=0).reshape(HISTORY, 3).max(axis=1)
        value = cvar(peaks, tau=.05)
        if value < threshold and (best is None or value < score - tol or
                                  (abs(value-score) <= tol and i < best)):
            score, best = value, i
    return best


class Routing:
    """A route assigns one global path index to each OD."""

    def __init__(self, cap, model):
        p = self.paths = Paths(cap, model, stretch=2)
        self.forecast_lp = PathLP(p, 1)
        self.columns = sparse.csc_matrix(p.incidence)
        # Keep a dense transpose for batched single-OD differences.
        self.use = np.ascontiguousarray(p.incidence.T)
        self.rates = self.use / p.capacities
        self.by_arc = [np.flatnonzero(col == 0) for col in p.incidence]

    def peak(self, route, observed):
        """Multiply the same binary routing matrix by every observed row."""
        routing = self.columns[:, route]
        return float(((routing @ observed.T) / self.paths.capacities[:, None]).max())

    def greedy(self, observed, previous=None, *, initial=None):
        """Steepest feasible single-OD descent. Rows are past samples only.

        For a single scenario minimize peak. For 96 epochs minimize exact
        empirical RU across epoch peaks. The previous route, if supplied,
        is the initial route AND the fixed reference for the change budget.
        """
        p = self.paths
        if previous is not None:
            initial = previous
        route = (p.inv_cap if initial is None else initial).copy()
        history = observed.reshape(-1, observed.shape[-1]).T.copy()
        intervals = observed.shape[-2]
        n = history.shape[1] // intervals
        if n != 1 and (n != HISTORY or intervals != 3):
            raise ValueError("expected a single peak scenario or 96 past epochs")
        while True:
            loads = self.rates[route].T @ history
            # A strict improvement must remove traffic on a maximizing arc
            # of at least one member of the old RU tail. Keeping every such
            # peak unchanged or higher cannot decrease the tail mean.
            if n == 1:
                arc = loads.argmax() // intervals
                score = loads.max()
                options = self.by_arc[arc]
                options = options[self.use[route[p.owner[options]], arc] > 0]
            else:
                per_slot = loads.max(axis=0).reshape(n, intervals)
                peaks = per_slot.max(axis=1)
                tail = np.argpartition(peaks, -5)[-5:]  # .05 * 96 = 4.8
                slots = tail * intervals + per_slot[tail].argmax(axis=1)
                arcs = np.unique(loads[:, slots].argmax(axis=0))
                score = cvar(peaks, tau=.05)
                removed = self.use[route][:, arcs][p.owner] > self.use[:, arcs]
                options = np.flatnonzero(removed.any(axis=1))
            if previous is not None:
                changed = route != previous
                if changed.sum() >= MAX_CHANGES:
                    options = options[changed[p.owner[options]]]
            if not len(options):
                return route
            od = p.owner[options]
            delta = self.rates[options] - self.rates[route[od]]
            tol = 1e-13 * score
            if n == 1:
                trials = loads + delta[:, :, None] * history[od, None, :]
                scores = trials.max(axis=(1, 2))
                best = scores.argmin()
                if scores[best] >= score - tol:
                    return route
            else:
                best = _best_cvar_move(loads, delta, history[od], tail, score, tol)
                if best is None:
                    return route
            path = options[best]
            route[p.owner[path]] = path

    def forecast_route(self, forecast):
        """Round to largest path fraction per OD. Break ties by path order.

        Use the better of two local optima on the forecast only. The inverse
        capacity start is also the fallback for ties and zero-demand ODs.
        """
        p = self.paths
        fractions = self.forecast_lp.optimize(forecast).x[:-1]
        largest = np.maximum.reduceat(fractions, p.min_hop)
        winners = np.flatnonzero(fractions == largest[p.owner])
        rounded = winners[np.r_[True, np.diff(p.owner[winners]) != 0]]
        rounded = np.where(forecast[0] > 0, rounded, p.inv_cap)
        a = self.greedy(forecast)
        b = self.greedy(forecast, initial=rounded)
        return b if self.peak(b, forecast) < self.peak(a, forecast) else a

    def decide(self, past, previous):
        if past.shape != (HISTORY, 3, len(self.paths.min_hop)):
            raise ValueError("expected 96 complete prior epochs")
        rows = past.reshape(-1, past.shape[-1])
        p95 = np.percentile(rows, 95, axis=0, keepdims=True)
        return {
            "ospf_min_hop": self.paths.min_hop,
            "ospf_inv_cap": self.paths.inv_cap,
            "causal_last_epoch_greedy": self.greedy(past[-1]),
            "causal_trailing_mean_greedy": self.forecast_route(rows.mean(axis=0, keepdims=True)),
            "causal_trailing_p95_greedy": self.forecast_route(p95),
            "causal_trailing_cvar_greedy": self.greedy(past),
            "causal_last_epoch_greedy_chg16": self.greedy(past[-1], previous[PROXIES[6]]),
            "causal_trailing_cvar_greedy_chg16": self.greedy(past, previous[PROXIES[7]]),
            "recent_hour_chg16": self.greedy(rows[-12:], previous[CANDIDATES[0]]),
            "last_p95_blend_chg16": self.greedy((past[-1] + p95) / 2, previous[CANDIDATES[1]]),
        }

    def evaluate_run(self, epochs):
        """Reset at gaps, carry state across block boundaries. No lookahead."""
        rows = self.paths.od_demands(epochs)
        previous = dict.fromkeys(PROXIES + CANDIDATES, self.paths.inv_cap)
        peaks = {k: np.empty(len(rows) - HISTORY) for k in previous}
        changes = {k: np.empty(len(rows) - HISTORY, int) for k in previous}
        for i in range(len(rows) - HISTORY):
            decisions = self.decide(rows[i:i + HISTORY], previous)
            for name, route in decisions.items():
                count = np.count_nonzero(route != previous[name])
                if name.endswith("_chg16") and count > MAX_CHANGES:
                    raise ArithmeticError("route-change budget exceeded")
                changes[name][i] = count
                peaks[name][i] = self.peak(route, rows[i + HISTORY])
            previous = decisions
        return peaks, changes
