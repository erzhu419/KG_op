"""Paired complete-shift EMS evaluation.

The only random inputs to the C and Python kernels are precomputed tables.
A day is sorted by elapsed arrival time then CAD id. Its row is the immutable
incident index. Within an origin and replication the table coordinates are
(incident, draw type) and (hour from warm-up start, physical corridor). A
policy cannot consume the next incident's random numbers by dispatching first.

Idle relocations and returns follow a two-endpoint road approximation. En
route, dispatch can proceed via the destination or turn back to the departure
endpoint, paying elapsed travel and the chosen access leg. Initial segments
are served in ascending order, FCFS within segment. A queued ordinary call
becomes reserve-exempt exactly 600 seconds from creation. All clocks are in
seconds. The transport draw includes the trip to the receiving node. Offload
and recovery are additional. Idling vehicles are eligible for diversion.
"""
from __future__ import annotations

import ctypes
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from hashlib import sha256
from heapq import heappop, heappush
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from time import perf_counter
import warnings
from zoneinfo import ZoneInfo

import numpy as np

from metaprior_sivar.streams import rng
from metaprior_sivar.types import EvalBatchResult, OperationalContext
from .data_custodian import SHIFT, guard_year

_Z = 24
_STATS = ("ordinary_delay", "relocations", "spillovers", "fingerprint",
          "warm_busy", "warm_queue", "warm_fingerprint", "reserve_overrides",
          "offloads", "offload_wait", "diversions", "queue_peak", "drain_end",
          "dispatch_count", "travel_seconds")


@lru_cache(maxsize=1)
def _compiled():
    """Cache per compiler/architecture/source, publishing through atomic rename."""
    gcc = shutil.which("gcc")
    if not gcc or os.name != "posix":
        return None
    try:
        import fcntl
        src = Path(__file__).with_name("shift.c")
        flags = ["-std=c99", "-O3", "-ffp-contract=off", "-shared", "-fPIC"]
        version = subprocess.check_output([gcc, "--version"], timeout=10)
        key = sha256(version + platform.machine().encode() + repr(flags).encode()
                     + src.read_bytes()).hexdigest()
        cache = Path(tempfile.gettempdir()) / f"metaprior-ems-{os.getuid()}"
        cache.mkdir(mode=0o700, exist_ok=True)
        info = cache.lstat()
        if cache.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise OSError("unsafe EMS library cache")
        shared = cache / (key + ".so")
        with (cache / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not shared.exists():
                with tempfile.TemporaryDirectory(dir=cache) as temp:
                    out = Path(temp) / "shift.so"
                    subprocess.run([gcc, *flags, src, "-o", out, "-lm"], check=True)
                    os.replace(out, shared)
        lib = ctypes.CDLL(str(shared))
    except (OSError, subprocess.SubprocessError) as exc:
        warnings.warn(f"EMS acceleration unavailable ({exc})", RuntimeWarning)
        return None
    flags = ("C_CONTIGUOUS", "ALIGNED")
    ints = np.ctypeslib.ndpointer(np.int32, flags=flags)
    floats = np.ctypeslib.ndpointer(np.float64, flags=flags)
    lib.simulate_day.argtypes = ([ctypes.c_int] * 5 + [ctypes.c_double] +
                                 [ints, floats, floats, ints, ints, ints, floats, floats])
    lib.simulate_day.restype = ctypes.c_int
    return lib


def c_available():
    return _compiled() is not None


def _reference(req, marks, roads, hospital, capacity, base, policy, aid, recovery):
    """Independent list/heap implementation. Returns None to extend the road clock."""
    req, marks = req.tolist(), marks.tolist()
    hospital, capacity = hospital.tolist(), capacity.tolist()
    base, policy = base.tolist(), policy.tolist()
    active = base
    home = [z for z in range(_Z) for _ in range(base[z])]
    fleet = range(len(home))
    idle = base[:_Z]
    dest = home.copy()
    source = home.copy()
    depart = [0.] * len(home)
    land = [0.] * len(home)
    free = set(fleet)
    servers = [[0.] * n for n in capacity]
    pending, events = [], []
    wait = np.empty(len(req))
    stats = dict.fromkeys(_STATS, 0.)
    cursor = ordinary = 0
    review_at, override = 1800, math.inf

    def move(u, start, end, when):
        duration = 0. if start == end else float(road[start, end])
        source[u], dest[u], depart[u], land[u] = start, end, when, when + duration
        stats["travel_seconds"] += duration

    while cursor < len(req) or pending or events or review_at <= SHIFT:
        now = min(review_at, override, req[cursor][0] if cursor < len(req) else math.inf,
                  events[0][0] if events else math.inf)
        if not math.isfinite(now):
            raise RuntimeError("undrainable queue")
        if now >= len(roads) * 3600:
            return None
        road = roads[int(now / 3600)]
        if now == review_at == SHIFT:
            stats["warm_busy"] = len(events)
            stats["warm_queue"] = len(pending)
            stats["warm_fingerprint"] = stats["fingerprint"]
            active = policy
            need = [policy[z] - home.count(z) for z in range(_Z)]
            for u in fleet:
                old = home[u]
                if need[old] >= 0:
                    continue
                end = min((z for z in range(_Z) if need[z] > 0),
                          key=lambda z: road[old, z])
                home[u] = end
                need[old] += 1
                need[end] -= 1
                if u in free:
                    idle[dest[u]] -= 1
                    idle[end] += 1
                    move(u, dest[u], end, max(SHIFT, land[u]))

        while events and events[0][0] <= now:
            _, i, u, z, offload = heappop(events)
            if offload:
                start = now
                if servers[z]:
                    start = max(now, heappop(servers[z]))
                    heappush(servers[z], start + marks[i][3])
                if req[i][0] >= SHIFT:
                    stats["offloads"] += 1
                    stats["offload_wait"] += start - now
                heappush(events, (start + marks[i][3] + recovery, i, u, z, False))
            else:
                free.add(u)
                move(u, z, home[u], now)
                idle[home[u]] += 1

        while cursor < len(req) and req[cursor][0] <= now:
            pending.append(cursor)
            cursor += 1
        if now >= SHIFT:
            stats["queue_peak"] = max(stats["queue_peak"], len(pending))
        override = math.inf
        for i in sorted(pending, key=lambda j: (req[j][2], j)):
            if not free:
                break
            at, zone, severity = req[i]
            protect = severity > 3 and now < at + 600
            eligible = []
            for u in free:
                z = dest[u]
                if (not aid and home[u] != zone) or (protect and idle[z] <= active[_Z+z]):
                    continue
                access = max(0., land[u] - now)
                eta = access + float(road[z, zone])
                if access > 0:
                    reverse = abs(now - depart[u])
                    alternate = reverse + float(road[source[u], zone])
                    if alternate < eta:
                        eta, access, z = alternate, reverse, source[u]
                eligible.append((eta, u, access, z))
            if not eligible:
                if protect:
                    override = min(override, at + 600)
                continue
            _, u, access, z = min(eligible)
            if land[u] > now:
                stats["travel_seconds"] -= land[u] - now
                if at >= SHIFT:
                    stats["diversions"] += 1
            free.remove(u)
            idle[dest[u]] -= 1
            pending.remove(i)
            travel = access + float(road[z, zone]) * marks[i][0]
            wait[i] = now - at + travel
            stats["travel_seconds"] += travel
            stats["fingerprint"] = (int(stats["fingerprint"])*1009 + (i+1)*481
                                    + u*_Z + z) % 2147483647
            if at >= SHIFT:
                stats["dispatch_count"] += 1
                stats["spillovers"] += int(z != zone)
                if severity > 3:
                    ordinary += 1
                    stats["ordinary_delay"] += wait[i]
                    stats["reserve_overrides"] += int(not protect)
            transport = marks[i][2]
            when = now + travel + marks[i][1] + (transport if transport > 0 else recovery)
            heappush(events, (when, i, u, hospital[zone] if transport > 0 else zone,
                              transport > 0))

        if now == review_at:
            if aid:
                gap = [max(active[_Z+z], (active[z]+3)//4) - idle[z] for z in range(_Z)]
                for z in range(_Z):
                    if gap[z] >= 0:
                        continue
                    vacancies = [k for k in range(_Z) if gap[k] >= active[-1]]
                    donors = [u for u in free if dest[u] == z and land[u] <= now]
                    if not vacancies or not donors:
                        continue
                    target = min(vacancies, key=lambda k: (-gap[k], road[z, k]))
                    move(min(donors), z, target, now)
                    gap[z] += 1
                    gap[target] -= 1
                    idle[z] -= 1
                    idle[target] += 1
                    if now >= SHIFT:
                        stats["relocations"] += 1
            review_at = now + 1800 if now + 1800 < 2 * SHIFT else math.inf
    stats["ordinary_delay"] /= max(ordinary, 1)
    stats["drain_end"] = max(now, max(land))
    return wait, [stats[name] for name in _STATS]


@lru_cache(maxsize=16)
def _corridor_ids(links, travel_bytes):
    """The first link of the shortest directed corridor path shares the shock.

    The physical OD time remains the calibrated road time. Intrazonal routes
    have independent area shocks. Stable k-order breaks path-length ties.
    """
    travel = np.frombuffer(travel_bytes, float).reshape(_Z, _Z)
    distance = np.full_like(travel, np.inf)
    route = np.full(travel.shape, -1, dtype=np.int32)
    np.fill_diagonal(distance, 0.)
    np.fill_diagonal(route, np.arange(_Z) + len(links))
    for i, (a, b) in enumerate(links):
        distance[a, b], distance[b, a] = travel[a, b], travel[b, a]
        route[a, b] = route[b, a] = i
    for k in range(_Z):
        via = distance[:, k, None] + distance[k, :]
        route = np.where(via < distance, route[:, k, None], route)
        distance = np.minimum(distance, via)
    if (route < 0).any():
        raise ValueError("EMS corridor graph is disconnected")
    return route


def _policies(context, indices, factor):
    rows = np.asarray([context.incumbent_idx, *indices])
    if rows.dtype.kind not in "iu" or np.any((rows < 0) | (rows >= context.menu_size)):
        raise IndexError("invalid EMS action")
    md = context.policy_metadata
    a = np.column_stack([md[name][rows] for name in ("stock", "reserve", "trigger")])
    if a.shape != (len(rows), 49) or a.dtype.kind not in "iu" or (a > 10**6).any():
        raise ValueError("expected bounded integer EMS actions")
    a = np.ascontiguousarray(a, np.int32)
    stock, reserve = a[:, :_Z], a[:, _Z:-1]
    fleet = stock.sum(axis=1)
    if ((stock < 1).any() or (reserve < 0).any() or (reserve > stock).any()
            or (a[:, -1] < 1).any() or np.any(fleet != fleet[0])):
        raise ValueError("infeasible or inconsistent EMS actions")
    if factor != 1.:
        # Minimum one per zone, Hamilton rounding on the residual stock.
        units = max(_Z, round(int(fleet[0]) * factor))
        mass = stock - 1 if fleet[0] > _Z else stock
        exact = mass * (float(units - _Z) / mass[0].sum())
        stock[:] = 1 + np.floor(exact)
        order = np.argsort(-(exact % 1.), axis=1, kind="stable")
        for i, deficit in enumerate(units - stock.sum(axis=1)):
            stock[i, order[i, :deficit]] += 1
        np.minimum(reserve, stock, out=reserve)
    return a


def _check_calendar(context, library):
    origin = date.fromisoformat(context.origin_id)
    end = origin - timedelta(days=28)
    start = (end - timedelta(days=335)).isoformat()
    stop = min(end.isoformat(), "2021-09-30") if origin.year == 2021 else end.isoformat()
    if any(not start <= day.date <= stop for day in library.days):
        raise PermissionError("EMS trace unavailable at the forecast origin")


@lru_cache(maxsize=4096)
def _local_hours(day, blocks):
    """Index traffic by civil hour while advancing all events in elapsed time."""
    nyc = ZoneInfo("America/New_York")
    start = datetime.fromisoformat(day).replace(hour=8, tzinfo=nyc).astimezone(timezone.utc)
    warm = start - timedelta(seconds=SHIFT)
    return np.fromiter(((warm + timedelta(hours=i)).astimezone(nyc).hour
                        for i in range(blocks)), int, blocks)


class EMSEvaluator:
    """One shift per policy-key pair. The default reports tagged and weighted loss.

    For ordinary-delay and G0 diagnostics use mode='uniform'. This samples
    the original day law, including shifts with no scored high-priority calls.
    Those shifts have empty RU data and no defined tag (NaN). Never pool this
    diagnostic sample into the size-biased primary risk panels.
    """

    def __init__(self, *, backend="auto", offload_mean=25, unlimited_servers=False,
                 mutual_aid=True, fleet_factor=1.):
        if backend not in {"auto", "c", "python"}:
            raise ValueError("expected auto, c or python")
        if not 0 < offload_mean < 1e4 or not .1 <= fleet_factor <= 2:
            raise ValueError("invalid offload service mean or fleet factor")
        self.lib = None if backend == "python" else _compiled()
        if self.lib is None and backend == "c":
            raise RuntimeError("C99 EMS engine unavailable")
        self.backend = "c" if self.lib is not None else "python"
        self.offload_mean = offload_mean
        self.unlimited_servers = unlimited_servers
        self.mutual_aid = bool(mutual_aid)
        self.fleet_factor = fleet_factor

    def _day(self, req, marks, roads, hospital, capacity, actions, recovery):
        n, count = len(req), len(actions)-1
        wait, stats = np.empty((count, n)), np.empty((count, len(_STATS)))
        if self.lib is not None:
            code = self.lib.simulate_day(n, count, int(actions[0, :_Z].sum()), len(roads),
                                         self.mutual_aid, recovery, req, marks, roads,
                                         hospital, capacity, actions, wait, stats)
            if code == 1:
                return None
            if code:
                raise RuntimeError(f"EMS kernel error {code}")
        else:
            for i, action in enumerate(actions[1:]):
                result = _reference(req, marks, roads, hospital, capacity,
                                    actions[0], action, self.mutual_aid, recovery)
                if result is None:
                    return None
                wait[i], stats[i] = result
        return wait, stats

    def eval_batch(self, context: OperationalContext, policy_indices, scenario_keys,
                   *, mode="scalar_or_weighted", library=None) -> EvalBatchResult:
        start = perf_counter()
        if context.split == "confirmation":
            raise PermissionError("EMS confirmation is sealed")
        guard_year(date.fromisoformat(context.origin_id).year)
        if mode not in {"scalar_or_weighted", "scalar", "weighted", "uniform"}:
            raise ValueError("unknown EMS evaluation mode")
        if library is None:
            library = context.policy_metadata["library"]
        _check_calendar(context, library)
        data = context.policy_metadata["model"]
        actions = _policies(context, policy_indices, self.fleet_factor)
        keys = tuple(map(int, scenario_keys))
        shape = len(actions)-1, len(keys)
        losses = np.empty(shape)
        traces = [[] for _ in range(shape[0])]
        per_call = np.empty((*shape, len(_STATS)))
        aux = {k: np.empty(len(keys), dtype=int) for k in
               ("day_index", "tag_index", "high_count", "ordinary_count")}
        aux.update(backend=self.backend, fallback=library.fallback,
                   effective_days=library.effective_days, sampling=mode)

        travel = np.ascontiguousarray(data.travel_seconds, float)
        if (travel.shape != (_Z, _Z) or data.hour_factor.shape != (_Z,)
                or data.area_factor.shape != (_Z,) or not (travel > 0).all()):
            raise ValueError("invalid EMS travel model")
        route = _corridor_ids(tuple(map(tuple, data.corridors)), travel.tobytes())
        base_time = travel * data.area_factor[None, :]
        hospital = np.ascontiguousarray(data.hospital, np.int32)
        capacity = np.ascontiguousarray(data.servers, np.int32)
        if (hospital.shape != (_Z,) or (hospital < 0).any() or (hospital >= _Z).any()
                or capacity.shape != (_Z,) or (capacity < 0).any() or capacity.sum() > 10**6
                or (capacity[hospital] < 1).any() or data.recovery_seconds < 0):
            raise ValueError("invalid EMS hospital model")
        if self.unlimited_servers:
            capacity = np.zeros_like(capacity)

        days = library.days
        cumulative = np.cumsum(library.probabilities)
        if len(cumulative) != len(days) or not len(days) or not np.isclose(cumulative[-1], 1):
            raise ValueError("invalid marked day library")
        cumulative[-1] = 1.
        # Conditional empirical service distributions. Cache only immutable
        # inputs within this batch. No policy outputs are cached.
        sigma = math.sqrt(math.log1p(.5**2))
        mu = math.log(60. * self.offload_mean) - .5 * sigma**2
        inputs = {}
        for j, key in enumerate(keys):
            gen = rng("Paper4-v2", "ems", context.origin_id, key, "marked-day")
            u, v = gen.random(2)
            idx = int(u * len(days)) if mode == "uniform" else int(cumulative.searchsorted(u, "right"))
            if idx not in inputs:
                d = days[idx]
                req = np.ascontiguousarray(np.column_stack((d.arrival, d.zone, d.severity)), np.int32)
                if (req.shape != (len(d.arrival), 3) or (np.diff(req[:, 0]) < 0).any()
                        or (req < 0).any() or (req[:, 0] >= 2*SHIFT).any()
                        or (req[:, 1] >= _Z).any() or (req[:, 2] < 1).any()
                        or (req[:, 2] > 9).any()):
                    raise ValueError("invalid marked shift")
                high = req[:, 2] <= 3
                scored = req[:, 0] >= SHIFT
                inputs[idx] = req, high, scored & high, int(np.count_nonzero(scored & ~high))
            req, high, selected, ordinary = inputs[idx]
            n = len(req)
            count = int(selected.sum())
            tag = int(v * count) if count else -1
            if not count and mode != "uniform":
                raise ValueError("zero-count day has positive size-biased mass")
            aux["day_index"][j], aux["tag_index"][j] = idx, tag
            aux["high_count"][j], aux["ordinary_count"][j] = count, ordinary

            # Stable row-major Philox coordinates. No service variate is
            # drawn conditionally on dispatch order, routing or transport.
            uniform = gen.random((n, 6))
            marks = np.empty((n, 4))
            residual = data.travel_residuals
            marks[:, 0] = residual[(uniform[:, 0] * len(residual)).astype(int)]
            for a, mask in enumerate((~high, high)):
                scene, trip = data.scene_seconds[a], data.transport_seconds[a]
                marks[mask, 1] = scene[(uniform[mask, 1] * len(scene)).astype(int)]
                duration = trip[(uniform[mask, 2] * len(trip)).astype(int)]
                marks[mask, 2] = duration * (uniform[mask, 3] < data.transport_prob[a])
            # Fixed-width Box-Muller keeps the same offload draw for patient
            # i even if the number of subsequent incidents changes.
            gaussian = np.sqrt(-2 * np.log1p(-uniform[:, 4])) * np.cos(2*np.pi*uniform[:, 5])
            marks[:, 3] = np.exp(mu + sigma * gaussian)

            blocks = 20
            while True:
                # Recreate an identical prefix when a long drain requires
                # additional blocks. Shared travel multiplier has mean one.
                clock = rng("Paper4-v2", "ems", context.origin_id, key, "corridor")
                factors = clock.lognormal(-.5 * .15**2, .15, (blocks, len(data.corridors)+_Z))
                hours = data.hour_factor[_local_hours(days[idx].date, blocks)]
                roads = np.ascontiguousarray(base_time * hours[:, None, None] * factors[:, route])
                result = self._day(req, marks, roads, hospital, capacity, actions,
                                   data.recovery_seconds)
                if result is not None:
                    break
                blocks *= 2
            wait, per_call[:, j] = result
            times = wait[:, selected]
            losses[:, j] = times[:, tag] if count else np.nan
            weights = np.full(count, 1./count if count else 0.)
            for row, values in zip(traces, times):
                row.append((values, weights))

        aux.update({name: per_call[:, :, k] for k, name in enumerate(_STATS)})
        return EvalBatchResult(losses, traces, aux, losses.size, perf_counter()-start)
