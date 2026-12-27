"""NYC EMS custody, marked shifts and source-only workload calibration.

Example from an environment with MetaPrior_FourPillars/src on PYTHONPATH.
Replace the local GIS paths and vintage with the actual pinned inputs. Use
the later of the two release dates and check both inputs were available by
2021-09-03. GeoPandas is needed only for the optional preparation step.

    from pathlib import Path
    import json
    import geopandas as gpd
    from metaprior_ems.geography import prepare_roads
    from metaprior_ems.data_custodian import stage_year, load_staged

    root = Path("ems-vintage")
    root.mkdir(exist_ok=True)
    roads = gpd.read_file("lion.gdb", layer="lion")
    polygons = gpd.read_file("zip_areas.gpkg")
    polygons = polygons.rename(columns={"ZIPCODE": "zipcode", "BOROUGH": "borough"})
    graph = prepare_roads(roads, polygons, vintage="2021-06-30")
    (root / "roads.json").write_text(json.dumps(graph, sort_keys=True))
    for year in (2021, 2022):
        stage_year(root, year)
    source = load_staged(root, through_year=2022)
    frozen = source.audit["source_vintage"]

After G0 authorization, stage_year(root, 2023) and verify that
load_staged(root, through_year=2023).audit["source_vintage"] == frozen.
Keep both per-month .json and .csv.gz files. Rerun stage_year to resume
interrupted pages. Nothing is fetched, enumerated or staged on import.
"""
from __future__ import annotations

import calendar
import csv
import gzip
import hashlib
import io
import json
import math
import os
import pickle
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from .geography import corridor_graph

SHIFT = 8 * 3600
RECOVERY = 300
FIRST_DAY = date(2021, 1, 1)
HOLDOUT = date(2021, 10, 1)
FIT_END = HOLDOUT - timedelta(days=28)  # inclusive for every validation origin
FIT_STOP = FIT_END + timedelta(days=1)
CACHE_VERSION = "ems-staged-v1"  # bump when parsing, geometry or fitting changes


def guard_year(year: int):
    """Check *before* listing dates, looking up files or making requests."""
    if year >= 2024:
        raise PermissionError("EMS confirmation is sealed")
    if year < 2021:
        raise ValueError("unsupported EMS year")


def origin_ids(split: str) -> tuple[str, ...]:
    year = {"source": 2022, "dev": 2023, "confirmation": 2024}[split]
    guard_year(year)
    result = []
    for month in range(1, 13):
        days = (1, 15) if year == 2022 else range(1, 15)
        for day in days:
            origin = date(year, month, day)
            if year == 2022 or origin.weekday() in (0, 3):
                result.append(origin.isoformat())
    return tuple(result)


@lru_cache(maxsize=None)
def _holidays(year: int) -> frozenset[date]:
    """US federal statutory and observed dates. No inferred surge labels."""
    holidays = set()
    for yr in (year, year + 1):
        for month, day in ((1, 1), (6, 19), (7, 4), (11, 11), (12, 25)):
            d = date(yr, month, day)
            holidays.add(d)
            if d.weekday() >= 5:
                holidays.add(d + timedelta(days=-1 if d.weekday() == 5 else 1))
    for month, weekday, n in ((1, 0, 3), (2, 0, 3), (5, 0, -1), (9, 0, 1),
                             (10, 0, 2), (11, 3, 4)):
        days = [x for x in calendar.Calendar().itermonthdates(year, month)
                if x.month == month and x.weekday() == weekday]
        holidays.add(days[n - 1 if n > 0 else -1])
    return frozenset(holidays)


@dataclass(frozen=True)
class DayTrace:
    """Elapsed seconds relative to local 08:00 plus SHIFT, including warm-up."""
    date: str
    arrival: np.ndarray
    zone: np.ndarray
    severity: np.ndarray
    response: np.ndarray  # CAD seconds for validation only, NaN if invalid

    @property
    def scored_high(self):
        return ((self.arrival >= SHIFT) & (self.arrival < 2 * SHIFT) &
                (self.severity >= 1) & (self.severity <= 3))

    @property
    def high_count(self):
        return int(self.scored_high.sum())


@dataclass(frozen=True)
class Library:
    days: tuple[DayTrace, ...]
    probabilities: np.ndarray
    fallback: str
    workload: np.ndarray
    forecast_load: float

    @property
    def effective_days(self):
        return float(1 / (self.probabilities @ self.probabilities))


@dataclass(frozen=True)
class EMSData:
    days: dict[str, DayTrace]
    travel_seconds: np.ndarray
    hour_factor: np.ndarray
    area_factor: np.ndarray
    travel_residuals: np.ndarray
    scene_seconds: tuple[np.ndarray, np.ndarray]
    transport_seconds: tuple[np.ndarray, np.ndarray]
    transport_prob: np.ndarray
    hospital: np.ndarray
    servers: np.ndarray
    fleet: int
    workload: np.ndarray
    demand: np.ndarray  # fixed Q1-Q3 shift arrival rates [zone, priority class]
    busy_minutes: np.ndarray  # [zone, priority class]
    corridors: tuple[tuple[int, int], ...]
    borough: np.ndarray
    audit: dict
    synthetic: bool
    recovery_seconds: int = RECOVERY
    staged_directory: Path | None = None  # for the independent G0 prefix refit only

    @property
    def source_days(self):
        return tuple(d for k, d in self.days.items() if FIRST_DAY.isoformat() <= k <= FIT_END.isoformat())

    @property
    def validation_days(self):
        return tuple(d for k, d in self.days.items() if "2021-10-01" <= k < "2022-01-01")

    @property
    def high_load_threshold(self) -> float:
        return float(np.quantile([self.library(o).forecast_load for o in origin_ids("source")], .75))

    def library(self, origin_id: str) -> Library:
        origin = date.fromisoformat(origin_id)
        guard_year(origin.year)
        # Exactly 336 calendar days, both endpoints included. A validation
        # forecast cannot resample earlier observations in the held-out block.
        last = origin - timedelta(days=28)
        first = max(FIRST_DAY, last - timedelta(days=335))
        if origin.year == 2021:
            last = min(last, HOLDOUT - timedelta(days=1))
        if last.isoformat() not in self.days:
            raise ValueError("insufficient released EMS history")
        holiday = origin in _holidays(origin.year)
        same_class, same_weekday, same_kind = [], [], []
        for offset in range((last - first).days + 1):
            d = first + timedelta(days=offset)
            if (d.weekday() < 5) != (origin.weekday() < 5):
                continue
            trace = self.days[d.isoformat()]
            same_kind.append(trace)
            if d.weekday() == origin.weekday():
                same_weekday.append(trace)
                if (d in _holidays(d.year)) == holiday:
                    same_class.append(trace)
        if len(same_class) >= 12:
            sample, fallback = same_class, "none"
        elif len(same_weekday) >= 12:
            sample, fallback = same_weekday, "weekday"
        else:
            sample, fallback = same_kind, "weekday_or_weekend"
        counts = np.array([d.high_count for d in sample], dtype=float)
        if not counts.sum():
            raise ValueError("no high-priority patients available for size-biased sampling")
        demand = _demand(sample)
        return Library(tuple(sample), counts / counts.sum(), fallback,
                       (demand * self.busy_minutes).sum(axis=1), float(counts.mean()))


def _demand(days):
    """Unweighted mean scored arrivals by zone and initial priority class."""
    counts = np.zeros(48)
    for d in days:
        keep = (d.arrival >= SHIFT) & (d.arrival < 2 * SHIFT)
        counts += np.bincount(2 * d.zone[keep] + (d.severity[keep] <= 3), minlength=48)
    return counts.reshape(24, 2) / len(days)


def _assemble(days, travel, hours, areas, residuals, scenes, transports, prob, borough,
              audit, *, synthetic):
    fit_days = [d for key, d in days.items() if FIRST_DAY.isoformat() <= key <= FIT_END.isoformat()]
    demand = _demand(fit_days)
    # Receiving capacity is an explicit scenario. One synthetic receiving
    # node per borough, located in its highest demand zone. All are eligible.
    totals = demand.sum(axis=1)
    receivers = np.array(sorted(int(np.where(borough == b, totals, -1).argmax())
                                for b in np.unique(borough)), dtype=np.int32)
    hospital = receivers[travel[:, receivers].argmin(axis=1)]
    rate = np.bincount(hospital, weights=demand @ prob, minlength=24)
    servers = np.ceil(rate * 25 / (480 * .80)).astype(np.int32)
    servers[receivers] = np.maximum(servers[receivers], 1)
    # Nominal nearest-base dispatch assumes local coverage for staffing.
    per_class = np.array([s.mean() for s in scenes]) + RECOVERY
    per_class += prob * (np.array([t.mean() for t in transports]) + 25 * 60)
    busy = (np.diag(travel)[:, None] * areas[:, None] * hours[8:16].mean() + per_class) / 60
    workload = (demand * busy).sum(axis=1)
    fleet = max(48, math.ceil(workload.sum() / (480 * .75)))
    corridors = corridor_graph(travel, workload)
    # Ignore acquisition timestamps and later history when comparing a G0
    # vintage to a development run. Keep individual hashes for error diagnosis.
    digest = hashlib.sha256()
    for a in (travel, hours, areas, residuals, *scenes, *transports, prob, hospital,
              servers, workload, demand, busy, corridors, (fleet, RECOVERY)):
        arr = np.ascontiguousarray(a, dtype="<f8")
        digest.update(str(arr.shape).encode())
        digest.update(arr.tobytes())
    vintage = {"synthetic": synthetic, "model_sha256": digest.hexdigest(),
               "borough": borough.tolist()}
    if synthetic:
        vintage.update(seed=audit["synthetic_seed"], numpy=np.__version__)
    else:
        vintage.update(roads_sha256=audit["roads_sha256"], roads_vintage=audit["roads_vintage"],
                       columns=list(COLUMNS), month_sha256={
                           m: doc["sha256"] for m, doc in audit["monthly"].items() if m < "2023-01"})
    audit.update(source_vintage=vintage,
                 receiving="synthetic highest-load zone in each borough, all eligible",
                 staffing="local response, scene, transport, offload, 300s recovery",
                 arrival_model="marked historical day bootstrap", fit_end=FIT_END.isoformat(),
                 validation="2021 Q4", lag_days=28)
    # A read-only view of a writable base could change after model validation.
    # Give fitted arrays immutable backing storage, including pandas views.
    def freeze(a):
        return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)

    for day in days.values():
        for a in (day.arrival, day.zone, day.severity, day.response):
            a.flags.writeable = False
    return EMSData(days, freeze(travel), freeze(hours), freeze(areas), freeze(residuals),
                   tuple(map(freeze, scenes)), tuple(map(freeze, transports)), freeze(prob),
                   freeze(hospital), freeze(servers), fleet, freeze(workload), freeze(demand),
                   freeze(busy), corridors, freeze(borough), audit, synthetic)


def synthetic_mini(seed=0) -> EMSData:
    """Fast complete fixture with a 6 by 4 grid, no network or local files."""
    rng = np.random.Generator(np.random.Philox(seed))
    n = (date(2023, 12, 31) - FIRST_DAY).days + 1
    size = rng.integers(50, 92, n)
    total = int(size.sum())
    zone = rng.integers(24, size=total, dtype=np.int32)
    severity = rng.integers(1, 9, size=total, dtype=np.int32)
    arrival = rng.integers(0, 2 * SHIFT, size=total, dtype=np.int32)
    residuals = rng.lognormal(-.08, .4, 2048)
    response = 300 * rng.choice(residuals, size=total)
    days, start = {}, 0
    for i, end in enumerate(size.cumsum()):
        key = (FIRST_DAY + timedelta(days=i)).isoformat()
        order = start + arrival[start:end].argsort(kind="stable")
        days[key] = DayTrace(key, arrival[order], zone[order], severity[order], response[order])
        start = end
    x, y = np.divmod(np.arange(24), 6)
    dist = np.abs(x[:, None] - x) + np.abs(y[:, None] - y)
    travel = 300. + 125 * dist
    borough = np.array(["A"] * 6 + ["B"] * 6 + ["C"] * 6 + ["D"] * 3 + ["E"] * 3)
    return _assemble(days, travel, np.ones(24), np.ones(24), residuals,
                     (np.array([450., 900.]), np.array([900., 1500.])),
                     (np.array([420., 720.]), np.array([360., 540.])),
                     np.array([.4, .75]), borough, {"synthetic_seed": int(seed)}, synthetic=True)


EMS_URL = "https://data.cityofnewyork.us/resource/76xm-jjuj.csv"
PAGE_ROWS = 25000
# Socrata's current row identifier is incident_id. Keep a fixed local name.
# See https://data.cityofnewyork.us/api/views/76xm-jjuj
ORDER = "incident_datetime,incident_id"
COLUMNS = (
    "cad_incident_id", "incident_datetime", "initial_severity_level_code", "borough",
    "zipcode", "incident_disposition_code", "valid_incident_rspns_time_indc",
    "valid_dispatch_rspns_time_indc", "dispatch_response_seconds_qy",
    "incident_response_seconds_qy", "first_on_scene_datetime", "first_to_hosp_datetime",
    "first_hosp_arrival_datetime",
)
SELECT = ",".join(("incident_id AS cad_incident_id", *COLUMNS[1:]))


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_json(path, doc):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, sort_keys=True, indent=2))
    tmp.replace(path)


def _paths(directory, year, month):
    stem = Path(directory) / f"{year:04d}-{month:02d}"
    return stem.with_suffix(".csv.gz"), stem.with_suffix(".json")


def _check(path, manifest):
    doc = json.loads(manifest.read_text())
    if doc["month"] != path.name[:7] or _sha256(path) != doc["sha256"]:
        raise ValueError(f"EMS vintage mismatch for {path.name}")
    return doc


def stage_month(directory, year: int, month: int):
    """Page one monthly snapshot to gzip members. Resume at last committed page.

    The released snapshot is pinned by SHA-256. On any later call, an existing
    snapshot is verified locally. Use a fresh directory for a different vintage.
    """
    guard_year(year)
    first = date(year, month, 1)
    last = first + timedelta(days=calendar.monthrange(year, month)[1])
    where = f"incident_datetime >= '{first}T00:00:00' AND incident_datetime < '{last}T00:00:00'"
    path, manifest = _paths(directory, year, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        return _check(path, manifest)
    part = path.with_suffix(".gz.part")
    state = part.with_suffix(".part.json")
    snapshot = {"month": f"{year:04d}-{month:02d}", "endpoint": EMS_URL,
                "where": where, "order": ORDER, "select": SELECT, "columns": list(COLUMNS)}
    if state.exists():
        saved = json.loads(state.read_text())
        if any(saved[k] != v for k, v in snapshot.items()):
            raise ValueError("incompatible EMS partial snapshot")
        snapshot = saved
        # Recover a crash after data rename and before manifest publication.
        if path.exists() and not part.exists():
            path.replace(part)
    else:
        snapshot.update(rows=0, compressed_bytes=0, started=datetime.now(timezone.utc).isoformat())
    with part.open("a+b") as f:
        if f.tell() < snapshot["compressed_bytes"]:
            raise ValueError("partial EMS snapshot was truncated")
        f.truncate(snapshot["compressed_bytes"])
        f.seek(0, os.SEEK_END)
        while True:
            query = urllib.parse.urlencode({"$where": where, "$order": ORDER,
                                            "$limit": PAGE_ROWS, "$offset": snapshot["rows"],
                                            "$select": SELECT})
            with urllib.request.urlopen(EMS_URL + "?" + query, timeout=120) as res:
                raw = res.read().decode("utf-8-sig")
            reader = csv.reader(io.StringIO(raw), strict=True)
            header = tuple(s.lower() for s in next(reader, []))
            if header != COLUMNS:
                raise ValueError("unexpected CAD schema")
            buf = io.StringIO()
            writer = csv.writer(buf, lineterminator="\n")
            if snapshot["rows"] == 0:
                writer.writerow(COLUMNS)
            n = 0
            for row in reader:
                if len(row) != len(COLUMNS):
                    raise ValueError("incomplete CAD row")
                writer.writerow(row)
                n += 1
            if n == 0:
                break
            f.write(gzip.compress(buf.getvalue().encode(), compresslevel=5, mtime=0))
            f.flush()
            os.fsync(f.fileno())
            snapshot.update(rows=snapshot["rows"] + n, compressed_bytes=f.tell())
            _save_json(state, snapshot)
    if not snapshot["rows"]:
        raise ValueError("empty CAD month")
    snapshot.update(sha256=_sha256(part), finished=datetime.now(timezone.utc).isoformat())
    _, report = _read_month(part, first)
    if report["rows"] != snapshot["rows"]:
        raise ValueError("CAD page count mismatch")
    snapshot["audit"] = report
    part.replace(path)
    _save_json(manifest, snapshot)
    state.unlink()
    return snapshot


def stage_year(directory, year):
    guard_year(year)
    return tuple(stage_month(directory, year, m) for m in range(1, 13))


def _read_month(path, first):
    """Standardize one page set, recording exclusions and preserving demand.

    Deduplicate by nonempty CAD ID. Retain cancellations and rows with invalid
    durations for demand. Disposition 90 or explicit CANCEL is an audit proxy.
    Unknown initial priority is ordinary. Missing ZIP is imputed downstream.
    """
    guard_year(first.year)
    import pandas as pd

    raw = pd.read_csv(path, compression="gzip", dtype=str, keep_default_na=False)
    data = pd.DataFrame(index=raw.index)
    data["id"] = raw.cad_incident_id
    data["time"] = pd.to_datetime(raw.incident_datetime, errors="coerce")
    if (data.time.notna() & ((data.time.dt.year != first.year) |
                             (data.time.dt.month != first.month))).any():
        raise ValueError("CAD row outside requested month")
    data["zipcode"] = raw.zipcode.str.replace(",", "", regex=False).str.split(".").str[0]
    data["borough"] = raw.borough.str.upper().str.strip()
    severity = pd.to_numeric(raw.initial_severity_level_code, errors="coerce")
    valid_severity = severity.isin(range(1, 10))
    data["severity"] = severity.where(valid_severity, 9).astype(np.int32)
    duplicate = data.id.ne("") & data.id.duplicated()
    cancelled = raw.incident_disposition_code.str.upper().str.match(r"^(?:90(?:\.0)?$|CANCEL)")
    incident = pd.to_numeric(raw.incident_response_seconds_qy, errors="coerce")
    dispatch = pd.to_numeric(raw.dispatch_response_seconds_qy, errors="coerce")
    valid_response = (raw.valid_incident_rspns_time_indc.eq("Y") &
                      incident.between(1, 86400) & ~cancelled)
    if first < FIT_STOP:
        # Retain every arrival. Exclude outcomes that would only be known
        # beyond the locked fit period, even on the last released day.
        remaining = (pd.Timestamp(FIT_STOP) - data.time).dt.total_seconds()
        valid_response &= remaining.le(0) | incident.lt(remaining)
    valid_travel = (valid_response & raw.valid_dispatch_rspns_time_indc.eq("Y") &
                    dispatch.ge(0) & dispatch.lt(incident))
    data["response"] = incident.where(valid_response)
    # Combined post-assignment delay, with no second turnout/assignment draw.
    data["travel"] = (incident - dispatch).where(valid_travel)
    scene, depart, arrive = (
        pd.to_datetime(raw[c], errors="coerce").dt.tz_localize(
            "America/New_York", ambiguous=True, nonexistent="shift_forward")
        for c in ("first_on_scene_datetime", "first_to_hosp_datetime", "first_hosp_arrival_datetime"))
    if first < FIT_STOP:
        cutoff = pd.Timestamp(FIT_STOP, tz="America/New_York")
        later = data.time.ge(pd.Timestamp(FIT_STOP))
        scene, depart, arrive = (x.where(later | (x < cutoff)) for x in (scene, depart, arrive))
    data["transported"] = depart.notna().astype(float).where(valid_response & scene.notna())
    for c, times in (("scene", depart - scene), ("transport", arrive - depart)):
        seconds = times.dt.total_seconds()
        data[c] = seconds.where(valid_response & seconds.between(1, 8 * 3600))
    report = dict(rows=len(data), duplicate=int(duplicate.sum()), cancelled=int(cancelled.sum()),
                  missing_timestamp=int(data.time.isna().sum()), missing_id=int(data.id.eq("").sum()),
                  missing_zip=int(data.zipcode.eq("").sum()), invalid_priority=int((~valid_severity).sum()),
                  missing_response=int(incident.isna().sum()), invalid_response=int((~valid_response).sum()),
                  invalid_travel=int((~valid_travel).sum()),
                  missing_by_column={c: int(raw[c].eq("").sum()) for c in COLUMNS})
    # Retain full local days for the extra warm-up hour on spring transition.
    return data.loc[~duplicate & data.time.notna()].sort_values(["time", "id"]), report


def _mark_model(fit):
    """Transported scene durations also proxy for unobserved nontransport care."""
    groups = (fit.severity > 3, fit.severity <= 3)
    models = []
    for name in ("scene", "transport", "transported"):
        values = [fit.loc[g, name].dropna().to_numpy(float) for g in groups]
        if any(len(v) == 0 for v in values):
            raise ValueError(f"missing Q1–Q3 {name} data in a priority group")
        models.append(tuple(values))
    return models[0], models[1], np.array([x.mean() for x in models[2]])


def _assign_zones(frame, lookup, impute):
    zones = frame.zipcode.map(lookup)
    n = int(zones.isna().sum())
    zones = zones.fillna(frame.borough.map(impute)).fillna(impute["*"])
    frame["zone"] = zones.astype(np.int32)
    return n


def _fit_inputs(fit, roads):
    from .geography import road_matrix

    fit = fit.loc[fit.time < FIT_STOP.isoformat()].copy()
    scenes, transports, prob = _mark_model(fit)
    overall = fit.travel.mean()
    if not np.isfinite(overall):
        raise ValueError("no valid source travel data")
    busy = np.array([s.mean() for s in scenes]) + RECOVERY + overall
    busy += prob * (np.array([t.mean() for t in transports]) + 25 * 60)
    shift = fit.time.dt.hour.between(8, 15)
    weights = fit.loc[shift, ["zipcode"]].copy()
    weights["busy"] = busy[(fit.loc[shift, "severity"] <= 3).to_numpy(int)]
    volume = weights.groupby("zipcode").busy.sum().to_dict()
    lookup, borough, routes = road_matrix(roads, volume)
    by_zip = sorted(lookup, key=lambda z: (-volume.get(z, 0.), z))
    impute = {"*": lookup[by_zip[0]]}
    for z in by_zip:
        impute.setdefault(borough[lookup[z]].upper(), lookup[z])
    _assign_zones(fit, lookup, impute)
    # Factorized local baseline. Road time is the incremental interzone leg.
    times = fit.loc[fit.travel.notna(), ["zone", "time", "travel"]]
    h = times.time.dt.hour.to_numpy()
    a = times.zone.to_numpy()
    y = times.travel.to_numpy()
    hours = times.groupby(h).travel.mean().reindex(range(24)).fillna(overall).to_numpy() / overall
    normalized = y / hours[h] / overall
    areas = np.divide(np.bincount(a, weights=normalized, minlength=24), np.bincount(a, minlength=24),
                      out=np.ones(24), where=np.bincount(a, minlength=24) > 0)
    residuals = normalized / areas[a]
    return (lookup, impute, routes + overall, hours, areas, residuals,
            scenes, transports, prob, borough)


def _day_traces(frame, first):
    """Use elapsed UTC from local 08:00, including exactly eight warm-up hours.

    CAD wall times have no fold indicator. Assign the first occurrence to
    ambiguous fall times, shift nonexistent spring times forward. Spring
    warm-up includes the prior day's 23:00 hour.
    """
    guard_year(first.year)
    import pandas as pd

    zone = "America/New_York"
    utc = frame.time.dt.tz_localize(zone, ambiguous=True, nonexistent="shift_forward")
    seconds = utc.to_numpy(dtype="datetime64[s]").astype(np.int64)
    ids = frame.id.to_numpy()
    areas = frame.zone.to_numpy(np.int32)
    severity = frame.severity.to_numpy(np.int32)
    response = frame.response.to_numpy(float)
    for day in range(1, calendar.monthrange(first.year, first.month)[1] + 1):
        d = first.replace(day=day)
        start = int(pd.Timestamp(d).replace(hour=8).tz_localize(zone).timestamp()) - SHIFT
        lo, hi = np.searchsorted(seconds, (start, start + 2 * SHIFT))
        order = lo + np.lexsort((ids[lo:hi], seconds[lo:hi]))
        yield DayTrace(d.isoformat(), (seconds[order] - start).astype(np.int32),
                       areas[order], severity[order], response[order])


def load_staged(directory, through_year=2023) -> EMSData:
    """Read only named months up to the authorized year, verifying each hash.

    Q1–Q3 geometry and service fits finish before the first validation row is
    read. Historical Q4 arrivals become available to later origins only under
    the same release lag as other days.
    """
    guard_year(through_year)
    return _load_through(directory, date(through_year, 12, 31))


def _cached_array(raw, dtype, shape):
    if not isinstance(raw, bytes) or not isinstance(dtype, str) or np.dtype(dtype).kind not in "ifuU":
        raise pickle.UnpicklingError("invalid EMS array buffer")
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


class _StagedReader(pickle.Unpickler):
    """Cache files in a shared staging directory cannot import arbitrary globals."""

    def find_class(self, module, name):
        if module == __name__ and name in ("EMSData", "DayTrace", "_cached_array"):
            return globals()[name]
        raise pickle.UnpicklingError("unexpected EMS cache type")


def _read_cache(path, key):
    try:
        raw = path.read_bytes()
        if hashlib.sha256(memoryview(raw)[:-32]).digest() != raw[-32:]:
            return None
        entry = _StagedReader(io.BytesIO(raw)).load()
        if entry["cache_key"] == key and isinstance(entry["data"], EMSData):
            return entry["data"]
    except (OSError, EOFError, pickle.UnpicklingError, ValueError, LookupError, TypeError,
            AttributeError, OverflowError):
        pass
    return None


def _write_cache(path, key, model):
    try:
        path.parent.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            # Store read-only contiguous buffers without NumPy-specific pickle globals.
            buf = io.BytesIO()
            writer = pickle.Pickler(buf, protocol=5)
            writer.dispatch_table = {
                np.ndarray: lambda a: (_cached_array, (pickle.PickleBuffer(a), a.dtype.str, a.shape))
            }
            writer.dump(dict(cache_key=key, data=model))
            payload = buf.getbuffer()
            part = Path(tmp) / path.name
            with part.open("wb") as f:
                f.write(payload)
                f.write(hashlib.sha256(payload).digest())
            part.replace(path)
    except OSError:
        pass  # The verified source directory may be read-only.


def _load_through(directory, through):
    guard_year(through.year)
    path = Path(directory) / "roads.json"
    roads_sha256 = _sha256(path)
    months = [date(year, month, 1) for year in range(2021, through.year + 1)
              for month in range(1, (through.month if year == through.year else 12) + 1)]
    monthly = {}
    for first in months:
        file_path, manifest = _paths(directory, first.year, first.month)
        info = _check(file_path, manifest)
        monthly[info["month"]] = info
    identity = (CACHE_VERSION, through.isoformat(), roads_sha256, FIT_END.isoformat(),
                [(m, info["sha256"], info["audit"]) for m, info in sorted(monthly.items())])
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = path.parent / ".cache" / f"staged_{through.isoformat()}_{key[:16]}.pkl"
    cached = _read_cache(cache, key)
    if cached is not None:
        # Acquisition metadata may change without changing the fitted inputs.
        for m, info in monthly.items():
            info["imputed_zone"] = cached.audit["monthly"][m]["imputed_zone"]
        cached.audit["monthly"] = monthly
        return replace(cached, staged_directory=Path(directory))

    import pandas as pd

    roads = json.loads(path.read_text())
    audit = dict(roads_sha256=roads_sha256, roads_vintage=roads["vintage"], monthly=monthly,
                 missing_zip_policy="source modal ZIP within borough, then city",
                 severity_policy="unknown initial mark treated as ordinary",
                 cancellation_policy="disposition 90 or CANCEL retained in demand, excluded from fit",
                 service_policy="transported scene proxy for nontransport, empirical by priority",
                 travel_model="assignment-to-scene baseline plus directed LION extra leg",
                 dst="first ambiguous occurrence, shift nonexistent times forward")

    def read(first):
        file_path, _ = _paths(directory, first.year, first.month)
        info = monthly[first.strftime("%Y-%m")]
        frame, report = _read_month(file_path, first)
        if info["audit"] != report:
            raise ValueError("EMS audit does not match source manifest")
        return frame.loc[frame.time < pd.Timestamp(through + timedelta(days=1))].copy()

    training = {first: read(first) for first in months if first < HOLDOUT}
    lookup, impute, *model = _fit_inputs(pd.concat(training.values(), ignore_index=True), roads)
    audit["zone_by_zip"] = lookup
    days = {}
    for first in months:
        frame = training.pop(first) if first < HOLDOUT else read(first)
        n = _assign_zones(frame, lookup, impute)
        monthly[first.strftime("%Y-%m")]["imputed_zone"] = n
        for d in _day_traces(frame, first):
            if d.date <= through.isoformat():
                days[d.date] = d
    result = _assemble(days, *model, audit, synthetic=False)
    _write_cache(cache, key, result)
    return replace(result, staged_directory=Path(directory))


def _fit_prefix(data):
    """Reconstruct the full fit from the first validation day's released prefix.

    For staged data this re-reads the truncated CAD frames to refit geometry,
    marks, traffic, staffing and links. The generated fixture has fixed
    exogenous roads and services. Only its trace-dependent quantities vary.
    """
    if not data.synthetic:
        return _load_through(data.staged_directory, FIT_END)
    days = {k: d for k, d in data.days.items() if k <= FIT_END.isoformat()}
    return _assemble(days, data.travel_seconds, data.hour_factor, data.area_factor,
                     data.travel_residuals, data.scene_seconds, data.transport_seconds,
                     data.transport_prob, data.borough,
                     {"synthetic_seed": data.audit["synthetic_seed"]}, synthetic=True)
