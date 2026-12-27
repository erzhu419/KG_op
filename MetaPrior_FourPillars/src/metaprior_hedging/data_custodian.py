"""Retrospective French data views for validation, source and development only.

The first load pins one snapshot from the official HTTPS endpoints in a
private directory outside Git. Reuse that directory (including pins.json)
for every replay. A changed file is an error. Use a separate directory to
acquire a different vintage. Never redistribute these research indices.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.signal import lfilter


BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
ARCHIVES = ("49_Industry_Portfolios_daily_CSV.zip",
            "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF")
WINDOW, EMBARGO, SESSIONS = 1260, 5, 60
VOL_FILTER = "hw_ewma94"
EWMA_DECAY, EWMA_WEIGHT = .94, .06
EWMA_INITIAL_SIGMA = .01  # Fixed daily prior, including for the first history row.
MIN_SHOCK = np.nextafter(-.99, 0.)
_QUARTERS = (0, 60, 120, 180)
_CALENDAR = {
    "validation": (range(1998, 1999), _QUARTERS),
    "source": (range(1999, 2011), (0, 120)),
    "dev": (range(2011, 2018), _QUARTERS),
}


def _guard_year(year: int):
    if not isinstance(year, (int, np.integer)):
        raise ValueError("Expected an integer cutoff year")
    if year >= 2018:
        raise PermissionError("Confirmation is sealed in this build")
    if year < 1990:
        raise ValueError("The input panel starts in 1990")


def guard_origin(origin_id):
    """Defense in depth for context, calendar and scenario entry points."""
    value = str(origin_id)
    if "confirmation" in value.lower():
        raise PermissionError("Confirmation is sealed in this build")
    _guard_year(int(value[:4]))
    date.fromisoformat(value)


@dataclass(frozen=True)
class Panel:
    dates: np.ndarray
    rows: np.ndarray
    industry_names: tuple[str, ...]
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if (self.dates.dtype != "datetime64[D]" or self.dates.ndim != 1
                or not self.dates.size or np.isnat(self.dates).any()):
            raise ValueError("Expected a nonempty vector of trading dates")
        if np.any(self.dates >= np.datetime64("2018-01-01")):
            raise PermissionError("Confirmation is sealed in this build")
        if (self.dates[0] < np.datetime64("1990-01-01")
                or np.any(self.dates[1:] <= self.dates[:-1])):
            raise ValueError("Trading dates must be strictly increasing from 1990")
        if len(set(self.industry_names)) != 49 or len(self.industry_names) != 49:
            raise ValueError("Expected 49 distinct industry names")
        if self.rows.shape != (len(self.dates), 55) or not np.isfinite(self.rows).all():
            raise ValueError("Expected complete 49-industry, FF5 and RF rows")
        if (np.any(self.rows[:, :49] < -1) or np.any(self.market_total < -1)
                or np.any(self.rows[:, 54] < -1)):
            raise ValueError("A daily total return is below -100%")

    @property
    def market_total(self):
        return self.rows[:, 49] + self.rows[:, 54]


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _csv_member(archive):
    names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
    if len(names) != 1:
        raise ValueError("Expected one French CSV per ZIP")
    return names[0]


def _acquire(data_dir):
    root = Path(data_dir or "~/.cache/metaprior_hedging_data").expanduser().resolve()
    if any((p / ".git").is_file() or (p / ".git" / "HEAD").exists()
           for p in (root, *root.parents)):
        raise ValueError("Raw French data must be stored outside Git worktrees")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = root / "pins.json"
    # Pin creation is the only writer. A completed snapshot can be mounted read-only.
    pinned = manifest.is_file()
    with (manifest if pinned else root / ".lock").open("r" if pinned else "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH if pinned else fcntl.LOCK_EX)
        if not manifest.exists():
            if any((root / name).exists() for name in ARCHIVES):
                raise ValueError("Unpinned cache. Restore pins.json or use a new directory")
            pins = {}
            with TemporaryDirectory(dir=root) as work:
                for name in ARCHIVES:
                    path = Path(work) / name
                    url = BASE_URL + name
                    with urlopen(url, timeout=90) as response, path.open("wb") as stream:
                        modified = response.headers.get("Last-Modified")
                        for chunk in iter(lambda: response.read(1 << 20), b""):
                            stream.write(chunk)
                    with ZipFile(path) as archive:
                        member = archive.getinfo(_csv_member(archive))
                    vintage = (parsedate_to_datetime(modified).date() if modified
                               else date(*member.date_time[:3]))
                    pins[name] = dict(
                        url=url, sha256=_digest(path), size_bytes=path.stat().st_size,
                        vintage=vintage.isoformat(),
                        vintage_source="Last-Modified" if modified else "ZIP member",
                        retrieved_utc=datetime.now(timezone.utc).isoformat(),
                    )
                (Path(work) / manifest.name).write_text(json.dumps(pins, indent=2))
                for name in (*ARCHIVES, manifest.name):
                    (Path(work) / name).replace(root / name)
        pins = json.loads(manifest.read_text())
        for name in ARCHIVES:
            path, pin = root / name, pins[name]
            date.fromisoformat(pin["vintage"])
            if (path.is_symlink() or pin["url"] != BASE_URL + name
                    or path.stat().st_size != pin["size_bytes"]
                    or _digest(path) != pin["sha256"]):
                raise ValueError(f"French vintage verification failed for {name}")
    return root, pins


def decode_percent(value):
    """Compare in the original percent units before scaling."""
    percent = float(value)
    return np.nan if percent in (-99.99, -999.0) else percent / 100.0


def _read_daily(stream, industries, end_year):
    """Read just the first daily table requested, stopping at the date prefix."""
    _guard_year(end_year)
    in_table = not industries
    columns = None
    records = {}
    previous = 0
    # ZipExtFile.readline(8) can overrun the limit across a buffer boundary
    # on Python 3.10. A fixed-width read keeps values behind the date check.
    while prefix := stream.read(1):
        if prefix.isspace():
            continue
        if prefix.isdigit():
            prefix += stream.read(7)
        if prefix.isdigit() and len(prefix) == 8:
            stamp = int(prefix)
            if stamp // 10000 > end_year:
                break  # Do not parse any values at or beyond the cutoff.
            if columns is None:
                raise ValueError("French daily table is missing its expected header")
            if stamp <= previous:
                raise ValueError("Bad or unordered French date")
            previous = stamp
            rest = stream.readline()
            if stamp < 19900101:
                continue
            day = date(stamp // 10000, stamp // 100 % 100, stamp % 100)
            fields = next(csv.reader([rest.decode("ascii")]))
            if fields[0].strip() or len(fields) != len(columns) + 1:
                raise ValueError(f"Unexpected French column count on {day}")
            records[day] = [decode_percent(v) for v in fields[1:]]
            continue
        raw = prefix if prefix.endswith(b"\n") else prefix + stream.readline()
        line = raw.decode("latin1").strip()
        if records:
            break
        if industries and "average value weighted returns" in line.lower():
            in_table = True
        if in_table and line.startswith(","):
            columns = tuple(x.strip() for x in next(csv.reader([line]))[1:])
            if ((industries and (len(columns) != 49 or len(set(columns)) != 49))
                    or (not industries and columns != FACTORS)):
                raise ValueError(f"Unexpected French header {columns!r}")
    if not records:
        raise ValueError("French daily table missing or empty")
    return columns, records


def load_panel(data_dir=None, *, end_year=2010):
    _guard_year(end_year)
    tables = []
    root, pins = _acquire(data_dir)
    for name in ARCHIVES:
        with ZipFile(root / name) as archive, archive.open(_csv_member(archive)) as stream:
            tables.append(_read_daily(stream, name == ARCHIVES[0], end_year))
    (names, industries), (_, factors) = tables
    common = sorted(industries.keys() & factors.keys())
    if not common:
        raise ValueError("No common trading dates")
    rows = np.array([industries[d] + factors[d] for d in common])
    complete = np.isfinite(rows).all(axis=1)
    dates = np.array(common, dtype="datetime64[D]")[complete]
    metadata = dict(
        synthetic=False, archives=pins, columns=names + FACTORS, end_year=end_year,
        common_dates=len(common), only_industries=len(industries) - len(common),
        only_factors=len(factors) - len(common), complete_dates=len(dates),
        missing_per_column=(~np.isfinite(rows)).sum(axis=0).tolist(),
        alignment="complete common trading dates",
    )
    return Panel(dates, rows[complete], names, metadata)


def synthetic_panel(seed=49, end_year=2017):
    """Offline fixture with reproducible weekday prefixes and sector dependence."""
    _guard_year(end_year)
    dates = np.arange("1990-01-01", f"{end_year + 1}-01-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)]
    z = np.random.default_rng(seed).standard_normal((len(dates), 67))
    rf = 0.0001 + 0.00001 * z[:, -1:]
    ff5 = z[:, 61:66] * [0.01, 0.004, 0.004, 0.003, 0.003]
    ff5[:, 0] += 0.0002
    industries = (ff5[:, :1] * np.linspace(0.7, 1.3, 49) + rf
                  + 0.006 * z[:, 49 + np.arange(49) % 12] + 0.008 * z[:, :49])
    names = tuple(f"industry_{i:02}" for i in range(49))
    return Panel(dates, np.column_stack((industries, ff5, rf)), names,
                 dict(synthetic=True, seed=seed, end_year=end_year, columns=names + FACTORS))


def frozen_baskets(panel):
    """Average linkage. Each live cluster retains its least French index."""
    keep = panel.dates < np.datetime64("1998-01-01")
    sample = panel.rows[keep, :49]
    if (len(np.unique(panel.dates[keep].astype("datetime64[Y]"))) < 8
            or np.any(np.ptp(sample, axis=0) == 0)):
        raise ValueError("Need nonconstant 1990–1997 industry histories")
    distance = 1.0 - np.corrcoef(sample, rowvar=False)
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, np.inf)
    clusters = {i: (i,) for i in range(49)}
    while len(clusters) > 12:
        # Row-major argmin implements the lexicographic tie rule.
        i, j = map(int, np.unravel_index(distance.argmin(), distance.shape))
        a, b = len(clusters[i]), len(clusters[j])
        merged = (a * distance[i] + b * distance[j]) / (a + b)
        distance[i] = distance[:, i] = merged
        distance[j] = distance[:, j] = np.inf
        clusters[i] = tuple(sorted(clusters[i] + clusters.pop(j)))
    return tuple(clusters.values())


@dataclass(frozen=True)
class Origin:
    origin_id: str
    split: str
    index: int

    def __post_init__(self):
        guard_origin(self.origin_id)
        if self.split == "confirmation":
            raise PermissionError("Confirmation is sealed in this build")
        if self.split not in _CALENDAR or int(self.origin_id[:4]) not in _CALENDAR[self.split][0]:
            raise ValueError("Origin date and split disagree")


def origins(panel, split):
    if split == "confirmation":
        raise PermissionError("Confirmation is sealed in this build")
    if split not in _CALENDAR:
        raise ValueError("Unknown calendar split")
    years, offsets = _CALENDAR[split]
    calendar = []
    observed = panel.dates.astype("datetime64[Y]").astype(int) + 1970
    for year in years:
        indices = np.flatnonzero(observed == year)
        if len(indices) < offsets[-1] + SESSIONS:
            raise ValueError(f"Insufficient forward sessions in {year}")
        for offset in offsets:
            index = int(indices[offset])
            if index < WINDOW + EMBARGO:
                raise ValueError(f"Insufficient pre-origin history in {year}")
            calendar.append(Origin(str(panel.dates[index]), split, index))
    return tuple(calendar)


def history(panel, origin):
    if origin.split == "confirmation":
        raise PermissionError("Confirmation is sealed in this build")
    guard_origin(origin.origin_id)
    s = origin.index
    if (s < WINDOW + EMBARGO or s + SESSIONS > len(panel.dates)
            or str(panel.dates[s]) != origin.origin_id
            or str(panel.dates[s + SESSIONS - 1])[:4] != origin.origin_id[:4]):
        raise ValueError("Origin has no valid window in this panel")
    return panel.rows[s - EMBARGO - WINDOW:s - EMBARGO]


def bootstrap_indices(origin_id, replay, scenario_idx, block_mean=10):
    """One policy-independent draw from the circular *past* window."""
    return bootstrap_panel(origin_id, [(replay, scenario_idx)], block_mean)[0]


def bootstrap_panel(origin_id, draws, block_mean=10, *, deadline_ns=None):
    """Independent keyed generators, vectorized across all paths after drawing."""
    guard_origin(origin_id)
    if block_mean not in (5, 10, 20):
        raise ValueError("Mean block length must be 5, 10 or 20")
    starts = np.empty((len(draws), SESSIONS), dtype=int)
    uniforms = np.empty_like(starts, dtype=float)
    for i, (replay, scenario_idx) in enumerate(draws):
        if deadline_ns is not None and perf_counter_ns() >= deadline_ns:
            raise TimeoutError("hedging bootstrap deadline")
        key = json.dumps([str(origin_id), str(replay), str(scenario_idx)]).encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "big"))
        starts[i] = rng.integers(WINDOW, size=SESSIONS)
        rng.random(out=uniforms[i])
    restart = uniforms < 1.0 / block_mean
    t = np.arange(SESSIONS)
    last = np.maximum.accumulate(np.where(restart, t, 0), axis=1)
    return (np.take_along_axis(starts, last, axis=1) + t - last) % WINDOW


def _opening_variance(book):
    """Return the pre-observation variance at each row and the origin forecast."""
    variance = np.empty(len(book) + 1)
    variance[0] = EWMA_INITIAL_SIGMA**2
    variance[1:], _ = lfilter([EWMA_WEIGHT], [1., -EWMA_DECAY], book ** 2,
                              zi=[EWMA_DECAY * variance[0]])
    return variance


def filter_window(past, *, vol_filter=VOL_FILTER):
    """Prepare the risk-scaled joint rows from one embargoed window.

    Hull–White FHS uses one common market scale for each joint row. The
    EWMA state uses the daily equal-weight return. The simulated long book
    subsequently drifts from its initial equal weights. RF stays in rate units.
    """
    if past.shape != (WINDOW, 55) or not np.isfinite(past).all():
        raise ValueError("Expected a 1,260-vector embargoed window")
    if vol_filter == "none":
        return past
    if vol_filter != VOL_FILTER:
        raise ValueError("Expected vol_filter='hw_ewma94' or 'none'")

    book = past[:, :49].mean(axis=1)
    variance = _opening_variance(book)
    if np.any(variance <= 0) or not np.isfinite(variance).all():
        raise ValueError("Cannot standardize shocks at zero historical volatility")
    sigma = np.sqrt(variance[:-1])
    # Divide by the empirical standard deviation of the standardized book.
    # One row multiplier retains joint exposures without centering the returns.
    unit = np.std(book / sigma)
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("Cannot normalize constant or nonfinite historical shocks")
    scale = np.sqrt(variance[-1]) / (sigma * unit)
    # Fixed origin forecast over all 60 closes, independent of simulated shocks.
    filtered = past.astype(float, copy=True)
    filtered[:, :54] *= scale[:, None]
    np.maximum(filtered[:, :54], MIN_SHOCK, out=filtered[:, :54])
    return filtered


def resample(past, indices, *, vol_filter=VOL_FILTER):
    """Draw whole filtered rows. Only the bootstrap indices vary by path."""
    return filter_window(past, vol_filter=vol_filter)[indices]


def bootstrap_rows(panel, origin, replay, scenario_idx, block_mean=10, *, vol_filter=VOL_FILTER):
    window = history(panel, origin)
    idx = bootstrap_indices(origin.origin_id, replay, scenario_idx, block_mean)
    return resample(window, idx[None], vol_filter=vol_filter)[0]
