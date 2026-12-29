"""Two confirmation domains. Importing this module never opens a data asset."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from datetime import date, datetime
from itertools import combinations
from pathlib import Path
from typing import NamedTuple
from zipfile import ZipFile

import numpy as np

from . import TaskSpec, kf49_nonlinear as kf
from .ieee_corrective_opf import (
    CASE57_SHA256, CASE118_SHA256, Grid, IEEE118Task, IEEEExactNull,
    Reinforcement, _grid, _table, load_pglib_case,
)

CASE300_PATH = Path(__file__).resolve().parents[3] / "data" / "pglib_opf_case300_ieee.m"
CASE300_SHA256 = "7ecf056d5942135765200ad7ae8791c28f0d35fb1dc888ba2c32dfc950f3c2f5"
_PRIMARY = "focused_G_C_sqrt"
_NULL_P = (0.005, 0.010, 0.020)
_DEV_WINDOW = (date(1999, 1, 1), date(2010, 12, 31))
_SEALED_WINDOW = (date(2018, 1, 1), date(2025, 12, 31))


class ConfirmationSuite(NamedTuple):
    """Scalar targets and R&S targets coincide only for the OPF experiment."""

    archive_tasks: list[TaskSpec]
    target_tasks: list[TaskSpec]
    shift_tasks: list[TaskSpec]
    exact_null_tasks: list[TaskSpec]
    rs_target_tasks: list[TaskSpec]
    near_tie_tasks: list[TaskSpec]


def _guard_path(path):
    def sealed(candidate):
        text = str(candidate).lower()
        return "case300" in text or "49_industry_portfolios_daily" in text

    if sealed(path) or sealed(Path(path).resolve()):
        raise PermissionError("Sealed case300 and KF49 ZIP paths are forbidden here")


def _read_document(path, label):
    if not path:
        raise PermissionError(f"Missing {label} JSON path")
    try:
        _guard_path(path)
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        raise PermissionError(f"Cannot read {label} JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise PermissionError(f"Expected a JSON object for {label}")
    return obj


def load_frozen_predictor(path):
    """Validate the exported logistic model without fitting or reordering features."""
    doc = _read_document(path, "frozen predictor")
    model = doc.get("frozen_predictor", doc)
    names = model.get("feature_names") if isinstance(model, dict) else None
    if (not isinstance(names, list) or not names
            or not all(isinstance(name, str) and name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise PermissionError("Frozen predictor requires unique nonempty feature_names")

    def finite(value):
        try:
            return type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            return False

    for key in ("means", "stds", "coef"):
        vector = model.get(key)
        if (not isinstance(vector, list) or len(vector) != len(names)
                or not all(map(finite, vector))):
            raise PermissionError(f"Frozen predictor requires finite {key} matching feature_names")
    if min(model["stds"]) <= 0:
        raise PermissionError("Frozen predictor stds must be positive")
    for key in ("intercept", "threshold"):
        if not finite(model.get(key)):
            raise PermissionError(f"Frozen predictor requires a finite {key}")
    return model


def _check_summary(v22_summary_path):
    summary = _read_document(v22_summary_path, "v2.2 summary")
    config = summary.get("config", {})
    versions = [d["protocol_version"] for d in (summary, config)
                if isinstance(d, dict) and "protocol_version" in d]
    if not versions or any(v != "2.2" for v in versions):
        raise PermissionError("Expected protocol_version '2.2' in the development summary")
    card = summary.get("v2_2_promotion_scorecard")
    if not isinstance(card, dict) or card.get("all_passed") is not True:
        raise PermissionError("v2_2_promotion_scorecard.all_passed must be true")
    if card.get("primary_arm") != _PRIMARY:
        raise PermissionError(f"Expected v2.2 primary_arm {_PRIMARY}")


class _VerifiedReceipt(dict):
    """A JSON copy of a receipt cannot itself authorize a new process."""

    def __init__(self, summary, predictor):
        _check_summary(summary)
        super().__init__(verified=True, protocol_version="2.2", primary_arm=_PRIMARY,
                         frozen_predictor=load_frozen_predictor(predictor))
        self._issued = json.dumps(self, sort_keys=True)


def verify_confirmation_unlock(v22_summary_path, frozen_predictor_path):
    return _VerifiedReceipt(v22_summary_path, frozen_predictor_path)


def _require_unlock(receipt):
    try:
        valid = isinstance(receipt, _VerifiedReceipt) and receipt._issued == json.dumps(
            receipt, sort_keys=True
        )
    except (AttributeError, TypeError, ValueError):
        valid = False
    if not valid:
        raise PermissionError("A verified unlock receipt from verify_confirmation_unlock is required")


def load_pglib_confirmation_case(path, *, dry_run_dev=True, unlock_receipt=None) -> Grid:
    if dry_run_dev:
        _guard_path(path)
        # The development loader checks both authorized hashes and all dimensions.
        return load_pglib_case(path)
    _require_unlock(unlock_receipt)
    with Path(path).open("rb") as handle:
        digest = kf._stream_sha256(handle)
        if digest != CASE300_SHA256:
            raise PermissionError("Sealed IEEE-300 case failed SHA-256 verification")
        handle.seek(0)
        source = handle.read().decode("utf-8")
    bus, gen, branch, cost = (_table(source, name) for name in ("bus", "gen", "branch", "gencost"))
    active = (gen[:, 7] > 0) & (gen[:, 8] > 0)
    branch = branch[branch[:, 10] > 0]
    if (len(bus), (bus[:, 2] > 0).sum(), len(branch)) != (300, 191, 411):
        raise ValueError("Unexpected IEEE-300 bus, demand or in-service branch count")
    if np.any(branch[:, 9] != 0):
        raise ValueError("Nonzero phase shifts require DC shift injections, unsupported by _grid")
    return _grid(bus, gen[active], branch, cost[active], digest)


def topology_agnostic_maintenance(grid: Grid) -> Grid:
    """Maximize disjoint removed capacity, breaking ties in physical circuit order."""
    ends = grid.branch[:, :2].astype(int)
    eligible = (np.bincount(ends.ravel())[ends] >= 3).all(axis=1)

    def best(mask):
        pairs = combinations(np.flatnonzero(mask), 2)
        disjoint = ((i, j) for i, j in pairs if len(set(ends[i]) | set(ends[j])) == 4)
        return max(disjoint, key=lambda pair: grid.rateA[pair[0]] + grid.rateA[pair[1]],
                   default=None)

    for voltage in np.unique(grid.bus[:, 9])[::-1]:
        buses = grid.bus[grid.bus[:, 9] == voltage, 0]
        outage = best(eligible & np.isin(ends, buses).all(axis=1))
        if outage is not None:
            break
    else:
        outage = best(eligible)
    if outage is None:
        raise ValueError("No two vertex-disjoint branches satisfy the degree requirement")
    return _grid(grid.bus, grid.gen, np.delete(grid.branch, outage, axis=0),
                 grid.gencost, grid.source_sha256)


class GeneralOPFTask(IEEE118Task):
    """Inherit the day-ahead LP, balanced dispatch witness and corrective LP."""

    def __init__(self, task_id, grid, Pd, cost, *, domain_name=None, **kwargs):
        dev = grid.source_sha256 in (CASE57_SHA256, CASE118_SHA256)
        self.domain = domain_name or f"ieee{len(grid.bus)}" + ("_dryrun" if dev else "")
        self.d = len(grid.active)
        super().__init__(task_id, grid, Pd, cost, **kwargs)

    def _reinforcements(self, near_tie):
        grid = self.grid
        generators = np.argsort(-np.max(np.abs(self._G), axis=0), kind="stable")
        utilization = np.round(np.abs(self.flow0) / grid.rateA, 9)
        volatility = np.linalg.norm(self.flow_slope, axis=1) / grid.rateA
        hot = np.lexsort((-volatility, -utilization))
        # Premium, generator quantile, extra ramp, number of lines, rating lift.
        plans = [
            (0.0, 0.00, 0.00, 0, 0.00),
            (6.0, 0.15, 0.05, 1, 0.05),
            (11.0, 0.25, 0.10, 1, 0.10),
            (18.0, 0.40, 0.08, 2, 0.08),
            (44.0, 0.60, 0.10, 3, 0.10),
            (68.0, 0.80, 0.10, 5, 0.10),
        ]
        if near_tie:
            plans[-2:] = [(14.0, 0.80, 0.099, 5, 0.10), (14.1, 0.80, 0.100, 5, 0.10)]
        policies = []
        for premium, fraction, extra, count, lift in plans:
            ramp = self.ramp_frac * grid.Pmax
            ramp[generators[:math.ceil(fraction * len(generators))]] *= 1 + extra
            ratings = grid.rateA.copy()
            ratings[hot[:count]] *= 1 + lift
            policies.append(Reinforcement(premium, np.maximum(grid.Pmin, self.pg0 - ramp),
                                           np.minimum(grid.Pmax, self.pg0 + ramp), ratings))
        return tuple(policies)

    def omc_halfspaces(self):
        # A constant AGC flow is within the day-ahead limit for all shocks.
        # Drop its two impossible triggers, keeping all corrective and ramp rows.
        with np.errstate(invalid="ignore", divide="ignore"):
            normals, thresholds = super().omc_halfspaces()
        constant = np.linalg.norm(self.flow_slope, axis=1) == 0
        if len(normals) and constant.any():
            keep = np.ones(len(normals), dtype=bool)
            keep[:2 * len(constant)] = np.tile(~constant, 2)
            normals, thresholds = normals[keep], thresholds[keep]
        if not (np.isfinite(normals).all() and np.isfinite(thresholds).all()):
            raise ValueError("Nonfinite OPF trigger halfspace")
        return normals, thresholds


@dataclass(frozen=True)
class GeneralOPFNullTask(IEEEExactNull):
    domain: str

    @property
    def d(self):
        return self.V_adv.shape[1]


def _complement(basis, d, required):
    Q = np.asarray(basis, dtype=float)
    if (Q.ndim != 2 or Q.shape[0] != d or Q.shape[1] > d - required
            or not np.allclose(Q.T @ Q, np.eye(Q.shape[1]), rtol=0, atol=1e-12)):
        raise ValueError(f"Expected an orthonormal basis with {required} residual dimensions")
    return Q, np.linalg.qr(Q, mode="complete")[0][:, Q.shape[1]:]


def make_opf_confirmation_suite(grid, *, seed, domain_name, n_archive=12, n_targets=12,
                                n_shift=12, near_tie=False, archive_basis=None):
    """Pair each available target with its N-2 day, retrying the whole pair together."""
    if min(n_archive, n_targets, n_shift) < 0:
        raise ValueError("Task counts must be nonnegative")
    outage = topology_agnostic_maintenance(grid) if n_shift else None
    archive_rng, target_rng, near_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))

    def day(rng, label, i, *, aligned=True, shifted=False, tie=near_tie):
        for _ in range(64):
            Pd = grid.bus[:, 2] * rng.uniform(0.96, 1.04) * rng.uniform(0.96, 1.04, len(grid.bus))
            cost = grid.gencost[:, 5] * np.exp(rng.normal(0.0, 0.08, len(grid.gen)))
            options = dict(Pd=Pd, cost=cost, domain_name=domain_name, near_tie=tie)
            try:
                target = (GeneralOPFTask(f"{domain_name}-{label}-{i}", grid, **options)
                          if aligned else None)
                shift = (GeneralOPFTask(f"{domain_name}-n2-{i}", outage, shift_kind="empirical_shift",
                                        **options) if shifted else None)
                return target, shift
            except RuntimeError as exc:
                if "infeasible" not in str(exc).lower():
                    raise
        raise RuntimeError(f"No feasible day-ahead dispatch in 64 attempts for {label} {i}")

    archives = [day(archive_rng, "archive", i)[0] for i in range(n_archive)]
    targets, shifts = [], []
    for i in range(max(n_targets, n_shift)):
        target, shift = day(target_rng, "target", i, aligned=i < n_targets, shifted=i < n_shift)
        if target is not None:
            targets.append(target)
        if shift is not None:
            shifts.append(shift)
    near = [day(near_rng, "near", i, tie=True)[0] for i in range(2)]
    # Residual contrasts use archive sensitivities only, including when workers
    # reconstruct controls with a supplied fitted basis.
    reference = archives or [day(archive_rng, "reference", 0)[0]]
    sensitivity = np.vstack([task._margin_sensitivities() for task in reference])
    gram = sensitivity.T @ sensitivity
    proxy = np.linalg.eigh(gram)[1][:, ::-1]
    Q, residual = _complement(proxy[:, :8] if archive_basis is None else archive_basis,
                              len(grid.active), 2)
    modes = np.linalg.eigh(residual.T @ gram @ residual)[1][:, -2:]
    adv = (residual @ modes).T
    nulls = [GeneralOPFNullTask(f"{domain_name}-null-{p:.3f}", p, Q, adv, proxy, domain_name)
             for p in _NULL_P]
    return ConfirmationSuite(archives, targets, shifts, nulls, targets, near)


def _validate_confirmation_dates(start, end, dry_run_dev):
    """Validate the entire requested interval before opening or decoding any returns."""
    def parse(key):
        text = str(key)
        if "2011" <= text[:4] <= "2017":
            raise PermissionError("KF49 dates 2011-01-01 through 2017-12-31 are always forbidden")
        if len(text) == 8 and text.isdigit():
            return datetime.strptime(text, "%Y%m%d").date()
        return date.fromisoformat(text)

    first, last = parse(start), parse(end)
    lo, hi = sorted((first, last))
    if lo <= date(2017, 12, 31) and hi >= date(2011, 1, 1):
        raise PermissionError("KF49 dates 2011-01-01 through 2017-12-31 are always forbidden")
    window = _DEV_WINDOW if dry_run_dev else _SEALED_WINDOW
    if lo < window[0] or hi > window[1]:
        raise PermissionError(f"KF49 access restricted to {window[0]} through {window[1]}")
    if first > last:
        raise ValueError("start must precede or equal end")
    return first, last


def _sealed_returns(stream, start, end):
    """Read only value-weighted observations admitted by the date gate.

    The authenticated distribution uses 49 comma-prefixed, eight-byte
    fields and CRLF (verified on the development window). Before the window
    inspect only date keys and record boundaries. Fail closed on layout drift.
    """
    start, end = _validate_confirmation_dates(start, end, False)
    first, last = (d.strftime("%Y%m%d").encode() for d in (start, end))
    header = next((line for line in stream if line.startswith(b",")), b"")
    if tuple(header.decode("ascii").strip().split(",")[1:]) != kf._INDUSTRIES:
        raise ValueError("Unexpected KF49 column ordering")
    rows = []
    field_bytes = 8 * len(kf._INDUSTRIES)
    while True:
        day = stream.read(8)
        if not day or day.startswith((b"\r", b"\n")):
            break
        if len(day) != 8 or not day.isdigit():
            raise PermissionError("Unrecognized KF49 record boundary")
        if day > last:
            break
        if day < first:
            if rows:
                raise PermissionError("Out-of-window KF49 date inside the confirmation panel")
            stream.seek(field_bytes, os.SEEK_CUR)
            if stream.read(2) != b"\r\n":
                raise PermissionError("Unexpected KF49 record width before confirmation")
            continue
        key = day.decode("ascii")
        _validate_confirmation_dates(key, key, False)
        line = stream.readline()
        row = np.fromstring(line[1:], sep=",")
        if not line.startswith(b",") or row.size != 49 or not np.isfinite(row).all():
            raise ValueError("Invalid daily KF49 record")
        if not np.any((row == -99.99) | (row == -999.0)):
            rows.append(row)
        if day == last:
            break
    if len(rows) <= 49:
        raise ValueError("Too few complete observations for a 49-dimensional covariance")
    return np.asarray(rows) / 100.0


def load_kf49_confirmation(data_dir=None, *, dry_run_dev=True, unlock_receipt=None,
                           use_fixture=False) -> kf.KF49Data:
    if dry_run_dev:
        start, end = _validate_confirmation_dates(*_DEV_WINDOW, True)
        if not use_fixture:
            folder = data_dir if data_dir is not None else os.getenv("KF49_DATA_DIR", kf._DEFAULT_DIR)
            if "case300" in str((Path(folder) / kf.KF49_FILENAME).resolve()).lower():
                raise PermissionError("case300 is sealed")
        return kf.load_kf49(data_dir, start_date=start, end_date=end, use_fixture=use_fixture)
    if use_fixture:
        raise PermissionError("A KF49 fixture is forbidden in sealed mode")
    _require_unlock(unlock_receipt)
    start, end = _validate_confirmation_dates(*_SEALED_WINDOW, False)
    folder = data_dir if data_dir is not None else os.getenv("KF49_DATA_DIR", kf._DEFAULT_DIR)
    with (Path(folder) / kf.KF49_FILENAME).open("rb") as archive:
        digest = kf._stream_sha256(archive)
        if digest != kf.KF49_SHA256:
            raise PermissionError("Sealed KF49 ZIP failed SHA-256 verification")
        archive.seek(0)
        with ZipFile(archive) as zf, zf.open("49_Industry_Portfolios_Daily.csv") as stream:
            daily = _sealed_returns(stream, start, end)
    covariance = np.cov(daily, rowvar=False)
    L_std = np.linalg.cholesky(covariance)
    V = -np.stack([kf._spread(*legs) for legs in kf._BOOKS]) @ L_std
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    rotated = -np.stack([kf._spread(*legs) for legs in kf._ROTATED_BOOKS]) @ L_std
    V_adv = np.linalg.qr(np.vstack((V, rotated)).T)[0][:, 4:].T
    pca = np.linalg.svd(L_std, full_matrices=False)[2].T
    return kf.KF49Data(daily, kf._INDUSTRIES, digest, covariance, L_std, V, V_adv, pca)


def make_kf49_confirmation_suite(data, *, seed, n_archive=12, n_scalar_targets=12,
                                 n_rs_targets=48, archive_basis=None):
    if min(n_archive, n_scalar_targets, n_rs_targets) < 0:
        raise ValueError("Task counts must be nonnegative")
    streams = np.random.SeedSequence(seed).spawn(4)

    def regimes(label, count, stream):
        rng = np.random.default_rng(stream)
        parity = 1 if label == "archive" else -1
        patterns = kf._POLARITIES[kf._POLARITIES.prod(axis=1) == parity]
        tasks = []
        for i in range(count):
            if i % len(patterns) == 0:
                order = rng.permutation(patterns)
            bg_w = rng.standard_normal(49)
            bg_w /= np.linalg.norm(bg_w @ data.L_std)
            tasks.append(kf.KF49Task(f"kf49_{label}_{i:02d}", data, order[i % len(patterns)],
                                     rng.uniform(0.5, 3.0), bg_w, near_tie=label == "near"))
        return tasks

    shifts = [kf.KF49Task(f"kf49_shift_{p:.3f}", data, np.ones(4), 1.0, np.zeros(49),
                          shift_volatility=kf._null_volatility(p))
              for p in (0.005, 0.010, 0.018)]
    basis = np.linalg.qr(data.V_true.T)[0] if archive_basis is None else archive_basis
    _, residual = _complement(basis, 49, 4)
    controls = replace(data, V_adv=residual[:, :4].T)
    nulls = [kf.KF49Task(f"kf49_null_{p:.3f}", controls, np.ones(4), 1.0, np.zeros(49), p_null=p)
             for p in _NULL_P]
    return ConfirmationSuite(
        regimes("archive", n_archive, streams[0]),
        regimes("target", n_scalar_targets, streams[1]),
        shifts, nulls,
        regimes("rs", n_rs_targets, streams[2]),
        regimes("near", 2, streams[3]),
    )
