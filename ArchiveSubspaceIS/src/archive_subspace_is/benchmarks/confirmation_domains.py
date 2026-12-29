"""Two confirmation domains. Importing this module never opens a data asset."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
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

PROJECT = Path(__file__).resolve().parents[3]
PLAN = PROJECT / "workflow/02_plan"
CONFIRM_MANIFEST = PLAN / "protocol_manifest_confirm_v1.json"
CONFIRM_MANIFEST_SHA256 = "3173c7f2b582980a9d47524a4a7f14f4537ad743cb3d0e9402c1ea1d7f603098"
V22_MANIFEST_SHA256 = "bb457d5aed1a765202d8c6413aa28ef4fc80c442cd812070169fbaff0d371da9"
RESERVATION_REGISTRY = PLAN / ".sealed_confirmation_v1_reservation.json"
FEATURES = ("k_wishart_over_d", "top_eigenvalue_gap", "pilot_hit_rate", "max_sign_margin")
CASE300_PATH = PROJECT / "data" / "pglib_opf_case300_ieee.m"
_DEV_CASE_NAMES = ("pglib_opf_case57_ieee.m", "pglib_opf_case118_ieee.m")
_KF_FILENAME = "49_Industry_Portfolios_daily_CSV.zip"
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


def _asset_path(path, names):
    """Validate the original path before any resolution, digest or data read."""
    path = Path(path)
    if (path.name not in names or any(p.is_symlink() for p in (path, *path.parents))
            or "case300" in str(path.parent).lower() or "case300" in str(path.parent.resolve()).lower()):
        raise PermissionError("Unexpected or symlinked benchmark input path")
    return path


def _document_digest(path, label):
    if not path:
        raise PermissionError(f"Missing {label} JSON path")
    try:
        _guard_path(path)
        # Hash the exact bytes parsed, even if another process replaces the file.
        digest = hashlib.sha256()
        data = bytearray()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
                data.extend(chunk)
        obj = json.loads(data)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        raise PermissionError(f"Cannot read {label} JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise PermissionError(f"Expected a JSON object for {label}")
    return obj, digest.hexdigest()


def _read_document(path, label):
    return _document_digest(path, label)[0]


def confirmation_manifest():
    spec, digest = _document_digest(CONFIRM_MANIFEST, "confirmation manifest")
    if digest != CONFIRM_MANIFEST_SHA256:
        raise PermissionError("Confirmation manifest SHA-256 mismatch")
    return spec


def _sha256(path):
    with path.open("rb") as handle:
        return kf._stream_sha256(handle)


def confirmation_sources():
    sources = [PROJECT / "scripts/run_sealed_confirmation.py", PROJECT / "scripts/run_phase2_dev_study.py"]
    sources.extend(p for p in sorted((PROJECT / "src").rglob("*.py")) if p.name != "supply_recourse.py")
    return {str(p.relative_to(PROJECT)): _sha256(p) for p in sources}


def _code_sha(sources):
    return hashlib.sha256(json.dumps(sources, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_frozen_predictor(path):
    """Validate the exported logistic model without fitting or reordering features."""
    return _validated_predictor(_read_document(path, "frozen predictor"))


def _validated_predictor(doc):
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


def _prepared_spec(cfg, domain, sources):
    """The partition-independent metadata recorded by the v2.2 bank producer."""
    keys = ("protocol", "seed", "suite_seed", "smoke", "n_archive", "n_targets",
            "n_archive_draws", "q0", "k_max", "n_mc", "alpha_rank")
    spec = {key: cfg[key] for key in keys}
    spec.update(domain=domain, n_oracle=cfg["n_oracle"][domain], **sources)
    if domain == "kf49":
        spec["use_fixture"] = cfg["use_kf49_fixture"]
    return spec


def _promotion_evidence(summary_path, predictor_path):
    summary, summary_sha = _document_digest(summary_path, "v2.2 summary")
    cfg = summary.get("config")
    if (not isinstance(cfg, dict) or cfg.get("smoke") is not False
            or cfg.get("use_kf49_fixture") is not False
            or summary.get("protocol_version", "2.2") != "2.2"
            or any(type(cfg.get(k)) is not int or cfg[k] < 1
                   for k in ("num_shards", "ieee_replay_block_size"))):
        raise PermissionError("Expected a full v2.2 development configuration")

    # Library callers may have only src on their import path.
    if str(PROJECT / "scripts") not in sys.path:
        sys.path.insert(0, str(PROJECT / "scripts"))
    import run_phase2_v22_study as study

    def valid_digest(value):
        return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None

    try:
        if not study.full_design(cfg):
            raise PermissionError("Require the full v2.2 development design")
        recomputed = study.v2_2_promotion_scorecard(summary)
        # Compare the entire card, including every gate's checks and diagnostics.
        # JSON equality distinguishes a boolean from a numeric 0 or 1.
        card = summary["v2_2_promotion_scorecard"]
        if (recomputed["all_passed"] is not True or recomputed["primary_arm"] != _PRIMARY
                or json.dumps(card, sort_keys=True, allow_nan=False)
                != json.dumps(recomputed, sort_keys=True, allow_nan=False)):
            raise PermissionError("Failed or inconsistent v2.2 promotion scorecard")

        prepared = summary["prepared_archives"]
        provenance = summary["provenance"]
        sources = study.source_provenance()
        identity = study.batch_identity(cfg, prepared, sources)
        if (set(prepared) != set(study.DOMAINS)
                or any(not valid_digest(meta["npz_sha256"]) or meta["spec"] != _prepared_spec(cfg, d, sources)
                       for d, meta in prepared.items())
                or provenance != identity["provenance"] or summary["batch"] != identity["batch"]
                or provenance["manifest_sha256"] != V22_MANIFEST_SHA256
                or provenance["input_sha256"] != {"ieee118": CASE118_SHA256, "kf49": kf.KF49_SHA256}):
            raise PermissionError("Inconsistent development batch or prepared archive provenance")
        release = summary["release_digests"]
        shards = release["shard_sha256"]
        if (not isinstance(shards, dict) or len(shards) != cfg["num_shards"]
                or any(not valid_digest(shards.get(f"shard_{i:04d}.json")) for i in range(len(shards)))
                or len(set(shards.values())) != len(shards)):
            raise PermissionError("Incomplete or invalid development shard digests")
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        raise PermissionError(f"Incomplete or malformed development evidence: {exc}") from exc

    document, predictor_sha = _document_digest(predictor_path, "frozen predictor")
    model = _validated_predictor(document)
    if (release != dict(shard_sha256=shards, frozen_predictor_sha256=predictor_sha)
            or model.get("source_code_sha") != provenance["source_code_sha"]
            or model.get("smoke", False) is not False or model.get("protocol", "2.2") != "2.2"
            or model.get("primary", _PRIMARY) != _PRIMARY
            or set(model["feature_names"]) != set(FEATURES)):
        raise PermissionError("Frozen predictor does not match the promoted development release")
    return model, dict(v22_summary_sha256=summary_sha, frozen_predictor_sha256=predictor_sha)


def rehearsal_eligible(summary, *, manifest=None):
    """Apply the same frozen fixture, replay and pipeline checks at export and unlock."""
    spec = manifest or confirmation_manifest()
    req = spec["unlock_preconditions"]["release_eligible_rehearsal_requirements"]
    try:
        cfg = summary["config"]
        meta = summary["prepared_archives"]
        checks = summary["rehearsal_checks"]
        return (
            summary["dry_run_dev_passed"] is True and cfg["rehearsal"] is True
            and cfg["seeds"] == spec["confirmation_seeds"]
            and all(cfg[k] is req[k] for k in ("dry_run_dev", "smoke", "use_kf49_fixture"))
            and cfg["predictor"] is not None and bool(cfg["frozen_predictor_sha256"])
            and meta["ieee300"]["asset_sha256"] == req["opf_case_sha256"]
            and meta["kf49_2018_2025"]["asset_sha256"] == kf.KF49_SHA256
            and meta["kf49_2018_2025"]["window"] == req["kf49_window"]
            and all(cfg["design"][domain][key] == req[requirement]
                    for domain in ("ieee300", "kf49_2018_2025")
                    for key, requirement in (("dev_replays", "rehearsal_replays_per_task"),
                                              ("shift_replays", "rehearsal_shift_replays"),
                                              ("null_replays", "rehearsal_null_replays")))
            and all(checks[k] is True for k in
                    ("complete_panels", "replay_bracket", "exact_controls", "predictor_applied"))
            and set(summary["endpoints"]) == {"C1", "C2", "C3", "C4", "C5"}
        )
    except (KeyError, TypeError):
        return False


def _live_evidence(summary_path, predictor_path, rehearsal_path):
    model, evidence = _promotion_evidence(summary_path, predictor_path)
    rehearsal, rehearsal_sha = _document_digest(rehearsal_path, "development rehearsal")
    sources = confirmation_sources()
    manifest = confirmation_manifest()
    code_sha = _code_sha(sources)
    if (rehearsal.get("rehearsal_eligible_for_live_unlock") is not True
            or not rehearsal_eligible(rehearsal, manifest=manifest)
            or rehearsal.get("frozen_predictor_sha256") != evidence["frozen_predictor_sha256"]
            or rehearsal.get("confirm_manifest_sha256") != CONFIRM_MANIFEST_SHA256
            or rehearsal["config"].get("manifest_sha256") != CONFIRM_MANIFEST_SHA256
            or rehearsal["config"]["frozen_predictor_sha256"] != evidence["frozen_predictor_sha256"]
            or rehearsal["config"]["predictor"] != model
            or rehearsal["config"].get("code_sha") != code_sha
            or rehearsal["config"].get("source_sha256") != sources):
        raise PermissionError("Require a release-eligible rehearsal for this code, manifest and predictor")
    evidence.update(dry_run_summary_sha256=rehearsal_sha, confirm_manifest_sha256=CONFIRM_MANIFEST_SHA256,
                    seeds=manifest["confirmation_seeds"], code_sha=code_sha)
    return model, evidence


class _VerifiedReceipt(dict):
    """A copied receipt or a promotion-only check cannot authorize a loader."""


def _check_reservation(path, evidence):
    record, digest = _document_digest(path, "live reservation")
    if (record.get("state") != "running_prepare" or record.get("execute_sealed") is not True
            or record.get("pending") != ["prepare"] or record.get("finished") != {}
            or not isinstance(record.get("output_dir"), str) or not Path(record["output_dir"]).is_absolute()
            or any(record.get(k) != v for k, v in evidence.items())):
        raise PermissionError("Require a matching live preparation reservation")
    return digest


def verify_confirmation_unlock(v22_summary_path, frozen_predictor_path, *, dry_run_summary_path=None,
                               reservation_path=None, require_live_release=True):
    if require_live_release:
        model, evidence = _live_evidence(v22_summary_path, frozen_predictor_path, dry_run_summary_path)
        path = Path(reservation_path or RESERVATION_REGISTRY)
        digest = _check_reservation(path, evidence)
    else:
        model, evidence = _promotion_evidence(v22_summary_path, frozen_predictor_path)
    receipt = _VerifiedReceipt(verified=True, protocol_version="2.2", primary_arm=_PRIMARY,
                               frozen_predictor=model, live=require_live_release, evidence=evidence)
    if require_live_release:
        receipt.update(registry=str(path), reservation_sha256=digest)
    receipt._issued = json.dumps(receipt, sort_keys=True)
    return receipt


def _require_unlock(receipt):
    try:
        valid = (isinstance(receipt, _VerifiedReceipt) and receipt.get("live") is True
                 and receipt._issued == json.dumps(receipt, sort_keys=True)
                 and receipt["registry"] == str(RESERVATION_REGISTRY)
                 and receipt["reservation_sha256"] == _check_reservation(RESERVATION_REGISTRY, receipt["evidence"]))
    except (AttributeError, TypeError, ValueError, KeyError, OSError):
        valid = False
    if not valid:
        raise PermissionError("A current live unlock receipt from verify_confirmation_unlock is required")


def load_pglib_confirmation_case(path, *, dry_run_dev=True, unlock_receipt=None) -> Grid:
    if dry_run_dev:
        path = _asset_path(path, _DEV_CASE_NAMES)
        # The development loader checks both authorized hashes and all dimensions.
        return load_pglib_case(path)
    path = _asset_path(path, (CASE300_PATH.name,))
    if path.resolve() != CASE300_PATH:
        raise PermissionError("Expected the registered IEEE-300 location")
    _require_unlock(unlock_receipt)
    with path.open("rb") as handle:
        digest = kf._stream_sha256(handle)
        if digest != CASE300_SHA256:
            raise PermissionError("Sealed IEEE-300 case failed SHA-256 verification")
        handle.seek(0)
        source = handle.read().decode("utf-8")
    bus, gen, branch, cost = (_table(source, name) for name in ("bus", "gen", "branch", "gencost"))
    gen, branch, cost = _active_power_tables(bus, gen, branch, cost)
    if (len(bus), (bus[:, 2] > 0).sum(), len(branch)) != (300, 191, 411):
        raise ValueError("Unexpected IEEE-300 bus, demand or in-service branch count")
    return _grid(bus, gen, branch, cost, digest)


def _linear_costs(cost):
    """MATPOWER polynomial coefficients descend from degree NCOST - 1 to zero."""
    if cost.ndim != 2 or cost.shape[1] < 4 or np.any(cost[:, 0] != 2):
        raise ValueError("Expected polynomial MATPOWER generator costs")
    n_coeff = cost[:, 3]
    if not np.all((n_coeff >= 2) & (n_coeff == np.floor(n_coeff)) & (4 + n_coeff <= cost.shape[1])):
        raise ValueError("Invalid MATPOWER polynomial coefficient count")
    linear = cost[np.arange(len(cost)), 4 + n_coeff.astype(int) - 2]
    if not np.isfinite(linear).all():
        raise ValueError("Nonfinite generator linear cost")
    return linear


def _active_power_tables(bus, gen, branch, cost):
    if np.count_nonzero(bus[:, 1] == 3) != 1:
        raise ValueError("Expected exactly one reference bus")
    if len(cost) == 2 * len(gen):
        cost = cost[:len(gen)]  # The second block prices reactive power only.
    elif len(cost) != len(gen):
        raise ValueError("Expected one active-power cost row per generator")
    _linear_costs(cost)
    active = (gen[:, 7] > 0) & (gen[:, 8] > 0)
    branch = branch[branch[:, 10] > 0]
    if np.any(branch[:, 3] == 0) or not np.isfinite(branch[:, 3]).all():
        raise ValueError("In-service branch reactances must be finite and nonzero")
    if np.any(branch[:, 9] != 0):
        raise ValueError("Nonzero phase shifts require DC shift injections, unsupported by _grid")
    return gen[active], branch, cost[active]


def topology_agnostic_maintenance(grid: Grid) -> Grid:
    """Maximize disjoint removed capacity, breaking ties in physical circuit order."""
    indices = {number: i for i, number in enumerate(grid.bus[:, 0])}
    ends = np.array([(indices[a], indices[b]) for a, b in grid.branch[:, :2]])
    eligible = (np.bincount(ends.ravel())[ends] >= 3).all(axis=1)
    adjacency = [[] for _ in grid.bus]
    for circuit, (a, b) in enumerate(ends):
        adjacency[a].append((b, circuit))
        adjacency[b].append((a, circuit))

    def connected(outage):
        seen = {0}
        queue = [0]
        for bus in queue:
            for neighbor, circuit in adjacency[bus]:
                if circuit not in outage and neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        return len(seen) == len(grid.bus)

    def best(mask):
        pairs = combinations(np.flatnonzero(mask), 2)
        disjoint = ((i, j) for i, j in pairs if len(set(ends[i]) | set(ends[j])) == 4)
        # Stable capacity order keeps circuit-order ties and avoids searching
        # lower-rated pairs once the best connected outage is found.
        ordered = sorted(disjoint, key=lambda p: -(grid.rateA[p[0]] + grid.rateA[p[1]]))
        return next((pair for pair in ordered if connected(pair)), None)

    for voltage in np.unique(grid.bus[:, 9])[::-1]:
        outage = best(eligible & (grid.bus[ends, 9] == voltage).all(axis=1))
        if outage is not None:
            break
    else:
        outage = best(eligible)
    if outage is None:
        raise ValueError("No connectivity-preserving disjoint outage satisfies the degree requirement")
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
        volatility = np.linalg.norm(self.flow_slope, axis=1)
        sensitivity = np.max(np.abs(self._G) * volatility[:, None], axis=0)
        generators = np.argsort(-sensitivity, kind="stable")
        utilization = np.round(np.abs(self.flow0) / grid.rateA, 9)
        hot = np.lexsort((-volatility / grid.rateA, -utilization))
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
    linear_costs = _linear_costs(grid.gencost)
    outage = topology_agnostic_maintenance(grid) if n_shift else None
    archive_rng, target_rng, near_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))

    def day(rng, label, i, *, aligned=True, shifted=False, tie=near_tie):
        for _ in range(64):
            Pd = grid.bus[:, 2] * rng.uniform(0.96, 1.04) * rng.uniform(0.96, 1.04, len(grid.bus))
            cost = linear_costs * np.exp(rng.normal(0.0, 0.08, len(grid.gen)))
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
        text = key.decode("ascii") if isinstance(key, bytes) else str(key)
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
    """Skip historical records without decoding returns and stop at the first block boundary."""
    start, end = _validate_confirmation_dates(start, end, False)
    first, last = (d.strftime("%Y%m%d").encode() for d in (start, end))
    title = b""
    for header in stream:
        if header.startswith(b","):
            if b"average value weighted returns" not in title:
                raise ValueError("Missing KF49 value-weighted block title")
            break
        if header.strip():
            title = header.strip().lower()
            if title.replace(b"-", b" ").startswith((b"average equal weighted", b"equal weighted")):
                raise ValueError("Missing KF49 value-weighted block")
    else:
        raise ValueError("Missing KF49 column header")
    if tuple(header.decode("ascii").strip().split(",")[1:]) != kf._INDUSTRIES:
        raise ValueError("Unexpected KF49 column ordering")
    rows = []
    years = {year: 0 for year in range(start.year, end.year + 1)}
    previous = None
    first_complete = None
    for line in stream:
        day = line[:8]
        if not day.isdigit() or day > last:
            break
        if previous is not None and day <= previous:
            raise ValueError("Non-increasing date order in KF49 stream")
        if day < first:
            continue
        previous = day
        key, _ = _validate_confirmation_dates(day, day, False)
        if line[8:9] != b"," or line.count(b",") != 49:
            raise ValueError("Invalid daily KF49 record")
        row = np.fromstring(line[9:], sep=",")
        if row.size != 49 or not np.isfinite(row).all():
            raise ValueError("Invalid daily KF49 record")
        if not np.any((row == -99.99) | (row == -999.0)):
            first_complete = first_complete or day
            years[key.year] += 1
            rows.append(row)
        if day == last:
            break
    if len(rows) <= 49:
        raise ValueError("Too few complete observations for a 49-dimensional covariance")
    # The live loader always requests the entire panel. Short synthetic windows
    # still need enough complete rows to support a 49-dimensional covariance.
    if (start, end) == _SEALED_WINDOW and (
            min(years.values()) < 240 or first_complete > b"20180107" or previous != last):
        raise ValueError("Incomplete KF49 trading-day coverage for 2018–2025")
    return np.asarray(rows) / 100.0


def load_kf49_confirmation(data_dir=None, *, dry_run_dev=True, unlock_receipt=None,
                           use_fixture=False) -> kf.KF49Data:
    window = _DEV_WINDOW if dry_run_dev else _SEALED_WINDOW
    start, end = _validate_confirmation_dates(*window, dry_run_dev)
    if use_fixture:
        if not dry_run_dev:
            raise PermissionError("A KF49 fixture is forbidden in sealed mode")
        return kf.load_kf49(data_dir, start_date=start, end_date=end, use_fixture=True)
    folder = data_dir if data_dir is not None else os.getenv("KF49_DATA_DIR", kf._DEFAULT_DIR)
    path = _asset_path(Path(folder) / kf.KF49_FILENAME, (_KF_FILENAME,))
    if dry_run_dev:
        return kf.load_kf49(path.parent, start_date=start, end_date=end, use_fixture=False)
    _require_unlock(unlock_receipt)
    with path.open("rb") as archive:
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
