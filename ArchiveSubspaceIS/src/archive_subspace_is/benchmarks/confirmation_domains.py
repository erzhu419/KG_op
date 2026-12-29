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
from scipy.linalg import expm
from scipy.optimize import linprog

from . import TaskSpec, ieee_corrective_opf as opf, kf49_nonlinear as kf
from .ieee_corrective_opf import (
    CASE57_SHA256, CASE118_SHA256, Grid, IEEE118Task, IEEEExactNull,
    Reinforcement, _table, load_pglib_case,
)

PROJECT = Path(__file__).resolve().parents[3]
PLAN = PROJECT / "workflow/02_plan"
CONFIRM_VERSION = "confirm_v1.1b"
CONFIRM_MANIFEST = PLAN / "protocol_manifest_confirm_v1_1b.json"
CONFIRM_MANIFEST_SHA256 = "eaf4ce1205a3e20c270406d3842c69baec76d1cf41636c9e32ef1a89bbe40732"
CONFIRM_V1_0_MANIFEST = PLAN / "protocol_manifest_confirm_v1.json"
CONFIRM_V1_0_MANIFEST_SHA256 = "3173c7f2b582980a9d47524a4a7f14f4537ad743cb3d0e9402c1ea1d7f603098"
CONFIRM_V1_1_MANIFEST = PLAN / "protocol_manifest_confirm_v1_1.json"
CONFIRM_V1_1_MANIFEST_SHA256 = "21838f9ef7257299807c5097f93df7d032ad1dee6dd76bc9a75bd6c6f8df7b72"
CONFIRM_V1_1A_MANIFEST = PLAN / "protocol_manifest_confirm_v1_1a.json"
CONFIRM_V1_1A_MANIFEST_SHA256 = "3e2ea4f4df091b845c079743ae408ce68160aff4c9469a240eeb86e89c5ee9f6"
PRIOR_FAILED_RECEIPT = (PROJECT / "workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal"
                        / "03_failed_terminal_prepare_receipt_confirm_v1_1.json")
PRIOR_FAILED_RECEIPT_SHA256 = "4acdf0008c3da942a7d2c8700430571cf0f97111556af9748213f45dbe3323d8"
PRIOR_V1_1A_FAILED_RECEIPT = PRIOR_FAILED_RECEIPT.parent / "03b_failed_terminal_shard0088_receipt_confirm_v1_1a.json"
PRIOR_V1_1A_FAILED_RECEIPT_SHA256 = "e7f7d7f86d02476ae0bbebcb3476c985e059557444099df554144c6d3ab29614"
PRIOR_CONFIRMATION_PINS = dict(
    confirm_v1_0_manifest_sha256=CONFIRM_V1_0_MANIFEST_SHA256,
    confirm_v1_1_manifest_sha256=CONFIRM_V1_1_MANIFEST_SHA256,
    confirm_v1_1a_manifest_sha256=CONFIRM_V1_1A_MANIFEST_SHA256,
    prior_failed_receipt_sha256=PRIOR_FAILED_RECEIPT_SHA256,
    prior_v1_1a_failed_receipt_sha256=PRIOR_V1_1A_FAILED_RECEIPT_SHA256,
)
V22_MANIFEST_SHA256 = "bb457d5aed1a765202d8c6413aa28ef4fc80c442cd812070169fbaff0d371da9"
ROUND4 = PROJECT / "workflow/03_diagnosis/batch_004_phase2_dev_v22_and_confirm_prep"
RESERVATION_REGISTRY = PLAN / ".sealed_confirmation_v1_1b_reservation.json"
LIVE_SEEDS = dict(suite_seed=202901, stream_seed=20290101, bootstrap_seed=20290102)
REHEARSAL_SEEDS = dict(suite_seed=20290199, stream_seed=2029019901, bootstrap_seed=2029019902)
FEATURES = ("k_wishart_over_d", "top_eigenvalue_gap", "pilot_hit_rate", "max_sign_margin")
CASE300_PATH = PROJECT / "data" / "pglib_opf_case300_ieee.m"
_DEV_CASE_NAMES = ("pglib_opf_case57_ieee.m", "pglib_opf_case118_ieee.m")
_KF_FILENAME = "49_Industry_Portfolios_daily_CSV.zip"
CASE300_SHA256 = "7ecf056d5942135765200ad7ae8791c28f0d35fb1dc888ba2c32dfc950f3c2f5"
_PRIMARY = "focused_G_C_sqrt"
_NULL_P = (0.005, 0.010, 0.020)
_DEV_WINDOW = (date(1999, 1, 1), date(2010, 12, 31))
_SEALED_WINDOW = (date(2018, 1, 1), date(2025, 12, 31))
_OPF, _KF = "ieee300", "kf49_2018_2025"
_BUDGETS = (128, 256, 512)
_SCALAR_GROUPS = ("aligned", "shift", "exact_null")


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
    # Preserve transient I/O errors for the stage ledger. Absent, unauthorized
    # and malformed evidence are terminal custody failures.
    except (FileNotFoundError, PermissionError, TypeError, ValueError, RuntimeError) as exc:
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
    original, original_digest = _document_digest(CONFIRM_V1_0_MANIFEST, "original confirmation manifest")
    if (original_digest != CONFIRM_V1_0_MANIFEST_SHA256
            or original_digest != spec["supersedes_manifest"]["sha256"]
            or original["protocol_version"] != "confirm_v1.0"):
        raise PermissionError("Original confirmation manifest SHA-256 mismatch")
    addendum = spec["pre_simulation_parser_addendum"]
    prior, prior_digest = _document_digest(CONFIRM_V1_1_MANIFEST, "confirm_v1.1 manifest")
    if (prior_digest != CONFIRM_V1_1_MANIFEST_SHA256
            or prior_digest != addendum["supersedes_v1_1_manifest_sha256"]
            or prior["protocol_version"] != "confirm_v1.1"):
        raise PermissionError("Prior confirm_v1.1 manifest SHA-256 mismatch")
    receipt, receipt_digest = _document_digest(PRIOR_FAILED_RECEIPT, "prior failed receipt")
    if (receipt_digest != PRIOR_FAILED_RECEIPT_SHA256
            or receipt_digest != addendum["preserved_failed_terminal_receipt_sha256"]):
        raise PermissionError("Prior failed receipt SHA-256 mismatch")
    failure = receipt.get("failure")
    if (receipt.get("confirm_manifest_sha256") != prior_digest
            or receipt.get("state") != "failed_terminal" or receipt.get("finished") != {}
            or not isinstance(failure, dict) or failure.get("stage") != "prepare"):
        raise PermissionError("Expected a failed_terminal prepare receipt with no finished stages")

    solver = spec["solver_numerical_fallback_addendum"]
    v1_1a, v1_1a_digest = _document_digest(CONFIRM_V1_1A_MANIFEST, "confirm_v1.1a manifest")
    if (v1_1a_digest != CONFIRM_V1_1A_MANIFEST_SHA256
            or v1_1a_digest != solver["supersedes_v1_1a_manifest_sha256"]
            or v1_1a.get("protocol_version") != "confirm_v1.1a"):
        raise PermissionError("Prior confirm_v1.1a manifest SHA-256 mismatch")
    receipt, receipt_digest = _document_digest(PRIOR_V1_1A_FAILED_RECEIPT, "prior v1.1a failed receipt")
    if (receipt_digest != PRIOR_V1_1A_FAILED_RECEIPT_SHA256
            or receipt_digest != solver["preserved_failed_terminal_v1_1a_receipt_sha256"]):
        raise PermissionError("Prior v1.1a failed receipt SHA-256 mismatch")
    finished, failure = receipt.get("finished"), receipt.get("failure")
    if (receipt.get("confirm_manifest_sha256") != v1_1a_digest
            or receipt.get("state") != "failed_terminal" or not isinstance(finished, dict) or "reduce" in finished
            or not isinstance(failure, dict) or failure.get("stage") != solver["failed_stage"]
            or not isinstance(failure.get("message"), str) or "HiGHS Status 15" not in failure["message"]):
        raise PermissionError("Expected an unreduced failed_terminal shard receipt with HiGHS Status 15")
    if (spec["protocol_version"] != CONFIRM_VERSION or spec["confirmation_seeds"] != LIVE_SEEDS
            or spec["rehearsal_seeds"] != REHEARSAL_SEEDS
            or not set(LIVE_SEEDS.values()).isdisjoint(REHEARSAL_SEEDS.values())):
        raise PermissionError(f"Expected {CONFIRM_VERSION} with disjoint registered random streams")
    return spec


def _sha256(path):
    with path.open("rb") as handle:
        return kf._stream_sha256(handle)


def _valid_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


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


def _verify_round4(root, prov):
    """Authenticate each file in the registered review directory before release."""
    for name, key in (
        ("05_plan_fidelity_and_integrity_audit.md", "round4_dossier_sha256"),
        ("03_web_diagnosis.md", "round4_web_diagnosis_sha256"),
        ("attachments/ArchiveSubspaceIS_R4_delta.md", "round4_ruling_delta_sha256"),
    ):
        path = root / name
        try:
            _guard_path(path)
            if not path.is_file() or path.resolve() != path.absolute() or _sha256(path) != prov[key]:
                raise PermissionError("missing, redirected or altered review artifact")
        except (FileNotFoundError, PermissionError, RuntimeError) as exc:
            raise PermissionError(f"Cannot authenticate Round 4 {name}: {exc}") from exc


def _verify_v22_pins(summary, summary_sha, predictor_sha, prov):
    """An internally consistent alternative development release is ineligible."""
    if (summary_sha != prov["v2_2_summary_sha256"]
            or summary["batch"] != prov["v2_2_batch_id"]
            or summary["provenance"]["source_code_sha"] != prov["v2_2_source_code_sha"]
            or V22_MANIFEST_SHA256 != prov["v2_2_manifest_sha256"]
            or predictor_sha != prov["frozen_predictor_v22_sha256"]):
        raise PermissionError("Require the exact pinned v2.2 summary, batch, sources and predictor")


def _promotion_evidence(summary_path, predictor_path):
    prov = confirmation_manifest()["amendment_provenance"]
    _verify_round4(ROUND4, prov)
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

    try:
        if not study.full_design(cfg):
            raise PermissionError("Require the full v2.2 development design")
        recomputed = study.v2_2_promotion_scorecard(summary)
        # Compare the entire card, including every gate's checks and diagnostics.
        # JSON equality distinguishes a boolean from a numeric 0 or 1.
        card = summary["v2_2_promotion_scorecard"]
        if (recomputed["all_passed"] is not False or recomputed["primary_arm"] != _PRIMARY
                or "incomplete_evidence" in recomputed
                or json.dumps(card, sort_keys=True, allow_nan=False)
                != json.dumps(recomputed, sort_keys=True, allow_nan=False)):
            raise PermissionError("Require the original, complete, failed v2.2 promotion scorecard")

        prepared = summary["prepared_archives"]
        provenance = summary["provenance"]
        sources = study.source_provenance()
        identity = study.batch_identity(cfg, prepared, sources)
        if (set(prepared) != set(study.DOMAINS)
                or any(not _valid_digest(meta["npz_sha256"]) or meta["spec"] != _prepared_spec(cfg, d, sources)
                       for d, meta in prepared.items())
                or provenance != identity["provenance"] or summary["batch"] != identity["batch"]
                or provenance["manifest_sha256"] != V22_MANIFEST_SHA256
                or provenance["input_sha256"] != {"ieee118": CASE118_SHA256, "kf49": kf.KF49_SHA256}):
            raise PermissionError("Inconsistent development batch or prepared archive provenance")
        release = summary["release_digests"]
        shards = release["shard_sha256"]
        if (not isinstance(shards, dict) or len(shards) != cfg["num_shards"]
                or any(not _valid_digest(shards.get(f"shard_{i:04d}.json")) for i in range(len(shards)))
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
        raise PermissionError("Frozen predictor does not match the development release")
    _verify_v22_pins(summary, summary_sha, predictor_sha, prov)
    return model, dict(v22_summary_sha256=summary_sha, frozen_predictor_sha256=predictor_sha,
                       **PRIOR_CONFIRMATION_PINS,
                       round4_ruling_delta_sha256=prov["round4_ruling_delta_sha256"],
                       v22_original_all_passed=recomputed["all_passed"])


def predictors_complete(reports, cfg=None):
    """Require one prediction and a defined label per task at each budget and in the pool."""
    try:
        n = 45
        if cfg is not None and "design" in cfg:
            n = sum(cfg["design"][d]["counts"][g] for d in (_OPF, _KF) for g in _SCALAR_GROUPS)
        for key in (*map(str, _BUDGETS), "pooled"):
            report = reports[key]
            expected = n * len(_BUDGETS) if key == "pooled" else n
            def _is_bool(value):
                return isinstance(value, (bool, np.bool_))

            if (report["evaluated"] is not True or report["refit"] is not False
                    or type(report["n_undefined"]) is not int or report["n_undefined"] != 0
                    or type(report["n_tasks"]) is not int or report["n_tasks"] != expected or expected <= 0
                    or not isinstance(report["predictions"], list) or len(report["predictions"]) != expected
                    or any(not isinstance(row, dict) or not _is_bool(row.get("beats_mc"))
                           or not _is_bool(row.get("positive"))
                           or not _is_bool(row.get("baseline_positive")) for row in report["predictions"])):
                return False
            for rule, pred_key in (("ridge", "positive"), ("baseline", "baseline_positive")):
                counts = [report[rule][k] for k in ("tp", "fp", "tn", "fn")]
                if any(type(v) is not int or v < 0 for v in counts) or sum(counts) != expected:
                    return False
                obs = [sum(bool(row["beats_mc"]) and bool(row[pred_key]) for row in report["predictions"]),
                       sum((not bool(row["beats_mc"])) and bool(row[pred_key]) for row in report["predictions"]),
                       sum((not bool(row["beats_mc"])) and (not bool(row[pred_key])) for row in report["predictions"]),
                       sum(bool(row["beats_mc"]) and (not bool(row[pred_key])) for row in report["predictions"])]
                if counts != obs:
                    return False
        return True
    except (KeyError, TypeError):
        return False


def _rehearsal_tasks(cfg, meta, spec, req):
    """Derive unique task identities from the full prepared panels."""
    tasks = {}
    for domain in (_OPF, _KF):
        design, truths = cfg["design"][domain], meta[domain]["truths"]
        settings = spec["sealed_domains"][domain]
        panels = settings["target_panels"]
        counts = dict(aligned=panels.get("aligned_scalar_tasks", panels.get("aligned_scalar_and_rs_tasks")),
                      shift=panels["empirical_shift_tasks"], exact_null=panels["exact_null_tasks"],
                      near_tie=panels["near_tie_diagnostic_tasks"], rs=panels.get("rs_aligned_balanced_tasks", 0))
        if (design["counts"] != counts or set(truths) != set(counts)
                or design["n_oracle"] != settings["n_oracle"]
                or any(type(design[k]) is not int or design[k] != req[r] or design[k] != expected
                       for k, r, expected in (("dev_replays", "rehearsal_replays_per_task", 8),
                                              ("shift_replays", "rehearsal_shift_replays", 16),
                                              ("null_replays", "rehearsal_null_replays", 16)))):
            raise ValueError("Incomplete rehearsal design")
        for group, n in counts.items():
            rows = truths[group]
            ids = {x["task_id"] for x in rows}
            if (type(design["counts"][group]) is not int or not isinstance(rows, list)
                    or len(rows) != n or len(ids) != n or not all(isinstance(i, str) and i for i in ids)):
                raise ValueError("Incomplete rehearsal task panel")
            tasks[domain, group] = ids
    return tasks


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _small_residual(value):
    return _finite(value) and 0 <= value <= 1e-10


def _rehearsal_integrity(summary, keys):
    c1 = summary["endpoints"]["C1"]
    cells = c1["cells"]
    weights = summary["weight_identity_diagnostics"]
    if c1["weight_identity_passed"] is not True or set(cells) != keys or set(weights) != {
            f"{d}/{g}/{b}" for d in (_OPF, _KF) for g in _SCALAR_GROUPS for b in _BUDGETS}:
        return False
    for cell in cells.values():
        if (type(cell["replay_violations"]) is not int or cell["replay_violations"] != 0
                or cell["oracle_blocks"] != 8
                or not _finite(cell["z_L"]) or cell["z_L"] > 2
                or not _finite(cell["z_U"]) or cell["z_U"] < -2
                or cell["weight_identity_passed"] is not True or not _small_residual(cell["max_abs_err"])
                or set(cell["z"]) != {"p_raw", "p_cv", "target_zero_mass"}
                or not all(map(_finite, cell["z"].values()))):
            return False
    return all(w["passed"] is True and _small_residual(w["max_abs_err"])
               and _small_residual(w["all_full_support_max_abs_err"])
               and w["max_abs_err"] <= w["all_full_support_max_abs_err"] for w in weights.values())


def _rehearsal_controls(summary, keys, tasks):
    c5 = summary["endpoints"]["C5"]
    nulls, shifts = c5["exact_null"], c5["empirical_shift"]
    expected = {f"{d}/{b}/{i}" for d in (_OPF, _KF) for b in _BUDGETS for i in tasks[d, "exact_null"]}
    if set(nulls) != expected or len(expected) != 18 or set(shifts) != keys:
        return False
    for control in nulls.values():
        cert, strat, inv = control["certificate"], control["stratified"], control["pilot_invariance"]
        if (control["rehearsal_controls_passed"] is not True or not _small_residual(control["orthogonality_frob"])
                or type(control["n_replays"]) is not int or control["n_replays"] != 16
                or cert["passed"] is not True
                or any(not _finite(cert[m + "_upper"]) or not 0 < cert[m + "_upper"] < 1.25
                       for m in ("p_raw", "p_cv", "cvar_99"))
                or strat["within_analytical_bounds"] is not True
                or inv["passed"] is not True or inv["mismatches"] != 0 or inv["replays"] != 16):
            return False
    for key, shift in shifts.items():
        domain = key.split("/")[0]
        metrics = shift["metrics"]
        if (set(metrics) != {"p_raw", "p_cv", "cvar_99"}
                or any(set(m["task_ratios"]) != tasks[domain, "shift"] for m in metrics.values())):
            return False
    leakage = summary["ieee_leakage_diagnostics"]
    leakage_keys = {"n_oracle", "n_hits", "p_oracle", "eps_grid", "delta_eps",
                    "empirical_mse_ratio_vs_mc", "empirical_vrf_vs_mc"}
    for group in ("aligned", "shift"):
        for b in _BUDGETS:
            rows = leakage[group][str(b)]
            if (set(rows) != tasks[_OPF, group]
                    or not all(isinstance(r, dict) and leakage_keys <= r.keys() for r in rows.values())):
                return False

    reports = c5["transfer_predictor"]
    if not predictors_complete(reports, summary["config"]):
        return False
    task_keys = {(d, g, i) for d in (_OPF, _KF) for g in _SCALAR_GROUPS for i in tasks[d, g]}
    pooled = []
    for b in _BUDGETS:
        rows = reports[str(b)]["predictions"]
        if ({(x["domain"], x["group"], x["task_id"]) for x in rows} != task_keys
                or any(x["budget"] != b or type(x["beats_mc"]) is not bool
                       or not _finite(x["score"]) or not 0 <= x["score"] <= 1 for x in rows)):
            return False
        pooled.extend(rows)
    return reports["pooled"]["predictions"] == pooled


def _rehearsal_cards(summary):
    amended, original = summary["confirm_v1_1_scorecard"], summary["confirm_v1_0_original_scorecard"]
    for card, binding, version in ((amended, True, CONFIRM_VERSION), (original, False, "confirm_v1.0")):
        endpoints = card["endpoints"]
        if (card["binding"] is not binding or card["protocol_version"] != version
                or set(endpoints) != {"C1", "C2", "C3", "C4", "C5"}
                or any(type(e["passed"]) is not bool for e in endpoints.values())
                or card["all_passed"] is not all(e["passed"] for e in endpoints.values())
                or not endpoints["C2"]["lcl95"] or not endpoints["C3"]["harmonic_vrf"] or not endpoints["C4"]["panels"]):
            return False
    # Both rulings use the same measurements. Only their decision rules differ.
    a, o = amended["endpoints"], original["endpoints"]
    if (summary["endpoints"] != a or a["C3"] != o["C3"] or a["C4"] != o["C4"]
            or any(a["C5"][k] != o["C5"][k] for k in ("exact_null", "empirical_shift", "transfer_predictor"))):
        return False

    def observations(report):
        return {k: v for k, v in report.items() if k != "passed"}

    return (observations(a["C2"]) == observations(o["C2"])
            and {k: observations(v) for k, v in a["C1"]["cells"].items()}
            == {k: observations(v) for k, v in o["C1"]["cells"].items()})


def rehearsal_eligible(summary, *, manifest=None):
    """Verify the actual rehearsal evidence at export and again before live unlock."""
    spec = confirmation_manifest() if manifest is None else manifest
    try:
        req = spec["unlock_preconditions"]["release_eligible_rehearsal_requirements"]
        cfg, meta, checks = summary["config"], summary["prepared_archives"], summary["rehearsal_checks"]
        required = {"complete_panels", "replay_bracket", "exact_controls", "predictor_applied",
                    "mean_weight_identity", "ieee_leakage_diagnostics", "dual_scorecards_present"}
        if not (
            cfg["protocol_version"] == summary["protocol_version"] == spec["protocol_version"] == CONFIRM_VERSION
            and all(cfg.get(key) == digest for key, digest in PRIOR_CONFIRMATION_PINS.items())
            and summary["dry_run_dev_passed"] is True and cfg["rehearsal"] is True
            and cfg["seeds"] == spec["rehearsal_seeds"] == REHEARSAL_SEEDS
            and spec["confirmation_seeds"] == LIVE_SEEDS and cfg["seeds"] != spec["confirmation_seeds"]
            and cfg["dry_run_dev"] is req["dry_run_dev"] is True
            and cfg["smoke"] is req["smoke"] is False
            and cfg["use_kf49_fixture"] is req["use_kf49_fixture"] is False
            and cfg["budgets"] == spec["budgets"] == list(_BUDGETS)
            and set(cfg["design"]) == set(meta) == {_OPF, _KF}
            and meta[_OPF]["asset_sha256"] == req["opf_case_sha256"] == CASE57_SHA256
            and meta[_KF]["asset_sha256"] == kf.KF49_SHA256
            and meta[_KF]["window"] == req["kf49_window"] == list(map(str, _DEV_WINDOW))
            and required <= checks.keys() and all(value is True for value in checks.values())
        ):
            return False
        model = _validated_predictor(cfg["predictor"])
        shards, count = summary["shard_sha256"], cfg["num_shards"]
        if (set(model["feature_names"]) != set(FEATURES)
                or not _valid_digest(cfg["frozen_predictor_sha256"])
                or cfg["frozen_predictor_sha256"] != summary["frozen_predictor_sha256"]
                or cfg["frozen_predictor_sha256"] != spec["amendment_provenance"]["frozen_predictor_v22_sha256"]
                or not all(_valid_digest(m["sha256"]) for m in meta.values())
                or summary["batch"] != _code_sha(dict(config=cfg, domains=meta))
                or type(count) is not int or count < 1 or not isinstance(shards, dict) or len(shards) != count
                or any(not _valid_digest(shards.get(f"shard_{i:04d}.json")) for i in range(count))):
            return False
        tasks = _rehearsal_tasks(cfg, meta, spec, req)
        keys = {f"{d}/{b}" for d in meta for b in _BUDGETS}
        return (_rehearsal_cards(summary) and _rehearsal_integrity(summary, keys)
                and _rehearsal_controls(summary, keys, tasks))
    except (AttributeError, KeyError, TypeError, ValueError, PermissionError, OverflowError):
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
                    seeds=manifest["confirmation_seeds"], rehearsal_seeds=manifest["rehearsal_seeds"],
                    code_sha=code_sha)
    return model, evidence


class _VerifiedReceipt(dict):
    """A copied receipt or a promotion-only check cannot authorize a loader."""


def _check_reservation(path, evidence):
    record, digest = _document_digest(path, "live reservation")
    if (record.get("state") != "running_prepare" or record.get("execute_sealed") is not True
            or record.get("v22_original_all_passed") is not False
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
    except (AttributeError, TypeError, ValueError, KeyError, FileNotFoundError, PermissionError):
        valid = False
    if not valid:
        raise PermissionError("A current live unlock receipt from verify_confirmation_unlock is required")


@dataclass(frozen=True)
class ShiftedGrid(Grid):
    """DC line flows are PTDF times net bus injections plus f_shift, in MW."""

    f_shift: np.ndarray
    base_mva: float = 100.0


def _base_mva(source: str) -> float:
    match = re.search(r"mpc\.baseMVA\s*=\s*([0-9.eE+-]+)\s*;", re.sub(r"%[^\n]*", "", source))
    if match is None:
        raise ValueError("Missing or invalid MATPOWER baseMVA")
    base_mva = float(match[1])
    if not math.isfinite(base_mva) or base_mva <= 0:
        raise ValueError("Expected finite positive baseMVA")
    return base_mva


def load_pglib_confirmation_case(path, *, dry_run_dev=True, unlock_receipt=None) -> ShiftedGrid:
    if dry_run_dev:
        path = _asset_path(path, _DEV_CASE_NAMES)
        # The authenticated development grids already enforce zero shifts.
        grid = load_pglib_case(path)
        return ShiftedGrid(**vars(grid), f_shift=np.zeros(len(grid.branch)), base_mva=100.0)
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
    base_mva = _base_mva(source)
    bus, gen, branch, cost = (_table(source, name) for name in ("bus", "gen", "branch", "gencost"))
    gen, branch, cost = _active_power_tables(bus, gen, branch, cost)
    if (len(bus), (bus[:, 2] > 0).sum(), len(branch)) != (300, 191, 411):
        raise ValueError("Unexpected IEEE-300 bus, demand or in-service branch count")
    return _confirmation_grid(bus, gen, branch, cost, digest, base_mva=base_mva)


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


def _validate_dc_branches(branch):
    if np.any(branch[:, 3] == 0) or not np.isfinite(branch[:, 3]).all():
        raise ValueError("In-service branch reactances must be finite and nonzero")
    if not np.isfinite(branch[:, 9]).all():
        raise ValueError("In-service branch phase shifts must be finite")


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
    _validate_dc_branches(branch)
    return gen[active], branch, cost[active]


def _confirmation_grid(bus, gen, branch, gencost, digest, base_mva=100.0) -> ShiftedGrid:
    """Build the MATPOWER DC flow map for the current in-service topology."""
    if not math.isfinite(base_mva) or base_mva <= 0:
        raise ValueError("Expected finite positive baseMVA")
    _validate_dc_branches(branch)
    if not np.isfinite(branch[:, 5]).all() or np.any(branch[:, 5] <= 0):
        raise ValueError("Expected finite positive branch ratings (rateA)")
    if not np.isfinite(branch[:, 8]).all():
        raise ValueError("Expected finite transformer tap ratios")

    indices = {int(key): i for i, key in enumerate(bus[:, 0])}
    start, end = np.array([[indices[int(key)] for key in col] for col in branch[:, :2].T])
    eye = np.eye(len(bus))
    Cg = eye[:, [indices[int(key)] for key in gen[:, 0]]]
    incidence = eye[start] - eye[end]
    tap = np.where(branch[:, 8] == 0, 1.0, branch[:, 8])
    b = 1.0 / (branch[:, 3] * tap)
    Bf = incidence * b[:, None]
    nonref = bus[:, 1] != 3
    Bred = (incidence.T @ Bf)[np.ix_(nonref, nonref)]
    PTDF = np.zeros_like(Bf)
    PTDF[:, nonref] = np.linalg.solve(Bred, Bf[:, nonref].T).T

    # makeBdc injects -pf_shift on the branches. Balancing the resulting
    # bus injections leaves only the circulating component on the network.
    f_shift = np.zeros(len(branch))
    if np.any(branch[:, 9] != 0):
        pf_shift = base_mva * b * np.deg2rad(branch[:, 9])
        f_shift = PTDF @ (incidence.T @ pf_shift) - pf_shift

    # As in the frozen development grid, parallel circuits share one graph edge.
    adjacency = np.zeros_like(eye)
    adjacency[start, end] = adjacency[end, start] = 1.0
    inv = 1.0 / np.sqrt(adjacency.sum(axis=0))
    laplacian = eye - inv[:, None] * adjacency * inv[None, :]
    active = np.flatnonzero(bus[:, 2] > 0)
    heat = expm(-2.5 * laplacian)[np.ix_(active, active)]
    corr = heat / np.sqrt(np.outer(heat.diagonal(), heat.diagonal()))
    if np.linalg.eigvalsh(corr)[0] <= 0.01:
        raise ValueError("Heat correlation failed its strict eigenvalue floor")
    return ShiftedGrid(bus, gen, branch, gencost, active, Cg, PTDF, corr,
                       np.linalg.cholesky(corr), digest, f_shift, base_mva)


def topology_agnostic_maintenance(grid: Grid) -> ShiftedGrid:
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
    return _confirmation_grid(grid.bus, grid.gen, np.delete(grid.branch, outage, axis=0),
                              grid.gencost, grid.source_sha256, base_mva=getattr(grid, "base_mva", 100.0))


_HIGHS_ATTEMPTS = (
    ("highs", {"threads": 1}),
    ("highs", {"threads": 1, "presolve": False}),
    ("highs-ipm", {"threads": 1}),
    ("highs-ipm", {"threads": 1, "presolve": False}),
)
_SCALED_ATTEMPTS = (*_HIGHS_ATTEMPTS, (
    "highs-ds", {"threads": 1, "presolve": False, "primal_feasibility_tolerance": 1e-6,
                 "dual_feasibility_tolerance": 1e-6},
))


class _InfeasibleDayAhead(RuntimeError):
    """Only a solver finding of infeasibility permits drawing a new day."""


def _day_ahead_shifted(grid: Grid, Pd: np.ndarray, cost: np.ndarray) -> np.ndarray:
    f_shift = getattr(grid, "f_shift", np.zeros(len(grid.branch)))
    G = grid.PTDF @ grid.Cg
    load = grid.PTDF @ Pd - f_shift
    cap = 0.92 * grid.rateA
    problem = dict(
        A_ub=np.vstack((G, -G)),
        b_ub=np.r_[cap + load, cap - load],
        A_eq=np.ones((1, len(cost))),
        b_eq=[Pd.sum()],
        bounds=np.column_stack((grid.Pmin, grid.Pmax)),
    )
    for method, options in _HIGHS_ATTEMPTS:
        result = linprog(cost, **problem, method=method, options=options)
        if result.success:
            return result.x
        if result.status == 2:
            raise _InfeasibleDayAhead(f"Day-ahead dispatch failed. {result.message}")
        # SciPy reports an unknown HiGHS model status (15) as numerical status 4.
        if result.status not in (4, 15):
            break
    raise RuntimeError(f"Day-ahead dispatch failed. {result.message}")


def _solve_peak_overload_fallback(signed, rhs_row, r_vec, lower, upper, total) -> float:
    """Rescale one failed corrective LP and check its solution in the original units."""
    def overload(pg):
        return max(0.0, float(np.max((signed @ pg - rhs_row) / r_vec, initial=0.0)))

    span = upper - lower
    span_sum = span.sum()
    if span_sum <= 0:
        return overload(lower)

    # A balanced point in the ramp box bounds the optimal overload from above.
    fraction = (total - lower.sum()) / span_sum
    pg_feas = lower + np.clip(fraction, 0.0, 1.0) * span
    t_ub = overload(pg_feas)
    if t_ub <= 0.0:
        return 0.0

    # pg = lower + span * u and t = s_t * t_tilde. Each thermal row
    # has coefficient -1 on t_tilde, including lines with very small ratings.
    s_t = max(1.0, t_ub)
    scale = r_vec * s_t
    cost = np.r_[np.zeros(len(lower)), 1.0]
    A = np.column_stack(((signed * span[None, :]) / scale[:, None], -np.ones(len(signed))))
    rhs = (rhs_row - signed @ lower) / scale
    balance = np.r_[span / span_sum, 0.0][None, :]
    bounds = [(0.0, 1.0)] * len(lower) + [(0.0, 1.0 + 1e-6)]
    for idx, (method, options) in enumerate(_SCALED_ATTEMPTS):
        res = linprog(cost, A, rhs, balance, [fraction], bounds, method=method, options=options)
        if not res.success:
            last_message = res.message
            continue
        if not (np.isfinite(res.fun) and res.x is not None and np.isfinite(res.x).all()):
            last_message = "Nonfinite or missing scaled solution."
            continue
        pg = lower + span * res.x[:-1]
        t_val = max(0.0, float(s_t * res.x[-1]))
        t_actual = overload(pg)
        tol = 1e-8 if idx < len(_HIGHS_ATTEMPTS) else 1e-6
        if (abs(pg.sum() - total) <= tol * max(1.0, abs(total))
                and np.all(pg >= lower - tol * np.maximum(1.0, np.abs(lower)))
                and np.all(pg <= upper + tol * np.maximum(1.0, np.abs(upper)))
                and abs(t_actual - t_val) <= tol * max(1.0, t_val)):
            return float(max(t_val, t_actual))
        last_message = "Scaled solution failed original dispatch checks."
    raise RuntimeError(f"Corrective dispatch failed after all scaled HiGHS fallbacks. {last_message}")


def _peak_overloads_robust(G, ratings, lower, upper, load_flows, totals) -> np.ndarray:
    """Match the frozen batch filter and LP, rescaling only rows that fail."""
    center = G @ ((upper + lower) * 0.5)
    width = np.abs(G) @ ((upper - lower) * 0.5)
    pos = center + width >= ratings + load_flows.min(axis=0)
    neg = -center + width >= ratings - load_flows.max(axis=0)
    values = np.zeros(len(totals))
    signed = np.vstack((G[pos], -G[neg]))
    rhs = np.column_stack((ratings[pos] + load_flows[:, pos], ratings[neg] - load_flows[:, neg]))
    pending = opf._unresolved(signed, rhs, lower, upper, totals)
    if not len(pending):
        return values

    cost = np.r_[np.zeros(len(lower)), 1.0]
    r_vec = np.r_[ratings[pos], ratings[neg]]
    A = np.column_stack((signed, -r_vec))
    balance = (1.0 - cost)[None, :]
    bounds = np.vstack((np.column_stack((lower, upper)), [0.0, np.inf]))
    for i in pending:
        result = linprog(
            cost, A, rhs[i], balance, totals[i : i + 1], bounds,
            method="highs", options={"threads": 1},
        )
        if result.success:
            values[i] = result.fun
        else:
            values[i] = _solve_peak_overload_fallback(signed, rhs[i], r_vec, lower, upper, float(totals[i]))
    return values


class GeneralOPFTask(IEEE118Task):
    """Use shifted DC flows and retry failed corrective LPs in scaled units."""

    def __init__(self, task_id, grid, Pd, cost, *, domain_name=None, shift_kind="aligned",
                 rel_sigma=0.20, ramp_frac=0.26, sev_thresh=0.05, near_tie=False):
        dev = grid.source_sha256 in (CASE57_SHA256, CASE118_SHA256)
        self.domain = domain_name or f"ieee{len(grid.bus)}" + ("_dryrun" if dev else "")
        self.d = len(grid.active)
        self.task_id = task_id
        self.grid = grid
        self.shift_kind = shift_kind
        self.Pd, self.cost = Pd, cost
        self.rel_sigma, self.ramp_frac, self.sev_thresh = rel_sigma, ramp_frac, sev_thresh
        f_shift = getattr(grid, "f_shift", np.zeros(len(grid.branch)))
        self.pg0 = _day_ahead_shifted(grid, Pd, cost)
        self._G = grid.PTDF @ grid.Cg
        # The phase shift is constant across shocks and corrective dispatches.
        self._load = grid.PTDF @ Pd - f_shift
        self.flow0 = self._G @ self.pg0 - self._load
        self._shock = rel_sigma * Pd[grid.active, None] * grid.L_heat
        self._agc_flow = self._G @ grid.Pmax / grid.Pmax.sum()
        self.flow_slope = (self._agc_flow[:, None] - grid.PTDF[:, grid.active]) @ self._shock
        self.policies = self._reinforcements(near_tie)

    def _blackout(self, policy, load_flows, totals):
        shed = np.maximum(totals - policy.upper.sum(), 0) + np.maximum(policy.lower.sum() - totals, 0)
        loss = 100.0 + 20.0 * shed
        solve = shed == 0
        if solve.any():
            t = _peak_overloads_robust(
                self._G, policy.ratings, policy.lower, policy.upper, load_flows[solve], totals[solve],
            )
            loss[solve] = np.where(t > self.sev_thresh, 100.0 + 1000.0 * t, 0.0)
        return loss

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
            except _InfeasibleDayAhead:
                continue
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
