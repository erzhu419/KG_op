"""Custody, development physics and end-to-end checks for the two-domain protocol."""

import hashlib
import json
import os
import stat
import subprocess
import sys
from collections import Counter
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.special import expit
from scipy.stats import norm

PROJECT = Path(__file__).resolve().parents[1]
RUNNER = PROJECT / "scripts" / "run_sealed_confirmation.py"
CASE57 = PROJECT / "data" / "pglib_opf_case57_ieee.m"
sys.path[:0] = [str(PROJECT / "src"), str(RUNNER.parent), str(PROJECT / "tests")]
import run_phase2_v22_study as study
import run_sealed_confirmation as runner
from test_v22_protocol import passing_evidence
from archive_subspace_is.benchmarks import confirmation_domains as domains
from archive_subspace_is.benchmarks import ieee_corrective_opf as opf, kf49_nonlinear as books
from archive_subspace_is.benchmarks.ieee_corrective_opf import CASE57_SHA256


def test_pinned_confirmation_manifests_and_frozen_source():
    assert domains.CONFIRM_MANIFEST == domains.PLAN / "protocol_manifest_confirm_v1_1b.json"
    assert domains.CONFIRM_V1_1A_MANIFEST == domains.PLAN / "protocol_manifest_confirm_v1_1a.json"
    assert domains.CONFIRM_V1_1_MANIFEST == domains.PLAN / "protocol_manifest_confirm_v1_1.json"
    assert domains.CONFIRM_V1_0_MANIFEST == domains.PLAN / "protocol_manifest_confirm_v1.json"
    assert study.file_sha256(domains.CONFIRM_MANIFEST) == domains.CONFIRM_MANIFEST_SHA256 == (
        "eaf4ce1205a3e20c270406d3842c69baec76d1cf41636c9e32ef1a89bbe40732")
    assert study.file_sha256(domains.CONFIRM_V1_1A_MANIFEST) == domains.CONFIRM_V1_1A_MANIFEST_SHA256 == (
        "3e2ea4f4df091b845c079743ae408ce68160aff4c9469a240eeb86e89c5ee9f6")
    assert study.file_sha256(domains.CONFIRM_V1_1_MANIFEST) == domains.CONFIRM_V1_1_MANIFEST_SHA256 == (
        "21838f9ef7257299807c5097f93df7d032ad1dee6dd76bc9a75bd6c6f8df7b72")
    assert study.file_sha256(domains.CONFIRM_V1_0_MANIFEST) == domains.CONFIRM_V1_0_MANIFEST_SHA256 == (
        "3173c7f2b582980a9d47524a4a7f14f4537ad743cb3d0e9402c1ea1d7f603098")
    assert study.file_sha256(domains.PRIOR_FAILED_RECEIPT) == domains.PRIOR_FAILED_RECEIPT_SHA256 == (
        "4acdf0008c3da942a7d2c8700430571cf0f97111556af9748213f45dbe3323d8")
    assert study.file_sha256(domains.PRIOR_V1_1A_FAILED_RECEIPT) == domains.PRIOR_V1_1A_FAILED_RECEIPT_SHA256 == (
        "e7f7d7f86d02476ae0bbebcb3476c985e059557444099df554144c6d3ab29614")
    amendment = domains.confirmation_manifest()
    parser = study.read_json(domains.CONFIRM_V1_1A_MANIFEST)
    prior = study.read_json(domains.CONFIRM_V1_1_MANIFEST)
    original = study.read_json(domains.CONFIRM_V1_0_MANIFEST)
    assert amendment["protocol_version"] == domains.CONFIRM_VERSION == "confirm_v1.1b"
    assert parser["protocol_version"] == "confirm_v1.1a"
    assert prior["protocol_version"] == "confirm_v1.1"
    assert original["protocol_version"] == "confirm_v1.0"
    assert original["unlock_preconditions"]["requires_v2_2_all_passed"] is True
    assert amendment["supersedes_manifest"]["sha256"] == domains.CONFIRM_V1_0_MANIFEST_SHA256
    addendum = amendment["pre_simulation_parser_addendum"]
    assert addendum["supersedes_v1_1_manifest_sha256"] == domains.CONFIRM_V1_1_MANIFEST_SHA256
    assert addendum["preserved_failed_terminal_receipt_sha256"] == domains.PRIOR_FAILED_RECEIPT_SHA256
    assert addendum["preserved_failed_terminal_receipt_path"] == (
        "ArchiveSubspaceIS/" + str(domains.PRIOR_FAILED_RECEIPT.relative_to(PROJECT)))
    solver = amendment["solver_numerical_fallback_addendum"]
    assert solver["supersedes_v1_1a_manifest_sha256"] == domains.CONFIRM_V1_1A_MANIFEST_SHA256
    assert solver["preserved_failed_terminal_v1_1a_receipt_sha256"] == domains.PRIOR_V1_1A_FAILED_RECEIPT_SHA256
    assert solver["preserved_failed_terminal_v1_1a_receipt_path"] == (
        "ArchiveSubspaceIS/" + str(domains.PRIOR_V1_1A_FAILED_RECEIPT.relative_to(PROJECT)))
    registry = amendment["unlock_preconditions"]["canonical_reservation_registry"]
    assert registry == "ArchiveSubspaceIS/" + str(domains.RESERVATION_REGISTRY.relative_to(PROJECT))
    for previous in (prior, parser):
        assert registry != previous["unlock_preconditions"]["canonical_reservation_registry"]
        assert previous["confirmation_seeds"] == amendment["confirmation_seeds"]
        assert previous["rehearsal_seeds"] == amendment["rehearsal_seeds"]
    prov = amendment["amendment_provenance"]
    sources = study.source_provenance()
    assert sources["source_code_sha"] == prov["v2_2_source_code_sha"] == (
        "1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360")
    assert sources["manifest_sha256"] == prov["v2_2_manifest_sha256"] == domains.V22_MANIFEST_SHA256


def test_round4_review_requires_all_original_bytes(tmp_path):
    prov = domains.confirmation_manifest()["amendment_provenance"]
    documents = {
        "05_plan_fidelity_and_integrity_audit.md": "round4_dossier_sha256",
        "03_web_diagnosis.md": "round4_web_diagnosis_sha256",
        "attachments/ArchiveSubspaceIS_R4_delta.md": "round4_ruling_delta_sha256",
    }
    for name, key in documents.items():
        original = domains.ROUND4 / name
        assert study.file_sha256(original) == prov[key]
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(original.read_bytes())
    domains._verify_round4(tmp_path, prov)
    for name in documents:
        path = tmp_path / name
        data = path.read_bytes()
        path.write_bytes(data + b" ")
        with pytest.raises(PermissionError, match="Round 4"):
            domains._verify_round4(tmp_path, prov)
        path.unlink()
        with pytest.raises(PermissionError, match="Round 4"):
            domains._verify_round4(tmp_path, prov)
        path.write_bytes(data)


@pytest.fixture
def synthetic_release(tmp_path):
    summary = tmp_path / "v22.json"
    predictor = tmp_path / "frozen_transfer_predictor_v22.json"
    evidence = passing_evidence()
    cfg = evidence["config"]
    provenance = study.source_provenance()
    prepared = evidence["prepared_archives"]
    for domain, meta in prepared.items():
        meta["npz_sha256"] = hashlib.sha256(domain.encode()).hexdigest()
        meta["spec"] = domains._prepared_spec(cfg, domain, provenance)
    evidence.update(study.batch_identity(cfg, prepared, provenance))
    # Put features in a different order from the dev runner to test name-based lookup.
    predictor.write_text(json.dumps({
        "source_code_sha": provenance["source_code_sha"],
        "primary": study.PRIMARY, "protocol": "2.2", "smoke": False, "budgets": cfg["budgets"],
        "feature_names": ["max_sign_margin", "pilot_hit_rate", "k_wishart_over_d",
                          "top_eigenvalue_gap"],
        "means": [0.3, 0.25, 0.1, 1.0], "stds": [0.2, 0.3, 0.5, 4.0],
        "coef": [-0.3, 0.4, 0.8, -0.2], "intercept": 0.15, "threshold": 0.6,
    }))
    evidence["release_digests"] = dict(
        shard_sha256={f"shard_{i:04d}.json": hashlib.sha256(f"{evidence['batch']}/{i}".encode()).hexdigest()
                      for i in range(cfg["num_shards"])},
        frozen_predictor_sha256=study.file_sha256(predictor),
    )
    # A complete design with an honest G1 failure, leaving G2 available for independent tests.
    evidence["aligned_results"]["ieee118"]["128"][study.PRIMARY]["p_raw"]["bias_zscore"] = 2.627
    card = evidence["v2_2_promotion_scorecard"] = study.v2_2_promotion_scorecard(evidence)
    assert card["full_dev_design"] is True and card["all_passed"] is False
    study.write_json(summary, evidence)
    return summary, predictor


def test_unpinned_full_failed_release_is_denied(synthetic_release):
    summary, predictor = synthetic_release
    with pytest.raises(PermissionError, match="pinned"):
        domains._promotion_evidence(summary, predictor)
    predictor.write_bytes(predictor.read_bytes() + b" ")
    with pytest.raises(PermissionError, match="predictor"):
        domains._promotion_evidence(summary, predictor)


def test_amendment_pins_are_individually_required():
    prov = domains.confirmation_manifest()["amendment_provenance"]
    summary = dict(batch=prov["v2_2_batch_id"], provenance=dict(source_code_sha=prov["v2_2_source_code_sha"]))
    inputs = (summary, prov["v2_2_summary_sha256"], prov["frozen_predictor_v22_sha256"])
    domains._verify_v22_pins(*inputs, prov)
    for key in ("v2_2_batch_id", "v2_2_source_code_sha", "v2_2_manifest_sha256",
                "v2_2_summary_sha256", "frozen_predictor_v22_sha256"):
        with pytest.raises(PermissionError, match="pinned"):
            domains._verify_v22_pins(*inputs, dict(prov, **{key: "0" * 64}))


def test_real_v22_release_and_byte_level_tampering(tmp_path):
    # The original study output is not distributed in a source-only checkout.
    folder = PROJECT / "results/phase2_dev_v22"
    summary = folder / "phase2_v22_summary.json"
    predictor = folder / "frozen_transfer_predictor_v22.json"
    if not summary.exists() and not predictor.exists():
        pytest.skip("Local v2.2 release artifacts unavailable")
    prov = domains.confirmation_manifest()["amendment_provenance"]
    receipt = domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)
    assert receipt["verified"] is True and receipt["live"] is False
    evidence = receipt["evidence"]
    assert evidence["confirm_v1_1_manifest_sha256"] == domains.CONFIRM_V1_1_MANIFEST_SHA256
    assert evidence["confirm_v1_1a_manifest_sha256"] == domains.CONFIRM_V1_1A_MANIFEST_SHA256
    assert evidence["prior_failed_receipt_sha256"] == domains.PRIOR_FAILED_RECEIPT_SHA256
    assert evidence["prior_v1_1a_failed_receipt_sha256"] == domains.PRIOR_V1_1A_FAILED_RECEIPT_SHA256
    assert evidence["v22_summary_sha256"] == prov["v2_2_summary_sha256"]
    assert evidence["frozen_predictor_sha256"] == prov["frozen_predictor_v22_sha256"]
    assert evidence["v22_original_all_passed"] is False
    altered = tmp_path / summary.name
    altered.write_bytes(summary.read_bytes() + b" ")
    with pytest.raises(PermissionError, match="pinned"):
        domains._promotion_evidence(altered, predictor)
    altered = tmp_path / predictor.name
    altered.write_bytes(predictor.read_bytes() + b" ")
    with pytest.raises(PermissionError, match="predictor"):
        domains._promotion_evidence(summary, altered)


@pytest.fixture
def unlock_files(synthetic_release, monkeypatch):
    # Substitute only the release-specific pins. All structural and scorecard checks still run.
    monkeypatch.setattr(domains, "_verify_v22_pins", lambda *args: None)
    load_manifest = domains.confirmation_manifest

    def synthetic_manifest():
        spec = load_manifest()
        spec["amendment_provenance"]["frozen_predictor_v22_sha256"] = study.file_sha256(synthetic_release[1])
        return spec

    monkeypatch.setattr(domains, "confirmation_manifest", synthetic_manifest)
    return synthetic_release


@pytest.mark.parametrize("constant", ["CONFIRM_MANIFEST", "CONFIRM_V1_0_MANIFEST", "CONFIRM_V1_1_MANIFEST",
                                      "CONFIRM_V1_1A_MANIFEST", "PRIOR_FAILED_RECEIPT", "PRIOR_V1_1A_FAILED_RECEIPT"])
def test_promotion_authenticates_manifests_and_receipts(tmp_path, unlock_files, monkeypatch, constant):
    original = getattr(domains, constant)
    changed = tmp_path / original.name
    changed.write_bytes(original.read_bytes() + b" ")
    monkeypatch.setattr(domains, constant, changed)
    with pytest.raises(PermissionError, match="receipt" if constant.endswith("RECEIPT") else "manifest"):
        domains.verify_confirmation_unlock(*unlock_files, require_live_release=False)


@pytest.mark.parametrize("changes", [
    dict(state="interrupted_infra"), dict(finished={"prepare": True}), dict(finished=None),
    dict(failure={"stage": "shard"}), dict(failure=None), dict(confirm_manifest_sha256="0" * 64),
])
def test_prior_receipt_requires_failed_prepare_with_no_finished_stages(monkeypatch, changes):
    # Exercise the semantic checks independently of the byte-level pin.
    read = domains._document_digest

    def changed_receipt(path, label):
        doc, digest = read(path, label)
        if path == domains.PRIOR_FAILED_RECEIPT:
            doc.update(changes)
        return doc, digest

    monkeypatch.setattr(domains, "_document_digest", changed_receipt)
    with pytest.raises(PermissionError, match="failed_terminal prepare receipt"):
        domains.confirmation_manifest()


@pytest.mark.parametrize("key,value", [
    ("state", "completed"), ("confirm_manifest_sha256", "0" * 64),
    ("finished", None), ("finished", []), ("finished", {"reduce": "0" * 64}),
    ("failure", {}), ("failure", {"stage": "shard_0088", "message": "other failure"}),
    ("failure", {"stage": "shard_0045", "message": "HiGHS Status 15"}),
])
def test_prior_v1_1a_receipt_requires_unreduced_status_15_failure(monkeypatch, key, value):
    read = domains._document_digest

    def changed_receipt(path, label):
        doc, digest = read(path, label)
        if path == domains.PRIOR_V1_1A_FAILED_RECEIPT:
            if value is None:
                del doc[key]
            else:
                doc[key] = value
        return doc, digest

    monkeypatch.setattr(domains, "_document_digest", changed_receipt)
    with pytest.raises(PermissionError, match="failed_terminal"):
        domains.confirmation_manifest()


def test_v22_pass_cannot_replace_the_registered_failure(unlock_files):
    summary, predictor = unlock_files
    evidence = study.read_json(summary)
    card = evidence["v2_2_promotion_scorecard"]
    card["all_passed"] = True
    study.write_json(summary, evidence)
    with pytest.raises(PermissionError, match="scorecard"):
        domains._promotion_evidence(summary, predictor)
    # Even a genuinely consistent, completely passing synthetic scorecard is ineligible.
    evidence["aligned_results"]["ieee118"]["128"][study.PRIMARY]["p_raw"]["bias_zscore"] = 0.0
    evidence["v2_2_promotion_scorecard"] = study.v2_2_promotion_scorecard(evidence)
    assert evidence["v2_2_promotion_scorecard"]["all_passed"] is True
    study.write_json(summary, evidence)
    with pytest.raises(PermissionError, match="scorecard"):
        domains._promotion_evidence(summary, predictor)


@pytest.mark.parametrize("metric", ["p_cv", "cvar_99"])
def test_unlock_recomputes_ieee_g2_despite_stored_pass(unlock_files, metric):
    summary, predictor = unlock_files
    evidence = study.read_json(summary)
    cell = evidence["aligned_results"]["ieee118"]["256"][study.PRIMARY][metric]
    cell["equal_task_harmonic_vrf_vs_" + study.OMC] = 2.0
    assert evidence["v2_2_promotion_scorecard"]["G2"]["passed"] is True
    assert study.v2_2_promotion_scorecard(evidence)["G2"]["passed"] is False
    study.write_json(summary, evidence)
    with pytest.raises(PermissionError, match="scorecard"):
        domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)


def test_unlock_rejects_inconsistent_gate_details_and_partial_design(unlock_files):
    summary, predictor = unlock_files
    evidence = study.read_json(summary)
    card = evidence["v2_2_promotion_scorecard"]
    for gate in ("G1", "G2", "G3", "G4", "G5"):
        changed = dict(card, **{gate: dict(card[gate], checks={})})
        study.write_json(summary, dict(evidence, v2_2_promotion_scorecard=changed))
        with pytest.raises(PermissionError, match="scorecard"):
            domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)
    cfg = dict(evidence["config"], dev_replays=4)
    evidence.update(study.batch_identity(cfg, evidence["prepared_archives"], study.source_provenance()))
    study.write_json(summary, evidence)
    with pytest.raises(PermissionError, match="full"):
        domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)


def test_unlock_requires_complete_batch_prepared_and_shard_provenance(unlock_files):
    summary, predictor = unlock_files
    evidence = study.read_json(summary)
    release = evidence["release_digests"]
    shards = release["shard_sha256"]
    other_name = shards.copy()
    other_name["unregistered.json"] = other_name.pop("shard_0000.json")
    for invalid in ({}, other_name, dict(shards, **{"shard_0000.json": "z" * 64}),
                    dict(list(shards.items())[1:])):
        study.write_json(summary, dict(evidence, release_digests=dict(release, shard_sha256=invalid)))
        with pytest.raises(PermissionError, match="shard"):
            domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)
    for section, key in ((evidence, "batch"), (release, "shard_sha256"),
                         (evidence["provenance"], "prepared_npz_sha256"),
                         (evidence["provenance"]["prepared_npz_sha256"], "ieee118"),
                         (evidence["prepared_archives"]["kf49"], "spec"),
                         (evidence["prepared_archives"]["kf49"], "npz_sha256")):
        original = section.pop(key)
        for replacement in (None, "0" * 64):
            if replacement is not None:
                section[key] = replacement
            study.write_json(summary, evidence)
            with pytest.raises(PermissionError):
                domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)
        section[key] = original


def test_unlock_rejects_contradictory_prepared_spec_even_with_rebuilt_batch(unlock_files):
    summary, predictor = unlock_files
    evidence = study.read_json(summary)
    prepared = evidence["prepared_archives"]
    prepared["kf49"]["spec"]["use_fixture"] = True
    evidence.update(study.batch_identity(evidence["config"], prepared, study.source_provenance()))
    study.write_json(summary, evidence)
    with pytest.raises(PermissionError, match="prepared archive"):
        domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)


def test_unlock_requires_promotion_and_finite_predictor(unlock_files):
    summary, predictor = unlock_files
    original = json.loads(summary.read_text())
    card = original["v2_2_promotion_scorecard"]

    def check():
        return domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)

    assert check()["verified"] is True
    with pytest.raises(PermissionError, match="rehearsal"):
        domains.verify_confirmation_unlock(summary, predictor)
    for bad_summary in (
        {}, dict(original, config={"protocol_version": "2.1", "smoke": False}),
        dict(original, config={"protocol_version": "2.2", "smoke": True}),
        dict(original, config={"protocol_version": "2.2", "smoke": False, "use_kf49_fixture": True}),
        dict(original, config={"protocol_version": "2.2"}),
        dict(original, release_digests={}), dict(original, provenance={}),
        dict(original, v2_2_promotion_scorecard=dict(card, full_dev_design=False)),
        *(dict(original, v2_2_promotion_scorecard=dict(card, **{f"G{i}": {"passed": 1}}))
          for i in range(1, 6)),
        dict(original, v2_2_promotion_scorecard=dict(card, all_passed=0)),
        dict(original, v2_2_promotion_scorecard=dict(card, all_passed=1)),
        dict(original, v2_2_promotion_scorecard=dict(card, primary_arm="focused_G_C_adapt")),
    ):
        summary.write_text(json.dumps(bad_summary))
        with pytest.raises(PermissionError):
            check()

    summary.write_text(json.dumps(original))
    predictor.write_bytes(predictor.read_bytes() + b" ")
    with pytest.raises(PermissionError, match="predictor"):
        check()
    frozen = json.loads(predictor.read_text())
    for change in (
        dict(source_code_sha="0" * 64), dict(feature_names=["x", "y", "z", "w"]),
        dict(smoke=True), dict(primary="focused_G_C_adapt"), dict(protocol="2.1"),
        dict(feature_names=["x", "x", "z", "w"]), dict(means=[0.0] * 3),
        dict(stds=[1, 0, 1, 1]), dict(coef=[1, 2, 3, float("nan")]),
        dict(intercept=float("inf")), dict(threshold=None),
    ):
        predictor.write_text(json.dumps(dict(frozen, **change)))
        original["release_digests"]["frozen_predictor_sha256"] = study.file_sha256(predictor)
        summary.write_text(json.dumps(original))
        with pytest.raises(PermissionError):
            check()
    predictor.write_text("{")
    with pytest.raises(PermissionError):
        domains.verify_confirmation_unlock(summary, predictor)
    with pytest.raises(PermissionError):
        domains.verify_confirmation_unlock(summary, predictor.with_name("missing.json"))


def _forbidden_open(*args, **kwargs):
    pytest.fail("A rejected request reached file I/O")


def test_loaders_deny_access_before_open(monkeypatch, unlock_files):
    receipt = domains.verify_confirmation_unlock(*unlock_files, require_live_release=False)
    monkeypatch.setattr(Path, "open", _forbidden_open)
    monkeypatch.setattr("builtins.open", _forbidden_open)
    for path in (domains.CASE300_PATH, "CASE300/renamed.m"):
        with pytest.raises(PermissionError):
            domains.load_pglib_confirmation_case(path, dry_run_dev=True)
    for fake in (None, {"verified": True}, dict(receipt), receipt):
        with pytest.raises(PermissionError):
            domains.load_pglib_confirmation_case(
                domains.CASE300_PATH, dry_run_dev=False, unlock_receipt=fake
            )
        with pytest.raises(PermissionError):
            domains.load_kf49_confirmation(dry_run_dev=False, unlock_receipt=fake)
    with pytest.raises(PermissionError):
        domains.load_kf49_confirmation(dry_run_dev=False, unlock_receipt=receipt, use_fixture=True)
    monkeypatch.setattr(domains, "_SEALED_WINDOW", (date(2012, 1, 1), date(2012, 1, 2)))
    with pytest.raises(PermissionError):
        domains.load_kf49_confirmation(dry_run_dev=False, unlock_receipt=receipt)


def test_gap_is_unconditionally_forbidden_even_after_unlock(unlock_files):
    assert domains.verify_confirmation_unlock(*unlock_files, require_live_release=False)["verified"] is True
    validate = domains._validate_confirmation_dates
    validate("1999-01-01", "20101231", True)
    validate("20180101", "2025-12-31", False)
    for dry_run in (True, False):
        day = date(2011, 1, 1)
        while day < date(2018, 1, 1):
            with pytest.raises(PermissionError):
                validate(day, day, dry_run)
            day += timedelta(days=1)
        for dates in (("20101231", "20180101"), ("2011-01-01", "20110101"),
                      ("20171231", "2018-01-01")):
            with pytest.raises(PermissionError):
                validate(*dates, dry_run)
    with pytest.raises(PermissionError):
        validate("20180101", "20251231", True)


def test_dev_grid_rejects_unauthenticated_bytes_before_parsing(tmp_path):
    case = tmp_path / CASE57.name
    case.write_bytes(b"\xff")
    with pytest.raises(PermissionError):
        domains.load_pglib_confirmation_case(case)


def test_matpower_active_cost_rows_and_network_schema():
    bus = np.array([[10, 3], [20, 1]])
    gen = np.zeros((3, 10))
    gen[:, 7:9] = [[1, 50], [0, 60], [1, 70]]
    branch = np.zeros((2, 11))
    branch[0, [3, 10]] = [0.2, 1]  # An out-of-service zero reactance is ignored.
    cost = np.array([[2, 0, 0, 2, 11, 1, 0], [2, 0, 0, 3, 1, 22, 2],
                     [2, 0, 0, 3, 2, 33, 3]], dtype=float)
    for rows in (cost, np.vstack((cost, np.zeros_like(cost)))):
        active, lines, prices = domains._active_power_tables(bus, gen, branch, rows)
        np.testing.assert_array_equal(active, gen[[0, 2]])
        np.testing.assert_array_equal(lines, branch[:1])
        np.testing.assert_array_equal(domains._linear_costs(prices), [11, 33])
    with pytest.raises(ValueError, match="row"):
        domains._active_power_tables(bus, gen, branch, cost[:2])
    for column, value in ((0, 1), (3, 1), (3, 2.5), (3, 4), (4, np.nan)):
        invalid = cost.copy()
        invalid[0, column] = value
        with pytest.raises(ValueError):
            domains._active_power_tables(bus, gen, branch, invalid)
    for reactance in (0, np.nan, np.inf):
        invalid = branch.copy()
        invalid[0, 3] = reactance
        with pytest.raises(ValueError, match="reactance"):
            domains._active_power_tables(bus, gen, invalid, cost)
    for kind in (1, 3):
        invalid = bus.copy()
        invalid[:, 1] = kind
        with pytest.raises(ValueError, match="reference bus"):
            domains._active_power_tables(invalid, gen, branch, cost)


def test_maintenance_skips_vertex_disjoint_cut_set():
    # Two triangles connected only by the two highest-rated lines.
    bus = np.zeros((6, 10))
    bus[:, 0] = [10, 20, 30, 40, 50, 60]
    bus[:, 9] = 100
    bus[0, 1], bus[1, 2] = 3, 1
    branch = np.zeros((8, 11))
    branch[:, :2] = [(10, 40), (20, 50), (10, 20), (40, 50),
                     (20, 30), (30, 10), (50, 60), (60, 40)]
    branch[:, 3] = 0.1
    branch[:, 5] = [100, 90, 80, 70, 10, 10, 10, 10]
    branch[:, 10] = 1
    grid = opf._grid(bus, np.array([[10]]), branch, np.array([[2, 0, 0, 2, 1, 0]]), "test")
    outage = domains.topology_agnostic_maintenance(grid)
    np.testing.assert_array_equal(outage.branch, np.delete(branch, [2, 3], axis=0))


def test_generator_sensitivity_weights_volatility_and_breaks_ties_by_index():
    from types import SimpleNamespace

    grid = SimpleNamespace(rateA=np.array([1., 100.]), Pmin=np.zeros(3), Pmax=np.full(3, 100.))
    task = SimpleNamespace(grid=grid, flow0=np.zeros(2), pg0=np.full(3, 50.), ramp_frac=0.2,
                           _G=np.array([[0.9, 0., 0.], [0., 0.5, -0.5]]),
                           flow_slope=np.array([[1., 0.], [3., 4.]]))
    assert np.argmax(np.abs(task._G).max(axis=0)) == 0
    policies = domains.GeneralOPFTask._reinforcements(task, near_tie=False)
    # Weighted scores (0.9, 2.5, 2.5) promote generator 1 before generator 2.
    np.testing.assert_allclose(policies[1].upper, [70., 71., 70.])
    np.testing.assert_allclose(policies[3].upper, [70., 71.6, 71.6])


def test_case57_maintenance_dispatch_and_controls():
    grid = domains.load_pglib_confirmation_case(CASE57)
    assert grid.source_sha256 == CASE57_SHA256
    assert np.linalg.eigvalsh(grid.Corr_heat)[0] > 0.01
    outage = domains.topology_agnostic_maintenance(grid)
    assert len(outage.branch) == 78
    removed = set(map(tuple, grid.branch[:, :2])) - set(map(tuple, outage.branch[:, :2]))
    assert removed == {(3, 4), (22, 38)}
    basis = np.linalg.qr(np.random.default_rng(57).standard_normal((42, 5)))[0]
    suite = domains.make_opf_confirmation_suite(
        grid, seed=202901, domain_name="ieee57_dryrun", archive_basis=basis
    )
    assert len(suite.archive_tasks) == len(suite.target_tasks) == len(suite.shift_tasks) == 12
    assert len(suite.near_tie_tasks) == 2
    np.testing.assert_array_equal(suite.shift_tasks[0].grid.branch, outage.branch)
    for task in suite.archive_tasks + suite.target_tasks + suite.shift_tasks:
        assert isinstance(task, domains.GeneralOPFTask)
        assert task.domain == "ieee57_dryrun" and task.d == 42 and not task.is_exact_null
        assert task.pg0.sum() == pytest.approx(task.Pd.sum())
        assert np.all(abs(task.flow0) <= 0.92 * task.grid.rateA + 1e-8)
        assert [np.sum(p.ratings > task.grid.rateA) for p in task.policies] == [0, 1, 1, 2, 3, 5]

    task = suite.target_tasks[0]
    score = (abs(task._G) * np.linalg.norm(task.flow_slope, axis=1)[:, None]).max(axis=0)
    order = np.argsort(-score, kind="stable")
    for policy, n_gen, extra in zip(task.policies, (0, 1, 1, 2, 3, 4),
                                    (0.0, 0.05, 0.10, 0.08, 0.10, 0.10), strict=True):
        ramp = 0.26 * grid.Pmax
        ramp[order[:n_gen]] *= 1 + extra
        np.testing.assert_allclose(policy.lower, np.maximum(grid.Pmin, task.pg0 - ramp))
        np.testing.assert_allclose(policy.upper, np.minimum(grid.Pmax, task.pg0 + ramp))
    Z = np.random.default_rng(4).standard_normal((1024, task.d))
    costs = task.evaluate_policies(Z)
    assert costs.shape == (len(Z), 6)
    np.testing.assert_allclose(task.evaluate(Z), costs[:, 0])
    normals, bounds = task.omc_halfspaces()
    assert normals.shape == (len(bounds), 42) and np.isfinite(bounds).all()
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
    covered = (Z @ normals.T > bounds).any(axis=1)
    assert not (costs[~covered] > [p.cost for p in task.policies]).any()
    assert task.zerosim_proxy_subspace(4).shape == (42, 4)

    # Independently solve a severe but aggregate-feasible row with every thermal constraint.
    base = task.policies[0]
    totals = task.Pd.sum() + Z @ task._shock.sum(axis=0)
    feasible = (base.lower.sum() < totals) & (totals < base.upper.sum())
    row = np.flatnonzero(feasible & (costs[:, 0] > 0))[0]
    demand = task.Pd.copy()
    demand[grid.active] += task._shock @ Z[row]
    load = grid.PTDF @ demand
    G = grid.PTDF @ grid.Cg
    result = linprog(
        np.r_[np.zeros(len(grid.gen)), 1.0],
        np.c_[np.vstack((G, -G)), -np.tile(grid.rateA, 2)],
        np.r_[grid.rateA + load, grid.rateA - load],
        [np.r_[np.ones(len(grid.gen)), 0.0]], [demand.sum()],
        bounds=np.vstack((np.c_[base.lower, base.upper], [0.0, np.inf])),
        method="highs", options={"threads": 1},
    )
    assert result.success and result.fun > 0.05
    assert costs[row, 0] == pytest.approx(100 + 1000 * result.fun)
    assert [null.p_null for null in suite.exact_null_tasks] == [0.005, 0.010, 0.020]
    for null in suite.exact_null_tasks:
        assert isinstance(null, domains.GeneralOPFNullTask)
        assert null.d == 42 and null.is_exact_null
        np.testing.assert_allclose(null.V_adv @ basis, 0, atol=1e-12)
        np.testing.assert_allclose(null.V_adv @ null.V_adv.T, np.eye(2), atol=1e-12)


def test_peak_overloads_match_unscaled_lp_across_extreme_shocks():
    rng = np.random.default_rng(115)
    ratings = np.geomspace(6.0, 9900.0, 24)
    r_vec = np.tile(ratings, 2)
    amplitudes = np.repeat([0.01, 0.1, 1.0, 15.0], 6)
    for _ in range(12):
        G = rng.uniform(-1.0, 1.0, (len(ratings), 8))
        lower = rng.uniform(0.0, 200.0, G.shape[1])
        upper = lower + rng.uniform(10.0, 1000.0, G.shape[1])
        upper[0] = lower[0]  # One fixed generator among the dispatchable ones.
        pg = rng.uniform(lower, upper, (len(amplitudes), len(lower)))
        Z = rng.uniform(-1.0, 1.0, (len(pg), len(ratings))) * amplitudes[:, None]
        # Include a feasible zero-shock row and a known optimum of 5000.
        # The last dispatch already maximizes flow on the 6 MW line.
        Z[[0, -1]] = 0.0
        Z[-1, 0] = 15.0
        pg[-1] = np.where(G[0] > 0, upper, lower)
        totals = pg.sum(axis=1)
        flows = pg @ G.T + Z * (5001.0 * ratings[0] / 15.0)

        # Reference LP keeps both signs of every line, without batch screening.
        signed = np.vstack((G, -G))
        expected, scaled = [], []
        for flow, total in zip(flows, totals, strict=True):
            rhs = np.r_[ratings + flow, ratings - flow]
            result = linprog(
                np.r_[np.zeros(len(lower)), 1.0], np.c_[signed, -r_vec], rhs,
                [np.r_[np.ones(len(lower)), 0.0]], [total],
                np.vstack((np.c_[lower, upper], [0.0, np.inf])),
                method="highs", options={"threads": 1},
            )
            assert result.success, result.message
            expected.append(result.fun)
            scaled.append(domains._solve_peak_overload_fallback(signed, rhs, r_vec, lower, upper, total))
        robust = domains._peak_overloads_robust(G, ratings, lower, upper, flows, totals)
        np.testing.assert_allclose([expected[0], expected[-1]], [0.0, 5000.0], rtol=0, atol=1e-10)
        np.testing.assert_allclose(scaled, expected, rtol=0, atol=1e-10)
        np.testing.assert_allclose(robust, expected, rtol=0, atol=1e-10)


def test_peak_overload_closed_forms_skip_solver(monkeypatch):
    def unexpected_solve(*args, **kwargs):
        pytest.fail("A fixed dispatch or zero-overload witness needs no scaled LP")

    monkeypatch.setattr(domains, "linprog", unexpected_solve)
    signed = np.array([[1., 0.], [0., -1.]])
    ratings = np.array([6., 12.])
    lower = np.array([7., 6.])
    solve = domains._solve_peak_overload_fallback
    assert solve(signed, np.array([-5., -18.]), ratings, lower, lower, 13.) == 2.0
    assert solve(signed, np.array([8., -7.]), ratings, lower, lower + 2., 15.) == 0.0


@pytest.mark.parametrize("failures", [1, 5])
def test_peak_overload_status_15_recovers_and_verifies_original_dispatch(monkeypatch, failures):
    # One positive and one negative constraint bind at pg = (30, 60).
    G = np.array([[1., 0.], [0., -1.], [0.4, -0.2]])
    ratings = np.array([6., 12., 9900.])
    lower, upper = np.array([10., 20.]), np.array([50., 80.])
    flows, totals = np.array([[-60., 120., 0.]]), np.array([90.])
    expected = opf._peak_overloads(G, ratings, lower, upper, flows, totals)
    calls = []

    def simulate_stall(cost, A, rhs, balance, demand, bounds, *, method, options):
        calls.append((method, options))
        if len(calls) == 1:
            np.testing.assert_array_equal(A, [[1., 0., -6.], [0., 1., -12.]])
            np.testing.assert_array_equal(rhs, [-54., -108.])
            np.testing.assert_array_equal(bounds, [[10., 50.], [20., 80.], [0., np.inf]])
        else:
            np.testing.assert_array_equal(A[:, -1], [-1., -1.])
            np.testing.assert_array_equal(balance, [[.4, .6, 0.]])
            np.testing.assert_array_equal(demand, [.6])
            np.testing.assert_array_equal(bounds, [[0., 1.], [0., 1.], [0., 1. + 1e-6]])
        if len(calls) <= failures:
            return SimpleNamespace(success=False, status=15, message="HiGHS Status 15: model_status is Unknown")
        result = linprog(cost, A, rhs, balance, demand, bounds, method=method, options=options)
        assert result.success
        pg = lower + (upper - lower) * result.x[:-1]
        t = (88. / 6.) * result.x[-1]  # The balanced witness is (34, 56).
        assert abs(pg.sum() - totals[0]) < 1e-10
        assert np.all((lower <= pg) & (pg <= upper))
        assert np.all(np.abs(G @ pg - flows[0]) <= (1. + t) * ratings + 1e-10)
        assert abs(t - expected[0]) < 1e-10
        return result

    monkeypatch.setattr(domains, "linprog", simulate_stall)
    recovered = domains._peak_overloads_robust(G, ratings, lower, upper, flows, totals)
    assert abs(recovered[0] - expected[0]) < 1e-10
    attempts = [
        ("highs", {"threads": 1}),
        ("highs", {"threads": 1}),
        ("highs", {"threads": 1, "presolve": False}),
        ("highs-ipm", {"threads": 1}),
        ("highs-ipm", {"threads": 1, "presolve": False}),
        ("highs-ds", {"threads": 1, "presolve": False, "primal_feasibility_tolerance": 1e-6,
                      "dual_feasibility_tolerance": 1e-6}),
    ]
    assert calls == attempts[:failures + 1]


@pytest.mark.parametrize("fun,x", [
    (np.nan, [.5, .5, 1.]), (1., None), (1., [np.inf, .5, 1.]),
    (.75, [0., 0., .75]),  # Wrong balance.
    (1., [-.5, 1., 1.]), (1., [1.5, 0., 1.]),  # Outside the original generator bounds.
    (.5, [.5, .5, .5]),  # Understates the thermal overload.
])
def test_scaled_dispatch_rejects_invalid_success_and_exhausts_retries(monkeypatch, fun, x):
    attempts = []

    def invalid_solution(*args, method, **kwargs):
        attempts.append(method)
        return SimpleNamespace(success=True, fun=fun, x=None if x is None else np.array(x))

    monkeypatch.setattr(domains, "linprog", invalid_solution)
    with pytest.raises(RuntimeError, match="Corrective dispatch failed after all scaled HiGHS fallbacks"):
        domains._solve_peak_overload_fallback(
            np.ones((1, 2)), np.array([-7.]), np.array([6.]), np.ones(2), np.array([3., 5.]), 5.,
        )
    assert attempts == ["highs", "highs", "highs-ipm", "highs-ipm", "highs-ds"]


def test_day_ahead_numerical_retries_keep_the_draw(monkeypatch):
    grid = domains.load_pglib_confirmation_case(CASE57)
    Pd, cost = grid.bus[:, 2], domains._linear_costs(grid.gencost)
    expected = domains._day_ahead_shifted(grid, Pd, cost)
    calls = []

    def simulate_stall(c, *, method, options, **problem):
        calls.append((method, options))
        if len(calls) < 4 or always_fail:
            return SimpleNamespace(success=False, status=4,
                                   message="HiGHS Status 15: model_status is Unknown; primal_status is Infeasible")
        return linprog(c, **problem, method=method, options=options)

    monkeypatch.setattr(domains, "linprog", simulate_stall)
    always_fail = False
    actual = domains._day_ahead_shifted(grid, Pd, cost)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
    assert calls == [("highs", {"threads": 1}), ("highs", {"threads": 1, "presolve": False}),
                     ("highs-ipm", {"threads": 1}), ("highs-ipm", {"threads": 1, "presolve": False})]
    always_fail = True
    calls.clear()
    with pytest.raises(RuntimeError, match="HiGHS Status 15"):
        domains.make_opf_confirmation_suite(grid, seed=202901, domain_name="ieee57_dryrun",
                                            n_archive=1, n_targets=0, n_shift=0)
    assert len(calls) == 4


def test_day_ahead_retries_are_deterministic_and_bounded(monkeypatch):
    grid = domains.load_pglib_confirmation_case(CASE57)
    attempts = []

    def dispatch_with_failures(cost, **kwargs):
        attempts.append(kwargs["b_eq"][0])
        if len(attempts) == 1 or always_fail:
            return SimpleNamespace(success=False, status=2, message="Model is infeasible.")
        return linprog(cost, **kwargs)

    monkeypatch.setattr(domains, "linprog", dispatch_with_failures)

    def build():
        return domains.make_opf_confirmation_suite(
            grid, seed=202901, domain_name="ieee57_dryrun", n_archive=1, n_targets=0, n_shift=0
        )

    always_fail = False
    first = build().archive_tasks[0]
    assert first.Pd.sum() == attempts[1] != attempts[0]
    attempts.clear()
    np.testing.assert_array_equal(first.Pd, build().archive_tasks[0].Pd)
    always_fail = True
    attempts.clear()
    with pytest.raises(RuntimeError):
        build()
    assert len(attempts) == len(set(attempts)) == 64


def _synthetic_kf49(lines, start="20180101", end="20251231", *, newline=b"\n",
                    title=b"Average Value Weighted Returns -- Daily"):
    from io import BytesIO
    from zipfile import ZIP_DEFLATED, ZipFile

    header = ("," + ",".join(books._INDUSTRIES)).encode("ascii")
    data = BytesIO()
    with ZipFile(data, "w", ZIP_DEFLATED) as zf:
        zf.writestr("synthetic.csv", newline.join([title, header, *lines]))
    with ZipFile(data) as zf, zf.open("synthetic.csv") as stream:
        return domains._sealed_returns(stream, start, end)


def _synthetic_day(day):
    return day.strftime("%Y%m%d").encode("ascii") + b",1.25" * 49


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
@pytest.mark.parametrize("boundary", [b"", b"Average Equal Weighted Returns -- Daily",
                                      b"20260102" + b",9.0" * 49])
def test_sealed_returns_skip_gap_and_stop_at_first_boundary(monkeypatch, newline, boundary):
    fromstring = np.fromstring
    parsed = []

    def record_values(values, **kwargs):
        parsed.append(values)
        assert values.rstrip() == b"1.25" + b",1.25" * 48
        return fromstring(values, **kwargs)

    monkeypatch.setattr(np, "fromstring", record_values)
    start = date(2025, 9, 1)
    lines = [b"19990104,short", b"20110103,skip without parsing", b"20171229" + b",9.0" * 49]
    lines.extend(_synthetic_day(start + timedelta(days=i)) for i in range(55))
    lines.extend([boundary, b"20251103" + b",9.0" * 49])
    daily = _synthetic_kf49(lines, start=start, newline=newline)
    assert len(parsed) == 55 and daily.shape == (55, 49)
    np.testing.assert_allclose(daily, 0.0125)


@pytest.mark.parametrize("offset", [53, 54])
def test_sealed_returns_reject_out_of_order_and_duplicate_dates(offset):
    start = date(2018, 1, 1)
    lines = [_synthetic_day(start + timedelta(days=i)) for i in range(55)]
    with pytest.raises(ValueError, match="Non-increasing date order"):
        _synthetic_kf49([*lines, lines[offset]], end="20180401")


def test_sealed_returns_reject_interleaved_history_before_skipping():
    start = date(2018, 1, 1)
    lines = [_synthetic_day(start + timedelta(days=i)) for i in range(55)]
    lines.insert(1, b"20171229,never parse this row")
    with pytest.raises(ValueError, match="Non-increasing date order in KF49 stream"):
        _synthetic_kf49(lines, end="20180401")


def test_sealed_returns_require_preceding_value_weighted_title():
    start = date(2018, 1, 1)
    lines = [_synthetic_day(start + timedelta(days=i)) for i in range(55)]
    title = b"Average Value Weighted Returns -- Daily"
    for valid in (title, title.upper()):
        assert _synthetic_kf49(lines, end="20180401", title=valid).shape == (55, 49)
    for invalid in (b"", b"Number of Firms in Portfolios", title + b"\nNumber of Firms in Portfolios"):
        with pytest.raises(ValueError, match="value-weighted"):
            _synthetic_kf49(lines, end="20180401", title=invalid)


def test_sealed_returns_require_value_weighted_block_and_complete_coverage():
    start, end = date(2018, 1, 1), date(2025, 12, 31)
    weekdays = [_synthetic_day(d) for i in range((end - start).days + 1)
                if (d := start + timedelta(days=i)).weekday() < 5]
    assert _synthetic_kf49(weekdays).shape == (len(weekdays), 49)
    for partial in (weekdays[:55], weekdays[:-1], weekdays[:400] + weekdays[500:]):
        with pytest.raises(ValueError, match="coverage"):
            _synthetic_kf49(partial)
    with pytest.raises(ValueError, match="Too few"):
        _synthetic_kf49(weekdays[:49], end="20180401")
    with pytest.raises(ValueError, match="value-weighted"):
        _synthetic_kf49(weekdays, title=b"Average Equal Weighted Returns -- Daily")
    with pytest.raises(PermissionError, match="always forbidden"):
        domains._validate_confirmation_dates(b"20110103", b"20171229", False)


def test_fixture_uses_dev_window_and_balanced_disjoint_panels(monkeypatch):
    load = books.load_kf49

    def checked_load(*args, **kwargs):
        assert str(kwargs["start_date"]) == "1999-01-01"
        assert str(kwargs["end_date"]) == "2010-12-31"
        assert kwargs["use_fixture"] is True
        return load(*args, **kwargs)

    monkeypatch.setattr(books, "load_kf49", checked_load)
    data = domains.load_kf49_confirmation(use_fixture=True)
    assert data.sha256 is None
    basis = data.pca[:, :5]
    suite = domains.make_kf49_confirmation_suite(data, seed=202901, archive_basis=basis)
    assert len(suite.archive_tasks) == len(suite.target_tasks) == 12
    assert len(suite.near_tie_tasks) == 2 and all(task.near_tie for task in suite.near_tie_tasks)
    assert len(suite.shift_tasks) == len(suite.exact_null_tasks) == 3
    assert all(task.signs.prod() == 1 for task in suite.archive_tasks)
    assert all(task.signs.prod() == -1 for task in suite.target_tasks)
    assert Counter(tuple(t.signs) for t in suite.rs_target_tasks) == {
        pattern: 6 for pattern in product((-1, 1), repeat=4) if np.prod(pattern) == -1
    }
    assert len({t.task_id for t in suite.target_tasks + suite.rs_target_tasks}) == 60
    for task in suite.exact_null_tasks:
        np.testing.assert_allclose(task.V_adv @ basis, 0, atol=1e-12)


def test_cli_is_locked_by_default_and_rejects_sealed_fixture(tmp_path, unlock_files):
    output = ["--output-dir", str(tmp_path)]
    args = runner.parse_args(output)
    assert args.dry_run_dev and args.dry_run_opf_case == CASE57
    assert args.opf_replay_block_size == 10
    with pytest.raises(SystemExit):
        runner.parse_args([*output, "--opf-replay-block-size", "0"])
    with pytest.raises(PermissionError, match="--rehearsal requires --frozen-predictor"):
        runner.parse_args([*output, "--dry-run-dev", "--rehearsal"])
    with pytest.raises(PermissionError):
        runner.parse_args([*output, "--execute-sealed"])
    with pytest.raises(PermissionError):
        runner.parse_args([*output, "--dry-run-opf-case", "case300.m"])
    summary, predictor = unlock_files
    with pytest.raises(PermissionError, match="fixture"):
        runner.parse_args([*output, "--execute-sealed", "--use-kf49-fixture",
                           "--v22-summary", str(summary), "--frozen-predictor", str(predictor)])


def test_missing_rehearsal_stops_before_preparation(tmp_path, unlock_files, monkeypatch):
    summary, predictor = unlock_files
    monkeypatch.setattr(domains, "load_pglib_confirmation_case", _forbidden_open)
    monkeypatch.setattr(domains, "load_kf49_confirmation", _forbidden_open)
    folder = tmp_path / "blocked"
    with pytest.raises(PermissionError, match="rehearsal"):
        runner.main(["--stage", "prepare", "--execute-sealed", "--output-dir", str(folder),
                     "--v22-summary", str(summary), "--frozen-predictor", str(predictor)])
    assert not folder.exists()


def test_rehearsal_rejects_unpinned_predictor_before_preparation(tmp_path, synthetic_release):
    folder = tmp_path / "blocked"
    with pytest.raises(PermissionError, match="pinned"):
        runner.main(["--stage", "prepare", "--rehearsal", "--output-dir", str(folder),
                     "--frozen-predictor", str(synthetic_release[1])])
    assert not folder.exists()


def _rehearsal_null(domain, p, B, nr):
    spec = dict(domain=domain, p=p, B=B, n0=runner.N0[B], h_min=runner.H_MIN[B])
    cert = dict(spec, passed=True, **{m + "_upper": 1.2 for m in runner.METRICS})
    strat = dict(spec, within_analytical_bounds=True, alpha=.1, alpha_rule="fixed", sign_rule="G_C_sqrt",
                 replays_per_k=250, strata=[dict(k=k, alpha_eff=.1) for k in range(runner.H_MIN[B], 7)],
                 orthogonality_frob=0., ratios=dict.fromkeys(runner.METRICS, 1.),
                 analytical_upper=dict.fromkeys(runner.METRICS, 1.2))
    return dict(certificate=cert, stratified=strat,
                pilot_invariance=dict(passed=True, mismatches=0, active_history=True, replays=nr))


def _rehearsal_inputs(cfg):
    """Full rehearsal panels with synthetic estimates and eight identical oracle blocks."""
    meta, items, banks = {}, {}, {}
    losses = np.tile([2.] + [0.] * 99, runner.BLOCKS)
    for domain, design in cfg["design"].items():
        grid = domain == runner.OPF
        name = "ieee57_dryrun" if grid else "kf49_dryrun"
        archive = meta[domain] = dict(
            name=name, asset_sha256=CASE57_SHA256 if grid else books.KF49_SHA256,
            sha256=hashlib.sha256(name.encode()).hexdigest(), truths={}, d=49, k_wishart=1,
            top_eigenvalue_gap=1., n_modes=1, archive_mode_weights=[1.])
        if not grid:
            archive["window"] = ["1999-01-01", "2010-12-31"]
        bank = banks[domain] = dict(U=np.eye(49, 1), modes=np.array([[1.]]), weights=np.ones(1))
        for group, count in design["counts"].items():
            truths = archive["truths"][group] = []
            budgets, arms, nr = runner.design(cfg, domain, group)
            for i in range(count):
                label = {"aligned": "target", "shift": "n2"}.get(group, group) if grid else group
                task_id = f"{name}-{label}-{i}"
                p = (.005, .01, .02)[i] if group == "exact_null" else .01
                truths.append(dict(task_id=task_id, gamma=0., p_true=p, p_se=.001, cvar_99_true=2.,
                                   cvar_se=.1, lower=[2.] * 8, upper=[2.] * 8, orthogonality_frob=0.,
                                   source="analytical" if group == "exact_null" else "oracle", eta_99=0.))
                item = items[domain, group, i] = dict(task_id=task_id, budgets={}, rs={})
                key = f"{group}_{i}"
                if runner._policy_panel(domain, group):
                    bank[key + "_costs"] = losses[:, None] + np.arange(6)
                    for arm in arms:
                        item["rs"][arm] = dict(regret=[1.] * nr, tie_aware_regret=[1.] * nr,
                                               pcs_exact=[0] * nr, pcs_tol=[0] * nr, selected=[1] * nr)
                if group in ("rs", "near_tie"):
                    continue
                bank[key + "_loss"] = losses
                if grid:
                    bank[key + "_hit_loss"] = losses[losses > 0]
                    bank[key + "_hit_Y"] = np.ones((runner.BLOCKS, 1))
                for B in budgets:
                    rows = item["budgets"][str(B)] = {}
                    for arm in arms:
                        n0 = 0 if arm == runner.MC else runner.N0[B]
                        # Alternate the transfer label across shifted tasks.
                        delta = .125 if arm == runner.PRIMARY else (.0625 if group == "shift" and i % 2 else .25)
                        raw = [p - .001, p + .001] * (nr // 2)
                        rows[arm] = dict(
                            n_calls_used=B, n0=n0, n2=B - n0, p_raw=raw, p_cv=raw.copy(),
                            target_frac_zero_is=[1 - x for x in raw], mean_weight=[1.] * nr,
                            cvar_99=[2. - delta, 2. + delta] * (nr // 2), cvar_upper=[3.] * nr,
                            abstained=[True] * nr, pilot_hit_rate=[0.] * nr, max_sign_margin=[0.] * nr,
                            proposal_weights=[[] for _ in range(nr)], alpha_eff=[1.] * nr)
                    if group == "exact_null":
                        rows[runner.PRIMARY].update(_rehearsal_null(domain, p, B, nr))
    return meta, items, banks


def _rehearsal_summary(cfg, meta, items, banks):
    return runner.reduce_results(cfg, meta, items, banks, batch=runner._digest(dict(config=cfg, domains=meta)),
                                 shard_sha256={"shard_0000.json": "a" * 64})


@pytest.fixture
def rehearsal_file(tmp_path, unlock_files):
    _, predictor = unlock_files
    args = runner.parse_args(["--output-dir", str(tmp_path), "--dry-run-dev", "--rehearsal",
                              "--frozen-predictor", str(predictor)])
    cfg = runner.configuration(args, *runner._predictor(args))
    cfg.update(aligned_bootstraps=32, shift_bootstraps=32)
    proof = _rehearsal_summary(cfg, *_rehearsal_inputs(cfg))
    path = tmp_path / "rehearsal.json"
    path.write_text(json.dumps(proof, allow_nan=False, default=runner.dev.json_value))
    return path


def _assert_invalid_preparation(proof):
    # Even a consistent batch hash cannot authorize a different design.
    proof["batch"] = runner._digest(dict(config=proof["config"], domains=proof["prepared_archives"]))
    assert not domains.rehearsal_eligible(proof)


def test_rehearsal_rejects_six_failed_eight_block_brackets(rehearsal_file):
    cfg = study.read_json(rehearsal_file)["config"]
    meta, items, banks = _rehearsal_inputs(cfg)
    for (domain, group, i), item in items.items():
        if group == "aligned":
            for rows in item["budgets"].values():
                lower = rows[runner.PRIMARY]["cvar_99"]
                lower[:] = [x + .375 for x in lower]
    summary = _rehearsal_summary(cfg, meta, items, banks)
    cells = summary["endpoints"]["C1"]["cells"]
    assert set(cells) == runner.CELL_KEYS
    for cell in cells.values():
        assert cell["replay_violations"] == 0
        assert cell["z_L"] == pytest.approx(27.495454)
    assert [k for k, ok in summary["rehearsal_checks"].items() if not ok] == ["replay_bracket"]
    assert summary["dry_run_dev_passed"] is False
    assert summary["rehearsal_eligible_for_live_unlock"] is False


def test_shift_weight_residual_fails_at_shard_and_reduction(tmp_path, rehearsal_file):
    cfg = study.read_json(rehearsal_file)["config"]
    meta, items, banks = _rehearsal_inputs(cfg)
    domain, group = runner.OPF, "shift"
    nr = cfg["design"][domain]["shift_replays"]
    item = items[domain, group, 0]
    item.update(domain=domain, group=group, task_idx=0, replay_start=0, replay_stop=nr)
    for rows in item["budgets"].values():
        for row in rows.values():
            for key in runner.dev.REPLAY_FIELDS:
                row.setdefault(key, [0] * nr)
        rows[runner.PRIMARY].update(pilot_H=[0] * nr, pilot_hp=[[0]] * nr, pilot_hm=[[0]] * nr)
    path = tmp_path / "shard.json"
    batch = runner._digest(dict(config=cfg, domains=meta))

    def validate():
        digest = runner._atomic_write_json(path, dict(batch=batch, index=0, items=[item]))
        _, actual = runner.read_shard(path, batch, 0, [runner.dev.block_key(item)], cfg, meta)
        assert digest == actual

    validate()
    for arm in (runner.MC, runner.STATIC, runner.SYM, runner.PRIMARY):
        row = item["budgets"]["128"][arm]
        row["mean_weight"][-1] = .8
        with pytest.raises(ValueError, match="Weight identity"):
            validate()
        summary = _rehearsal_summary(cfg, meta, items, banks)
        diag = summary["weight_identity_diagnostics"]["ieee300/shift/128"]
        assert diag["all_full_support_max_abs_err"] == pytest.approx(.20)
        assert diag["max_abs_err"] == pytest.approx(.20 if arm == runner.PRIMARY else 0)
        assert diag["passed"] is False
        assert summary["endpoints"]["C1"]["cells"]["ieee300/128"]["weight_identity_passed"] is False
        assert summary["endpoints"]["C1"]["weight_identity_passed"] is False
        assert [k for k, ok in summary["rehearsal_checks"].items() if not ok] == ["mean_weight_identity"]
        assert summary["dry_run_dev_passed"] is summary["rehearsal_eligible_for_live_unlock"] is False
        row["mean_weight"][-1] = 1.


def test_rehearsal_needs_disjoint_streams_checks_and_both_cards(rehearsal_file):
    raw = rehearsal_file.read_text()
    proof = json.loads(raw)
    assert proof["rehearsal_eligible_for_live_unlock"] and domains.rehearsal_eligible(proof)
    assert not proof["confirm_v1_1_scorecard"]["all_passed"]
    for seeds in (runner.LIVE_SEEDS, {}, dict(runner.REHEARSAL_SEEDS, stream_seed=20290101)):
        _assert_invalid_preparation(dict(proof, config=dict(proof["config"], seeds=seeds)))
    for section, version in product((None, "config", "confirm_v1_1_scorecard"), ("confirm_v1.1", "confirm_v1.1a")):
        changed = json.loads(raw)
        target = changed[section] if section else changed
        target["protocol_version"] = version
        _assert_invalid_preparation(changed)
    for key in proof["rehearsal_checks"]:
        changed = json.loads(raw)
        del changed["rehearsal_checks"][key]
        assert not domains.rehearsal_eligible(changed)
        for flag in (False, 1):
            changed["rehearsal_checks"][key] = flag
            assert not domains.rehearsal_eligible(changed)
    for card in ("confirm_v1_1_scorecard", "confirm_v1_0_original_scorecard"):
        for key in ("binding", "all_passed", "endpoints"):
            changed = json.loads(raw)
            if key == "endpoints":
                del changed[card][key]["C4"]
            else:
                changed[card][key] = not changed[card][key]
            assert not domains.rehearsal_eligible(changed)
    proof["endpoints"]["C1"]["passed"] = not proof["endpoints"]["C1"]["passed"]
    assert not domains.rehearsal_eligible(proof)


def test_rehearsal_rejects_bare_endpoint_flags(rehearsal_file):
    proof = study.read_json(rehearsal_file)
    stubs = {key: {"passed": False} for key in proof["endpoints"]}
    proof["endpoints"] = stubs
    for key in ("confirm_v1_1_scorecard", "confirm_v1_0_original_scorecard"):
        proof[key].update(endpoints=stubs, all_passed=False)
    assert not domains.rehearsal_eligible(proof)


def test_rehearsal_recomputes_integrity_and_controls(rehearsal_file):
    # Keep both cards in agreement while changing the underlying evidence.
    def duplicate_prediction(endpoints):
        predictor = endpoints["C5"]["transfer_predictor"]
        for budget in ("128", "pooled"):
            rows = predictor[budget]["predictions"]
            rows[1]["task_id"] = rows[0]["task_id"]

    def replace_null(endpoints):
        nulls = endpoints["C5"]["exact_null"]
        nulls["ieee300/128/unknown"] = nulls.pop(next(iter(nulls)))

    raw = rehearsal_file.read_text()
    for change in (
        lambda e: e["C1"]["cells"].pop("ieee300/128"),
        lambda e: e["C1"]["cells"]["ieee300/128"].update(z_L=27.5),
        lambda e: e["C1"]["cells"]["ieee300/128"].update(z_U=-2.01),
        lambda e: e["C1"]["cells"]["ieee300/128"].update(replay_violations=False),
        lambda e: e["C1"]["cells"]["ieee300/128"].update(max_abs_err=.2),
        lambda e: e["C1"]["cells"]["ieee300/128"]["z"].update(p_cv=None),
        lambda e: e["C5"]["empirical_shift"]["ieee300/128"]["metrics"].pop("p_raw"),
        lambda e: next(iter(e["C5"]["exact_null"].values())).update(orthogonality_frob=.01),
        lambda e: next(iter(e["C5"]["exact_null"].values()))["certificate"].update(passed=False),
        lambda e: next(iter(e["C5"]["exact_null"].values()))["pilot_invariance"].update(passed=False),
        lambda e: e["C5"]["transfer_predictor"]["128"]["predictions"].pop(),
        lambda e: e["C5"]["transfer_predictor"]["pooled"]["predictions"].pop(),
        duplicate_prediction, replace_null,
    ):
        proof = json.loads(raw)
        for source in (proof, proof["confirm_v1_1_scorecard"], proof["confirm_v1_0_original_scorecard"]):
            change(source["endpoints"])
        assert not domains.rehearsal_eligible(proof)


def test_rehearsal_requires_provenance_leakage_and_weight_diagnostics(rehearsal_file):
    raw = rehearsal_file.read_text()
    for change in (
        lambda s: s.update(batch="invalid"),
        lambda s: s.update(shard_sha256={}),
        lambda s: s.update(shard_sha256={"shard_0001.json": "a" * 64}),
        lambda s: s.update(shard_sha256={"shard_0000.json": "z" * 64}),
        lambda s: s.pop("ieee_leakage_diagnostics"),
        lambda s: s["ieee_leakage_diagnostics"]["shift"]["256"].popitem(),
        lambda s: s["weight_identity_diagnostics"].pop("ieee300/shift/128"),
        lambda s: s["weight_identity_diagnostics"]["ieee300/shift/128"].update(max_abs_err=.2),
        lambda s: s["weight_identity_diagnostics"]["ieee300/exact_null/512"].update(
            all_full_support_max_abs_err=.2),
    ):
        proof = json.loads(raw)
        change(proof)
        assert not domains.rehearsal_eligible(proof)
    proof = json.loads(raw)
    leakage = proof["ieee_leakage_diagnostics"]["aligned"]["128"]
    leakage["unknown"] = leakage.pop(next(iter(leakage)))
    assert not domains.rehearsal_eligible(proof)


def test_rehearsal_requires_registered_replays_and_inputs(rehearsal_file, unlock_files):
    raw = rehearsal_file.read_text()
    proof = json.loads(raw)
    assert domains.rehearsal_eligible(proof)

    for domain, plan in proof["config"]["design"].items():
        assert (plan["dev_replays"], plan["shift_replays"], plan["null_replays"]) == (8, 16, 16)
        for key in ("dev_replays", "shift_replays", "null_replays"):
            changed = json.loads(raw)
            changed["config"]["design"][domain][key] -= 1
            _assert_invalid_preparation(changed)
        for group in plan["counts"]:
            changed = json.loads(raw)
            changed["config"]["design"][domain]["counts"][group] += 1
            _assert_invalid_preparation(changed)
    for key in ("dry_run_dev", "rehearsal", "smoke", "use_kf49_fixture"):
        changed = json.loads(raw)
        changed["config"][key] = not changed["config"][key]
        _assert_invalid_preparation(changed)
    for key in ("confirm_v1_1a_manifest_sha256", "prior_v1_1a_failed_receipt_sha256"):
        changed = json.loads(raw)
        changed["config"][key] = "0" * 64
        _assert_invalid_preparation(changed)
    for model in (None, {}, dict(proof["config"]["predictor"], coef=[])):
        _assert_invalid_preparation(dict(proof, config=dict(proof["config"], predictor=model)))
    for domain, changes in ((runner.OPF, dict(asset_sha256=opf.CASE118_SHA256)),
                            (runner.OPF, dict(sha256="bad")), (runner.KF, dict(sha256=None)),
                            (runner.KF, dict(asset_sha256=None)), (runner.KF, dict(window=[]))):
        changed = json.loads(raw)
        changed["prepared_archives"][domain].update(changes)
        _assert_invalid_preparation(changed)
    for key, value in (("dry_run_dev_passed", False), ("rehearsal_eligible_for_live_unlock", 1),
                       ("confirm_manifest_sha256", "0" * 64), ("frozen_predictor_sha256", "0" * 64)):
        rehearsal_file.write_text(json.dumps(dict(proof, **{key: value})))
        with pytest.raises(PermissionError, match="rehearsal"):
            domains.verify_confirmation_unlock(*unlock_files, dry_run_summary_path=rehearsal_file)


def _live_options(unlock_files, proof, registry, folder):
    summary, predictor = unlock_files
    return ["--execute-sealed", "--v22-summary", str(summary), "--frozen-predictor", str(predictor),
            "--dry-run-summary", str(proof), "--reservation-registry", str(registry),
            "--output-dir", str(folder)]


def test_rehearsal_and_live_seed_routing(tmp_path, rehearsal_file, unlock_files, monkeypatch):
    manifest = domains.confirmation_manifest()
    assert runner.LIVE_SEEDS == manifest["confirmation_seeds"] == dict(
        suite_seed=202901, stream_seed=20290101, bootstrap_seed=20290102)
    assert runner.REHEARSAL_SEEDS == manifest["rehearsal_seeds"] == dict(
        suite_seed=20290199, stream_seed=2029019901, bootstrap_seed=2029019902)
    assert set(runner.LIVE_SEEDS.values()).isdisjoint(runner.REHEARSAL_SEEDS.values())
    args = runner.parse_args(_live_options(unlock_files, rehearsal_file, tmp_path / "r", tmp_path))
    live = runner.configuration(args, *runner._predictor(args))
    rehearsal = study.read_json(rehearsal_file)["config"]
    binding = runner._binding(args, live)
    assert binding["seeds"] == runner.LIVE_SEEDS
    assert binding["rehearsal_seeds"] == runner.REHEARSAL_SEEDS
    assert binding["v22_original_all_passed"] is False
    assert binding["confirm_v1_0_manifest_sha256"] == domains.CONFIRM_V1_0_MANIFEST_SHA256
    assert binding["confirm_v1_1_manifest_sha256"] == domains.CONFIRM_V1_1_MANIFEST_SHA256
    assert binding["prior_failed_receipt_sha256"] == domains.PRIOR_FAILED_RECEIPT_SHA256
    for record in (rehearsal, live, binding):
        assert record["confirm_v1_1a_manifest_sha256"] == domains.CONFIRM_V1_1A_MANIFEST_SHA256
        assert record["prior_v1_1a_failed_receipt_sha256"] == domains.PRIOR_V1_1A_FAILED_RECEIPT_SHA256
    assert binding["round4_ruling_delta_sha256"] == manifest["amendment_provenance"]["round4_ruling_delta_sha256"]

    def panels(data, *, seed, n_targets, n_shift, **kwargs):
        observed.append(seed)
        return SimpleNamespace(archive_tasks=[], target_tasks=[None] * n_targets, shift_tasks=[None] * n_shift,
                               exact_null_tasks=[None] * 3, near_tie_tasks=[None] * 2)

    observed = []
    monkeypatch.setattr(domains, "make_opf_confirmation_suite", panels)
    for cfg, seeds in ((rehearsal, runner.REHEARSAL_SEEDS), (live, runner.LIVE_SEEDS)):
        assert cfg["seeds"] == seeds and cfg["protocol_version"] == "confirm_v1.1b"
        assert cfg["algorithm"]["cv_clip_bounds"] == [0.0, 0.01]
        runner.make_panels(cfg, runner.OPF, SimpleNamespace(source_sha256=CASE57_SHA256))
        assert observed.pop() == seeds["suite_seed"]
        for i, domain in enumerate((runner.OPF, runner.KF)):
            for bootstrap, key in ((False, "stream_seed"), (True, "bootstrap_seed")):
                expected = np.random.SeedSequence([seeds[key], i, 3, 256])
                actual = runner.seed(cfg, domain, 3, 256, bootstrap=bootstrap)
                np.testing.assert_array_equal(actual.generate_state(4), expected.generate_state(4))


def test_configuration_rejects_protocol_seed_and_clip_drift(tmp_path, monkeypatch):
    args = runner.parse_args(["--output-dir", str(tmp_path)])
    manifest = domains.confirmation_manifest()
    monkeypatch.setattr(domains, "confirmation_manifest", lambda: amended)
    for key, value in (("protocol_version", "confirm_v1.0"), ("protocol_version", "confirm_v1.1"),
                       ("protocol_version", "confirm_v1.1a"),
                       ("confirmation_seeds", runner.REHEARSAL_SEEDS),
                       ("rehearsal_seeds", runner.LIVE_SEEDS),
                       ("frozen_algorithm_under_test",
                        dict(manifest["frozen_algorithm_under_test"], cv_clip_bounds=[0.0, 0.02]))):
        amended = dict(manifest, **{key: value})
        with pytest.raises(ValueError, match="manifest"):
            runner.configuration(args, None)


def test_receipt_requires_current_reservation(tmp_path, rehearsal_file, unlock_files, monkeypatch):
    registry = tmp_path / "registry.json"
    options = _live_options(unlock_files, rehearsal_file, registry, tmp_path / "output")
    args = runner.parse_args(options)
    cfg = runner.configuration(args, *runner._predictor(args))

    def verify():
        return domains.verify_confirmation_unlock(*unlock_files, dry_run_summary_path=rehearsal_file,
                                                   reservation_path=registry)

    with pytest.raises(PermissionError, match="reservation"):
        verify()
    record = runner._reservation(args, cfg)
    with pytest.raises(PermissionError, match="reservation"):
        verify()
    record["state"] = "running_prepare"
    record["pending"] = ["prepare"]
    registry.write_text(json.dumps(record))
    receipt = verify()
    # An alternate test registry can never authorize an actual data loader.
    with pytest.raises(PermissionError):
        domains._require_unlock(receipt)
    monkeypatch.setattr(domains, "RESERVATION_REGISTRY", registry)
    domains._require_unlock(receipt)
    receipt["frozen_predictor"]["coef"][0] += 1
    with pytest.raises(PermissionError):
        domains._require_unlock(receipt)
    receipt = verify()
    for key in ("v22_summary_sha256", "frozen_predictor_sha256", "dry_run_summary_sha256",
                "confirm_manifest_sha256", "confirm_v1_0_manifest_sha256", "round4_ruling_delta_sha256",
                "confirm_v1_1_manifest_sha256", "prior_failed_receipt_sha256",
                "confirm_v1_1a_manifest_sha256", "prior_v1_1a_failed_receipt_sha256",
                "v22_original_all_passed", "seeds", "rehearsal_seeds", "code_sha", "execute_sealed", "output_dir"):
        registry.write_text(json.dumps(dict(record, **{key: None})))
        with pytest.raises(PermissionError, match="reservation"):
            verify()
    registry.write_text(json.dumps(dict(record, state="completed")))
    with pytest.raises(PermissionError, match="reservation"):
        verify()
    with pytest.raises(PermissionError):
        domains._require_unlock(receipt)


def test_prepare_value_error_is_terminal_and_blocks_retry(tmp_path, rehearsal_file, unlock_files, monkeypatch):
    folder, registry = tmp_path / "output", tmp_path / "registry.json"
    options = _live_options(unlock_files, rehearsal_file, registry, folder)

    def corrupt_preparation(cfg, domain, data, path):
        np.savez(path, synthetic=[0])
        return dict(sha256="0" * 64)

    monkeypatch.setattr(domains, "load_pglib_confirmation_case", lambda *a, **kw: object())
    monkeypatch.setattr(domains, "load_kf49_confirmation", lambda **kw: object())
    monkeypatch.setattr(runner, "prepare_domain", corrupt_preparation)
    with pytest.raises(ValueError, match="data SHA-256 mismatch") as error:
        runner.main([*options, "--stage", "prepare"])
    record = json.loads(registry.read_text())
    assert record["state"] == "failed_terminal"
    assert record["failure"] == dict(stage="prepare", exception="ValueError", message=str(error.value))
    assert not record["finished"] and not record["pending"] and not record["incidents"]
    for extra in ([], ["--infrastructure-retry", "Scheduler event 123, node down"]):
        with pytest.raises(PermissionError, match="failed_terminal"):
            runner.main([*options, "--stage", "prepare", *extra])
        assert json.loads(registry.read_text()) == record


@pytest.mark.parametrize("error", [PermissionError, FileNotFoundError, AssertionError, KeyError, TypeError,
                                   RuntimeError, MemoryError, TimeoutError])
def test_prepare_failure_classification(tmp_path, rehearsal_file, unlock_files, monkeypatch, error):
    registry = tmp_path / "registry.json"
    options = _live_options(unlock_files, rehearsal_file, registry, tmp_path / "output")

    def fail(*args, **kwargs):
        raise error("synthetic preparation failure")

    monkeypatch.setattr(domains, "load_pglib_confirmation_case", fail)
    with pytest.raises(error, match="synthetic preparation failure"):
        runner.main([*options, "--stage", "prepare"])
    record = json.loads(registry.read_text())
    if error in (MemoryError, TimeoutError):
        assert record["state"] == "interrupted_infra" and record["pending"] == ["prepare"]
        assert record["exception_type"] == error.__name__
    else:
        assert record["state"] == "failed_terminal" and record["failure"]["exception"] == error.__name__


@pytest.mark.parametrize("change", ["all_passed", "batch", "shard_sha256"])
def test_single_shot_registry_and_interruption(tmp_path, rehearsal_file, unlock_files, monkeypatch, change):
    folder, registry = tmp_path / "output", tmp_path / "registry.json"
    options = _live_options(unlock_files, rehearsal_file, registry, folder)
    retry = ["--infrastructure-retry", "Scheduler event 123, node down"]

    def record():
        return json.loads(registry.read_text())

    def load(*args, **kwargs):
        assert kwargs["unlock_receipt"]["live"] is True
        assert record()["state"] == "running_prepare"
        if not record()["incidents"]:
            raise OSError("node unavailable")
        return object()

    def prepare(cfg, domain, data, path):
        np.savez(path, synthetic=[0])
        return dict(sha256=study.file_sha256(path))

    def run_shard(*args):
        if len(record()["incidents"]) == 1:
            raise KeyboardInterrupt
        return []

    decisions = []

    def reduce(*args, **provenance):
        assert record()["state"] == "running_reduce"
        decisions.append(False)
        return dict(all_passed=False, **provenance)

    publish = runner._atomic_write_json

    def interrupt_after_publication(path, obj):
        digest = publish(path, obj)
        if path.name == "confirmation_summary.json" and len(record()["incidents"]) == 2:
            raise OSError("node failure after publishing the decision")
        return digest

    monkeypatch.setattr(runner, "_atomic_write_json", interrupt_after_publication)
    monkeypatch.setattr(domains, "load_pglib_confirmation_case", load)
    monkeypatch.setattr(domains, "load_kf49_confirmation", load)
    monkeypatch.setattr(runner, "prepare_domain", prepare)
    monkeypatch.setattr(runner, "plan", lambda cfg: [])
    monkeypatch.setattr(runner, "run_shard", run_shard)
    monkeypatch.setattr(runner, "reduce_results", reduce)
    with pytest.raises(PermissionError, match="No existing"):
        runner.main([*options, *retry])
    assert not registry.exists()
    with pytest.raises(OSError, match="node unavailable"):
        runner.main([*options, "--stage", "prepare"])
    interrupted = record()
    assert interrupted["state"] == "interrupted_infra"
    assert interrupted["exception_type"] == "OSError"
    for incident in ("x", "node   crash  \t", "rerun after failed G2 validation", "scheduler looks fine",
                     "network timeout", "scheduler timeout", "node unavailable", "disk failure 123"):
        with pytest.raises(PermissionError, match="incident"):
            runner.main([*options, "--stage", "prepare", "--infrastructure-retry", incident])
        assert record() == interrupted
    with pytest.raises(PermissionError, match="infrastructure-retry"):
        runner.main(options)
    for key in ("v22_summary_sha256", "frozen_predictor_sha256", "dry_run_summary_sha256",
                "confirm_manifest_sha256", "confirm_v1_0_manifest_sha256", "round4_ruling_delta_sha256",
                "confirm_v1_1_manifest_sha256", "prior_failed_receipt_sha256",
                "confirm_v1_1a_manifest_sha256", "prior_v1_1a_failed_receipt_sha256",
                "v22_original_all_passed", "output_dir", "seeds", "rehearsal_seeds", "code_sha"):
        registry.write_text(json.dumps(dict(interrupted, **{key: "different"})))
        with pytest.raises(PermissionError, match="Incompatible"):
            runner.main([*options, *retry])
    registry.write_text(json.dumps(interrupted))
    runner.main([*options, "--stage", "prepare", *retry])
    assert record()["state"] == "sharding"
    assert record()["incidents"] == [dict(stage="prepare", incident=retry[-1])]
    with pytest.raises(PermissionError, match="unstarted"):
        runner.main([*options, "--stage", "shard", *retry])
    with pytest.raises(KeyboardInterrupt):
        runner.main([*options, "--stage", "shard"])
    interrupted = record()
    assert interrupted["state"] == "interrupted_infra"
    assert interrupted["exception_type"] == "KeyboardInterrupt"
    assert interrupted["resume_state"] == "running_shard"
    # An external kill leaves the pending shard without an exception handler update.
    interrupted["state"] = interrupted.pop("resume_state")
    registry.write_text(json.dumps(interrupted))
    with pytest.raises(PermissionError, match="infrastructure-retry"):
        runner.main([*options, "--stage", "shard"])
    runner.main([*options, "--stage", "shard", *retry])
    assert record()["state"] == "sharding"
    with pytest.raises(PermissionError):
        runner.main([*options, "--stage", "shard", *retry])
    with pytest.raises(OSError, match="after publishing"):
        runner.main([*options, "--stage", "reduce"])
    assert record()["state"] == "interrupted_infra" and record()["resume_state"] == "running_reduce"
    output = folder / "confirmation_summary.json"
    expected = output.read_bytes()
    altered = json.loads(expected)
    altered[change] = {"all_passed": True, "batch": "0" * 64, "shard_sha256": {}}[change]
    output.write_text(json.dumps(altered))
    if change != "all_passed":
        with pytest.raises(ValueError, match="Incompatible summary"):
            runner.main([*options, "--stage", "reduce", *retry])
        assert record()["state"] == "failed_terminal" and "reduce" not in record()["finished"]
        return
    runner.main([*options, "--stage", "reduce", *retry])
    assert decisions == [False, False]
    assert output.read_bytes() == expected
    assert record()["finished"]["reduce"] == hashlib.sha256(expected).hexdigest()
    assert [event["stage"] for event in record()["incidents"]] == ["prepare", "shard_0000", "reduce"]
    assert record()["state"] == "completed"
    assert set(record()["finished"]) == {"prepare", "shard_0000", "reduce"}
    assert json.loads((folder / "confirmation_summary.json").read_text())["all_passed"] is False
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    copies = [relocated / f.name for f in unlock_files]
    for src, dest in zip(unlock_files, copies, strict=True):
        dest.write_bytes(src.read_bytes())
    for extra in ([], retry):
        for cli in (options, _live_options(copies, rehearsal_file, registry, relocated)):
            with pytest.raises(PermissionError, match="completed"):
                runner.main([*cli, *extra])


def test_cli_registry_override_is_test_only(tmp_path, monkeypatch):
    options = ["--output-dir", str(tmp_path)]
    assert runner.parse_args(options).reservation_registry == (
        PROJECT / "workflow/02_plan/.sealed_confirmation_v1_1b_reservation.json")
    monkeypatch.setattr(sys, "argv", [str(RUNNER), *options, "--reservation-registry", str(tmp_path / "r")])
    with pytest.raises(PermissionError, match="unit tests"):
        runner.parse_args()


def test_durable_publication_and_single_read_shard(tmp_path, monkeypatch):
    path = tmp_path / "shard.json"
    events = []
    original_sync, original_read = os.fsync, Path.read_bytes

    def sync(fd):
        directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        events.append(("directory" if directory else "file", path.exists()))
        original_sync(fd)

    def read_once(file):
        assert file == path
        events.append(("read", True))
        return original_read(file)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(Path, "read_bytes", read_once)
    digest = runner._atomic_write_json(path, dict(index=0, batch="checked", items=[]))
    assert runner.read_shard(path, "checked", 0, [], {}, {}) == ({}, digest)
    assert events == [("file", False), ("directory", True), ("read", True)]
    assert digest == hashlib.sha256(original_read(path)).hexdigest()


def test_evidence_read_preserves_infrastructure_errors(tmp_path, monkeypatch):
    path = tmp_path / "evidence.json"
    with pytest.raises(PermissionError):
        domains._read_document(path, "missing evidence")

    def interrupted(*args, **kwargs):
        raise TimeoutError("storage read interrupted")

    monkeypatch.setattr(Path, "open", interrupted)
    with pytest.raises(TimeoutError):
        domains._read_document(path, "evidence")


def test_scoped_bank_verification_and_heavy_first_plan(tmp_path):
    args = runner.parse_args(["--output-dir", str(tmp_path), "--num-shards", "96", "--stage", "shard"])
    cfg = runner.configuration(args, None)
    work = runner.plan(cfg)
    groups = [(runner.OPF, g) for g in ("aligned", "shift", "near_tie", "exact_null")]
    groups += [(runner.KF, g) for g in ("rs", "aligned", "shift", "near_tie", "exact_null")]
    order = [groups.index(k[:2]) for k in work]
    assert order == sorted(order)
    for i in range(96):
        shard = work[i::96]
        assert [k[:2] for k in shard[:2]] == groups[:2]
    for d, g, i, start, stop in work:
        if d == runner.KF or g == "exact_null":
            assert (start, stop) == (0, runner.design(cfg, d, g)[2])
        else:
            assert stop - start == 10
    needed = {key[0] for key in work[::96]}
    assert needed == {runner.OPF}
    grid = tmp_path / f"{runner.OPF}.npz"
    np.savez(grid, test=[1])
    info = tmp_path / "prepared.json"
    prepared = dict(config=cfg, domains={runner.OPF: dict(sha256=study.file_sha256(grid)),
                                         runner.KF: dict(sha256="0" * 64)})
    digest = runner._atomic_write_json(info, prepared)
    with runner._prepared_banks(tmp_path, cfg, digest, needed) as (meta, batch, banks):
        assert set(banks) == needed and banks[runner.OPF]["test"].item() == 1
        assert batch == runner._digest(prepared)
    with pytest.raises(FileNotFoundError):
        runner._checked_preparation(info, cfg)
    with pytest.raises(ValueError, match="Incompatible"):
        runner._checked_preparation(info, dict(cfg, num_shards=1), domains_needed=set())
    grid.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        runner._checked_preparation(info, cfg, domains_needed=needed)


def test_replay_blocks_reject_gaps_overlaps_and_missing_tasks(tmp_path):
    cfg = runner.configuration(runner.parse_args(["--output-dir", str(tmp_path),
                                                  "--opf-replay-block-size", "3"]), None)
    for spec in cfg["design"].values():
        spec["counts"] = dict.fromkeys(runner.GROUPS, 0)
    cfg["design"][runner.OPF].update(shift_replays=8)
    cfg["design"][runner.OPF]["counts"]["shift"] = 1
    blocks = [dict(domain=d, group=g, task_idx=i, replay_start=a, replay_stop=b, task_id="task", budgets={}, rs={})
              for d, g, i, a, b in runner.plan(cfg)]
    a, b, c = blocks
    assert [(x["replay_start"], x["replay_stop"]) for x in blocks] == [(0, 3), (3, 6), (6, 8)]
    assert set(runner.merge_replay_blocks([b, c, a], cfg)) == {(runner.OPF, "shift", 0)}
    for bad in ([], [a, c], [a, b], [b, c], [a, b, b, c], [a, dict(b, replay_start=2), c]):
        with pytest.raises(ValueError):
            runner.merge_replay_blocks(bad, cfg)


def test_input_path_guards_precede_authentication(tmp_path, monkeypatch):
    directory = tmp_path / "data"
    directory.mkdir()
    (tmp_path / "linked").symlink_to(directory, target_is_directory=True)
    for name in (CASE57.name, books.KF49_FILENAME):
        (directory / name).symlink_to(tmp_path / "unused")
    monkeypatch.setattr(Path, "open", _forbidden_open)
    monkeypatch.setattr(domains, "_require_unlock", _forbidden_open)
    for dry in (True, False):
        for folder in (directory, tmp_path / "linked", tmp_path / "case300"):
            with pytest.raises(PermissionError):
                domains.load_kf49_confirmation(folder, dry_run_dev=dry)
        for path in (directory / CASE57.name, tmp_path / "renamed.m", tmp_path / "linked" / CASE57.name):
            with pytest.raises(PermissionError):
                domains.load_pglib_confirmation_case(path, dry_run_dev=dry)
        with monkeypatch.context() as patch:
            patch.setattr(books, "KF49_FILENAME", "renamed.zip")
            with pytest.raises(PermissionError):
                domains.load_kf49_confirmation(tmp_path, dry_run_dev=dry)


def test_reference_resampling_matches_explicit_bank_and_preserves_atoms():
    rng = np.random.default_rng(805)
    counts = runner._multiplicity(rng, 20)
    for size in (80, 800):
        loss = np.maximum(rng.normal(size=size) - 2.0, 0.0)
        expected = [
            runner.core.weighted_ru_cvar(np.repeat(loss, np.repeat(row, size // 8)), np.ones(size))
            for row in counts
        ]
        np.testing.assert_allclose(runner._bank_draws(loss, counts), expected)


def test_ru_bracket_uses_opposite_reference_and_checks_every_replay():
    truth = dict(gamma=0, p_true=0.25, p_se=0, cvar_99_true=2, cvar_se=0,
                 lower=[1.0] * 8, upper=[3.0] * 8)
    row = dict(p_raw=[0.25] * 3, p_cv=[0.25] * 3, target_frac_zero_is=[0.75] * 3,
               mean_weight=[1.0] * 3, cvar_99=[2.5] * 3, cvar_upper=[2.5] * 3)
    rows = [{runner.PRIMARY: row}]
    assert runner.integrity(rows, [truth])["passed"]
    row["cvar_99"][1] += 1e-10
    assert runner.integrity(rows, [truth])["passed"]
    row["cvar_99"][1] += 1e-8
    cell = runner.integrity(rows, [truth])
    assert cell["replay_violations"] == 1 and not cell["passed"]
    row.update(cvar_99=[4.0] * 3, cvar_upper=[5.0] * 3)
    assert not runner.integrity(rows, [truth])["passed"]


def test_frozen_design_and_comparators(tmp_path):
    config = runner.configuration(runner.parse_args(["--output-dir", str(tmp_path)]), None)
    assert config["n_archive"] == 12 and config["n_archive_draws"] == 4096
    assert config["shift_bootstraps"] == 20000
    assert set(config["design"]) == {"ieee300", "kf49_2018_2025"}
    model = dict(U=np.eye(42, 4), modes=None, weights=None, tail=None, k_axis=2)
    for domain, plan in config["design"].items():
        is_grid = domain == "ieee300"
        assert plan["n_oracle"] == (20000 if is_grid else 80000)
        assert plan["shift_replays"] == (80 if is_grid else 320)
        assert plan["dev_replays"] == 80 and plan["null_replays"] == 200
        assert plan["counts"] == dict(aligned=12, shift=12 if is_grid else 3, near_tie=2,
                                      rs=0 if is_grid else 48, exact_null=3)
        for budget, n0, h in ((128, 16, 3), (256, 24, 4), (512, 24, 4)):
            arms = runner.arm_matrix(domain, model, budget)
            assert set(arms) == set(plan["comparators"])
            for name in ("focused_G_C_sqrt", "axis_aligned_matched_rank", "axis_aligned_tuned_rank"):
                opts = arms[name][2]
                assert dict(sign_rule="G_C_sqrt", radius_mult=1.45, pilot_width=0.35,
                            comp_scale=1.15, pilot="focused", n0=n0, h_min=h, alpha=0.10,
                            alpha_rule="fixed", clip_cv=True).items() <= opts.items()
            assert arms["archive_projected_ce_is"][2]["radius_mult"] == 1.20
            assert arms["archive_projected_ce_is_r145"][2]["radius_mult"] == 1.45


# Install before importing the runner and isolate the permanent audit hook to a subprocess.
_GUARDED_CLI = """
import os, runpy, sys
def guard(event, args):
    if event == "open" and not isinstance(args[0], int):
        name = os.path.basename(os.fsdecode(args[0])).lower()
        if "case300" in name or name.startswith("49_industry_portfolios_daily"):
            raise AssertionError("Attempted to open a protected input " + name)
sys.addaudithook(guard)
sys.argv.pop(0)
sys.path[0] = os.path.dirname(sys.argv[0])
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _run_smoke(folder, args, num_shards, block_size):
    partition = ("--num-shards", str(num_shards), "--opf-replay-block-size", str(block_size))
    for stage, index in [("prepare", 0), *(("shard", i) for i in range(num_shards)), ("reduce", 0)]:
        subprocess.run([sys.executable, "-B", "-c", _GUARDED_CLI, str(RUNNER),
                        "--output-dir", str(folder), *args, *partition, "--stage", stage,
                        "--shard-index", str(index)], cwd=PROJECT, check=True)
    return study.read_json(folder / "confirmation_summary.json")


def test_confirmation_smoke(tmp_path, unlock_files):
    _, predictor = unlock_files
    folder = tmp_path / "smoke"
    args = ("--dry-run-dev", "--use-kf49-fixture", "--smoke", "--frozen-predictor", str(predictor))
    summary = _run_smoke(folder, args, num_shards=1, block_size=100)
    json.dumps(summary, allow_nan=False)
    assert summary["dry_run_dev_passed"] and not summary["all_passed"]
    assert summary["protocol_version"] == "confirm_v1.1b"
    assert summary["config"]["seeds"] == runner.REHEARSAL_SEEDS
    assert summary["rehearsal_eligible_for_live_unlock"] is False
    assert summary["frozen_predictor_sha256"] == study.file_sha256(predictor)
    assert summary["confirm_manifest_sha256"] == study.file_sha256(runner.MANIFEST)
    with pytest.raises(PermissionError, match="rehearsal"):
        domains.verify_confirmation_unlock(*unlock_files, dry_run_summary_path=folder / "confirmation_summary.json")
    assert summary["prepared_archives"][runner.OPF]["asset_sha256"] == CASE57_SHA256
    assert summary["prepared_archives"][runner.OPF]["base_mva"] == 100.0
    assert summary["prepared_archives"][runner.OPF]["f_shift_max_abs_mw"] == 0.0
    assert summary["prepared_archives"][runner.KF]["asset_sha256"] is None
    endpoints = summary["endpoints"]
    assert set(endpoints) == {"C1", "C2", "C3", "C4", "C5"}
    assert all(isinstance(result["passed"], bool) for result in endpoints.values())
    assert len(endpoints["C1"]["cells"]) == 6
    for cell in endpoints["C1"]["cells"].values():
        assert cell["oracle_blocks"] == 8 and cell["replay_violations"] == 0
        assert {"z_L", "z_U", "passed"} <= cell.keys()

    estimation = endpoints["C2"]
    lcl, opf = estimation["lcl95"], estimation["opf_vs_omc"]
    assert Counter(key.split("/")[-1] for key in lcl) == {
        "crude_mc": 2, "archive_projected_ce_is": 2, "as_dis_sym0_nopilot": 1,
    }
    assert "equal_weight/as_dis_sym0_nopilot" in lcl
    assert set(opf) == {"p_cv", "cvar_99"}
    assert estimation["passed"] == (
        all(x is not None and x > 1.0 for x in lcl.values())
        and opf["cvar_99"] is not None and opf["cvar_99"] >= 2.0
    )
    secondary = opf["p_cv"] is not None and opf["p_cv"] >= 2.0
    assert estimation["secondary_opf_p_cv_vs_omc_ge_2"] == secondary
    original = summary["confirm_v1_0_original_scorecard"]["endpoints"]
    assert original["C2"]["passed"] == (estimation["passed"] and secondary)
    rotation = endpoints["C3"]["harmonic_vrf"]
    assert Counter(key.split("/")[-1] for key in rotation) == {"p_cv": 2, "p_raw": 2, "cvar_99": 2}
    assert endpoints["C3"]["passed"] == all(x is not None and x >= 2.0 for x in rotation.values())

    decision = endpoints["C4"]
    ci, tost = decision["opf_ci95"], decision["kf49_tost"]
    assert set(ci) == {"crude_mc", "omc_structural_trigger_is"}
    assert tost["n_tasks"] == 8 and {"upper_plus", "upper_minus"} <= tost.keys()
    assert decision["omc_kf49_pair_intersection"]["mean_regret"] >= 0
    assert decision["passed"] == (
        all(lo <= hi < 0 for lo, hi in ci.values())
        and all(tost[k] is not None and tost[k] < 0 for k in ("upper_plus", "upper_minus"))
        and tost["n_tasks"] == 48
    )

    safety = endpoints["C5"]
    assert len(safety["exact_null"]) == 18 and len(safety["empirical_shift"]) == 6
    for null in safety["exact_null"].values():
        assert null["pilot_invariance"]["passed"]
        assert null["orthogonality_frob"] <= 1e-10
        assert 0 <= null["clopper_pearson_lcl"] <= 1
    assert not safety["passed"]  # A reduced smoke sample cannot certify the 95% CP floor.
    model = json.loads(predictor.read_text())
    for budget, h_min in (("128", 3), ("256", 4), ("512", 4)):
        report = safety["transfer_predictor"][budget]
        assert report["refit"] is False and report["predictions"]
        for row in report["predictions"]:
            x = np.array([row["features"][key] for key in model["feature_names"]])
            z = (x - model["means"]) / model["stds"]
            assert row["score"] == pytest.approx(expit(model["intercept"] + z @ model["coef"]))
            assert row["feature_replay_index"] == 0 and row["label_replay_range"][0] == 1
            assert row["h_min"] == h_min and row["baseline_positive"] == (row["H"] >= h_min)

    shard = folder / "shard_0000.json"
    obj = json.loads(shard.read_text())
    _check_smoke_diagnostics(folder, summary, obj)
    _check_smoke_partition_invariance(folder, args, summary)
    del obj["items"][0]["budgets"]["256"][runner.AXIS]
    shard.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="arm matrix"):
        runner.main([*args, "--output-dir", str(folder), "--stage", "reduce", "--opf-replay-block-size", "100"])


def _check_smoke_partition_invariance(folder, args, summary):
    split = folder.parent / "split"
    other = _run_smoke(split, args, num_shards=5, block_size=1)

    def scientific_bytes(obj):
        return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()

    def replay_bytes(path, result):
        cfg = result["config"]
        work = runner.plan(cfg)
        blocks = []
        for i in range(cfg["num_shards"]):
            file = path / f"shard_{i:04d}.json"
            parsed, digest = runner.read_shard(file, result["batch"], i, work[i::cfg["num_shards"]],
                                                cfg, result["prepared_archives"])
            assert result["shard_sha256"][file.name] == digest == study.file_sha256(file)
            blocks.extend(parsed.values())
        items = runner.merge_replay_blocks(blocks, cfg)
        for item in items.values():
            for rows in item["budgets"].values():
                for row in rows.values():
                    row.pop("wall_sec_total")
            for row in item["rs"].values():
                row.pop("rs_wall_sec")
        return scientific_bytes([items[key] for key in sorted(items)])

    # Include every scalar estimate, pilot history, policy choice and regret.
    assert replay_bytes(folder, summary) == replay_bytes(split, other)
    for field in ("aligned_results", "weight_identity_diagnostics", "ieee_leakage_diagnostics",
                  "aligned_task_breakdown", "worst_tasks", "confirm_v1_1_scorecard",
                  "confirm_v1_0_original_scorecard"):
        assert scientific_bytes(summary[field]) == scientific_bytes(other[field]), field


def _check_smoke_diagnostics(folder, summary, shard):
    cfg = summary["config"]
    assert all(summary["rehearsal_checks"].values())
    assert summary["endpoints"] == summary["confirm_v1_1_scorecard"]["endpoints"]
    c5 = summary["endpoints"]["C5"]
    assert len(c5["secondary_opf_prob_shift"]) == 6
    for key, shift in c5["empirical_shift"].items():
        domain, _ = key.split("/")
        assert shift["bootstraps"] == 20000
        for name, metric in shift["metrics"].items():
            tasks = metric["task_ratios"]
            assert len(tasks) == cfg["design"][domain]["counts"]["shift"]
            assert all(set(t) == {runner.PRIMARY, runner.STATIC, runner.SYM} for t in tasks.values())
            assert metric["worst_ratio"] == max(t[runner.PRIMARY] for t in tasks.values())
            assert tasks[metric["worst_task"]][runner.PRIMARY] == metric["worst_ratio"]
            if domain == runner.OPF and name in ("p_raw", "p_cv"):
                assert c5["secondary_opf_prob_shift"][key + "/" + name] == metric
                assert {"x", "u95_g", "u975_g_minus_one", "u975_g_minus_static", "u975_g_minus_sym"} <= metric.keys()

    _check_predictor_reports(cfg, c5["transfer_predictor"])
    items = runner.merge_replay_blocks(shard["items"], cfg)
    meta = summary["prepared_archives"]
    for domain in (runner.OPF, runner.KF):
        for B in runner.BUDGETS:
            tasks = summary["aligned_task_breakdown"][domain][str(B)]
            assert set(tasks) == {v["task_id"] for v in meta[domain]["truths"]["aligned"]}
            for metric in runner.METRICS:
                worst = summary["worst_tasks"][domain][str(B)][metric]
                assert worst["worst_ratio"] == max(x[metric + "_mse_ratio"] for x in tasks.values())
                assert tasks[worst["worst_task"]][metric + "_mse_ratio"] == worst["worst_ratio"]
    with np.load(folder / f"{runner.OPF}.npz", allow_pickle=False) as bank:
        for group in ("aligned", "shift"):
            for i, truth in enumerate(meta[runner.OPF]["truths"][group]):
                key = f"{group}_{i}"
                assert key + "_Z" not in bank
                Y, loss = bank[key + "_hit_Y"], bank[key + "_hit_loss"]
                assert Y.dtype == loss.dtype == np.float64
                full = bank[key + "_loss"]
                np.testing.assert_array_equal(loss, full[full > 0])
                assert Y.shape == (len(loss), bank["U"].shape[1])
                for B in runner.BUDGETS:
                    rows = items[runner.OPF, group, i]["budgets"][str(B)]
                    diag = summary["ieee_leakage_diagnostics"][group][str(B)][truth["task_id"]]
                    assert diag["n_hits"] == len(loss) and diag["n_oracle"] == len(full)
                    assert diag["p_oracle"] == len(loss) / len(full)
                    assert diag["eta_99"] == truth["eta_99"]
                    _check_hit_moments(diag, Y, loss, bank["modes"], rows[runner.PRIMARY], B)
                    for m in runner.METRICS:
                        target = truth["cvar_99_true" if m == "cvar_99" else "p_true"]
                        g, mc = [np.mean((np.asarray(rows[a][m]) - target)**2) for a in (runner.PRIMARY, runner.MC)]
                        assert diag["empirical_mse_ratio_vs_mc"][m] == pytest.approx(g / mc)
                        assert diag["empirical_vrf_vs_mc"][m] == pytest.approx(mc / g)
                        if group == "aligned":
                            task = summary["aligned_task_breakdown"][runner.OPF][str(B)][truth["task_id"]]
                            assert task[m + "_vrf"] == pytest.approx(mc / g)
                            assert task["abstention_rate"] == diag["abstention_rate"]
    # Reject malformed pilot vectors or nonfinite weights before reduction.
    rows = shard["items"][0]["budgets"]["128"]
    for arm, field, value in ((runner.PRIMARY, "proposal_weights", [np.nan]), (runner.PRIMARY, "alpha_eff", np.inf),
                              (runner.PRIMARY, "pilot_hp", [-1]), (runner.PRIMARY, "pilot_H", 1.1),
                              (runner.MC, "mean_weight", np.nan)):
        values = rows[arm][field]
        for changed in (values[:-1], [value, *values[1:]]):
            rows[arm][field] = changed
            path = folder / "malformed.json"
            path.write_text(json.dumps(shard))
            with pytest.raises(ValueError, match="pilot|mean_weight"):
                runner.read_shard(path, shard["batch"], 0, runner.plan(cfg), cfg, meta)
        rows[arm][field] = values

    for domain, group, arm in ((runner.OPF, "aligned", runner.OMC),
                               (runner.OPF, "aligned", runner.dev.DEFENSIVE_OMC),
                               (runner.KF, "aligned", runner.OMC),
                               (runner.OPF, "exact_null", runner.MC),
                               (runner.KF, "exact_null", runner.PRIMARY)):
        block = next(x for x in shard["items"] if (x["domain"], x["group"]) == (domain, group))
        weights = block["budgets"]["256"][arm]["mean_weight"]
        old = weights[0]
        weights[0] += .2
        runner._atomic_write_json(path, dict(shard, items=[block]))
        weights[0] = old
        args = (path, shard["batch"], 0, [runner.dev.block_key(block)], cfg, meta)
        if domain == runner.OPF and arm == runner.OMC:
            runner.read_shard(*args)
        else:
            with pytest.raises(ValueError, match="Weight identity"):
                runner.read_shard(*args)


def _check_hit_moments(diag, Y, loss, modes, row, B):
    # Evaluate the signed Gaussian mixture directly in density space.
    centers = np.vstack((modes, -modes))
    r = np.exp((Y**2).sum(axis=1)[:, None] / 2 -
               ((Y[:, None, :] - centers)**2).sum(axis=2) / (2 * 1.15**2)) / 1.15**Y.shape[1]
    ratios, weights = [], []
    for i, pi in enumerate(row["proposal_weights"]):
        assert sum(row["pilot_hp"][i]) + sum(row["pilot_hm"][i]) == row["pilot_H"][i]
        assert (pi == []) == row["abstained"][i]
        alpha = row["alpha_eff"][i]
        ratios.append(r @ pi if pi else np.ones(len(Y)))
        weights.append(1 / (alpha + (1 - alpha) * ratios[-1]))
    W = np.asarray(weights)
    low = np.linalg.norm(Y, axis=1) < 2
    p, eta = diag["p_oracle"], diag["eta_99"]
    hinge = np.maximum(loss - eta, 0)**2
    expected = dict(m=W.mean(), raw_plugin=B / (B - runner.N0[B]) * (W.mean() - p) / (1 - p),
                    low_frac=low.mean(), W_low=W[:, low].mean(), share_low=W[:, low].sum() / W.sum(),
                    frac_W_gt_9=(W > 9).mean(), frac_W_gt_9_low=(W[:, low] > 9).mean(),
                    share_small=W[:, loss <= eta].sum() / W.sum(),
                    hinge_second_moment_ratio=(W * hinge).sum(axis=1).mean() / hinge.sum())
    for key, value in expected.items():
        assert np.isfinite(diag[key]) and diag[key] == pytest.approx(value, abs=1e-12)
    assert diag["eps_grid"] == [.001, .01, .05, .1, .25]
    assert diag["delta_eps"] == [np.mean(np.asarray(ratios) <= e) for e in diag["eps_grid"]]


def _check_predictor_reports(cfg, reports):
    assert set(reports) == {"128", "256", "512", "pooled"}
    for report in reports.values():
        assert report["evaluated"] is True and report["refit"] is False and report["n_undefined"] == 0
        assert report["label_target"] == "cvar_99_vrf_gt_1_replays_1_to_R_minus_1"
        assert report["label_scope_note"] == "CVaR_99 transfer benefit only; does not certify probability safety."
        assert set(report["by_domain"]) == {runner.OPF, runner.KF}
        assert set(report["by_group"]) == {"aligned", "shift", "exact_null"}
        assert set(report["by_domain_and_group"]) == {
            f"{d}/{g}" for d, g in product(report["by_domain"], report["by_group"])}
        assert report["excluding_exact_null"]["n_tasks"] == report["n_tasks"] - report["by_group"]["exact_null"]["n_tasks"]
        for key, sub in report["by_domain_and_group"].items():
            subset = [x for x in report["predictions"] if x["domain"] + "/" + x["group"] == key]
            assert len(subset) == sub["n_tasks"]
            for rule, label in (("ridge", "positive"), ("baseline", "baseline_positive")):
                counts = Counter((x["beats_mc"], x[label]) for x in subset)
                assert [sub[rule][k] for k in ("tp", "fp", "tn", "fn")] == [
                    counts[True, True], counts[False, True], counts[False, False], counts[True, False]]
                assert {"precision", "recall", "balanced_accuracy"} <= sub[rule].keys()
            assert sub["baseline_auc"] == sub["baseline_balanced_accuracy"]
    pooled = reports["pooled"]
    ci = pooled["task_clustered_bootstrap_ci95"]
    clusters = {}
    for x in pooled["predictions"]:
        clusters.setdefault((x["domain"], x["group"], x["task_id"]), []).append(x)
    assert all([x["budget"] for x in v] == list(runner.BUDGETS) for v in clusters.values())
    n = len(clusters)
    assert ci["n_clusters"] == n and pooled["n_tasks"] == 3 * n
    assert ci["n_draws"] == cfg["aligned_bootstraps"]
    groups = [clusters[k] for k in sorted(clusters)]
    rng = np.random.default_rng(runner.seed(cfg, runner.OPF, 9, bootstrap=True))
    samples = rng.integers(n, size=(ci["n_draws"], n))
    for rule, prefix in (("ridge", ""), ("baseline", "baseline_")):
        accuracy, auc = [], []
        for indices in samples:
            rows = [x for i in indices for x in groups[i]]
            accuracy.append(np.mean([x["beats_mc"] == x[prefix + "positive"] for x in rows]))
            pos, neg = [np.array([x[prefix + "score"] for x in rows if x["beats_mc"] == b]) for b in (True, False)]
            if len(pos) and len(neg):
                diff = pos[:, None] - neg
                auc.append(np.mean((diff > 0) + .5 * (diff == 0)))
        assert ci["n_valid_auc"] == len(auc)
        for name, values in (("accuracy", accuracy), ("auc", auc)):
            np.testing.assert_allclose(ci[rule][name], np.quantile(values, [.025, .975]))


def _score_inputs():
    cells, nulls, shifts, stats, draws = {}, {}, {}, {}, {}
    for domain in (runner.OPF, runner.KF):
        stats[domain] = {"256": {
            a: {m: {"primary_vrf_vs_arm": 2.0} for m in runner.METRICS} for a in (runner.AXIS, runner.OMC)}}
        draws[domain] = {a: np.full(20, 0.5) for a in (runner.MC, runner.CE, runner.SYM)}
        for B in runner.BUDGETS:
            key = f"{domain}/{B}"
            cells[key] = dict(z=dict(p_raw=0.0, p_cv=0.0, target_zero_mass=0.0),
                              z_L=2.0, z_U=-2.0, replay_violations=0, weight_identity_passed=True)
            for i in range(3):
                nulls[f"{key}/{i}"] = dict(passed=True)
            metrics = {m: dict(passed=domain == runner.KF or m == "cvar_99") for m in runner.METRICS}
            shifts[key] = dict(metrics=metrics, passed=all(x["passed"] for x in metrics.values()))
    cells["ieee300/128"]["z"]["p_raw"] = 2.70
    stats[runner.OPF]["256"][runner.OMC]["p_cv"]["primary_vrf_vs_arm"] = 1.7
    observations = [dict(task_id=str(i), budget=b, domain=runner.OPF, group="aligned", beats_mc=True,
                         positive=True, baseline_positive=False, score=.7, baseline_score=0)
                    for b in runner.BUDGETS for i in range(45)]
    reports = {str(b): runner._predictor_report([x for x in observations if x["budget"] == b], .5)
               for b in runner.BUDGETS}
    reports["pooled"] = runner._predictor_report(observations, .5)
    return dict(cfg=dict(dry_run_dev=False), cells=cells, stats=stats, draws=draws,
                c4=dict(passed=True), nulls=nulls, shifts=shifts, predictor=reports)


def _serialized_cards(inputs):
    result = runner._scorecards(**inputs)
    result = json.loads(json.dumps(result, allow_nan=False, default=runner.dev.json_value))
    amended, original = result["confirm_v1_1_scorecard"], result["confirm_v1_0_original_scorecard"]
    assert result["protocol_version"] == amended["protocol_version"] == "confirm_v1.1b"
    assert original["protocol_version"] == "confirm_v1.0"
    assert amended["binding"] is True and original["binding"] is False
    assert result["endpoints"] == amended["endpoints"]
    assert result["all_passed"] is (not inputs["cfg"]["dry_run_dev"] and amended["all_passed"])
    for card in (amended, original):
        assert set(card["endpoints"]) == {"C1", "C2", "C3", "C4", "C5"}
        assert card["all_passed"] is all(x["passed"] for x in card["endpoints"].values())
    for name in ("C3", "C4"):
        assert amended["endpoints"][name] == original["endpoints"][name]
    for name in ("exact_null", "transfer_predictor", "empirical_shift"):
        assert amended["endpoints"]["C5"][name] == original["endpoints"]["C5"][name]
    return amended, original


def test_dual_cards_publish_unamended_failures_even_when_binding_passes():
    inputs = _score_inputs()
    amended, original = _serialized_cards(inputs)
    assert amended["all_passed"] and not original["all_passed"]
    assert [k for k, v in original["endpoints"].items() if not v["passed"]] == ["C1", "C2", "C5"]
    c1, c2, c5 = (amended["endpoints"][k] for k in ("C1", "C2", "C5"))
    holm = c1["holm"]
    assert holm["n_tests"] == len(holm["tests"]) == 18 and holm["n_rejected"] == 0
    assert holm["min_raw_p"] == pytest.approx(2 * norm.sf(2.7))
    assert holm["min_holm_p"] == pytest.approx(18 * 2 * norm.sf(2.7))
    assert c2["opf_vs_omc"] == dict(p_cv=1.7, cvar_99=2.0)
    assert not c2["secondary_opf_p_cv_vs_omc_ge_2"] and len(c2["lcl95"]) == 5
    assert len(c5["binding_shift_cells"]) == 12
    assert set(c5["secondary_opf_prob_shift"]) == {
        f"ieee300/{B}/{m}" for B in runner.BUDGETS for m in ("p_raw", "p_cv")}
    assert not any(x["passed"] for x in c5["secondary_opf_prob_shift"].values())
    inputs["cfg"]["dry_run_dev"] = True
    assert _serialized_cards(inputs)[0]["all_passed"]
    inputs["cells"]["ieee300/128"]["z"]["p_raw"] = 2.58
    inputs["stats"][runner.OPF]["256"][runner.OMC]["p_cv"]["primary_vrf_vs_arm"] = 2.0
    for shift in inputs["shifts"].values():
        shift["passed"] = True
        for metric in shift["metrics"].values():
            metric["passed"] = True
    assert all(card["all_passed"] for card in _serialized_cards(inputs))


@pytest.mark.parametrize("endpoint,change", [
    ("C1", lambda x: x["cells"]["ieee300/128"]["z"].update(p_raw=3.2)),
    ("C1", lambda x: x["cells"]["ieee300/128"]["z"].update(p_cv=None)),
    ("C1", lambda x: x["cells"]["ieee300/128"]["z"].update(p_cv=np.inf)),
    ("C1", lambda x: x["cells"]["ieee300/128"]["z"].pop("target_zero_mass")),
    ("C1", lambda x: x["cells"]["ieee300/256"].update(z_L=None)),
    ("C1", lambda x: x["cells"]["ieee300/256"].pop("z_U")),
    ("C1", lambda x: x["cells"]["ieee300/256"].update(z_U=-2.01)),
    ("C1", lambda x: x["cells"]["ieee300/256"].update(replay_violations=1)),
    ("C1", lambda x: x["cells"]["ieee300/256"].pop("replay_violations")),
    ("C1", lambda x: x["cells"]["ieee300/256"].update(replay_violations=False)),
    ("C1", lambda x: x["cells"]["ieee300/256"].pop("weight_identity_passed")),
    ("C1", lambda x: x["cells"]["ieee300/256"].update(weight_identity_passed=1)),
    ("C1", lambda x: x["cells"]["ieee300/512"].update(weight_identity_passed=False)),
    ("C2", lambda x: x["draws"][runner.OPF][runner.CE].fill(1 / 0.95)),
    ("C2", lambda x: x["draws"][runner.KF][runner.MC].fill(1.0)),
    ("C2", lambda x: x["draws"][runner.OPF][runner.SYM].fill(1.5)),
    ("C2", lambda x: x["stats"][runner.OPF]["256"][runner.OMC]["cvar_99"].update(primary_vrf_vs_arm=1.99)),
    ("C3", lambda x: x["stats"][runner.KF]["256"][runner.AXIS]["p_raw"].update(primary_vrf_vs_arm=1.99)),
    ("C4", lambda x: x["c4"].update(passed=False)),
    ("C5", lambda x: x["nulls"]["ieee300/128/2"].update(passed=False)),
    ("C5", lambda x: x["shifts"]["kf49_2018_2025/512"]["metrics"]["p_cv"].update(passed=False)),
    ("C5", lambda x: x["shifts"]["ieee300/256"]["metrics"]["cvar_99"].update(passed=False)),
    ("C5", lambda x: x["predictor"]["128"].update(n_undefined=1)),
    ("C5", lambda x: x["predictor"]["256"].update(refit=True)),
    ("C5", lambda x: x["predictor"]["512"].pop("baseline")),
    ("C5", lambda x: x["predictor"]["512"]["predictions"].pop()),
    ("C5", lambda x: x["predictor"]["pooled"]["predictions"].pop()),
    ("C5", lambda x: x["predictor"].pop("256")),
])
def test_binding_failure_is_serialized(endpoint, change):
    inputs = _score_inputs()
    change(inputs)
    amended, original = _serialized_cards(inputs)
    assert not amended["all_passed"] and not original["all_passed"]
    assert {k for k, v in amended["endpoints"].items() if not v["passed"]} == {endpoint}


def test_null_control_ids_and_predictor_design_counts_are_exact():
    inputs = _score_inputs()
    inputs["meta"] = {d: {"truths": {"exact_null": [dict(task_id=str(i)) for i in range(3)]}}
                      for d in (runner.OPF, runner.KF)}
    assert _serialized_cards(inputs)[0]["all_passed"]
    for b in runner.BUDGETS:
        inputs["nulls"][f"ieee300/{b}/unknown"] = inputs["nulls"].pop(f"ieee300/{b}/0")
    assert not _serialized_cards(inputs)[0]["endpoints"]["C5"]["passed"]
    reports = inputs["predictor"]
    for key, report in reports.items():
        n = 6 if key == "pooled" else 2
        reports[key] = runner._predictor_report(report["predictions"][:n], .5)
    assert not runner._predictors_complete(reports)


@pytest.mark.parametrize("adjusted, rejected", [(.05, True), (.05 + 1e-9, False)])
def test_holm_inclusive_boundary(monkeypatch, adjusted, rejected):
    # Supply exact tail probabilities so inverse-normal roundoff cannot move the boundary.
    monkeypatch.setattr(runner.norm, "sf", lambda z: adjusted / 36)
    report = runner._holm(_score_inputs()["cells"])
    assert report["passed"] is not rejected
    for test in report["tests"].values():
        assert test["p_holm"] == adjusted and test["rejected"] is rejected


def test_holm_step_down_cumulative_max_and_invalid_family():
    cells = _score_inputs()["cells"]
    z = cells["ieee300/128"]["z"]
    z.update(p_raw=norm.isf(0.002 / 2), p_cv=-norm.isf(0.001 / 2),
             target_zero_mass=norm.isf(0.00101 / 2))
    report = runner._holm(cells)
    assert not report["passed"] and report["n_rejected"] == 3
    for name, expected in (("p_raw", 0.032), ("p_cv", 0.018), ("target_zero_mass", 0.018)):
        assert report["tests"]["ieee300/128/" + name]["p_holm"] == pytest.approx(expected)
    for invalid in (float("nan"), float("inf"), None):
        z["p_raw"] = invalid
        assert not runner._holm(cells)["passed"]
    z["p_raw"] = 0.0
    cells.pop("ieee300/256")
    assert not runner._holm(cells)["passed"]


def test_weight_identity_checks_every_replay_and_only_zero_thresholds():
    truth = dict(gamma=0, p_true=0.25, p_se=0, cvar_99_true=2, cvar_se=0, lower=[1.] * 8, upper=[3.] * 8)
    row = dict(p_raw=[.25, .25], p_cv=[.25, .25], target_frac_zero_is=[.5, 1.25],
               mean_weight=[.75, 1.5], cvar_99=[2., 2.], cvar_upper=[2., 2.])
    rows = [{runner.PRIMARY: row}]
    result = runner.integrity(rows, [truth])
    assert result["weight_identity_passed"] and result["max_abs_err"] == 0
    assert result["mean_weight_mean"] == 1.125 and result["mean_weight_drift"] == .125
    assert result["mean_weight_z"] == pytest.approx(1/3)
    row["mean_weight"] = [.75 + 1e-8, 1.5 - 1e-8]
    result = runner.integrity(rows, [truth])
    assert not result["weight_identity_passed"] and result["max_abs_err"] == pytest.approx(1e-8)
    assert runner.integrity(rows, [dict(truth, gamma=1)])["weight_identity_passed"]


@pytest.mark.parametrize("rank", [0, 1])
def test_replay_observes_the_frozen_stream_without_extra_simulation(rank):
    calls = []

    def evaluate(Z):
        calls.append(len(Z))
        return np.maximum(Z[:, 0], 0)

    task = SimpleNamespace(task_id="counted", d=2, gamma=0, evaluate=evaluate)
    model = dict(U=np.eye(2, rank), modes=np.ones((rank, rank)), weights=np.ones(rank),
                 tail=None, k_axis=1)
    spec = runner.arm_matrix(runner.OPF, model, 128)[runner.PRIMARY]
    ref, row = {}, {}
    stream = runner.seed(dict(seeds=runner.REHEARSAL_SEEDS), runner.OPF, 3, 0, 0, 128, 0)
    args = (task, runner.PRIMARY, spec, 128, stream)
    Z, W, ledger = runner.dev.replay(*args, ref)
    calls.clear()
    observed = runner._replay_confirmation(*args, row, runner.OPF, "shift")
    assert calls == [16, 112] and observed[2] == ledger
    np.testing.assert_array_equal(observed[0], Z)
    np.testing.assert_array_equal(observed[1], W)
    assert row["mean_weight"] == [float(W.mean())]
    for field in runner.dev.REPLAY_FIELDS:
        assert ref[field] == row[field]
    runner._check_pilots(row, 1, 128, dict(n_modes=rank, archive_mode_weights=model["weights"].tolist()))
    assert row["abstained"] == [not rank]
    assert len(row["proposal_weights"][0]) == 2 * rank


def test_pilot_reconstruction_rejects_impossible_exposures_and_forged_features():
    model = dict(n_modes=1, archive_mode_weights=[1.])
    pi = runner.gates.pilot_arm_weights([8], [0], [8], [8], [1.], "G_C_sqrt").tolist()
    row = dict(pilot_hp=[[8]], pilot_hm=[[0]], pilot_H=[8], abstained=[False], alpha_eff=[.1],
               proposal_weights=[pi], pilot_hit_rate=[.5], max_sign_margin=[1.])
    runner._check_pilots(row, 1, 128, model)
    for change in (dict(pilot_hp=[[16]], pilot_H=[16], pilot_hit_rate=[1.]),
                   dict(pilot_hm=[[9]], pilot_hp=[[0]], pilot_H=[9], pilot_hit_rate=[9 / 16]),
                   dict(proposal_weights=[pi[::-1]]), dict(pilot_hit_rate=[.49]),
                   dict(max_sign_margin=[.9]), dict(alpha_eff=[.11]), dict(abstained=[True])):
        with pytest.raises(ValueError, match="pilot"):
            runner._check_pilots(dict(row, **change), 1, 128, model)


@pytest.mark.parametrize("n_hits,rank", [(0, 1), (2, 0), (4, 1)])
def test_leakage_degenerate_banks_are_json_safe(n_hits, rank):
    bank = dict(U=np.eye(2, rank), modes=np.ones((rank, rank)), weights=np.ones(rank),
                x_hit_Y=np.full((n_hits, rank), 3.), x_hit_loss=np.ones(n_hits),
                x_loss=np.r_[np.ones(n_hits), np.zeros(4 - n_hits)])
    row = dict(abstained=[True], proposal_weights=[[]], alpha_eff=[1.])
    task = dict(abstention_rate=1., **{m + suffix: None for m in runner.METRICS for suffix in ("_mse_ratio", "_vrf")})
    truth = dict(p_true=n_hits / 4, eta_99=1.)
    diag = runner._hit_leakage(bank, "x", truth, row, 128, task)
    json.dumps(diag, allow_nan=False)
    assert diag["hinge_second_moment_ratio"] is None
    assert diag["m"] == (1. if n_hits else None)
    assert diag["delta_eps"] == ([0.] * 5 if n_hits else [None] * 5)
    assert diag["raw_plugin"] == (128/112 if n_hits == 2 else None)
    assert diag["W_low"] == (None if rank else 1.)


def test_decision_margin_uses_structural_omc_for_the_48_task_panel():
    cfg = dict(seeds=runner.REHEARSAL_SEEDS, aligned_bootstraps=8, design={})
    items, banks = {}, {}
    for domain in (runner.OPF, runner.KF):
        grid = domain == runner.OPF
        counts = {"aligned" if grid else "rs": 12 if grid else 48, "near_tie": 2}
        cfg["design"][domain] = dict(counts=counts)
        banks[domain] = {}
        for group, n in counts.items():
            for i in range(n):
                regrets = {runner.PRIMARY: .8 if grid else 1.16, runner.OMC: 1., runner.MC: 2., runner.PAIR: .5}
                rs = {a: dict(regret=[v], tie_aware_regret=[v], pcs_exact=[0], pcs_tol=[0], selected=[j])
                      for j, (a, v) in enumerate(regrets.items())}
                items[domain, group, i] = dict(rs=rs)
                banks[domain][f"{group}_{i}_costs"] = np.tile([*regrets.values(), 0., 0.], (8, 1))
    decision = runner.decisions(cfg, items, banks)
    assert not decision["passed"] and decision["kf49_tost"]["upper_plus"] == pytest.approx(.01)
    assert decision["kf49_tost"]["upper_minus"] == pytest.approx(-.31)
    np.testing.assert_allclose(decision["policy_bank_sensitivity_ci95"][runner.KF]["1D-0.15M"], [.01, .01])
    assert decision["omc_kf49_pair_intersection"]["mean_regret"] == .5
    for i in range(48):
        items[runner.KF, "rs", i]["rs"][runner.PRIMARY]["regret"] = [1.14]
    assert runner.decisions(cfg, items, banks)["passed"]


def test_qualifying_rehearsal_checks_strata_without_claiming_a_live_cp_bound():
    truth = dict(orthogonality_frob=0., p_true=.01)
    row = dict(_rehearsal_null(runner.OPF, .01, 128, 16), abstained=[True] * 16)
    strat = row["stratified"]
    cfg = dict(smoke=False, stratified_replays=250)
    result = runner.null_result(row, truth, 128, cfg, 1)
    assert result["rehearsal_controls_passed"] and not result["passed"]
    strat["within_analytical_bounds"] = False
    assert not runner.null_result(row, truth, 128, cfg, 1)["rehearsal_controls_passed"]
    strat["within_analytical_bounds"] = True
    strat["ratios"]["p_cv"] = 1.21
    assert not runner.null_result(row, truth, 128, cfg, 1)["rehearsal_controls_passed"]


def test_clustered_ci_excludes_undefined_labels_and_single_class_draws():
    cfg = dict(seeds=runner.REHEARSAL_SEEDS, aligned_bootstraps=128)
    reports = {str(b): runner.transfer_predictor(None, {}, {}, b) for b in runner.BUDGETS}
    assert not runner.pooled_transfer_predictor(cfg, reports)["evaluated"]
    assert not runner._predictors_complete(reports)
    for labels in ((None, None), (True, None), (False, True)):
        obs = [dict(task_id=str(i), domain=runner.OPF, group="shift", budget=b, beats_mc=y,
                    score=.5, positive=True, baseline_score=0, baseline_positive=False)
               for b in runner.BUDGETS for i, y in enumerate(labels)]
        report = runner._predictor_report(obs, .5)
        ci = runner._task_clustered_ci95(cfg, obs)
        assert report["n_undefined"] == 3 * labels.count(None)
        if None in labels:
            assert report["auc"] is None and ci["n_valid_auc"] == 0 and ci["baseline"]["auc"] is None
        else:
            assert report["auc"] == report["baseline_auc"] == .5 and ci["ridge"]["auc"] == [.5, .5]
            assert 0 < ci["n_valid_auc"] < ci["n_draws"]


@pytest.mark.parametrize("domain", [runner.OPF, "ieee57_dryrun"])
def test_paired_day_bootstrap_and_partial_overlap_errors(domain):
    cfg = dict(seeds=runner.REHEARSAL_SEEDS, aligned_bootstraps=128)
    reports = {}
    for B in runner.BUDGETS:
        def observation(d, group, task_id, label, ridge, baseline):
            return dict(domain=d, group=group, task_id=task_id, budget=B, beats_mc=label,
                        vrf=None if label is None else (2. if label else .5),
                        positive=ridge, score=.7 if ridge else .2,
                        baseline_positive=baseline, baseline_score=int(baseline), H=5 if baseline else 0)

        reports[str(B)] = runner._predictor_report([
            observation(domain, "aligned", f"{domain}-target-9", True, True, False),
            observation(domain, "shift", f"{domain}-n2-9", B == 256, B == 128, B != 128),
            observation(domain, "shift", f"{domain}-n2-10", None if B == 128 else False, False, False),
            observation(domain, "exact_null", f"{domain}-null-9", False, False, True),
            observation(runner.KF, "shift", "kf-9", True, False, True),
        ], .5)
    pooled = runner.pooled_transfer_predictor(cfg, reports)
    assert "rank zero" in pooled["pilot_hit_rate_note"]
    assert pooled["task_clustered_bootstrap_ci95"]["n_clusters"] == 5
    ci = pooled["paired_day_clustered_bootstrap_ci95"]
    assert ci["n_clusters"] == 4
    # Sample whole days directly, including unpaired tasks with only three observations.
    clusters = [[r["predictions"][i] for r in reports.values() for i in indices]
                for indices in ((0, 1), (2,), (3,), (4,))]
    rng = np.random.default_rng(runner.seed(cfg, runner.OPF, 9, bootstrap=True))
    samples = [runner._accuracy([x for i in draw for x in clusters[i]])
               for draw in rng.integers(4, size=(cfg["aligned_bootstraps"], 4))]
    for rule, metric in product(("ridge", "baseline"), ("accuracy", "auc")):
        values = [s[rule][metric] for s in samples if s[rule][metric] is not None]
        assert ci["n_valid_" + metric] == len(values)
        np.testing.assert_allclose(ci[rule][metric], np.quantile(values, [.025, .975]))
    errors = pooled["partial_overlap_errors"]
    assert [(e["budget"], e["ridge_error"], e["baseline_error"]) for e in errors] == [
        (128, "false_positive", None), (256, "false_negative", None), (512, None, "false_positive")]
    for error in errors:
        row = reports[str(error["budget"])]["predictions"][1]
        for key in ("task_id", "budget", "vrf", "score", "H", "baseline_positive"):
            assert error[key] == row[key]
        assert error["ridge_positive"] == row["positive"]


def test_predictor_completeness_requires_full_design_and_observations():
    def reports(n):
        observations = [dict(task_id=f"task-{i}", domain=runner.KF, group="aligned", budget=B,
                             score=.7, positive=True, baseline_score=0, baseline_positive=False,
                             beats_mc=bool(i % 2)) for B in runner.BUDGETS for i in range(n)]
        result = {str(B): runner._predictor_report([x for x in observations if x["budget"] == B], .5)
                  for B in runner.BUDGETS}
        result["pooled"] = runner._predictor_report(observations, .5)
        return result

    assert not runner._predictors_complete(reports(2))
    assert runner._predictors_complete(reports(45))
    cfg = dict(design={d: dict(counts=dict(aligned=2, shift=2, exact_null=3, rs=8))
                       for d in (runner.OPF, runner.KF)})
    assert not runner._predictors_complete(reports(45), cfg)
    small = reports(14)
    assert runner._predictors_complete(small, cfg)
    small["pooled"]["predictions"].pop()
    assert not runner._predictors_complete(small, cfg)


def _phase_shift_case():
    """Four buses, with cheap generation at bus 10 and a shifted 10–30 line."""
    bus = np.zeros((4, 10))
    bus[:, 0], bus[:, 1], bus[:, 2], bus[:, 9] = [10, 20, 30, 40], [3, 2, 1, 1], [0, 0, 85, 65], 230
    gen = np.zeros((2, 10))
    gen[:, 0], gen[:, 7], gen[:, 8] = [10, 20], 1, 160
    cost = np.array([[2, 0, 0, 2, 10, 0], [2, 0, 0, 2, 20, 0]], dtype=float)
    branch = np.zeros((6, 11))
    branch[:, :2] = [(10, 30), (10, 20), (30, 40), (10, 40), (20, 30), (20, 40)]
    branch[:, 3] = [.20, .22, .30, .27, .25, .21]
    branch[:, 5] = [95, 200, 210, 120, 120, 120]
    branch[0, 8:10] = [1.1, -11.4]
    branch[:, 10] = 1
    return bus, gen, branch, cost


def _incidence(grid):
    return ((grid.branch[:, 0, None] == grid.bus[:, 0]).astype(float)
            - (grid.branch[:, 1, None] == grid.bus[:, 0]))


def _angle_flows(grid, injections):
    """Solve directly in radians at fixed reference angle theta[0] = 0, with MW injections."""
    C = _incidence(grid)
    tap = grid.branch[:, 8].copy()
    tap[tap == 0] = 1
    mw_per_rad = grid.base_mva / grid.branch[:, 3] / tap
    phi = grid.branch[:, 9] * np.pi / 180
    Bbus = C.T @ np.diag(mw_per_rad) @ C
    rhs = injections + C.T @ (mw_per_rad * phi)
    theta = np.zeros_like(rhs)
    theta[..., 1:] = np.linalg.solve(Bbus[1:, 1:], rhs[..., 1:].T).T
    return mw_per_rad * (theta @ C.T - phi)


def test_matpower_base_and_shift_validation():
    assert domains._base_mva("mpc.baseMVA = +1.25e2 ;") == 125
    for source in ("", "mpc.baseMVA = 0;", "mpc.baseMVA = -10;", "mpc.baseMVA = 1e999;"):
        with pytest.raises(ValueError):
            domains._base_mva(source)
    bus, gen, branch, cost = _phase_shift_case()
    _, lines, _ = domains._active_power_tables(bus, gen, branch, cost)
    np.testing.assert_array_equal(lines, branch)
    for base in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            domains._confirmation_grid(bus, gen, branch, cost, "synthetic", base_mva=base)
    for column, value in ((3, 0), (3, np.inf), (5, 0), (5, -1), (9, np.inf), (9, np.nan)):
        invalid = branch.copy()
        invalid[0, column] = value
        with pytest.raises(ValueError):
            domains._confirmation_grid(bus, gen, invalid, cost, "synthetic")
        if column == 9:
            with pytest.raises(ValueError):
                domains._active_power_tables(bus, gen, invalid, cost)


def test_phase_shifter_on_tree_has_no_circulating_flow():
    bus, gen, branch, cost = _phase_shift_case()
    tree = domains._confirmation_grid(bus, gen, branch[:3], cost, "tree")
    assert np.max(np.abs(tree.f_shift)) < 1e-12


def test_shifted_cycle_matches_direct_angles_and_kirchhoff():
    grid = domains._confirmation_grid(*_phase_shift_case(), "cycle", base_mva=100.)
    assert np.max(np.abs(grid.f_shift)) > 1
    assert np.max(np.abs(_incidence(grid).T @ grid.f_shift)) < 1e-12
    rng = np.random.default_rng(415)
    Pd = rng.uniform(20, 80, (64, 2))
    pg = Pd.sum(axis=1, keepdims=True) * rng.dirichlet([1, 1], size=len(Pd))
    injections = np.c_[pg, -Pd]
    flows = injections @ grid.PTDF.T + grid.f_shift
    assert np.max(np.abs(flows - _angle_flows(grid, injections))) < 1e-11


def test_shifted_maintenance_rebuilds_circulation_at_original_base():
    grid = domains._confirmation_grid(*_phase_shift_case(), "cycle", base_mva=125.)
    outage = domains.topology_agnostic_maintenance(grid)
    assert outage.base_mva == 125
    np.testing.assert_array_equal(outage.branch, np.delete(grid.branch, [1, 2], axis=0))
    assert not np.allclose(outage.f_shift, np.delete(grid.f_shift, [1, 2]))
    expected = _angle_flows(outage, np.zeros(4))
    assert np.max(np.abs(expected)) > 1
    assert np.max(np.abs(outage.f_shift - expected)) < 1e-11


def test_shifted_grid_prepare_and_restore(tmp_path, monkeypatch):
    grid = domains._confirmation_grid(*_phase_shift_case(), "cycle", base_mva=125.)
    cfg = {"design": {runner.OPF: {"n_oracle": 0}}}
    path = tmp_path / "grid.npz"
    grids = []

    # Isolate the real archive I/O from the fit and oracle simulations.
    def panels(cfg, domain, data, basis=None):
        grids.append(data)
        return [SimpleNamespace(domain="cycle")], {}

    def fit(cfg, domain, tasks):
        return {}, dict(U=np.eye(2), modes=np.eye(2), weights=np.ones(2), tail=[], k_axis=1)

    monkeypatch.setattr(runner, "make_panels", panels)
    monkeypatch.setattr(runner, "fit_archive", fit)
    meta = runner.prepare_domain(cfg, runner.OPF, grid, path)
    assert meta["base_mva"] == 125.
    assert meta["f_shift_max_abs_mw"] == np.abs(grid.f_shift).max() > 0
    with np.load(path, allow_pickle=False) as bank:
        runner.restore(cfg, runner.OPF, meta, bank)
        restored = grids[-1]
        assert isinstance(restored, domains.ShiftedGrid) and restored.base_mva == grid.base_mva
        np.testing.assert_array_equal(restored.f_shift, grid.f_shift)
        # Older bank metadata omits the base and uses 100 MVA.
        del meta["base_mva"], meta["f_shift_max_abs_mw"]
        runner.restore(cfg, runner.OPF, meta, bank)
        assert grids[-1].base_mva == 100.
        np.testing.assert_allclose(grids[-1].f_shift, grid.f_shift * (100 / 125), rtol=0, atol=1e-12)


def test_shifted_dispatch_corrective_overload_and_omc_coverage():
    grid = domains._confirmation_grid(*_phase_shift_case(), "cycle")
    Pd = grid.bus[:, 2]
    task = domains.GeneralOPFTask("shifted", grid, Pd, domains._linear_costs(grid.gencost))
    # Increasing output of the cheaper generator increases the 10–30 flow.
    # Its 92% limit therefore determines the optimum when all other lines are slack.
    slope = _angle_flows(grid, np.array([1., -1., 0., 0.])) - _angle_flows(grid, np.zeros(4))
    assert slope[0] > 0 and np.all(task.pg0 > 0)
    assert task.pg0.sum() == pytest.approx(Pd.sum())
    day = _angle_flows(grid, np.r_[task.pg0, -Pd[2:]])
    np.testing.assert_allclose(task.flow0, day, rtol=0, atol=1e-11)
    assert day[0] == pytest.approx(.92 * grid.rateA[0])
    assert np.all(np.abs(day[1:]) < .92 * grid.rateA[1:])

    Z = np.random.default_rng(113).standard_normal((2000, task.d))
    loss = task.evaluate_policies(Z)
    base = task.policies[0]
    demand = Pd[2:] + Z @ task._shock.T
    total = demand.sum(axis=1)
    feasible = (total >= base.lower.sum()) & (total <= base.upper.sum())
    # The least feasible output at bus 10 minimizes flow on the only line
    # that can overload at this dispatch. This solves the min-max LP directly.
    pg1 = np.maximum(base.lower[0], total[feasible] - base.upper[1])
    flows = _angle_flows(grid, np.c_[pg1, total[feasible] - pg1, -demand[feasible]])
    assert np.all(flows[:, 0] > 0) and np.all(np.abs(flows[:, 1:]) < grid.rateA[1:])
    t = np.maximum(0., flows[:, 0] / grid.rateA[0] - 1)
    assert np.any(t > task.sev_thresh) and np.any(~feasible)
    expected = np.where(t > task.sev_thresh, 100 + 1000 * t, 0)
    np.testing.assert_allclose(loss[feasible, 0], expected, rtol=0, atol=1e-9)
    normals, bounds = task.omc_halfspaces()
    covered = (Z @ normals.T > bounds).any(axis=1)
    assert (~covered).any()
    assert not np.any(loss[~covered] > [policy.cost for policy in task.policies])


def test_zero_shift_case57_bitwise_matches_frozen_opf(monkeypatch):
    original = opf.load_pglib_case(CASE57)
    grid = domains._confirmation_grid(original.bus, original.gen, original.branch,
                                      original.gencost, original.source_sha256)
    dev = domains.load_pglib_confirmation_case(CASE57)
    for candidate in (grid, dev):
        assert isinstance(candidate, domains.ShiftedGrid) and candidate.base_mva == 100.
        assert candidate.f_shift.tobytes() == np.zeros(len(original.branch)).tobytes()
        for field in ("PTDF", "Corr_heat", "L_heat"):
            assert getattr(candidate, field).tobytes() == getattr(original, field).tobytes()
    Pd, cost = original.bus[:, 2], domains._linear_costs(original.gencost)
    reference = opf.IEEE118Task("reference", original, Pd, cost)
    reference.d = len(original.active)  # The frozen task class defaults to IEEE-118's dimension.
    task = domains.GeneralOPFTask("case57", grid, Pd, cost)
    for field in ("pg0", "flow0", "flow_slope"):
        assert getattr(task, field).tobytes() == getattr(reference, field).tobytes()
    Z = np.random.default_rng(941).standard_normal((128, task.d))
    assert task.evaluate(Z).tobytes() == reference.evaluate(Z).tobytes()
    # Stress all six policies on the same balanced and out-of-ramp rows.
    def unexpected_fallback(*args):
        pytest.fail("Successful case57 dispatches must retain the unscaled objective")

    monkeypatch.setattr(domains, "_solve_peak_overload_fallback", unexpected_fallback)
    delta = (3.0 * Z) @ task._shock.T
    flows = task._load + delta @ grid.PTDF[:, grid.active].T
    totals = Pd.sum() + delta.sum(axis=1)
    for policy in task.policies:
        actual = task._blackout(policy, flows, totals)
        balanced = (policy.lower.sum() <= totals) & (totals <= policy.upper.sum())
        assert (~balanced).any() and (actual[balanced] > 0).any() and (actual == 0).any()
        assert actual.tobytes() == reference._blackout(policy, flows, totals).tobytes()
    for actual, expected in zip(task.omc_halfspaces(), reference.omc_halfspaces(), strict=True):
        assert actual.shape == expected.shape and actual.tobytes() == expected.tobytes()
