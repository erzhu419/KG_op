"""Exercise the packaged audit and its numerical checks independently of file hashes."""

import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
from zipfile import ZipFile

import pytest

import verify_controlled_truth_resolved as audit


DATA = audit.DEFAULT_DIR
if not DATA.is_dir():
    DATA = audit.HERE.parents[1] / "review_revision/controlled_truth_resolved"


@pytest.fixture
def diagnostics():
    return json.loads((DATA / "diagnostics_resolved.json").read_bytes())


def test_packaged_audit():
    report = audit.verify(DATA)
    assert report["status"] == "PASS"
    assert report["holm"]["count"] == 12
    assert report["holm"]["max_abs_error"] == 0.0
    assert report["arms"] == dict(count=13, streams=1492, new_certified=727, new_abstained=57)
    assert report["intervals"] == 194
    for arm in ("warm", "cold"):
        assert report["facsize"][arm]["abs_error"] <= 1e-15
        assert report["facsize"][arm]["max_arm_mean_error"] <= 1e-15
        assert report["facsize"][arm]["max_task_error"] == 0.0
    rec = report["reconciliation"]
    assert rec["rows"] == 8
    assert rec["distinct_streams"] == 7
    assert rec["comparable_fields"] == rec["exact_fields"] == 31
    assert rec["material_discrepancies"] == 0
    assert rec["not_comparable_objective_count"] == 1
    assert rec["gate_passed"] is True
    charges = report["new_charges"]
    assert charges["online"] == 300_928
    assert charges["physical"] == 3_630_000
    assert charges["logical"] == 3_894_000
    assert charges["new_source_calls"] == 0
    assert (charges["reused_models"], charges["new_fits"]) == (9, 7)


@pytest.mark.parametrize("field,value", [("status", "incomplete"), ("truth_seal", "0" * 64)])
def test_unsealed_or_incomplete(diagnostics, field, value):
    diagnostics[field] = value
    with pytest.raises(ValueError):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


@pytest.mark.parametrize("section,family", [
    ("structure", "contrasts"), ("facsize", "contrasts"), ("facsize", "csv_sensitivity"),
])
@pytest.mark.parametrize("index", range(4))
def test_holm_must_match_exactly(diagnostics, section, family, index):
    row = diagnostics[section][family][index]
    row["p_holm_4"] = math.nextafter(row["p_holm_4"], 0.0)
    with pytest.raises(ValueError, match="Holm"):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


@pytest.mark.parametrize("arm", ["warm", "cold"])
@pytest.mark.parametrize("field", ["s0_minus_c", "max_task_error"])
def test_decomposition(diagnostics, arm, field):
    diagnostics["facsize"]["decomposition"][arm][field] += 1e-12
    with pytest.raises(ValueError, match="decomposition"):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


def test_decomposition_checks_arm_means(diagnostics):
    diagnostics["domains"]["FACSIZE-Ext"]["SingleSharedFallback-Trace"]["mean_native_cost"] += 1e-8
    with pytest.raises(ValueError, match="decomposition"):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


def test_material_discrepancy(diagnostics):
    rec = diagnostics["quarantined_reconciliation"]
    rec["material_discrepancies"] = 1
    with pytest.raises(ValueError, match="reconciliation"):
        audit.verify_data(diagnostics, rec)


def test_reconciliation_checks_values_even_when_flags_pass(diagnostics):
    rec = diagnostics["quarantined_reconciliation"]
    rec["records"][0]["fresh"]["mc_violation_count"] += 1
    with pytest.raises(ValueError, match="reconciliation"):
        audit.verify_data(diagnostics, rec)


def test_embedded_reconciliation_must_match(diagnostics):
    rec = diagnostics["quarantined_reconciliation"]
    with pytest.raises(ValueError, match="reconciliation"):
        audit.verify_data(diagnostics, dict(rec, difference="changed"))


@pytest.mark.parametrize("total", ["physical", "logical"])
def test_origin_totals(diagnostics, total):
    origins = diagnostics["new_charges"]["audit_origins"]
    origins["historical"]["operating"] += 1
    if total == "physical":  # Preserve the logical total while moving one charge.
        origins["new"]["operating"] -= 1
    with pytest.raises(ValueError, match="origin"):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


FILES = ("diagnostics_resolved.json", "quarantined_reconciliation.json")


@pytest.mark.parametrize("changed", FILES)
def test_digest_even_for_equivalent_json(tmp_path, changed):
    for name in FILES:
        data = (DATA / name).read_bytes()
        (tmp_path / name).write_bytes(data + b"\n" if name == changed else data)
    with pytest.raises(ValueError, match="SHA-256"):
        audit.verify(tmp_path)


@pytest.mark.parametrize("section,family", [
    ("structure", "contrasts"), ("facsize", "contrasts"), ("facsize", "csv_sensitivity"),
])
def test_reversed_mean_with_unchanged_ci(diagnostics, section, family):
    row = diagnostics[section][family][0]
    row["mean"] *= -1
    with pytest.raises(ValueError, match="Paired CI"):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


@pytest.mark.parametrize("field,value,message", [
    ("tasks", 85, "tasks"), ("se", 0, "estimate"),
    ("right_wins_losses_ties", [28, 55, 4], "W/L/T"),
    ("right_wins_losses_ties", [28, 59, -1], "W/L/T"),
    ("right_wins_losses_ties", [28.0, 55, 3], "W/L/T"),
    ("p_two_sided", 0.2, "p-value"), ("favored", "Unary36", "favored"),
])
def test_paired_statistics(diagnostics, field, value, message):
    diagnostics["structure"]["contrasts"][0][field] = value
    with pytest.raises(ValueError, match=message):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


@pytest.mark.parametrize("field,value,message", [
    ("tasks", 24, "tasks"), ("ci95", [-0.01, 0.01], "Paired CI"),
    ("right_wins_losses_ties", [3, 10, 1], "Pooled W/L/T"),
    ("pooled_contribution", 0.0, "contribution"),
])
def test_structural_domains(diagnostics, field, value, message):
    parts = diagnostics["structure"]["contrasts"][0]["descriptive_native"]
    parts["OPSD_EuroGrid"][field] = value
    with pytest.raises(ValueError, match=message):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


@pytest.mark.parametrize("field,value", [("fallback", 2881), ("fallback", 610),
                                         ("small_score", 610), ("total", 2879)])
def test_fallback_steps(diagnostics, field, value):
    diagnostics["arms"]["SingleSharedFallback-Trace"]["steps"][field] = value
    with pytest.raises(ValueError, match="fallback steps"):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


def test_certified_exceeds_streams(diagnostics):
    diagnostics["arms"]["Unary36"]["certified"] = 173
    with pytest.raises(ValueError, match="certification"):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


@pytest.mark.parametrize("domain,group", [
    ("FACSIZE-Ext", "operating"), ("OPSD_EuroGrid", "verification_law"),
    ("OPSD_EuroGrid", "deployed"), ("Traffic_Ingolstadt", "deployed"),
    ("Traffic_Ingolstadt", "abstention_anchors"),
])
def test_safety_exceedances(diagnostics, domain, group):
    arm = next(iter(diagnostics["domains"][domain].values()))
    arm[group]["point_above_05"] += 1
    with pytest.raises(ValueError, match="safety counts"):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


def test_distinct_stream_count(diagnostics):
    rec = diagnostics["quarantined_reconciliation"]
    rec["records"][-1]["indices"] = [612]
    assert len({r["indices"][0] for r in rec["records"]}) == 8
    with pytest.raises(ValueError, match="distinct stream indices"):
        audit.verify_data(diagnostics, rec)


def test_reconciliation_signed_zero(diagnostics):
    rec = diagnostics["quarantined_reconciliation"]
    row = next(r for r in rec["records"] if r["fresh"]["mc_violation_prob"] == 0.0)
    row["historical"]["mc_violation_prob"] = -0.0
    with pytest.raises(ValueError, match="reconciliation row"):
        audit.verify_data(diagnostics, rec)


def test_historical_truth_substitution(diagnostics):
    rec = diagnostics["quarantined_reconciliation"]
    rec["truth_source"] = "historical"
    with pytest.raises(ValueError, match="truth source"):
        audit.verify_data(diagnostics, rec)


@pytest.mark.parametrize("location", ["diagnostics", "reconciliation", "stage", "all"])
def test_wrong_verification_seal(diagnostics, location):
    rec = diagnostics["quarantined_reconciliation"]
    if location in ("diagnostics", "all"):
        diagnostics["verification_seal"] = "0" * 64
    if location in ("reconciliation", "all"):
        rec["verification_seal"] = "0" * 64
    if location in ("stage", "all"):
        diagnostics["new_charges"]["stages"]["verification"]["seal"] = "0" * 64
    with pytest.raises(ValueError, match="Verification seal"):
        audit.verify_data(diagnostics, rec)


@pytest.mark.parametrize("field", ["new_source_calls", "reused_models", "new_fits"])
def test_source_fit_accounting(diagnostics, field):
    diagnostics["new_charges"]["stages"]["source_fit"][field] += 1
    with pytest.raises(ValueError, match="Source-fit"):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


@pytest.mark.parametrize("key,field,value", [
    ("0/8000", "ci95", [0.0, 0.001]), ("1094/2000", "ci95", [0.52, 0.57]),
    ("100/2000", "classification", "confidently_safe"),
])
def test_binomial_audit(diagnostics, key, field, value):
    diagnostics["per_policy_audit_intervals"][key][field] = value
    with pytest.raises(ValueError, match="[Bb]inomial|safety counts"):
        audit.verify_data(diagnostics, diagnostics["quarantined_reconciliation"])


def test_table_builder_requires_diagnostics(tmp_path, monkeypatch):
    paper = audit.HERE / "SC-OLH-KG/manuscript_v2_or"
    if not paper.is_dir():
        # In a source checkout the review builder is shipped as a patch.
        config = runpy.run_path(str(DATA.parent / "build.py"))
        paper = tmp_path / config["PAPER"]
        with ZipFile(config["BASE"]) as archive:
            for name in archive.namelist():
                if Path(name).is_relative_to(config["PAPER"]):
                    archive.extract(name, tmp_path)
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", DATA.parent / "article.patch"],
                       cwd=paper, check=True)
    monkeypatch.syspath_prepend(str(paper))
    import build_u4_tables_and_figures as builder

    monkeypatch.setattr(builder, "ART_DIR", tmp_path / "empty")
    monkeypatch.setattr(sys, "argv", ["builder", "--output-dir", str(tmp_path / "out")])
    with pytest.raises(FileNotFoundError, match=r"Missing required .*diagnostics_resolved\.json"):
        builder.main()
    assert not (tmp_path / "out").exists()
