"""Exercise the packaged audit and its numerical checks independently of file hashes."""

import json
import math

import pytest

import verify_controlled_truth_resolved as audit


@pytest.fixture
def diagnostics():
    return json.loads((audit.DEFAULT_DIR / "diagnostics_resolved.json").read_bytes())


def test_packaged_audit():
    report = audit.verify()
    assert report["status"] == "PASS"
    assert report["holm"]["count"] == 12
    assert report["holm"]["max_abs_error"] == 0.0
    for arm in ("warm", "cold"):
        assert report["facsize"][arm]["abs_error"] <= 1e-15
        assert report["facsize"][arm]["max_arm_mean_error"] <= 1e-15
        assert report["facsize"][arm]["max_task_error"] == 0.0
    rec = report["reconciliation"]
    assert rec["rows"] == 8
    assert rec["comparable_fields"] == rec["exact_fields"] == 31
    assert rec["material_discrepancies"] == 0
    assert rec["not_comparable_objective_count"] == 1
    assert rec["gate_passed"] is True
    charges = report["new_charges"]
    assert charges["online"] == 300_928
    assert charges["physical"] == 3_630_000
    assert charges["logical"] == 3_894_000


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
        data = (audit.DEFAULT_DIR / name).read_bytes()
        (tmp_path / name).write_bytes(data + b"\n" if name == changed else data)
    with pytest.raises(ValueError, match="SHA-256"):
        audit.verify(tmp_path)
