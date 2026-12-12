"""Offline regression and corrupted-input tests. Never change the frozen ledgers."""
import csv
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_plan_b_readouts as replay


def test_reconstruct_all(tmp_path):
    out = tmp_path / "readouts"
    result = replay.replay(replay.ART, out)
    assert result["status"] == "PASS"
    assert result["b2_telemetry_values_verified"] == 6300
    if not replay.SOURCE_TREE or (replay.ROOT / "REPLICATION_MANIFEST.json").exists():
        assert result["manifest_inputs_verified"] == 14
    for group in (replay.B1, replay.B2):
        frozen = json.loads((replay.ART / group / "summary.json").read_bytes())
        generated = json.loads((out / group / "summary.json").read_bytes())
        replay.compare(generated, frozen, group)
    steps = Path(replay.B2) / "step_telemetry_by_arm.csv"
    assert (out / steps).read_bytes() == (replay.ART / steps).read_bytes()
    with pytest.raises(ValueError, match="empty"):
        replay.export({}, out)
    with pytest.raises(ValueError, match="frozen"):
        replay.export({}, replay.ART / replay.B1)


def test_packaged_missing_manifest(tmp_path):
    with pytest.raises(ValueError, match="missing REPLICATION_MANIFEST"):
        replay.verify_input_files(tmp_path / "SC-OLH-KG" / "paper_artifacts")


@pytest.mark.parametrize("change, message", [
    ({"audit_seed": "100"}, "audit_seed"),
    ({"seed": "1"}, "seed"),
    ({"observed_violations": "300"}, "certificate"),
    ({"total_calls": "382"}, "budget"),
    ({"arm": "B1a-FairFrozen-K260"}, "duplicate"),
    ({"cascade_sq_loss": "1000"}, "comparator"),
])
def test_b1_tamper(tmp_path, change, message):
    # Symlink read-only reference directories. Write only the malformed CSV in tmp_path.
    for folder in (*replay.CAMPAIGNS, "equal_budget_single_slot_replay", "codesigned_single_slot_equal_budget"):
        (tmp_path / folder).symlink_to(replay.ART / folder, target_is_directory=True)
    rel = Path(replay.B1) / "b1a_paired_rows.csv"
    (tmp_path / replay.B1).mkdir()
    rows = list(replay.read_rows(replay.ART / rel))
    rows[0].update(change)
    with (tmp_path / rel).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match=message):
        replay.rebuild_b1(tmp_path)


def compact():
    return json.loads((replay.ART / replay.B2 / "plan_b_facsize_compact_inputs.json").read_bytes())


@pytest.mark.parametrize("field", ["audit_seed", "task_seed", "cell_seed", "rep_seed"])
def test_bad_facility_stream(tmp_path, field):
    data = compact()
    data["items"][0][field] += 1
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="seed|duplicate"):
        replay.load_panel(path, "items")


@pytest.mark.parametrize("field,value", [
    ("step", 11), ("method_name", "other"), ("mean_eta_f", float("nan")), ("mean_max_score", 0.125),
])
def test_bad_telemetry(field, value):
    data = compact()
    curves = data["step_curves_by_arm"]
    curves[replay.ARMS[0]][10][field] = value
    with pytest.raises(ValueError, match="step"):
        replay.telemetry(curves, data["items"], replay.ART / replay.B2 / "step_telemetry_by_arm.csv")


def test_inconsistent_curves_and_trace_totals():
    data = compact()
    data["items"][0]["audited_runs"][replay.ARMS[0]]["trace_summary"]["revisit_steps"] += 1
    with pytest.raises(ValueError, match="revisit"):
        replay.telemetry(data["step_curves_by_arm"], data["items"],
                         replay.ART / replay.B2 / "step_telemetry_by_arm.csv")


def test_missing_or_changed_summary():
    with pytest.raises(ValueError, match="wrong fields"):
        replay.compare({"value": 0.1}, {}, "summary")
    with pytest.raises(ValueError, match="differs"):
        replay.compare({"value": 0.1}, {"value": 0.11}, "summary")
