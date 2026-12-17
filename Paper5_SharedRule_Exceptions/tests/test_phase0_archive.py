"""Phase 0 publication from Git and isolation of fresh replay measurements."""

import hashlib
import json
import subprocess

import pytest

from shared_rule_simopt.audit import archive
from shared_rule_simopt.experiments import run_phase0_des_pilot as pilot


def test_publisher_checks_every_committed_blob_and_refuses_damaged_history(tmp_path):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    names = {
        "docs/theory_proofs_v1.md", "docs/P0_G_LITERATURE_PRIORITY_MATRIX.md",
        "docs/PHASE0_DES_OBSERVABILITY_REPORT.md", "docs/phase0_des_pilot_summary.json",
        "workflow/ROADMAP.md",
    }
    bundle = archive.publish_phase0_archive(tmp_path)
    assert bundle == tmp_path / f"phase0_{commit[:8]}"
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    assert manifest["schema_version"] == 1 and manifest["commit"] == commit
    assert set(manifest["sha256"]) == names
    for name in names:
        original = subprocess.check_output(["git", "show", f"{commit}:./{name}"])
        assert (bundle / name).read_bytes() == original
        assert manifest["sha256"][name] == hashlib.sha256(original).hexdigest()
    assert archive.publish_phase0_archive(tmp_path) == bundle
    assert list(tmp_path.iterdir()) == [bundle]
    for name in ("manifest.json", "docs/theory_proofs_v1.md"):
        path = bundle / name
        saved = path.read_bytes()
        path.write_bytes(b"damaged")
        with pytest.raises(OSError, match="SHA-256"):
            archive.publish_phase0_archive(tmp_path)
        assert path.read_bytes() == b"damaged"
        path.write_bytes(saved)


def test_pilot_cli_preserves_committed_reports_and_archives_fresh_timings(monkeypatch, tmp_path):
    reports, mirror = tmp_path / "output", tmp_path / "archive"
    summary = "phase0_des_pilot_summary.json"
    report = "PHASE0_DES_OBSERVABILITY_REPORT.md"
    frozen = json.loads((archive.REPO_ROOT / "docs" / summary).read_bytes())
    assert pilot.render_report(frozen).encode() == (archive.REPO_ROOT / "docs" / report).read_bytes()
    frozen["elapsed_sec"] += 1
    monkeypatch.setattr(pilot, "run_phase0_des_pilot", lambda: frozen)
    pilot.main(["--output-dir", str(reports), "--archive-dir", str(mirror)])
    bundle, = mirror.glob("phase0_*")
    replay = mirror / "pilot_replays" / archive.sha256_file(reports / summary)
    for filename in (summary, report):
        assert (replay / filename).read_bytes() == (reports / filename).read_bytes()
        assert (replay / filename).read_bytes() != (bundle / "docs" / filename).read_bytes()
