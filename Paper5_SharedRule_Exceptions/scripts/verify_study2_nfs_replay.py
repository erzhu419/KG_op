#!/usr/bin/env python3
"""Read-only NFS independent replay & row-level integrity verifier for Study 2 confirmation.

Executes against the immutable cluster NFS campaign directory without modifying it:
1. Verifies frozen source_sha256, dev_freeze_digest, decision_digest, opt_seeds.bin,
   all 3,456 sealed decision rows, and all 96 evaluation pairs.npz files.
2. Re-runs exact 50,000-draw crossed paired bootstrap + 160-way bounded/EB-CS adjudication
   into an isolated temporary directory and asserts byte-for-byte SHA-256 identity with
   the archived study2_confirm_report.json and study2_confirm_report.md.
3. Executes scripts/study2_enriched_report.py --require-complete-rows over all 3,456
   verified decision rows to obtain the exact within_batch_overshoot vs mandatory_fit_tail
   decomposition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nfs-run-dir", type=Path, required=True)
    parser.add_argument("--frozen-pkg-src", type=Path, required=True)
    parser.add_argument("--enriched-script", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    sys.path.insert(0, str(args.frozen_pkg_src))
    from shared_rule_simopt.experiments import study2_runner as sr

    run_dir = args.nfs_run_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify provenance, freeze, decision lock, all 3,456 rows, opt_seeds.bin, and 96 eval NPZs
    prov = json.loads((run_dir / "study2_provenance_manifest.json").read_bytes())
    freeze = sr.verify_freeze(run_dir / sr.FREEZE_FILE, production=True)
    decision = sr.verify_decision(run_dir / sr.DECISION_FILE, run_dir / sr.FREEZE_FILE, production=True)

    ch = sr.Study2SeedChannel(
        "P5-S2-confirm-eval-v1",
        unlock_confirm_opt=True,
        unlock_confirm_eval=True,
        freeze_manifest=run_dir / sr.FREEZE_FILE,
        decision_manifest=run_dir / sr.DECISION_FILE,
    )
    eval_bank = sr.PrefixBank(run_dir, ch, n_eval=ch.freeze["N_eval"])

    eval_hashes = prov["eval_npz_sha256"]
    verified_eval_npzs = 0
    for key, expected_sha in sorted(eval_hashes.items()):
        net_id, code = key.split("|")
        npz_path, _ = eval_bank.paths(net_id, code, None)
        actual_sha = sha256_file(npz_path)
        if actual_sha != expected_sha:
            raise ValueError(f"Eval NPZ SHA mismatch for {key}: {actual_sha} != {expected_sha}")
        verified_eval_npzs += 1

    # 2. Independent byte-for-byte replay of analyze_confirmation into isolated tempdir
    expected_json_sha = prov["archive_sha256"]["study2_confirm_report.json"]
    expected_md_sha = prov["archive_sha256"]["study2_confirm_report.md"]
    orig_json_sha = sha256_file(run_dir / "study2_confirm_report.json")
    orig_md_sha = sha256_file(run_dir / "study2_confirm_report.md")
    assert orig_json_sha == expected_json_sha, f"NFS json sha mismatch: {orig_json_sha} != {expected_json_sha}"
    assert orig_md_sha == expected_md_sha, f"NFS md sha mismatch: {orig_md_sha} != {expected_md_sha}"

    t_replay0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="study2_replay_") as td:
        tmp = Path(td)
        sr.analyze_confirmation(tmp, eval_bank)
        replay_json_sha = sha256_file(tmp / "study2_confirm_report.json")
        replay_md_sha = sha256_file(tmp / "study2_confirm_report.md")
        replay_prov = json.loads((tmp / "study2_provenance_manifest.json").read_bytes())
    t_replay_s = time.perf_counter() - t_replay0

    json_byte_exact = (replay_json_sha == expected_json_sha)
    md_byte_exact = (replay_md_sha == expected_md_sha)
    if not (json_byte_exact and md_byte_exact):
        raise RuntimeError(
            f"Replay mismatch! json={replay_json_sha} (exp {expected_json_sha}), "
            f"md={replay_md_sha} (exp {expected_md_sha})"
        )

    # 3. Run schema v3 enriched reporter over all 3,456 SHA-verified sealed decision rows
    enriched_json = out_dir / "study2_enriched_report.json"
    enriched_md = out_dir / "study2_enriched_report.md"
    subprocess.run(
        [
            sys.executable,
            str(args.enriched_script),
            "--run-dir", str(run_dir),
            "--report-json", str(run_dir / "study2_confirm_report.json"),
            "--out-json", str(enriched_json),
            "--out-md", str(enriched_md),
            "--require-complete-rows",
        ],
        check=True,
    )
    enriched_data = json.loads(enriched_json.read_bytes())

    tot_cross = 0
    tot_fit_cross = 0
    tot_within = 0
    tot_fit_tail = 0
    tot_ov = 0
    for cinfo in enriched_data["cells"].values():
        ov = cinfo["simultaneous_reuse_overshoot"]
        tot_cross += ov["crossings"]
        tot_fit_cross += ov["fit_crossing_events"]
        tot_within += ov["within_batch_overshoot"]
        tot_fit_tail += ov["mandatory_fit_tail"]
        tot_ov += ov["total_reported_overshoot"]

    receipt = dict(
        status="VERIFIED_BYTE_EXACT",
        immutable_nfs_run_dir=str(run_dir),
        commit_sha=prov["commit_sha"],
        source_sha256=prov["source_sha256"],
        dev_freeze_digest=freeze["dev_freeze_digest"],
        decision_digest=decision["decision_digest"],
        verified_decision_rows=sum(len(v) for v in decision["row_sha256"].values()),
        verified_eval_npzs=verified_eval_npzs,
        opt_seeds_bin_sha256=sha256_file(run_dir / "decisions" / "opt_seeds.bin"),
        archived_confirm_report_json_sha256=expected_json_sha,
        replayed_confirm_report_json_sha256=replay_json_sha,
        confirm_report_json_byte_exact=json_byte_exact,
        archived_confirm_report_md_sha256=expected_md_sha,
        replayed_confirm_report_md_sha256=replay_md_sha,
        confirm_report_md_byte_exact=md_byte_exact,
        replayed_evaluation_ledger_sha256=replay_prov["evaluation_ledger_sha256"],
        archived_evaluation_ledger_sha256=prov["evaluation_ledger_sha256"],
        enriched_reporter_sha256=sha256_file(args.enriched_script),
        enriched_report_json_sha256=sha256_file(enriched_json),
        enriched_report_md_sha256=sha256_file(enriched_md),
        simultaneous_reuse_verified_totals=dict(
            total_crossings=tot_cross,
            total_fit_crossing_events=tot_fit_cross,
            total_within_batch_overshoot=tot_within,
            total_mandatory_fit_tail=tot_fit_tail,
            total_reported_overshoot=tot_ov,
        ),
        replay_wall_seconds=round(t_replay_s, 3),
        total_wall_seconds=round(time.perf_counter() - t0, 3),
    )
    receipt_path = out_dir / "study2_nfs_replay_verification.json"
    receipt_path.write_bytes(json.dumps(receipt, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
