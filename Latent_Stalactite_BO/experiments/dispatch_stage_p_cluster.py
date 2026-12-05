"""Immutable Snapshot Sync & scheduleurm `submit-cpu-batch` Dispatcher for Paper 3 Stage P (80 Shards).

Implements strict atomic ownership claim, immutable `approved_stage_p_manifest.json` binding,
remote code/spec digest re-verification on `node001` before submission, non-masked Paper 1/2
isolation stat checks, single-threaded CPU execution (`vram=0`) across `node001-node006`,
and authoritative raw-receipt remote aggregation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from textwrap import dedent

P3_ROOT = Path(__file__).resolve().parents[1]
from experiments.dispatch_phase0_cluster import (
    EXPLICIT_NODES,
    REMOTE_HOST,
    REMOTE_P3_ROOT,
    REMOTE_PYTHON,
    SCHEDULER_PY,
    SSH_CMD,
    TRANSPORT_PY,
    _load_scheduler,
    _paper12_stat,
    validate_run_id,
)
from experiments.run_stage_p_pilot import (
    STAGE_P_CELLS,
    STAGE_P_SEEDS,
    build_stage_p_jobs_payload,
    build_stage_p_manifest,
    compute_stage_p_jobs_digest,
)


def stage_and_submit_stage_p(
    run_id: str,
    ram_mb: int = 8192,
    dry_run: bool = False,
) -> None:
    clean = validate_run_id(run_id)
    run_dir = f"{REMOTE_P3_ROOT}/{clean}"
    snap_dir = f"{run_dir}/repo_snapshot"
    stage_snap_dir = f"{run_dir}/.staging_snap"
    shards_dir = f"{run_dir}/shards"
    collect_dir = f"{run_dir}/collect"
    jobs_file = f"{run_dir}/jobs.jsonl"
    stage_jobs_file = f"{run_dir}/.staging_jobs.jsonl"
    manifest_file = f"{run_dir}/approved_stage_p_manifest.json"
    stage_manifest_file = f"{run_dir}/.staging_manifest.json"

    jobs_payload = build_stage_p_jobs_payload(STAGE_P_SEEDS)
    n_items = len(STAGE_P_CELLS) * len(STAGE_P_SEEDS)
    manifest = build_stage_p_manifest(clean, repo_root=P3_ROOT)
    manifest_payload = json.dumps(manifest, indent=2, allow_nan=False) + "\n"

    expected_code_sha = str(manifest["code_sha256"])
    expected_spec_sha = str(manifest["spec_sha256"])
    expected_jobs_sha = str(manifest["jobs_sha256"])
    assert expected_jobs_sha == compute_stage_p_jobs_digest(jobs_payload)
    expected_manifest_sha = hashlib.sha256(manifest_payload.encode("utf-8")).hexdigest()

    if not dry_run:
        sched = _load_scheduler()
        pre = _paper12_stat(sched)
        # Atomic exclusive directory claim (fails if run_dir already exists!)
        claim_cmd = (
            f"set -euo pipefail; mkdir -p {shlex.quote(REMOTE_P3_ROOT)} && "
            f"mkdir {shlex.quote(run_dir)} && "
            f"mkdir {shlex.quote(stage_snap_dir)} {shlex.quote(shards_dir)} {shlex.quote(collect_dir)}"
        )
        rc, _, err = sched.run_on("node001", claim_cmd, timeout=20, check=False)
        if rc != 0:
            raise RuntimeError(f"Atomic claim failed for {run_dir}: rc={rc} err={err}")

        transport = [sys.executable, str(TRANSPORT_PY)]
        subprocess.run(
            [
                *transport,
                "--bulk",
                "--",
                "rsync",
                "-az",
                "-e",
                shlex.join(SSH_CMD),
                "--exclude",
                "__pycache__",
                "--exclude",
                ".pytest_cache",
                "--exclude",
                "workflow/03_diagnosis/",
                "--exclude",
                "results/",
                f"{P3_ROOT}/",
                f"{REMOTE_HOST}:{stage_snap_dir}/",
            ],
            check=True,
        )

        with tempfile.TemporaryDirectory() as td:
            jf = Path(td) / "jobs.jsonl"
            mf = Path(td) / "approved_stage_p_manifest.json"
            jf.write_text(jobs_payload, encoding="utf-8")
            mf.write_text(manifest_payload, encoding="utf-8")
            subprocess.run(
                [*transport, "--", "rsync", "-az", "-e", shlex.join(SSH_CMD), str(jf), f"{REMOTE_HOST}:{stage_jobs_file}"],
                check=True,
            )
            subprocess.run(
                [*transport, "--", "rsync", "-az", "-e", shlex.join(SSH_CMD), str(mf), f"{REMOTE_HOST}:{stage_manifest_file}"],
                check=True,
            )

        # Freeze staged snapshot/jobs/manifest read-only, move atomically to final paths, and lock parent run_dir a-w!
        freeze_cmd = (
            f"set -euo pipefail; "
            f"chmod -R a-w {shlex.quote(stage_snap_dir)} {shlex.quote(stage_jobs_file)} {shlex.quote(stage_manifest_file)} && "
            f"mv -n {shlex.quote(stage_snap_dir)} {shlex.quote(snap_dir)} && "
            f"mv -n {shlex.quote(stage_jobs_file)} {shlex.quote(jobs_file)} && "
            f"mv -n {shlex.quote(stage_manifest_file)} {shlex.quote(manifest_file)} && "
            f"chmod a-w {shlex.quote(run_dir)}"
        )
        sched.run_on("node001", freeze_cmd, timeout=30, check=True)

        # Verify remote snapshot, jobs, manifest, and read-only immutability strictly against LOCAL expected digests!
        verify_py = dedent(f"""\
            import hashlib
            import json
            import os
            from pathlib import Path
            from experiments.run_stage_p_pilot import compute_stage_p_code_digest, compute_stage_p_spec_digest

            m_bytes = Path({manifest_file!r}).read_bytes()
            m = json.loads(m_bytes)
            m_sha = hashlib.sha256(m_bytes).hexdigest()
            j_sha = hashlib.sha256(Path({jobs_file!r}).read_bytes()).hexdigest()
            c_sha = compute_stage_p_code_digest(Path({snap_dir!r}))
            s_sha = compute_stage_p_spec_digest(Path({snap_dir!r}))
            if m['run_id'] != {clean!r} or m_sha != {expected_manifest_sha!r}:
                raise ValueError("Remote manifest identity mismatch")
            for field, actual, expected in (
                ('jobs_sha256', j_sha, {expected_jobs_sha!r}),
                ('code_sha256', c_sha, {expected_code_sha!r}),
                ('spec_sha256', s_sha, {expected_spec_sha!r}),
            ):
                if actual != expected or m[field] != expected:
                    raise ValueError(f"Remote {{field}} mismatch: {{actual}}, {{m[field]}}")
            for path in ({run_dir!r}, {snap_dir!r}, {jobs_file!r}, {manifest_file!r}):
                if os.access(path, os.W_OK):
                    raise ValueError(f"Writable path: {{path}}")
            print('REMOTE_DIGEST_OK', c_sha[:12], s_sha[:12], j_sha[:12], m_sha[:12])
            """)
        rc, out, err = sched.run_on(
            "node001",
            f"set -euo pipefail; PYTHONPATH={shlex.quote(snap_dir)} {REMOTE_PYTHON} -c {shlex.quote(verify_py)}",
            timeout=30,
            check=False,
        )
        if rc != 0:
            raise RuntimeError(f"Remote digest/immutability verification failed: rc={rc} out={out} err={err}")
        post = _paper12_stat(sched)
        if pre != post:
            raise RuntimeError(f"Paper 1/2 isolation violation!\nPRE={pre}\nPOST={post}")
        print(
            f"[STAGE-P STAGED] {snap_dir} items={n_items} {out.strip()} (run_dir & bundle locked a-w, Paper 1/2 unchanged)",
            flush=True,
        )

    cmd_template = (
        f"env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        f"MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "
        f"PYTHONPATH={snap_dir} {REMOTE_PYTHON} -m experiments.run_stage_p_pilot "
        f"run-range --jobs-file {jobs_file} --manifest {manifest_file} "
        f"--start {{start}} --end {{end}} --workers {{workers}} --out-dir {shards_dir}"
    )

    submit_cmd = [
        "python3",
        str(SCHEDULER_PY),
        "submit-cpu-batch",
        "--items",
        str(n_items),
        "--cmd-template",
        cmd_template,
        "--cwd",
        snap_dir,
        "--signature",
        f"P3_StageP/{clean}/shard_{{shard_index}}_{{node}}",
        "--description",
        f"Paper3 Phase0v2 StageP {clean} [{{start}}:{{end}}]",
        "--nodes",
        EXPLICIT_NODES,
        "--ram-mb",
        str(ram_mb),
        "--project",
        "Latent_Stalactite_BO",
        "--env-spec",
        "none",
        "--skip-launch-staging",
        "--allow-no-ckpt",
        "--allow-no-resume",
        "--allow-cpu-training",
        "--cpu-training-justification",
        "Single-threaded CPU Stage P 80-shard BO pilot with small 64-unit PyTorch MLP on node001-node006",
    ]
    if dry_run:
        submit_cmd.append("--dry-run")

    proc = subprocess.run(submit_cmd, check=True, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr, flush=True)
    if not dry_run:
        tids = re.findall(r"(?m)^submitted\s+(t\d+)\b", proc.stdout or "")
        if not tids:
            raise RuntimeError(f"No task IDs parsed from submit-cpu-batch:\n{proc.stdout}")
        disp_cmd = ["python3", str(SCHEDULER_PY), "dispatch"]
        for tid in tids:
            disp_cmd.extend(["--task-id", tid])
        subprocess.run(disp_cmd, check=True)
        print(f"[STAGE-P DISPATCHED] task_ids={tids}", flush=True)


def collect_stage_p(run_id: str, local_out_json: str) -> None:
    clean = validate_run_id(run_id)
    local_p = Path(local_out_json)
    if local_p.exists():
        raise FileExistsError(f"Refusing repeat collection over existing local summary: {local_p}")

    run_dir = f"{REMOTE_P3_ROOT}/{clean}"
    snap_dir = f"{run_dir}/repo_snapshot"
    shards_dir = f"{run_dir}/shards"
    collect_dir = f"{run_dir}/collect"
    manifest_file = f"{run_dir}/approved_stage_p_manifest.json"
    rem_summary = f"{collect_dir}/stage_p_pilot_summary.json"
    expected_n = len(STAGE_P_CELLS) * len(STAGE_P_SEEDS)
    sched = _load_scheduler()

    # Claim analysis once the cohort is complete. Keep the claim even if aggregation fails.
    claim_dir = f"{collect_dir}/.collect_claimed"
    collect_cmd = (
        f"set -euo pipefail; "
        f"if [ -e {shlex.quote(rem_summary)} ]; then echo ALREADY_COLLECTED >&2; exit 21; fi; "
        f"n_sh=$(find {shlex.quote(shards_dir)} -maxdepth 1 -type f -name '*.json' | wc -l); "
        f"if [ \"$n_sh\" -ne {expected_n} ]; then echo \"INCOMPLETE_COHORT:$n_sh/{expected_n}\" >&2; exit 22; fi; "
        f"mkdir {shlex.quote(claim_dir)}; "
        f"cd {shlex.quote(snap_dir)} && "
        f"env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        f"PYTHONPATH={shlex.quote(snap_dir)} {REMOTE_PYTHON} "
        f"-m experiments.run_stage_p_pilot aggregate "
        f"--shards-dir {shlex.quote(shards_dir)} --manifest {shlex.quote(manifest_file)} "
        f"--out-json {shlex.quote(rem_summary)} && "
        f"chmod -R a-w {shlex.quote(shards_dir)} {shlex.quote(rem_summary)} {shlex.quote(collect_dir)} && "
        f"sha256sum {shlex.quote(rem_summary)}"
    )
    rc, out, err = sched.run_on("node001", collect_cmd, timeout=300, check=False)
    print(out, flush=True)
    if rc != 0:
        raise RuntimeError(f"Stage P remote aggregation failed: rc={rc} err={err}")

    lines = (out or "").splitlines()
    m_sha = re.fullmatch(r"([0-9a-f]{64}) [ *]" + re.escape(rem_summary), lines[-1]) if lines else None
    if m_sha is None:
        raise RuntimeError("Remote aggregation did not emit required SHA-256 digest; refusing unverified transfer")
    rem_sha = m_sha.group(1)

    local_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp_local = Path(td) / "stage_p_pilot_summary.json"
        subprocess.run(
            [
                sys.executable,
                str(TRANSPORT_PY),
                "--",
                "rsync",
                "-az",
                "-e",
                shlex.join(SSH_CMD),
                f"{REMOTE_HOST}:{rem_summary}",
                str(tmp_local),
            ],
            check=True,
        )
        pulled_bytes = tmp_local.read_bytes()
        loc_sha = hashlib.sha256(pulled_bytes).hexdigest()
        if loc_sha != rem_sha:
            raise RuntimeError(f"Pulled summary SHA mismatch: local={loc_sha} != remote={rem_sha}")
        fd = os.open(str(local_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(pulled_bytes)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                local_p.unlink()
            except OSError:
                pass
            raise
    print(f"[PULLED STAGE-P SUMMARY] {rem_summary} -> {local_p} (sha256={loc_sha[:16]}, remote shards+summary locked a-w)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Stage P Cluster Dispatcher")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_s = sub.add_parser("submit")
    p_s.add_argument("--run-id", default="stage_p_pilot_v1")
    p_s.add_argument("--ram-mb", type=int, default=8192)
    p_s.add_argument("--dry-run", action="store_true")
    p_c = sub.add_parser("collect")
    p_c.add_argument("--run-id", default="stage_p_pilot_v1")
    p_c.add_argument("--out-json", default=str(P3_ROOT / "experiments" / "stage_p_pilot_summary.json"))
    args = parser.parse_args()
    if args.cmd == "submit":
        stage_and_submit_stage_p(
            args.run_id,
            ram_mb=args.ram_mb,
            dry_run=args.dry_run,
        )
    else:
        collect_stage_p(args.run_id, args.out_json)


if __name__ == "__main__":
    main()
