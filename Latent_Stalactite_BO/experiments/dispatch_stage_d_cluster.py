"""Cluster Dispatcher for Paper 3 Phase 0v2 Stage D Discovery (18 Shards on node001-node006)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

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
from experiments.run_stage_d_discovery import STAGE_D_MATRIX, STAGE_D_SEEDS

V1_REMOTE_SHARDS = f"{REMOTE_P3_ROOT}/phase0_kill_gate_v1/shards"


def stage_and_submit_stage_d(run_id: str, ram_mb: int = 8192, dry_run: bool = False) -> None:
    clean = validate_run_id(run_id)
    run_dir = f"{REMOTE_P3_ROOT}/{clean}"
    snap_dir = f"{run_dir}/repo_snapshot"
    shards_dir = f"{run_dir}/shards"
    jobs_file = f"{run_dir}/jobs.jsonl"
    items = [{"domain": d, "regime": r, "seed": s} for d, r in STAGE_D_MATRIX for s in STAGE_D_SEEDS]

    if not dry_run:
        sched = _load_scheduler()
        pre = _paper12_stat(sched)
        claim_cmd = (
            f"set -euo pipefail; mkdir -p {shlex.quote(REMOTE_P3_ROOT)} && "
            f"mkdir {shlex.quote(run_dir)} && mkdir {shlex.quote(snap_dir)} {shlex.quote(shards_dir)}"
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
                f"{REMOTE_HOST}:{snap_dir}/",
            ],
            check=True,
        )
        jobs_payload = "\n".join(json.dumps(it) for it in items) + "\n"
        with tempfile.TemporaryDirectory() as td:
            jf = Path(td) / "jobs.jsonl"
            jf.write_text(jobs_payload, encoding="utf-8")
            subprocess.run(
                [*transport, "--", "rsync", "-az", "-e", shlex.join(SSH_CMD), str(jf), f"{REMOTE_HOST}:{jobs_file}"],
                check=True,
            )
        sched.run_on("node001", f"chmod -R a-w {shlex.quote(snap_dir)} {shlex.quote(jobs_file)}", timeout=20, check=True)
        post = _paper12_stat(sched)
        if pre != post:
            raise RuntimeError(f"Isolation violation!\nPRE={pre}\nPOST={post}")
        print(f"[STAGE-D STAGED] {snap_dir} items={len(items)} (chmod a-w, Paper 1/2 stat unchanged)", flush=True)

    cmd_template = (
        f"env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        f"MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "
        f"PYTHONPATH={snap_dir} {REMOTE_PYTHON} -m experiments.run_stage_d_discovery "
        f"run-range --jobs-file {jobs_file} --start {{start}} --end {{end}} "
        f"--workers {{workers}} --out-dir {shards_dir} --v1-shards-dir {V1_REMOTE_SHARDS}"
    )

    submit_cmd = [
        "python3",
        str(SCHEDULER_PY),
        "submit-cpu-batch",
        "--items",
        str(len(items)),
        "--cmd-template",
        cmd_template,
        "--cwd",
        snap_dir,
        "--signature",
        f"P3_StageD/{clean}/shard_{{shard_index}}_{{node}}",
        "--description",
        f"Paper3 Phase0v2 StageD {clean} [{{start}}:{{end}}]",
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
        "Single-threaded CPU Stage D discovery diagnostics with small 64-unit PyTorch MLP on node001-node006",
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
        print(f"[STAGE-D DISPATCHED] task_ids={tids}", flush=True)


def collect_stage_d(run_id: str, local_out_json: str) -> None:
    clean = validate_run_id(run_id)
    run_dir = f"{REMOTE_P3_ROOT}/{clean}"
    snap_dir = f"{run_dir}/repo_snapshot"
    shards_dir = f"{run_dir}/shards"
    rem_summary = f"{run_dir}/stage_d_discovery_summary.json"
    sched = _load_scheduler()
    agg_cmd = (
        f"set -euo pipefail; cd {shlex.quote(snap_dir)} && "
        f"env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        f"PYTHONPATH={shlex.quote(snap_dir)} {REMOTE_PYTHON} "
        f"-m experiments.run_stage_d_discovery aggregate "
        f"--shards-dir {shlex.quote(shards_dir)} --out-json {shlex.quote(rem_summary)}"
    )
    rc, out, err = sched.run_on("node001", agg_cmd, timeout=180)
    print(out, flush=True)
    if rc != 0:
        raise RuntimeError(f"Stage D remote aggregation failed: rc={rc} err={err}")
    local_p = Path(local_out_json)
    local_p.parent.mkdir(parents=True, exist_ok=True)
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
            str(local_p),
        ],
        check=True,
    )
    print(f"[PULLED STAGE-D SUMMARY] {rem_summary} -> {local_p}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_s = sub.add_parser("submit")
    p_s.add_argument("--run-id", default="stage_d_discovery_v1")
    p_s.add_argument("--ram-mb", type=int, default=8192)
    p_s.add_argument("--dry-run", action="store_true")
    p_c = sub.add_parser("collect")
    p_c.add_argument("--run-id", default="stage_d_discovery_v1")
    p_c.add_argument("--out-json", default=str(P3_ROOT / "experiments" / "stage_d_discovery_summary.json"))
    args = parser.parse_args()
    if args.cmd == "submit":
        stage_and_submit_stage_d(args.run_id, ram_mb=args.ram_mb, dry_run=args.dry_run)
    else:
        collect_stage_d(args.run_id, args.out_json)


if __name__ == "__main__":
    main()
