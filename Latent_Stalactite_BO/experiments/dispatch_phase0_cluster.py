"""Immutable Snapshot Sync & scheduleurm `submit-cpu-batch` Dispatcher for Paper 3 Phase 0.

Strict isolation & provenance contracts (P0-6 hardened):
  - `run_id` strictly validated (`^[A-Za-z0-9_.-]+$`) to prevent path traversal or overwrite.
  - Each `run_id` stages an IMMUTABLE run-scoped code snapshot & manifest under
    `/home/zhengliang01/scheduleurm_work/L15_Stalactite_BO_paper3_cluster/<run_id>/repo_snapshot`
    so retries or subsequent edits NEVER mix source revisions!
  - `--dry-run` is 100% READ-ONLY (zero remote mkdir/sync/jobs overwrite!).
  - Uses `scheduleurm/skill/transport_exec.py` + `scheduler.py submit-cpu-batch` on explicit
    `node001..node006`, `vram=0`, single-threaded `OMP/MKL/OpenBLAS/NUMEXPR=1`, `--env-spec none`.
  - Verifies Paper 1 and Paper 2 remote NFS directories remain untouched without masking `stat` errors.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from typing import List

P3_ROOT = Path(__file__).resolve().parents[1]
SCHEDULEURM_SKILL = P3_ROOT.parent.parent / "scheduleurm" / "skill"
SCHEDULER_PY = SCHEDULEURM_SKILL / "scheduler.py"
TRANSPORT_PY = SCHEDULEURM_SKILL / "transport_exec.py"

REMOTE_HOST = "zhengliang01@202.197.46.16"
SSH_CMD = ["ssh", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-J", "jtl110gpu"]
REMOTE_P3_ROOT = "/home/zhengliang01/scheduleurm_work/L15_Stalactite_BO_paper3_cluster"
REMOTE_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/mcwm-cpu-py310-v1/bin/python"
EXPLICIT_NODES = "node001,node002,node003,node004,node005,node006"

PAPER1_REMOTE = "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster"
PAPER2_REMOTE = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster"

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{1,63}$")

from experiments.run_phase0_kill_gate import PHASE0_MATRIX, compute_code_provenance_sha256


def validate_run_id(run_id: str) -> str:
    if not RUN_ID_RE.match(run_id) or ".." in run_id:
        raise ValueError(f"Invalid run_id={run_id!r}; must match {RUN_ID_RE.pattern} without '..'")
    return run_id


def resolve_run_paths(run_id: str) -> dict:
    clean = validate_run_id(run_id)
    run_dir = f"{REMOTE_P3_ROOT}/{clean}"
    return {
        "run_id": clean,
        "run_dir": run_dir,
        "repo_snapshot": f"{run_dir}/repo_snapshot",
        "shards_dir": f"{run_dir}/shards",
        "jobs_file": f"{run_dir}/jobs.jsonl",
        "provenance_file": f"{run_dir}/provenance.json",
        "summary_json": f"{run_dir}/phase0_kill_gate_summary.json",
    }


def _load_scheduler():
    if str(SCHEDULEURM_SKILL) not in sys.path:
        sys.path.insert(0, str(SCHEDULEURM_SKILL))
    import scheduler  # type: ignore

    return scheduler


def _paper12_stat(sched_mod) -> str:
    cmd = (
        f"for p in {shlex.quote(PAPER1_REMOTE)} {shlex.quote(PAPER2_REMOTE)}; do "
        "if [ -e \"$p\" ]; then stat -c '%Y %n' \"$p\"; else echo \"ABSENT $p\"; fi; done"
    )
    _, out, _ = sched_mod.run_on("node001", cmd, timeout=20, check=True)
    return out.strip()


def stage_immutable_run_snapshot(run_id: str, n_seeds: int = 10) -> dict:
    """Create a fresh immutable run-scoped snapshot & jobs manifest (fails if snapshot exists)."""
    paths = resolve_run_paths(run_id)
    sched = _load_scheduler()
    pre = _paper12_stat(sched)

    # Fail closed if run_id snapshot already exists to prevent revision mixing!
    check_cmd = f"if [ -e {shlex.quote(paths['repo_snapshot'])} ]; then echo EXISTS; else echo CLEAN; fi"
    _, chk_out, _ = sched.run_on("node001", check_cmd, timeout=20, check=True)
    if chk_out.strip() == "EXISTS":
        raise RuntimeError(
            f"Run snapshot already exists at {paths['repo_snapshot']}. "
            "Use a new run_id to avoid mixing source revisions!"
        )

    sched.run_on(
        "node001",
        f"mkdir -p {shlex.quote(paths['repo_snapshot'])} {shlex.quote(paths['shards_dir'])}",
        timeout=20,
        check=True,
    )

    transport = [sys.executable, str(TRANSPORT_PY)]
    rsync_cmd = [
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
        "workflow/",
        "--exclude",
        "reviews/",
        "--exclude",
        "results/",
        f"{P3_ROOT}/",
        f"{REMOTE_HOST}:{paths['repo_snapshot']}/",
    ]
    subprocess.run(rsync_cmd, check=True)

    # Write immutable jobs.jsonl and provenance.json
    items: List[dict] = [
        {"domain": dom, "regime": reg, "seed": s}
        for dom, reg in PHASE0_MATRIX
        for s in range(n_seeds)
    ]
    jobs_payload = "\n".join(json.dumps(it) for it in items) + "\n"
    prov_payload = {
        "run_id": paths["run_id"],
        "staged_utc": datetime.now(timezone.utc).isoformat(),
        "code_sha256": compute_code_provenance_sha256(),
        "n_seeds": int(n_seeds),
        "n_items": len(items),
        "jobs_sha256": hashlib.sha256(jobs_payload.encode("utf-8")).hexdigest()[:16],
    }

    with tempfile.TemporaryDirectory() as td:
        jf = Path(td) / "jobs.jsonl"
        pf = Path(td) / "provenance.json"
        jf.write_text(jobs_payload, encoding="utf-8")
        pf.write_text(json.dumps(prov_payload, indent=2) + "\n", encoding="utf-8")
        for local_f, rem_p in ((jf, paths["jobs_file"]), (pf, paths["provenance_file"])):
            subprocess.run(
                [*transport, "--", "rsync", "-az", "-e", shlex.join(SSH_CMD), str(local_f), f"{REMOTE_HOST}:{rem_p}"],
                check=True,
            )

    post = _paper12_stat(sched)
    if pre != post:
        raise RuntimeError(f"Isolation violation! Remote stat changed:\nPRE={pre}\nPOST={post}")
    print(
        f"[STAGED-IMMUTABLE] {paths['repo_snapshot']} code_sha={prov_payload['code_sha256']} "
        f"items={len(items)} (Paper 1/2 stat unchanged)",
        flush=True,
    )
    return paths


def submit_phase0_batch(
    run_id: str,
    n_seeds: int = 10,
    ram_mb: int = 16384,
    dry_run: bool = False,
) -> None:
    """Submit Phase 0 Kill-Gate via `scheduler.py submit-cpu-batch` (strictly read-only on dry-run!)."""
    paths = resolve_run_paths(run_id)
    n_items = len(PHASE0_MATRIX) * int(n_seeds)

    if not dry_run:
        stage_immutable_run_snapshot(run_id, n_seeds=n_seeds)

    cmd_template = (
        f"env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        f"MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "
        f"PYTHONPATH={paths['repo_snapshot']} {REMOTE_PYTHON} -m experiments.run_phase0_kill_gate "
        f"run-range --jobs-file {paths['jobs_file']} --start {{start}} --end {{end}} "
        f"--workers {{workers}} --out-dir {paths['shards_dir']}"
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
        paths["repo_snapshot"],
        "--signature",
        f"P3_Phase0/{paths['run_id']}/shard_{{shard_index}}_{{node}}",
        "--description",
        f"Paper3 Phase0 Kill-Gate {paths['run_id']} [{{start}}:{{end}}]",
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
        "Single-threaded CPU BO benchmark shards with small 64-unit PyTorch MLP on node001-node006",
    ]
    if dry_run:
        submit_cmd.append("--dry-run")

    subprocess.run(submit_cmd, check=True)
    if not dry_run:
        subprocess.run(["python3", str(SCHEDULER_PY), "dispatch"], check=True)
        print(f"[DISPATCHED] signature glob: P3_Phase0/{paths['run_id']}/*", flush=True)


def collect_and_aggregate(run_id: str, local_out_json: str, n_seeds: int = 10) -> None:
    """Aggregate shards remotely inside the run's immutable snapshot and pull ONLY summary JSON."""
    paths = resolve_run_paths(run_id)
    sched = _load_scheduler()
    agg_cmd = (
        f"cd {shlex.quote(paths['repo_snapshot'])} && "
        f"env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        f"PYTHONPATH={shlex.quote(paths['repo_snapshot'])} {REMOTE_PYTHON} "
        f"-m experiments.run_phase0_kill_gate aggregate "
        f"--shards-dir {shlex.quote(paths['shards_dir'])} "
        f"--out-json {shlex.quote(paths['summary_json'])} --n-seeds {int(n_seeds)}"
    )
    rc, out, err = sched.run_on("node001", agg_cmd)
    print(out, flush=True)
    if rc != 0:
        raise RuntimeError(f"Remote aggregation failed: rc={rc} err={err}")

    local_path = Path(local_out_json)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(TRANSPORT_PY),
            "--",
            "rsync",
            "-az",
            "-e",
            shlex.join(SSH_CMD),
            f"{REMOTE_HOST}:{paths['summary_json']}",
            str(local_path),
        ],
        check=True,
    )
    print(f"[PULLED SUMMARY] {paths['summary_json']} -> {local_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--run-id", default="phase0_kill_gate_v1")
    p_sub.add_argument("--n-seeds", type=int, default=10)
    p_sub.add_argument("--ram-mb", type=int, default=16384)
    p_sub.add_argument("--dry-run", action="store_true")

    p_col = sub.add_parser("collect")
    p_col.add_argument("--run-id", default="phase0_kill_gate_v1")
    p_col.add_argument("--n-seeds", type=int, default=10)
    p_col.add_argument(
        "--out-json", default=str(P3_ROOT / "experiments" / "phase0_kill_gate_summary.json")
    )

    args = parser.parse_args()
    if args.cmd == "submit":
        submit_phase0_batch(
            args.run_id, n_seeds=args.n_seeds, ram_mb=args.ram_mb, dry_run=args.dry_run
        )
    else:
        collect_and_aggregate(args.run_id, args.out_json, n_seeds=args.n_seeds)


if __name__ == "__main__":
    main()
