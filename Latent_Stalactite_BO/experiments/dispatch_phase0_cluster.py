"""Cluster Sync & scheduleurm `submit-cpu-batch` Dispatcher for Paper 3 Phase 0 Kill-Gate.

Strictly isolated from Paper 1 and Paper 2 on server NFS:
  - Remote code/work root: `/home/zhengliang01/scheduleurm_work/L15_Stalactite_BO_paper3_cluster`
  - Remote Python env: `/home/zhengliang01/scheduleurm_work/conda_envs/mcwm-cpu-py310-v1/bin/python`
    (verified read-only: numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, torch 2.5.1)
  - Uses `scheduleurm` `submit-cpu-batch` on explicit `node001..node006` CPU pool (`vram=0`,
    `OMP/MKL/OpenBLAS/NUMEXPR=1`, `--env-spec none`, `--skip-launch-staging`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from typing import List

P3_ROOT = Path(__file__).resolve().parents[1]
SCHEDULEURM_SKILL = P3_ROOT.parent.parent / "scheduleurm" / "skill"
SCHEDULER_PY = SCHEDULEURM_SKILL / "scheduler.py"

REMOTE_HOST = "zhengliang01@202.197.46.16"
SSH_BASE = ["ssh", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-J", "jtl110gpu"]
REMOTE_P3_ROOT = "/home/zhengliang01/scheduleurm_work/L15_Stalactite_BO_paper3_cluster"
REMOTE_REPO_DIR = f"{REMOTE_P3_ROOT}/Latent_Stalactite_BO"
REMOTE_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/mcwm-cpu-py310-v1/bin/python"
EXPLICIT_NODES = "node001,node002,node003,node004,node005,node006"

# Paper 1 & Paper 2 remote dirs monitored strictly read-only to prove zero interference
PAPER1_REMOTE = "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster"
PAPER2_REMOTE = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster"

from experiments.run_phase0_kill_gate import PHASE0_MATRIX


def _load_scheduler():
    if str(SCHEDULEURM_SKILL) not in sys.path:
        sys.path.insert(0, str(SCHEDULEURM_SKILL))
    import scheduler  # type: ignore

    return scheduler


def _paper12_stat(sched_mod) -> str:
    _, out, _ = sched_mod.run_on(
        "node001",
        f"stat -c '%Y %n' {shlex.quote(PAPER1_REMOTE)} {shlex.quote(PAPER2_REMOTE)} 2>/dev/null || true",
        timeout=20,
        check=True,
    )
    return out.strip()


def sync_code_to_cluster() -> None:
    """Sync ONLY Latent_Stalactite_BO source/tests/experiments to isolated remote work root."""
    sched = _load_scheduler()
    pre = _paper12_stat(sched)
    subprocess.run([*SSH_BASE, REMOTE_HOST, f"mkdir -p {REMOTE_REPO_DIR}"], check=True)
    rsync_cmd = [
        "rsync",
        "-az",
        "--delete",
        "-e",
        "ssh -o ConnectTimeout=30 -o BatchMode=yes -J jtl110gpu",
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
        f"{REMOTE_HOST}:{REMOTE_REPO_DIR}/",
    ]
    subprocess.run(rsync_cmd, check=True)
    post = _paper12_stat(sched)
    if pre != post:
        raise RuntimeError(f"Isolation violation! Remote stat changed:\nPRE={pre}\nPOST={post}")
    print(f"[SYNCED] {P3_ROOT} -> {REMOTE_HOST}:{REMOTE_REPO_DIR} (Paper 1/2 stat unchanged)", flush=True)


def submit_phase0_batch(
    run_id: str,
    n_seeds: int = 10,
    ram_mb: int = 16384,
    dry_run: bool = False,
) -> None:
    """Stage jobs.jsonl on cluster NFS and submit via `scheduler.py submit-cpu-batch`."""
    sched = _load_scheduler()
    remote_run_dir = f"{REMOTE_P3_ROOT}/{run_id}"
    remote_shards_dir = f"{remote_run_dir}/shards"
    remote_jobs_file = f"{remote_run_dir}/jobs.jsonl"

    items: List[dict] = []
    for dom, reg in PHASE0_MATRIX:
        for s in range(n_seeds):
            items.append({"domain": dom, "regime": reg, "seed": s})

    jobs_payload = "\n".join(json.dumps(it) for it in items) + "\n"
    setup_cmd = (
        f"mkdir -p {shlex.quote(remote_shards_dir)} && "
        f"cat << 'EOF' > {shlex.quote(remote_jobs_file)}\n{jobs_payload}EOF\n"
    )
    rc, _, err = sched.run_on("node001", setup_cmd)
    if rc != 0:
        raise RuntimeError(f"Failed to stage jobs.jsonl: rc={rc} err={err}")

    cmd_template = (
        f"env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        f"MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "
        f"PYTHONPATH={REMOTE_REPO_DIR} {REMOTE_PYTHON} -m experiments.run_phase0_kill_gate "
        f"run-range --jobs-file {remote_jobs_file} --start {{start}} --end {{end}} "
        f"--workers {{workers}} --out-dir {remote_shards_dir}"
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
        REMOTE_REPO_DIR,
        "--signature",
        f"P3_Phase0/{run_id}/shard_{{shard_index}}_{{node}}",
        "--description",
        f"Paper3 Phase0 Kill-Gate {run_id} [{{start}}:{{end}}]",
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
        print(f"[DISPATCHED] signature glob: P3_Phase0/{run_id}/*", flush=True)


def collect_and_aggregate(run_id: str, local_out_json: str) -> None:
    """Aggregate shards remotely on node001 and pull back ONLY the compact summary JSON."""
    sched = _load_scheduler()
    remote_run_dir = f"{REMOTE_P3_ROOT}/{run_id}"
    remote_shards_dir = f"{remote_run_dir}/shards"
    remote_summary = f"{remote_run_dir}/phase0_kill_gate_summary.json"
    agg_cmd = (
        f"cd {REMOTE_REPO_DIR} && env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        f"PYTHONPATH={REMOTE_REPO_DIR} {REMOTE_PYTHON} -m experiments.run_phase0_kill_gate "
        f"aggregate --shards-dir {remote_shards_dir} --out-json {remote_summary}"
    )
    rc, out, err = sched.run_on("node001", agg_cmd)
    print(out, flush=True)
    if rc != 0:
        raise RuntimeError(f"Remote aggregation failed: rc={rc} err={err}")

    local_path = Path(local_out_json)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "scp",
            "-o",
            "ConnectTimeout=30",
            "-o",
            "BatchMode=yes",
            "-J",
            "jtl110gpu",
            f"{REMOTE_HOST}:{remote_summary}",
            str(local_path),
        ],
        check=True,
    )
    print(f"[PULLED SUMMARY] {remote_summary} -> {local_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sync")

    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--run-id", default="phase0_kill_gate_v1")
    p_sub.add_argument("--n-seeds", type=int, default=10)
    p_sub.add_argument("--ram-mb", type=int, default=16384)
    p_sub.add_argument("--dry-run", action="store_true")

    p_col = sub.add_parser("collect")
    p_col.add_argument("--run-id", default="phase0_kill_gate_v1")
    p_col.add_argument(
        "--out-json", default=str(P3_ROOT / "experiments" / "phase0_kill_gate_summary.json")
    )

    args = parser.parse_args()
    if args.cmd == "sync":
        sync_code_to_cluster()
    elif args.cmd == "submit":
        sync_code_to_cluster()
        submit_phase0_batch(
            args.run_id, n_seeds=args.n_seeds, ram_mb=args.ram_mb, dry_run=args.dry_run
        )
    else:
        collect_and_aggregate(args.run_id, args.out_json)


if __name__ == "__main__":
    main()
