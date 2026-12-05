"""Immutable Snapshot Sync & scheduleurm `submit-cpu-batch` Dispatcher for Paper 3 Phase 0 (Round 2).

Closes P3-R1-04 & Codex P0-6:
  - `validate_run_id` uses `re.fullmatch` (rejects trailing newlines and traversal).
  - Atomic POSIX `mkdir` ownership claim on `<run_dir>` prevents concurrent revision races.
  - Computes local `code_sha256` & `spec_sha256` BEFORE rsync, writes immutable
    `approved_manifest.json` + `jobs.jsonl`, and re-verifies remote snapshot hashes on `node001`
    BEFORE submitting to `scheduleurm`!
  - `--dry-run` is strictly read-only (zero remote staging or manifest writes).
  - Non-masked Paper 1 & Paper 2 `stat` isolation check (`set -e`).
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
KG_OP_ROOT = P3_ROOT.parent
SCHEDULEURM_SKILL = KG_OP_ROOT.parent / "scheduleurm" / "skill"
SCHEDULER_PY = SCHEDULEURM_SKILL / "scheduler.py"
TRANSPORT_PY = SCHEDULEURM_SKILL / "transport_exec.py"

REMOTE_HOST = "zhengliang01@202.197.46.16"
SSH_CMD = ["ssh", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-J", "jtl110gpu"]
REMOTE_P3_ROOT = "/home/zhengliang01/scheduleurm_work/L15_Stalactite_BO_paper3_cluster"
REMOTE_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/mcwm-cpu-py310-v1/bin/python"
EXPLICIT_NODES = "node001,node002,node003,node004,node005,node006"

PAPER1_REMOTE = "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster"
PAPER2_REMOTE = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster"

RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,63}")

from experiments.run_phase0_kill_gate import (
    DEFAULT_BUDGET_CONTRACT,
    PHASE0_MATRIX,
    build_approved_manifest,
    compute_code_provenance_sha256,
    compute_spec_sha256,
)


def validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or RUN_ID_RE.fullmatch(run_id) is None or ".." in run_id:
        raise ValueError(f"Invalid run_id={run_id!r}; must strictly match {RUN_ID_RE.pattern}")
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
        "manifest_file": f"{run_dir}/approved_manifest.json",
        "summary_json": f"{run_dir}/phase0_kill_gate_summary.json",
    }


def _load_scheduler():
    if str(SCHEDULEURM_SKILL) not in sys.path:
        sys.path.insert(0, str(SCHEDULEURM_SKILL))
    import scheduler  # type: ignore

    return scheduler


def _get_paper3_branch_sha() -> str:
    proc = subprocess.run(
        ["git", "-C", str(KG_OP_ROOT), "rev-parse", "paper3/latent-stalactite-bo"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return "UNCOMMITTED_WORKTREE"


def _compute_branch_tree_digests(git_sha: str) -> tuple[str, str]:
    """Compute exact (code_sha256, spec_sha256) directly from committed `git_sha` tree bytes."""
    code_h = hashlib.sha256()
    ls_proc = subprocess.run(
        ["git", "-C", str(KG_OP_ROOT), "ls-tree", "-r", "--name-only", git_sha,
         "Latent_Stalactite_BO/src", "Latent_Stalactite_BO/experiments"],
        capture_output=True,
        text=True,
        check=True,
    )
    py_paths = sorted(p for p in ls_proc.stdout.splitlines() if p.endswith(".py") and "__pycache__" not in p)
    for git_rel in py_paths:
        rel = git_rel.removeprefix("Latent_Stalactite_BO/")
        blob = subprocess.run(
            ["git", "-C", str(KG_OP_ROOT), "show", f"{git_sha}:{git_rel}"],
            capture_output=True,
            check=True,
        ).stdout
        code_h.update(rel.encode("utf-8"))
        code_h.update(b"\0")
        code_h.update(blob)
        code_h.update(b"\0")

    spec_h = hashlib.sha256()
    for rel in ("docs/01_kill_gate_spec.md", "workflow/ROADMAP.md"):
        git_rel = f"Latent_Stalactite_BO/{rel}"
        blob_p = subprocess.run(
            ["git", "-C", str(KG_OP_ROOT), "show", f"{git_sha}:{git_rel}"],
            capture_output=True,
            check=False,
        )
        if blob_p.returncode == 0:
            spec_h.update(rel.encode("utf-8"))
            spec_h.update(b"\0")
            spec_h.update(blob_p.stdout)
            spec_h.update(b"\0")
    return code_h.hexdigest(), spec_h.hexdigest()


def _paper12_stat(sched_mod) -> str:
    cmd = (
        "set -euo pipefail; "
        f"for p in {shlex.quote(PAPER1_REMOTE)} {shlex.quote(PAPER2_REMOTE)}; do "
        'if [ -e "$p" ]; then stat -c \'%Y %n\' "$p"; else echo "ABSENT $p"; fi; done'
    )
    _, out, _ = sched_mod.run_on("node001", cmd, timeout=20, check=True)
    return out.strip()


def stage_immutable_run_snapshot(run_id: str, n_seeds: int = 10) -> dict:
    """Atomically claim run_dir, stage immutable snapshot + manifest, and verify remote hashes."""
    paths = resolve_run_paths(run_id)
    sched = _load_scheduler()
    pre = _paper12_stat(sched)

    # Compute local provenance digests BEFORE copying AND assert exact match to committed branch SHA!
    local_code_sha = compute_code_provenance_sha256(P3_ROOT)
    local_spec_sha = compute_spec_sha256(P3_ROOT)
    git_sha = _get_paper3_branch_sha()
    if git_sha == "UNCOMMITTED_WORKTREE":
        raise RuntimeError("Refusing to stage cluster run without committed paper3/latent-stalactite-bo branch")
    branch_code_sha, branch_spec_sha = _compute_branch_tree_digests(git_sha)
    if local_code_sha != branch_code_sha or local_spec_sha != branch_spec_sha:
        raise RuntimeError(
            "Local worktree differs from committed paper3/latent-stalactite-bo SHA "
            f"{git_sha}! Commit & push before staging. "
            f"local=({local_code_sha[:12]},{local_spec_sha[:12]}) "
            f"branch=({branch_code_sha[:12]},{branch_spec_sha[:12]})"
        )
    manifest = build_approved_manifest(
        run_id=paths["run_id"],
        git_commit=git_sha,
        n_seeds=n_seeds,
        budget_contract=DEFAULT_BUDGET_CONTRACT,
        root_dir=P3_ROOT,
    )
    manifest["staged_utc"] = datetime.now(timezone.utc).isoformat()

    # Atomic POSIX mkdir ownership claim on run_dir (prevents concurrent same-ID races!)
    claim_cmd = (
        f"set -euo pipefail; mkdir -p {shlex.quote(REMOTE_P3_ROOT)} && "
        f"mkdir {shlex.quote(paths['run_dir'])} && "
        f"mkdir {shlex.quote(paths['repo_snapshot'])} {shlex.quote(paths['shards_dir'])}"
    )
    rc, _, err = sched.run_on("node001", claim_cmd, timeout=20, check=False)
    if rc != 0:
        raise RuntimeError(
            f"Atomic claim of {paths['run_dir']} failed (run_id may already exist!): rc={rc} err={err}"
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
        "workflow/03_diagnosis/",
        "--exclude",
        "workflow/04_revise/",
        "--exclude",
        "reviews/",
        "--exclude",
        "results/",
        f"{P3_ROOT}/",
        f"{REMOTE_HOST}:{paths['repo_snapshot']}/",
    ]
    subprocess.run(rsync_cmd, check=True)

    items: List[dict] = [
        {"domain": dom, "regime": reg, "seed": s}
        for dom, reg in PHASE0_MATRIX
        for s in range(n_seeds)
    ]
    jobs_payload = "\n".join(json.dumps(it) for it in items) + "\n"
    manifest["jobs_sha256"] = hashlib.sha256(jobs_payload.encode("utf-8")).hexdigest()

    with tempfile.TemporaryDirectory() as td:
        jf = Path(td) / "jobs.jsonl"
        mf = Path(td) / "approved_manifest.json"
        jf.write_text(jobs_payload, encoding="utf-8")
        mf.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for local_f, rem_p in ((jf, paths["jobs_file"]), (mf, paths["manifest_file"])):
            subprocess.run(
                [*transport, "--", "rsync", "-az", "-e", shlex.join(SSH_CMD), str(local_f), f"{REMOTE_HOST}:{rem_p}"],
                check=True,
            )

    # Re-verify remote snapshot code_sha256 & spec_sha256 + lock snapshot read-only (chmod a-w)!
    verify_cmd = (
        f"set -euo pipefail; cd {shlex.quote(paths['repo_snapshot'])} && "
        f"PYTHONPATH={shlex.quote(paths['repo_snapshot'])} {REMOTE_PYTHON} -c "
        "'import json; from pathlib import Path; "
        "from experiments.run_phase0_kill_gate import compute_code_provenance_sha256, compute_spec_sha256; "
        "print(json.dumps({\"code_sha256\": compute_code_provenance_sha256(), \"spec_sha256\": compute_spec_sha256()}))' && "
        f"chmod -R a-w {shlex.quote(paths['repo_snapshot'])} {shlex.quote(paths['jobs_file'])} {shlex.quote(paths['manifest_file'])}"
    )
    _, ver_out, _ = sched.run_on("node001", verify_cmd, timeout=30, check=True)
    rem_hashes = json.loads(ver_out.strip().splitlines()[-1])
    if rem_hashes["code_sha256"] != local_code_sha or rem_hashes["spec_sha256"] != local_spec_sha:
        raise RuntimeError(
            f"Remote hash mismatch! local=({local_code_sha},{local_spec_sha}) remote={rem_hashes}"
        )

    post = _paper12_stat(sched)
    if pre != post:
        raise RuntimeError(f"Isolation violation! Remote stat changed:\nPRE={pre}\nPOST={post}")
    print(
        f"[STAGED-IMMUTABLE-VERIFIED] {paths['repo_snapshot']} code_sha={local_code_sha[:16]} "
        f"spec_sha={local_spec_sha[:16]} items={len(items)} (chmod a-w, Paper 1/2 stat unchanged)",
        flush=True,
    )
    return paths


def submit_phase0_batch(
    run_id: str,
    n_seeds: int = 10,
    ram_mb: int = 16384,
    dry_run: bool = False,
    use_total_cores: bool = False,
) -> None:
    """Submit Phase 0 Kill-Gate via `scheduler.py submit-cpu-batch` (strictly read-only on dry-run)."""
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
    if use_total_cores:
        submit_cmd.append("--use-total-cores")
    if dry_run:
        submit_cmd.append("--dry-run")

    proc = subprocess.run(submit_cmd, check=True, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr, flush=True)
    if not dry_run:
        task_ids = re.findall(r"(?m)^submitted\s+(t\d+)\b", proc.stdout or "")
        if not task_ids:
            raise RuntimeError(
                f"submit-cpu-batch succeeded but no task IDs were parsed from output:\n{proc.stdout}"
            )
        disp_cmd = ["python3", str(SCHEDULER_PY), "dispatch"]
        for tid in task_ids:
            disp_cmd.extend(["--task-id", tid])
        subprocess.run(disp_cmd, check=True)
        print(
            f"[DISPATCHED-SCOPED] task_ids={task_ids} signature glob: P3_Phase0/{paths['run_id']}/*",
            flush=True,
        )


def collect_and_aggregate(run_id: str, local_out_json: str) -> None:
    """Aggregate shards remotely against the immutable approved_manifest.json and pull summary JSON."""
    paths = resolve_run_paths(run_id)
    sched = _load_scheduler()
    agg_cmd = (
        f"set -euo pipefail; cd {shlex.quote(paths['repo_snapshot'])} && "
        f"env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        f"PYTHONPATH={shlex.quote(paths['repo_snapshot'])} {REMOTE_PYTHON} "
        f"-m experiments.run_phase0_kill_gate aggregate "
        f"--shards-dir {shlex.quote(paths['shards_dir'])} "
        f"--manifest-json {shlex.quote(paths['manifest_file'])} "
        f"--out-json {shlex.quote(paths['summary_json'])}"
    )
    rc, out, err = sched.run_on("node001", agg_cmd, timeout=180)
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
    p_sub.add_argument(
        "--use-total-cores",
        action="store_true",
        help="Plan floating shards from physical cores (for queueing when live free_cpu==0).",
    )

    p_col = sub.add_parser("collect")
    p_col.add_argument("--run-id", default="phase0_kill_gate_v1")
    p_col.add_argument(
        "--out-json", default=str(P3_ROOT / "experiments" / "phase0_kill_gate_summary.json")
    )

    args = parser.parse_args()
    if args.cmd == "submit":
        submit_phase0_batch(
            args.run_id,
            n_seeds=args.n_seeds,
            ram_mb=args.ram_mb,
            dry_run=args.dry_run,
            use_total_cores=args.use_total_cores,
        )
    else:
        collect_and_aggregate(args.run_id, args.out_json)


if __name__ == "__main__":
    main()
