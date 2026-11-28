"""Cluster Sync, Read-Only Paper 1 Vendor Staging, 3-Stage Dispatch & Compact Summary Collector for Track B.

Strictly isolates Track B inside its exclusive remote NFS workdir:
  `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round4_trackb_residual`
  - Read-only Paper 1 copy: `<workdir>/vendor_p1_readonly/v2_or`
  - Isolated BMP code copy: `<workdir>/repo_bmp` (never collides with Track A/C workers!)
  - Remote Python venv: `/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python`

NEVER modifies `/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster` or Paper 1 conda env,
and proves both `stat` timestamps are unchanged before & after sync and summary collection.
Downloads ONLY compact `experiments/phase1a_trackb_residual_summary.json` (`< 1 MB`, zero NaNs).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from typing import Any, Dict, List


BMP_ROOT = Path(__file__).resolve().parents[1]
KG_OP_ROOT = BMP_ROOT.parent
P1_V2_OR_LOCAL = KG_OP_ROOT / "SC-OLH-KG" / "v2_or"
SCHEDULEURM_SKILL = KG_OP_ROOT.parent / "scheduleurm" / "skill"
SCHEDULER_PY = SCHEDULEURM_SKILL / "scheduler.py"
TRANSPORT_PY = SCHEDULEURM_SKILL / "transport_exec.py"

REMOTE_HOST = "zhengliang01@202.197.46.16"
SSH_CMD = ["ssh", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-J", "jtl110gpu"]

REMOTE_TRACKB_WORKDIR = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round4_trackb_residual"
REMOTE_REPO_DIR = f"{REMOTE_TRACKB_WORKDIR}/repo_bmp"
REMOTE_VENDOR_P1_PARENT = f"{REMOTE_TRACKB_WORKDIR}/vendor_p1_readonly"
REMOTE_BASE_LIBDIR = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-py310/lib"
REMOTE_BMP_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python"

PAPER1_ENV_PATH = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-mainline-py310-20261017"
PAPER1_WORK_PATH = "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster"
EXPLICIT_NODES = ("node001", "node002", "node003", "node004", "node005", "node006")

STAGE1_N_ITEMS = 120
STAGE2_N_ITEMS = 2
STAGE3_N_ITEMS = 48


def _load_scheduler_module():
    if str(SCHEDULEURM_SKILL) not in sys.path:
        sys.path.insert(0, str(SCHEDULEURM_SKILL))
    import scheduler  # type: ignore

    return scheduler


def _get_local_git_commit() -> str:
    proc = subprocess.run(
        ["git", "-C", str(KG_OP_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _paper1_stat(scheduler_mod: Any, probe_node: str) -> str:
    _, out, _ = scheduler_mod.run_on(
        probe_node,
        f"stat -c '%Y %n' {shlex.quote(PAPER1_ENV_PATH)} {shlex.quote(PAPER1_WORK_PATH)}",
        timeout=20,
        check=True,
    )
    return out.strip()


def _remote_env_prefix() -> List[str]:
    return [
        "env",
        "CUDA_VISIBLE_DEVICES=",
        "OMP_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "NUMEXPR_NUM_THREADS=1",
        f"LD_LIBRARY_PATH={REMOTE_BASE_LIBDIR}",
        f"BMP_PAPER1_V2_OR_PARENT={REMOTE_VENDOR_P1_PARENT}",
    ]


def _collect_bmp_sync_files() -> List[str]:
    rel_files: List[str] = []
    # Core BMP packages + Track B files only (clean minimal surface)
    for sub in ("src/core", "src/stalactite", "src/stalagmite", "src/rendezvous"):
        base = BMP_ROOT / sub
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" not in p.parts:
                rel_files.append(p.relative_to(BMP_ROOT).as_posix())
    for extra in (
        "src/__init__.py",
        "src/benchmarks/__init__.py",
        "src/benchmarks/track_b_paper1_residual.py",
        "experiments/run_phase1a_trackb_cluster.py",
    ):
        if (BMP_ROOT / extra).is_file():
            rel_files.append(extra)
    return sorted(set(rel_files))


def _collect_p1_readonly_files() -> List[str]:
    rel_files: List[str] = []
    for p in sorted(P1_V2_OR_LOCAL.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.suffix in (".py", ".json"):
            rel_files.append(p.relative_to(P1_V2_OR_LOCAL.parent).as_posix())
    # Include tiny read-only `data/opsd.py` imported at module load by `v2_or/simulators/__init__.py`
    for extra in ("data/__init__.py", "data/opsd.py"):
        if (P1_V2_OR_LOCAL.parent / extra).is_file():
            rel_files.append(extra)
    return sorted(set(rel_files))


def cmd_sync(args: argparse.Namespace) -> int:
    """Sync Track B BMP code + read-only Paper 1 `v2_or` copy into exclusive workdir & verify 6 nodes."""
    scheduler = _load_scheduler_module()
    pre_stat = _paper1_stat(scheduler, args.probe_node)

    bmp_files = _collect_bmp_sync_files()
    p1_files = _collect_p1_readonly_files()

    bmp_dirs = sorted({f"{REMOTE_REPO_DIR}/{Path(f).parent.as_posix()}" for f in bmp_files})
    p1_dirs = sorted({f"{REMOTE_VENDOR_P1_PARENT}/{Path(f).parent.as_posix()}" for f in p1_files})
    all_dirs = sorted(set(bmp_dirs + p1_dirs + [f"{REMOTE_TRACKB_WORKDIR}/run_data"]))

    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + [
            "--",
            "ssh",
            "-n",
            *SSH_CMD[1:],
            REMOTE_HOST,
            shlex.join(["mkdir", "-p", *all_dirs]),
        ],
        check=True,
    )

    # 1. Sync isolated BMP Track B code
    subprocess.run(
        transport
        + [
            "--bulk",
            "--",
            "rsync",
            "-a",
            "--files-from=-",
            "-e",
            shlex.join(SSH_CMD),
            f"{BMP_ROOT}/",
            f"{REMOTE_HOST}:{REMOTE_REPO_DIR}/",
        ],
        input="\n".join(bmp_files) + "\n",
        text=True,
        check=True,
    )

    # 2. Sync read-only Paper 1 v2_or copy into vendor_p1_readonly/v2_or
    subprocess.run(
        transport
        + [
            "--bulk",
            "--",
            "rsync",
            "-a",
            "--files-from=-",
            "-e",
            shlex.join(SSH_CMD),
            f"{P1_V2_OR_LOCAL.parent}/",
            f"{REMOTE_HOST}:{REMOTE_VENDOR_P1_PARENT}/",
        ],
        input="\n".join(p1_files) + "\n",
        text=True,
        check=True,
    )

    # 3. Verify imports & Paper 1 exclusion audit across all 6 nodes
    verify_py = (
        "import json, os, socket, torch; "
        "torch.set_num_threads(1); "
        "from src.benchmarks.track_b_paper1_residual import "
        "scan_paper1_manifests_exclusion, build_trackb_task_pools, extract_public_context; "
        "import experiments.run_phase1a_trackb_cluster as runner; "
        "src, id_t, ood_t, excl = build_trackb_task_pools(); "
        "assert excl['exclusion_audit_passed'] and excl['n_paper1_manifests_scanned'] >= 16; "
        "assert excl['task_hash_overlap_with_paper1_count'] == 0; "
        "ctx = extract_public_context(id_t[0]); "
        "assert ctx.dim == 16 and torch.get_num_threads() == 1; "
        "print(json.dumps({'node': socket.gethostname().split('.')[0], "
        "'manifests': excl['n_paper1_manifests_scanned'], "
        "'v2_or_sha': excl['v2_or_code_sha256'][:12], "
        "'torch_threads': torch.get_num_threads()}))"
    )
    node_checks: Dict[str, Any] = {}
    for node in EXPLICIT_NODES:
        cmd = shlex.join(
            _remote_env_prefix()
            + [f"PYTHONPATH={REMOTE_REPO_DIR}", REMOTE_BMP_PYTHON, "-c", verify_py]
        )
        _, out, _ = scheduler.run_on(node, cmd, timeout=45, check=True)
        node_checks[node] = json.loads(out.strip().splitlines()[-1])

    post_stat = _paper1_stat(scheduler, args.probe_node)
    if pre_stat != post_stat:
        raise AssertionError(f"Paper 1 stat changed! pre={pre_stat!r} post={post_stat!r}")

    print(
        json.dumps(
            {
                "action": "sync",
                "status": "passed",
                "source_commit": _get_local_git_commit(),
                "n_bmp_files": len(bmp_files),
                "n_p1_readonly_files": len(p1_files),
                "remote_workdir": REMOTE_TRACKB_WORKDIR,
                "node_checks": node_checks,
                "paper1_untouched": True,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def _submit_batch(
    *,
    items: int,
    cmd_parts: List[str],
    signature: str,
    description: str,
    ram_mb: int,
    dry_run: bool,
    dispatch_now: bool,
) -> int:
    sub_cmd = [
        sys.executable,
        str(SCHEDULER_PY),
        "submit-cpu-batch",
        "--items",
        str(items),
        "--cmd-template",
        shlex.join(cmd_parts),
        "--cwd",
        REMOTE_REPO_DIR,
        "--nodes",
        ",".join(EXPLICIT_NODES),
        "--signature",
        signature,
        "--description",
        description,
        "--ram-mb",
        str(ram_mb),
        "--project",
        "KG_op",
        "--skip-launch-staging",
        "--env-spec",
        "none",
        "--json",
    ]
    if dry_run:
        sub_cmd.append("--dry-run")

    proc = subprocess.run(sub_cmd, text=True, capture_output=True)
    print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr, flush=True)
    if proc.returncode != 0:
        return proc.returncode

    if not dry_run and dispatch_now:
        disp = subprocess.run(
            [sys.executable, str(SCHEDULER_PY), "dispatch"],
            text=True,
            capture_output=True,
        )
        print(disp.stdout, end="", flush=True)
        if disp.stderr:
            print(disp.stderr, end="", file=sys.stderr, flush=True)
        return disp.returncode
    return 0


def cmd_submit_stage1(args: argparse.Namespace) -> int:
    run_data = f"{REMOTE_TRACKB_WORKDIR}/run_data/{args.run_id}"
    cmd_parts = _remote_env_prefix() + [
        f"PYTHONPATH={REMOTE_REPO_DIR}",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_phase1a_trackb_cluster.py",
        "stage1-archive",
        "--work-dir",
        run_data,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
        "--per-solver-budget",
        str(args.per_solver_budget),
        "--reps-per-eval",
        str(args.reps_per_eval),
    ]
    return _submit_batch(
        items=STAGE1_N_ITEMS,
        cmd_parts=cmd_parts,
        signature=f"BMP_trackb/{args.run_id}/stage1/{{start}}-{{end}}",
        description=f"BMP TrackB Stage1 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_submit_stage2(args: argparse.Namespace) -> int:
    run_data = f"{REMOTE_TRACKB_WORKDIR}/run_data/{args.run_id}"
    cmd_parts = _remote_env_prefix() + [
        f"PYTHONPATH={REMOTE_REPO_DIR}",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_phase1a_trackb_cluster.py",
        "stage2-fit-cal",
        "--work-dir",
        run_data,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
        "--delta-cut",
        str(args.delta_cut),
    ]
    return _submit_batch(
        items=STAGE2_N_ITEMS,
        cmd_parts=cmd_parts,
        signature=f"BMP_trackb/{args.run_id}/stage2/{{start}}-{{end}}",
        description=f"BMP TrackB Stage2 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_submit_stage3(args: argparse.Namespace) -> int:
    run_data = f"{REMOTE_TRACKB_WORKDIR}/run_data/{args.run_id}"
    cmd_parts = _remote_env_prefix() + [
        f"PYTHONPATH={REMOTE_REPO_DIR}",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_phase1a_trackb_cluster.py",
        "stage3-eval",
        "--work-dir",
        run_data,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
        "--n0-init",
        str(args.n0_init),
        "--n-online-steps",
        str(args.n_online_steps),
        "--batch-reps",
        str(args.batch_reps),
        "--n-audit-eval",
        str(args.n_audit_eval),
        "--delta-cut",
        str(args.delta_cut),
        "--delta-verify",
        str(args.delta_verify),
    ]
    return _submit_batch(
        items=STAGE3_N_ITEMS,
        cmd_parts=cmd_parts,
        signature=f"BMP_trackb/{args.run_id}/stage3/{{start}}-{{end}}",
        description=f"BMP TrackB Stage3 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_collect_summary(args: argparse.Namespace) -> int:
    """Aggregate on server NFS and download ONLY compact `phase1a_trackb_residual_summary.json`."""
    scheduler = _load_scheduler_module()
    pre_stat = _paper1_stat(scheduler, args.probe_node)

    run_data = f"{REMOTE_TRACKB_WORKDIR}/run_data/{args.run_id}"
    remote_summary = f"{run_data}/phase1a_trackb_residual_summary.json"
    local_out = (BMP_ROOT / "experiments" / "phase1a_trackb_residual_summary.json").resolve()

    agg_parts = _remote_env_prefix() + [
        f"PYTHONPATH={REMOTE_REPO_DIR}",
        REMOTE_BMP_PYTHON,
        "-u",
        f"{REMOTE_REPO_DIR}/experiments/run_phase1a_trackb_cluster.py",
        "aggregate",
        "--run-id",
        args.run_id,
        "--source-commit",
        _get_local_git_commit(),
        "--work-dir",
        run_data,
        "--summary-out",
        remote_summary,
        "--per-solver-budget",
        str(args.per_solver_budget),
        "--reps-per-eval",
        str(args.reps_per_eval),
        "--n0-init",
        str(args.n0_init),
        "--n-online-steps",
        str(args.n_online_steps),
        "--batch-reps",
        str(args.batch_reps),
        "--n-audit-eval",
        str(args.n_audit_eval),
        "--delta-cut",
        str(args.delta_cut),
        "--delta-verify",
        str(args.delta_verify),
    ]
    _, agg_out, _ = scheduler.run_on(args.probe_node, shlex.join(agg_parts), timeout=180, check=True)
    print(agg_out, end="", flush=True)

    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + [
            "--",
            "rsync",
            "-a",
            "-e",
            shlex.join(SSH_CMD),
            f"{REMOTE_HOST}:{remote_summary}",
            str(local_out),
        ],
        check=True,
    )

    raw_bytes = local_out.read_bytes()
    # Strict RFC-8259 check: reject NaN/Infinity literals
    parsed = json.loads(
        raw_bytes.decode("utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 constant: {c}")),
    )
    if len(raw_bytes) >= 1024 * 1024:
        raise RuntimeError(f"Summary exceeded 1 MB: {len(raw_bytes)} bytes")

    post_stat = _paper1_stat(scheduler, args.probe_node)
    if pre_stat != post_stat:
        raise AssertionError(f"Paper 1 stat changed! pre={pre_stat!r} post={post_stat!r}")

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    print(
        json.dumps(
            {
                "action": "collect-summary",
                "local_summary": str(local_out),
                "bytes": len(raw_bytes),
                "sha256": sha256_hex,
                "rfc8259_strict_ok": True,
                "all_governance_ok": bool(parsed["governance_audit"]["all_governance_ok"]),
                "total_core_hours": parsed["core_hour_ledger"]["total_core_hours"],
                "paper1_untouched": True,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p_sync = sub.add_parser("sync")
    p_sync.add_argument("--probe-node", default="node002")

    p1 = sub.add_parser("submit-stage1")
    p1.add_argument("--run-id", default="round4_trackb_residual_v1")
    p1.add_argument("--per-solver-budget", type=int, default=40)
    p1.add_argument("--reps-per-eval", type=int, default=4)
    p1.add_argument("--ram-mb", type=int, default=16384)
    p1.add_argument("--dry-run", action="store_true")
    p1.add_argument("--dispatch-now", action="store_true")

    p2 = sub.add_parser("submit-stage2")
    p2.add_argument("--run-id", default="round4_trackb_residual_v1")
    p2.add_argument("--delta-cut", type=float, default=0.05)
    p2.add_argument("--ram-mb", type=int, default=32768)
    p2.add_argument("--dry-run", action="store_true")
    p2.add_argument("--dispatch-now", action="store_true")

    p3 = sub.add_parser("submit-stage3")
    p3.add_argument("--run-id", default="round4_trackb_residual_v2")
    p3.add_argument("--n0-init", type=int, default=8)
    p3.add_argument("--n-online-steps", type=int, default=30)
    p3.add_argument("--batch-reps", type=int, default=2)
    p3.add_argument("--n-audit-eval", type=int, default=4000)
    p3.add_argument("--delta-cut", type=float, default=0.05)
    p3.add_argument("--delta-verify", type=float, default=0.05)
    p3.add_argument("--ram-mb", type=int, default=16384)
    p3.add_argument("--dry-run", action="store_true")
    p3.add_argument("--dispatch-now", action="store_true")

    p_col = sub.add_parser("collect-summary")
    p_col.add_argument("--probe-node", default="node002")
    p_col.add_argument("--run-id", default="round4_trackb_residual_v2")
    p_col.add_argument("--per-solver-budget", type=int, default=40)
    p_col.add_argument("--reps-per-eval", type=int, default=4)
    p_col.add_argument("--n0-init", type=int, default=8)
    p_col.add_argument("--n-online-steps", type=int, default=30)
    p_col.add_argument("--batch-reps", type=int, default=2)
    p_col.add_argument("--n-audit-eval", type=int, default=4000)
    p_col.add_argument("--delta-cut", type=float, default=0.05)
    p_col.add_argument("--delta-verify", type=float, default=0.05)

    args = parser.parse_args()
    if args.action == "sync":
        return cmd_sync(args)
    if args.action == "submit-stage1":
        return cmd_submit_stage1(args)
    if args.action == "submit-stage2":
        return cmd_submit_stage2(args)
    if args.action == "submit-stage3":
        return cmd_submit_stage3(args)
    if args.action == "collect-summary":
        return cmd_collect_summary(args)
    raise ValueError(args.action)


if __name__ == "__main__":
    raise SystemExit(main())
