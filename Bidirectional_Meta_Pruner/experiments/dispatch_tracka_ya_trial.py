"""Cluster Sync, Zero-Resolve Derived v1p1 Re-Aggregation, and Bounded YA Trial Dispatcher.

Strictly respects exclusive Round-4 Track A ownership and Paper 1 isolation:
- Syncs ONLY Round-4 Track A owned Python files (never clobbering concurrent Track B/C files).
- Remote NFS workdir: `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round4_tracka_ya`
- Read-only access ONLY to immutable `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/phase1a_tracka_v1`
- Uses `scheduleurm/skill/scheduler.py submit-cpu-batch` on `node001..node006`, `vram=0`,
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""`,
  cluster venv `/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python`.
- Downloads ONLY compact JSONs:
    - `experiments/phase1a_tracka_summary_derived_v1p1.json`
    - `experiments/phase1a_tracka_ya_trial_summary.json`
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
from typing import Any, List

BMP_ROOT = Path(__file__).resolve().parents[1]
KG_OP_ROOT = BMP_ROOT.parent
SCHEDULEURM_SKILL = KG_OP_ROOT.parent / "scheduleurm" / "skill"
SCHEDULER_PY = SCHEDULEURM_SKILL / "scheduler.py"
TRANSPORT_PY = SCHEDULEURM_SKILL / "transport_exec.py"

REMOTE_HOST = "zhengliang01@202.197.46.16"
SSH_CMD = ["ssh", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-J", "jtl110gpu"]

REMOTE_BMP_ROOT = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster"
REMOTE_REPO_DIR = f"{REMOTE_BMP_ROOT}/Bidirectional_Meta_Pruner"
REMOTE_V1_DIR = f"{REMOTE_BMP_ROOT}/phase1a_tracka_v1"
REMOTE_YA_WORK_DIR = f"{REMOTE_BMP_ROOT}/round4_tracka_ya"
REMOTE_BASE_LIBDIR = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-py310/lib"
REMOTE_BMP_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python"

PAPER1_ENV_PATH = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-mainline-py310-20261017"
PAPER1_WORK_PATH = "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster"
EXPLICIT_NODES = ("node001", "node002", "node003", "node004", "node005", "node006")

OWNED_SYNC_FILES = (
    "src/stalactite/calibration.py",
    "src/stalactite/explicit_cuts.py",
    "src/benchmarks/track_a_phase1a_adapter.py",
    "experiments/run_phase1a_tracka_cluster.py",
    "experiments/run_tracka_ya_trial.py",
    "experiments/dispatch_tracka_ya_trial.py",
)

STAGE1_N_ITEMS = 101
STAGE2_N_ITEMS = 2
STAGE3_N_ITEMS = 16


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
    ]


def cmd_sync_owned(args: argparse.Namespace) -> int:
    """Sync ONLY Round-4 Track A owned Python files to remote repo and verify imports."""
    scheduler = _load_scheduler_module()
    pre_stat = _paper1_stat(scheduler, args.probe_node)

    for rel in OWNED_SYNC_FILES:
        if not (BMP_ROOT / rel).exists():
            raise FileNotFoundError(f"Missing owned file to sync: {BMP_ROOT / rel}")

    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + [
            "--",
            "ssh",
            "-n",
            *SSH_CMD[1:],
            REMOTE_HOST,
            shlex.join(["mkdir", "-p", REMOTE_YA_WORK_DIR, f"{REMOTE_REPO_DIR}/experiments"]),
        ],
        check=True,
    )

    listing = "\n".join(OWNED_SYNC_FILES) + "\n"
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
        input=listing,
        text=True,
        check=True,
    )

    src_commit = _get_local_git_commit()
    prov_payload = {
        "source_commit": src_commit,
        "synced_utc": datetime.now(timezone.utc).isoformat(),
        "owned_files_sha256": {
            rel: hashlib.sha256((BMP_ROOT / rel).read_bytes()).hexdigest()
            for rel in OWNED_SYNC_FILES
        },
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(prov_payload, tf, indent=2)
        tf.write("\n")
        tmp_prov = Path(tf.name)
    try:
        subprocess.run(
            transport
            + [
                "--",
                "rsync",
                "-a",
                "-e",
                shlex.join(SSH_CMD),
                str(tmp_prov),
                f"{REMOTE_HOST}:{REMOTE_YA_WORK_DIR}/.ya_code_provenance.json",
            ],
            check=True,
        )
    finally:
        tmp_prov.unlink(missing_ok=True)

    verify_py = (
        "import json, socket, torch, highspy; "
        "torch.set_num_threads(1); "
        "from src.stalactite.explicit_cuts import BinaryAggregateCutDomain, compute_domain_signature_hash; "
        "from src.stalactite.calibration import derive_public_facility_pairs, compute_binary_aggregate_score, compute_combined_stat_quality_gap; "
        "from src.benchmarks.track_a_phase1a_adapter import SharedCRNProposalStream, build_ya_trial_manifest, find_binary_aggregate_witness; "
        "import experiments.run_tracka_ya_trial as ya; "
        "assert len(build_ya_trial_manifest()) == 101; "
        "print(json.dumps({'node': socket.gethostname().split('.')[0], 'torch_threads': torch.get_num_threads(), 'ok': True}))"
    )
    node_checks = {}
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
                "action": "sync-owned",
                "status": "passed",
                "source_commit": src_commit,
                "n_files_synced": len(OWNED_SYNC_FILES),
                "node_checks": node_checks,
                "paper1_untouched": True,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def cmd_run_derived_v1p1(args: argparse.Namespace) -> int:
    """Run ZERO-RESOLVE derived v1p1 re-aggregation on remote NFS & download ONLY compact JSON."""
    scheduler = _load_scheduler_module()
    pre_stat = _paper1_stat(scheduler, args.probe_node)
    src_commit = _get_local_git_commit()

    remote_out = f"{REMOTE_YA_WORK_DIR}/phase1a_tracka_summary_derived_v1p1.json"
    local_out = (BMP_ROOT / "experiments" / "phase1a_tracka_summary_derived_v1p1.json").resolve()

    cmd_parts = _remote_env_prefix() + [
        f"PYTHONPATH={REMOTE_REPO_DIR}",
        REMOTE_BMP_PYTHON,
        "-u",
        f"{REMOTE_REPO_DIR}/experiments/run_phase1a_tracka_cluster.py",
        "derived-reaggregate",
        "--source-work-dir",
        REMOTE_V1_DIR,
        "--summary-out",
        remote_out,
        "--source-commit",
        src_commit,
    ]
    _, out, _ = scheduler.run_on(args.probe_node, shlex.join(cmd_parts), timeout=240, check=True)
    print(out, end="", flush=True)

    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + [
            "--",
            "rsync",
            "-a",
            "-e",
            shlex.join(SSH_CMD),
            f"{REMOTE_HOST}:{remote_out}",
            str(local_out),
        ],
        check=True,
    )

    parsed = json.loads(local_out.read_text(encoding="utf-8"))
    n_bytes = local_out.stat().st_size
    sha = hashlib.sha256(local_out.read_bytes()).hexdigest()
    post_stat = _paper1_stat(scheduler, args.probe_node)
    if pre_stat != post_stat:
        raise AssertionError("Paper 1 stat changed!")

    print(
        json.dumps(
            {
                "action": "run-derived-v1p1",
                "status": "passed",
                "local_path": str(local_out),
                "bytes": n_bytes,
                "sha256": sha,
                "source_raw_summary_sha256": parsed["derived_provenance"]["source_raw_summary_sha256"],
                "total_core_hours": parsed["actual_execution_unit_ledger"]["total_core_hours"],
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
    cmd_template = shlex.join(cmd_parts)
    sub_cmd = [
        sys.executable,
        str(SCHEDULER_PY),
        "submit-cpu-batch",
        "--items",
        str(items),
        "--cmd-template",
        cmd_template,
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
    src_commit = _get_local_git_commit()
    cmd_parts = _remote_env_prefix() + [
        "PYTHONPATH=.",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_tracka_ya_trial.py",
        "stage1-shard",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        REMOTE_YA_WORK_DIR,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
        "--ref-time-limit",
        str(args.ref_time_limit),
        "--mip-rel-gap",
        str(args.mip_rel_gap),
    ]
    return _submit_batch(
        items=STAGE1_N_ITEMS,
        cmd_parts=cmd_parts,
        signature=f"BMP_paper2/{args.run_id}/stage1/{{start}}-{{end}}",
        description=f"BMP R4 YA Stage1 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_submit_stage2(args: argparse.Namespace) -> int:
    src_commit = _get_local_git_commit()
    cmd_parts = _remote_env_prefix() + [
        "PYTHONPATH=.",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_tracka_ya_trial.py",
        "stage2-cal",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        REMOTE_YA_WORK_DIR,
        "--source-v1-dir",
        REMOTE_V1_DIR,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
        "--ref-time-limit",
        str(args.ref_time_limit),
        "--mip-rel-gap",
        str(args.mip_rel_gap),
        "--delta-cut",
        str(args.delta_cut),
        "--beta-cal",
        str(args.beta_cal),
        "--short-mip-time-limit",
        str(args.short_mip_time_limit),
        "--adaptive-batch-budget-sec",
        str(args.adaptive_batch_budget_sec),
    ]
    return _submit_batch(
        items=STAGE2_N_ITEMS,
        cmd_parts=cmd_parts,
        signature=f"BMP_paper2/{args.run_id}/stage2/{{start}}-{{end}}",
        description=f"BMP R4 YA Stage2 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_submit_stage3(args: argparse.Namespace) -> int:
    src_commit = _get_local_git_commit()
    cmd_parts = _remote_env_prefix() + [
        "PYTHONPATH=.",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_tracka_ya_trial.py",
        "stage3-shard",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        REMOTE_YA_WORK_DIR,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
        "--ref-time-limit",
        str(args.ref_time_limit),
        "--arm-time-limit",
        str(args.arm_time_limit),
        "--mip-rel-gap",
        str(args.mip_rel_gap),
        "--delta-cut",
        str(args.delta_cut),
        "--beta-cal",
        str(args.beta_cal),
        "--short-mip-time-limit",
        str(args.short_mip_time_limit),
        "--adaptive-batch-budget-sec",
        str(args.adaptive_batch_budget_sec),
        "--k-samples",
        str(args.k_samples),
    ]
    return _submit_batch(
        items=STAGE3_N_ITEMS,
        cmd_parts=cmd_parts,
        signature=f"BMP_paper2/{args.run_id}/stage3/{{start}}-{{end}}",
        description=f"BMP R4 YA Stage3 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_collect_summary(args: argparse.Namespace) -> int:
    """Aggregate round4_tracka_ya on remote NFS and download ONLY compact JSON summary."""
    scheduler = _load_scheduler_module()
    pre_stat = _paper1_stat(scheduler, args.probe_node)
    src_commit = _get_local_git_commit()

    remote_out = f"{REMOTE_YA_WORK_DIR}/phase1a_tracka_ya_trial_summary.json"
    local_out = (BMP_ROOT / "experiments" / "phase1a_tracka_ya_trial_summary.json").resolve()

    agg_parts = _remote_env_prefix() + [
        f"PYTHONPATH={REMOTE_REPO_DIR}",
        REMOTE_BMP_PYTHON,
        "-u",
        f"{REMOTE_REPO_DIR}/experiments/run_tracka_ya_trial.py",
        "aggregate",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        REMOTE_YA_WORK_DIR,
        "--summary-out",
        remote_out,
        "--ref-time-limit",
        str(args.ref_time_limit),
        "--arm-time-limit",
        str(args.arm_time_limit),
        "--mip-rel-gap",
        str(args.mip_rel_gap),
        "--delta-cut",
        str(args.delta_cut),
        "--beta-cal",
        str(args.beta_cal),
        "--short-mip-time-limit",
        str(args.short_mip_time_limit),
        "--adaptive-batch-budget-sec",
        str(args.adaptive_batch_budget_sec),
        "--k-samples",
        str(args.k_samples),
    ]
    _, out, _ = scheduler.run_on(args.probe_node, shlex.join(agg_parts), timeout=180, check=True)
    print(out, end="", flush=True)

    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + [
            "--",
            "rsync",
            "-a",
            "-e",
            shlex.join(SSH_CMD),
            f"{REMOTE_HOST}:{remote_out}",
            str(local_out),
        ],
        check=True,
    )

    parsed = json.loads(local_out.read_text(encoding="utf-8"))
    n_bytes = local_out.stat().st_size
    sha = hashlib.sha256(local_out.read_bytes()).hexdigest()
    post_stat = _paper1_stat(scheduler, args.probe_node)
    if pre_stat != post_stat:
        raise AssertionError("Paper 1 stat changed!")

    print(
        json.dumps(
            {
                "action": "collect-summary",
                "status": "passed",
                "local_path": str(local_out),
                "bytes": n_bytes,
                "sha256": sha,
                "total_core_hours": parsed["compute_ledger"]["total_core_hours"],
                "within_core_hour_cap": parsed["compute_ledger"]["within_core_hour_cap"],
                "all_governance_ok": parsed["governance_audit"]["all_governance_ok"],
                "paper1_untouched": True,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def _add_ya_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-id", default="round4_tracka_ya_v1")
    p.add_argument("--ref-time-limit", type=float, default=60.0)
    p.add_argument("--arm-time-limit", type=float, default=30.0)
    p.add_argument("--mip-rel-gap", type=float, default=1e-4)
    p.add_argument("--delta-cut", type=float, default=0.05)
    p.add_argument("--beta-cal", type=float, default=0.05)
    p.add_argument("--short-mip-time-limit", type=float, default=2.0)
    p.add_argument("--adaptive-batch-budget-sec", type=float, default=40.0)
    p.add_argument("--k-samples", type=int, default=16)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    ps = sub.add_parser("sync-owned")
    ps.add_argument("--probe-node", default="node002")

    pd = sub.add_parser("run-derived-v1p1")
    pd.add_argument("--probe-node", default="node002")

    p1 = sub.add_parser("submit-stage1")
    _add_ya_args(p1)
    p1.add_argument("--ram-mb", type=int, default=16384)
    p1.add_argument("--dry-run", action="store_true")
    p1.add_argument("--dispatch-now", action="store_true")

    p2 = sub.add_parser("submit-stage2")
    _add_ya_args(p2)
    p2.add_argument("--ram-mb", type=int, default=16384)
    p2.add_argument("--dry-run", action="store_true")
    p2.add_argument("--dispatch-now", action="store_true")

    p3 = sub.add_parser("submit-stage3")
    _add_ya_args(p3)
    p3.add_argument("--ram-mb", type=int, default=16384)
    p3.add_argument("--dry-run", action="store_true")
    p3.add_argument("--dispatch-now", action="store_true")

    pc = sub.add_parser("collect-summary")
    _add_ya_args(pc)
    pc.add_argument("--probe-node", default="node002")

    args = parser.parse_args()
    if args.action == "sync-owned":
        return cmd_sync_owned(args)
    if args.action == "run-derived-v1p1":
        return cmd_run_derived_v1p1(args)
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
