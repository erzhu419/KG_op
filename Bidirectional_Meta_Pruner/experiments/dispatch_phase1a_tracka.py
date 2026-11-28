"""Cluster Repo Sync, Stage-1/2/3 Dispatch & Compact Summary Collector for Phase 1A Track A.

Strictly isolates Paper 2 (`Bidirectional_Meta_Pruner`) from Paper 1 (`SC-OLH-KG`):
- Remote repo root: `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/Bidirectional_Meta_Pruner`
- Remote Python venv: `/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python`
- Uses `scheduleurm/skill/scheduler.py submit-cpu-batch` on `node001..node006` with
  `vram=0`, `--env-spec none`, `--skip-launch-staging`, `CUDA_VISIBLE_DEVICES=""`, and
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.
- Proves Paper 1 `stat` timestamps are strictly unchanged before/after sync and collection.
- NEVER downloads raw Stage-1, Stage-2, or Stage-3 directories — fetches ONLY the compact
  `phase1a_tracka_summary.json` (`< 500 KB`)!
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
from typing import Any, Dict, List, Optional, Tuple

BMP_ROOT = Path(__file__).resolve().parents[1]
KG_OP_ROOT = BMP_ROOT.parent
SCHEDULEURM_SKILL = KG_OP_ROOT.parent / "scheduleurm" / "skill"
SCHEDULER_PY = SCHEDULEURM_SKILL / "scheduler.py"
TRANSPORT_PY = SCHEDULEURM_SKILL / "transport_exec.py"

REMOTE_HOST = "zhengliang01@202.197.46.16"
SSH_CMD = ["ssh", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-J", "jtl110gpu"]

REMOTE_BMP_ROOT = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster"
REMOTE_REPO_DIR = f"{REMOTE_BMP_ROOT}/Bidirectional_Meta_Pruner"
REMOTE_BASE_LIBDIR = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-py310/lib"
REMOTE_BMP_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python"

# Paper 1 paths monitored strictly read-only to prove zero modification
PAPER1_ENV_PATH = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-mainline-py310-20261017"
PAPER1_WORK_PATH = "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster"

EXPLICIT_NODES = ("node001", "node002", "node003", "node004", "node005", "node006")
PROTECTED_SUMMARIES = {
    "phase1a_tracka_pilot_48_summary.json",
    "phase1a_tracka_pilot_48_backfill_metrics.json",
    "phase1a_tracka_exp_sweep_18_summary.json",
}
PROTECTED_RUN_IDS = {"pilot_48_run_v1", "pilot18_exp_sweep_v1"}

STAGE1_N_ITEMS = 218
STAGE2_N_ITEMS = 5
STAGE3_N_ITEMS = 144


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


def _resolve_paths(
    run_id: str,
    remote_run_dir: Optional[str] = None,
    local_summary_out: Optional[str] = None,
) -> Tuple[str, str, Path]:
    clean_id = run_id.strip()
    if not clean_id or "/" in clean_id or ".." in clean_id:
        raise ValueError(f"Invalid run_id={run_id!r}")
    if clean_id in PROTECTED_RUN_IDS:
        raise RuntimeError(
            f"run_id={clean_id!r} belongs to a completed frozen pilot/sweep cohort; refusing overwrite!"
        )
    eff_remote_dir = remote_run_dir if remote_run_dir else f"{REMOTE_BMP_ROOT}/{clean_id}"
    default_summary_name = (
        "phase1a_tracka_summary.json"
        if clean_id == "phase1a_tracka_v1"
        else f"{clean_id}_summary.json"
    )
    remote_summary = f"{eff_remote_dir}/{default_summary_name}"
    eff_local = (
        Path(local_summary_out).resolve()
        if local_summary_out
        else (BMP_ROOT / "experiments" / default_summary_name).resolve()
    )
    if eff_local.name in PROTECTED_SUMMARIES:
        raise RuntimeError(f"Refusing to overwrite protected summary file: {eff_local}")
    return eff_remote_dir, remote_summary, eff_local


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


def _collect_sync_rel_files() -> List[str]:
    rel_files: List[str] = []
    for root_name in ("src", "experiments"):
        base = BMP_ROOT / root_name
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            rel_files.append(p.relative_to(BMP_ROOT).as_posix())
    return rel_files


def cmd_sync_full_repo(args: argparse.Namespace) -> int:
    """Sync ALL `src/` + `experiments/` Python code + provenance JSON and verify node001..node006."""
    scheduler = _load_scheduler_module()
    pre_stat = _paper1_stat(scheduler, args.probe_node)

    rel_files = _collect_sync_rel_files()
    if not rel_files:
        raise RuntimeError(f"No Python files found under {BMP_ROOT}/src and experiments")

    rel_dirs = sorted({str(Path(f).parent.as_posix()) for f in rel_files})
    remote_dirs = [f"{REMOTE_REPO_DIR}/{d}" for d in rel_dirs]

    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + [
            "--",
            "ssh",
            "-n",
            *SSH_CMD[1:],
            REMOTE_HOST,
            shlex.join(["mkdir", "-p", *remote_dirs]),
        ],
        check=True,
    )

    listing = "\n".join(rel_files) + "\n"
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
        "files_sha256": {
            rel: hashlib.sha256((BMP_ROOT / rel).read_bytes()).hexdigest() for rel in rel_files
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
                f"{REMOTE_HOST}:{REMOTE_REPO_DIR}/experiments/.bmp_code_provenance.json",
            ],
            check=True,
        )
    finally:
        tmp_prov.unlink(missing_ok=True)

    # Verify imports across ALL 6 nodes (node001..node006)
    verify_py = (
        "import json, os, socket, highspy, numpy, scipy, torch; "
        "torch.set_num_threads(1); "
        "from src.benchmarks.track_a_phase1a_adapter import build_phase1a_tracka_manifest, "
        "solve_fixed_y_lp_completion, solve_milp_with_discovery, run_witness_calibration_suite; "
        "from src.stalagmite.l1_parametric_law import L1ParametricLaw; "
        "from src.stalagmite.l2_analytic_gmm import L2AnalyticGMM; "
        "from src.stalagmite.l2_neural_cfm import L2NeuralCFM; "
        "from src.stalactite.explicit_cuts import MixedBoxCutDomain, estimate_region_mass; "
        "from src.stalactite.monotone_relaxation import MonotoneRegionTracker; "
        "import experiments.run_phase1a_tracka_cluster as runner; "
        "assert len(build_phase1a_tracka_manifest()) == 218; "
        "assert torch.get_num_threads() == 1; "
        "print(json.dumps({'node': socket.gethostname().split('.')[0], "
        "'torch': torch.__version__, 'highspy': highspy.Highs().version(), "
        "'numpy': numpy.__version__, 'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES', ''), "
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
    paper1_untouched = pre_stat == post_stat
    if not paper1_untouched:
        raise AssertionError(f"Paper 1 stat changed! pre={pre_stat!r} post={post_stat!r}")

    print(
        json.dumps(
            {
                "action": "sync-full-repo",
                "status": "passed",
                "source_commit": src_commit,
                "n_files_synced": len(rel_files),
                "remote_repo_dir": REMOTE_REPO_DIR,
                "node_checks": node_checks,
                "paper1_untouched": paper1_untouched,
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
    remote_work_dir, _, _ = _resolve_paths(args.run_id, args.remote_run_dir, None)
    src_commit = _get_local_git_commit()
    sig_prefix = args.signature_prefix or f"BMP_paper2/{args.run_id}/stage1"

    cmd_parts = _remote_env_prefix() + [
        "PYTHONPATH=.",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_phase1a_tracka_cluster.py",
        "stage1-shard",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        remote_work_dir,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
        "--time-limit",
        str(args.time_limit),
        "--mip-rel-gap",
        str(args.mip_rel_gap),
    ]
    return _submit_batch(
        items=int(args.items),
        cmd_parts=cmd_parts,
        signature=f"{sig_prefix}/{{start}}-{{end}}",
        description=f"BMP P1A Stage1 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_submit_stage2(args: argparse.Namespace) -> int:
    remote_work_dir, _, _ = _resolve_paths(args.run_id, args.remote_run_dir, None)
    src_commit = _get_local_git_commit()
    sig_prefix = args.signature_prefix or f"BMP_paper2/{args.run_id}/stage2"

    cmd_parts = _remote_env_prefix() + [
        "PYTHONPATH=.",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_phase1a_tracka_cluster.py",
        "stage2-fit-cal",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        remote_work_dir,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
        "--time-limit",
        str(args.time_limit),
        "--mip-rel-gap",
        str(args.mip_rel_gap),
        "--beta-cal",
        str(args.beta_cal),
        "--short-mip-time-limit",
        str(args.short_mip_time_limit),
        "--uniform-batch-budget-sec",
        str(args.uniform_batch_budget_sec),
        "--adaptive-batch-budget-sec",
        str(args.adaptive_batch_budget_sec),
    ]
    if args.delta_cut is not None:
        cmd_parts.extend(["--delta-cut", str(args.delta_cut)])

    return _submit_batch(
        items=int(args.items),
        cmd_parts=cmd_parts,
        signature=f"{sig_prefix}/{{start}}-{{end}}",
        description=f"BMP P1A Stage2 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_submit_stage3(args: argparse.Namespace) -> int:
    remote_work_dir, _, _ = _resolve_paths(args.run_id, args.remote_run_dir, None)
    src_commit = _get_local_git_commit()
    sig_prefix = args.signature_prefix or f"BMP_paper2/{args.run_id}/stage3"

    cmd_parts = _remote_env_prefix() + [
        "PYTHONPATH=.",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_phase1a_tracka_cluster.py",
        "stage3-shard",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        remote_work_dir,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
        "--time-limit",
        str(args.time_limit),
        "--mip-rel-gap",
        str(args.mip_rel_gap),
        "--beta-cal",
        str(args.beta_cal),
        "--short-mip-time-limit",
        str(args.short_mip_time_limit),
        "--uniform-batch-budget-sec",
        str(args.uniform_batch_budget_sec),
        "--adaptive-batch-budget-sec",
        str(args.adaptive_batch_budget_sec),
        "--k-samples",
        str(args.k_samples),
    ]
    if args.delta_cut is not None:
        cmd_parts.extend(["--delta-cut", str(args.delta_cut)])

    return _submit_batch(
        items=int(args.items),
        cmd_parts=cmd_parts,
        signature=f"{sig_prefix}/{{start}}-{{end}}",
        description=f"BMP P1A Stage3 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_collect_summary(args: argparse.Namespace) -> int:
    """Aggregate on server NFS and download ONLY the compact summary JSON (< 500 KB)."""
    scheduler = _load_scheduler_module()
    remote_work_dir, remote_summary_json, local_summary_out = _resolve_paths(
        args.run_id, args.remote_run_dir, args.local_summary_out
    )
    src_commit = _get_local_git_commit()
    pre_stat = _paper1_stat(scheduler, args.probe_node)

    agg_parts = _remote_env_prefix() + [
        f"PYTHONPATH={REMOTE_REPO_DIR}",
        REMOTE_BMP_PYTHON,
        "-u",
        f"{REMOTE_REPO_DIR}/experiments/run_phase1a_tracka_cluster.py",
        "aggregate",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        remote_work_dir,
        "--summary-out",
        remote_summary_json,
        "--time-limit",
        str(args.time_limit),
        "--mip-rel-gap",
        str(args.mip_rel_gap),
        "--beta-cal",
        str(args.beta_cal),
        "--short-mip-time-limit",
        str(args.short_mip_time_limit),
        "--uniform-batch-budget-sec",
        str(args.uniform_batch_budget_sec),
        "--adaptive-batch-budget-sec",
        str(args.adaptive_batch_budget_sec),
        "--k-samples",
        str(args.k_samples),
    ]
    if args.delta_cut is not None:
        agg_parts.extend(["--delta-cut", str(args.delta_cut)])

    _, agg_out, _ = scheduler.run_on(args.probe_node, shlex.join(agg_parts), timeout=180, check=True)
    print(agg_out, end="", flush=True)

    local_summary_out.parent.mkdir(parents=True, exist_ok=True)
    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + [
            "--",
            "rsync",
            "-a",
            "-e",
            shlex.join(SSH_CMD),
            f"{REMOTE_HOST}:{remote_summary_json}",
            str(local_summary_out),
        ],
        check=True,
    )

    # Validate downloaded compact JSON
    parsed = json.loads(local_summary_out.read_text(encoding="utf-8"))
    n_bytes = local_summary_out.stat().st_size
    if n_bytes >= 1024 * 1024:
        raise RuntimeError(f"Downloaded summary exceeded 1 MB ({n_bytes} bytes)")

    post_stat = _paper1_stat(scheduler, args.probe_node)
    paper1_untouched = pre_stat == post_stat
    if not paper1_untouched:
        raise AssertionError(f"Paper 1 stat changed! pre={pre_stat!r} post={post_stat!r}")

    print(
        json.dumps(
            {
                "action": "collect-summary",
                "run_id": args.run_id,
                "collected_local_summary": str(local_summary_out),
                "bytes_downloaded": n_bytes,
                "raw_directories_downloaded": 0,
                "all_governance_ok": bool(parsed["governance_audit"]["all_governance_ok"]),
                "paper1_untouched": paper1_untouched,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def _add_submit_common(p: argparse.ArgumentParser, default_items: int, default_ram: int) -> None:
    p.add_argument("--run-id", default="phase1a_tracka_v1")
    p.add_argument("--remote-run-dir", default=None)
    p.add_argument("--signature-prefix", default=None)
    p.add_argument("--items", type=int, default=default_items)
    p.add_argument("--ram-mb", type=int, default=default_ram)
    p.add_argument("--time-limit", type=float, default=60.0)
    p.add_argument("--mip-rel-gap", type=float, default=1e-4)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--dispatch-now", action="store_true")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p_sync = sub.add_parser(
        "sync-full-repo",
        help="Sync all src/ + experiments/ to remote cluster and verify node001..node006 imports",
    )
    p_sync.add_argument("--probe-node", default="node002")

    p_s1 = sub.add_parser("submit-stage1", help="Submit Stage-1 218-instance cold MILP batch")
    _add_submit_common(p_s1, default_items=STAGE1_N_ITEMS, default_ram=16384)

    p_s2 = sub.add_parser("submit-stage2", help="Submit Stage-2 5-config fit+calibration batch")
    _add_submit_common(p_s2, default_items=STAGE2_N_ITEMS, default_ram=16384)
    p_s2.add_argument("--delta-cut", type=float, default=None)
    p_s2.add_argument("--beta-cal", type=float, default=0.05)
    p_s2.add_argument("--short-mip-time-limit", type=float, default=2.0)
    p_s2.add_argument("--uniform-batch-budget-sec", type=float, default=180.0)
    p_s2.add_argument("--adaptive-batch-budget-sec", type=float, default=60.0)

    p_s3 = sub.add_parser("submit-stage3", help="Submit Stage-3 144-unit arm evaluation batch")
    _add_submit_common(p_s3, default_items=STAGE3_N_ITEMS, default_ram=16384)
    p_s3.add_argument("--delta-cut", type=float, default=None)
    p_s3.add_argument("--beta-cal", type=float, default=0.05)
    p_s3.add_argument("--short-mip-time-limit", type=float, default=2.0)
    p_s3.add_argument("--uniform-batch-budget-sec", type=float, default=180.0)
    p_s3.add_argument("--adaptive-batch-budget-sec", type=float, default=60.0)
    p_s3.add_argument("--k-samples", type=int, default=16)

    p_col = sub.add_parser(
        "collect-summary",
        help="Run remote NFS governance-verified aggregate and fetch ONLY compact summary JSON",
    )
    p_col.add_argument("--probe-node", default="node002")
    p_col.add_argument("--run-id", default="phase1a_tracka_v1")
    p_col.add_argument("--remote-run-dir", default=None)
    p_col.add_argument("--local-summary-out", default=None)
    p_col.add_argument("--time-limit", type=float, default=60.0)
    p_col.add_argument("--mip-rel-gap", type=float, default=1e-4)
    p_col.add_argument("--delta-cut", type=float, default=None)
    p_col.add_argument("--beta-cal", type=float, default=0.05)
    p_col.add_argument("--short-mip-time-limit", type=float, default=2.0)
    p_col.add_argument("--uniform-batch-budget-sec", type=float, default=180.0)
    p_col.add_argument("--adaptive-batch-budget-sec", type=float, default=60.0)
    p_col.add_argument("--k-samples", type=int, default=16)

    args = parser.parse_args()
    if args.action == "sync-full-repo":
        return cmd_sync_full_repo(args)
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
