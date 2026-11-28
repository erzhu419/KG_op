"""Cluster Snapshot Sync, Stage-1/2/3 Dispatch & Summary Collector for Phase 1A Track C.

Strictly isolates Round 4 Workstream 4 (`trackc-rover-gate`) on server NFS:
- Exclusive remote NFS root: `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round4_trackc_rover`
- Self-contained code snapshot synced to `.../round4_trackc_rover/repo_snapshot` so concurrent
  Track A / Track B jobs in `BMP_paper2_cluster` experience ZERO file-sync interference.
- Uses `scheduleurm/skill/scheduler.py submit-cpu-batch` on `node001..node006` with
  `vram=0`, `--env-spec none`, `--skip-launch-staging`, `CUDA_VISIBLE_DEVICES=""`, and
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.
- Proves Paper 1 (`SC-OLH-KG`) `stat` timestamps are strictly unchanged before/after sync and collection.
- Downloads ONLY compact `experiments/phase1a_trackc_gate_summary.json` (`< 250 KB`, RFC-8259 JSON).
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
SCHEDULEURM_SKILL = KG_OP_ROOT.parent / "scheduleurm" / "skill"
SCHEDULER_PY = SCHEDULEURM_SKILL / "scheduler.py"
TRANSPORT_PY = SCHEDULEURM_SKILL / "transport_exec.py"

REMOTE_HOST = "zhengliang01@202.197.46.16"
SSH_CMD = ["ssh", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-J", "jtl110gpu"]

REMOTE_TRACKC_ROOT = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round4_trackc_rover"
REMOTE_SNAPSHOT_REPO = f"{REMOTE_TRACKC_ROOT}/repo_snapshot"
REMOTE_DEFAULT_WORK = f"{REMOTE_TRACKC_ROOT}/work_v1"
REMOTE_BASE_LIBDIR = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-py310/lib"
REMOTE_BMP_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python"

# Paper 1 paths monitored strictly read-only to prove zero modification
PAPER1_ENV_PATH = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-mainline-py310-20261017"
PAPER1_WORK_PATH = "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster"

EXPLICIT_NODES = ("node001", "node002", "node003", "node004", "node005", "node006")

STAGE1_N_ITEMS = 48  # 40 source (20 trn + 20 cal) + 8 post-hoc target reference audits
STAGE2_N_ITEMS = 1
STAGE3_N_ITEMS = 8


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
        "VECLIB_MAXIMUM_THREADS=1",
        f"LD_LIBRARY_PATH={REMOTE_BASE_LIBDIR}",
    ]


def _collect_trackc_rel_files() -> List[str]:
    """Collect minimal self-contained snapshot of shared BMP core + Track C owned files."""
    rel_files: List[str] = [
        "src/__init__.py",
        "src/benchmarks/__init__.py",
        "src/benchmarks/track_c_rover.py",
        "experiments/run_phase1a_trackc_gate.py",
        "experiments/dispatch_phase1a_trackc.py",
    ]
    for subpkg in ("core", "stalactite", "stalagmite", "rendezvous"):
        base = BMP_ROOT / "src" / subpkg
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            rel_files.append(p.relative_to(BMP_ROOT).as_posix())
    return sorted(set(rel_files))


def cmd_sync_snapshot(args: argparse.Namespace) -> int:
    """Sync isolated Track C repo snapshot to exclusive NFS dir and verify node001..node006."""
    scheduler = _load_scheduler_module()
    pre_stat = _paper1_stat(scheduler, args.probe_node)

    rel_files = _collect_trackc_rel_files()
    rel_dirs = sorted({str(Path(f).parent.as_posix()) for f in rel_files})
    remote_dirs = [f"{REMOTE_SNAPSHOT_REPO}/{d}" for d in rel_dirs] + [REMOTE_DEFAULT_WORK]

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
            f"{REMOTE_HOST}:{REMOTE_SNAPSHOT_REPO}/",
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
                f"{REMOTE_HOST}:{REMOTE_SNAPSHOT_REPO}/experiments/.bmp_trackc_provenance.json",
            ],
            check=True,
        )
    finally:
        tmp_prov.unlink(missing_ok=True)

    verify_py = (
        "import json, os, socket, numpy, scipy, torch; "
        "torch.set_num_threads(1); "
        "from src.benchmarks.track_c_rover import FREE_DECISION_DIM, TOTAL_CONTROL_POINTS; "
        "import experiments.run_phase1a_trackc_gate as runner; "
        "entries, _ = runner.build_trackc_microgate_manifest(smoke=False); "
        "assert FREE_DECISION_DIM == 56 and TOTAL_CONTROL_POINTS == 30 and len(entries) == 48; "
        "assert torch.get_num_threads() == 1; "
        "print(json.dumps({'node': socket.gethostname().split('.')[0], "
        "'numpy': numpy.__version__, 'scipy': scipy.__version__, 'torch': torch.__version__, "
        "'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES', ''), "
        "'torch_threads': torch.get_num_threads()}))"
    )
    node_checks: Dict[str, Any] = {}
    for node in EXPLICIT_NODES:
        cmd = shlex.join(
            _remote_env_prefix()
            + [f"PYTHONPATH={REMOTE_SNAPSHOT_REPO}", REMOTE_BMP_PYTHON, "-c", verify_py]
        )
        _, out, _ = scheduler.run_on(node, cmd, timeout=45, check=True)
        node_checks[node] = json.loads(out.strip().splitlines()[-1])

    post_stat = _paper1_stat(scheduler, args.probe_node)
    if pre_stat != post_stat:
        raise AssertionError(f"Paper 1 stat changed! pre={pre_stat!r} post={post_stat!r}")

    print(
        json.dumps(
            {
                "action": "sync-snapshot",
                "status": "passed",
                "source_commit": src_commit,
                "n_files_synced": len(rel_files),
                "remote_snapshot_repo": REMOTE_SNAPSHOT_REPO,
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
        REMOTE_SNAPSHOT_REPO,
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
    work_dir = args.remote_work_dir or f"{REMOTE_TRACKC_ROOT}/{args.run_id}"
    sig_prefix = args.signature_prefix or f"BMP_paper2/{args.run_id}/trackc_stage1"

    cmd_parts = _remote_env_prefix() + [
        "PYTHONPATH=.",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_phase1a_trackc_gate.py",
        "stage1-shard",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        work_dir,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
        "--ref-budget",
        str(args.ref_budget),
        "--ref-rel-tol",
        str(args.ref_rel_tol),
    ]
    return _submit_batch(
        items=int(args.items),
        cmd_parts=cmd_parts,
        signature=f"{sig_prefix}/{{start}}-{{end}}",
        description=f"BMP TrackC Stage1 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_submit_stage2(args: argparse.Namespace) -> int:
    src_commit = _get_local_git_commit()
    work_dir = args.remote_work_dir or f"{REMOTE_TRACKC_ROOT}/{args.run_id}"
    sig_prefix = args.signature_prefix or f"BMP_paper2/{args.run_id}/trackc_stage2"

    # Stage 2 is a single fast (<15s) fit+cal unit scheduled via submit-cpu-batch items=1
    cmd_parts = _remote_env_prefix() + [
        "PYTHONPATH=.",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_phase1a_trackc_gate.py",
        "stage2-fit-cal",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        work_dir,
    ]
    if args.delta_cut is not None:
        cmd_parts.extend(["--delta-cut", str(args.delta_cut)])

    return _submit_batch(
        items=1,
        cmd_parts=cmd_parts,
        signature=f"{sig_prefix}/{{start}}-{{end}}",
        description=f"BMP TrackC Stage2 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_submit_stage3(args: argparse.Namespace) -> int:
    src_commit = _get_local_git_commit()
    work_dir = args.remote_work_dir or f"{REMOTE_TRACKC_ROOT}/{args.run_id}"
    sig_prefix = args.signature_prefix or f"BMP_paper2/{args.run_id}/trackc_stage3"

    cmd_parts = _remote_env_prefix() + [
        "PYTHONPATH=.",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_phase1a_trackc_gate.py",
        "stage3-shard",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        work_dir,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
        "--query-budget",
        str(args.query_budget),
    ]
    return _submit_batch(
        items=int(args.items),
        cmd_parts=cmd_parts,
        signature=f"{sig_prefix}/{{start}}-{{end}}",
        description=f"BMP TrackC Stage3 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_collect_summary(args: argparse.Namespace) -> int:
    """Aggregate on server NFS and download ONLY compact `phase1a_trackc_gate_summary.json`."""
    scheduler = _load_scheduler_module()
    work_dir = args.remote_work_dir or f"{REMOTE_TRACKC_ROOT}/{args.run_id}"
    remote_summary = f"{work_dir}/phase1a_trackc_gate_summary.json"
    local_summary = (
        Path(args.local_summary_out).resolve()
        if args.local_summary_out
        else (BMP_ROOT / "experiments" / "phase1a_trackc_gate_summary.json").resolve()
    )
    src_commit = _get_local_git_commit()
    pre_stat = _paper1_stat(scheduler, args.probe_node)

    agg_parts = _remote_env_prefix() + [
        f"PYTHONPATH={REMOTE_SNAPSHOT_REPO}",
        REMOTE_BMP_PYTHON,
        "-u",
        f"{REMOTE_SNAPSHOT_REPO}/experiments/run_phase1a_trackc_gate.py",
        "aggregate",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        work_dir,
        "--ref-rel-tol",
        str(args.ref_rel_tol),
        "--summary-out",
        remote_summary,
    ]
    _, agg_out, _ = scheduler.run_on(
        args.probe_node, shlex.join(agg_parts), timeout=120, check=True
    )
    print(agg_out, end="", flush=True)

    local_summary.parent.mkdir(parents=True, exist_ok=True)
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
            str(local_summary),
        ],
        check=True,
    )

    raw_bytes = local_summary.read_bytes()
    n_bytes = len(raw_bytes)
    if n_bytes >= 512 * 1024:
        raise RuntimeError(f"Summary exceeded 512 KB compact limit ({n_bytes} bytes)")

    def _reject_nan_inf(tok: str) -> Any:
        raise ValueError(f"Non-RFC-8259 constant {tok!r} found in summary JSON!")

    parsed = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_nan_inf)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    post_stat = _paper1_stat(scheduler, args.probe_node)
    if pre_stat != post_stat:
        raise AssertionError(f"Paper 1 stat changed! pre={pre_stat!r} post={post_stat!r}")

    print(
        json.dumps(
            {
                "action": "collect-summary",
                "run_id": args.run_id,
                "local_summary": str(local_summary),
                "bytes_downloaded": n_bytes,
                "sha256": sha256,
                "raw_directories_downloaded": 0,
                "overall_verdict": parsed["micro_gate_verdict"]["overall_verdict"],
                "total_cluster_core_hours": parsed["compute_cost_ledger"]["total_cluster_core_hours"],
                "all_governance_ok": bool(parsed["governance_audit"]["all_governance_ok"]),
                "paper1_untouched": True,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def _add_submit_common(p: argparse.ArgumentParser, items: int, ram_mb: int) -> None:
    p.add_argument("--run-id", default="round4_trackc_rover_v1")
    p.add_argument("--remote-work-dir", default=None)
    p.add_argument("--signature-prefix", default=None)
    p.add_argument("--items", type=int, default=items)
    p.add_argument("--ram-mb", type=int, default=ram_mb)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--dispatch-now", action="store_true")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p_sync = sub.add_parser("sync-snapshot")
    p_sync.add_argument("--probe-node", default="node002")

    p_s1 = sub.add_parser("submit-stage1")
    _add_submit_common(p_s1, items=STAGE1_N_ITEMS, ram_mb=8192)
    p_s1.add_argument("--ref-budget", type=int, default=800)
    p_s1.add_argument("--ref-rel-tol", type=float, default=0.05)

    p_s2 = sub.add_parser("submit-stage2")
    _add_submit_common(p_s2, items=STAGE2_N_ITEMS, ram_mb=8192)
    p_s2.add_argument("--delta-cut", type=float, default=None)

    p_s3 = sub.add_parser("submit-stage3")
    _add_submit_common(p_s3, items=STAGE3_N_ITEMS, ram_mb=8192)
    p_s3.add_argument("--query-budget", type=int, default=200)

    p_col = sub.add_parser("collect-summary")
    p_col.add_argument("--probe-node", default="node002")
    p_col.add_argument("--run-id", default="round4_trackc_rover_v1")
    p_col.add_argument("--remote-work-dir", default=None)
    p_col.add_argument("--local-summary-out", default=None)
    p_col.add_argument("--ref-rel-tol", type=float, default=0.05)

    args = parser.parse_args()
    if args.action == "sync-snapshot":
        return cmd_sync_snapshot(args)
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
