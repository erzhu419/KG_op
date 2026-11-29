"""Cluster Sync & Bounded <= 0.25 Core-Hour Dispatcher for Round 5 Dynamic Micro-Verification.

Strictly respects exclusive Round-5 Wave 2B ownership and Paper 1 isolation:
- Syncs ONLY Wave 1A frozen core files (read-only) + Wave 2B owned files (explicit `--files-from`,
  NO `--delete`, never clobbering Wave 2A or Track B/C files).
- Remote NFS workdir: `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round5_dynamic_microcheck`
- Read-only access ONLY to immutable `round4_tracka_ya` & `phase1a_tracka_v1`.
- Uses `scheduleurm/skill/scheduler.py submit-cpu-batch` on `node001..node006`, `vram=0`,
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""`,
  cluster venv `/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python`.
- Downloads ONLY compact `experiments/round5_dynamic_and_ood_microcheck_summary.json`.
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
REMOTE_YA_DIR = f"{REMOTE_BMP_ROOT}/round4_tracka_ya"
REMOTE_WORK_DIR = f"{REMOTE_BMP_ROOT}/round5_dynamic_microcheck"
REMOTE_BASE_LIBDIR = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-py310/lib"
REMOTE_BMP_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python"

PAPER1_ENV_PATH = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-mainline-py310-20261017"
PAPER1_WORK_PATH = "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster"
EXPLICIT_NODES = ("node001", "node002", "node003", "node004", "node005", "node006")

# Wave 1A patched core modules (read-only) + Wave 2B owned files (never touches Wave 2A files!)
SYNC_FILES = (
    "src/stalactite/explicit_cuts.py",
    "src/stalactite/monotone_relaxation.py",
    "src/benchmarks/track_a_phase1a_adapter.py",
    "experiments/run_phase1a_tracka_cluster.py",
    "experiments/run_tracka_ya_trial.py",
    "src/rendezvous/tracka_dynamic_protocol.py",
    "experiments/run_round5_dynamic_microcheck.py",
    "experiments/dispatch_round5_dynamic_microcheck.py",
    "experiments/phase1b_tracka_manifest_spec.py",
)

STAGE2_N_SCENARIOS = 8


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
    scheduler = _load_scheduler_module()
    pre_stat = _paper1_stat(scheduler, args.probe_node)

    for rel in SYNC_FILES:
        if not (BMP_ROOT / rel).exists():
            raise FileNotFoundError(f"Missing sync file: {BMP_ROOT / rel}")

    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + [
            "--",
            "ssh",
            "-n",
            *SSH_CMD[1:],
            REMOTE_HOST,
            shlex.join(
                [
                    "mkdir",
                    "-p",
                    REMOTE_WORK_DIR,
                    f"{REMOTE_REPO_DIR}/src/rendezvous",
                    f"{REMOTE_REPO_DIR}/experiments",
                ]
            ),
        ],
        check=True,
    )

    listing = "\n".join(SYNC_FILES) + "\n"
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
        "synced_files_sha256": {
            rel: hashlib.sha256((BMP_ROOT / rel).read_bytes()).hexdigest() for rel in SYNC_FILES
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
                f"{REMOTE_HOST}:{REMOTE_WORK_DIR}/.r5_dynamic_code_provenance.json",
            ],
            check=True,
        )
    finally:
        tmp_prov.unlink(missing_ok=True)

    verify_py = (
        "import json, socket, torch, highspy; torch.set_num_threads(1); "
        "from src.rendezvous.tracka_dynamic_protocol import ("
        "DynamicProtocolConfig, FrozenScorerSpec, RegionBoundLedger, "
        "ExogenousInnovationGeneratorStream, apply_spatial_redistribution_ood, "
        "run_dynamic_rq_arm, run_epoch_matched_static_rq_arm, run_monolithic_static_rq_arm); "
        "import experiments.run_round5_dynamic_microcheck as r5d; "
        "assert len(r5d.build_microcheck_scenarios()) == 8; "
        "print(json.dumps({'node': socket.gethostname().split('.')[0], 'torch_threads': torch.get_num_threads(), 'ok': True}))"
    )
    node_checks = {}
    for node in EXPLICIT_NODES:
        cmd = shlex.join(
            _remote_env_prefix() + [f"PYTHONPATH={REMOTE_REPO_DIR}", REMOTE_BMP_PYTHON, "-c", verify_py]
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
                "n_files_synced": len(SYNC_FILES),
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
        "experiments/run_round5_dynamic_microcheck.py",
        "stage1-precheck",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        REMOTE_WORK_DIR,
        "--source-ya-dir",
        REMOTE_YA_DIR,
        "--geometry",
        args.geometry,
    ]
    return _submit_batch(
        items=1,
        cmd_parts=cmd_parts,
        signature=f"BMP_paper2/{args.run_id}/stage1_precheck/{{start}}-{{end}}",
        description=f"BMP R5 Dynamic Stage1 Precheck {args.run_id} {{node}}",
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
        "experiments/run_round5_dynamic_microcheck.py",
        "stage2-shard",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        REMOTE_WORK_DIR,
        "--source-ya-dir",
        REMOTE_YA_DIR,
        "--geometry",
        args.geometry,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
    ]
    return _submit_batch(
        items=STAGE2_N_SCENARIOS,
        cmd_parts=cmd_parts,
        signature=f"BMP_paper2/{args.run_id}/stage2_micro/{{start}}-{{end}}",
        description=f"BMP R5 Dynamic Stage2 {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=int(args.ram_mb),
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_collect_summary(args: argparse.Namespace) -> int:
    scheduler = _load_scheduler_module()
    pre_stat = _paper1_stat(scheduler, args.probe_node)
    src_commit = _get_local_git_commit()

    remote_out = f"{REMOTE_WORK_DIR}/round5_dynamic_and_ood_microcheck_summary.json"
    local_out = (BMP_ROOT / "experiments" / "round5_dynamic_and_ood_microcheck_summary.json").resolve()

    agg_parts = _remote_env_prefix() + [
        f"PYTHONPATH={REMOTE_REPO_DIR}",
        REMOTE_BMP_PYTHON,
        "-u",
        f"{REMOTE_REPO_DIR}/experiments/run_round5_dynamic_microcheck.py",
        "aggregate",
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--work-dir",
        REMOTE_WORK_DIR,
        "--source-ya-dir",
        REMOTE_YA_DIR,
        "--geometry",
        args.geometry,
        "--summary-out",
        remote_out,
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

    def _reject_const(c: str) -> Any:
        raise ValueError(f"Non-RFC8259 constant: {c}")

    parsed = json.loads(local_out.read_text(encoding="utf-8"), parse_constant=_reject_const)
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
                "within_0p25_core_hour_cap": parsed["compute_ledger"]["within_0p25_core_hour_cap"],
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

    ps = sub.add_parser("sync-owned")
    ps.add_argument("--probe-node", default="node002")

    p1 = sub.add_parser("submit-stage1")
    p1.add_argument("--run-id", default="round5_dynamic_microcheck_v1")
    p1.add_argument("--geometry", default="YA", choices=("Y", "YP", "YA"))
    p1.add_argument("--ram-mb", type=int, default=8192)
    p1.add_argument("--dry-run", action="store_true")
    p1.add_argument("--dispatch-now", action="store_true")

    p2 = sub.add_parser("submit-stage2")
    p2.add_argument("--run-id", default="round5_dynamic_microcheck_v1")
    p2.add_argument("--geometry", default="YA", choices=("Y", "YP", "YA"))
    p2.add_argument("--ram-mb", type=int, default=16384)
    p2.add_argument("--dry-run", action="store_true")
    p2.add_argument("--dispatch-now", action="store_true")

    pc = sub.add_parser("collect-summary")
    pc.add_argument("--run-id", default="round5_dynamic_microcheck_v1")
    pc.add_argument("--geometry", default="YA", choices=("Y", "YP", "YA"))
    pc.add_argument("--probe-node", default="node002")

    args = parser.parse_args()
    if args.action == "sync-owned":
        return cmd_sync_owned(args)
    if args.action == "submit-stage1":
        return cmd_submit_stage1(args)
    if args.action == "submit-stage2":
        return cmd_submit_stage2(args)
    if args.action == "collect-summary":
        return cmd_collect_summary(args)
    raise ValueError(f"Unknown action: {args.action}")


if __name__ == "__main__":
    raise SystemExit(main())
