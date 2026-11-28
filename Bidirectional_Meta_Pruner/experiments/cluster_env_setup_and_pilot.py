"""Cluster Environment Setup, Staging, Dispatch & Collection for BMP Track A Pilot.

Strictly isolates Paper 2 (`Bidirectional_Meta_Pruner`) from Paper 1 (`SC-OLH-KG`):
- Remote code/work root: `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster`
- Remote Python venv: `/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129`
  (built from `/home/zhengliang01/scheduleurm_work/conda_envs/scomp-py310/bin/python` +
  existing server `numpy==2.2.6`, `scipy==1.15.3` wheels + uploaded `highspy==1.16.0` wheel).
- Never touches `/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster` or
  `/home/zhengliang01/scheduleurm_work/conda_envs/scomp-mainline-py310-20261017`.
- Submits all 48 independent Track A cold HiGHS solves via `scheduleurm` `submit-cpu-batch`
  across explicit `node001–node006` (`vram=0`, `OMP/MKL/OpenBLAS=1`, HiGHS `threads=1`).
- Keeps raw per-instance trajectories/pools on the cluster; downloads ONLY the compact
  `phase1a_tracka_pilot_48_summary.json` back locally.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import urllib.request
from typing import Any, Dict, List

BMP_ROOT = Path(__file__).resolve().parents[1]
KG_OP_ROOT = BMP_ROOT.parent
SCHEDULEURM_SKILL = KG_OP_ROOT.parent / "scheduleurm" / "skill"
SCHEDULER_PY = SCHEDULEURM_SKILL / "scheduler.py"
TRANSPORT_PY = SCHEDULEURM_SKILL / "transport_exec.py"

REMOTE_HOST = "zhengliang01@202.197.46.16"
SSH_CMD = ["ssh", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-J", "jtl110gpu"]

REMOTE_BMP_ROOT = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster"
REMOTE_REPO_DIR = f"{REMOTE_BMP_ROOT}/Bidirectional_Meta_Pruner"
REMOTE_WHEELS_DIR = f"{REMOTE_BMP_ROOT}/wheels"
REMOTE_PILOT_RUN_DIR = f"{REMOTE_BMP_ROOT}/pilot_48_run_v1"
REMOTE_SUMMARY_JSON = f"{REMOTE_PILOT_RUN_DIR}/phase1a_tracka_pilot_48_summary.json"

REMOTE_BASE_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-py310/bin/python"
REMOTE_BASE_LIBDIR = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-py310/lib"
REMOTE_BMP_VENV = "/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129"
REMOTE_BMP_PYTHON = f"{REMOTE_BMP_VENV}/bin/python"
REMOTE_BMP_SITEPACKAGES = f"{REMOTE_BMP_VENV}/lib/python3.10/site-packages"
REMOTE_SERVER_WHEELHOUSE = (
    "/home/zhengliang01/scheduleurm_work/wheelhouse/scolhkg_transfer_wheels/hyperbo_py310"
)

# Paper 1 paths monitored strictly read-only to prove zero modification
PAPER1_ENV_PATH = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-mainline-py310-20261017"
PAPER1_WORK_PATH = "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster"

EXPLICIT_NODES = ("node001", "node002", "node003", "node004", "node005", "node006")
LOCAL_SUMMARY_OUT = BMP_ROOT / "experiments" / "phase1a_tracka_pilot_48_summary.json"


def _load_scheduler_module():
    if str(SCHEDULEURM_SKILL) not in sys.path:
        sys.path.insert(0, str(SCHEDULEURM_SKILL))
    import scheduler  # type: ignore

    return scheduler


def cmd_local_smoke(_args: argparse.Namespace) -> int:
    """Verify standalone imports, 38448x2328 dimensions, gamma < 1e-9, and callback wiring."""
    gen_path = BMP_ROOT / "src" / "benchmarks" / "track_a_pilot_generator.py"
    tree = ast.parse(gen_path.read_text(encoding="utf-8"), filename=str(gen_path))
    forbidden_imports: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("src"):
                    forbidden_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.startswith("src"):
                forbidden_imports.append(node.module)
    if forbidden_imports:
        raise AssertionError(f"track_a_pilot_generator.py has non-standalone imports: {forbidden_imports}")

    if str(BMP_ROOT) not in sys.path:
        sys.path.insert(0, str(BMP_ROOT))
    from experiments.run_tracka_pilot_shard import solve_single_pilot_instance
    from src.benchmarks.track_a_pilot_generator import (
        build_extensive_form_milp,
        build_pilot_48_manifest,
        generate_track_a_pilot_instance,
        verify_pairwise_non_dominance,
    )

    manifest = build_pilot_48_manifest()
    assert len(manifest) == 48, f"Expected 48 manifest items, got {len(manifest)}"
    assert len({m["seed"] for m in manifest}) == 48, "All 48 pilot seeds must be distinct"

    max_gamma_err = 0.0
    for item in manifest:
        inst = generate_track_a_pilot_instance(
            instance_id=item["instance_id"],
            gamma=item["gamma"],
            lambda_F=item["lambda_F"],
            xi=item["xi"],
            seed=item["seed"],
            cell_id=item["cell_id"],
        )
        err = abs(inst.gamma_realized - item["gamma"])
        max_gamma_err = max(max_gamma_err, err)
        assert err < 1e-9, f"Gamma error {err} >= 1e-9 on {item['instance_id']}"
        audit = verify_pairwise_non_dominance(inst)
        assert audit["non_duplicate_ok"] and audit["non_dominated_ok"], f"Dominance fail: {audit}"

    # Verify exact extensive-form dimensions (38448 cols, 2328 rows) and 0.4s callback smoke on 1 item
    inst0 = generate_track_a_pilot_instance(
        instance_id=manifest[0]["instance_id"],
        gamma=manifest[0]["gamma"],
        lambda_F=manifest[0]["lambda_F"],
        xi=manifest[0]["xi"],
        seed=manifest[0]["seed"],
        cell_id=manifest[0]["cell_id"],
    )
    _, _, dims = build_extensive_form_milp(inst0, time_limit=1.0)
    assert dims["n_cols"] == 38448 and dims["n_rows"] == 2328, f"Bad dims: {dims}"

    compact0, _ = solve_single_pilot_instance(manifest[0], time_limit=0.5, mip_rel_gap=1e-4)
    assert compact0["callback_registered_ok"] is True, "Callback registration failed!"
    serialized = json.dumps(compact0, allow_nan=False)
    assert len(serialized) > 100

    print(
        json.dumps(
            {
                "local_smoke": "passed",
                "standalone_imports_verified": True,
                "manifest_count": len(manifest),
                "max_gamma_abs_error_across_48": max_gamma_err,
                "extensive_dims": dims,
                "smoke_callback_registered_ok": compact0["callback_registered_ok"],
                "smoke_pool_size": compact0["improving_incumbent_pool_size"],
                "smoke_peak_rss_mb": compact0["peak_rss_mb"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def _download_highspy_wheel(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen("https://pypi.org/pypi/highspy/1.16.0/json", timeout=30) as resp:
        meta = json.load(resp)
    matches = [
        u
        for u in meta["urls"]
        if "cp310" in u["filename"] and "manylinux" in u["filename"] and "x86_64" in u["filename"]
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 cp310 manylinux x86_64 wheel, got {[m['filename'] for m in matches]}")
    w = matches[0]
    wheel_path = dest_dir / w["filename"]
    expected_sha = w["digests"]["sha256"]
    if not wheel_path.exists() or hashlib.sha256(wheel_path.read_bytes()).hexdigest() != expected_sha:
        urllib.request.urlretrieve(w["url"], wheel_path)
    actual_sha = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(f"Wheel SHA-256 mismatch: {actual_sha} != {expected_sha}")
    return wheel_path


def _sync_files_to_remote(wheel_path: Path) -> Dict[str, Any]:
    """Upload ONLY the verified highspy wheel and the 2 owned pilot Python files to BMP_paper2_cluster."""
    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + ["--", "ssh", "-n", *SSH_CMD[1:], REMOTE_HOST, shlex.join(["mkdir", "-p", REMOTE_WHEELS_DIR, REMOTE_REPO_DIR])],
        check=True,
    )
    # Upload wheel
    subprocess.run(
        transport
        + [
            "--bulk",
            "--",
            "rsync",
            "-a",
            "-e",
            shlex.join(SSH_CMD),
            str(wheel_path),
            f"{REMOTE_HOST}:{REMOTE_WHEELS_DIR}/",
        ],
        check=True,
    )
    # Stage the 2 pilot Python files cleanly and rsync --files-from
    rel_files = [
        "src/benchmarks/track_a_pilot_generator.py",
        "experiments/run_tracka_pilot_shard.py",
    ]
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
    return {
        "wheel_uploaded": wheel_path.name,
        "wheel_bytes": wheel_path.stat().st_size,
        "repo_files_uploaded": rel_files,
    }


def cmd_setup_remote(args: argparse.Namespace) -> int:
    scheduler = _load_scheduler_module()
    probe_node = args.probe_node

    # 1) Snapshot Paper 1 paths before setup
    _, pre_stat, _ = scheduler.run_on(
        probe_node,
        f"stat -c '%Y %n' {shlex.quote(PAPER1_ENV_PATH)} {shlex.quote(PAPER1_WORK_PATH)}",
        timeout=20,
    )

    # 2) Download wheel locally and sync wheel + pilot code to BMP_paper2_cluster
    wheel_dir = Path("/tmp/bmp_wheelhouse_20261129")
    wheel_path = _download_highspy_wheel(wheel_dir)
    sync_info = _sync_files_to_remote(wheel_path)

    # 3) Create isolated venv bmp-py310-20261129, install numpy/scipy offline from server wheelhouse,
    #    and unpack highspy==1.16.0 cp310 wheel (uses GLIBC <= 2.14 + scomp-py310 GCC 11.2 libstdc++)
    remote_whl = f"{REMOTE_WHEELS_DIR}/{wheel_path.name}"
    unpack_py = (
        f"import zipfile; zipfile.ZipFile({remote_whl!r}).extractall({REMOTE_BMP_SITEPACKAGES!r})"
    )
    setup_cmd = (
        f"set -euo pipefail; "
        f"if [ ! -x {shlex.quote(REMOTE_BMP_PYTHON)} ]; then "
        f"  {shlex.quote(REMOTE_BASE_PYTHON)} -m venv {shlex.quote(REMOTE_BMP_VENV)}; "
        f"fi; "
        f"{shlex.quote(REMOTE_BMP_VENV)}/bin/pip install --no-index --disable-pip-version-check "
        f"  --find-links {shlex.quote(REMOTE_SERVER_WHEELHOUSE)} "
        f"  numpy==2.2.6 scipy==1.15.3 typing_extensions; "
        f"{shlex.quote(REMOTE_BMP_PYTHON)} -c {shlex.quote(unpack_py)}; "
        f"mkdir -p {shlex.quote(REMOTE_PILOT_RUN_DIR)}"
    )
    scheduler.run_on(probe_node, setup_cmd, timeout=180, check=True)

    # 4) Verify isolated venv versions + standalone pilot import + HiGHS solve across nodes, and verify Paper 1 untouched
    verify_py = (
        "import sys, highspy, numpy as np, scipy; "
        f"sys.path.insert(0, {REMOTE_REPO_DIR!r}); "
        "from src.benchmarks.track_a_pilot_generator import get_highspy_version, build_pilot_48_manifest; "
        "h = highspy.Highs(); h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1); "
        "h.addVar(0.0, 1.0); h.changeColCost(0, -1.0); h.run(); "
        "assert abs(h.getInfo().objective_function_value + 1.0) < 1e-9; "
        "print(sys.version.split()[0], get_highspy_version(), np.__version__, scipy.__version__, len(build_pilot_48_manifest()))"
    )
    node_checks: Dict[str, Any] = {}
    for n in EXPLICIT_NODES:
        try:
            nrc, nout, nerr = scheduler.run_on(
                n,
                f"env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "
                f"LD_LIBRARY_PATH={shlex.quote(REMOTE_BASE_LIBDIR)} "
                f"{shlex.quote(REMOTE_BMP_PYTHON)} -c {shlex.quote(verify_py)}",
                timeout=25,
                check=False,
            )
            node_checks[n] = {"rc": nrc, "stdout": nout.strip(), "stderr": nerr.strip()}
        except Exception as exc:  # pragma: no cover
            node_checks[n] = {"rc": -1, "error": str(exc)}

    passing_nodes = [n for n, v in node_checks.items() if v.get("rc") == 0]
    if not passing_nodes or node_checks.get(probe_node, {}).get("rc") != 0:
        raise RuntimeError(f"Remote environment verification failed: {node_checks}")

    _, post_stat, _ = scheduler.run_on(
        probe_node,
        f"stat -c '%Y %n' {shlex.quote(PAPER1_ENV_PATH)} {shlex.quote(PAPER1_WORK_PATH)}",
        timeout=20,
    )
    paper1_untouched = pre_stat.strip() == post_stat.strip()
    if not paper1_untouched:
        raise AssertionError(f"Paper 1 stat changed! pre={pre_stat!r} post={post_stat!r}")

    print(
        json.dumps(
            {
                "remote_setup": "passed",
                "remote_bmp_venv": REMOTE_BMP_VENV,
                "remote_repo_dir": REMOTE_REPO_DIR,
                "sync_info": sync_info,
                "paper1_untouched": paper1_untouched,
                "paper1_stat": post_stat.strip().splitlines(),
                "node_checks": node_checks,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def cmd_sync_code(_args: argparse.Namespace) -> int:
    wheel_dir = Path("/tmp/bmp_wheelhouse_20261129")
    wheel_path = _download_highspy_wheel(wheel_dir)
    info = _sync_files_to_remote(wheel_path)
    print(json.dumps({"sync_only": "passed", **info}, indent=2), flush=True)
    return 0


def cmd_submit_pilot(args: argparse.Namespace) -> int:
    cmd_template = shlex.join(
        [
            "env",
            "OPENBLAS_NUM_THREADS=1",
            "OMP_NUM_THREADS=1",
            "MKL_NUM_THREADS=1",
            f"LD_LIBRARY_PATH={REMOTE_BASE_LIBDIR}",
            "PYTHONPATH=.",
            REMOTE_BMP_PYTHON,
            "-u",
            "experiments/run_tracka_pilot_shard.py",
            "shard",
            "--start",
            "{start}",
            "--end",
            "{end}",
            "--workers",
            "{workers}",
            "--work-dir",
            args.remote_run_dir,
            "--time-limit",
            str(args.time_limit),
        ]
    )
    sub_cmd = [
        sys.executable,
        str(SCHEDULER_PY),
        "submit-cpu-batch",
        "--items",
        "48",
        "--cmd-template",
        cmd_template,
        "--cwd",
        REMOTE_REPO_DIR,
        "--nodes",
        ",".join(EXPLICIT_NODES),
        "--signature",
        f"{args.signature_prefix}/{{start}}-{{end}}",
        "--description",
        "BMP TrackA 24/48/32 native pilot {node} [{start},{end})",
        "--ram-mb",
        str(args.ram_mb),
        "--project",
        "KG_op",
        "--skip-launch-staging",
        "--env-spec",
        "none",
        "--json",
    ]
    if args.dry_run:
        sub_cmd.append("--dry-run")

    proc = subprocess.run(sub_cmd, text=True, capture_output=True)
    print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr, flush=True)
    if proc.returncode != 0:
        return proc.returncode

    if not args.dry_run and args.dispatch_now:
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


def cmd_collect_summary(args: argparse.Namespace) -> int:
    """Aggregate 48 compact records on remote NFS and download ONLY the compact summary JSON."""
    scheduler = _load_scheduler_module()
    agg_cmd = shlex.join(
        [
            "env",
            "OPENBLAS_NUM_THREADS=1",
            "OMP_NUM_THREADS=1",
            "MKL_NUM_THREADS=1",
            f"LD_LIBRARY_PATH={REMOTE_BASE_LIBDIR}",
            f"PYTHONPATH={REMOTE_REPO_DIR}",
            REMOTE_BMP_PYTHON,
            "-u",
            f"{REMOTE_REPO_DIR}/experiments/run_tracka_pilot_shard.py",
            "aggregate",
            "--work-dir",
            args.remote_run_dir,
            "--summary-out",
            REMOTE_SUMMARY_JSON,
        ]
    )
    _, agg_out, _ = scheduler.run_on(args.probe_node, agg_cmd, timeout=60, check=True)
    print(agg_out, end="", flush=True)

    # Fetch ONLY the single compact summary JSON back locally (raw_instances remain on server!)
    LOCAL_SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + [
            "--",
            "rsync",
            "-a",
            "-e",
            shlex.join(SSH_CMD),
            f"{REMOTE_HOST}:{REMOTE_SUMMARY_JSON}",
            str(LOCAL_SUMMARY_OUT),
        ],
        check=True,
    )
    print(
        json.dumps(
            {
                "collected_local_summary": str(LOCAL_SUMMARY_OUT),
                "bytes_downloaded": LOCAL_SUMMARY_OUT.stat().st_size,
                "raw_trajectories_downloaded": 0,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)

    sub.add_parser("local-smoke", help="Run 1-instance deterministic local shape/gamma/callback smoke")

    s_setup = sub.add_parser("setup-remote", help="Provision bmp-py310-20261129 and sync pilot scripts")
    s_setup.add_argument("--probe-node", default="node002")

    sub.add_parser("sync-code", help="Sync updated pilot scripts to BMP_paper2_cluster")

    s_sub = sub.add_parser("submit-pilot", help="Submit 48-instance pilot via submit-cpu-batch")
    s_sub.add_argument("--remote-run-dir", default=REMOTE_PILOT_RUN_DIR)
    s_sub.add_argument("--signature-prefix", default="BMP_paper2/phase1a_tracka_pilot_48_v1")
    s_sub.add_argument("--ram-mb", type=int, default=24576)
    s_sub.add_argument("--time-limit", type=float, default=60.0)
    s_sub.add_argument("--dry-run", action="store_true")
    s_sub.add_argument("--dispatch-now", action="store_true")

    s_col = sub.add_parser("collect-summary", help="Aggregate on server and fetch compact summary JSON")
    s_col.add_argument("--probe-node", default="node002")
    s_col.add_argument("--remote-run-dir", default=REMOTE_PILOT_RUN_DIR)

    args = p.parse_args()
    if args.action == "local-smoke":
        return cmd_local_smoke(args)
    if args.action == "setup-remote":
        return cmd_setup_remote(args)
    if args.action == "sync-code":
        return cmd_sync_code(args)
    if args.action == "submit-pilot":
        return cmd_submit_pilot(args)
    if args.action == "collect-summary":
        return cmd_collect_summary(args)
    raise ValueError(args.action)


if __name__ == "__main__":
    raise SystemExit(main())
