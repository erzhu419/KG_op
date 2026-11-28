"""Cluster Environment Setup, Staging, Dispatch, Backfill & Collection for BMP Track A Pilots/Sweeps.

Strictly isolates Paper 2 (`Bidirectional_Meta_Pruner`) from Paper 1 (`SC-OLH-KG`):
- Remote code/work root: `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster`
- Remote Python venv: `/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129`
- Never touches `/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster` or
  `/home/zhengliang01/scheduleurm_work/conda_envs/scomp-mainline-py310-20261017`.
- Run-ID governance (GPT-6 Pro Round-2 §3.5):
  - Summary output path & local download path derive from `run_id` and NEVER overwrite
    `experiments/phase1a_tracka_pilot_48_summary.json`!
  - Propagates verified `source_commit` + file SHA-256 provenance to remote nodes.
  - Supports zero-resolve Pilot-48 backfill (`backfill-pilot48`) and Option-B 18-instance
    paired expansion sweep (`pilot18_exp_sweep_v1`) via `scheduleurm` `submit-cpu-batch` on
    `node001–node006` (`vram=0`, `OMP/MKL/OpenBLAS=1`, HiGHS `threads=1`).
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import urllib.request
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
REMOTE_WHEELS_DIR = f"{REMOTE_BMP_ROOT}/wheels"
REMOTE_PILOT48_RUN_DIR = f"{REMOTE_BMP_ROOT}/pilot_48_run_v1"
REMOTE_PILOT18_RUN_DIR = f"{REMOTE_BMP_ROOT}/pilot18_exp_sweep_v1"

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
PROTECTED_PILOT48_SUMMARY = BMP_ROOT / "experiments" / "phase1a_tracka_pilot_48_summary.json"
LOCAL_BACKFILL48_OUT = BMP_ROOT / "experiments" / "phase1a_tracka_pilot_48_backfill_metrics.json"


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


def resolve_summary_paths(
    run_id: str,
    remote_run_dir: Optional[str] = None,
    local_summary_out: Optional[str] = None,
) -> Tuple[str, str, Path]:
    """Derive `(remote_work_dir, remote_summary_json, local_summary_path)` strictly from `run_id`."""
    clean_id = run_id.strip()
    if not clean_id or "/" in clean_id or ".." in clean_id:
        raise ValueError(f"Invalid run_id={run_id!r}")
    if clean_id == "pilot_48_run_v1":
        raise RuntimeError(
            "run_id='pilot_48_run_v1' is a completed frozen cohort; refusing re-submission or summary overwrite!"
        )

    eff_remote_dir = remote_run_dir if remote_run_dir else f"{REMOTE_BMP_ROOT}/{clean_id}"
    if clean_id == "pilot18_exp_sweep_v1":
        default_filename = "phase1a_tracka_exp_sweep_18_summary.json"
    else:
        default_filename = f"{clean_id}_summary.json"

    remote_summary = f"{eff_remote_dir}/{default_filename}"
    eff_local = (
        Path(local_summary_out).resolve()
        if local_summary_out
        else (BMP_ROOT / "experiments" / default_filename).resolve()
    )
    if eff_local == PROTECTED_PILOT48_SUMMARY.resolve() or eff_local.name == PROTECTED_PILOT48_SUMMARY.name:
        raise RuntimeError(
            f"Refusing to target protected Pilot-48 summary {PROTECTED_PILOT48_SUMMARY}!"
        )
    return eff_remote_dir, remote_summary, eff_local


def cmd_local_smoke(_args: argparse.Namespace) -> int:
    """Verify standalone imports, 48-pilot bit-exact compatibility, 18-sweep pairing, and §5.2 LP diagnostics."""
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
    import numpy as np

    from experiments.run_tracka_pilot_shard import (
        build_expected_governance,
        solve_single_pilot_instance,
        verify_record_governance,
    )
    from src.benchmarks.track_a_pilot_generator import (
        build_exp_sweep_18_manifest,
        build_extensive_form_milp,
        build_pilot_48_manifest,
        compute_manifest_hash,
        generate_track_a_pilot_instance,
        verify_exp_sweep_18_pairing,
        verify_pairwise_non_dominance,
    )

    # 1) Verify 100% bit-identical backward compatibility with frozen 48-instance pilot summary
    manifest48 = build_pilot_48_manifest()
    assert len(manifest48) == 48, f"Expected 48 manifest items, got {len(manifest48)}"
    assert len({m["seed"] for m in manifest48}) == 48, "All 48 pilot seeds must be distinct"

    saved_48 = json.loads(PROTECTED_PILOT48_SUMMARY.read_text(encoding="utf-8"))
    saved_by_idx = {int(r["instance_index"]): r for r in saved_48["instances_compact"]}
    assert len(saved_by_idx) == 48

    head_gen_src = subprocess.check_output(
        [
            "git",
            "-C",
            str(KG_OP_ROOT),
            "show",
            "HEAD:Bidirectional_Meta_Pruner/src/benchmarks/track_a_pilot_generator.py",
        ],
        text=True,
    )
    head_ns: Dict[str, Any] = {}
    exec(head_gen_src, head_ns)

    max_gamma_err_48 = 0.0
    for item in manifest48:
        inst = generate_track_a_pilot_instance(
            instance_id=item["instance_id"],
            gamma=item["gamma"],
            lambda_F=item["lambda_F"],
            xi=item["xi"],
            seed=item["seed"],
            cell_id=item["cell_id"],
        )
        head_inst = head_ns["generate_track_a_pilot_instance"](
            instance_id=item["instance_id"],
            gamma=item["gamma"],
            lambda_F=item["lambda_F"],
            xi=item["xi"],
            seed=item["seed"],
            cell_id=item["cell_id"],
        )
        err = abs(inst.gamma_realized - item["gamma"])
        max_gamma_err_48 = max(max_gamma_err_48, err)
        assert err < 1e-9
        ref_rec = saved_by_idx[int(item["instance_index"])]
        assert inst.instance_id == ref_rec["instance_id"]
        assert inst.seed == int(ref_rec["seed"])
        assert inst.instance_hash == head_inst.instance_hash == ref_rec["instance_hash"], (
            f"Backward compatibility broken on {inst.instance_id}: "
            f"{inst.instance_hash} != {ref_rec['instance_hash']}"
        )
        assert inst.scenario_hash == head_inst.scenario_hash, (
            f"Scenario hash compatibility vs HEAD broken on {inst.instance_id}"
        )
        assert np.array_equal(inst.demands, head_inst.demands)
        assert np.array_equal(inst.expansion_cost, head_inst.expansion_cost)
        audit = verify_pairwise_non_dominance(inst)
        assert audit["non_duplicate_ok"] and audit["non_dominated_ok"]

    # 2) Verify Option-B 18-instance paired expansion sweep manifest & strict bit-identical pairing
    manifest18 = build_exp_sweep_18_manifest()
    pair_report = verify_exp_sweep_18_pairing(manifest18)
    assert pair_report["all_bit_identical_paired_ok"] is True
    assert pair_report["disjoint_from_pilot_48_seeds"] is True
    assert pair_report["all_pairwise_non_dominated_ok"] is True
    assert pair_report["max_gamma_abs_error"] < 1e-9

    # 3) Verify extensive-form dims, governance verification, and §5.2 LP diagnostics on 1 sweep item
    spec0 = manifest18[0]
    inst0 = generate_track_a_pilot_instance(
        instance_id=spec0["instance_id"],
        gamma=spec0["gamma"],
        lambda_F=spec0["lambda_F"],
        xi=spec0["xi"],
        seed=spec0["seed"],
        cell_id=spec0["cell_id"],
        expansion_cap_ratio=spec0["expansion_cap_ratio"],
        lambda_E=spec0["lambda_E"],
    )
    _, _, dims = build_extensive_form_milp(inst0, time_limit=1.0)
    assert dims["n_cols"] == 38448 and dims["n_rows"] == 2328, f"Bad dims: {dims}"

    mhash18 = compute_manifest_hash(manifest18)
    src_commit = _get_local_git_commit()
    gov0 = build_expected_governance(
        suite="exp_sweep_18",
        run_id="local_smoke_exp_sweep_v1",
        manifest_hash=mhash18,
        source_commit=src_commit,
        spec=spec0,
        time_limit=1.5,
        mip_rel_gap=1e-4,
    )
    compact0, raw0 = solve_single_pilot_instance(
        spec0, time_limit=1.5, mip_rel_gap=1e-4, governance=gov0
    )
    assert compact0["callback_registered_ok"] is True
    verify_record_governance(compact0, gov0, "smoke-compact")
    verify_record_governance(raw0, gov0, "smoke-raw")
    assert compact0["lp_verify_sec"] != "+inf" and compact0["lp_completion_sec"] != "+inf"
    json.dumps(compact0, allow_nan=False)

    print(
        json.dumps(
            {
                "local_smoke": "passed",
                "standalone_imports_verified": True,
                "pilot48_backward_compat_48_of_48_hashes_exact": True,
                "max_gamma_abs_error_across_48": max_gamma_err_48,
                "exp_sweep_18_manifest_hash": mhash18,
                "exp_sweep_18_dev_seeds": pair_report["dev_base_seeds"],
                "exp_sweep_18_strict_pairing_verified": True,
                "extensive_dims": dims,
                "smoke_lp_verify_sec": compact0["lp_verify_sec"],
                "smoke_lp_completion_sec": compact0["lp_completion_sec"],
                "smoke_f_int": compact0["f_int"],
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


def _sync_code_only_to_remote() -> Dict[str, Any]:
    """Sync ONLY the owned pilot/sweep Python scripts + provenance JSON to BMP_paper2_cluster."""
    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + [
            "--",
            "ssh",
            "-n",
            *SSH_CMD[1:],
            REMOTE_HOST,
            shlex.join(["mkdir", "-p", f"{REMOTE_REPO_DIR}/experiments", f"{REMOTE_REPO_DIR}/src/benchmarks"]),
        ],
        check=True,
    )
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
        tmp_prov_path = Path(tf.name)
    try:
        subprocess.run(
            transport
            + [
                "--",
                "rsync",
                "-a",
                "-e",
                shlex.join(SSH_CMD),
                str(tmp_prov_path),
                f"{REMOTE_HOST}:{REMOTE_REPO_DIR}/experiments/.bmp_code_provenance.json",
            ],
            check=True,
        )
    finally:
        tmp_prov_path.unlink(missing_ok=True)

    return {
        "source_commit": src_commit,
        "repo_files_uploaded": rel_files,
        "files_sha256": prov_payload["files_sha256"],
    }


def _sync_files_to_remote(wheel_path: Path) -> Dict[str, Any]:
    """Upload verified highspy wheel + owned pilot Python files to BMP_paper2_cluster."""
    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + ["--", "ssh", "-n", *SSH_CMD[1:], REMOTE_HOST, shlex.join(["mkdir", "-p", REMOTE_WHEELS_DIR, REMOTE_REPO_DIR])],
        check=True,
    )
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
    code_info = _sync_code_only_to_remote()
    return {
        "wheel_uploaded": wheel_path.name,
        "wheel_bytes": wheel_path.stat().st_size,
        **code_info,
    }


def cmd_setup_remote(args: argparse.Namespace) -> int:
    scheduler = _load_scheduler_module()
    probe_node = args.probe_node

    _, pre_stat, _ = scheduler.run_on(
        probe_node,
        f"stat -c '%Y %n' {shlex.quote(PAPER1_ENV_PATH)} {shlex.quote(PAPER1_WORK_PATH)}",
        timeout=20,
    )

    wheel_dir = Path("/tmp/bmp_wheelhouse_20261129")
    wheel_path = _download_highspy_wheel(wheel_dir)
    sync_info = _sync_files_to_remote(wheel_path)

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
        f"{shlex.quote(REMOTE_BMP_PYTHON)} -c {shlex.quote(unpack_py)}"
    )
    scheduler.run_on(probe_node, setup_cmd, timeout=180, check=True)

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
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def cmd_sync_code(_args: argparse.Namespace) -> int:
    info = _sync_code_only_to_remote()
    print(json.dumps({"sync_only": "passed", **info}, indent=2), flush=True)
    return 0


def cmd_backfill_pilot48(args: argparse.Namespace) -> int:
    """Run Task 1 zero-resolve backfill on remote NFS `pilot_48_run_v1/raw_instances/` and fetch compact JSON."""
    scheduler = _load_scheduler_module()
    src_commit = _get_local_git_commit()

    _, pre_stat, _ = scheduler.run_on(
        args.probe_node,
        f"stat -c '%Y %n' {shlex.quote(PAPER1_ENV_PATH)} {shlex.quote(PAPER1_WORK_PATH)}",
        timeout=20,
    )

    remote_backfill_json = f"{REMOTE_PILOT48_RUN_DIR}/phase1a_tracka_pilot_48_backfill_metrics.json"
    bf_cmd = shlex.join(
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
            "backfill-pilot48",
            "--work-dir",
            REMOTE_PILOT48_RUN_DIR,
            "--backfill-out",
            remote_backfill_json,
            "--source-commit",
            src_commit,
        ]
    )
    _, bf_out, _ = scheduler.run_on(args.probe_node, bf_cmd, timeout=60, check=True)
    print(bf_out, end="", flush=True)

    out_local = Path(args.local_out).resolve()
    if out_local == PROTECTED_PILOT48_SUMMARY.resolve():
        raise RuntimeError("Refusing to overwrite phase1a_tracka_pilot_48_summary.json!")
    out_local.parent.mkdir(parents=True, exist_ok=True)

    transport = [sys.executable, str(TRANSPORT_PY)]
    subprocess.run(
        transport
        + [
            "--",
            "rsync",
            "-a",
            "-e",
            shlex.join(SSH_CMD),
            f"{REMOTE_HOST}:{remote_backfill_json}",
            str(out_local),
        ],
        check=True,
    )

    _, post_stat, _ = scheduler.run_on(
        args.probe_node,
        f"stat -c '%Y %n' {shlex.quote(PAPER1_ENV_PATH)} {shlex.quote(PAPER1_WORK_PATH)}",
        timeout=20,
    )
    assert pre_stat.strip() == post_stat.strip(), "Paper 1 stat changed!"

    print(
        json.dumps(
            {
                "collected_local_backfill": str(out_local),
                "bytes_downloaded": out_local.stat().st_size,
                "raw_trajectories_downloaded": 0,
                "paper1_untouched": True,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def cmd_submit_pilot(args: argparse.Namespace) -> int:
    remote_work_dir, _, _ = resolve_summary_paths(
        run_id=args.run_id,
        remote_run_dir=args.remote_run_dir,
        local_summary_out=None,
    )
    src_commit = _get_local_git_commit()
    n_items = 18 if args.suite == "exp_sweep_18" else 48
    sig_prefix = args.signature_prefix or f"BMP_paper2/{args.run_id}"

    cmd_parts = [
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
        "--suite",
        args.suite,
        "--run-id",
        args.run_id,
        "--source-commit",
        src_commit,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
        "--work-dir",
        remote_work_dir,
        "--time-limit",
        str(args.time_limit),
        "--mip-rel-gap",
        str(args.mip_rel_gap),
    ]
    if args.base_seed is not None:
        cmd_parts.extend(["--base-seed", str(args.base_seed)])
    cmd_template = shlex.join(cmd_parts)

    sub_cmd = [
        sys.executable,
        str(SCHEDULER_PY),
        "submit-cpu-batch",
        "--items",
        str(n_items),
        "--cmd-template",
        cmd_template,
        "--cwd",
        REMOTE_REPO_DIR,
        "--nodes",
        ",".join(EXPLICIT_NODES),
        "--signature",
        f"{sig_prefix}/{{start}}-{{end}}",
        "--description",
        f"BMP TrackA {args.run_id} {{node}} [{{start}},{{end}})",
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
    """Aggregate compact records on remote NFS with run_id verification and fetch ONLY compact summary JSON."""
    scheduler = _load_scheduler_module()
    remote_work_dir, remote_summary_json, local_summary_out = resolve_summary_paths(
        run_id=args.run_id,
        remote_run_dir=args.remote_run_dir,
        local_summary_out=args.local_summary_out,
    )
    src_commit = _get_local_git_commit()

    agg_parts = [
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
        "--suite",
        args.suite,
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
    ]
    if args.base_seed is not None:
        agg_parts.extend(["--base-seed", str(args.base_seed)])

    _, agg_out, _ = scheduler.run_on(args.probe_node, shlex.join(agg_parts), timeout=60, check=True)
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
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "suite": args.suite,
                "collected_local_summary": str(local_summary_out),
                "bytes_downloaded": local_summary_out.stat().st_size,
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

    sub.add_parser("local-smoke", help="Verify standalone AST, 48-pilot exact hashes, 18-sweep pairing, & §5.2 LPs")

    s_setup = sub.add_parser("setup-remote", help="Provision bmp-py310-20261129 and sync pilot scripts")
    s_setup.add_argument("--probe-node", default="node002")

    sub.add_parser("sync-code", help="Sync updated pilot/sweep scripts + provenance to BMP_paper2_cluster")

    s_bf = sub.add_parser(
        "backfill-pilot48",
        help="Run zero-resolve backfill on remote pilot_48_run_v1/raw_instances and fetch compact JSON",
    )
    s_bf.add_argument("--probe-node", default="node002")
    s_bf.add_argument("--local-out", default=str(LOCAL_BACKFILL48_OUT))

    s_sub = sub.add_parser("submit-pilot", help="Submit Track A batch via scheduleurm submit-cpu-batch")
    s_sub.add_argument("--suite", choices=["pilot48", "exp_sweep_18"], default="exp_sweep_18")
    s_sub.add_argument("--run-id", default="pilot18_exp_sweep_v1")
    s_sub.add_argument("--remote-run-dir", default=None)
    s_sub.add_argument("--signature-prefix", default=None)
    s_sub.add_argument("--ram-mb", type=int, default=16384)
    s_sub.add_argument("--time-limit", type=float, default=60.0)
    s_sub.add_argument("--mip-rel-gap", type=float, default=1e-4)
    s_sub.add_argument("--base-seed", type=int, default=None)
    s_sub.add_argument("--dry-run", action="store_true")
    s_sub.add_argument("--dispatch-now", action="store_true")

    s_col = sub.add_parser("collect-summary", help="Aggregate on server and fetch compact summary JSON")
    s_col.add_argument("--probe-node", default="node002")
    s_col.add_argument("--suite", choices=["pilot48", "exp_sweep_18"], default="exp_sweep_18")
    s_col.add_argument("--run-id", default="pilot18_exp_sweep_v1")
    s_col.add_argument("--remote-run-dir", default=None)
    s_col.add_argument("--local-summary-out", default=None)
    s_col.add_argument("--time-limit", type=float, default=60.0)
    s_col.add_argument("--mip-rel-gap", type=float, default=1e-4)
    s_col.add_argument("--base-seed", type=int, default=None)

    args = p.parse_args()
    if args.action == "local-smoke":
        return cmd_local_smoke(args)
    if args.action == "setup-remote":
        return cmd_setup_remote(args)
    if args.action == "sync-code":
        return cmd_sync_code(args)
    if args.action == "backfill-pilot48":
        return cmd_backfill_pilot48(args)
    if args.action == "submit-pilot":
        return cmd_submit_pilot(args)
    if args.action == "collect-summary":
        return cmd_collect_summary(args)
    raise ValueError(args.action)


if __name__ == "__main__":
    raise SystemExit(main())
