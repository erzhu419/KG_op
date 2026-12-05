"""Immutable Snapshot Sync & `scheduleurm submit-cpu-batch` Dispatcher for Candidate 3 (`SR-SWO`).

Enforces:
  - Disjoint remote root `/home/zhengliang01/scheduleurm_work/Paper3_Research_Program_cluster/candidate3_streaming_recert`
  - Dedicated branch `paper3/streaming-recert-swo`
  - Explicit `node001..node006`, `vram=0`, single-threaded `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB=1`,
    live free physical cores (never `--use-total-cores`)
  - Read-only `--dry-run` (zero remote SSH/staging writes)
  - Atomic `mkdir` ownership claim + `git archive` staging + immutable `chmod a-w` snapshot + remote digest verification
  - 5-root canonical `realpath -m` disjointness + nanosecond `stat` isolation guard across Paper 1,
    Paper 2, archived `Latent_Stalactite_BO`, archived `candidate2_causal_blanket`, and archived
    `candidate1_progressive_fidelity`
  - Scheduled CPU-pool `collect_c3` via `scheduler.py submit` + `cd {snap_dir};` + atomic exclusive POSIX `ln`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
from textwrap import dedent
from typing import Dict

from experiments.run_c3_qual_probe import (
    C3_CELLS,
    C3_CODE_FILES,
    C3_QUAL_FAIL_VERDICT,
    C3_QUAL_PASS_VERDICT,
    C3_QUAL_SEEDS,
    C3_QUAL_SPEC_CONTRACT,
    C3_ROOT,
    C3_SCHEMA_VERSION,
    _load_strict_json_object,
    _update_code_digest,
    _write_json_exclusive,
    build_c3_jobs_payload,
    build_c3_manifest,
    compute_code_sha256,
    compute_jobs_sha256,
    compute_spec_sha256,
    is_c3_code_path,
    validate_run_id,
)
from src.benchmarks.nonstationary_ops_benchmarks import (
    DEFAULT_R_POP,
    verify_c3_population_regime_separation,
)

P3_PROGRAM_ROOT = C3_ROOT.parent
KG_OP_ROOT = P3_PROGRAM_ROOT.parent
SCHEDULEURM_SKILL = KG_OP_ROOT.parent / "scheduleurm" / "skill"
SCHEDULER_PY = SCHEDULEURM_SKILL / "scheduler.py"
TRANSPORT_PY = SCHEDULEURM_SKILL / "transport_exec.py"

REMOTE_HOST = "zhengliang01@202.197.46.16"
SSH_CMD = ["ssh", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-J", "jtl110gpu"]
REMOTE_C3_ROOT = (
    "/home/zhengliang01/scheduleurm_work/Paper3_Research_Program_cluster/candidate3_streaming_recert"
)
REMOTE_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/mcwm-cpu-py310-v1/bin/python"
EXPLICIT_NODES = "node001,node002,node003,node004,node005,node006"
C3_GIT_BRANCH = "paper3/streaming-recert-swo"
C3_GIT_PREFIX = "Paper3_Research_Program/candidate3_streaming_recert"

FROZEN_REMOTE_ROOTS = (
    "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster",
    "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster",
    "/home/zhengliang01/scheduleurm_work/L15_Stalactite_BO_paper3_cluster",
    "/home/zhengliang01/scheduleurm_work/Paper3_Research_Program_cluster/candidate2_causal_blanket",
    "/home/zhengliang01/scheduleurm_work/Paper3_Research_Program_cluster/candidate1_progressive_fidelity",
)


def resolve_c3_run_paths(run_id: str) -> Dict[str, str]:
    clean = validate_run_id(run_id)
    run_dir = f"{REMOTE_C3_ROOT}/{clean}"
    return {
        "run_id": clean,
        "run_dir": run_dir,
        "snap_dir": f"{run_dir}/repo_snapshot",
        "stage_snap_dir": f"{run_dir}/.staging_snap",
        "shards_dir": f"{run_dir}/shards",
        "collect_dir": f"{run_dir}/collect",
        "jobs_file": f"{run_dir}/jobs.jsonl",
        "stage_jobs_file": f"{run_dir}/.staging_jobs.jsonl",
        "manifest_file": f"{run_dir}/approved_c3_manifest.json",
        "stage_manifest_file": f"{run_dir}/.staging_manifest.json",
        "summary_json": f"{run_dir}/collect/c3_qual_probe_summary.json",
    }


def _check_canonical_disjointness(canonical: list[PurePosixPath]) -> None:
    expected_len = 2 + len(FROZEN_REMOTE_ROOTS)
    if len(canonical) != expected_len or any(not path.is_absolute() for path in canonical):
        raise RuntimeError("Could not canonicalize all Candidate 3 and 5 frozen remote roots")
    for candidate in canonical[:2]:
        for frozen in canonical[2:]:
            if candidate.is_relative_to(frozen) or frozen.is_relative_to(candidate):
                raise RuntimeError(f"Candidate 3 remote root overlaps a frozen root: {candidate} vs {frozen}")


def _verify_remote_root_disjointness(sched_mod, run_dir: str) -> None:
    roots = (REMOTE_C3_ROOT, run_dir, *FROZEN_REMOTE_ROOTS)
    cmd = "realpath -m -- " + shlex.join(roots)
    _, out, _ = sched_mod.run_on("node001", cmd, timeout=20, check=True)
    canonical = [PurePosixPath(path) for path in out.splitlines()]
    _check_canonical_disjointness(canonical)


def _frozen_roots_stat(sched_mod) -> str:
    quoted = " ".join(shlex.quote(p) for p in FROZEN_REMOTE_ROOTS)
    cmd = (
        f"set -euo pipefail; for p in {quoted}; do "
        'p=$(realpath -m -- "$p"); '
        'if [ -e "$p" ]; then stat -c \'%Y %z %i %n %y\' -- "$p"; else echo "ABSENT $p"; fi; done'
    )
    _, out, _ = sched_mod.run_on("node001", cmd, timeout=20, check=True)
    return out.strip()


def _load_scheduler():
    if str(SCHEDULEURM_SKILL) not in sys.path:
        sys.path.insert(0, str(SCHEDULEURM_SKILL))
    import scheduler  # type: ignore

    return scheduler


def _verify_committed_branch_digests(expected_code_sha: str, expected_spec_sha: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(KG_OP_ROOT), "rev-parse", C3_GIT_BRANCH],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"Dedicated branch {C3_GIT_BRANCH!r} must be committed before staging!")
    git_sha = proc.stdout.strip()

    tree = subprocess.run(
        ["git", "-C", str(KG_OP_ROOT), "ls-tree", "-r", "--name-only", "-z", git_sha, "--", C3_GIT_PREFIX],
        capture_output=True,
        check=True,
    ).stdout
    rel_paths = sorted(os.fsdecode(p).removeprefix(f"{C3_GIT_PREFIX}/") for p in tree.split(b"\0") if p)
    code_paths = [rel for rel in rel_paths if is_c3_code_path(rel)]
    missing = sorted(set(C3_CODE_FILES) - set(code_paths))
    if missing:
        raise RuntimeError(f"Missing required Candidate 3 files in committed tree: {missing}")

    def committed_blob(rel: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(KG_OP_ROOT), "show", f"{git_sha}:{C3_GIT_PREFIX}/{rel}"],
            capture_output=True,
            check=True,
        ).stdout

    code_h = hashlib.sha256()
    for rel in code_paths:
        _update_code_digest(code_h, rel, committed_blob(rel))

    spec_h = hashlib.sha256()
    canonical = json.dumps(C3_QUAL_SPEC_CONTRACT, sort_keys=True, separators=(",", ":"), allow_nan=False)
    spec_h.update(b"C3_QUAL_SPEC_CONTRACT\0")
    spec_h.update(canonical.encode("utf-8"))
    spec_h.update(b"\0")
    for rel in rel_paths:
        if Path(rel).parent == Path("docs") and rel.endswith(".md"):
            spec_h.update(rel.encode("utf-8"))
            spec_h.update(b"\0")
            spec_h.update(committed_blob(rel))
            spec_h.update(b"\0")

    if code_h.hexdigest() != expected_code_sha or spec_h.hexdigest() != expected_spec_sha:
        raise RuntimeError(
            f"Worktree differs from committed {C3_GIT_BRANCH} ({git_sha[:12]})! Commit before staging."
        )
    return git_sha


def stage_and_submit_c3(
    run_id: str,
    ram_mb: int = 8192,
    dry_run: bool = False,
) -> None:
    paths = resolve_c3_run_paths(run_id)
    clean = paths["run_id"]
    jobs_payload = build_c3_jobs_payload(C3_QUAL_SEEDS)
    n_items = len(C3_CELLS) * len(C3_QUAL_SEEDS)
    manifest = build_c3_manifest(clean, repo_root=C3_ROOT)
    manifest_payload = json.dumps(manifest, indent=2, allow_nan=False) + "\n"

    expected_code_sha = str(manifest["code_sha256"])
    expected_spec_sha = str(manifest["spec_sha256"])
    expected_jobs_sha = str(manifest["jobs_sha256"])
    assert expected_jobs_sha == compute_jobs_sha256(jobs_payload)
    expected_manifest_sha = hashlib.sha256(manifest_payload.encode("utf-8")).hexdigest()

    if not dry_run:
        population = verify_c3_population_regime_separation(R_pop=DEFAULT_R_POP)
        if population.get("all_gates_pass") is not True:
            raise RuntimeError(f"Pre-optimization Gate 4 failed: {population.get('failures')}")
        git_sha = _verify_committed_branch_digests(expected_code_sha, expected_spec_sha)
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "snapshot.tar"
            with archive.open("wb") as fh:
                subprocess.run(
                    ["git", "-C", str(KG_OP_ROOT), "archive", "--format=tar", git_sha, C3_GIT_PREFIX],
                    stdout=fh,
                    check=True,
                )
            with tarfile.open(archive, "r:") as tf:
                for member in tf.getmembers():
                    if not (member.isdir() or member.isfile()):
                        raise RuntimeError(f"Non-regular path in committed Candidate 3 archive: {member.name}")
                tf.extractall(td, filter="data")
            extracted_snap = Path(td) / C3_GIT_PREFIX
            if (compute_code_sha256(extracted_snap), compute_spec_sha256(extracted_snap)) != (
                expected_code_sha,
                expected_spec_sha,
            ):
                raise RuntimeError("Git archive does not match verified committed Candidate 3 digests")

            sched = _load_scheduler()
            _verify_remote_root_disjointness(sched, paths["run_dir"])
            pre_stat = _frozen_roots_stat(sched)
            claim_cmd = (
                f"set -euo pipefail; mkdir -p {shlex.quote(REMOTE_C3_ROOT)} && "
                f"mkdir {shlex.quote(paths['run_dir'])} && "
                f"mkdir {shlex.quote(paths['stage_snap_dir'])} {shlex.quote(paths['shards_dir'])} {shlex.quote(paths['collect_dir'])}"
            )
            rc, _, err = sched.run_on("node001", claim_cmd, timeout=20, check=False)
            if rc != 0:
                raise RuntimeError(f"Atomic claim failed for {paths['run_dir']}: rc={rc} err={err}")

            transport = [sys.executable, str(TRANSPORT_PY)]
            subprocess.run(
                [
                    *transport,
                    "--bulk",
                    "--",
                    "rsync",
                    "-az",
                    "-e",
                    shlex.join(SSH_CMD),
                    "--exclude",
                    "__pycache__/",
                    "--exclude",
                    ".pytest_cache/",
                    "--exclude",
                    "results/",
                    f"{extracted_snap}/",
                    f"{REMOTE_HOST}:{paths['stage_snap_dir']}/",
                ],
                check=True,
            )
            jf = Path(td) / "jobs.jsonl"
            mf = Path(td) / "approved_c3_manifest.json"
            jf.write_text(jobs_payload, encoding="utf-8")
            mf.write_text(manifest_payload, encoding="utf-8")
            for lf, rp in ((jf, paths["stage_jobs_file"]), (mf, paths["stage_manifest_file"])):
                subprocess.run(
                    [*transport, "--", "rsync", "-az", "-e", shlex.join(SSH_CMD), str(lf), f"{REMOTE_HOST}:{rp}"],
                    check=True,
                )

        freeze_cmd = (
            f"set -euo pipefail; "
            f"chmod -R a-w {shlex.quote(paths['stage_snap_dir'])} {shlex.quote(paths['stage_jobs_file'])} {shlex.quote(paths['stage_manifest_file'])} && "
            f"mv -n {shlex.quote(paths['stage_snap_dir'])} {shlex.quote(paths['snap_dir'])} && "
            f"mv -n {shlex.quote(paths['stage_jobs_file'])} {shlex.quote(paths['jobs_file'])} && "
            f"mv -n {shlex.quote(paths['stage_manifest_file'])} {shlex.quote(paths['manifest_file'])} && "
            f"chmod a-w {shlex.quote(paths['run_dir'])}"
        )
        sched.run_on("node001", freeze_cmd, timeout=30, check=True)

        verify_py = dedent(f"""\
            import hashlib
            import json
            import os
            from pathlib import Path
            from experiments.run_c3_qual_probe import compute_code_sha256, compute_spec_sha256

            m_bytes = Path({paths['manifest_file']!r}).read_bytes()
            m = json.loads(m_bytes)
            m_sha = hashlib.sha256(m_bytes).hexdigest()
            j_sha = hashlib.sha256(Path({paths['jobs_file']!r}).read_bytes()).hexdigest()
            c_sha = compute_code_sha256(Path({paths['snap_dir']!r}))
            s_sha = compute_spec_sha256(Path({paths['snap_dir']!r}))
            if m['run_id'] != {clean!r} or m_sha != {expected_manifest_sha!r}:
                raise ValueError('Remote manifest identity mismatch')
            for field, actual, expected in (
                ('jobs_sha256', j_sha, {expected_jobs_sha!r}),
                ('code_sha256', c_sha, {expected_code_sha!r}),
                ('spec_sha256', s_sha, {expected_spec_sha!r}),
            ):
                if actual != expected or m[field] != expected:
                    raise ValueError(f'Remote {{field}} mismatch: {{actual}} != {{expected}}')
            for p_chk in ({paths['run_dir']!r}, {paths['snap_dir']!r}, {paths['jobs_file']!r}, {paths['manifest_file']!r}):
                if os.access(p_chk, os.W_OK):
                    raise ValueError(f'Writable staged path: {{p_chk}}')
            print('C3_REMOTE_DIGEST_OK', c_sha[:12], s_sha[:12], j_sha[:12], m_sha[:12])
            """)
        rc, out, err = sched.run_on(
            "node001",
            f"set -euo pipefail; cd {shlex.quote(paths['snap_dir'])} && "
            f"PYTHONPATH={shlex.quote(paths['snap_dir'])} {REMOTE_PYTHON} -B -c {shlex.quote(verify_py)}",
            timeout=30,
            check=False,
        )
        if rc != 0:
            raise RuntimeError(f"Remote digest verification failed: rc={rc} out={out} err={err}")
        post_stat = _frozen_roots_stat(sched)
        if pre_stat != post_stat:
            raise RuntimeError(f"Isolation violation on frozen remote roots!\nPRE={pre_stat}\nPOST={post_stat}")
        print(f"[C3 STAGED] {paths['snap_dir']} git={git_sha[:12]} items={n_items} {out.strip()}", flush=True)

    cmd_template = (
        f"env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        f"MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "
        f"PYTHONPATH={paths['snap_dir']} {REMOTE_PYTHON} -B -m experiments.run_c3_qual_probe "
        f"run-range --jobs-file {paths['jobs_file']} --manifest {paths['manifest_file']} "
        f"--start {{start}} --end {{end}} --workers {{workers}} --out-dir {paths['shards_dir']}"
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
        paths["snap_dir"],
        "--signature",
        f"P3_C3Qual/{clean}/shard_{{shard_index}}_{{node}}",
        "--description",
        f"Paper3 C3 SR-SWO Qual {clean} [{{start}}:{{end}}]",
        "--nodes",
        EXPLICIT_NODES,
        "--ram-mb",
        str(ram_mb),
        "--project",
        "Paper3_Research_Program",
        "--env-spec",
        "none",
        "--skip-launch-staging",
        "--allow-no-ckpt",
        "--allow-no-resume",
    ]
    if dry_run:
        print(f"[C3 DRY RUN] Live free-core sizing deferred to submit.\n{shlex.join(submit_cmd)}", flush=True)
        return

    proc = subprocess.run(submit_cmd, check=True, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr, flush=True)
    tids = re.findall(r"(?m)^submitted\s+(t\d+)\b", proc.stdout or "")
    if not tids:
        raise RuntimeError(f"No task IDs parsed from submit-cpu-batch:\n{proc.stdout}")
    disp_cmd = ["python3", str(SCHEDULER_PY), "dispatch"]
    for tid in tids:
        disp_cmd.extend(["--task-id", tid])
    subprocess.run(disp_cmd, check=True)
    print(f"[C3 DISPATCHED] task_ids={tids}", flush=True)


def collect_c3(run_id: str, local_out_json: str) -> None:
    paths = resolve_c3_run_paths(run_id)
    local_p = Path(local_out_json)
    if local_p.exists():
        raise FileExistsError(f"Refusing repeat collection over existing file: {local_p}")

    sched = _load_scheduler()
    _verify_remote_root_disjointness(sched, paths["run_dir"])
    pre_stat = _frozen_roots_stat(sched)
    primary_exc: BaseException | None = None
    try:
        pulled, loc_sha = _fetch_c3_summary(sched, paths)
    except BaseException as exc:
        primary_exc = exc
        raise
    finally:
        try:
            post_stat = _frozen_roots_stat(sched)
        except BaseException as stat_exc:
            if primary_exc is not None:
                raise RuntimeError(
                    f"Post-collection frozen-roots stat failed: {stat_exc}\nPrimary collection error:\n{primary_exc}"
                ) from primary_exc
            raise
        if pre_stat != post_stat:
            msg = f"Isolation violation on frozen remote roots!\nPRE={pre_stat}\nPOST={post_stat}"
            if primary_exc is not None:
                raise RuntimeError(f"{msg}\nPrimary collection error:\n{primary_exc}") from primary_exc
            raise RuntimeError(msg)

    _write_json_exclusive(local_p, pulled.decode("utf-8"))
    print(f"[PULLED C3 SUMMARY] {paths['summary_json']} -> {local_p} (sha256={loc_sha[:16]})", flush=True)


def _collection_task_error(tid: str, reason: str) -> RuntimeError:
    log = subprocess.run(
        ["python3", str(SCHEDULER_PY), "task-log", tid, "-n", "120"],
        capture_output=True, text=True, check=False,
    )
    return RuntimeError(f"C3 collection task {tid}: {reason}\nScheduler task log:\n{log.stdout}{log.stderr}")


def _fetch_c3_summary(sched, paths: Dict[str, str]) -> tuple[bytes, str]:
    expected_n = len(C3_CELLS) * len(C3_QUAL_SEEDS)
    rem_summary = paths["summary_json"]
    snap_dir = shlex.quote(paths["snap_dir"])
    shards_dir = shlex.quote(paths["shards_dir"])
    collect_dir = shlex.quote(paths["collect_dir"])
    summary_path = shlex.quote(rem_summary)

    precheck_cmd = dedent(f"""\
        set -euo pipefail
        if [ -e {summary_path} ]; then
            printf '%s\\n' SUMMARY_EXISTS
        else
            cd {snap_dir};
            n_sh=$(find {shards_dir} -maxdepth 1 -type f -name '*.json' | wc -l)
            if [ "$n_sh" -ne {expected_n} ]; then
                echo "INCOMPLETE_COHORT:$n_sh/{expected_n}" >&2
                exit 22
            fi
            printf '%s\\n' READY_TO_COLLECT
        fi
        """)
    rc, out, err = sched.run_on("node001", precheck_cmd, timeout=20, check=False)
    if rc != 0:
        raise RuntimeError(f"C3 collection precheck failed (rc={rc}): {err.strip()}")

    tid = None
    if out.strip() == "READY_TO_COLLECT":
        collect_cmd = dedent(f"""\
            set -euo pipefail
            cd {snap_dir};
            collect_dir={collect_dir}
            rem_summary={summary_path}
            if [ ! -e "$rem_summary" ]; then
                pending="${{collect_dir}}/.pending_summary.$$.$(date +%s%N).$(hostname).json"
                trap 'rm -f "$pending"' EXIT
                env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \\
                    PYTHONPATH={snap_dir} {shlex.quote(REMOTE_PYTHON)} -B -m experiments.run_c3_qual_probe aggregate \\
                    --shards-dir {shards_dir} --manifest {shlex.quote(paths['manifest_file'])} --out-json "$pending" || {{
                    rc=$?
                    if [ -s "$pending" ]; then cat -- "$pending" >&2; fi
                    exit "$rc"
                }}
                chmod a-w "$pending"
                if ! ln "$pending" "$rem_summary"; then
                    [ -f "$rem_summary" ] || exit 1
                fi
                rm -f "$pending"
                trap - EXIT
            fi
            [ -f "$rem_summary" ]
            chmod -R a-w {shards_dir} "$collect_dir"
            """)
        scheduler_cli = ["python3", str(SCHEDULER_PY)]
        submit_cmd = [
            *scheduler_cli,
            "submit",
            "--cmd",
            collect_cmd,
            "--cwd",
            paths["snap_dir"],
            "--vram",
            "0",
            "--cpu",
            "1",
            "--ram-mb",
            "8192",
            "--project",
            "Paper3_Research_Program",
            "--env-spec",
            "none",
            "--skip-launch-staging",
            "--allow-no-ckpt",
            "--allow-no-resume",
            "--allow-duplicate",
            "--signature",
            f"P3_C3Qual/{paths['run_id']}/collect",
            "--description",
            f"Paper3 C3 SR-SWO Qual {paths['run_id']} collect",
        ]
        for node in EXPLICIT_NODES.split(","):
            submit_cmd.extend(("--allowed-node", node))
        submitted = subprocess.run(submit_cmd, check=True, capture_output=True, text=True)
        task_ids = re.findall(r"(?m)^submitted\s+(t\d+)\b", submitted.stdout)
        if len(task_ids) != 1:
            raise RuntimeError(f"Expected one collection task ID from scheduler submit:\n{submitted.stdout}")
        tid = task_ids[0]
        subprocess.run([*scheduler_cli, "dispatch", "--task-id", tid], check=True)
        waited = subprocess.run(
            [*scheduler_cli, "wait-for", "--task-id", tid, "--poll", "5", "--timeout", "1800"],
            capture_output=True, text=True, check=False,
        )
        # wait-for returns zero for any terminal state, including a failed task.
        if waited.returncode or re.search(r"\b[1-9]\d* (?:failed|cancelled)\b", waited.stdout):
            raise _collection_task_error(tid, f"wait-for rc={waited.returncode}\n{waited.stdout}{waited.stderr}")
    elif out.strip() != "SUMMARY_EXISTS":
        raise RuntimeError(f"Unexpected C3 collection precheck response: {out!r}")

    digest_cmd = (
        f"set -euo pipefail; cd {snap_dir}; test -f {summary_path}; "
        f"writable=$(find {shards_dir} {collect_dir} -perm /222 -print -quit); "
        f"if [ -n \"$writable\" ]; then chmod -R a-w {shards_dir} {collect_dir}; fi; "
        f"sha256sum {summary_path}"
    )
    rc, out, err = sched.run_on("node001", digest_cmd, timeout=20, check=False)
    if rc != 0:
        reason = f"C3 aggregation did not produce a verifiable published summary (rc={rc}): {err.strip()}"
        if tid is not None:
            raise _collection_task_error(tid, reason)
        raise RuntimeError(reason)

    lines = (out or "").splitlines()
    m_sha = re.fullmatch(r"([0-9a-f]{64}) [ *]" + re.escape(rem_summary), lines[-1]) if lines else None
    if m_sha is None:
        raise RuntimeError("Remote aggregation did not emit valid SHA-256 digest")
    rem_sha = m_sha.group(1)

    with tempfile.TemporaryDirectory() as td:
        tmp_local = Path(td) / "c3_qual_probe_summary.json"
        tmp_manifest = Path(td) / "approved_c3_manifest.json"
        transport = [sys.executable, str(TRANSPORT_PY), "--", "rsync", "-az", "-e", shlex.join(SSH_CMD)]
        for remote, local in ((rem_summary, tmp_local), (paths["manifest_file"], tmp_manifest)):
            subprocess.run([*transport, f"{REMOTE_HOST}:{remote}", str(local)], check=True)
        pulled = tmp_local.read_bytes()
        loc_sha = hashlib.sha256(pulled).hexdigest()
        if loc_sha != rem_sha:
            raise ValueError(f"Pulled summary SHA mismatch: {loc_sha} != {rem_sha}")
        summary = _load_strict_json_object(pulled)
        manifest = _load_strict_json_object(tmp_manifest)

    expected = {"schema_version": C3_SCHEMA_VERSION, "run_id": paths["run_id"], "expected_total_shards": expected_n}
    for key, val in expected.items():
        if type(manifest.get(key)) is not type(val) or manifest[key] != val:
            raise ValueError(f"Invalid approved manifest {key}")
    for key in ("code_sha256", "spec_sha256", "jobs_sha256"):
        val = manifest.get(key)
        if not isinstance(val, str) or not re.fullmatch(r"[0-9a-f]{64}", val):
            raise ValueError(f"Invalid approved manifest {key}")
        expected[key] = val
    expected.update(cohort_complete=True, n_shards_loaded=expected_n)
    for key, val in expected.items():
        if type(summary.get(key)) is not type(val) or summary[key] != val:
            raise ValueError(f"Invalid C3 summary {key}")
    if summary.get("verdict") not in (C3_QUAL_PASS_VERDICT, C3_QUAL_FAIL_VERDICT):
        raise ValueError("Invalid C3 summary verdict")
    return pulled, loc_sha


def main() -> None:
    parser = argparse.ArgumentParser(description="Candidate 3 (`SR-SWO`) Cluster Dispatcher")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("submit")
    p_s.add_argument("--run-id", default="c3_qual_v1")
    p_s.add_argument("--ram-mb", type=int, default=8192)
    p_s.add_argument("--dry-run", action="store_true")

    p_c = sub.add_parser("collect")
    p_c.add_argument("--run-id", default="c3_qual_v1")
    p_c.add_argument(
        "--out-json", default=str(C3_ROOT / "experiments" / "c3_qual_probe_summary.json")
    )

    args = parser.parse_args()
    if args.cmd == "submit":
        stage_and_submit_c3(
            args.run_id,
            ram_mb=args.ram_mb,
            dry_run=args.dry_run,
        )
    else:
        try:
            collect_c3(args.run_id, args.out_json)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
