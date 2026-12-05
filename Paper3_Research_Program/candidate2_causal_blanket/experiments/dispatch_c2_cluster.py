"""Immutable Snapshot Sync & `scheduleurm submit-cpu-batch` Dispatcher for Candidate 2 (`Safe-CB-FNSCBO`).

Enforces:
  - Disjoint remote root `/home/zhengliang01/scheduleurm_work/Paper3_Research_Program_cluster/candidate2_causal_blanket`
  - Dedicated branch `paper3/causal-blanket-fnbo`
  - Explicit `node001..node006`, `vram=0`, single-threaded `OMP/OPENBLAS/MKL/NUMEXPR=1`
  - Read-only `--dry-run` (zero remote SSH/staging writes)
  - Atomic `mkdir` ownership claim + immutable `chmod a-w` snapshot + multiline `dedent` verification
  - Non-masked `stat` isolation check on Paper 1, Paper 2, and archived `Latent_Stalactite_BO`
  - `cd <snap_dir>` BEFORE `find <shards_dir>` in remote `collect` (avoids GNU `find` cwd restore bug).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
from textwrap import dedent
from typing import Dict

from experiments.run_c2_qual_probe import (
    C2_CELLS,
    C2_CODE_FILES,
    C2_QUAL_SEEDS,
    C2_QUAL_SPEC_CONTRACT,
    C2_ROOT,
    _update_code_digest,
    _write_json_exclusive,
    build_c2_jobs_payload,
    build_c2_manifest,
    compute_code_sha256,
    compute_jobs_sha256,
    compute_spec_sha256,
    is_c2_code_path,
    validate_run_id,
)

P3_PROGRAM_ROOT = C2_ROOT.parent
KG_OP_ROOT = P3_PROGRAM_ROOT.parent
SCHEDULEURM_SKILL = KG_OP_ROOT.parent / "scheduleurm" / "skill"
SCHEDULER_PY = SCHEDULEURM_SKILL / "scheduler.py"
TRANSPORT_PY = SCHEDULEURM_SKILL / "transport_exec.py"

REMOTE_HOST = "zhengliang01@202.197.46.16"
SSH_CMD = ["ssh", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-J", "jtl110gpu"]
REMOTE_C2_ROOT = (
    "/home/zhengliang01/scheduleurm_work/Paper3_Research_Program_cluster/candidate2_causal_blanket"
)
REMOTE_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/mcwm-cpu-py310-v1/bin/python"
EXPLICIT_NODES = "node001,node002,node003,node004,node005,node006"
C2_GIT_BRANCH = "paper3/causal-blanket-fnbo"
C2_GIT_PREFIX = "Paper3_Research_Program/candidate2_causal_blanket"

FROZEN_REMOTE_ROOTS = (
    "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster",
    "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster",
    "/home/zhengliang01/scheduleurm_work/L15_Stalactite_BO_paper3_cluster",
)


def resolve_c2_run_paths(run_id: str) -> Dict[str, str]:
    clean = validate_run_id(run_id)
    run_dir = f"{REMOTE_C2_ROOT}/{clean}"
    return {
        "run_id": clean,
        "run_dir": run_dir,
        "snap_dir": f"{run_dir}/repo_snapshot",
        "stage_snap_dir": f"{run_dir}/.staging_snap",
        "shards_dir": f"{run_dir}/shards",
        "collect_dir": f"{run_dir}/collect",
        "jobs_file": f"{run_dir}/jobs.jsonl",
        "stage_jobs_file": f"{run_dir}/.staging_jobs.jsonl",
        "manifest_file": f"{run_dir}/approved_c2_manifest.json",
        "stage_manifest_file": f"{run_dir}/.staging_manifest.json",
        "summary_json": f"{run_dir}/collect/c2_qual_probe_summary.json",
    }


def _load_scheduler():
    if str(SCHEDULEURM_SKILL) not in sys.path:
        sys.path.insert(0, str(SCHEDULEURM_SKILL))
    import scheduler  # type: ignore

    return scheduler


def _frozen_roots_stat(sched_mod) -> str:
    quoted = " ".join(shlex.quote(p) for p in FROZEN_REMOTE_ROOTS)
    cmd = (
        f"set -euo pipefail; for p in {quoted}; do "
        'if [ -e "$p" ]; then stat -c \'%Y %n\' "$p"; else echo "ABSENT $p"; fi; done'
    )
    _, out, _ = sched_mod.run_on("node001", cmd, timeout=20, check=True)
    return out.strip()


def _verify_committed_branch_digests(expected_code_sha: str, expected_spec_sha: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(KG_OP_ROOT), "rev-parse", C2_GIT_BRANCH],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"Dedicated branch {C2_GIT_BRANCH!r} must be committed before staging!")
    git_sha = proc.stdout.strip()

    tree = subprocess.run(
        ["git", "-C", str(KG_OP_ROOT), "ls-tree", "-r", "--name-only", "-z", git_sha, "--", C2_GIT_PREFIX],
        capture_output=True,
        check=True,
    ).stdout
    rel_paths = sorted(os.fsdecode(p).removeprefix(f"{C2_GIT_PREFIX}/") for p in tree.split(b"\0") if p)
    code_paths = [rel for rel in rel_paths if is_c2_code_path(rel)]
    missing = sorted(set(C2_CODE_FILES) - set(code_paths))
    if missing:
        raise RuntimeError(f"Missing required Candidate 2 files in committed tree: {missing}")

    def committed_blob(rel: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(KG_OP_ROOT), "show", f"{git_sha}:{C2_GIT_PREFIX}/{rel}"],
            capture_output=True,
            check=True,
        ).stdout

    code_h = hashlib.sha256()
    for rel in code_paths:
        _update_code_digest(code_h, rel, committed_blob(rel))

    spec_h = hashlib.sha256()
    canonical = json.dumps(C2_QUAL_SPEC_CONTRACT, sort_keys=True, separators=(",", ":"), allow_nan=False)
    spec_h.update(b"C2_QUAL_SPEC_CONTRACT\0")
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
            f"Worktree differs from committed {C2_GIT_BRANCH} ({git_sha[:12]})! Commit before staging."
        )
    return git_sha


def stage_and_submit_c2(
    run_id: str,
    ram_mb: int = 8192,
    dry_run: bool = False,
) -> None:
    paths = resolve_c2_run_paths(run_id)
    clean = paths["run_id"]
    jobs_payload = build_c2_jobs_payload(C2_QUAL_SEEDS)
    n_items = len(C2_CELLS) * len(C2_QUAL_SEEDS)
    manifest = build_c2_manifest(clean, repo_root=C2_ROOT)
    manifest_payload = json.dumps(manifest, indent=2, allow_nan=False) + "\n"

    expected_code_sha = str(manifest["code_sha256"])
    expected_spec_sha = str(manifest["spec_sha256"])
    expected_jobs_sha = str(manifest["jobs_sha256"])
    assert expected_jobs_sha == compute_jobs_sha256(jobs_payload)
    expected_manifest_sha = hashlib.sha256(manifest_payload.encode("utf-8")).hexdigest()

    if not dry_run:
        git_sha = _verify_committed_branch_digests(expected_code_sha, expected_spec_sha)
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "snapshot.tar"
            with archive.open("wb") as fh:
                subprocess.run(
                    ["git", "-C", str(KG_OP_ROOT), "archive", "--format=tar", git_sha, C2_GIT_PREFIX],
                    stdout=fh,
                    check=True,
                )
            with tarfile.open(archive, "r:") as tf:
                for member in tf.getmembers():
                    if not (member.isdir() or member.isfile()):
                        raise RuntimeError(f"Non-regular path in committed Candidate 2 archive: {member.name}")
                tf.extractall(td, filter="data")
            extracted_snap = Path(td) / C2_GIT_PREFIX
            if (compute_code_sha256(extracted_snap), compute_spec_sha256(extracted_snap)) != (
                expected_code_sha, expected_spec_sha
            ):
                raise RuntimeError("Git archive does not match the verified committed Candidate 2 digests")

            sched = _load_scheduler()
            pre_stat = _frozen_roots_stat(sched)
            claim_cmd = (
                f"set -euo pipefail; mkdir -p {shlex.quote(REMOTE_C2_ROOT)} && "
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
            mf = Path(td) / "approved_c2_manifest.json"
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
            from experiments.run_c2_qual_probe import compute_code_sha256, compute_spec_sha256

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
            print('C2_REMOTE_DIGEST_OK', c_sha[:12], s_sha[:12], j_sha[:12], m_sha[:12])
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
        print(f"[C2 STAGED] {paths['snap_dir']} git={git_sha[:12]} items={n_items} {out.strip()}", flush=True)

    cmd_template = (
        f"env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        f"MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "
        f"PYTHONPATH={paths['snap_dir']} {REMOTE_PYTHON} -B -m experiments.run_c2_qual_probe "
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
        f"P3_C2Qual/{clean}/shard_{{shard_index}}_{{node}}",
        "--description",
        f"Paper3 C2 Safe-CB-FNSCBO Qual {clean} [{{start}}:{{end}}]",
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
        submit_cmd.append("--dry-run")

    proc = subprocess.run(submit_cmd, check=True, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr, flush=True)
    if not dry_run:
        tids = re.findall(r"(?m)^submitted\s+(t\d+)\b", proc.stdout or "")
        if not tids:
            raise RuntimeError(f"No task IDs parsed from submit-cpu-batch:\n{proc.stdout}")
        disp_cmd = ["python3", str(SCHEDULER_PY), "dispatch"]
        for tid in tids:
            disp_cmd.extend(["--task-id", tid])
        subprocess.run(disp_cmd, check=True)
        print(f"[C2 DISPATCHED] task_ids={tids}", flush=True)


def collect_c2(run_id: str, local_out_json: str) -> None:
    paths = resolve_c2_run_paths(run_id)
    local_p = Path(local_out_json)
    if local_p.exists():
        raise FileExistsError(f"Refusing repeat collection over existing file: {local_p}")

    expected_n = len(C2_CELLS) * len(C2_QUAL_SEEDS)
    sched = _load_scheduler()
    claim_dir = f"{paths['collect_dir']}/.collect_claimed"
    rem_summary = paths["summary_json"]
    pending_summary = f"{claim_dir}/{Path(rem_summary).name}"
    cleanup = (
        f"rm -f {shlex.quote(pending_summary)}; "
        f"rmdir {shlex.quote(claim_dir)} 2>/dev/null || true"
    )

    # A failed cd must trigger errexit before find. Publish only after aggregate has
    # succeeded and closed the private summary, so retries cannot read a partial write.
    collect_cmd = (
        f"set -euo pipefail; "
        f"cd {shlex.quote(paths['snap_dir'])}; "
        f"if [ ! -e {shlex.quote(rem_summary)} ]; then "
        f"n_sh=$(find {shlex.quote(paths['shards_dir'])} -maxdepth 1 -type f -name '*.json' | wc -l); "
        f"if [ \"$n_sh\" -ne {expected_n} ]; then echo \"INCOMPLETE_COHORT:$n_sh/{expected_n}\" >&2; exit 22; fi; "
        f"mkdir {shlex.quote(claim_dir)}; "
        f"trap {shlex.quote(cleanup)} EXIT; "
        f"env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 "
        f"PYTHONPATH={shlex.quote(paths['snap_dir'])} {REMOTE_PYTHON} -B "
        f"-m experiments.run_c2_qual_probe aggregate "
        f"--shards-dir {shlex.quote(paths['shards_dir'])} --manifest {shlex.quote(paths['manifest_file'])} "
        f"--out-json {shlex.quote(pending_summary)}; "
        f"chmod -R a-w {shlex.quote(paths['shards_dir'])} {shlex.quote(pending_summary)}; "
        f"mv -T {shlex.quote(pending_summary)} {shlex.quote(rem_summary)}; "
        f"fi; "
        # The existing-summary branch can finish sealing if a previous connection
        # dropped just after publication. Otherwise it only emits the checksum.
        f"if [ -w {shlex.quote(paths['collect_dir'])} ]; then "
        f"chmod -R a-w {shlex.quote(paths['collect_dir'])}; fi; "
        f"trap - EXIT; "
        f"sha256sum {shlex.quote(rem_summary)}"
    )
    rc, out, err = sched.run_on("node001", collect_cmd, timeout=300, check=False)
    print(out, flush=True)
    if rc != 0:
        raise RuntimeError(f"C2 remote aggregation failed: rc={rc} err={err}")

    lines = (out or "").splitlines()
    m_sha = re.fullmatch(r"([0-9a-f]{64}) [ *]" + re.escape(rem_summary), lines[-1]) if lines else None
    if m_sha is None:
        raise RuntimeError("Remote aggregation did not emit valid SHA-256 digest")
    rem_sha = m_sha.group(1)

    local_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp_local = Path(td) / "c2_qual_probe_summary.json"
        subprocess.run(
            [
                sys.executable,
                str(TRANSPORT_PY),
                "--",
                "rsync",
                "-az",
                "-e",
                shlex.join(SSH_CMD),
                f"{REMOTE_HOST}:{rem_summary}",
                str(tmp_local),
            ],
            check=True,
        )
        pulled = tmp_local.read_bytes()
        loc_sha = hashlib.sha256(pulled).hexdigest()
        if loc_sha != rem_sha:
            raise RuntimeError(f"Pulled summary SHA mismatch: {loc_sha} != {rem_sha}")
        _write_json_exclusive(local_p, pulled.decode("utf-8"))
    print(f"[PULLED C2 SUMMARY] {rem_summary} -> {local_p} (sha256={loc_sha[:16]})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Candidate 2 (`Safe-CB-FNSCBO`) Cluster Dispatcher")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("submit")
    p_s.add_argument("--run-id", default="c2_qual_v1")
    p_s.add_argument("--ram-mb", type=int, default=8192)
    p_s.add_argument("--dry-run", action="store_true")

    p_c = sub.add_parser("collect")
    p_c.add_argument("--run-id", default="c2_qual_v1")
    p_c.add_argument(
        "--out-json", default=str(C2_ROOT / "experiments" / "c2_qual_probe_summary.json")
    )

    args = parser.parse_args()
    if args.cmd == "submit":
        stage_and_submit_c2(
            args.run_id,
            ram_mb=args.ram_mb,
            dry_run=args.dry_run,
        )
    else:
        collect_c2(args.run_id, args.out_json)


if __name__ == "__main__":
    main()
