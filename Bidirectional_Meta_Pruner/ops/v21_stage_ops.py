"""Operate the frozen v2.1-Single dispatcher one stage at a time.

All scientific writes go through the dispatcher CLI. Terminal evidence is immutable.
A halted batch retains its reservation. Never retry or replace a scientific shard.
"""
import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import NamedTuple

BASE_APPROVED_COMMIT = "4759d98629c5926e5cf153abc66e2a471701b4a9"
EXPECTED_RELEASE_FILE_COUNT = 58
EXPECTED_RELEASE_FILES_SHA256 = "1f078b94654dc24df560b5eb1adfa199dd7e56c8ae0fac3e99302906f4bdd2de"
EXPECTED_CODE_HASH = "2e020f1d8de230eda51cf1ff8fa47a9d14b02a70dd454ac24a780eaa44bca479"
EXPECTED_ATTESTATION_BYTES = 83240
EXPECTED_ATTESTATION_SHA256 = "c53b13eb32d0577d03e835b33cd2285e8f46eebba41b131a7d8d6635c3cd7ed6"
EXPECTED_CLAIM_CONTROLLERS = ("jtl110gpu", "jtl110gpu2", "jtl311linux")
CLUSTER_TZ = timezone(timedelta(hours=8))

BMP = Path(__file__).resolve().parents[1]
OPS_DIR = BMP.parent / "workflow/03_diagnosis/cluster_or_upgrade_v2_1"
ATTESTATION = OPS_DIR / "live_v2_attestation.json"
RELEASE_PIN_FILE = OPS_DIR / "live_release_pin.json"
sys.dont_write_bytecode = True
sys.path.insert(0, str(BMP))
from experiments import dispatch_or_upgrade_cluster as dispatch
from experiments import run_or_upgrade_suite as suite

SCHEDULER = dispatch.SKILL / "scheduler.py"
REMOTE_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python"
SEAL = "stage2-seal"
TERMINAL = ("done", "failed", "cancelled")
PENDING = ("queued", "launching", "running")
AMOUNTS = dict(carried_spent_sec=38739, released_unconsumed_reservation_sec=62059,
               remaining_budget_sec=62061)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "duplicate JSON key")
    return result


def _object(raw):
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    _require(isinstance(obj, dict), "expected JSON object")
    dispatch.encode(obj)  # Reject NaN, Infinity and overflowing exponents at any depth.
    return obj


def _receipt(raw, *, printed=False):
    # Only CLI stdout may carry a final newline. Files must match encode() byte for byte.
    data = raw.removesuffix(b"\n") if printed else raw
    obj = _object(data)
    _require(data == dispatch.encode(obj), "noncanonical dispatcher receipt")
    return obj


def _exists(path):
    return os.path.lexists(path)


def _local(path):
    _require(not path.is_symlink() and path.is_file(), f"missing or linked evidence {path}")
    return path.read_bytes()


def _flushed_temp(path, data):
    # Distinct temporary names leave interrupted writes available for inspection
    # without preventing recovery from the authoritative remote copy.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                     suffix=".partial", delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    return tmp.name


def _save_atomic_once(path, data):
    """Publish only fully flushed bytes. Never replace an existing evidence file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if _exists(path):
        _require(_local(path) == data, f"conflicting evidence {path}")
        return
    tmp = _flushed_temp(path, data)
    os.link(tmp, path)
    os.unlink(tmp)
    fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _ops_lock():
    with open(OPS_DIR / ".ops.lock", "a+b",
              opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW, 0o600)) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _run(cmd):
    return subprocess.run(cmd, cwd=BMP, capture_output=True)


def _output(cmd):
    proc = _run(cmd)
    proc.check_returncode()
    return proc.stdout


def _remote(command):
    """Read-only controller transport. Never infer absence from a failed command."""
    return _output(dispatch.transport(command))


def _remote_read(path):
    name = shlex.quote(str(path))
    return _remote(f"test -f {name} && test ! -L {name} && cat -- {name}")


def _stage_files(stage, *, total=0):
    """None means confirmed absent in an accessible ledger, distinct from empty."""
    script = """
import fcntl, json, os, sys
os.chdir(sys.argv[1])
stage, total = sys.argv[2], int(sys.argv[3])
if os.path.islink(stage):
    raise ValueError('linked stage')
names = None
if stage in os.listdir('.'):
    names = []
    # A shard reserves each item by creating an empty claim directory.
    claims = {f'claim-{i}' for i in range(total)}
    with os.scandir(stage) as entries:
        for entry in entries:
            if (entry.name in claims and entry.is_dir(follow_symlinks=False)
                    and not os.listdir(entry.path)):
                continue
            if total and entry.name.startswith('start-') and entry.is_file(follow_symlinks=False):
                with open(entry.path, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as f:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            names.append(entry.name)
print(json.dumps(names))
"""
    raw = _remote(shlex.join([REMOTE_PYTHON, "-B", "-c", script, str(dispatch.LEDGER), stage, str(total)]))
    names = json.loads(raw)
    if names is None:
        return None
    _require(isinstance(names, list) and all(isinstance(n, str) for n in names), "bad ledger listing")
    return set(names)


def _load_release_pin():
    raw = _local(RELEASE_PIN_FILE)
    pin = _receipt(raw)
    _require(set(pin) == {"base_approved_commit", "commit", "release_sha256",
                          "release_files_sha256", "code_hash"}, "invalid release pin keys")
    _require(pin["base_approved_commit"] == BASE_APPROVED_COMMIT, "wrong approved base commit")
    _require(isinstance(pin["commit"], str) and re.fullmatch("[0-9a-f]{40}", pin["commit"]),
             "invalid pinned commit")
    _require(isinstance(pin["release_sha256"], str) and re.fullmatch("[0-9a-f]{64}", pin["release_sha256"]),
             "invalid pinned release digest")
    _require(pin["release_files_sha256"] == EXPECTED_RELEASE_FILES_SHA256, "wrong pinned release tree")
    _require(pin["code_hash"] == EXPECTED_CODE_HASH, "wrong pinned code hash")
    return pin["commit"], pin["release_sha256"]


class _FrozenObject(dict):
    """Preserve JSON encoding while preventing edits inside a verified snapshot."""
    def _readonly(self, *args, **kwargs):
        raise TypeError("immutable attestation")

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _readonly


def _freeze(value):
    if isinstance(value, dict):
        return _FrozenObject((k, _freeze(v)) for k, v in value.items())
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


class _Snapshot(NamedTuple):
    attestation_obj: dict
    attestation_raw: bytes
    archive_bytes: bytes
    expected_release: str

    def fingerprint(self):
        return self.expected_release, dispatch.digest(self.archive_bytes), dispatch.digest(self.attestation_raw)


def _preflight():
    expected_commit, expected_release = _load_release_pin()
    head = _output(["git", "rev-parse", "HEAD"]).decode().strip()
    _require(head == expected_commit, "wrong HEAD")
    _require(_run(["git", "merge-base", "--is-ancestor", BASE_APPROVED_COMMIT, head]).returncode == 0,
             "HEAD does not descend from approved base commit")
    _require(_run(["git", "diff", "--quiet", BASE_APPROVED_COMMIT, head, "--", *dispatch.RELEASE]).returncode == 0,
             "release files diverged from approved base commit")
    archive_bytes, rel_sha = dispatch.release_archive()
    _require(rel_sha == expected_release, "wrong release archive")
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r") as tar:
        members = [m for m in tar.getmembers() if m.name == "release.json"]
        _require(len(members) == 1 and members[0].isfile(), "expected one regular release.json")
        rel_bytes = tar.extractfile(members[0]).read()
    _require(dispatch.digest(rel_bytes) == expected_release, "release.json digest mismatch")
    rel_obj = _receipt(rel_bytes)
    _require(set(rel_obj) == {"commit", "files"} and rel_obj["commit"] == expected_commit,
             "release.json commit mismatch")
    files = rel_obj["files"]
    _require(isinstance(files, dict) and len(files) == EXPECTED_RELEASE_FILE_COUNT
             and all(isinstance(k, str) and isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
                     for k, v in files.items()), "invalid release file manifest")
    _require(dispatch.digest(dispatch.encode(files)) == EXPECTED_RELEASE_FILES_SHA256,
             "release files tree hash mismatch")
    _require(suite._code_hash() == EXPECTED_CODE_HASH, "wrong code hash")
    raw = _local(ATTESTATION)
    _require(len(raw) == EXPECTED_ATTESTATION_BYTES, "wrong attestation length")
    _require(dispatch.digest(raw) == EXPECTED_ATTESTATION_SHA256, "wrong raw attestation hash")
    return _Snapshot(_freeze(_object(raw)), raw, archive_bytes, expected_release)


@contextmanager
def _dispatch_file(data):
    with tempfile.NamedTemporaryFile(dir=OPS_DIR, prefix=".dispatch-", delete=False) as tmp:
        try:
            os.chmod(tmp.name, 0o600)
            tmp.write(data)
            tmp.flush()
            yield tmp.name
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def _dispatch_runner():
    """Run in a clean interpreter with the verified inputs bound to the frozen CLI."""
    from hashlib import sha256
    from importlib.util import spec_from_loader
    import io
    import json
    from pathlib import Path
    import sys
    import tarfile

    def verified(path, expected):
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError("dispatcher input digest mismatch")
        return data

    archive_path, archive_sha, release, attestation_sha, action, *args = sys.argv[1:]
    archive = verified(archive_path, archive_sha)

    # A checkout can replace the CLI itself. Load its two controller modules
    # directly from the verified tar, without extracting the release to disk.
    class ReleaseLoader:
        def find_spec(self, fullname, path=None, target=None):
            if fullname in ("experiments", "experiments.or_upgrade_design",
                            "experiments.dispatch_or_upgrade_cluster"):
                return spec_from_loader(fullname, self, is_package=fullname == "experiments")

        def create_module(self, spec):
            return None  # Use the standard module object.

        def exec_module(self, module):
            if module.__name__ == "experiments":
                return
            name = module.__name__.replace(".", "/") + ".py"
            source = tar.extractfile(name).read()
            if sha256(source).hexdigest() != files[name]:
                raise ValueError("dispatcher source digest mismatch")
            module.__file__ = str(Path.cwd() / name)
            exec(compile(source, module.__file__, "exec"), module.__dict__)

    with tarfile.open(fileobj=io.BytesIO(archive), mode="r") as tar:
        manifest = tar.extractfile("release.json").read()
        if sha256(manifest).hexdigest() != release:
            raise ValueError("dispatcher release digest mismatch")
        files = json.loads(manifest)["files"]
        loader = ReleaseLoader()
        sys.meta_path.insert(0, loader)
        try:
            from experiments import dispatch_or_upgrade_cluster as dispatch
        finally:
            sys.meta_path.remove(loader)

    if action == "--terminate-v2-and-import":
        if len(args) != 2 or args[0] != "--attestation":
            raise ValueError("expected a single attestation path")
        path = Path(args[1])
        attestation = verified(path, attestation_sha)

        # The CLI uses type=Path and later calls read_bytes(). Keep that second
        # read bound to the verified bytes even if the temporary file changes.
        class AttestationPath(type(path)):
            def read_bytes(self):
                if self != path:
                    raise ValueError("unexpected attestation path")
                return attestation

        dispatch.Path = AttestationPath
    dispatch.release_archive = lambda: (archive, release)
    sys.argv = [dispatch.SCRIPT, action, *args]
    dispatch.main()


_DISPATCH_SCRIPT = inspect.getsource(_dispatch_runner) + "\n_dispatch_runner()"


def _dispatch(action, snapshot, *args):
    # Recheck after long waits, but always send the operation's original bytes.
    current = _preflight()
    fingerprint = snapshot.fingerprint()
    _require(current.fingerprint() == fingerprint, "release pin changed before dispatch")
    release, archive_sha, attestation_sha = fingerprint
    with ExitStack() as files:
        archive = files.enter_context(_dispatch_file(snapshot.archive_bytes))
        if action == "--terminate-v2-and-import":
            _require(args == ("--attestation", str(ATTESTATION)), "unexpected attestation arguments")
            args = ("--attestation", files.enter_context(_dispatch_file(snapshot.attestation_raw)))
        return _run([sys.executable, "-B", "-c", _DISPATCH_SCRIPT, archive, archive_sha, release,
                     attestation_sha, action, *args])


def _capture(prefix, proc):
    for name in ("stdout", "stderr"):
        _save_atomic_once(prefix.with_name(f"{prefix.name}_{name}.txt"), getattr(proc, name))
    _save_atomic_once(prefix.with_name(f"{prefix.name}_returncode.txt"), str(proc.returncode).encode())


def _check_pin(raw, expected_release):
    _require(raw.removesuffix(b"\n") == expected_release.encode(), "wrong returned release pin")


def _verify_sync(expected_release):
    raw = _remote_read(dispatch.CODE / "release.json")
    _require(dispatch.digest(raw) == expected_release, "remote release.json mismatch")
    _check_pin(_remote(dispatch.remote_command("--verify", expected_release)), expected_release)


def verify_sync():
    expected_release = _preflight().expected_release
    _verify_sync(expected_release)
    return expected_release


def sync_only(snapshot=None):
    if snapshot is None:
        snapshot = _preflight()
    expected_release = snapshot.expected_release
    proc = _dispatch("--sync", snapshot)
    proc.check_returncode()
    _check_pin(proc.stdout, expected_release)
    _save_atomic_once(OPS_DIR / "sync_receipt.txt", proc.stdout)
    _verify_sync(expected_release)


def _tree_manifest(root):
    """Self-contained read-only scan executed on the server, returning metadata only."""
    import hashlib
    import os
    import stat

    rows = []

    def visit(path, rel):
        info = os.stat(path, follow_symlinks=False)
        row = dict(relpath=rel, size=info.st_size)
        if stat.S_ISDIR(info.st_mode):
            row["type"] = "dir"
            with os.scandir(path) as entries:
                for entry in entries:
                    visit(entry.path, os.path.join(rel, entry.name) if rel != "." else entry.name)
        elif stat.S_ISLNK(info.st_mode):
            row.update(type="symlink", target=os.readlink(path))
        elif stat.S_ISREG(info.st_mode):
            digest = hashlib.sha256()
            with open(path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
            row.update(type="file", sha256=digest.hexdigest())
        else:
            raise ValueError("unexpected v2 file type " + rel)
        rows.append(row)

    if os.path.islink(root) or not os.path.isdir(root):
        raise ValueError("invalid v2 root")
    visit(root, ".")
    return sorted(rows, key=lambda r: r["relpath"])


def _remote_tree():
    script = inspect.getsource(_tree_manifest) + """
import json, sys
print(json.dumps(_tree_manifest(sys.argv[1]), sort_keys=True))
"""
    raw = _remote(shlex.join([REMOTE_PYTHON, "-B", "-c", script, str(dispatch.V2_REMOTE)]))
    rows = json.loads(raw)
    _require(isinstance(rows, list) and any(r["relpath"] == "." and r["type"] == "dir"
                                             for r in rows), "incomplete parent manifest")
    return raw


def _scheduler(*args):
    return [sys.executable, "-B", str(SCHEDULER), *args]


def _claims_error(text):
    import re
    return re.search(r"ERROR|rc\s*=\s*255|Broken\s+pipe", text, re.IGNORECASE)


def _expected_claim_controllers():
    """Use the same local configuration filter as the scheduler's claims command."""
    original = sys.path.copy()
    try:
        sys.path.insert(0, str(SCHEDULER.parent))
        import scheduler
        configured = {node for node in scheduler.NODES if scheduler._ClaimManager.enabled_for(node)}
    finally:
        sys.path[:] = original
    _require(set(EXPECTED_CLAIM_CONTROLLERS) <= configured, "missing configured claims controller")
    return configured


def _claims_command():
    # The installed default "list" backend redeploys a helper and garbage-collects
    # stale rows. Use the scheduler's claims CLI with a shared-lock reader instead.
    script = inspect.getsource(_claims_error) + """
from dataclasses import replace
import json, shlex, sys
sys.path.insert(0, sys.argv[1])
import scheduler
from scheduler_claim.manager import CLAIMS_LOCK_REMOTE, CLAIMS_FILE_REMOTE

def read_list(node, op, payload):
    if op != 'list':
        raise ValueError('read-only claims query')
    command = ('exec 9<' + shlex.quote(CLAIMS_LOCK_REMOTE)
               + ' && flock -s -w 20 9 && cat -- ' + shlex.quote(CLAIMS_FILE_REMOTE))
    rc, out, err = scheduler.run_on(node, command, timeout=30, check=False)
    if rc or _claims_error(out) or _claims_error(err):
        raise RuntimeError(f'claims read failed rc={rc} {err or out}')
    data = json.loads(out)
    if not isinstance(data.get('claims'), list) or not isinstance(data.get('intents', []), list):
        raise ValueError('malformed claims file')
    return dict(ok=True, claims=data['claims'], intents=data.get('intents', []))

manager = scheduler._ClaimManager
manager.configure(replace(manager.deps(), claims_remote_op=read_list))
scheduler.main(sys.argv[2:])
"""
    return [sys.executable, "-B", "-c", script, str(SCHEDULER.parent), "claims", "--json"]


def _show_json(raw):
    # scheduleurm prints one indented object followed by optional # log/archive hints.
    text = raw.decode("utf-8")
    obj, end = json.JSONDecoder(object_pairs_hook=_unique).raw_decode(text)
    _require(isinstance(obj, dict) and all(not line.strip() or line.startswith("#")
                                           for line in text[end:].splitlines()), "bad show output")
    return obj, text[:end].encode()


def _check_queue(attestation, status, claims, squeue, evidence, archived_show):
    old = attestation["tasks"]
    old_jobs = {str(t["lease_slurm_job_id"]) for t in old.values() if t.get("lease_slurm_job_id")}
    markers = set(old) | old_jobs | {t[k] for t in old.values()
                                     for k in ("lease_id", "lease_task_key") if t.get(k)}
    pattern = re.compile(
        r"(?<![a-zA-Z0-9_])or_upgrade_v2(?![a-zA-Z0-9_])"
        r"|KG_op/BMP/or_upgrade_v2_1|BMP_paper2_cluster/or_upgrade_v2_1"
        r"|(?<![a-zA-Z0-9])(?:" + "|".join(map(re.escape, sorted(markers))) + r")(?![a-zA-Z0-9])"
    )

    def check_row(row, *, claim=False):
        _require(isinstance(row, dict), "malformed scheduler row")
        # Scan the union, including nested lease and claim fields. Ignore unrelated
        # counters and clocks whose decimal digits can coincide with a job number.
        fields = {k: v for k, v in row.items() if k in ("id", "cwd", "cmd", "signature", "project")
                  or any(s in k for s in ("task", "lease", "claim", "job", "wait_for_files"))}
        if claim:
            _require(isinstance(row.get("task_id"), str) and row["task_id"], "unattributed claim")
            fields.update({k: v for k, v in row.items() if isinstance(v, str)})
        _require(not pattern.search(dispatch.encode(fields).decode()), "old or conflicting work detected")

    tasks = status["tasks"]
    _require(isinstance(tasks, list), "invalid scheduler status")
    seen, jobs = set(), {}
    for task in tasks:
        tid = task["id"]
        _require(isinstance(tid, str) and tid and tid not in seen, "missing or duplicate scheduler ID")
        seen.add(tid)
        if tid in old:
            _require(dispatch.encode(task) == dispatch.encode(old[tid]) and task["status"] in TERMINAL,
                     f"changed or active old task {tid}")
            continue
        if task["status"] in TERMINAL and not _deferred(task):
            continue
        _require(task["status"] in PENDING + TERMINAL, f"unverified task {tid}")
        check_row(task)
        if task.get("lease_slurm_job_id") is not None:
            jobs.setdefault(str(task["lease_slurm_job_id"]), []).append(task)
    for tid in sorted(set(old) - seen):
        task, _ = _show_json(archived_show(tid))
        _require(dispatch.encode(task) == dispatch.encode(old[tid]), f"archived task changed {tid}")

    _require(isinstance(claims, dict) and set(claims) == set(_expected_claim_controllers()),
             "incomplete or unexpected claims controllers")
    for node, snapshot in claims.items():
        _require(isinstance(snapshot, dict) and snapshot.get("ok") is True, f"claims unavailable for {node}")
        for key in ("claims", "intents"):
            _require(isinstance(snapshot.get(key), list), f"incomplete claims for {node}")
            for row in snapshot[key]:
                check_row(row, claim=True)

    table = evidence["squeue_attribution"]
    for line in squeue.decode().splitlines():
        job, node, state = (s.strip() for s in line.split("|"))
        _require(job.isdigit() and job not in old_jobs and job not in table and job in jobs
                 and node and state, f"old, duplicate or unattributed Slurm job {job}")
        owners = []
        for task in jobs[job]:
            _require(task.get("node") == node and all(isinstance(task.get(k), str) and task[k].strip()
                     for k in ("project", "lease_id", "lease_task_key")), f"incomplete lease {job}")
            _require(f":{task['id']}:" in task["lease_task_key"], f"lease task mismatch {job}")
            owners.append({k: task[k] for k in ("project", "id", "node", "lease_id", "lease_task_key")})
        table[job] = dict(node=node, state=state, tasks=owners)
    _require(set(table) == set(jobs), "Slurm and scheduler disagree on active leases")


def _historical_probe(root, job_ids):
    """Run on the login host. Keep all shared locks open through the accounting query."""
    from contextlib import ExitStack
    import fcntl
    import os
    from pathlib import Path
    import subprocess

    ledger = Path(root) / "ledger"
    if ledger.is_symlink() or ledger.parent.is_symlink():
        raise ValueError("linked historical ledger")
    starts = {}
    with ExitStack() as locks:
        for stage in ("stage1-train", "stage1-fit"):
            directory = ledger / stage
            if directory.is_symlink():
                raise ValueError("linked historical stage")
            for path in sorted(directory.iterdir()):
                if not path.match("start-*.json"):
                    continue
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"invalid historical start {path}")
                f = locks.enter_context(open(path, "rb",
                                             opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)))
                name = str(path.relative_to(ledger))
                try:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    starts[name] = "free"
                except BlockingIOError:
                    starts[name] = "held"
        cmd = ["sacct", "-n", "-P", "-X", "-j", job_ids, "--format=JobID,State,ExitCode,End"]
        proc = subprocess.run(cmd, capture_output=True)
        return dict(start_locks=starts, sacct=dict(args=cmd, returncode=proc.returncode,
                                                  stdout=proc.stdout.decode(errors="surrogateescape"),
                                                  stderr=proc.stderr.decode(errors="surrogateescape")))


def _historical_leases(attestation):
    # Bind each historical PID to its Slurm allocation on the original compute node.
    # The transport runs on the login host, whose /proc cannot identify those PIDs.
    witness = dispatch.design.V2_SCHEDULER_WITNESS
    tasks = attestation["tasks"]
    _require(len(tasks) == 8 and tasks.keys() == witness.keys(), "incomplete historical tasks")
    leases = {}
    for tid, row in witness.items():
        task = tasks[tid]
        job = task.get("lease_slurm_job_id")
        _require(isinstance(job, str) and re.fullmatch("[1-9][0-9]*", job) and job not in leases
                 and task["node"] == row["node"]
                 and dispatch.encode(task["alive_pids"]) == dispatch.encode(row["alive_pids"]),
                 f"invalid historical lease for {tid}")
        started, finished = task.get("started_at"), task.get("finished_at")
        _require(_positive(started) and _positive(finished) and finished >= started,
                 f"invalid historical clocks for {tid}")
        leases[job] = dict(task_id=tid, node=row["node"], alive_pids=row["alive_pids"],
                           started_at=started, finished_at=finished,
                           start_file=f"{row['stage']}/start-{row['start']}.json")
    return leases


def _check_history(leases, starts, sacct):
    expected = {lease["start_file"] for lease in leases.values()}
    _require(isinstance(starts, dict) and len(expected) == 8 and starts.keys() == expected,
             "incomplete or unexpected historical starts")
    for name, state in starts.items():
        _require(state == "free", f"historical lock unavailable at {name}")
    terminal = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
                "BOOT_FAIL", "DEADLINE", "PREEMPTED", "REVOKED"}
    seen = set()
    for line in sacct.decode().splitlines():
        job, state, code, end = (part.strip() for part in line.split("|"))
        _require(job in leases and job not in seen, f"unexpected or duplicate sacct job {job}")
        _require(state in terminal or re.fullmatch(r"CANCELLED by [0-9]+", state),
                 f"unconfirmed historical job {job} state {state}")
        _require(re.fullmatch(r"[0-9]+:[0-9]+", code)
                 and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}", end),
                 f"incomplete sacct record {job}")
        end_ts = datetime.fromisoformat(end).replace(tzinfo=CLUSTER_TZ).timestamp()
        lease = leases[job]
        _require(end_ts >= math.floor(lease["started_at"])
                 and end_ts >= math.floor(lease["finished_at"]) - 1
                 and end_ts <= time.time() + 300, f"impossible sacct end for {job}")
        lease.update(state=state, exit_code=code, end=end)
        seen.add(job)
    _require(seen == leases.keys(), "missing historical sacct jobs")


def _pretransfer_sidecheck(attestation):
    # A standalone check and every transfer attempt each need their own fresh archive.
    directory = OPS_DIR
    if any(OPS_DIR.glob("pretransfer_*")):
        directory = OPS_DIR / f"transfer_{time.time_ns()}"
    evidence = dict(attestation_sha256=EXPECTED_ATTESTATION_SHA256, squeue_attribution={},
                    outputs={}, cleared=False)

    def capture(name, proc):
        _capture(directory / f"pretransfer_{name}", proc)
        evidence["outputs"][name] = dict(sha256=dispatch.digest(proc.stdout),
                                         stderr_sha256=dispatch.digest(proc.stderr), returncode=proc.returncode)
        return proc

    def archived_show(tid):
        proc = capture(f"show_{tid}", _run(_scheduler("show", tid)))
        proc.check_returncode()
        return proc.stdout

    try:
        leases = _historical_leases(attestation)
        evidence["historical_leases"] = leases
        script = inspect.getsource(_historical_probe) + """
import json, sys
print(json.dumps(_historical_probe(sys.argv[1], sys.argv[2]), sort_keys=True))
"""
        probe = shlex.join([REMOTE_PYTHON, "-B", "-c", script, str(dispatch.V2_REMOTE), ",".join(sorted(leases))])
        cmds = {"status": _scheduler("status", "--json", "--readonly"),
                "claims": _claims_command(),
                "squeue": dispatch.transport("squeue -u zhengliang01 -h -o '%i|%N|%T'"),
                "history": dispatch.transport(probe)}
        results = {name: capture(name, _run(cmd)) for name, cmd in cmds.items()}
        results["history"].check_returncode()
        history = _object(results["history"].stdout)
        evidence["start_locks"] = history["start_locks"]
        sacct = history["sacct"]
        _require(type(sacct["returncode"]) is int, "invalid sacct return code")
        results["sacct"] = capture("sacct", subprocess.CompletedProcess(
            sacct["args"], sacct["returncode"], sacct["stdout"].encode(errors="surrogateescape"),
            sacct["stderr"].encode(errors="surrogateescape")))
        for proc in results.values():
            proc.check_returncode()
        claims = results["claims"]
        _require(not _claims_error(claims.stdout.decode()) and not _claims_error(claims.stderr.decode()),
                 "claims probe error")
        _check_queue(attestation, _object(results["status"].stdout), _object(claims.stdout),
                     results["squeue"].stdout, evidence, archived_show)
        _check_history(leases, history["start_locks"], results["sacct"].stdout)
        evidence["cleared"] = True
    except Exception as exc:
        evidence["error"] = str(exc)
        raise
    finally:
        evidence["checked_at"] = time.time()
        _save_atomic_once(directory / "pretransfer_sidecheck.json", dispatch.encode(evidence))
    return directory


def _verify_transfer(receipt, snapshot):
    # The CLI returns the voucher's raw hash and the manifest's internal signature.
    for key in ("termination_voucher_sha256", "import_manifest_sha256"):
        _require(isinstance(receipt.get(key), str) and re.fullmatch("[0-9a-f]{64}", receipt[key]),
                 f"invalid {key}")
    pins = dict(child_release_sha256=snapshot.expected_release, child_code_hash=EXPECTED_CODE_HASH)
    expected = dict(pins, **AMOUNTS)
    _require(dispatch.encode({k: receipt.get(k) for k in expected}) == dispatch.encode(expected),
             "wrong child pins or transfer amounts")
    raw = _remote_read(dispatch.LEDGER / dispatch.VOUCHER_NAME)
    _require(dispatch.digest(raw) == receipt["termination_voucher_sha256"], "voucher digest mismatch")
    voucher = suite._checked_record(raw)
    _require(raw == dispatch.encode(voucher) and dispatch.encode(voucher["process_clearance"]) ==
             dispatch.encode(snapshot.attestation_obj["process_clearance"]), "changed voucher evidence")
    _require(dispatch.encode({k: voucher.get(k) for k in expected}) == dispatch.encode(expected),
             "voucher does not match transfer")
    dispatch._verify_v21_voucher(voucher)
    data = _remote_read(dispatch.OUT / "v2_import_manifest.json")
    manifest = suite._checked_record(data)
    _require(data == suite._json(manifest) and manifest["sha256"] == receipt["import_manifest_sha256"]
             and manifest["termination_voucher_sha256"] == dispatch.digest(raw)
             and all(manifest.get(k) == v for k, v in pins.items()), "manifest does not match transfer")


def transfer_only(snapshot=None):
    if snapshot is None:
        snapshot = _preflight()
    _verify_sync(snapshot.expected_release)
    directory = _pretransfer_sidecheck(snapshot.attestation_obj)
    before = _remote_tree()
    _save_atomic_once(OPS_DIR / "v2_tree_before.json", before)
    try:
        proc = _dispatch("--terminate-v2-and-import", snapshot, "--attestation", str(ATTESTATION))
        _capture(directory / "transfer", proc)
        proc.check_returncode()
        _verify_transfer(_receipt(proc.stdout, printed=True), snapshot)
    finally:
        after = _remote_tree()
        _save_atomic_once(OPS_DIR / "v2_tree_after.json", after)
        _require(before == after, "parent v2 tree changed during transfer")
    _save_atomic_once(OPS_DIR / "terminate_and_import_receipt.json", proc.stdout)


def _admission(stage, raw, expected_release):
    plan = _object(raw)
    _require(plan["stage"] == stage and plan["release"] == expected_release,
             "wrong admission stage or release")
    n, total, spent = plan["n_target"], plan["total"], plan["spent_sec"]
    _require(type(n) is int and n in (32, 48) and type(total) is int
             and total == dispatch.dispatch_stage_count(stage, n)
             and type(spent) is int and 0 <= spent <= dispatch.BUDGET_SEC, "invalid admission totals")
    caps = plan["max_workers"]
    if stage in dispatch.STAGES[4:]:
        _require(isinstance(caps, dict) and all(type(v) is int for v in caps.values()), "invalid caps")
    else:
        _require(n == 48 and caps is None, "premature target decision")
    inputs = {k: plan[k] for k in ("stage", "release", "prior", "spent_sec", "n_target",
                                    "total", "max_workers")}
    _require(dispatch.encode(dispatch._plan(inputs, plan["geometry"])) == raw,
             "invalid geometry, allocations or reconciliation")
    _save_atomic_once(OPS_DIR / f"{stage}_admission.json", raw)
    return plan


def _mirror(stage, admission_pin):
    return (Path.home() / ".local/state/kg-op/or_upgrade_v2_1" / admission_pin
            / "ledger" / stage / "release.ok")


def _release(stage, expected_release, stdout=None):
    directory = dispatch.LEDGER / stage
    raw = _remote_read(directory / "admission.json")
    plan = _admission(stage, raw, expected_release)
    released = _remote_read(directory / "release.ok")
    sub = _object(released)
    pin = dispatch.digest(raw)
    dispatch._validate_release(sub, plan, pin)
    _require(set(sub) == {"admission", "task_ids", "geometry"} and dispatch.encode(sub) == released,
             "noncanonical release.ok")
    mirror = _mirror(stage, pin)
    if not dispatch.LEDGER.is_dir() or _exists(mirror):
        _require(_local(mirror) == released, "controller mirror mismatch")
    cache = OPS_DIR / f"{stage}_submit.json"
    rc = OPS_DIR / f"{stage}_submit_returncode.txt"
    if stdout is None and _exists(rc) and _local(rc) == b"0":
        # A crash or a rejected stdout comparison must not hide a contradictory
        # successful CLI receipt. Partial output from a failed CLI is diagnostic.
        stdout = _local(OPS_DIR / f"{stage}_submit_stdout.txt")
    for source in (stdout, _local(cache) if _exists(cache) else None):
        if source is not None:
            _require(dispatch.encode(_receipt(source, printed=True)) == released,
                     "submit receipt differs from release.ok")
    if not _exists(cache):
        _save_atomic_once(cache, released)
    return plan, sub, dispatch.digest(released)


def _check_files(files):
    _require(files is not None and "aborted-submit.json" not in files, "missing or aborted submission")
    _require(not any(name.startswith("failed-start-") for name in files),
             "failed-start requires separate unadmitted failure accounting")
    _require({"admission.json", "release.ok"} <= files, "unreleased or incomplete admission")
    _require("contradiction.failure" not in files, "contradictory final observations")


def _submit(stage, snapshot):
    expected_release = snapshot.expected_release
    intent = OPS_DIR / f"{stage}_submit.intent.json"
    prior = [p for p in OPS_DIR.glob(f"{stage}_*") if not p.name.startswith(f"{stage}_halted_reason")]
    _require(not prior, f"prior submit intent or local evidence for {stage}")
    receipt = OPS_DIR / "terminate_and_import_receipt.json"
    if stage == dispatch.RECOVERY_STAGE or _exists(OPS_DIR / "v2_tree_before.json"):
        _require(_local(OPS_DIR / "v2_tree_before.json") == _local(OPS_DIR / "v2_tree_after.json"),
                 "unresolved parent manifest difference")
        _verify_transfer(_receipt(_local(receipt), printed=True), snapshot)
    _require(_preflight().fingerprint() == snapshot.fingerprint(), "release pin changed before submit")
    _save_atomic_once(intent, dispatch.encode(dict(stage=stage, release=expected_release,
                                                  created_at_ns=time.time_ns())))
    proc = _dispatch("--submit", snapshot, "--stage", stage)
    _capture(OPS_DIR / f"{stage}_submit", proc)
    proc.check_returncode()
    _check_files(_stage_files(stage))
    return _release(stage, expected_release, proc.stdout)


def _deferred(task):
    return (any(task.get(k) is not None and task[k] is not False
                for k in ("deferred", "terminal_transition_deferred"))
            or task.get("terminal_transition_deferred_at") is not None)


def _save_deferred(terminal_path, data):
    """Replace only the latest intermediate snapshot, never terminal evidence."""
    path = terminal_path.with_suffix(".deferred.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(_flushed_temp(path, data), path)


def _poll(stage, ids, poll_sec, max_polls=None):
    """Collect the whole terminal batch, including siblings of an invalid task."""
    records = {}
    errors = []
    polls = 0
    while len(records) < len(ids):
        polls += 1
        for tid in ids:
            if tid in records:
                continue
            path = OPS_DIR / f"{stage}_shows" / f"{tid}.json"
            try:
                raw = _output(_scheduler("show", tid))
                try:
                    task, data = _show_json(raw)
                except ValueError:
                    _save_atomic_once(path.with_suffix(".invalid"), raw)
                    raise
                if task.get("id") == tid and (task.get("terminal_transition_deferred") or task.get("deferred")):
                    _save_deferred(path, data)
                    continue
                if task.get("id") != tid or _deferred(task) or task.get("status") not in PENDING + TERMINAL:
                    _save_atomic_once(path.with_suffix(".invalid"), data)
                    raise ValueError("wrong task ID, invalid transition or unknown status")
                if task["status"] in PENDING:
                    continue
                _save_atomic_once(path, data)
                records[tid] = (task, data)
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                errors.append(f"{tid} {exc}")
                records[tid] = None
        if len(records) < len(ids):
            if max_polls is not None and polls >= max_polls:
                raise Halt("poll_exhausted", polls=polls, pending=[tid for tid in ids if tid not in records],
                           errors=errors)
            time.sleep(poll_sec)
    _require(not errors, "invalid scheduler evidence " + ", ".join(errors))
    return records


def _read_start(root, plan, allocation, release_sha, tid):
    start_raw = _remote_read(root / f"start-{allocation[0]}.json")
    initial = _receipt(start_raw)
    _require(set(initial) == {"start", "end", "workers", "cap_sec", "admission", "success",
                              "node", "release_ok_sha256", "task_id"}
             and all(type(initial[k]) is int for k in ("start", "end", "workers", "cap_sec"))
             and initial["node"] in dispatch.NODES, f"invalid start for {tid}")
    dispatch._check_shard_identity(initial, release_sha, tid)
    dispatch._validate_start(initial, plan, allocation)
    return initial, dispatch.digest(start_raw)


def _identity(plan, sub, release_sha, allocation, tid, task, show_raw):
    stage, pin = plan["stage"], sub["admission"]
    a, b, workers, cap = allocation
    root = dispatch.LEDGER / stage
    initial, start_sha = _read_start(root, plan, allocation, release_sha, tid)
    _require(task.get("node") == initial["node"], f"invalid node for {tid}")
    _require(task.get("id") == tid and task.get("cwd") == str(dispatch.CODE), f"wrong id or cwd for {tid}")
    left, right, cores = (task.get(k) for k in ("cpu_parallel_start", "cpu_parallel_end", "cpu_cores"))
    total = plan["total"]
    slots = dispatch.scheduler_slots(stage, plan["n_target"], plan["max_workers"])
    _require(all(type(v) is int for v in (left, right, cores))
             and 0 <= left < right <= slots and 1 <= cores <= right - left
             and [left * total // slots, right * total // slots, cores] == [a, b, workers],
             f"wrong slot mapping for {tid}")
    _require(task.get("signature") == f"KG_op/BMP/or_upgrade_v2_1/{stage}/{left}-{right}",
             f"wrong signature for {tid}")
    wait, mirror = task.get("wait_for_files"), _mirror(stage, pin)
    expected_wait = [str(root / "release.ok")] if dispatch.LEDGER.is_dir() else [str(mirror)]
    _require(wait == expected_wait, f"wrong wait file for {tid}")
    if wait == [str(mirror)]:
        _require(_local(mirror) == dispatch.encode(sub), f"wrong mirror for {tid}")
    _require(isinstance(task.get("cmd"), str), f"missing cmd for {tid}")
    # Render the frozen supervisor, shard slot arguments, executable and every flag.
    batch = dispatch.batch_command(stage, plan["n_target"], plan["release"], pin,
                                   plan["allocations"], slots=slots)
    template = batch[batch.index("--cmd-template") + 1]
    expected = (template.replace("{start}", str(left)).replace("{end}", str(right))
                .replace("{workers}", str(cores)))
    _require(task["cmd"] == expected, f"wrong shard command for {tid}")
    return dict(task_id=tid, start=a, end=b, workers=workers, cap_sec=cap, node=initial["node"],
                slot_start=left, slot_end=right, admission=pin, release_ok_sha256=release_sha,
                start_sha256=start_sha, show_sha256=dispatch.digest(show_raw))


class Halt(RuntimeError):
    def __init__(self, reason, **details):
        super().__init__(reason)
        self.details = dict(reason=reason, **details)


def _positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def _observation(tid, task):
    started = task.get("started_at")
    end, backend = task.get("finished_at"), task.get("backend_finished_at")
    _require(_positive(started), f"invalid started_at for {tid}")
    if not _positive(end) or end < started:
        details = dict(task_id=tid, started_at=started)
        if _positive(backend) and backend >= started:
            details.update(backend_finished_at=backend, provisional_wall_sec=backend - started)
        raise Halt("missing_finished_at", **details)
    if backend is not None:
        _require(_positive(backend), f"invalid backend_finished_at for {tid}")
        if end != backend:
            raise Halt("clock_divergence", task_id=tid, started_at=started, finished_at=end,
                       backend_finished_at=backend, provisional_wall_sec=max(end, backend) - started)
    _require(all(type(task.get(k)) is int and task[k] == v
                 for k, v in (("dispatch_attempt_count", 1), ("retry_count", 0)))
             and not _deferred(task), f"retry or deferred task {tid}")
    status, code = task.get("status"), task.get("exit_code")
    _require(status in TERMINAL and type(code) is int and (status == "done") == (code == 0),
             f"unverified status or exit_code for {tid}")
    wall = float(end - started)
    _require(math.isfinite(wall), f"invalid wall for {tid}")
    return dict(observed_wall_sec=wall, exit_code=code, final=True)


def _stored(plan, raw, expected=None):
    """Protect a prior final even where the provisional high-water mark was larger."""
    rows = dispatch._observations(plan, _object(raw), stored=True)
    _require(all(isinstance(key, str) for key in rows), "unadmitted scheduler failure")
    if expected is not None:
        for key, row in rows.items():
            obs = expected[key]
            if row["final"]:
                _require(row["attested_final_wall_sec"] == obs["observed_wall_sec"]
                         and row["exit_code"] == obs["exit_code"], "conflicting previous final")
            elif row["exit_code"] != 0:
                _require(obs["exit_code"] == row["exit_code"], "contradictory previous failure")
    return rows


def _replay_spend(root, plan, sub, release_sha, rows):
    """Apply the frozen _charges rules to read-only remote receipts."""
    stage_charge = items = 0
    for tid, allocation in zip(sub["task_ids"], plan["allocations"], strict=True):
        a, b, workers, cap = allocation
        initial, _ = _read_start(root, plan, allocation, release_sha, tid)
        done = _receipt(_remote_read(root / f"done-{a}.json"))
        settled = _receipt(_remote_read(root / f"settled-{a}.json"))
        for receipt, times in ((done, ("reaped_sec", "reaped_wall_sec")),
                               (settled, ("reaped_sec", "reaped_wall_sec", "settled_wall_sec", "wall_sec"))):
            dispatch._check_shard_identity(receipt, release_sha, tid)
            _require(set(receipt) == set(initial).union(times) and receipt["success"] is True
                     and all(type(receipt[k]) is int for k in ("start", "end", "workers", "cap_sec"))
                     and all(_positive(receipt[k]) for k in times), f"invalid shard receipt for {tid}")
        wall = dispatch._validated_wall(initial, done, settled)
        observed = rows[str(a)]["observed_wall_sec"]
        _require(observed <= cap, f"observed wall exceeds cap for {tid}")
        stage_charge += workers * math.ceil(max(wall, observed))
        items += b - a
    _require(items == plan["total"], "incomplete settled batch")
    return dispatch.check_budget_invariant(plan["spent_sec"] + stage_charge, 0, 0)


def _verify_settlement(stage, plan, sub, release_sha, expected=None):
    root = dispatch.LEDGER / stage
    allowed = {"admission.json", "release.ok", "observed-wall.json", "settlement.json"}
    allowed.update(f"{kind}-{a}.json" for a, *_ in plan["allocations"]
                   for kind in ("start", "done", "settled"))
    files = _stage_files(stage, total=plan["total"])
    _require(files == allowed, "incomplete or unexpected settled ledger files")
    logical = dispatch.STAGES[1] if stage == dispatch.RECOVERY_STAGE else stage
    raw = _remote_read(root / "settlement.json")
    record = _object(raw)
    sealed = _remote_read(dispatch.OUT / f"{logical}.json")
    _object(sealed)
    seal = suite._read_seal(dispatch.OUT, logical, raw=sealed)
    observed = _remote_read(root / "observed-wall.json")
    rows = _stored(plan, observed, expected)
    _require(set(rows) == {str(a) for a, _, _ in plan["geometry"]}
             and all(r["final"] and r["exit_code"] == 0 for r in rows.values()),
             "unconfirmed settled observations")
    n, spent = record["n_target"], record["spent_sec"]
    _require(_replay_spend(root, plan, sub, release_sha, rows) == spent, "settled shard spend mismatch")
    _require(type(n) is int and n in (0, 32, 48) and (stage == SEAL or n == plan["n_target"])
             and type(spent) is int and plan["spent_sec"] <= spent <= dispatch.BUDGET_SEC
             and type(seal["spent_sec"]) is int and seal["spent_sec"] == spent
             and type(seal["n_target"]) is int and seal["n_target"] == n
             and seal["micro"] is False and seal["code"] == EXPECTED_CODE_HASH,
             "logical and physical decision or spend mismatch")
    physical = dict(stage=stage, release=plan["release"], prior=plan["prior"], n_target=n,
                    spent_sec=spent, release_ok_sha256=release_sha, seal=dispatch.digest(sealed),
                    observed_wall_sha256=dispatch.digest(observed))
    if stage == dispatch.RECOVERY_STAGE:
        physical["logical_stage"] = logical
    _require(dispatch.encode(physical) == raw, "physical settlement or logical seal digest mismatch")
    _require(_stage_files(stage, total=plan["total"]) == files, "ledger changed during settlement replay")
    return seal, {"settlement.json": raw, "observed-wall.json": observed, f"{logical}.json": sealed}


def archive_stage2_seal():
    expected_release = _preflight().expected_release
    _check_files(_stage_files(SEAL))
    plan, sub, release_sha = _release(SEAL, expected_release)
    seal, files = _verify_settlement(SEAL, plan, sub, release_sha)
    files["admission.json"] = dispatch.encode(plan)
    directory = OPS_DIR / "stage2_seal_telemetry"
    for name, data in files.items():
        _save_atomic_once(directory / name, data)

    rounds, spent = seal["round_sec_by_graph"], seal["spent_sec"]
    _require(isinstance(rounds, dict) and set(rounds) == set(suite.GRAPHS)
             and len(rounds) == 10 and all(_positive(t) for t in rounds.values()), "invalid graph times")
    forecast = sum(rounds[g] for g in suite.GRAPHS)
    n, projection, caps = suite.target_gate(spent, forecast, max_pool_workers=dispatch.TARGET_MAX_POOL_WORKERS)
    gate = dict(round_sec=forecast, projected_sec=projection, n_target=n, max_workers=caps,
                **suite._gate_telemetry(spent, n, caps))
    _require(dispatch.encode({k: seal[k] for k in gate}) == dispatch.encode(gate), "gate telemetry mismatch")
    groups = dict(group1_budget=("spent_sec", "remaining_budget_sec"),
                  group2_round_time=("round_sec_by_graph", "round_sec"),
                  group3_projections=("projected_sec", "gate_thresholds"),
                  group4_gate_decision=("n_target", "max_workers", "max_pool_workers"),
                  group5_full_cap_budget=("target_budget_at_full_caps",))
    summary = {group: {key: seal[key] for key in keys} for group, keys in groups.items()}
    summary["group5_full_cap_budget"]["stage2_seal_admission_reconciliation"] = plan["reconciliation"]
    _save_atomic_once(directory / "five_groups_summary.json", dispatch.encode(summary))
    zero = directory / "target_gate_zero_halt.json"
    if n == 0:
        _save_atomic_once(zero, dispatch.encode(dict(reason="normal_zero_gate_stop", n_target=0,
                                                    seal=dispatch.digest(files[f"{SEAL}.json"]))))
    else:
        _require(not _exists(zero), "conflicting prior zero gate")
    return n


def _finish(stage, plan, observations, by_start, snapshot):
    root = dispatch.LEDGER / stage
    failed = any(r["exit_code"] != 0 for r in observations.values())
    # An early terminal task may have been revised while its siblings ran.
    # Compare the complete JSON again at the attestation barrier.
    for shard in by_start.values():
        tid = shard["task_id"]
        current, raw = _show_json(_output(_scheduler("show", tid)))
        if dispatch.digest(raw) != shard["show_sha256"] or _local(
                OPS_DIR / f"{stage}_shows" / f"{tid}.json") != raw:
            _save_atomic_once(OPS_DIR / f"{stage}_shows" / f"{tid}.{dispatch.digest(raw)}.json", raw)
            _observation(tid, current)
            raise Halt("changed_terminal_record", task_id=tid)
    files = _stage_files(stage)
    _check_files(files)
    if "settlement.json" in files:
        return None
    if "observed-wall.json" in files:
        prior = _stored(plan, _remote_read(root / "observed-wall.json"), observations)
        if failed and prior.keys() == observations.keys() and all(r["final"] for r in prior.values()):
            raise Halt("verified_nonzero_exit", already_recorded=True)
    _save_atomic_once(OPS_DIR / f"{stage}_observed_wall.json", dispatch.encode(observations))
    attempts = OPS_DIR / f"{stage}_finish_attempts"
    attempt_dir = attempts / f"attempt_{time.time_ns()}"
    try:
        attempt_dir.mkdir(parents=True)
    except FileExistsError:
        attempt_dir = Path(tempfile.mkdtemp(dir=attempts, prefix=attempt_dir.name + "_"))
    proc = _dispatch("--finish", snapshot, "--stage", stage, "--observed-wall-sec",
                     dispatch.encode(observations).decode())
    _capture(attempt_dir / "finish", proc)
    if failed:
        if proc.returncode == 0 or "settlement.json" in _stage_files(stage):
            raise Halt("fatal_failed_batch_accepted", finish_returncode=proc.returncode)
        rows = _stored(plan, _remote_read(root / "observed-wall.json"), observations)
        _require(rows.keys() == observations.keys() and all(r["final"] for r in rows.values()),
                 "nonzero exit observations not durably recorded")
        raise Halt("verified_nonzero_exit", finish_returncode=proc.returncode)
    proc.check_returncode()
    return dispatch.encode(_receipt(proc.stdout, printed=True))


def _run_stage(stage, poll_sec, max_polls=None):
    snapshot = _preflight()
    expected_release = snapshot.expected_release
    files = _stage_files(stage)
    if files is not None:
        _check_files(files)
    if stage in dispatch.STAGES[4:]:
        if archive_stage2_seal() == 0:
            raise Halt("target_gate_zero")
    batch = _submit(stage, snapshot) if files is None else _release(stage, expected_release)
    plan, sub, release_sha = batch
    observations = stdout = None
    if files is None or "settlement.json" not in files:
        tasks = _poll(stage, sub["task_ids"], poll_sec, max_polls)
        # Reconcile again after waiting. A changed cached receipt, controller mirror
        # or release must fail before any irreversible scheduler attestation.
        files = _stage_files(stage)
        _check_files(files)
        _require(_release(stage, expected_release) == batch, "release changed while polling")
        if "settlement.json" not in files:
            by_start, observations = {}, {}
            for tid, alloc in zip(sub["task_ids"], plan["allocations"], strict=True):
                key = str(alloc[0])
                _require(key not in by_start, "duplicate scientific start")
                by_start[key] = _identity(plan, sub, release_sha, alloc, tid, *tasks[tid])
            _save_atomic_once(OPS_DIR / f"{stage}_id_map.json", dispatch.encode(by_start))
            for start, shard in by_start.items():
                tid = shard["task_id"]
                observations[start] = _observation(tid, tasks[tid][0])
            stdout = _finish(stage, plan, observations, by_start, snapshot)

    _, records = _verify_settlement(stage, plan, sub, release_sha, observations)
    raw = records["settlement.json"]
    _require(stdout is None or stdout == raw, "finish stdout differs from physical settlement")
    _save_atomic_once(OPS_DIR / f"{stage}_settlement.json", raw)
    if stage == SEAL and archive_stage2_seal() == 0:
        print("Stage 2 settled. Normal zero-gate stop.")
    else:
        print(f"{stage} settlement verified.")


def run_stage(stage, poll_sec=30, max_polls=None):
    _require(stage in dispatch.RECOVERY_SEQUENCE and type(poll_sec) is int and poll_sec >= 0,
             "invalid stage or polling interval")
    _require(max_polls is None or (type(max_polls) is int and max_polls > 0), "invalid poll limit")
    try:
        _run_stage(stage, poll_sec, max_polls)
    except Exception as exc:
        details = exc.details if isinstance(exc, Halt) else dict(reason="verification_failed", error=str(exc))
        data = dispatch.encode(dict(stage=stage, **details))
        path = OPS_DIR / f"{stage}_halted_reason.json"
        if _exists(path) and _local(path) != data:
            path = OPS_DIR / f"{stage}_halted_reason_{dispatch.digest(data)}.json"
        _save_atomic_once(path, data)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("sync-only", "verify-sync", "pretransfer-sidecheck", "transfer-only",
                 "sync-and-transfer", "archive-stage2-seal"):
        commands.add_parser(name)
    stage = commands.add_parser("run-stage")
    stage.add_argument("--stage", required=True, choices=dispatch.RECOVERY_SEQUENCE)
    stage.add_argument("--poll-sec", type=int, default=30)
    stage.add_argument("--max-polls", type=int, help="Stop after this many polls (default unlimited)")
    args = parser.parse_args(argv)
    if args.action == "verify-sync":
        print(verify_sync())
        return
    with _ops_lock():
        if args.action == "pretransfer-sidecheck":
            directory = _pretransfer_sidecheck(_preflight().attestation_obj)
            print(directory / "pretransfer_sidecheck.json")
        if args.action == "sync-and-transfer":
            snapshot = _preflight()
            sync_only(snapshot=snapshot)
            transfer_only(snapshot=snapshot)
        if args.action == "sync-only":
            sync_only()
        if args.action == "transfer-only":
            transfer_only()
        if args.action == "run-stage":
            run_stage(args.stage, args.poll_sec, args.max_polls)
        if args.action == "archive-stage2-seal":
            print(f"Verified stage2-seal n_target={archive_stage2_seal()}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"Stopped. {error}")
