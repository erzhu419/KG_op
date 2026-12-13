"""Offline Round 8 regression tests. No subprocess, SSH, scheduler, solver or worker."""
import ast
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import fcntl
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

import v21_stage_ops as ops

sys.path.insert(0, str(ops.BMP / "tests"))
import test_or_upgrade_v21_recovery as fx
from test_or_upgrade_v21_recovery import cohort, frozen, roots  # register the frozen solver-free fixtures

d, suite = ops.dispatch, ops.suite
CAL, SEAL, HIGHS, SCIP, AGG = d.STAGES[2:]
GEOMETRY = [[0, 187, 2], [187, 750, 3]]
SLOTS = [[0, 4, 2], [4, 16, 3]]
WALLS = {"0": 21.25, "187": 41.25}
FSYNC = os.fsync
BAD = "0" * 64
LEASE_IDS = ("19941", "19939", "19940", "19942", "19945", "19943", "19944", "19946")
SACCT = b"""19939|COMPLETED|0:0|2026-12-13T17:22:54
19940|COMPLETED|0:0|2026-12-13T17:22:49
19941|COMPLETED|0:0|2026-12-13T17:22:54
19942|COMPLETED|0:0|2026-12-13T17:22:55
19943|COMPLETED|0:0|2026-12-13T17:42:22
19944|COMPLETED|0:0|2026-12-13T17:37:40
19945|COMPLETED|0:0|2026-12-13T17:30:45
19946|COMPLETED|0:0|2026-12-13T19:46:07
"""


def read(path):
    return json.loads(path.read_bytes())


def completed(stdout=b"", rc=0, stderr=b""):
    return subprocess.CompletedProcess(["offline"], rc, stdout, stderr)


def printed(function, *args):
    with redirect_stdout(StringIO()) as output:
        function(*args)
    return output.getvalue().encode()


def release_tar(raw, *, copies=1, kind=tarfile.REGTYPE, sources=None):
    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for _ in range(copies):
            member = tarfile.TarInfo("release.json")
            member.type = kind
            member.size = len(raw) if member.isfile() else 0
            tar.addfile(member, BytesIO(raw))
        for name, source in (sources or {}).items():
            member = tarfile.TarInfo(name)
            member.size = len(source)
            tar.addfile(member, BytesIO(source))
    return buf.getvalue()


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail(f"unexpected subprocess {args!r}")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setenv("HOME", str(tmp_path))
    local = tmp_path / "ops"
    local.mkdir()
    monkeypatch.setattr(ops, "OPS_DIR", local)
    monkeypatch.setattr(ops, "ATTESTATION", local / "attestation.json")
    monkeypatch.setattr(ops, "RELEASE_PIN_FILE", local / "live_release_pin.json")

    # Extend the child fixture before the recovery ledger binds its release digest.
    # Keep the parent archive and the real code files used by _code_hash intact.
    original_archive = fx._archive

    def archive(code, parent):
        pin = original_archive(code, parent)
        if parent:
            return pin
        release = read(code / "release.json")
        files = release["files"]
        for i in range(ops.EXPECTED_RELEASE_FILE_COUNT - len(files)):
            name = f"fixture/{i:02d}"
            files[name] = fx._put(code / name, name.encode())
        monkeypatch.setattr(ops, "EXPECTED_RELEASE_FILES_SHA256", d.digest(d.encode(files)))
        return fx._put(code / "release.json", d.encode(release))

    monkeypatch.setattr(fx, "_archive", archive)


class Cluster:
    """Only transport and scheduler boundaries are simulated. Use real ledger transactions."""

    def __init__(self, c, monkeypatch):
        self.c = c
        self.local = ops.OPS_DIR
        self.calls, self.posts, self.shows, self.queries = [], [], {}, []
        self.sent = []
        self.forecast = 200.125
        release = (d.CODE / "release.json").read_bytes()
        self.head = json.loads(release)["commit"]
        self.ancestor_rc = self.diff_rc = 0
        self.archive = release_tar(release)
        self.sync_pin = self.verify_pin = self.archive_pin = c.pin
        ops.RELEASE_PIN_FILE.write_bytes(d.encode(dict(
            base_approved_commit=ops.BASE_APPROVED_COMMIT, commit=self.head, release_sha256=c.pin,
            release_files_sha256=ops.EXPECTED_RELEASE_FILES_SHA256, code_hash=ops.EXPECTED_CODE_HASH)))
        self.submit_rc = 0
        self.submit_stdout = None
        self.transfer_edit = lambda receipt: None
        self.finish_edit = lambda result: result
        self.finish_error = None
        self.status = {"tasks": list(c.att["tasks"].values())}
        self.claims = {name: dict(ok=True, claims=[], intents=[]) for name in ops.EXPECTED_CLAIM_CONTROLLERS}
        monkeypatch.setattr(ops, "_expected_claim_controllers", lambda: ops.EXPECTED_CLAIM_CONTROLLERS)
        self.claims_stderr = b""
        self.squeue = b""
        self.sacct = completed(SACCT)
        self.mirror = True
        is_dir = Path.is_dir
        monkeypatch.setattr(Path, "is_dir", lambda path: False if self.mirror and path == c.ledger else is_dir(path))
        self.poll_once = {}
        self.monkeypatch = monkeypatch
        raw = json.dumps(c.att, indent=2).encode()
        ops.ATTESTATION.write_bytes(raw)
        monkeypatch.setattr(ops, "EXPECTED_ATTESTATION_BYTES", len(raw))
        monkeypatch.setattr(ops, "EXPECTED_ATTESTATION_SHA256", d.digest(raw))
        monkeypatch.setattr(d, "release_archive", lambda: (self.archive, self.archive_pin))
        monkeypatch.setattr(ops, "_run", self.run)
        monkeypatch.setattr(ops, "_remote", self.remote)
        monkeypatch.setattr(ops, "_remote_read", self.fetch)

    def fetch(self, path):
        if not path.is_relative_to(self.c.ledger.parent):
            pytest.fail("unexpected remote read")
        return ops._local(path)

    def remote(self, command):
        if command == d.remote_command("--verify", self.c.pin):
            self.queries.append("verify")
            d._verify_archive(d.CODE, self.c.pin)
            return self.verify_pin.encode() + b"\n"
        # Execute only wrapper-owned read-only Python snippets in this
        # process, with their arguments confined to the fixture's parent/ledger.
        argv = shlex.split(command)
        if argv[:3] != [ops.REMOTE_PYTHON, "-B", "-c"] or argv[4] not in (str(d.LEDGER), str(d.V2_REMOTE)):
            pytest.fail(f"unexpected remote command {command}")
        with self.monkeypatch.context() as patch, redirect_stdout(StringIO()) as output:
            patch.setattr(sys, "argv", ["-c", *argv[4:]])
            patch.setattr(subprocess, "run", self.accounting)
            patch.chdir(self.local)
            exec(compile(argv[3], "<offline read>", "exec"), {})
        return output.getvalue().encode()

    def accounting(self, cmd, *, capture_output):
        assert capture_output and cmd == ["sacct", "-n", "-P", "-X", "-j", ",".join(sorted(LEASE_IDS)),
                                          "--format=JobID,State,ExitCode,End"]
        return self.sacct

    def run(self, cmd):
        if cmd == ["git", "rev-parse", "HEAD"]:
            return completed(self.head.encode() + b"\n")
        if cmd == ["git", "merge-base", "--is-ancestor", ops.BASE_APPROVED_COMMIT, self.head]:
            return completed(rc=self.ancestor_rc)
        if cmd == ["git", "diff", "--quiet", ops.BASE_APPROVED_COMMIT, self.head, "--", *d.RELEASE]:
            return completed(rc=self.diff_rc)
        if cmd == ops._claims_command():
            return completed(d.encode(self.claims), stderr=self.claims_stderr)
        if cmd[:3] == ops._scheduler():
            if cmd[3:] == ["status", "--json", "--readonly"]:
                return completed(d.encode(self.status))
            if cmd[3] == "show":
                tid = cmd[4]
                self.queries.append(tid)
                task = self.poll_once.pop(tid, self.shows.get(tid, self.c.att["tasks"].get(tid)))
                return completed(self.show_raw(task) + b"\n\n# source: archive\n# tail log: example\n")
        if cmd == d.transport("squeue -u zhengliang01 -h -o '%i|%N|%T'"):
            return completed(self.squeue)
        if cmd == d.transport(cmd[-1]):
            assert shlex.split(cmd[-1])[4:] == [str(d.V2_REMOTE), ",".join(sorted(LEASE_IDS))]
            return completed(self.remote(cmd[-1]))
        if cmd[:4] != [sys.executable, "-B", "-c", ops._DISPATCH_SCRIPT]:
            pytest.fail(f"unmocked command {cmd}")
        # Exercise the real runner and frozen argument parser. Isolate their
        # process-local bindings and substitute only the execution boundaries.
        results = []

        def transport(command, *, check, input=None):
            assert check
            results.append(self.transport(command, input))

        def submit(stage, pin):
            assert pin == self.c.pin and self.file("submit.intent.json", stage).is_file()
            self.calls.append("--submit")
            if self.submit_rc:
                results.append(completed(b"partial output", self.submit_rc, b"interrupted"))
            else:
                output = self.release(stage)
                results.append(completed(output if self.submit_stdout is None else self.submit_stdout(output),
                                         stderr=b"diagnostic"))

        with self.monkeypatch.context() as patch:
            patch.setattr(sys, "argv", ["-c", *cmd[4:]])
            patch.setattr(d, "release_archive", d.release_archive)
            patch.setattr(d, "Path", d.Path)
            patch.setattr(d, "subprocess", SimpleNamespace(run=transport))
            patch.setattr(d, "_submit", submit)
            exec(compile(cmd[3], "<offline dispatcher>", "exec"), {})
        result, = results
        return result

    def transport(self, command, data):
        if command == d.sync_command(self.c.pin):
            self.calls.append("--sync")
            self.sent.append(data)
            return completed(self.sync_pin.encode() + b"\n")
        if command == d.transport(d.remote_command("--init-v2-1", self.c.pin)):
            self.calls.append("--terminate-v2-and-import")
            self.sent.append(data)
            receipt = d.terminate_v2_and_import(json.loads(data), self.c.pin)
            self.transfer_edit(receipt)
            return completed(d.encode(receipt) + b"\n")
        cmd = shlex.split(command[-1])
        if "--settle" in cmd:
            stage = cmd[cmd.index("--stage") + 1]
            obs = d._parse_observations(cmd[cmd.index("--observed-wall-sec") + 1])
            assert command == d.transport(d.remote_command("--settle", self.c.pin, stage,
                                                           "--observed-wall-sec", d.encode(obs).decode()))
            self.calls.append("--finish")
            self.posts.append(obs)
            # These must already be durable at the instant of the call.
            mapping = read(self.file("id_map.json", stage))
            for key, row in mapping.items():
                path = self.file("shows", stage) / (row["task_id"] + ".json")
                assert row["show_sha256"] == d.digest(path.read_bytes())
                assert str(row["start"]) == key
            if self.finish_error is not None:
                return self.finish_error
            args = SimpleNamespace(stage=stage, release=self.c.pin, observed_wall_sec=obs)
            try:
                result = completed(printed(d.finish, args))
            except ValueError as exc:
                result = completed(b"", 1, str(exc).encode())
            return self.finish_edit(result)
        pytest.fail(f"unmocked dispatcher call {cmd}")

    @staticmethod
    def show_raw(task):
        return json.dumps(task, indent=2).encode()

    def file(self, name, stage=CAL):
        return self.local / f"{stage}_{name}"

    def stage(self, name=CAL):
        ops.main(["run-stage", "--stage", name, "--poll-sec", "0"])

    def release(self, stage=CAL, submit_batch=d._submit):
        """Exercise the frozen _submit including the scheduler's unsorted commit text."""
        c = self.c
        inputs = d._stage_inputs(stage, c.pin)
        slots = d.scheduler_slots(stage, inputs["n_target"], inputs["max_workers"])
        parts = SLOTS if stage == CAL else [[0, slots, 1]]
        ids = [f"t{i + 1}" for i in range(len(parts))]
        rows = [dict(start=a, end=b, workers=w) for a, b, w in parts]
        proposal = dict(plan=rows[::-1], total_items=slots)
        lines = [json.dumps(proposal)]
        lines += [f"submitted {tid} cpu={row['workers']}" for tid, row in zip(ids[::-1], rows[::-1])]
        lines.append(f"submitted {len(ids)} CPU batch shard(s) via one state-lock transaction")
        req = SimpleNamespace(stage=stage, release=c.pin, abort_submit=False)

        def check_output(cmd):
            if cmd == d.cpu_plan_command(slots):
                return d.encode(proposal)
            if cmd == d.transport(d.remote_command("--stage-inputs", c.pin, stage)):
                return d.encode(inputs)
            argv = shlex.split(cmd[-1])
            assert "--admit" in argv
            geometry = json.loads(argv[argv.index("--geometry") + 1])
            req.admission = argv[argv.index("--admission") + 1]
            req.plan = d.admit_stage(stage, c.pin, geometry, req.admission)
            return d.encode(req.plan)

        def submit(cmd, **kwargs):
            if "submit-cpu-batch" in cmd:
                req.template = cmd[cmd.index("--cmd-template") + 1]
                req.wait = Path(cmd[cmd.index("--wait-for-file-template") + 1])
                return completed(("\n".join(lines) + "\n").encode())
            argv = shlex.split(cmd[-1])
            assert "--release-submit" in argv
            req.submission = json.loads(argv[argv.index("--submission") + 1])
            d._record_submission(req)
            return completed()

        with self.monkeypatch.context() as patch:
            patch.setattr(d, "subprocess", SimpleNamespace(check_output=check_output, run=submit,
                          PIPE=subprocess.PIPE, CalledProcessError=subprocess.CalledProcessError))
            output = printed(submit_batch, stage, c.pin)
        fx._stand_in_products(c.dst, stage, inputs["n_target"], self.forecast)
        self.shards(req, ids, parts)
        return output

    def shards(self, req, ids, parts):
        stage = req.stage
        directory = self.c.ledger / stage
        wait = req.wait
        assert wait.read_bytes() == (directory / "release.ok").read_bytes()
        for alloc, tid, (a, b, w) in zip(req.plan["allocations"], ids, parts, strict=True):
            fx._receipts(directory, req.plan, *alloc, 20., "node001")
            wall = WALLS[str(alloc[0])] if stage == CAL else 21.25
            cmd = req.template.replace("{start}", str(a)).replace("{end}", str(b)).replace("{workers}", str(w))
            self.shows[tid] = dict(id=tid, node="node001", cwd=str(d.CODE), cpu_cores=w,
                                   cpu_parallel_start=a, cpu_parallel_end=b, wait_for_files=[str(wait)],
                                   signature=f"KG_op/BMP/or_upgrade_v2_1/{stage}/{a}-{b}", cmd=cmd,
                                   status="done", exit_code=0, started_at=100., finished_at=100. + wall,
                                   backend_finished_at=100. + wall, retry_count=0, dispatch_attempt_count=1)

    def blocked(self):
        with pytest.raises((ValueError, RuntimeError, OSError, subprocess.CalledProcessError)):
            self.stage()
        assert self.calls == [] and self.posts == []
        assert self.file("halted_reason.json").is_file()
        assert not (self.c.ledger / CAL / "settlement.json").exists()
        assert not (self.c.dst / f"{CAL}.json").exists()
        if self.c.voucher.is_file():
            with pytest.raises(FileNotFoundError, match="settlement.json"):
                d._stage_inputs(SEAL, self.c.pin)


def historical_cluster(c, monkeypatch):
    # The frozen solver-free fixture only supplies a Slurm job ID for the last task.
    for tid, job in zip(sorted(c.att["tasks"]), LEASE_IDS, strict=True):
        c.att["tasks"][tid].update(lease_slurm_job_id=job, lease_id=f"retired_{job}",
                                   lease_task_key=f"c:{tid}:key")
    fx._pin_synthetic_scheduler(c.att, monkeypatch)
    return Cluster(c, monkeypatch)


@pytest.fixture
def historical(cohort, monkeypatch):
    return historical_cluster(cohort, monkeypatch)


@pytest.fixture
def cluster(frozen, monkeypatch):
    return historical_cluster(frozen, monkeypatch)


@pytest.fixture
def ready(frozen, monkeypatch):
    req = fx._admit_recovery(frozen, monkeypatch)
    printed(d.finish, req)
    return Cluster(frozen, monkeypatch)


@pytest.fixture
def released(ready):
    ready.release()
    return ready


@pytest.fixture
def small(roots, monkeypatch):
    """Minimal records for field mutations which must stop before dispatcher writes."""
    roots.att = dict(tasks={"t231572": dict(id="t231572", status="failed", lease_id="retired",
                                           lease_slurm_job_id="19946", lease_task_key="c:t231572:key")})
    return Cluster(roots, monkeypatch)


@pytest.fixture
def batch(small):
    h = small
    inputs = dict(stage=CAL, release=h.c.pin, prior="a" * 64, spent_sec=38841,
                  n_target=48, total=750, max_workers=None)
    plan = d._plan(inputs, GEOMETRY)
    directory = h.c.ledger / CAL
    directory.mkdir()
    d.save(directory / "admission.json", plan)
    pin = d.digest(d.encode(plan))
    ids = ["t1", "t2"]
    d.save(directory / "release.ok", dict(admission=pin, task_ids=ids, geometry=GEOMETRY))
    cmd = d.batch_command(CAL, 48, h.c.pin, pin, plan["allocations"], slots=16)
    wait = ops._mirror(CAL, pin)
    fx._put(wait, (directory / "release.ok").read_bytes())
    req = SimpleNamespace(stage=CAL, plan=plan, wait=wait, template=cmd[cmd.index("--cmd-template") + 1])
    h.shards(req, ids, SLOTS)
    return h


@pytest.mark.parametrize("mode", ["new", "missing-cache", "cached"])
def test_real_two_shard_success_and_idempotent_settled_recovery(ready, mode):
    h = ready
    assert d._stage_inputs(CAL, h.c.pin)["spent_sec"] == 38841
    if mode != "new":
        h.mirror = mode != "missing-cache"
        stdout = h.release()
        if mode == "cached":
            h.file("submit.json").write_bytes(stdout)  # legacy print newline
            h.shows["t1"]["backend_finished_at"] = None
        h.poll_once["t2"] = dict(h.shows["t2"], status="running")
    h.stage()
    directory = h.c.ledger / CAL
    assert h.calls == (["--submit", "--finish"] if mode == "new" else ["--finish"])
    if mode == "new":
        assert h.file("submit_stdout.txt").read_bytes() == (directory / "release.ok").read_bytes() + b"\n"
        assert h.file("submit_stderr.txt").read_bytes() == b"diagnostic"
        assert h.file("submit.json").read_bytes() == (directory / "release.ok").read_bytes()
    else:
        assert h.queries.count("t2") == 3
    assert h.posts == [{key: dict(observed_wall_sec=wall, exit_code=0, final=True)
                        for key, wall in WALLS.items()}]
    plan = read(h.file("admission.json"))
    assert plan["geometry"] == GEOMETRY and plan["total"] == 750
    assert plan["reconciliation"]["admitted_total_workers"] == 5
    assert d.scheduler_slots(CAL, 48, None) == 16
    mapping = read(h.file("id_map.json"))
    assert [mapping[str(a)]["task_id"] for a, _, _ in GEOMETRY] == ["t1", "t2"]
    for tid in ["t1", "t2"]:
        assert (h.file("shows") / f"{tid}.json").read_bytes() == h.show_raw(h.shows[tid])
    assert read(h.file("settlement.json"))["spent_sec"] == 39011
    assert d._stage_inputs(SEAL, h.c.pin)["spent_sec"] == 39011
    observed = directory / "observed-wall.json"
    original = observed.read_bytes(), observed.stat().st_mtime_ns
    h.calls.clear()
    h.queries.clear()
    h.file("settlement.json").unlink()
    h.stage()
    assert h.calls == h.queries == []
    assert (observed.read_bytes(), observed.stat().st_mtime_ns) == original
    assert h.file("settlement.json").read_bytes() == (directory / "settlement.json").read_bytes()


def test_swap_only_cached_task_ids_never_posts_38991(released):
    h = released
    raw = (h.c.ledger / CAL / "release.ok").read_bytes()
    sub = json.loads(raw)
    sub["task_ids"].reverse()
    h.file("submit.json").write_bytes(d.encode(sub))
    h.blocked()
    assert not (h.c.ledger / CAL / "observed-wall.json").exists()
    assert (h.c.ledger / CAL / "release.ok").read_bytes() == raw



@pytest.mark.parametrize("field,bad", [
    ("id", "t2"), ("node", "node003"), ("cwd", "/other"), ("cpu_cores", 3), ("cpu_cores", 2.0),
    ("cpu_cores", True), ("cpu_parallel_start", False), ("cpu_parallel_start", 1),
    ("cpu_parallel_end", 4.), ("cpu_parallel_end", 5), ("signature", f"KG_op/BMP/or_upgrade_v2_1/{CAL}/0-187"),
    ("wait_for_files", []), ("wait_for_files", ["/somewhere/ledger/stage2-cal/release.ok"]),
    ("wait_for_files", "release.ok"), ("cmd", None),
])
def test_wrong_show_identity(batch, field, bad):
    batch.shows["t1"][field] = bad
    batch.blocked()
    assert set(batch.queries) == {"t1", "t2"}


def test_command_newline_before_shard_rejected(batch):
    task = batch.shows["t1"]
    original = task["cmd"]
    task["cmd"] = original.replace(" --shard", "\n--shard")
    assert task["cmd"] != original and shlex.split(task["cmd"]) == shlex.split(original)
    batch.blocked()
    assert "wrong shard command for t1" in read(batch.file("halted_reason.json"))["error"]


@pytest.mark.parametrize("mounted", [True, False])
def test_alternate_wait_path_rejected_even_if_both_copies_match(batch, mounted):
    batch.mirror = not mounted
    remote = d.LEDGER / CAL / "release.ok"
    mirror = ops._mirror(CAL, read(remote)["admission"])
    assert d.LEDGER.is_dir() is mounted and mirror.read_bytes() == remote.read_bytes()
    batch.shows["t1"]["wait_for_files"] = [str(mirror if mounted else remote)]
    batch.blocked()
    assert "wrong wait file for t1" in read(batch.file("halted_reason.json"))["error"]


@pytest.mark.parametrize("flag", ["--release", "--admission", "--stage"])
@pytest.mark.parametrize("mode", ["changed", "duplicate", "equals"])
def test_wrong_or_ambiguous_command(batch, flag, mode):
    task = batch.shows["t2"]
    argv = shlex.split(task["cmd"])
    k = argv.index(flag)
    if mode == "changed":
        argv[k + 1] += "x"
    elif mode == "duplicate":
        argv += argv[k:k + 2]
    else:
        argv += [flag + "=wrong"]
    task["cmd"] = shlex.join(argv)
    batch.blocked()


@pytest.mark.parametrize("fault", ["slot_start", "slot_end", "workers", "unrelated", "script", "shard",
                                   "missing_flag", "bad_quote", "extra_wait"])
def test_exact_shard_invocation_and_single_wait_required(batch, fault):
    task = batch.shows["t1"]
    argv = shlex.split(task["cmd"])
    pos = argv.index("shard")
    if fault in ("slot_start", "slot_end", "workers"):
        index = pos + {"slot_start": 1, "slot_end": 2, "workers": 3}[fault]
        argv[index] = str(int(argv[index]) + 1)
    elif fault == "unrelated":
        argv = ["/bin/echo", *argv[argv.index("--stage"):argv.index("--allocation-plan")]]
    elif fault == "script":
        argv[argv.index("experiments/dispatch_or_upgrade_cluster.py")] = "elsewhere/dispatch_or_upgrade_cluster.py"
    elif fault == "shard":
        argv[pos] = "another"
    elif fault == "missing_flag":
        argv.remove("--shard")
    elif fault == "extra_wait":
        task["wait_for_files"].append("/other/release.ok")
    task["cmd"] = shlex.join(argv) + ("'" if fault == "bad_quote" else "")
    batch.blocked()
    assert not batch.file("id_map.json").exists()


@pytest.mark.parametrize("field,bad", [
    ("task_id", "t2"), ("release_ok_sha256", BAD), ("admission", BAD), ("node", "node002"),
    ("start", False), ("end", 187.), ("end", 186), ("workers", 1), ("workers", 2.0), ("success", 0),
])
def test_wrong_shard_start(batch, field, bad):
    path = batch.c.ledger / CAL / "start-0.json"
    path.write_bytes(d.encode(dict(read(path), **{field: bad})))
    batch.blocked()


@pytest.mark.parametrize("fault", [
    "duplicate_ids", "invalid_id", "short_ids", "duplicate_start", "bad_geometry", "wrong_admission",
    "wrong_stage", "wrong_release", "bool_total", "bad_reconciliation", "release_lf", "mirror_changed",
    "missing_mirror", "duplicate_json_key", "extra_newline", "junk", "nonfinite", "unadmitted_failure",
    "prior_final", "contradiction", "conflicting_show", "conflicting_map",
])
def test_invalid_receipts_and_immutable_evidence(batch, fault):
    h = batch
    directory = h.c.ledger / CAL
    release, admission = directory / "release.ok", directory / "admission.json"
    sub, plan = read(release), read(admission)
    mirror = ops._mirror(CAL, sub["admission"])
    if fault in ("duplicate_ids", "invalid_id", "short_ids", "duplicate_start", "bad_geometry", "wrong_admission"):
        if fault == "duplicate_ids":
            sub["task_ids"] = ["t1", "t1"]
        if fault == "invalid_id":
            sub["task_ids"][0] = "../t4"
        if fault == "short_ids":
            sub["task_ids"].pop()
        if fault == "duplicate_start":
            plan["geometry"][1][0] = sub["geometry"][1][0] = 0
            admission.write_bytes(d.encode(plan))
            sub["admission"] = d.digest(admission.read_bytes())
        if fault == "bad_geometry":
            sub["geometry"][0][0] = False
        if fault == "wrong_admission":
            sub["admission"] = BAD
        release.write_bytes(d.encode(sub))
        mirror.write_bytes(d.encode(sub))
    elif fault in ("wrong_stage", "wrong_release", "bool_total", "bad_reconciliation"):
        plan.update({"wrong_stage": dict(stage=SEAL), "wrong_release": dict(release=BAD),
                     "bool_total": dict(total=True), "bad_reconciliation": dict(reconciliation={})}[fault])
        admission.write_bytes(d.encode(plan))
    elif fault in ("release_lf", "mirror_changed"):
        (release if fault == "release_lf" else mirror).write_bytes(d.encode(sub) + b"\n")
    elif fault == "missing_mirror":
        mirror.unlink()
    elif fault in ("duplicate_json_key", "extra_newline", "junk", "nonfinite"):
        raw = release.read_bytes()
        h.file("submit.json").write_bytes({
            "duplicate_json_key": b'{"task_ids": [], ' + raw[1:],
            "extra_newline": raw + b"\n\n", "junk": raw + b" more", "nonfinite": b'{"k":NaN}',
        }[fault])
    elif fault == "unadmitted_failure":
        d.save(directory / "failed-start-42.json", dict(charged_sec=4))
    elif fault == "prior_final":
        d.save(directory / "observed-wall.json", {"0": dict(final=True, observed_wall_sec=20., exit_code=0)})
    elif fault == "contradiction":
        d.save(directory / "contradiction.failure", {})
    elif fault == "conflicting_show":
        fx._put(h.file("shows") / "t1.json", b"old show")
    elif fault == "conflicting_map":
        fx._put(h.file("id_map.json"), b"old map")
    h.blocked()
    assert not (directory / "contradiction.failure").exists() or fault == "contradiction"
    if fault == "conflicting_show":
        assert (h.file("shows") / "t1.json").read_bytes() == b"old show"
    if fault == "conflicting_map":
        assert h.file("id_map.json").read_bytes() == b"old map"


@pytest.mark.parametrize("status,code", [
    ("failed", 0), ("failed", False), ("failed", 0.9), ("cancelled", 0), ("done", 1),
])
def test_round8_status_contradictions_keep_reservation(released, status, code):
    h = released
    h.shows["t1"].update(status=status, exit_code=code)
    h.poll_once["t2"] = dict(h.shows["t2"], status="queued")
    h.blocked()
    assert h.queries == ["t1", "t2", "t2"]
    assert not (h.c.ledger / CAL / "observed-wall.json").exists()
    assert set(p.name for p in h.file("shows").iterdir()) == {"t1.json", "t2.json"}


@pytest.mark.parametrize("change", [
    dict(status="unknown"), dict(status="forgotten"), dict(exit_code=None), dict(exit_code=False),
    dict(exit_code=0.), dict(exit_code=0.9), dict(status="cancelled", exit_code=True),
    dict(dispatch_attempt_count=True), dict(dispatch_attempt_count=2), dict(dispatch_attempt_count=1.),
    dict(retry_count=False), dict(retry_count=1), dict(retry_count=None),
    dict(terminal_transition_deferred=0), dict(terminal_transition_deferred_at=0), dict(deferred=0),
    dict(started_at=None), dict(started_at=True),
    dict(started_at=0), dict(started_at=float("inf")), dict(started_at=float("nan")),
    dict(backend_finished_at=False), dict(backend_finished_at=float("inf")),
    dict(backend_finished_at=-1), dict(backend_finished_at="121.25"),
])
def test_no_coercion_or_unverified_terminal_batch(batch, change):
    batch.shows["t1"].update(change)
    batch.shows["t2"].update(status="failed", exit_code=137)  # contradiction always wins
    batch.blocked()
    invalid = change.get("status", "done") not in ops.TERMINAL or any("deferred" in k for k in change)
    path = batch.file("shows") / ("t1.invalid" if invalid else "t1.json")
    assert path.read_bytes() == batch.show_raw(batch.shows["t1"])
    assert not batch.file("observed_wall.json").exists()


@pytest.mark.parametrize("flag", ["terminal_transition_deferred", "deferred"])
def test_deferred_running_then_done_settles_with_only_definitive_show(released, flag):
    h = released
    final = h.shows["t1"]
    final[flag] = False
    pending = dict(final, status="running", exit_code=None, finished_at=None,
                   terminal_transition_deferred_at=120., **{flag: True})
    h.poll_once["t1"] = pending
    h.stage()
    assert h.queries == ["t1", "t2", "t1", "t1", "t2"]
    assert (h.file("shows") / "t1.deferred.json").read_bytes() == h.show_raw(pending)
    assert (h.file("shows") / "t1.json").read_bytes() == h.show_raw(final)
    assert read(h.file("id_map.json"))["0"]["show_sha256"] == d.digest(h.show_raw(final))
    assert not h.file("halted_reason.json").exists()
    assert h.calls == ["--finish"] and read(h.file("settlement.json"))["spent_sec"] == 39011


@pytest.mark.parametrize("status", ["done", "failed", "cancelled"])
def test_deferred_terminal_exhaustion_then_definitive_restart(released, status):
    h = released
    final = h.shows["t1"]
    h.shows["t1"] = dict(final, status=status, terminal_transition_deferred=True,
                         terminal_transition_deferred_at=121., exit_code=0 if status == "done" else 137)
    h.poll_once["t1"] = dict(h.shows["t1"], terminal_transition_deferred_at=120.)
    with pytest.raises(ops.Halt, match="poll_exhausted"):
        ops.main(["run-stage", "--stage", CAL, "--poll-sec", "0", "--max-polls", "2"])
    assert h.queries == ["t1", "t2", "t1"] and not h.calls and not h.posts
    assert read(h.file("halted_reason.json"))["pending"] == ["t1"]
    assert read(h.file("shows") / "t1.deferred.json") == h.shows["t1"]
    assert not (h.file("shows") / "t1.json").exists()
    assert not (h.c.ledger / CAL / "observed-wall.json").exists()
    h.shows["t1"] = dict(final, terminal_transition_deferred=False)
    h.stage()
    assert read(h.file("shows") / "t1.json") == h.shows["t1"]
    assert h.calls == ["--finish"] and read(h.file("settlement.json"))["spent_sec"] == 39011


def test_invalid_poll_limit_rejected_before_submission(small):
    with pytest.raises(ValueError, match="poll limit"):
        ops.main(["run-stage", "--stage", CAL, "--max-polls", "0"])
    assert not small.calls and not small.file("submit.intent.json").exists()


@pytest.mark.parametrize("key", ["status", "exit_code", "retry_count", "dispatch_attempt_count", "started_at"])
def test_missing_terminal_field(batch, key):
    del batch.shows["t2"][key]
    batch.blocked()


@pytest.mark.parametrize("bad", [None, False, -1, 99., float("nan"), float("inf"), "121.25"])
def test_invalid_finished_at_never_uses_backend_as_final(batch, bad):
    batch.shows["t1"]["finished_at"] = bad
    batch.blocked()
    reason = read(batch.file("halted_reason.json"))
    assert reason["reason"] == "missing_finished_at" and reason["provisional_wall_sec"] == 21.25


@pytest.mark.parametrize("clock", ["later", "earlier", "missing"])
def test_round8_clock_pause_before_finish(released, clock):
    h = released
    task = h.shows["t1"]
    if clock == "missing":
        del task["finished_at"]
    else:
        task["finished_at"] += 5.5 if clock == "later" else -5.5
    h.blocked()
    result = read(h.file("halted_reason.json"))
    assert result["provisional_wall_sec"] == (26.75 if clock == "later" else 21.25)
    assert result["backend_finished_at"] == 121.25
    if clock == "missing":
        assert result["reason"] == "missing_finished_at"
    else:
        assert result["reason"] == "clock_divergence"
        assert result["finished_at"] == task["finished_at"]
    assert not (h.c.ledger / CAL / "observed-wall.json").exists()


@pytest.mark.parametrize("status,code,unexpected", [
    ("failed", 137, False), ("cancelled", -15, False), ("failed", 137, True),
])
def test_verified_failure_posts_honestly_but_cannot_settle(released, status, code, unexpected):
    h = released
    h.shows["t2"].update(status=status, exit_code=code)
    if unexpected:
        h.finish_edit = lambda result: completed()
    reason = "fatal_failed_batch_accepted" if unexpected else "verified_nonzero_exit"
    with pytest.raises(ops.Halt, match=reason):
        h.stage()
    assert h.calls == ["--finish"]
    assert h.posts[0]["187"] == dict(observed_wall_sec=41.25, exit_code=code, final=True)
    directory = h.c.ledger / CAL
    stored = read(directory / "observed-wall.json")
    assert stored["187"] == dict(h.posts[0]["187"], attested_final_wall_sec=41.25)
    assert not (directory / "settlement.json").exists()
    assert read(h.file("halted_reason.json"))["reason"] == reason
    with pytest.raises(FileNotFoundError, match="settlement.json"):
        d._stage_inputs(SEAL, h.c.pin)
    with pytest.raises(ops.Halt, match="verified_nonzero_exit"):
        h.stage()
    assert len(h.posts) == 1



@pytest.mark.parametrize("fault", ["missing", "symlink"])
def test_release_pin_must_be_a_local_regular_file(small, fault):
    path = ops.RELEASE_PIN_FILE
    saved = path.rename(path.with_suffix(".saved"))
    if fault == "symlink":
        path.symlink_to(saved)
    with pytest.raises(ValueError, match="missing or linked evidence"):
        ops._preflight()
    if fault == "missing":
        assert not path.exists()
    else:
        assert path.is_symlink()


@pytest.mark.parametrize("fault", ["noncanonical", "duplicate", "nan", "newline", "trailing", "missing_key"])
def test_release_pin_requires_exact_canonical_json(small, fault):
    path = ops.RELEASE_PIN_FILE
    raw = path.read_bytes()
    pin = json.loads(raw)
    path.write_bytes({
        "noncanonical": json.dumps(pin, indent=2).encode(),
        "duplicate": b'{"commit": "' + small.head.encode() + b'", ' + raw[1:],
        "nan": json.dumps(dict(pin, code_hash=float("nan")), sort_keys=True).encode(),
        "newline": raw + b"\n",
        "trailing": raw + b"{}",
        "missing_key": d.encode({k: v for k, v in pin.items() if k != "commit"}),
    }[fault])
    with pytest.raises(ValueError):
        ops._load_release_pin()


@pytest.mark.parametrize("field,value,error", [
    ("extra", 1, "invalid release pin keys"),
    ("base_approved_commit", "a" * 40, "wrong approved base commit"),
    ("commit", "A" * 40, "invalid pinned commit"),
    ("commit", "a" * 39, "invalid pinned commit"),
    ("commit", 1, "invalid pinned commit"),
    ("release_sha256", "g" * 64, "invalid pinned release digest"),
    ("release_sha256", "a" * 65, "invalid pinned release digest"),
    ("release_sha256", None, "invalid pinned release digest"),
    ("release_files_sha256", BAD, "wrong pinned release tree"),
    ("code_hash", BAD, "wrong pinned code hash"),
])
def test_release_pin_schema_and_content_pins(small, field, value, error):
    path = ops.RELEASE_PIN_FILE
    path.write_bytes(d.encode(dict(read(path), **{field: value})))
    with pytest.raises(ValueError, match=error):
        ops._load_release_pin()


@pytest.mark.parametrize("copies,kind", [(0, tarfile.REGTYPE), (2, tarfile.REGTYPE), (1, tarfile.SYMTYPE)])
def test_archive_requires_one_regular_release_json(small, copies, kind):
    small.archive = release_tar((d.CODE / "release.json").read_bytes(), copies=copies, kind=kind)
    with pytest.raises(ValueError, match="expected one regular release.json"):
        ops._preflight()


@pytest.mark.parametrize("fault,error", [
    ("digest", "release.json digest mismatch"),
    ("noncanonical", "noncanonical dispatcher receipt"),
    ("commit", "release.json commit mismatch"),
    ("extra_key", "release.json commit mismatch"),
    ("not_dict", "invalid release file manifest"),
    ("count", "invalid release file manifest"),
    ("bad_hex", "invalid release file manifest"),
    ("non_string", "invalid release file manifest"),
    ("tree", "release files tree hash mismatch"),
])
def test_archive_manifest_independent_of_reported_digest(small, fault, error):
    release = read(d.CODE / "release.json")
    files = release["files"]
    first = next(iter(files))
    if fault == "commit":
        release["commit"] = "2" * 40
    elif fault == "extra_key":
        release["extra"] = 1
    elif fault == "not_dict":
        release["files"] = list(files)
    elif fault == "count":
        del files[first]
        assert len(files) == 57
    elif fault in ("bad_hex", "non_string", "tree"):
        files[first] = {"bad_hex": "G" * 64, "non_string": 0, "tree": BAD}[fault]
    raw = d.encode(release)
    if fault in ("digest", "noncanonical"):
        raw += b"\n"
    small.archive = release_tar(raw)
    if fault != "digest":
        # The reported and external digests agree even for a malformed manifest.
        small.archive_pin = d.digest(raw)
        path = ops.RELEASE_PIN_FILE
        path.write_bytes(d.encode(dict(read(path), release_sha256=small.archive_pin)))
    with pytest.raises(ValueError, match=error):
        ops._preflight()


def forbid_remote_work(monkeypatch):
    run = ops._run

    def forbidden(*args):
        pytest.fail(f"remote or dispatcher work before preflight: {args!r}")

    def git_only(cmd):
        if cmd[0] != "git":
            forbidden(cmd)
        return run(cmd)

    monkeypatch.setattr(ops, "_run", git_only)
    monkeypatch.setattr(ops, "_remote", forbidden)
    monkeypatch.setattr(ops, "_remote_read", forbidden)
    monkeypatch.setattr(ops, "_dispatch", forbidden)


@pytest.mark.parametrize("fault,error", [
    ("head", "wrong HEAD"),
    ("ancestor", "HEAD does not descend from approved base commit"),
    ("diff", "release files diverged from approved base commit"),
    ("archive", "wrong release archive"),
    ("dirty", "dirty archive"),
    ("code", "wrong code hash"),
    ("length", "wrong attestation length"),
    ("raw_sha", "wrong raw attestation hash"),
])
def test_local_preflight_fails_before_remote_work(small, fault, error, monkeypatch):
    h = small
    if fault == "head":
        h.head = "2" * 40
    if fault == "ancestor":
        h.ancestor_rc = 1
    if fault == "diff":
        h.diff_rc = 1
    if fault == "archive":
        h.archive_pin = BAD
    if fault == "dirty":
        def dirty():
            raise ValueError("dirty archive")
        monkeypatch.setattr(d, "release_archive", dirty)
    if fault == "code":
        monkeypatch.setattr(suite, "_code_hash", lambda: BAD)
    if fault == "length":
        ops.ATTESTATION.write_bytes(ops.ATTESTATION.read_bytes() + b"\n")
    if fault == "raw_sha":
        raw = ops.ATTESTATION.read_bytes()
        ops.ATTESTATION.write_bytes(raw.replace(b"\n", b" ", 1))
        assert read(ops.ATTESTATION) == h.c.att
    forbid_remote_work(monkeypatch)
    for action in ["sync-only", "verify-sync", "pretransfer-sidecheck", "transfer-only",
                   "sync-and-transfer", "archive-stage2-seal"]:
        with pytest.raises(ValueError, match=error):
            ops.main([action])
    with pytest.raises(ValueError, match=error):
        h.stage()
    assert read(h.file("halted_reason.json"))["error"] == error
    assert not h.file("submit.intent.json").exists()
    assert h.calls == h.posts == h.queries == []


@pytest.mark.parametrize("settled", [False, True])
def test_cached_recovery_requires_preflight_before_ledger_access(released, settled, monkeypatch):
    h = released
    h.file("submit.json").write_bytes((h.c.ledger / CAL / "release.ok").read_bytes())
    if settled:
        h.stage()
    before = fx._tree(h.c.ledger)
    ops.RELEASE_PIN_FILE.unlink()
    forbid_remote_work(monkeypatch)
    with pytest.raises(ValueError, match="missing or linked evidence"):
        h.stage()
    assert fx._tree(h.c.ledger) == before


@pytest.mark.parametrize("fault", ["sync_reply", "remote_release", "verify_reply", "remote_code"])
def test_sync_checks_real_bare_pin_and_remote_verification(small, fault):
    h = small
    if fault == "sync_reply":
        h.sync_pin = BAD
    if fault == "remote_release":
        (d.CODE / "release.json").write_bytes(b"{}")
    if fault == "verify_reply":
        h.verify_pin = BAD
    if fault == "remote_code":
        (d.CODE / "extra").write_bytes(b"untracked")
    with pytest.raises(ValueError):
        ops.main(["sync-and-transfer"])
    assert h.calls == ["--sync"]


def other_lease(i):
    tid = f"t{231736 - i}"
    return dict(id=tid, node=("node005", "node003", "node002", "node001")[i],
                project="MetaPrior_FourPillars", status="running", lease_id=f"other_{i}",
                lease_slurm_job_id=str(20004 + i), lease_task_key=f"owner:{tid}:token",
                signature="MetaPrior_FourPillars/mmlib_dev_run_v2", cmd="unrelated", cwd="/other")


def shared_jobs(h):
    for i in range(4):
        task = other_lease(i)
        h.status["tasks"].append(task)
        h.squeue += f"{20004 + i}|{task['node']}|RUNNING\n".encode()


@pytest.mark.parametrize("separate", [True, False])
def test_recovery_after_one_shot_sync_and_real_transfer(cluster, separate):
    h = cluster
    shared_jobs(h)
    original = ops.ATTESTATION.read_bytes()
    if separate:
        ops.main(["sync-only"])
        before = fx._tree(h.local)
        ops.main(["verify-sync"])
        assert fx._tree(h.local) == before
        ops.main(["transfer-only"])
    else:
        ops.main(["sync-and-transfer"])
    assert h.calls == ["--sync", "--terminate-v2-and-import"]
    assert ops.ATTESTATION.read_bytes() == original
    assert (h.local / "v2_tree_before.json").read_bytes() == (h.local / "v2_tree_after.json").read_bytes()
    receipt = read(h.local / "terminate_and_import_receipt.json")
    assert receipt["termination_voucher_sha256"] == d.digest(h.c.voucher.read_bytes())
    manifest = read(h.c.dst / "v2_import_manifest.json")
    assert receipt["import_manifest_sha256"] == manifest["sha256"]
    assert all(receipt[k] == v for k, v in ops.AMOUNTS.items())
    result = read(h.local / "pretransfer_sidecheck.json")
    assert result["cleared"] is True
    for i in range(4):
        entry = result["squeue_attribution"][str(20004 + i)]
        assert entry["tasks"][0]["id"] == other_lease(i)["id"]
        assert entry["tasks"][0]["project"] == "MetaPrior_FourPillars"
        assert entry["node"] == other_lease(i)["node"]
    for name, meta in result["outputs"].items():
        assert d.digest((h.local / f"pretransfer_{name}_stdout.txt").read_bytes()) == meta["sha256"]
    assert d._stage_inputs(d.RECOVERY_STAGE, h.c.pin)["spent_sec"] == 38739


def test_verified_snapshot_is_immutable(historical):
    snapshot = ops._preflight()
    attestation, raw, archive, release = snapshot
    assert (raw, archive, release) == (ops.ATTESTATION.read_bytes(), historical.archive, historical.c.pin)
    assert d.encode(attestation) == d.encode(json.loads(raw))
    with pytest.raises(AttributeError):
        snapshot.expected_release = BAD
    with pytest.raises(TypeError):
        attestation["tasks"]["t231572"]["id"] = "t9"
    with pytest.raises(TypeError):
        attestation["tasks"]["t231572"]["alive_pids"][0] = 0


@pytest.mark.parametrize("action", ["sync-only", "transfer-only"])
def test_dispatch_uses_verified_inputs_after_final_parent_check(cluster, monkeypatch, action):
    h = cluster
    archive, raw = h.archive, ops.ATTESTATION.read_bytes()
    paths = []
    main = d.main

    def run(cmd):
        if cmd[:4] == [sys.executable, "-B", "-c", ops._DISPATCH_SCRIPT]:
            paths.append(Path(cmd[4]))
            assert paths[0].read_bytes() == archive
            if action == "transfer-only":
                paths.append(Path(cmd[-1]))
                assert str(ops.ATTESTATION) not in cmd and paths[-1].read_bytes() == raw
            assert all(p.parent == h.local and p.stat().st_mode & 0o777 == 0o600 for p in paths)
            # Simulate a checkout and replacement after both preflights, before child startup.
            h.head, h.archive_pin, h.archive = "2" * 40, BAD, b"different archive"
            ops.ATTESTATION.write_bytes(b"{}")
        return h.run(cmd)

    def after_child_check():
        assert d.release_archive() == (archive, h.c.pin)
        if action == "transfer-only":
            assert sys.argv[-2:] == ["--attestation", str(paths[1])]
            paths[1].write_bytes(b"{}")  # Even this late replacement cannot change the CLI read.
        main()

    monkeypatch.setattr(ops, "_run", run)
    monkeypatch.setattr(d, "main", after_child_check)
    ops.main([action])
    assert h.sent == [archive if action == "sync-only" else d.encode(json.loads(raw))]
    assert paths and all(not p.exists() for p in paths)


@pytest.mark.parametrize("corrupt", [None, d.SCRIPT, "experiments/or_upgrade_design.py"])
def test_clean_child_loads_controller_modules_from_verified_tar(small, monkeypatch, corrupt):
    sources = {name: (d.CODE / name).read_bytes() for name in (d.SCRIPT, "experiments/or_upgrade_design.py")}
    if corrupt:
        sources[corrupt] += b"\n"
    small.archive = release_tar((d.CODE / "release.json").read_bytes(), sources=sources)
    snapshot = ops._preflight()
    sent = []

    def transport(cmd, *, input, check):
        assert check and f"--verify --release {small.c.pin}" in cmd[-1]
        sent.append(input)
        return completed()

    def run(cmd):
        if cmd[:4] != [sys.executable, "-B", "-c", ops._DISPATCH_SCRIPT]:
            return small.run(cmd)
        with monkeypatch.context() as patch:
            # Emulate a fresh interpreter with a different checkout on disk.
            patch.chdir(small.local)
            patch.syspath_prepend(str(small.local))
            fx._put(small.local / "experiments/__init__.py", b"raise RuntimeError('changed checkout')")
            for name in ("experiments", "experiments.or_upgrade_design", "experiments.dispatch_or_upgrade_cluster"):
                patch.delitem(sys.modules, name)
            patch.setattr(subprocess, "run", transport)
            patch.setattr(sys, "argv", ["-c", *cmd[4:]])
            exec(compile(cmd[3], "<clean child>", "exec"), {})
        return completed()

    monkeypatch.setattr(ops, "_run", run)
    if corrupt:
        with pytest.raises(ValueError, match="dispatcher source digest mismatch"):
            ops._dispatch("--sync", snapshot)
        assert not sent
    else:
        ops._dispatch("--sync", snapshot)
        assert sent == [snapshot.archive_bytes]


@pytest.mark.parametrize("corrupt", ["archive", "attestation"])
def test_dispatch_child_rechecks_private_inputs_and_cleans_up(small, monkeypatch, corrupt):
    snapshot = ops._preflight()
    paths = {}

    def run(cmd):
        if cmd[:3] == [sys.executable, "-B", "-c"]:
            paths.update(archive=Path(cmd[4]), attestation=Path(cmd[-1]))
            paths[corrupt].write_bytes(b"corrupt")
        return small.run(cmd)

    monkeypatch.setattr(ops, "_run", run)
    with pytest.raises(ValueError, match="input digest mismatch"):
        ops._dispatch("--terminate-v2-and-import", snapshot, "--attestation", str(ops.ATTESTATION))
    assert paths and all(not p.exists() for p in paths.values())
    assert small.calls == small.sent == []


@pytest.mark.parametrize("change", ["head", "attestation", "archive_padding"])
def test_sync_and_transfer_rechecks_one_operation_snapshot(historical, monkeypatch, change):
    h = historical
    original = h.archive
    sync, transfer = ops.sync_only, ops.transfer_only
    snapshots = []

    def sync_then_change(snapshot):
        snapshots.append(snapshot)
        sync(snapshot=snapshot)
        if change == "head":
            h.head = "2" * 40
            raw = d.encode(dict(read(d.CODE / "release.json"), commit=h.head))
            h.archive, h.archive_pin = release_tar(raw), d.digest(raw)
            pin = ops.RELEASE_PIN_FILE
            pin.write_bytes(d.encode(dict(read(pin), commit=h.head, release_sha256=h.archive_pin)))
        elif change == "attestation":
            raw = ops.ATTESTATION.read_bytes().replace(b"\n", b" ", 1)
            ops.ATTESTATION.write_bytes(raw)
            # Even a newly valid pin must not replace the original operation's input.
            monkeypatch.setattr(ops, "EXPECTED_ATTESTATION_SHA256", d.digest(raw))
        else:
            h.archive += bytes(512)  # Same release.json and release digest.

    def transfer_same_snapshot(snapshot):
        assert snapshot is snapshots[0]
        transfer(snapshot=snapshot)

    monkeypatch.setattr(ops, "sync_only", sync_then_change)
    monkeypatch.setattr(ops, "transfer_only", transfer_same_snapshot)
    with pytest.raises(ValueError, match="release pin changed before dispatch"):
        ops.main(["sync-and-transfer"])
    assert h.calls == ["--sync"] and h.sent == [original] and not h.c.voucher.exists()


def test_claim_controllers_use_complete_local_configuration(monkeypatch):
    expected = {"jtl110gpu", "jtl110gpu2", "jtl311linux"}
    assert set(ops.EXPECTED_CLAIM_CONTROLLERS) == expected
    enabled = expected | {"new-controller"}
    manager = SimpleNamespace(enabled_for=enabled.__contains__)
    scheduler = SimpleNamespace(NODES=enabled | {"disabled"}, _ClaimManager=manager)
    monkeypatch.setitem(sys.modules, "scheduler", scheduler)
    prior = sys.path.copy()
    assert ops._expected_claim_controllers() == enabled
    enabled.remove("jtl110gpu2")
    with pytest.raises(ValueError, match="missing configured claims controller"):
        ops._expected_claim_controllers()
    assert sys.path == prior


@pytest.mark.parametrize("controllers", [
    ("jtl311linux",), ("jtl110gpu", "jtl311linux"),
    (*ops.EXPECTED_CLAIM_CONTROLLERS, "unknown"), ("jtl110gpu", "jtl311linux", "unknown"),
])
def test_exact_claims_controller_coverage_required(historical, controllers):
    h = historical
    h.claims = {node: dict(ok=True, claims=[], intents=[]) for node in controllers}
    with pytest.raises(ValueError, match="claims controllers"):
        ops.main(["transfer-only"])
    assert not h.calls and read(h.local / "pretransfer_sidecheck.json")["cleared"] is False


@pytest.mark.parametrize("fault", ["id", "lease_id", "lease_slurm_job_id", "lease_task_key", "signature",
                                   "cwd", "cmd", "claims", "intents", "claim_error", "unattributed",
                                   "node", "old_job", "unexplained_job", "changed_history", "wrong_owner",
                                   "deferred_history"])
def test_fresh_sidecheck_union_scan_and_shared_job_attribution(historical, fault):
    h = historical
    shared_jobs(h)
    task = h.status["tasks"][-1]
    old = h.c.att["tasks"]["t231572"]
    if fault in ("id", "lease_id", "lease_slurm_job_id", "lease_task_key"):
        task[fault] = old[fault]
    elif fault in ("signature", "cwd", "cmd"):
        task[fault] = "KG_op/BMP/or_upgrade_v2/stage1-fit"
    elif fault in ("claims", "intents"):
        h.claims["jtl110gpu"][fault].append(dict(task_id="t231572"))
    elif fault == "claim_error":
        h.claims["jtl110gpu"].update(ok=False, error="connection reset")
    elif fault == "unattributed":
        task["project"] = ""
    elif fault == "node":
        task["node"] = "node006"
    elif fault == "old_job":
        h.squeue += b"19946|node001|RUNNING\n"
    elif fault == "unexplained_job":
        h.squeue += b"29999|node005|RUNNING\n"
    elif fault == "changed_history":
        h.status["tasks"][h.status["tasks"].index(old)] = dict(old, status="running")
    elif fault == "deferred_history":
        h.status["tasks"].append(dict(id="t999999", status="done", terminal_transition_deferred=True,
                                      cmd="KG_op/BMP/or_upgrade_v2/stage1-fit"))
    elif fault == "wrong_owner":
        task["lease_task_key"] = "client:t999999:token"
    original = ops.ATTESTATION.read_bytes()
    with pytest.raises(ValueError):
        ops.main(["transfer-only"])
    assert h.calls == []
    assert read(h.local / "pretransfer_sidecheck.json")["cleared"] is False
    assert ops.ATTESTATION.read_bytes() == original


def test_standalone_clearance_checks_all_locks_and_leases_without_transfer(historical, monkeypatch):
    h = historical
    shared_jobs(h)
    archived = h.status["tasks"].pop(0)["id"]
    original = ops.ATTESTATION.read_bytes()
    parent = fx._tree(h.c.parent)
    locks = {}
    flock, accounting = fcntl.flock, h.accounting

    def observe(f, flags):
        if Path(f.name).name.startswith("start-"):
            assert f.mode == "rb" and flags == (fcntl.LOCK_SH | fcntl.LOCK_NB)
            locks[str(Path(f.name).relative_to(h.c.parent / "ledger"))] = f
        return flock(f, flags)

    def query(cmd, **kwargs):
        assert len(locks) == 8 and all(not f.closed for f in locks.values())
        return accounting(cmd, **kwargs)

    monkeypatch.setattr(fcntl, "flock", observe)
    monkeypatch.setattr(h, "accounting", query)
    h.sacct = completed(SACCT.replace(b"19946|COMPLETED|0:0", b"19946|CANCELLED by 123|0:15"))
    ops.main(["pretransfer-sidecheck"])
    assert not h.calls and h.queries == [archived]
    assert fx._tree(h.c.parent) == parent and ops.ATTESTATION.read_bytes() == original
    summary = h.local / "pretransfer_sidecheck.json"
    evidence = read(summary)
    assert evidence["cleared"] is True and evidence["attestation_sha256"] == d.digest(original)
    assert evidence["start_locks"] == {name: "free" for name in locks}
    assert all(f.closed for f in locks.values())
    assert set(evidence["historical_leases"]) == set(LEASE_IDS)
    for tid, task in h.c.att["tasks"].items():
        lease = evidence["historical_leases"][task["lease_slurm_job_id"]]
        assert (lease["task_id"], lease["node"], lease["alive_pids"]) == (tid, task["node"], task["alive_pids"])
        assert (lease["started_at"], lease["finished_at"]) == (task["started_at"], task["finished_at"])
        assert lease["start_file"] in locks
        assert lease["state"] == ("CANCELLED by 123" if tid == "t231572" else "COMPLETED")
    assert set(evidence["squeue_attribution"]) == {str(job) for job in range(20004, 20008)}
    for entry in evidence["squeue_attribution"].values():
        assert entry["tasks"][0]["project"] == "MetaPrior_FourPillars"
    assert set(evidence["outputs"]) == {"status", "claims", "squeue", "history", "sacct", f"show_{archived}"}
    assert (h.local / "pretransfer_sacct_stdout.txt").read_bytes() == h.sacct.stdout
    for name, meta in evidence["outputs"].items():
        for channel, key in (("stdout", "sha256"), ("stderr", "stderr_sha256")):
            assert d.digest((h.local / f"pretransfer_{name}_{channel}.txt").read_bytes()) == meta[key]
        assert (h.local / f"pretransfer_{name}_returncode.txt").read_bytes() == b"0"

    # A subsequent transfer must always check again and preserve the first archive.
    h.claims_stderr = b"Broken pipe\n"
    with pytest.raises(ValueError, match="claims probe error"):
        ops.main(["transfer-only"])
    assert not h.calls and read(summary) == evidence and ops.ATTESTATION.read_bytes() == original
    retry, = h.local.glob("transfer_*/pretransfer_sidecheck.json")
    assert read(retry)["cleared"] is False


@pytest.mark.parametrize("marker", ["=== jtl110gpu claims ERROR ===", "rc=255", "Broken pipe"])
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_claims_error_even_with_zero_returncode_and_ok_json(historical, marker, stream):
    h = historical
    if stream == "stdout":
        h.claims["jtl110gpu"]["diagnostic"] = marker
    else:
        h.claims_stderr = marker.encode()
    with pytest.raises(ValueError, match="claims probe error"):
        ops.main(["transfer-only"])
    assert not h.calls and read(h.local / "pretransfer_sidecheck.json")["cleared"] is False
    assert marker.encode() in (h.local / f"pretransfer_claims_{stream}.txt").read_bytes()


def test_held_historical_start_8_blocks_transfer(historical):
    h = historical
    with (h.c.fit / "start-8.json").open("rb") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="historical lock unavailable.*start-8"):
            ops.main(["transfer-only"])
    result = read(h.local / "pretransfer_sidecheck.json")
    assert not h.calls and result["cleared"] is False
    assert result["start_locks"]["stage1-fit/start-8.json"] == "held"


@pytest.mark.parametrize("fault", ["missing", "extra", "substituted"])
def test_exact_set_of_eight_historical_start_files_required(historical, fault):
    h = historical
    start = h.c.fit / "start-8.json"
    if fault != "missing":
        (h.c.fit / "start-9.json").write_bytes(start.read_bytes())
    if fault != "extra":
        start.unlink()
    with pytest.raises(ValueError, match="historical starts"):
        ops.main(["pretransfer-sidecheck"])
    assert not h.calls and read(h.local / "pretransfer_sidecheck.json")["cleared"] is False


@pytest.mark.parametrize("state", ["RUNNING", "PENDING", "COMPLETING", "SUSPENDED", "UNKNOWN", "COMPLETED+"])
def test_unconfirmed_historical_lease_blocks_transfer(historical, state):
    h = historical
    h.sacct = completed(SACCT.replace(b"19946|COMPLETED", f"19946|{state}".encode()))
    with pytest.raises(ValueError, match="unconfirmed historical job 19946"):
        ops.main(["transfer-only"])
    assert not h.calls and read(h.local / "pretransfer_sidecheck.json")["cleared"] is False
    assert (h.local / "pretransfer_sacct_stdout.txt").read_bytes() == h.sacct.stdout


@pytest.mark.parametrize("fault", ["missing", "duplicate", "unknown_job", "missing_end", "bad_code", "nonzero"])
def test_sacct_incomplete_ambiguous_or_failed_blocks_clearance(historical, fault):
    h = historical
    h.sacct = {
        "missing": completed(SACCT.split(b"\n", 1)[1]),
        "duplicate": completed(SACCT + SACCT.splitlines(keepends=True)[0]),
        "unknown_job": completed(SACCT.replace(b"19946", b"29946")),
        "missing_end": completed(SACCT.replace(b"2026-12-13T19:46:07", b"Unknown")),
        "bad_code": completed(SACCT.replace(b"|0:0|", b"|?|")),
        "nonzero": completed(SACCT, 1, b"accounting unavailable\xff\n"),
    }[fault]
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        ops.main(["pretransfer-sidecheck"])
    assert not h.calls and read(h.local / "pretransfer_sidecheck.json")["cleared"] is False
    assert (h.local / "pretransfer_sacct_stderr.txt").read_bytes() == h.sacct.stderr
    assert (h.local / "pretransfer_sacct_returncode.txt").read_text() == str(h.sacct.returncode)


@pytest.mark.parametrize("key,value", [
    ("started_at", 0), ("started_at", True), ("started_at", float("nan")),
    ("finished_at", None), ("finished_at", float("inf")), ("finished_at", 1),
])
def test_historical_lease_requires_finite_ordered_clocks(historical, key, value):
    historical.c.att["tasks"]["t231572"][key] = value
    with pytest.raises(ValueError, match="invalid historical clocks"):
        ops._historical_leases(historical.c.att)


@pytest.mark.parametrize("fault", ["ancient", "pre_start", "pre_finish", "future", "offset", "fraction", "short"])
def test_sacct_end_bound_to_lease_clocks(historical, fault):
    h = historical
    task = h.c.att["tasks"]["t231572"]

    def stamp(epoch):
        return datetime.fromtimestamp(epoch, timezone(timedelta(hours=8))).strftime("%Y-%m-%dT%H:%M:%S")

    end = {"ancient": "2001-01-01T00:00:00", "pre_start": stamp(task["started_at"] - 1),
           "pre_finish": stamp(task["finished_at"] - 2), "future": stamp(ops.time.time() + 86400),
           "offset": "2026-12-13T19:46:07+08:00", "fraction": "2026-12-13T19:46:07.5",
           "short": "2026-12-13T19:46"}[fault]
    h.sacct = completed(SACCT.replace(b"2026-12-13T19:46:07", end.encode()))
    with pytest.raises(ValueError, match="sacct"):
        ops.main(["transfer-only"])
    assert not h.calls and read(h.local / "pretransfer_sidecheck.json")["cleared"] is False


def test_sacct_end_precision_and_start_boundary(historical, monkeypatch):
    leases = ops._historical_leases(historical.c.att)
    locks = {lease["start_file"]: "free" for lease in leases.values()}
    end = datetime(2026, 12, 13, 19, 46, 7, tzinfo=timezone(timedelta(hours=8))).timestamp()
    monkeypatch.setattr(ops.time, "time", lambda: end - 300)
    leases["19946"].update(started_at=end + .5, finished_at=end + 1.75)
    ops._check_history(leases, locks, SACCT)
    leases["19946"]["started_at"] = end + 1
    with pytest.raises(ValueError, match="impossible sacct end"):
        ops._check_history(leases, locks, SACCT)


@pytest.mark.parametrize("rc,data,err,ok", [(0, '{"claims":[]}', "", True), (0, "{}", "", False),
                                            (1, "", "read failed", False), (0, '{"claims":[]}', "Broken pipe", False)])
def test_real_claims_adapter_only_reads_under_shared_lock(monkeypatch, rc, data, err, ok):
    from dataclasses import make_dataclass
    deps = make_dataclass("Deps", ["claims_remote_op"])(None)
    manager = SimpleNamespace(deps=lambda: deps)
    manager.configure = lambda new: setattr(manager, "current", new)
    calls = []

    def run_on(node, command, **kwargs):
        calls.append((node, command))
        return rc, data, err

    def main(args):
        assert args == ["claims", "--json"]
        query = manager.current.claims_remote_op
        with pytest.raises(ValueError):
            query("node", "gc", {})
        if ok:
            assert query("node", "list", {}) == dict(ok=True, claims=[], intents=[])
        else:
            with pytest.raises((ValueError, RuntimeError)):
                query("node", "list", {})

    monkeypatch.setitem(sys.modules, "scheduler", SimpleNamespace(_ClaimManager=manager, run_on=run_on, main=main))
    monkeypatch.setitem(sys.modules, "scheduler_claim.manager", SimpleNamespace(
        CLAIMS_FILE_REMOTE="/claims.json", CLAIMS_LOCK_REMOTE="/claims.lock"))
    cmd = ops._claims_command()
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["-c", *cmd[4:]])
    exec(compile(cmd[3], "<claims query>", "exec"), {})
    assert calls == [("node", "exec 9</claims.lock && flock -s -w 20 9 && cat -- /claims.json")]


@pytest.mark.parametrize("key,value", [
    ("child_release_sha256", BAD), ("child_code_hash", BAD), ("carried_spent_sec", 38740),
    ("carried_spent_sec", 38739.), ("released_unconsumed_reservation_sec", 62060),
    ("remaining_budget_sec", 62062), ("termination_voucher_sha256", "g" * 64),
    ("import_manifest_sha256", "f" * 63), ("termination_voucher_sha256", BAD),
])
def test_wrong_transfer_receipt_rejected_before_success(historical, key, value, monkeypatch):
    h = historical
    receipt = dict(child_release_sha256=h.c.pin, child_code_hash=ops.EXPECTED_CODE_HASH,
                   termination_voucher_sha256="a" * 64, import_manifest_sha256="b" * 64, **ops.AMOUNTS)
    receipt[key] = value
    h.c.voucher.write_bytes(b"{}")

    def reply(action, *args):
        assert action == "--terminate-v2-and-import"
        return completed(d.encode(receipt) + b"\n")

    monkeypatch.setattr(ops, "_dispatch", reply)
    with pytest.raises(ValueError, match="wrong child|invalid .*sha256|voucher digest"):
        ops.main(["transfer-only"])
    assert (h.local / "v2_tree_after.json").exists()
    assert not (h.local / "terminate_and_import_receipt.json").exists()


@pytest.mark.parametrize("fault", ["tree", "missing_voucher", "changed_manifest", "manifest_pin", "wrong_code"])
def test_real_transfer_requires_unchanged_parent_and_matching_files(cluster, fault):
    h = cluster

    def edit(receipt):
        manifest = h.c.dst / "v2_import_manifest.json"
        if fault == "tree":
            (h.c.parent / "new").write_bytes(b"mutation")
        if fault == "missing_voucher":
            h.c.voucher.unlink()
        if fault == "changed_manifest":
            manifest.write_bytes(manifest.read_bytes() + b" ")
        if fault == "manifest_pin":
            receipt["import_manifest_sha256"] = d.digest(manifest.read_bytes())
        if fault == "wrong_code":
            receipt["child_code_hash"] = BAD

    h.transfer_edit = edit
    with pytest.raises((ValueError, FileNotFoundError)):
        ops.main(["transfer-only"])
    before, after = (h.local / "v2_tree_before.json").read_bytes(), (h.local / "v2_tree_after.json").read_bytes()
    assert (before != after) == (fault == "tree")
    assert not (h.local / "terminate_and_import_receipt.json").exists()
    with pytest.raises(ValueError):
        h.stage(d.RECOVERY_STAGE)
    assert h.calls == ["--terminate-v2-and-import"]


def test_manifest_sorted_no_atime_no_link_traversal(tmp_path):
    root = tmp_path / "parent"
    root.mkdir()
    (root / "z").mkdir()
    (root / "z" / "file").write_bytes(b"abc")
    (root / "a").symlink_to("../parent")
    (root / "broken").symlink_to("missing")
    original = ops._tree_manifest(root)
    assert [r["relpath"] for r in original] == [".", "a", "broken", "z", "z/file"]
    assert original[1]["type"] == "symlink" and original[1]["target"] == "../parent"
    assert original[-1] == dict(relpath="z/file", size=3, type="file", sha256=d.digest(b"abc"))
    assert all("atime" not in row for row in original)
    os.utime(root / "z" / "file", (1, 1))
    assert ops._tree_manifest(root) == original
    (root / "z" / "file").write_bytes(b"xyz")
    assert ops._tree_manifest(root) != original



def test_wrapper_contains_no_assert_and_pins_are_literal():
    code = Path(ops.__file__).read_text()
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(ast.parse(code)))
    assert ops.REMOTE_PYTHON == "/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python"
    assert "python3" not in code
    assert ops.BASE_APPROVED_COMMIT == "4759d98629c5926e5cf153abc66e2a471701b4a9"
    assert ops.EXPECTED_RELEASE_FILE_COUNT == 58
    assert ops.EXPECTED_RELEASE_FILES_SHA256 == "1f078b94654dc24df560b5eb1adfa199dd7e56c8ae0fac3e99302906f4bdd2de"
    assert suite._code_hash() == ops.EXPECTED_CODE_HASH == "2e020f1d8de230eda51cf1ff8fa47a9d14b02a70dd454ac24a780eaa44bca479"
    assert ops.EXPECTED_ATTESTATION_BYTES == 83240
    assert ops.EXPECTED_ATTESTATION_SHA256 == "c53b13eb32d0577d03e835b33cd2285e8f46eebba41b131a7d8d6635c3cd7ed6"


def test_atomic_idempotent_flush_link_and_preserve_evidence(tmp_path, monkeypatch):
    path = tmp_path / "receipt.json"
    synced = []

    def sync(fd):
        synced.append(os.fstat(fd).st_ino)
        FSYNC(fd)

    monkeypatch.setattr(os, "fsync", sync)
    ops._save_atomic_once(path, b"data")
    inode = path.stat().st_ino
    ops._save_atomic_once(path, b"data")
    assert synced == [inode, tmp_path.stat().st_ino]
    with pytest.raises(ValueError):
        ops._save_atomic_once(path, b"other")
    assert path.read_bytes() == b"data" and path.stat().st_ino == inode
    assert not list(tmp_path.glob("*.partial"))
    linked = tmp_path / "linked"
    linked.symlink_to(path)
    with pytest.raises(ValueError):
        ops._save_atomic_once(linked, b"data")


@pytest.mark.parametrize("argv", [
    ["sync-only"], ["pretransfer-sidecheck"], ["transfer-only"], ["sync-and-transfer"], ["archive-stage2-seal"],
    ["run-stage", "--stage", CAL],
])
def test_nonblocking_exclusive_ops_lock(small, argv):
    with ops._ops_lock():
        with pytest.raises(BlockingIOError):
            ops.main(argv)
        verified = printed(ops.main, ["verify-sync"])  # read-only, no lock required
        assert verified == small.c.pin.encode() + b"\n"
        assert ops.verify_sync() == small.c.pin
    assert small.calls == []


@pytest.mark.parametrize("fault", ["empty", "admission", "aborted", "intent", "cache", "partial", "transport"])
def test_remote_ambiguity_or_prior_intent_never_submits(small, fault, monkeypatch):
    h = small
    directory = h.c.ledger / CAL
    if fault in ("empty", "admission", "aborted"):
        directory.mkdir()
        if fault != "empty":
            d.save(directory / "admission.json", {})
        if fault == "aborted":
            d.save(directory / "aborted-submit.json", {})
            d.save(directory / "release.ok", {})
    elif fault in ("intent", "cache", "partial"):
        name = {"intent": "submit.intent.json", "cache": "submit.json", "partial": "submit.intent.json.x.partial"}
        h.file(name[fault]).write_bytes(b"{}")
    else:
        def lost_connection(command):
            raise subprocess.CalledProcessError(255, "offline")
        monkeypatch.setattr(ops, "_remote", lost_connection)
    h.blocked()


def test_submit_failure_retains_intent_stdout_stderr_and_never_repeats(small):
    h = small
    h.submit_rc = 17
    with pytest.raises(subprocess.CalledProcessError):
        h.stage()
    assert h.file("submit_stdout.txt").read_bytes() == b"partial output"
    assert h.file("submit_stderr.txt").read_bytes() == b"interrupted"
    assert h.file("submit.intent.json").is_file() and not h.file("submit.json").exists()
    with pytest.raises(ValueError, match="intent"):
        h.stage()
    assert h.calls == ["--submit"]


def test_new_bad_stdout_rejected_before_finish(ready):
    h = ready
    h.submit_stdout = lambda raw: d.encode(dict(json.loads(raw), task_ids=["t2", "t1"])) + b"\n"
    for _ in range(2):
        with pytest.raises(ValueError, match="release.ok"):
            h.stage()
    assert read(h.file("submit_stdout.txt"))["task_ids"] == ["t2", "t1"]
    assert not h.file("submit.json").exists()
    assert h.calls == ["--submit"] and h.posts == []


def test_recheck_mirror_after_poll_and_before_finish(batch, monkeypatch):
    h = batch
    poll = ops._poll

    def change(*args):
        result = poll(*args)
        Path(h.shows["t1"]["wait_for_files"][0]).write_bytes(b"changed")
        return result

    monkeypatch.setattr(ops, "_poll", change)
    h.blocked()
    assert h.queries == ["t1", "t2"]


def test_finish_rejects_a_different_valid_release_after_poll(batch, monkeypatch):
    h = batch
    poll = ops._poll

    def change(*args):
        result = poll(*args)
        # A different descendant can have the same approved file tree.
        h.head = "2" * 40
        raw = d.encode(dict(read(d.CODE / "release.json"), commit=h.head))
        h.archive, h.archive_pin = release_tar(raw), d.digest(raw)
        path = ops.RELEASE_PIN_FILE
        path.write_bytes(d.encode(dict(read(path), commit=h.head, release_sha256=h.archive_pin)))
        return result

    monkeypatch.setattr(ops, "_poll", change)
    with pytest.raises(ValueError, match="release pin changed before dispatch"):
        h.stage()
    assert h.calls == h.posts == []
    assert not (h.c.ledger / CAL / "observed-wall.json").exists()


def test_missing_cache_after_interrupted_local_publication(released):
    h = released
    h.file("submit.intent.json").write_bytes(b"{}")
    partial = h.file("submit.json.interrupted.partial")
    partial.write_bytes(b"unterminated")
    h.stage()
    assert h.calls == ["--finish"] and partial.read_bytes() == b"unterminated"
    assert h.file("submit.json").read_bytes() == (h.c.ledger / CAL / "release.ok").read_bytes()


def test_remote_settlement_corruption_does_not_trigger_finish_or_resubmit(released):
    h = released
    h.stage()
    h.calls.clear()
    path = h.c.dst / f"{CAL}.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        h.stage()
    assert h.calls == [] and len(h.posts) == 1


@pytest.mark.parametrize("entry", ["run-stage", "archive-stage2-seal"])
def test_existing_settlement_requires_complete_physical_replay(ready, entry):
    h = ready
    stage = CAL if entry == "run-stage" else SEAL
    if stage == SEAL:
        h.stage(CAL)
    h.release(stage)
    walls = WALLS if stage == CAL else {"0": 21.25}
    obs = {a: dict(observed_wall_sec=wall, exit_code=0, final=True) for a, wall in walls.items()}
    printed(d.finish, SimpleNamespace(stage=stage, release=h.c.pin, observed_wall_sec=obs))
    root = h.c.ledger / stage
    h.calls.clear()
    h.queries.clear()
    argv = [entry, "--stage", stage] if stage == CAL else [entry]

    def rejected(match=None):
        with pytest.raises(ValueError, match=match):
            ops.main(argv)
        assert not h.calls and not h.queries
        assert not h.file("settlement.json", stage).exists()
        assert not (h.local / "stage2_seal_telemetry").exists()

    # The four file digests and signed logical seal are genuine throughout.
    shards = {p: p.read_bytes() for p in root.iterdir() if p.name.startswith(("start-", "done-", "settled-"))}
    for path in shards:
        path.unlink()
    assert {p.name for p in root.iterdir()} == {"admission.json", "release.ok", "settlement.json",
                                               "observed-wall.json"}
    rejected("settled ledger files")
    for path, raw in shards.items():
        path.write_bytes(raw)
    for name in ("shard.overrun", "0.overrun", "failed-start-0.json", "contradiction.failure",
                 "aborted-submit.json", "publishing-0.partial", "extra", "claim-0"):
        extra = root / name
        extra.write_bytes(b"{}")
        rejected()
        extra.unlink()
    for path in shards:
        row = read(path)
        for key, bad in (("task_id", "t999"), ("release_ok_sha256", BAD), ("workers", float(row["workers"]))):
            with fx._replace(path, d.encode(dict(row, **{key: bad}))):
                rejected()
    settled = root / "settled-0.json"
    with fx._replace(settled, d.encode(dict(read(settled), wall_sec=21.))):
        rejected("invalid shard settlement")

    # Rebind the wall digest, leaving logical and physical spend in agreement.
    # Only replay of the scheduler high-water charge exposes this discrepancy.
    observed, record = root / "observed-wall.json", root / "settlement.json"
    rows = read(observed)
    rows["0"]["observed_wall_sec"] += 1
    changed = d.encode(rows)
    rebound = d.encode(dict(read(record), observed_wall_sha256=d.digest(changed)))
    with fx._replace(observed, changed), fx._replace(record, rebound):
        rejected("settled shard spend mismatch")

    # Only empty in-range claim directories created by the shard are legitimate.
    claim = root / "claim-0"
    claim.mkdir()
    (claim / "stray").touch()
    rejected("settled ledger files")
    (claim / "stray").unlink()
    outside = root / "claim-99999"
    outside.mkdir()
    rejected("settled ledger files")
    outside.rmdir()
    ops.main(argv)
    assert not h.calls and not h.queries


def test_physical_wall_can_dominate_scheduler_observation(released):
    h = released
    h.shows["t1"].update(finished_at=101., backend_finished_at=101.)
    h.stage()
    assert read(h.file("settlement.json"))["spent_sec"] == 38841 + 2 * 20 + 3 * 42


def test_finish_transport_failure_before_settlement_preserves_both_attempts(released, monkeypatch):
    h = released
    monkeypatch.setattr(ops.time, "time_ns", lambda: 123456789)
    h.finish_error = completed(b"", 255, b"ssh reset")
    with pytest.raises(subprocess.CalledProcessError) as error:
        h.stage()
    assert error.value.returncode == 255
    remote = h.c.ledger / CAL / "settlement.json"
    assert not remote.exists() and not h.file("settlement.json").exists()
    attempts = h.file("finish_attempts")
    first, = attempts.glob("attempt_*")

    def capture(directory):
        return {p.name: p.read_bytes() for p in directory.iterdir()}

    failure = {"finish_stdout.txt": b"", "finish_stderr.txt": b"ssh reset", "finish_returncode.txt": b"255"}
    assert capture(first) == failure
    h.finish_error = None
    h.stage()
    second, = set(attempts.glob("attempt_*")) - {first}
    assert capture(first) == failure
    assert capture(second) == {"finish_stdout.txt": remote.read_bytes() + b"\n",
                               "finish_stderr.txt": b"", "finish_returncode.txt": b"0"}
    assert h.file("settlement.json").read_bytes() == remote.read_bytes()
    assert h.calls == ["--finish", "--finish"] and h.posts[0] == h.posts[1]


@pytest.mark.parametrize("bad", ["stdout", "rc"])
def test_unverified_finish_never_claims_local_success(released, bad):
    h = released
    h.finish_edit = lambda result: completed(b"{}\n", 2 if bad == "rc" else 0, b"uncertain")
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        h.stage()
    attempt, = h.file("finish_attempts").glob("attempt_*")
    assert (attempt / "finish_stderr.txt").read_bytes() == b"uncertain"
    assert not h.file("settlement.json").exists()
    h.stage()  # remote already settled, so no new finish
    assert h.calls == ["--finish"] and h.file("settlement.json").exists()


@pytest.mark.parametrize("forecast,targets", [(200.125, 48), (1200.125, 32), (1800.125, 0)])
def test_real_stage2_seal_automatic_and_standalone_telemetry(ready, forecast, targets):
    h = ready
    h.forecast = forecast
    h.stage()
    h.stage(SEAL)
    directory = h.c.ledger / SEAL
    archive = h.local / "stage2_seal_telemetry"
    seal_path = h.c.dst / f"{SEAL}.json"
    seal = read(seal_path)
    assert seal["n_target"] == targets
    assert read(directory / "settlement.json")["seal"] == d.digest(seal_path.read_bytes())
    for path in [seal_path, *(directory / name for name in ("admission.json", "observed-wall.json", "settlement.json"))]:
        assert path.read_bytes() == (archive / path.name).read_bytes()
    groups = read(archive / "five_groups_summary.json")
    assert len(groups) == 5
    assert groups["group1_budget"] == dict(spent_sec=39033, remaining_budget_sec=100800 - 39033)
    times = groups["group2_round_time"]
    assert times["round_sec"] == seal["round_sec"] and times["round_sec"] != round(times["round_sec"])
    assert times["round_sec_by_graph"] == seal["round_sec_by_graph"]
    assert set(times["round_sec_by_graph"]) == set(suite.GRAPHS)
    assert groups["group3_projections"] == dict(projected_sec=seal["projected_sec"],
                                                gate_thresholds=seal["gate_thresholds"])
    assert set(seal["projected_sec"]) == {"48", "32"}
    assert groups["group4_gate_decision"] == dict(n_target=targets, max_workers=seal["max_workers"],
                                                  max_pool_workers=16)
    assert groups["group5_full_cap_budget"] == dict(
        target_budget_at_full_caps=seal["target_budget_at_full_caps"],
        stage2_seal_admission_reconciliation=read(directory / "admission.json")["reconciliation"])
    for budget in seal["target_budget_at_full_caps"].values():
        assert set(budget) >= {"cap_sec", "net_sec", "downstream_reserve_sec"}
    h.calls.clear()
    ops.main(["archive-stage2-seal"])
    h.stage(SEAL)
    assert h.calls == []
    halt = archive / "target_gate_zero_halt.json"
    if not targets:
        assert read(halt)["n_target"] == 0
        with pytest.raises(ValueError, match="target gate closed"):
            d._stage_inputs(HIGHS, h.c.pin)
        for name in [HIGHS, SCIP, AGG]:
            with pytest.raises(ops.Halt, match="target_gate_zero"):
                h.stage(name)
            assert not h.file("submit.intent.json", name).exists()
        assert h.calls == []
    else:
        assert not halt.exists()
        assert d._stage_inputs(HIGHS, h.c.pin)["n_target"] == targets
        assert set(seal["target_budget_at_full_caps"]) == {HIGHS, SCIP, AGG}
    # Each corruption is isolated. No cached telemetry may excuse a bad reread.
    record_path = directory / "settlement.json"
    for key, value in (("seal", BAD), ("n_target", True), ("spent_sec", 39034), ("observed_wall_sha256", BAD)):
        forged = dict(read(record_path), **{key: value})
        with fx._replace(record_path, d.encode(forged)), pytest.raises(ValueError):
            ops.main(["archive-stage2-seal"])
    with fx._replace(seal_path, seal_path.read_bytes() + b" "), pytest.raises(ValueError, match="digest"):
        ops.main(["archive-stage2-seal"])



def test_terminal_changes_during_batch_block_final_attestation(batch):
    h = batch
    h.poll_once["t1"] = h.shows["t1"].copy()
    h.shows["t1"]["finished_at"] += 5.5
    h.blocked()
    assert read(h.file("halted_reason.json"))["reason"] == "clock_divergence"
    assert read(h.file("shows") / "t1.json")["finished_at"] == 121.25
    assert len(list(h.file("shows").glob("t1.*.json"))) == 1


def test_read_only_transport_checks_path_and_uses_dispatch(monkeypatch):
    path = d.LEDGER / CAL / "admission.json"
    seen = []
    monkeypatch.setattr(ops, "_run", lambda cmd: seen.append(cmd) or completed(b"exact bytes"))
    assert ops._remote_read(path) == b"exact bytes"
    assert seen == [d.transport(f"test -f {path} && test ! -L {path} && cat -- {path}")]


def test_physical_sioux_settlement_verifies_logical_stage1_fit(frozen, monkeypatch):
    req = fx._admit_recovery(frozen, monkeypatch)
    printed(d.finish, req)
    h = Cluster(frozen, monkeypatch)
    h.mirror = False  # The pre-existing recovery release was written to the mounted ledger.
    h.stage(d.RECOVERY_STAGE)
    record = read(h.file("settlement.json", d.RECOVERY_STAGE))
    assert record["spent_sec"] == 38841 and record["logical_stage"] == "stage1-fit"
    assert record["seal"] == d.digest((frozen.dst / "stage1-fit.json").read_bytes())
    assert not h.calls and not h.queries


@pytest.mark.parametrize("cmd", [
    "python3 -B workflow/03_diagnosis/cluster_or_upgrade_v2_1/v21_stage_ops.py pretransfer-sidecheck",
    f"python3 -B {Path(ops.__file__).resolve()} pretransfer-sidecheck",
    "python3 -BO -m pytest -p no:cacheprovider Bidirectional_Meta_Pruner/ops/test_v21_stage_ops.py",
])
def test_pretransfer_pattern_allows_local_ops_dir_blocks_v2_and_v21_cluster(historical, cmd):
    h = historical
    # Local wrapper and pytest commands must not trigger the cluster-work check.
    h.status["tasks"].append(dict(
        id="t998001", status="running", project="paper2-or-flagship-upgrade", node="local",
        signature="paper2-or-flagship-upgrade/auto-adopted/p12345",
        cwd="/home/erzhu419/.local/state/kg-op/paper2-or-flagship-upgrade",
        cmd=cmd,
    ))
    ops.main(["pretransfer-sidecheck"])
    assert read(h.local / "pretransfer_sidecheck.json")["cleared"] is True
    # Actual v2 or premature remote v2.1 cluster tasks must still be blocked.
    for bad_sig, bad_cmd in (
        ("KG_op/BMP/or_upgrade_v2/stage1-fit/0-3", "run /home/x/or_upgrade_v2/code"),
        ("KG_op/BMP/or_upgrade_v2_1/stage1-fit-sioux/0-1", "run /home/x/BMP_paper2_cluster/or_upgrade_v2_1/code"),
    ):
        h.status["tasks"][-1] = dict(
            id="t998002", status="running", project="KG_op", node="node001",
            signature=bad_sig, cwd="/tmp", cmd=bad_cmd,
        )
        with pytest.raises(ValueError, match="old or conflicting work detected"):
            ops.main(["pretransfer-sidecheck"])
