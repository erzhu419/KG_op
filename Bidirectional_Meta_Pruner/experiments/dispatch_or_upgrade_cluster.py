"""Offline plan or explicit, one-stage-at-a-time scheduleurm dispatch.

Use --dry-run locally. Even the scheduler's own dry run probes live nodes.
A formal release uses --sync once and then --submit --stage NAME followed
by --finish --stage NAME after each batch. A failed/partial batch is sticky.
Only compact coordination records cross the transport on return.
"""
from __future__ import annotations

import time

PROCESS_BEGAN = time.monotonic()

import argparse
from contextlib import ExitStack, contextmanager
import ctypes
import fcntl
from fractions import Fraction
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.or_upgrade_design import (
    BUDGET_SEC, SHUTDOWN_MARGIN_SEC, STAGES, WORKER_CAP_LADDER,
    downstream_reserve_sec, stage_counts, target_workers, worker_cap_sec,
)

SKILL = Path("/home/erzhu419/mine_code/scheduleurm/skill")
WORK = Path("/home/zhengliang01/scheduleurm_work")
REMOTE = WORK / "BMP_paper2_cluster/or_upgrade_v2"
CODE, OUT, LEDGER = REMOTE / "code", REMOTE / "out", REMOTE / "ledger"
SCRIPT = "experiments/dispatch_or_upgrade_cluster.py"
RELEASE = ["src", "data/public_or_raw", "experiments/sioux_topology.json",
           SCRIPT, "experiments/run_or_upgrade_suite.py", "experiments/or_upgrade_design.py",
           "experiments/OR_UPGRADE_PREREGISTRATION.md"]
NODES = tuple(f"node00{i}" for i in range(1, 7))
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
PARENT_EXIT_SLACK_SEC = 1


def check_budget_invariant(c_final, c_pending_upper, c_new_upper):
    """All terms are conservative allocated core-seconds, including idle cores."""
    terms = (c_final, c_pending_upper, c_new_upper)
    if any(type(v) not in (int, float) or not 0 <= v <= BUDGET_SEC for v in terms):
        raise ValueError("invalid or over-budget accounting")
    total = sum(math.ceil(v) for v in terms)
    if total > BUDGET_SEC:
        raise ValueError("over-budget reservations")
    return total


def reservation_upper(allocations):
    return sum(workers * cap for _, _, workers, cap in allocations)


def scheduler_slots(stage, n_target, max_workers):
    """Limit actual scheduler reservations, including when fewer slots than nodes exist."""
    if stage in STAGES[4:]:
        downstream_reserve_sec(stage, n_target, max_workers)  # validate the complete seal
        return max_workers[stage]
    return stage_counts(n_target)[stage]


def scheduler_geometry(total, slots, geometry):
    """Expand consecutive scheduler slots to disjoint registered item ranges."""
    if not 1 <= slots <= total:
        raise ValueError("invalid slot count")
    return [[a * total // slots, b * total // slots, w] for a, b, w in
            _partition(slots, geometry)]


def environment(stage):
    name = "p3-scip-py310" if stage == "stage4-target-scip" else "bmp-py310-20261129"
    envs = WORK / "conda_envs"
    return ["env", "CUDA_VISIBLE_DEVICES=", "PYTHONNOUSERSITE=1",
            "PYTHONPATH=.:src:experiments", "PYTHONDONTWRITEBYTECODE=1",
            *(f"{key}=1" for key in THREADS),
            f"LD_LIBRARY_PATH={envs}/{name}/lib:{envs}/scomp-py310/lib",
            f"{envs}/{name}/bin/python", "-B", SCRIPT]


def cpu_plan_command(total):
    return [sys.executable, "-B", str(SKILL / "scheduler.py"), "cpu-plan",
            "--items", str(total), "--nodes", ",".join(NODES), "--json"]


def batch_command(stage, n_target, release, admission, allocations=None, *, slots=None):
    # submit-cpu-batch sets vram=0 internally. Its CLI has no --vram option.
    total = stage_counts(n_target)[stage]
    slots = total if slots is None else slots
    # Match the full admitted triple before Python or any ledger I/O. A
    # scheduler replan must never reuse a longer cap for a different shard.
    cases = " ".join(f"{a}:{b}:{w}) cap={cap} ;;" for a, b, w, cap in allocations or ())
    supervisor = (
        "test -x /usr/bin/timeout || exit 127; "
        f"start=$(($1 * {total} / {slots})); end=$(($2 * {total} / {slots})); "
        f'case "$start:$end:$3" in {cases} *) exit 125 ;; esac; '
        'workers=$3; shift 3; exec /usr/bin/timeout --kill-after=1 -s KILL "$cap" '
        # Keep exit slack even if SIGSTOP prevents the parent's own alarm.
        # --foreground keeps this early cutoff in the outer supervisor's group.
        f'/usr/bin/timeout --foreground -s KILL "$((cap - {PARENT_EXIT_SLACK_SEC}))" "$@" '
        '--start "$start" --end "$end" --workers "$workers"')
    command = [
        "/bin/sh", "-c", supervisor, "shard", "{start}", "{end}", "{workers}", *environment(stage),
        "--shard", "--stage", stage, "--release", release, "--admission", admission,
        "--allocation-plan", encode(allocations).decode() if allocations else "ALLOCATION_PLAN_JSON"]
    return [sys.executable, "-B", str(SKILL / "scheduler.py"), "submit-cpu-batch",
            "--items", str(slots), "--cmd-template", shlex.join(command),
            "--cwd", str(CODE), "--nodes", ",".join(NODES),
            "--signature", f"KG_op/BMP/or_upgrade_v2/{stage}/{{start}}-{{end}}",
            "--description", f"Paper 2 OR v2 {stage} {{start}}-{{end}}",
            "--project", "KG_op", "--ram-mb", "65536", "--no-auto-requeue",
            "--allow-cpu-training", "--cpu-training-justification",
            "Frozen single-thread CPU-only MIP experiment and small LSTM fit",
            "--skip-launch-staging", "--env-spec", "none", "--json"]


def transport(command, bulk=False):
    return [sys.executable, "-B", str(SKILL / "transport_exec.py"),
            *(["--bulk"] if bulk else []), "--", "ssh", "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=30", "-J", "jtl110gpu",
            "zhengliang01@202.197.46.16", command]


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False).encode()


def digest(data):
    return sha256(data).hexdigest()


def _write_partial(path, data):
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return tmp


def save(path, obj):
    # Exclusive NFS publication. Leave partial records after a crash.
    tmp = _write_partial(path, encode(obj))
    os.link(tmp, path)
    tmp.unlink()


def release_archive():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)
    if git("status", "--porcelain", "--", *RELEASE):
        raise ValueError("commit the complete release before deployment")
    commit = git("rev-parse", "HEAD").decode().strip()
    buf = io.BytesIO(git("archive", commit, "--", *RELEASE))
    with tarfile.open(fileobj=buf, mode="r") as archive:
        files = {f.name: digest(archive.extractfile(f).read())
                 for f in archive.getmembers() if f.isfile()}
    buf.seek(0)
    with tarfile.open(fileobj=buf, mode="a") as archive:
        data = encode(dict(commit=commit, files=files))
        member = tarfile.TarInfo("release.json")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    return buf.getvalue(), digest(data)


def verify_release(pin):
    if Path.cwd().resolve() != CODE or ROOT != CODE:
        raise ValueError("wrong deployment root")
    raw = (CODE / "release.json").read_bytes()
    if digest(raw) != pin:
        raise ValueError("release changed")
    current = {str(p.relative_to(CODE)): digest(p.read_bytes())
               for p in CODE.rglob("*") if p.is_file() and p != CODE / "release.json"}
    if current != json.loads(raw)["files"]:
        raise ValueError("deployed files differ from the archive")


def remote_command(action, pin, stage=None, *options):
    args = environment("control") + [action, "--release", pin]
    if stage:
        args.extend(["--stage", stage])
    return f"cd {CODE} && " + shlex.join([*args, *options])


def sync_command(pin):
    return transport(f"mkdir {REMOTE} && mkdir {CODE} {OUT} {LEDGER} && "
                     f"tar -xf - -C {CODE} && " + remote_command("--verify", pin), True)


@contextmanager
def _ledger_lock(exclusive: bool, blocking: bool = True):
    """Keep the entire predecessor chain stable until the transaction closes."""
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    if not blocking:
        mode |= fcntl.LOCK_NB
    with (LEDGER / ".ledger.lock").open("a+b") as lock:
        fcntl.flock(lock, mode)
        yield


def _ledger_entries(root):
    names = {p.name for p in root.iterdir()}
    if "contradiction.failure" in names:
        raise ValueError("unconfirmed scheduler observations: contradiction after final")
    if any(f.endswith((".overrun", ".settled", ".failed", ".failure"))
           or f.startswith("failed-") for f in names):
        raise ValueError("failed or obsolete shard record")
    if any(f.endswith(".partial") for f in names):
        return None
    return names


def _stage_inputs(stage, pin):
    with _ledger_lock(exclusive=False):
        return _stage_inputs_locked(stage, pin)


def _stage_inputs_locked(stage, pin):
    """Check each predecessor against its recorded bytes before opening a new stage."""
    spent, targets, prior, max_workers = 0, 48, None, None
    for name in stage_counts():
        if name == stage:
            break
        root = LEDGER / name
        raw = (root / "settlement.json").read_bytes()
        record = json.loads(raw)
        observed_bytes = (root / "observed-wall.json").read_bytes()
        if (_ledger_entries(root) is None
                or record.get("observed_wall_sha256") != digest(observed_bytes)):
            raise ValueError(f"unconfirmed scheduler observations at {name}")
        reports = _parse_observations(observed_bytes)
        if not reports or any(not isinstance(r, dict) or r.get("final") is not True
                              or r.get("exit_code") != 0 for r in reports.values()):
            raise ValueError(f"unconfirmed scheduler observations at {name}")
        sealed = (OUT / f"{name}.json").read_bytes()
        manifest = json.loads(sealed)
        if (record["release"] != pin or record["prior"] != prior
                or record["seal"] != digest(sealed) or record["stage"] != name
                or manifest["stage"] != name or manifest["micro"]
                or (name != "stage2-seal" and record["n_target"] != targets)
                or manifest["n_target"] != record["n_target"]
                or manifest["spent_sec"] != record["spent_sec"]
                or not spent < record["spent_sec"] <= BUDGET_SEC):
            raise ValueError(f"broken stage chain at {name}")
        prior = digest(raw)
        spent, targets = record["spent_sec"], record["n_target"]
        if name == "stage2-seal":
            if not targets:
                raise ValueError("target gate closed")
            max_workers = manifest.get("max_workers")
            downstream_reserve_sec(STAGES[4], targets, max_workers)
    total = stage_counts(targets)[stage]
    return dict(stage=stage, release=pin, prior=prior, spent_sec=spent,
                n_target=targets, total=total, max_workers=max_workers)


def _partition(total, geometry):
    if not isinstance(geometry, (list, tuple)) or any(
            not isinstance(part, (list, tuple)) or len(part) != 3
            or any(type(x) is not int for x in part) for part in geometry):
        raise ValueError("expected a list of integer (start, end, workers) triples")
    parts = sorted(geometry, key=lambda part: part[0])
    cursor = 0
    for start, end, workers in parts:
        if start != cursor or not start < end <= total or not 1 <= workers <= end - start:
            raise ValueError("shards must partition the stage without gaps or overlap")
        cursor = end
    if cursor != total:
        raise ValueError("incomplete shard coverage")
    return parts


def allocation_plan(spent_sec, total, geometry, *, stage=None, n_target=48, max_workers=None):
    """Freeze every cap together. No later sibling refund changes an admitted deadline."""
    parts = _partition(total, geometry)
    reserve = downstream_reserve_sec(stage, n_target, max_workers)
    pool = None
    if stage in STAGES[4:]:
        pool = sum(w for _, _, w in parts)
        if pool > max_workers[stage] or total != stage_counts(n_target)[stage]:
            raise ValueError("partition exceeds sealed worker cap or differs from stage size")
    allocations = []
    for start, end, workers in parts:
        cap = worker_cap_sec(spent_sec, total, end - start, workers,
                             reserve_sec=reserve, pool_workers=pool)
        allocations.append([start, end, workers, cap])
    check_budget_invariant(spent_sec, reserve, reservation_upper(allocations))
    return allocations


def _plan(inputs, geometry):
    allocations = allocation_plan(inputs["spent_sec"], inputs["total"], geometry,
                                  stage=inputs["stage"], n_target=inputs["n_target"],
                                  max_workers=inputs["max_workers"])
    return dict(inputs, geometry=[part[:3] for part in allocations], allocations=allocations)


def _admission_locked(stage, pin, geometry):
    return _plan(_stage_inputs_locked(stage, pin), geometry)


def admission(stage, pin, geometry):
    with _ledger_lock(exclusive=False):
        return _admission_locked(stage, pin, geometry)


def admit_stage(stage_name, release_pin, geometry, expected_admission=None):
    with _ledger_lock(exclusive=True):
        plan = _admission_locked(stage_name, release_pin, geometry)
        if expected_admission is not None and digest(encode(plan)) != expected_admission:
            raise ValueError("stage changed while planning")
        stage = LEDGER / stage_name
        stage.mkdir()
        save(stage / "admission.json", plan)
        return plan


def _submit(stage, pin):
    # Only the predecessor chain knows the target count. Read it without
    # admitting anything, then plan on the same live pool as submit-cpu-batch.
    inputs = json.loads(subprocess.check_output(transport(remote_command("--stage-inputs", pin, stage))))
    total = stage_counts(inputs["n_target"])[stage]
    slots = scheduler_slots(stage, inputs["n_target"], inputs["max_workers"])
    proposal = json.loads(subprocess.check_output(cpu_plan_command(slots)))
    if inputs["total"] != total or proposal["total_items"] != slots:
        raise ValueError("scheduler and stage totals differ")
    geometry = [[p["start"], p["end"], p["workers"]] for p in proposal["plan"]]
    plan = _plan(inputs, scheduler_geometry(total, slots, geometry))
    pin_plan = digest(encode(plan))
    cmd = remote_command("--admit", pin, stage, "--geometry", encode(plan["geometry"]).decode(),
                         "--admission", pin_plan)
    if json.loads(subprocess.check_output(transport(cmd))) != plan:
        raise ValueError("batch admission mismatch")
    # The scheduler rechecks live capacity at submission. Shards must match
    # the admitted triples even when the second plan differs from the first.
    subprocess.run(batch_command(stage, plan["n_target"], pin, pin_plan, plan["allocations"], slots=slots),
                   check=True)


@contextmanager
def _admission_snapshot(args):
    """Expose the stored geometry for observation intake, then validate the same bytes."""
    raw = (LEDGER / args.stage / "admission.json").read_bytes()
    stored = json.loads(raw)
    yield stored
    plan = _admission_locked(args.stage, args.release, stored["geometry"])
    expected = getattr(args, "admission", None)
    if raw != encode(plan) or (expected is not None and digest(raw) != expected):
        raise ValueError("batch admission mismatch")


def check_admission(args, *, defer_until=None):
    """Only a writer holding the ledger lock can defer validation until evidence is saved."""
    if defer_until is not None:
        return defer_until.enter_context(_admission_snapshot(args))
    with _ledger_lock(exclusive=False), _admission_snapshot(args) as plan:
        return plan


def _observations(plan, observed):
    if not isinstance(observed, dict):
        raise ValueError("expected scheduler results keyed by shard start")
    starts = {str(start) for start, _, _ in plan["geometry"]}
    values = {}
    for key, report in observed.items():
        key = str(key)
        if not isinstance(report, dict) or set(report) - {"final"} != {"observed_wall_sec", "exit_code"}:
            raise ValueError("expected scheduler wall time, exit code and final flag")
        wall, code = report["observed_wall_sec"], report["exit_code"]
        final = report.get("final", False)
        if (key not in starts or key in values or type(wall) not in (int, float)
                or type(code) is not int or type(final) is not bool
                or not 0 <= wall < math.inf):
            raise ValueError("invalid scheduler observation")
        values[key] = dict(observed_wall_sec=wall, exit_code=code, final=final)
    return values


def _observation_snapshot(root, plan, updates=None):
    """Read once under the ledger lock. Only the exclusive owner may merge updates."""
    path = root / "observed-wall.json"
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raw = b"{}"
    if updates is None:
        return raw
    merged = _observations(plan, _parse_observations(raw))
    conflicts = {}
    for key, report in _observations(plan, updates).items():
        if key in merged:
            prev = merged[key]
            if prev["final"] and (not report["final"] or report["exit_code"] != 0
                                  or report["observed_wall_sec"] > prev["observed_wall_sec"]):
                conflicts[key] = dict(previous=prev, incoming=report.copy())
            report["observed_wall_sec"] = max(prev["observed_wall_sec"], report["observed_wall_sec"])
            report["exit_code"] = prev["exit_code"] or report["exit_code"]
            report["final"] |= prev["final"]
        merged[key] = report
    # Record the contradiction before changing any sealed bytes. Even a crash
    # between the two writes permanently forbids a successor.
    marker = root / "contradiction.failure"
    if conflicts and not marker.exists():
        save(marker, conflicts)
    snapshot = encode(merged)
    if snapshot != raw:
        os.replace(_write_partial(path, snapshot), path)
    return snapshot


def completed(stage, plan):
    """Audit an entire batch. No partial result can be recycled into a live cap."""
    root = LEDGER / stage
    try:
        with _ledger_lock(exclusive=False, blocking=False):
            return _charges(root, plan, _observation_snapshot(root, plan))
    except BlockingIOError:
        return []


def _charges(root, plan, observed_bytes):
    allocations = plan["allocations"]
    check_budget_invariant(plan["spent_sec"], reservation_upper(allocations), 0)
    files = _ledger_entries(root)
    if files is None:
        return []
    observed = _observations(plan, _parse_observations(observed_bytes))
    expected = {f"{kind}-{start}.json" for start, *_ in allocations
                for kind in ("start", "done", "settled")}
    if any(f.startswith(("start-", "done-", "settled-")) and f not in expected for f in files):
        raise ValueError("shard outside admission")
    charges = []
    for start, end, workers, base_cap in allocations:
        names = [f"{kind}-{start}.json" for kind in ("start", "done", "settled")]
        if not files.issuperset(names):
            return []
        # The process holds this lock until kernel teardown, including after
        # the settlement link becomes visible and during interpreter cleanup.
        with (root / names[0]).open("rb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return []
            initial = json.load(f)
        done = json.loads((root / names[1]).read_bytes())
        settled = json.loads((root / names[2]).read_bytes())
        wall, cap = settled["wall_sec"], done["cap_sec"]
        elapsed = settled["settled_wall_sec"]
        if (initial["admission"] != digest(encode(plan)) or initial["success"] is not False
                or [initial[k] for k in ("start", "end", "workers", "cap_sec")]
                != [start, end, workers, base_cap]
                or done != dict(initial, cap_sec=cap, success=True, reaped_sec=done["reaped_sec"],
                                reaped_wall_sec=done["reaped_wall_sec"])
                or done["success"] is not True or type(cap) is not int or cap != base_cap
                or not 0 < done["reaped_sec"] <= elapsed <= cap
                or done["reaped_wall_sec"] != done["reaped_sec"] + SHUTDOWN_MARGIN_SEC
                or settled != dict(done, settled_wall_sec=elapsed, wall_sec=wall)
                or wall != max(done["reaped_wall_sec"], elapsed) or not wall <= cap):
            raise ValueError(f"invalid shard settlement at {start}")
        report = observed.get(str(start))
        if not report or not report["final"] or report["exit_code"] != 0 or report["observed_wall_sec"] > cap:
            return []
        charges.append((end - start, workers * math.ceil(max(wall, report["observed_wall_sec"]))))
    # Discard a scan that raced another publication or an interrupted write.
    return charges if files == _ledger_entries(root) else []


def finish(args):
    stage = LEDGER / args.stage
    with _ledger_lock(exclusive=True):
        # A later rejection must never discard a scheduler charge or failed exit.
        with ExitStack() as intake:
            plan = check_admission(args, defer_until=intake)
            observed_bytes = _observation_snapshot(stage, plan, getattr(args, "observed_wall_sec", None))
        _settle(stage, args, plan, observed_bytes)


def _settle(stage, args, plan, observed_bytes):
    charges = _charges(stage, plan, observed_bytes)
    if sum(k for k, _ in charges) != plan["total"]:
        raise ValueError("incomplete, unconfirmed or over-budget batch")
    spent = check_budget_invariant(plan["spent_sec"] + sum(c for _, c in charges), 0, 0)
    path = stage / "settlement.json"
    seal_path = OUT / f"{args.stage}.json"
    if path.exists():
        existing = path.read_bytes()
        try:
            sealed = seal_path.read_bytes()
            seal = json.loads(sealed)
        except (FileNotFoundError, ValueError) as exc:
            raise ValueError("changed settlement") from exc
        if (not isinstance(seal, dict) or seal.get("stage") != args.stage
                or seal.get("micro") is not False or seal.get("spent_sec") != spent
                or "n_target" not in seal):
            raise ValueError("changed settlement")
    else:
        from experiments import run_or_upgrade_suite as suite
        existing = None
        seal = suite.finish_stage(OUT, args.stage, spent)
        sealed = seal_path.read_bytes()
    targets = seal["n_target"]
    record = dict(stage=args.stage, release=args.release, prior=plan["prior"],
                  n_target=targets, spent_sec=spent,
                  observed_wall_sha256=digest(observed_bytes), seal=digest(sealed))
    if existing is not None and existing != encode(record):
        raise ValueError("changed settlement")
    if (seal["spent_sec"] != spent or targets not in (0, 32, 48) or
            (args.stage != "stage2-seal" and targets != plan["n_target"])):
        raise ValueError("unexpected stage decision")
    if _ledger_entries(stage) is None:
        raise ValueError("pending settlement update")
    if existing is None:
        save(path, record)
        if path.read_bytes() != encode(record) or _ledger_entries(stage) is None:
            raise ValueError("changed or pending settlement")
    print(encode(record).decode())


def _run_item(stage, family, index):
    # Leave model payloads, traces and audit vectors in their server checkpoints.
    from experiments import run_or_upgrade_suite as suite
    suite.run_item(OUT, stage, family, index)


def _expire_pool(signum, frame):
    try:
        os.killpg(0, signal.SIGKILL)
    finally:
        os._exit(124)


def _arm_child(expected_ppid, pool_pid, began, child_deadline_sec):
    """Linux parent death cascades shard → pool → workers, even in native code."""
    libc = ctypes.CDLL(None, use_errno=True)
    PR_SET_PDEATHSIG = 1
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG failed")
    # If the parent died before prctl, there will be no signal to deliver.
    if os.getppid() != expected_ppid:
        os._exit(124)
    # Never send a group-wide signal outside the pool's private session.
    if os.getpgrp() != pool_pid or os.getsid(0) != pool_pid:
        raise ValueError("pool requires its own session")
    signal.signal(signal.SIGALRM, _expire_pool)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    # Count all startup, including spawn and imports, against one clock.
    left = began + child_deadline_sec - time.monotonic()
    if not 0 < left <= child_deadline_sec:
        _expire_pool(None, None)
    signal.setitimer(signal.ITIMER_REAL, left)


def _init_worker(pool_pid, began, child_deadline_sec):
    _arm_child(pool_pid, pool_pid, began, child_deadline_sec)


def run_pool(args, plan):
    import multiprocessing
    from experiments.or_upgrade_design import stage_items
    items = stage_items(args.stage, plan["n_target"])
    if len(items) != plan["total"] or len(set(items)) != len(items):
        raise ValueError("invalid item schedule")
    jobs = [(args.stage, *item) for item in items[args.start:args.end]]
    initargs = (os.getpid(), args.shard_began, args.child_deadline_sec)
    with multiprocessing.get_context("spawn").Pool(
            args.workers, initializer=_init_worker, initargs=initargs) as pool:
        pool.starmap(_run_item, jobs, chunksize=1)


def _kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _arm_parent_deadline(began, wall):
    """Kernel timer, left armed through publication and process exit."""
    # Default disposition terminates even when Python cannot run a handler.
    # The exec'd pool and its spawned workers install their own timers.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    left = began + wall - min(PARENT_EXIT_SLACK_SEC, wall / 2) - time.monotonic()
    if left <= 0:
        os._exit(124)
    signal.setitimer(signal.ITIMER_REAL, left)


def _run_guarded(cmd, began, row):
    """Use only the immutable admission cap. No sibling reads or refunds."""
    child_deadline_sec = row["cap_sec"] - SHUTDOWN_MARGIN_SEC
    deadline = began + child_deadline_sec
    if time.monotonic() >= deadline:
        raise TimeoutError("allocation exhausted before pool start")
    proc = subprocess.Popen([*cmd, "--pool", "--expected-ppid", str(os.getpid()),
                             "--shard-began", str(began),
                             "--child-deadline-sec", str(child_deadline_sec)],
                            start_new_session=True)
    try:
        status = proc.wait(timeout=max(0., deadline - time.monotonic()))
        if time.monotonic() >= deadline:
            raise TimeoutError("worker allocation exhausted")
        if status:
            raise RuntimeError("shard failed")
        row["success"] = True
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("worker allocation exhausted") from exc
    finally:
        if not row["success"]:
            _kill_group(proc)
            proc.wait()


def _publish_shard(path, began, row, arm=None):
    """Keep the reservation through both durable closes and the final clock check."""
    row["reaped_sec"] = time.monotonic() - began
    row["reaped_wall_sec"] = row["reaped_sec"] + SHUTDOWN_MARGIN_SEC
    row["success"] &= row["reaped_wall_sec"] <= row["cap_sec"]
    if arm is not None:
        # Bound even interpreter teardown by the wall we are about to charge.
        arm(began, min(row["cap_sec"], row["reaped_wall_sec"]))
    settled = path.with_name(f"settled-{row['start']}.json")
    pending = path.with_name(f"publishing-{row['start']}.partial")
    try:
        save(path, row)
        with path.open("r+b") as record:
            fcntl.flock(record, fcntl.LOCK_EX)
            os.fsync(record.fileno())
        elapsed = time.monotonic() - began
        if elapsed > row["cap_sec"]:
            raise TimeoutError("shard completion exceeded reservation")
        if not row["success"]:
            return
        row.update(settled_wall_sec=elapsed, wall_sec=max(row["reaped_wall_sec"], elapsed))
        # This marker survives a crash even after save() has linked the
        # settlement and removed its own temporary file.
        os.link(path, pending)
        save(settled, row)
        print(encode(row).decode(), flush=True)
        if time.monotonic() - began > row["wall_sec"]:
            raise TimeoutError("shard settlement exceeded reservation")
        # Unlink last. Only the scheduler can confirm survival through its acknowledgement.
        pending.unlink()
    except BaseException:
        row.update(success=False, wall_sec=time.monotonic() - began)
        settled.unlink(missing_ok=True)
        save(path.with_suffix(".overrun"), row)
        raise


def _hold_until_exit(path):
    # This non-inheritable descriptor belongs to the one-shot shard parent.
    # Kernel exit releases the lock even on SIGALRM/SIGKILL.
    fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except BaseException:
        os.close(fd)
        raise


def _check_allocation(args):
    node = socket.gethostname().split(".")[0]
    if node not in NODES or any(os.getenv(k) != "1" for k in THREADS):
        raise ValueError("requires a single-threaded pool node")
    coords = [args.start, args.end, args.workers]
    verify_release(args.release)
    plan = check_admission(args)
    slots = scheduler_slots(args.stage, plan["n_target"], plan.get("max_workers"))
    first, last, workers = [int(os.environ["SCHEDULEURM_CPU_" + key])
                            for key in ("SHARD_START", "SHARD_END", "WORKERS")]
    if (not 0 <= first < last <= slots or
            coords != [first * plan["total"] // slots, last * plan["total"] // slots, workers]):
        raise ValueError("allocation mismatch")
    if (not args.admission or coords not in plan["geometry"] or
            args.allocation_plan != plan["allocations"]):
        raise ValueError("shard differs from approved allocation")
    return plan, node


def shard(args, began):
    if args.pool:
        _arm_child(args.expected_ppid, os.getpid(), args.shard_began, args.child_deadline_sec)
        caps = {(a, b, w): cap for a, b, w, cap in args.allocation_plan}
        cap = caps[args.start, args.end, args.workers]
        if not 0 < args.child_deadline_sec <= cap - SHUTDOWN_MARGIN_SEC:
            raise ValueError("invalid pool deadline")
        plan, _ = _check_allocation(args)
        run_pool(args, plan)
        return

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    stage = LEDGER / args.stage
    row = dict(start=args.start, end=args.end, workers=args.workers,
               admission=args.admission, success=False)
    try:
        # The command carries the pinned caps so even release verification
        # and the first admission read are inside the parent watchdog.
        caps = {(a, b, w): cap for a, b, w, cap in args.allocation_plan}
        coords = (args.start, args.end, args.workers)
        if coords not in caps:
            # A scheduler replan can put many more workers on the same
            # start index. Never reuse that index's old, longer deadline.
            rate = min(Fraction(w * cap, b - a) for (a, b, w), cap in caps.items())
            share = rate * (args.end - args.start) / args.workers
            cap = float(share)
            row["cap_sec"] = math.nextafter(cap, 0.) if cap > share else cap
            _arm_parent_deadline(began, row["cap_sec"])
            raise ValueError("unadmitted scheduler geometry")
        base_cap = caps[coords]
        _arm_parent_deadline(began, base_cap)
        signal.signal(signal.SIGTERM, terminate)
        row["cap_sec"] = base_cap
        _, row["node"] = _check_allocation(args)
        start = stage / f"start-{args.start}.json"
        save(start, row)
        _hold_until_exit(start)
    except BaseException as exc:
        # Even scheduler replanning or an invalid startup consumes allocation.
        reservation = row.get("cap_sec", BUDGET_SEC)
        wall = max(reservation, time.monotonic() - began)
        save(stage / f"failed-start-{args.start}.json",
             dict(row, error=type(exc).__name__, wall_sec=wall,
                  charged_sec=math.ceil(Fraction(wall) * max(1, args.workers or 1))))
        raise

    try:
        for i in range(args.start, args.end):
            (stage / f"claim-{i}").mkdir()
        _run_guarded([sys.executable, "-B", SCRIPT, *sys.argv[1:]], began, row)
    finally:
        _publish_shard(stage / f"done-{args.start}.json", began, row, _arm_parent_deadline)
    if not row["success"]:
        raise ValueError("reservation overrun")


def _parse_observations(text):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate shard observation")
        return result

    result = json.loads(text, object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError("expected scheduler results keyed by shard start")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for name in ("dry-run", "sync", "submit", "finish"):
        actions.add_argument("--" + name, action="store_true")
    for name in ("verify", "stage-inputs", "admit", "settle", "shard"):
        actions.add_argument("--" + name, action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stage", choices=stage_counts())
    parser.add_argument("--budget-hours", "--budget-ch", type=float, default=28.0)
    parser.add_argument("--n-target", type=int, choices=(32, 48), help="dry-run only")
    parser.add_argument("--spent-sec", type=float, help="dry-run only")
    parser.add_argument("--max-pool-workers", type=int, choices=WORKER_CAP_LADDER,
                        help="illustrative sealed worker ceiling for offline target stages")
    parser.add_argument("--geometry", type=json.loads,
                        help="JSON [[start,end,workers], ...] for a single-stage dry run")
    parser.add_argument("--observed-wall-sec", type=_parse_observations,
                        help='scheduler results by shard start for --finish, e.g. '
                             '{"0":{"observed_wall_sec":123.5,"exit_code":0,"final":true}}')
    parser.add_argument("--allocation-plan", type=json.loads, help=argparse.SUPPRESS)
    for name in ("start", "end", "workers"):
        parser.add_argument("--" + name, type=int, help=argparse.SUPPRESS)
    parser.add_argument("--pool", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--expected-ppid", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--shard-began", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--child-deadline-sec", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--release", help=argparse.SUPPRESS)
    parser.add_argument("--admission", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.budget_hours != 28:
        parser.error("fixed ceiling is 28.0 core-hours")
    if args.geometry is not None and not (args.admit or (args.dry_run and args.stage)):
        parser.error("supply geometry only for a single-stage dry run or remote admission")
    if args.observed_wall_sec is not None and not (args.finish or args.settle):
        parser.error("supply observed wall seconds only at settlement")
    if args.dry_run:
        targets = args.n_target or 48
        stages = [args.stage] if args.stage else list(stage_counts(targets))
        caps = target_workers(targets, args.max_pool_workers or WORKER_CAP_LADDER[0])
        planners, commands = {}, {}
        for stage in stages:
            total = stage_counts(targets)[stage]
            slots = scheduler_slots(stage, targets, caps)
            # One illustrative worker unless a scientific partition was supplied.
            geometry = [[0, total, 1]] if args.geometry is None else args.geometry
            allocations = allocation_plan(args.spent_sec or 0, total, geometry, stage=stage,
                                          n_target=targets, max_workers=caps)
            planners[stage] = cpu_plan_command(slots)
            commands[stage] = batch_command(stage, targets, "RELEASE_SHA256",
                                            "ADMISSION_SHA256", allocations, slots=slots)
        print(json.dumps(dict(dry_run=True, budget_core_hours=28.0,
              nodes=NODES, vram=0, n_target=targets, sync=sync_command("RELEASE_SHA256"),
              max_workers=caps, planners=planners, commands=commands), indent=2))
        return
    if any(v is not None for v in (args.n_target, args.spent_sec, args.max_pool_workers)):
        parser.error("formal telemetry and target count are read from sealed records")
    if not (args.stage or args.sync or args.verify):
        parser.error("specify one --stage")
    if args.sync or args.submit or args.finish:
        archive, pin = release_archive()
        if args.sync:
            subprocess.run(sync_command(pin), input=archive, check=True)
        elif args.finish:
            options = [] if args.observed_wall_sec is None else [
                "--observed-wall-sec", encode(args.observed_wall_sec).decode()]
            subprocess.run(transport(remote_command("--settle", pin, args.stage, *options)), check=True)
        else:
            _submit(args.stage, pin)
        return
    if args.shard:
        # Arm the allocation watchdog before any deployed file reads.
        shard(args, PROCESS_BEGAN)
        return
    verify_release(args.release)
    if args.stage_inputs:
        print(encode(_stage_inputs(args.stage, args.release)).decode())
    elif args.admit:
        plan = admit_stage(args.stage, args.release, args.geometry, args.admission)
        print(encode(plan).decode())
    elif args.settle:
        finish(args)
    else:
        print(args.release)


if __name__ == "__main__":
    main()
