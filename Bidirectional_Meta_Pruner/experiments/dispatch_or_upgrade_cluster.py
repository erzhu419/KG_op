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
from concurrent.futures import Future, TimeoutError as ReadTimeout
from contextlib import ExitStack, contextmanager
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
import threading

ROOT = Path(__file__).resolve().parents[1]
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
BUDGET_SEC = 28 * 3600
SHUTDOWN_MARGIN_SEC = 10
PARENT_EXIT_SLACK_SEC = 1


def stage_counts(n_target=48):
    if n_target not in (32, 48):
        raise ValueError("target gate closed")
    return {"stage1-train": 600, "stage1-fit": 10,
            "stage2-cal": 750, "stage2-seal": 10,
            "stage3-target-highs": 10 * n_target,
            "stage4-target-scip": 4 * n_target, "aggregate": 1}


def worker_cap_sec(spent_sec, total, size, workers, completed=()):
    """Remaining allocation divided by uncompleted items, then by reserved cores.

    A sibling can release only unused time, never future projected savings.
    Price the entire allocation through shutdown, including idle workers.
    """
    if not (0 <= spent_sec < BUDGET_SEC and 1 <= workers <= size <= total):
        raise ValueError("budget or shard outside protocol")
    remaining = BUDGET_SEC - math.ceil(spent_sec)
    for width, charge in completed:
        if not (1 <= width <= total - size and 0 < charge <= remaining):
            raise ValueError("invalid settlement")
        remaining -= math.ceil(charge)
        total -= width
    cap = remaining * size // (total * workers)
    if cap <= SHUTDOWN_MARGIN_SEC:
        raise ValueError("insufficient worker-seconds for safe admission")
    return cap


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


def batch_command(stage, n_target, release, admission, allocations=None):
    # submit-cpu-batch sets vram=0 internally. Its CLI has no --vram option.
    command = environment(stage) + [
        "--shard", "--stage", stage, "--release", release, "--admission", admission,
        "--allocation-plan", encode(allocations).decode() if allocations else "ALLOCATION_PLAN_JSON",
        "--start", "{start}", "--end", "{end}", "--workers", "{workers}"]
    return [sys.executable, "-B", str(SKILL / "scheduler.py"), "submit-cpu-batch",
            "--items", str(stage_counts(n_target)[stage]), "--cmd-template", shlex.join(command),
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
    spent, targets, prior = 0, 48, None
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
        sealed = (OUT / f"{name}.json").read_bytes()
        manifest = json.loads(sealed)
        if (record["release"] != pin or record["prior"] != prior
                or record["seal"] != digest(sealed) or record["stage"] != name
                or manifest["stage"] != name or manifest["micro"]
                or manifest["n_target"] != record["n_target"]
                or manifest["spent_sec"] != record["spent_sec"]
                or not spent < record["spent_sec"] <= BUDGET_SEC):
            raise ValueError(f"broken stage chain at {name}")
        prior = digest(raw)
        spent, targets = record["spent_sec"], record["n_target"]
    total = stage_counts(targets)[stage]
    return dict(stage=stage, release=pin, prior=prior, spent_sec=spent,
                n_target=targets, total=total)


def allocation_plan(spent_sec, total, geometry):
    """Price the whole partition before creating any irrevocable stage record."""
    if not isinstance(geometry, (list, tuple)) or any(
            not isinstance(part, (list, tuple)) or len(part) != 3
            or any(type(x) is not int for x in part) for part in geometry):
        raise ValueError("expected a list of integer (start, end, workers) triples")
    allocations = []
    cursor = 0
    for start, end, workers in sorted(geometry, key=lambda part: part[0]):
        if start != cursor or not start < end <= total:
            raise ValueError("shards must partition the stage without gaps or overlap")
        cap = worker_cap_sec(spent_sec, total, end - start, workers)
        allocations.append([start, end, workers, cap])
        cursor = end
    if cursor != total:
        raise ValueError("incomplete shard coverage")
    return allocations


def _admission_locked(stage, pin, geometry):
    plan = _stage_inputs_locked(stage, pin)
    allocations = allocation_plan(plan["spent_sec"], plan["total"], geometry)
    return dict(plan, geometry=[part[:3] for part in allocations])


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
    proposal = json.loads(subprocess.check_output(cpu_plan_command(total)))
    if inputs["total"] != total or proposal["total_items"] != total:
        raise ValueError("scheduler and stage totals differ")
    geometry = [[p["start"], p["end"], p["workers"]] for p in proposal["plan"]]
    allocations = allocation_plan(inputs["spent_sec"], total, geometry)
    plan = dict(inputs, geometry=[part[:3] for part in allocations])
    pin_plan = digest(encode(plan))
    cmd = remote_command("--admit", pin, stage, "--geometry", encode(plan["geometry"]).decode(),
                         "--admission", pin_plan)
    if json.loads(subprocess.check_output(transport(cmd))) != plan:
        raise ValueError("batch admission mismatch")
    # The scheduler rechecks live capacity at submission. Shards must match
    # the admitted triples even when the second plan differs from the first.
    subprocess.run(batch_command(stage, plan["n_target"], pin, pin_plan, allocations), check=True)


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
        # Legacy wall-only observations count towards cost but cannot confirm exit.
        wall, code = report, None
        if isinstance(report, dict):
            if set(report) != {"observed_wall_sec", "exit_code"}:
                raise ValueError("expected scheduler wall time and exit code")
            wall, code = report["observed_wall_sec"], report["exit_code"]
        if (key not in starts or key in values or type(wall) not in (int, float)
                or (code is not None and type(code) is not int)
                or not 0 <= wall < math.inf):
            raise ValueError("invalid scheduler observation")
        values[key] = dict(observed_wall_sec=wall, exit_code=code)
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
    for key, report in _observations(plan, updates).items():
        if key in merged:
            prev = merged[key]
            report["observed_wall_sec"] = max(prev["observed_wall_sec"], report["observed_wall_sec"])
            if prev["exit_code"] or report["exit_code"] is None:
                report["exit_code"] = prev["exit_code"]
        merged[key] = report
    snapshot = encode(merged)
    if snapshot != raw:
        os.replace(_write_partial(path, snapshot), path)
    return snapshot


def completed(stage, plan, active_start=None):
    """Release only verified reservations. A pending transaction grants no credit."""
    root = LEDGER / stage
    try:
        with _ledger_lock(exclusive=False, blocking=False):
            return _charges(root, plan, _observation_snapshot(root, plan), active_start)
    except BlockingIOError:
        return []


def _charges(root, plan, observed_bytes, active_start=None):
    files = _ledger_entries(root)
    if files is None:
        return []
    observed = _observations(plan, _parse_observations(observed_bytes))
    allocations = allocation_plan(plan["spent_sec"], plan["total"], plan["geometry"])
    expected = {f"{kind}-{start}.json" for start, *_ in allocations
                for kind in ("start", "done", "settled")}
    if any(f.startswith(("start-", "done-", "settled-")) and f not in expected for f in files):
        raise ValueError("shard outside admission")
    charges = []
    for start, end, workers, base_cap in allocations:
        names = [f"{kind}-{start}.json" for kind in ("start", "done", "settled")]
        if files.isdisjoint(names):
            continue
        if start == active_start and files.intersection(names) == {names[0]}:
            continue  # The caller's own reservation remains in the denominator.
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
                or done["success"] is not True or type(cap) is not int or cap < base_cap
                or not 0 < done["reaped_sec"] <= elapsed <= cap
                or done["reaped_wall_sec"] != done["reaped_sec"] + SHUTDOWN_MARGIN_SEC
                or settled != dict(done, settled_wall_sec=elapsed, wall_sec=wall)
                or wall != max(done["reaped_wall_sec"], elapsed) or not wall <= cap):
            raise ValueError(f"invalid shard settlement at {start}")
        report = observed.get(str(start))
        if not report or report["exit_code"] != 0 or report["observed_wall_sec"] > cap:
            return []
        charges.append((end - start, workers * Fraction(max(wall, report["observed_wall_sec"]))))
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
    exact = Fraction(plan["spent_sec"]) + sum(c for _, c in charges)
    if sum(k for k, _ in charges) != plan["total"] or exact > BUDGET_SEC:
        raise ValueError("incomplete, unconfirmed or over-budget batch")
    spent = float(exact)
    if spent < exact:
        spent = math.nextafter(spent, math.inf)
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


def run_pool(args, plan):
    import multiprocessing
    from experiments.or_upgrade_design import stage_items
    items = stage_items(args.stage, plan["n_target"])
    if len(items) != plan["total"] or len(set(items)) != len(items):
        raise ValueError("invalid item schedule")
    jobs = [(args.stage, *item) for item in items[args.start:args.end]]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        pool.starmap(_run_item, jobs, chunksize=1)


def _kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _arm_parent_deadline(began, wall):
    """Kernel timer, left armed through publication and process exit."""
    # Default disposition terminates even when Python cannot run a handler.
    # No timer is inherited by the exec'd pool in its own process group.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    left = began + wall - min(PARENT_EXIT_SLACK_SEC, wall / 2) - time.monotonic()
    if left <= 0:
        os._exit(124)
    signal.setitimer(signal.ITIMER_REAL, left)


def _bounded_budget(budget, deadline):
    # A pending NFS read must never be joined during interpreter shutdown.
    future = Future()

    def read():
        try:
            future.set_result(budget())
        except BaseException as exc:
            future.set_exception(exc)

    threading.Thread(target=read, daemon=True).start()
    try:
        result = future.result(timeout=max(0., deadline - time.monotonic()))
    except ReadTimeout as exc:
        raise TimeoutError("settlement read timed out") from exc
    if time.monotonic() >= deadline:
        raise TimeoutError("settlement arrived too late")
    return result


def _run_guarded(cmd, began, row, budget, arm=None):
    """Guard the process group even if a settlement read stalls the caller."""
    deadline = began + row["cap_sec"] - SHUTDOWN_MARGIN_SEC
    lock = threading.Lock()
    stopped = threading.Event()

    def watchdog():
        while True:
            with lock:
                if stopped.is_set():
                    return
                left = deadline - time.monotonic()
                if left <= 0:
                    _kill_group(proc)
                    stopped.set()
                    return
            stopped.wait(left)

    guard = threading.Thread(target=watchdog, daemon=True)
    if time.monotonic() >= deadline:
        raise TimeoutError("allocation exhausted before pool start")
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        guard.start()
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("worker allocation exhausted")
            try:
                status = proc.wait(timeout=left - 3 if left > 3 else left)
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    raise TimeoutError("worker allocation exhausted")
                cap = _bounded_budget(budget, deadline)
                with lock:
                    if stopped.is_set() or time.monotonic() >= deadline:
                        raise TimeoutError("settlement arrived too late")
                    if cap > row["cap_sec"]:
                        if arm is not None:
                            arm(began, cap)
                        row["cap_sec"] = cap
                        deadline = began + cap - SHUTDOWN_MARGIN_SEC
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("worker allocation exhausted")
            if status:
                raise RuntimeError("shard failed")
            row["success"] = True
            return
    finally:
        with lock:
            if not row["success"] and not stopped.is_set():
                _kill_group(proc)
            stopped.set()
        if guard.is_alive():
            guard.join()
        if not row["success"]:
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
    if coords != [int(os.environ["SCHEDULEURM_CPU_" + key])
                  for key in ("SHARD_START", "SHARD_END", "WORKERS")]:
        raise ValueError("allocation mismatch")
    verify_release(args.release)
    plan = check_admission(args)
    if (not args.admission or coords not in plan["geometry"] or
            args.allocation_plan != allocation_plan(plan["spent_sec"], plan["total"], plan["geometry"])):
        raise ValueError("shard differs from approved allocation")
    return plan, node


def shard(args, began):
    if args.pool:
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
        plan, row["node"] = _check_allocation(args)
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

    def budget():
        return worker_cap_sec(plan["spent_sec"], plan["total"], args.end - args.start,
                              args.workers, completed(args.stage, plan, args.start))

    try:
        cap = _bounded_budget(budget, began + base_cap - SHUTDOWN_MARGIN_SEC)
        if cap > base_cap:
            _arm_parent_deadline(began, cap)
            row["cap_sec"] = cap
        for i in range(args.start, args.end):
            (stage / f"claim-{i}").mkdir()
        cmd = [sys.executable, "-B", SCRIPT, *sys.argv[1:], "--pool"]
        _run_guarded(cmd, began, row, budget, _arm_parent_deadline)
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
    parser.add_argument("--geometry", type=json.loads,
                        help="JSON [[start,end,workers], ...] for a single-stage dry run")
    parser.add_argument("--observed-wall-sec", type=_parse_observations,
                        help='scheduler results by shard start for --finish, e.g. '
                             '{"0":{"observed_wall_sec":123.5,"exit_code":0}}')
    parser.add_argument("--allocation-plan", type=json.loads, help=argparse.SUPPRESS)
    for name in ("start", "end", "workers"):
        parser.add_argument("--" + name, type=int, help=argparse.SUPPRESS)
    parser.add_argument("--pool", action="store_true", help=argparse.SUPPRESS)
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
        allocations = None
        for stage in stages:
            total = stage_counts(targets)[stage]
            if args.geometry is not None:
                allocations = allocation_plan(args.spent_sec or 0, total, args.geometry)
            else:
                # Only an offline template. Formal submission requires a live partition.
                worker_cap_sec(args.spent_sec or 0, total, total, 1)
        print(json.dumps(dict(dry_run=True, budget_core_hours=28.0,
              nodes=NODES, vram=0, n_target=targets, sync=sync_command("RELEASE_SHA256"),
              planners={stage: cpu_plan_command(stage_counts(targets)[stage]) for stage in stages},
              commands={stage: batch_command(stage, targets, "RELEASE_SHA256",
                                             "ADMISSION_SHA256", allocations) for stage in stages}), indent=2))
        return
    if args.n_target is not None or args.spent_sec is not None:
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
