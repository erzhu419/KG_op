"""Offline plan or explicit, one-stage-at-a-time scheduleurm dispatch.

Use --dry-run locally. Even the scheduler's own dry run probes live nodes.
A formal release uses --sync once and then --submit --stage NAME followed
by --finish --stage NAME after each batch. A failed/partial batch is sticky.
Only compact coordination records cross the transport on return.
"""
from __future__ import annotations

import argparse
import fcntl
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
import time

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


def batch_command(stage, n_target, release, admission):
    # submit-cpu-batch sets vram=0 internally. Its CLI has no --vram option.
    command = environment(stage) + [
        "--shard", "--stage", stage, "--release", release, "--admission", admission,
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


def save(path, obj):
    # Exclusive NFS publication. Leave partial records after a crash.
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as f:
        f.write(encode(obj))
        f.flush()
        os.fsync(f.fileno())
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


def remote_command(action, pin, stage=None):
    args = environment("control") + [action, "--release", pin]
    if stage:
        args.extend(["--stage", stage])
    return f"cd {CODE} && " + shlex.join(args)


def sync_command(pin):
    return transport(f"mkdir {REMOTE} && mkdir {CODE} {OUT} {LEDGER} && "
                     f"tar -xf - -C {CODE} && " + remote_command("--verify", pin), True)


def admission(stage, pin):
    """Check each predecessor against its recorded bytes before opening a new stage."""
    spent, targets, prior = 0, 48, None
    for name in stage_counts():
        if name == stage:
            break
        raw = (LEDGER / name / "settlement.json").read_bytes()
        record = json.loads(raw)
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
    # Test feasibility before the scheduler supplies actual shard geometry.
    worker_cap_sec(spent, total, total, 1)
    return dict(stage=stage, release=pin, prior=prior, spent_sec=spent,
                n_target=targets, total=total)


def check_admission(args):
    stage = LEDGER / args.stage
    plan = admission(args.stage, args.release)
    raw = (stage / "admission.json").read_bytes()
    if raw != encode(plan) or args.admission and digest(raw) != args.admission:
        raise ValueError("batch admission mismatch")
    return plan


def completed(stage, plan):
    used, charges = set(), []
    for path in (LEDGER / stage).glob("done-*.json"):
        # A link may be visible on another client before the publisher
        # receives the NFS acknowledgement and checks the final clock.
        with path.open("rb") as record:
            try:
                fcntl.flock(record, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            row = json.load(record)
            settled = path.with_suffix(".settled").exists()
            if path.with_suffix(".overrun").exists():
                raise ValueError(f"shard publication overrun {path}")
        indices = range(row["start"], row["end"])
        if (row["admission"] != digest(encode(plan)) or not row["success"]
                or not 0 <= indices.start < indices.stop <= plan["total"]
                or used.intersection(indices) or not 1 <= row["workers"] <= len(indices)
                or not 0 < row["reaped_sec"]
                or row["wall_sec"] != row["reaped_sec"] + SHUTDOWN_MARGIN_SEC
                or not row["wall_sec"] <= row["cap_sec"]):
            raise ValueError(f"failed or invalid shard {path}")
        # A writer blocked in save() cannot release any of its allocation.
        if not settled:
            continue
        used.update(indices)
        charges.append((len(indices), row["wall_sec"] * row["workers"]))
    return charges


def finish(args):
    stage = LEDGER / args.stage
    plan = check_admission(args)
    charges = completed(args.stage, plan)
    spent = plan["spent_sec"] + math.fsum(c for _, c in charges)
    if sum(k for k, _ in charges) != plan["total"] or spent > BUDGET_SEC:
        raise ValueError("incomplete or over-budget batch")
    from experiments import run_or_upgrade_suite as suite
    seal = suite.finish_stage(OUT, args.stage, spent)
    targets = seal["n_target"]
    if (seal["spent_sec"] != spent or targets not in (0, 32, 48) or
            (args.stage != "stage2-seal" and targets != plan["n_target"])):
        raise ValueError("unexpected stage decision")
    record = dict(stage=args.stage, release=args.release, prior=plan["prior"],
                  n_target=targets, spent_sec=spent,
                  seal=digest((OUT / f"{args.stage}.json").read_bytes()))
    path = stage / "settlement.json"
    if not path.exists():
        save(path, record)
    if path.read_bytes() != encode(record):
        raise ValueError("changed settlement")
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


def _run_guarded(cmd, began, row, budget):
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
                cap = budget()  # No filesystem operations under the watchdog lock.
                with lock:
                    if stopped.is_set() or time.monotonic() >= deadline:
                        raise TimeoutError("settlement arrived too late")
                    if cap > row["cap_sec"]:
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


def _publish_shard(path, began, row):
    # Charge the entire margin on every shard. A done record releases no
    # refund until publication has returned within the reserved interval.
    row["reaped_sec"] = time.monotonic() - began
    row["wall_sec"] = row["reaped_sec"] + SHUTDOWN_MARGIN_SEC
    row["success"] &= row["wall_sec"] <= row["cap_sec"]
    save(path, row)
    print(encode(row).decode(), flush=True)
    # NFS requires a writable descriptor for the exclusive advisory lock.
    with path.open("r+b") as record:
        fcntl.flock(record, fcntl.LOCK_EX)
        if row["success"] and time.monotonic() - began <= row["wall_sec"]:
            os.link(path, path.with_suffix(".settled"))
        elapsed = time.monotonic() - began
        if elapsed > row["wall_sec"] or elapsed > row["cap_sec"]:
            row.update(success=False, wall_sec=elapsed)
            save(path.with_suffix(".overrun"), row)
            raise TimeoutError("shard publication exceeded reservation")


def shard(args, began):
    node = socket.gethostname().split(".")[0]
    if node not in NODES or any(os.getenv(k) != "1" for k in THREADS):
        raise ValueError("requires a single-threaded pool node")
    coords = (args.start, args.end, args.workers)
    if coords != tuple(int(os.environ["SCHEDULEURM_CPU_" + key])
                       for key in ("SHARD_START", "SHARD_END", "WORKERS")):
        raise ValueError("allocation mismatch")
    plan = check_admission(args)
    if not args.admission or not 0 <= args.start < args.end <= plan["total"]:
        raise ValueError("invalid range")
    if args.pool:
        run_pool(args, plan)
        return

    stage = LEDGER / args.stage
    width = args.end - args.start

    def budget():
        return worker_cap_sec(plan["spent_sec"], plan["total"], width,
                              args.workers, completed(args.stage, plan))

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    # Even the first settlement read must finish within the original share.
    # A delayed response cannot revive an expired reservation.
    base_cap = worker_cap_sec(plan["spent_sec"], plan["total"], width, args.workers)
    row = dict(start=args.start, end=args.end, workers=args.workers, node=node,
               admission=args.admission, cap_sec=base_cap, success=False)
    save(stage / f"start-{args.start}.json", row)
    try:
        cap = budget()
        if time.monotonic() >= began + base_cap - SHUTDOWN_MARGIN_SEC:
            raise TimeoutError("initial settlement arrived too late")
        row["cap_sec"] = cap
        for i in range(args.start, args.end):
            (stage / f"claim-{i}").mkdir()
        cmd = [sys.executable, "-B", SCRIPT, *sys.argv[1:], "--pool"]
        _run_guarded(cmd, began, row, budget)
    finally:
        _publish_shard(stage / f"done-{args.start}.json", began, row)
    if not row["success"]:
        raise ValueError("reservation overrun")


def main():
    began = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for name in ("dry-run", "sync", "submit", "finish"):
        actions.add_argument("--" + name, action="store_true")
    for name in ("verify", "admit", "settle", "shard"):
        actions.add_argument("--" + name, action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stage", choices=stage_counts())
    parser.add_argument("--budget-hours", "--budget-ch", type=float, default=28.0)
    parser.add_argument("--n-target", type=int, choices=(32, 48), help="dry-run only")
    parser.add_argument("--spent-sec", type=float, help="dry-run only")
    for name in ("start", "end", "workers"):
        parser.add_argument("--" + name, type=int, help=argparse.SUPPRESS)
    parser.add_argument("--pool", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--release", help=argparse.SUPPRESS)
    parser.add_argument("--admission", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.budget_hours != 28:
        parser.error("fixed ceiling is 28.0 core-hours")
    if args.dry_run:
        targets = args.n_target or 48
        stages = [args.stage] if args.stage else list(stage_counts(targets))
        for stage in stages:
            total = stage_counts(targets)[stage]
            worker_cap_sec(args.spent_sec or 0, total, total, 1)
        print(json.dumps(dict(dry_run=True, budget_core_hours=28.0,
              nodes=NODES, vram=0, n_target=targets, sync=sync_command("RELEASE_SHA256"),
              commands={stage: batch_command(stage, targets, "RELEASE_SHA256",
                                             "ADMISSION_SHA256") for stage in stages}), indent=2))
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
            subprocess.run(transport(remote_command("--settle", pin, args.stage)), check=True)
        else:
            cmd = transport(remote_command("--admit", pin, args.stage))
            plan = json.loads(subprocess.check_output(cmd))
            subprocess.run(batch_command(args.stage, plan["n_target"], pin,
                                         digest(encode(plan))), check=True)
        return
    verify_release(args.release)
    if args.admit:
        plan = admission(args.stage, args.release)
        stage = LEDGER / args.stage
        stage.mkdir()
        save(stage / "admission.json", plan)
        print(encode(plan).decode())
    elif args.settle:
        finish(args)
    elif args.shard:
        shard(args, began)
    else:
        print(args.release)


if __name__ == "__main__":
    main()
