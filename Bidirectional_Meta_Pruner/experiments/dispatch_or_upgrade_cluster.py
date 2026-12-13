"""Offline plan or explicit, one-stage-at-a-time scheduleurm dispatch.

Use --dry-run locally. Even the scheduler's own dry run probes live nodes.
A formal release uses --sync once, then --terminate-v2-and-import with a
scheduler attestation. Each --submit --stage NAME requires --finish --stage
NAME before advancement. A failed/partial batch is sticky.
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
import re
import shlex
import signal
import socket
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import or_upgrade_design as design
from experiments.or_upgrade_design import (
    BUDGET_SEC, LAUNCH_BOOKKEEPING_SLACK_SEC, MIN_CAP_SEC, SHUTDOWN_MARGIN_SEC,
    RECOVERY_STAGE, SIOUX_RECOVERY_CAP_SEC, STAGES, STAGE_SLOT_CAPS,
    SUPERVISOR_SLACK_SEC, TARGET_MAX_POOL_WORKERS, WORKER_CAP_LADDER,
    dispatch_stage_count, downstream_reserve_sec, stage_counts, target_workers, worker_cap_sec,
)

SKILL = Path("/home/erzhu419/mine_code/scheduleurm/skill")
WORK = Path("/home/zhengliang01/scheduleurm_work")
V2_REMOTE = WORK / "BMP_paper2_cluster/or_upgrade_v2"
REMOTE = WORK / "BMP_paper2_cluster/or_upgrade_v2_1"
BUDGET_REGISTRY = WORK / "BMP_paper2_cluster/or_upgrade_budget_registry"
RECOVERY_SEQUENCE = (RECOVERY_STAGE, *STAGES[2:])
VOUCHER_NAME = "v2-termination-voucher.json"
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
    if stage == RECOVERY_STAGE:
        return 1
    if stage in STAGES[4:]:
        downstream_reserve_sec(stage, n_target, max_workers)  # validate the complete seal
        return max_workers[stage]
    if stage in STAGE_SLOT_CAPS:
        return min(stage_counts(n_target)[stage], STAGE_SLOT_CAPS[stage])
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


def _allocation_began(began):
    """Return the earliest observed start on the local monotonic clock."""
    now = time.monotonic()
    # Field 22 follows the parenthesized comm, which itself can contain ')'.
    stat = Path(f"/proc/{os.getsid(0)}/stat").read_text().rsplit(") ", 1)[1]
    ticks = int(stat.split()[19])
    uptime = float(Path("/proc/uptime").read_text().split()[0])
    # /proc/uptime truncates to hundredths. Round the elapsed time up.
    age = max(0., uptime + .01 - ticks / os.sysconf("SC_CLK_TCK"))
    if "OR_ALLOCATION_STARTED_AT" in os.environ:
        stamp = float(os.environ["OR_ALLOCATION_STARTED_AT"])
        if not math.isfinite(stamp):
            raise ValueError("invalid allocation start")
        age = max(age, time.time() - stamp)
    return min(began, now - age)


def _hard_timeout(cap):
    began = _allocation_began(PROCESS_BEGAN)
    left = cap - LAUNCH_BOOKKEEPING_SLACK_SEC - (time.monotonic() - began)
    if left <= 1:
        raise SystemExit(124)
    print("%.3f" % (math.floor(left * 1000) / 1000))


def batch_command(stage, n_target, release, admission, allocations=None, *, slots=None,
                  wait_file=None):
    # submit-cpu-batch sets vram=0 internally. Its CLI has no --vram option.
    total = dispatch_stage_count(stage, n_target)
    if slots is None:
        slots = min(total, STAGE_SLOT_CAPS.get(stage, total))
    env_cmd = environment(stage)
    clock_py = next((arg for arg in env_cmd if Path(arg).name.startswith("python")), sys.executable)
    # Match the full admitted triple before Python or any ledger I/O. A
    # scheduler replan must never reuse a longer cap for a different shard.
    cases = " ".join(f"{a}:{b}:{w}) cap={cap} ;;" for a, b, w, cap in allocations or ())
    clock = ("import sys; from experiments.dispatch_or_upgrade_cluster import _hard_timeout; "
             "_hard_timeout(int(sys.argv[1]))")
    supervisor = (
        f"clock_py={shlex.quote(clock_py)}; "
        'test -x /usr/bin/timeout && test -x "$clock_py" || exit 127; '
        f"start=$(($1 * {total} / {slots})); end=$(($2 * {total} / {slots})); "
        f'case "$start:$end:$3" in {cases} *) exit 125 ;; esac; '
        f'hard_timeout=$("$clock_py" -B -S -c {shlex.quote(clock)} "$cap") || exit 124; '
        'workers=$3; shift 3; export OR_TIMEOUT_PID=$$; '
        'exec /usr/bin/timeout --kill-after=1 -s TERM "$hard_timeout" "$@" '
        '--start "$start" --end "$end" --workers "$workers"')
    command = [
        "/bin/sh", "-c", supervisor, "shard", "{start}", "{end}", "{workers}", *env_cmd,
        "--shard", "--stage", stage, "--release", release, "--admission", admission,
        "--allocation-plan", encode(allocations).decode() if allocations else "ALLOCATION_PLAN_JSON"]
    return [sys.executable, "-B", str(SKILL / "scheduler.py"), "submit-cpu-batch",
            "--items", str(slots), "--cmd-template", shlex.join(command),
            "--wait-for-file-template", str(wait_file or LEDGER / stage / "release.ok"),
            "--cwd", str(CODE), "--nodes", ",".join(NODES),
            "--signature", f"KG_op/BMP/or_upgrade_v2_1/{stage}/{{start}}-{{end}}",
            "--description", f"Paper 2 OR v2.1-Single {stage} {{start}}-{{end}}",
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


def _check_publication(path, data):
    """Preflight a transfer record without adopting or removing crash evidence."""
    tmp = path.with_suffix(".partial")
    if path.is_symlink() or tmp.is_symlink():
        raise ValueError("linked publication path")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("conflicting existing publication")
        if tmp.exists() and tmp.read_bytes() != data:
            raise ValueError("conflicting partial file alongside published record")
        return True
    if tmp.exists():
        raise ValueError("interrupted incomplete publication (.partial without destination)")
    return False


def _save_idempotent(path, data):
    """Publish under the registry and child locks, completing identical hard links."""
    if _check_publication(path, data):
        tmp = path.with_suffix(".partial")
        if tmp.exists():
            tmp.unlink()
        return
    tmp = _write_partial(path, data)
    os.link(tmp, path)
    tmp.unlink()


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
    _verify_archive(CODE, pin)


def _verify_archive(code, pin):
    raw = (code / "release.json").read_bytes()
    if digest(raw) != pin:
        raise ValueError("release changed")
    release = json.loads(raw)
    current = {}
    for path in code.rglob("*"):
        if path.is_symlink():
            raise ValueError("unexpected link in release")
        if path.is_file() and path != code / "release.json":
            current[str(path.relative_to(code))] = digest(path.read_bytes())
    if current != release["files"]:
        raise ValueError("deployed files differ from the archive")
    return release


def remote_command(action, pin, stage=None, *options):
    args = environment("control") + [action, "--release", pin]
    if stage:
        args.extend(["--stage", stage])
    return f"cd {CODE} && " + shlex.join([*args, *options])


def sync_command(pin):
    return transport(f"mkdir {REMOTE} && mkdir {CODE} {OUT} {LEDGER} && "
                     f"tar -xf - -C {CODE} && " + remote_command("--verify", pin), True)


def _lock_file(path):
    return open(path, "a+b", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW, 0o600))


@contextmanager
def _ledger_lock(exclusive: bool, blocking: bool = True):
    """Keep the entire predecessor chain stable until the transaction closes."""
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    if not blocking:
        mode |= fcntl.LOCK_NB
    with _lock_file(LEDGER / ".ledger.lock") as lock:
        fcntl.flock(lock, mode)
        yield


def _ledger_entries(root):
    names = {p.name for p in root.iterdir()}
    if "contradiction.failure" in names:
        raise ValueError("unconfirmed scheduler observations: contradiction after final")
    if "aborted-submit.json" in names:
        raise ValueError("aborted batch submission")
    if any(f.endswith((".overrun", ".settled", ".failed", ".failure"))
           or f.startswith("failed-") for f in names):
        raise ValueError("failed or obsolete shard record")
    if any(f.endswith(".partial") for f in names):
        return None
    return names


def _stage_inputs(stage, pin):
    with _ledger_lock(exclusive=False):
        return _stage_inputs_locked(stage, pin)


def _verify_target_gate(manifest, record, spent):
    """Reconstruct the gate from the sealed products and independently settled charges."""
    from experiments import run_or_upgrade_suite as suite
    items, telemetry = manifest.get("items"), manifest.get("telemetry")
    rounds = manifest.get("round_sec_by_graph")
    keys = {f"{g}/000" for g in design.GRAPHS}
    if (not isinstance(items, dict) or set(items) != keys
            or not isinstance(telemetry, dict) or set(telemetry) != keys
            or not isinstance(rounds, dict) or set(rounds) != set(design.GRAPHS)):
        raise ValueError("invalid target gate product inventory")
    prev_cal_seal = suite._read_seal(OUT, STAGES[2])
    if prev_cal_seal["sha256"] != manifest.get("parent"):
        raise ValueError("target gate calibration parent changed")
    recomputed_by_graph = {}
    for g in design.GRAPHS:
        key = f"{g}/000"
        path = OUT / STAGES[3] / g / "000"
        try:
            info = suite._item_metadata(path, prev_cal_seal, STAGES[3], g, 0)
        except (ValueError, FileNotFoundError) as exc:
            raise ValueError(f"calibration metadata or product changed for {g}: {exc}") from exc
        if info["digest"] != items[key] or suite.digest(info) != telemetry[key]:
            raise ValueError(f"target gate item or telemetry changed for {g}")
        # Recheck the exact bytes passed to pickle and the saved item's contribution.
        recomputed = suite._verified_round(path, info, g)
        if type(rounds[g]) not in (int, float) or rounds[g] != recomputed:
            raise ValueError(f"target gate round_sec changed for {g}")
        recomputed_by_graph[g] = recomputed
    forecast = sum(recomputed_by_graph.values())
    if manifest.get("round_sec") != forecast:
        raise ValueError("invalid target gate round_sec")
    n, projection, caps = suite.target_gate(spent, forecast, max_pool_workers=TARGET_MAX_POOL_WORKERS)
    expected = dict(n_target=n, projected_sec=projection, max_workers=caps,
                    **suite._gate_telemetry(spent, n, caps))
    if record.get("n_target") != n or encode({k: manifest.get(k) for k in expected}) != encode(expected):
        raise ValueError("target gate decision or telemetry changed")


def _stage_inputs_locked(stage, pin, *, allow_legacy_v2_chain=False):
    """Replay all settled spending from the verified inheritance, never from a claimed balance."""
    from experiments import run_or_upgrade_suite as suite
    voucher = LEDGER / VOUCHER_NAME
    if allow_legacy_v2_chain:
        # Only the isolated, pre-amendment accounting fixtures opt in. No CLI or
        # admission API selects this mode, including when the voucher is absent.
        if (stage not in STAGES or voucher.exists() or (OUT / "v2_import_manifest.json").exists()
                or any(p.resolve().is_relative_to(r.resolve())
                       for p in (LEDGER, OUT) for r in (REMOTE, V2_REMOTE))):
            raise ValueError("legacy chain forbidden in a deployed cohort")
        sequence, spent, prior = STAGES, 0, None
    else:
        if stage not in RECOVERY_SEQUENCE:
            raise ValueError("v2 training and original fit are permanently retired")
        if not voucher.is_file():
            raise ValueError("missing v2 termination voucher")
        raw = voucher.read_bytes()
        imported, train = _verify_inheritance(pin, raw)
        if stage == RECOVERY_STAGE and not (LEDGER / RECOVERY_STAGE).exists():
            suite._recovery_inventory(OUT, complete=False)
        sequence, spent, prior = RECOVERY_SEQUENCE, design.V2_EXPECTED_CARRIED_SPENT_SEC, digest(raw)
        parent = train["sha256"]

    targets, max_workers = 48, None
    for name in sequence:
        inputs = dict(stage=name, release=pin, prior=prior, spent_sec=spent,
                      n_target=targets, total=dispatch_stage_count(name, targets), max_workers=max_workers)
        if name == stage:
            return inputs
        root = LEDGER / name
        raw = (root / "settlement.json").read_bytes()
        record = _parse_observations(raw)
        observed_bytes = (root / "observed-wall.json").read_bytes()
        if (_ledger_entries(root) is None
                or record.get("observed_wall_sha256") != digest(observed_bytes)):
            raise ValueError(f"unconfirmed scheduler observations at {name}")
        admitted = (root / "admission.json").read_bytes()
        plan = _plan(inputs, _parse_observations(admitted).get("geometry"))
        if admitted != encode(plan):
            raise ValueError(f"changed predecessor admission at {name}")
        released = _release_bytes(root, plan, digest(admitted))
        if record.get("release_ok_sha256") != digest(released):
            raise ValueError(f"changed predecessor release at {name}")
        spent = _settled_spend(root, plan, observed_bytes, **_release_identity(released, plan))
        logical = STAGES[1] if name == RECOVERY_STAGE else name
        sealed = (OUT / f"{logical}.json").read_bytes()
        manifest = _parse_observations(sealed)
        if (record.get("release") != pin or record.get("prior") != prior
                or record.get("seal") != digest(sealed) or record.get("stage") != name
                or manifest.get("stage") != logical or manifest.get("micro") is not False
                or type(record.get("n_target")) is not int
                or (name != "stage2-seal" and record["n_target"] != targets)
                or manifest.get("n_target") != record["n_target"]
                or any(type(r.get("spent_sec")) is not int or r["spent_sec"] != spent
                       for r in (record, manifest))):
            raise ValueError(f"broken stage chain at {name}")
        if not allow_legacy_v2_chain:
            signature = manifest.pop("sha256", None)
            if (signature != suite.digest(manifest) or manifest.get("code") != imported["child_code_hash"]
                    or manifest.get("parent") != parent):
                raise ValueError(f"invalid logical stage seal at {name}")
            if name == RECOVERY_STAGE:
                if (record.get("logical_stage") != STAGES[1]
                        or manifest.get("import_manifest_sha256") != imported["sha256"]
                        or set(manifest["items"]) != {f"{g}/000" for g in design.GRAPHS}
                        or manifest.get("imported_keys") != [f"{g}/000" for g in design.V2_IMPORTED_FIT_GRAPHS]
                        or manifest.get("recovered_keys") != [f"{design.V2_RECOVERY_GRAPH}/000"]):
                    raise ValueError("invalid Sioux recovery settlement")
                suite._verify_imported_fit_seal(OUT, manifest, imported)
            parent = signature
        prior, targets = digest(raw), record["n_target"]
        if name == "stage2-seal":
            if not allow_legacy_v2_chain:
                _verify_target_gate(manifest, record, spent)
            if not targets:
                raise ValueError("target gate closed")
            max_workers = manifest.get("max_workers")
            downstream_reserve_sec(STAGES[4], targets, max_workers)
    raise ValueError("unknown stage")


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
    if stage == RECOVERY_STAGE:
        if total != 1 or list(map(list, parts)) != [[0, 1, 1]]:
            raise ValueError("only one Sioux worker is admissible")
        cap = min(SIOUX_RECOVERY_CAP_SEC, worker_cap_sec(spent_sec, 1, 1, 1))
        if cap < MIN_CAP_SEC:
            raise ValueError("insufficient Sioux worker budget")
        check_budget_invariant(spent_sec, 0, cap)
        return [[0, 1, 1, cap]]
    if stage is not None:
        if total != dispatch_stage_count(stage, n_target):
            raise ValueError("invalid stage size")
        slots = scheduler_slots(stage, n_target, max_workers)
        if slots < total:
            boundary_to_slot = {k * total // slots: k for k in range(slots + 1)}
            for start, end, workers in parts:
                if start not in boundary_to_slot or end not in boundary_to_slot:
                    raise ValueError("shard boundary incompatible with scheduler worker cap")
                if workers > boundary_to_slot[end] - boundary_to_slot[start]:
                    raise ValueError("shard exceeds scheduler slot worker cap")
    reserve = downstream_reserve_sec(stage, n_target, max_workers)
    pool = sum(w for _, _, w in parts) if stage in STAGES[4:] else None
    allocations = []
    for start, end, workers in parts:
        cap = worker_cap_sec(spent_sec, total, end - start, workers,
                             reserve_sec=reserve, pool_workers=pool)
        allocations.append([start, end, workers, cap])
    check_budget_invariant(spent_sec, reserve, reservation_upper(allocations))
    return allocations


def _plan(inputs, geometry, *, legacy=False):
    stage, spent = inputs["stage"], inputs["spent_sec"]
    n, caps = inputs["n_target"], inputs["max_workers"]
    allocations = allocation_plan(spent, inputs["total"], geometry,
                                  stage=stage, n_target=n, max_workers=caps)
    plan = dict(inputs, geometry=[part[:3] for part in allocations], allocations=allocations)
    if legacy:
        # Only reconstructing the frozen v2 parent requires its old admission bytes.
        if stage not in STAGES[:2]:
            raise ValueError("only v2 parent stages have legacy admissions")
        return plan
    plan["reconciliation"] = dict(
        stage=stage, spent_sec=spent, remaining_before_sec=BUDGET_SEC - spent,
        downstream_reserve_sec=downstream_reserve_sec(stage, n, caps),
        sealed_max_workers=caps[stage] if stage in STAGES[4:] else STAGE_SLOT_CAPS.get(stage, 1),
        admitted_total_workers=sum(w for _, _, w, _ in allocations),
        shards=[dict(start=a, end=b, workers=w, cap_sec=cap,
                     net_worker_sec=cap - SUPERVISOR_SLACK_SEC, reservation_sec=w * cap)
                for a, b, w, cap in allocations])
    return plan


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


def _submission_geometry(output, total, slots, task_ids):
    # scheduleurm --json emits one plan, followed by *text* commit receipts.
    proposal, offset = json.JSONDecoder().raw_decode(output)
    receipts = output[offset:]
    rows = proposal["plan"]
    cpus = re.findall(r"^submitted t[0-9]+ +cpu=([0-9]+)\b", receipts, re.M)
    if (proposal["total_items"] != slots or len(set(task_ids)) != len(rows)
            or len(task_ids) != len(rows) or list(map(int, cpus)) != [r["workers"] for r in rows]
            or not receipts.rstrip().endswith(
                f"submitted {len(rows)} CPU batch shard(s) via one state-lock transaction")):
        raise ValueError("incomplete scheduler submission")
    # Commit receipts follow the submitted plan, which need not be in slot order.
    pairs = [([r["start"], r["end"], r["workers"]], tid)
             for r, tid in zip(rows, task_ids, strict=True)]
    pairs.sort(key=lambda pair: pair[0][0])
    geometry = scheduler_geometry(total, slots, [part for part, _ in pairs])
    return geometry, [tid for _, tid in pairs]


def _validate_release(record, plan, admission_pin):
    ids = record.get("task_ids")
    if (admission_pin != digest(encode(plan)) or record.get("admission") != admission_pin
            or encode(record.get("geometry")) != encode(plan["geometry"])
            or not isinstance(ids, list) or len(ids) != len(plan["geometry"])
            or any(not isinstance(i, str) or not re.fullmatch(r"t[0-9]+", i) for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("invalid batch release")


def _release_task_map(release_record, plan):
    _validate_release(release_record, plan, digest(encode(plan)))
    return {start: tid for (start, _, _), tid in
            zip(plan["geometry"], release_record["task_ids"], strict=True)}


def _release_identity(released, plan):
    """Derive both settlement checks from the same validated release bytes."""
    return dict(expected_release_sha=digest(released),
                expected_task_ids=_release_task_map(json.loads(released), plan))


def _record_submission(args):
    root = LEDGER / args.stage
    with _ledger_lock(exclusive=True):
        if args.abort_submit:
            if ((root / "release.ok").exists()
                    or digest((root / "admission.json").read_bytes()) != args.admission):
                raise ValueError("cannot abort a released or changed admission")
            save(root / "aborted-submit.json", args.submission)
            return
        with _admission_snapshot(args) as plan:
            _validate_release(args.submission, plan, args.admission)
        if _ledger_entries(root) != {"admission.json"}:
            raise ValueError("batch already opened or failed")
        save(root / "release.ok", args.submission)


def _release_bytes(root, plan, admission_pin):
    path = root / "release.ok"
    if (root / "aborted-submit.json").exists() or path.is_symlink() or not path.is_file():
        raise ValueError("batch not released")
    raw = path.read_bytes()
    _validate_release(_parse_observations(raw), plan, admission_pin)
    return raw


def _check_release(args, plan):
    return digest(_release_bytes(LEDGER / args.stage, plan, args.admission))


def _submit(stage, pin):
    # Only the predecessor chain knows the target count. Read it without
    # admitting anything, then plan on the same live pool as submit-cpu-batch.
    inputs = json.loads(subprocess.check_output(transport(remote_command("--stage-inputs", pin, stage))))
    total = dispatch_stage_count(stage, inputs["n_target"])
    slots = scheduler_slots(stage, inputs["n_target"], inputs["max_workers"])
    proposal = json.loads(subprocess.check_output(cpu_plan_command(slots)))
    if inputs["total"] != total or proposal["total_items"] != slots:
        raise ValueError("scheduler and stage totals differ")
    geometry = [[p["start"], p["end"], p["workers"]] for p in proposal["plan"]]
    plan = _plan(inputs, scheduler_geometry(total, slots, geometry))
    pin_plan = digest(encode(plan))
    # The scheduler stats prerequisites on the controller. Mirror the remote
    # release there when the compute ledger is not mounted on the controller.
    remote_file = LEDGER / stage / "release.ok"
    wait_file = remote_file if LEDGER.is_dir() else (
        Path.home() / ".local/state/kg-op/or_upgrade_v2_1" / pin_plan / "ledger" / stage / "release.ok")
    if wait_file != remote_file:
        wait_file.parent.mkdir(parents=True, exist_ok=False)
    cmd = remote_command("--admit", pin, stage, "--geometry", encode(plan["geometry"]).decode(),
                         "--admission", pin_plan)
    if json.loads(subprocess.check_output(transport(cmd))) != plan:
        raise ValueError("batch admission mismatch")
    if wait_file.exists() or (wait_file == remote_file and
                              (wait_file.parent / "admission.json").read_bytes() != encode(plan)):
        raise ValueError("stale scheduler release or mismatched ledger mount")
    batch = batch_command(stage, plan["n_target"], pin, pin_plan, plan["allocations"],
                          slots=slots, wait_file=wait_file)
    result = subprocess.run(batch, stdout=subprocess.PIPE)
    output = result.stdout.decode(errors="replace").lstrip()
    ids = re.findall(r"^submitted (t[0-9]+)\b", output, re.M)
    record = dict(admission=pin_plan, task_ids=ids, geometry=None)

    def publish(action):
        command = remote_command(action, pin, stage, "--admission", pin_plan,
                                 "--submission", encode(record).decode())
        subprocess.run(transport(command), check=True)

    try:
        record["geometry"], record["task_ids"] = _submission_geometry(output, total, slots, ids)
        _validate_release(record, plan, pin_plan)
        result.check_returncode()
    except (ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        record.update(returncode=result.returncode, cancelled=False, output_sha256=digest(result.stdout))
        try:
            if ids:
                # The installed scheduleurm calls its multi-ID cancel command cancel-batch.
                subprocess.run([sys.executable, "-B", str(SKILL / "scheduler.py"), "cancel-batch",
                                "--force-lock-wait", "--ignore-missing", *dict.fromkeys(ids)], check=True)
                record["cancelled"] = True
        finally:
            publish("--abort-submit")
        raise ValueError("submitted partition diverged from admission; batch cancelled before release") from exc
    publish("--release-submit")
    if wait_file != remote_file:
        save(wait_file, record)
    print(encode(record).decode())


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


def _observations(plan, observed, *, stored=False):
    """Index ordinary reports by start and rejected startup reports by full triple."""
    if not isinstance(observed, dict):
        raise ValueError("expected scheduler results keyed by shard start")
    starts = {str(start) for start, _, _ in plan["geometry"]}
    values = {}

    def add(key, report):
        if not isinstance(report, dict):
            raise ValueError("invalid scheduler observation")
        report = report.copy()
        wall = report.get("observed_wall_sec")
        final = report.get("final", False)
        attested = report.pop("attested_final_wall_sec", wall) if stored and final else wall
        if set(report) - {"final"} != {"observed_wall_sec", "exit_code"}:
            raise ValueError("expected scheduler wall time, exit code and final flag")
        if (key in values or type(wall) not in (int, float) or not 0 <= wall < math.inf
                or type(report["exit_code"]) is not int or type(final) is not bool
                or type(attested) not in (int, float) or not 0 <= attested <= wall):
            raise ValueError("invalid scheduler observation")
        if final:
            report["attested_final_wall_sec"] = attested
        values[key] = dict(report, final=final)

    for key, report in observed.items():
        if key == "unadmitted_failures":
            if not isinstance(report, list):
                raise ValueError("expected unadmitted failure list")
            for failure in report:
                if not isinstance(failure, dict) or "final" not in failure:
                    raise ValueError("invalid startup failure")
                item = failure.copy()
                triple = tuple(item.pop(k, None) for k in ("start", "end", "workers"))
                a, b, w = triple
                if (any(type(x) is not int for x in triple) or not 0 <= a < b <= plan["total"]
                        or not 1 <= w <= b - a or list(triple) in plan["geometry"]):
                    raise ValueError("invalid unadmitted geometry")
                if stored:
                    item.pop("charged_sec", None)  # always recompute from the observed wall
                add(triple, item)
        elif str(key) in starts:
            add(str(key), report)
        else:
            raise ValueError("invalid scheduler observation")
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
    merged = _observations(plan, _parse_observations(raw), stored=True)
    conflicts = {}
    for key, report in _observations(plan, updates).items():
        if key in merged:
            prev = merged[key]
            if prev["final"]:
                if (not report["final"] or report["exit_code"] != prev["exit_code"]
                        or report["observed_wall_sec"] != prev["attested_final_wall_sec"]):
                    conflicts[str(key)] = dict(previous=prev, incoming=report.copy())
                report["attested_final_wall_sec"] = prev["attested_final_wall_sec"]
            report["observed_wall_sec"] = max(prev["observed_wall_sec"], report["observed_wall_sec"])
            report["exit_code"] = prev["exit_code"] or report["exit_code"]
            report["final"] |= prev["final"]
        merged[key] = report
    # Record the contradiction before changing any sealed bytes. Even a crash
    # between the two writes permanently forbids a successor.
    marker = root / "contradiction.failure"
    if conflicts and not marker.exists():
        save(marker, conflicts)
    snapshot_data = {k: v for k, v in merged.items() if isinstance(k, str)}
    failures = []
    for a, b, w in sorted(k for k in merged if isinstance(k, tuple)):
        report = merged[a, b, w]
        failures.append(dict(report, start=a, end=b, workers=w,
                             charged_sec=w * math.ceil(report["observed_wall_sec"])))
    if failures:
        snapshot_data["unadmitted_failures"] = failures
    snapshot = encode(snapshot_data)
    if snapshot != raw:
        os.replace(_write_partial(path, snapshot), path)
    return snapshot


def completed(stage, plan):
    """Audit an entire batch. No partial result can be recycled into a live cap."""
    root = LEDGER / stage
    try:
        with _ledger_lock(exclusive=False, blocking=False):
            released = _release_bytes(root, plan, digest(encode(plan)))
            return _charges(root, plan, _observation_snapshot(root, plan), **_release_identity(released, plan))
    except BlockingIOError:
        return []


def _validate_start(initial, plan, allocation):
    start, end, workers, base_cap = allocation
    if (initial["admission"] != digest(encode(plan)) or initial["success"] is not False
            or [initial[k] for k in ("start", "end", "workers", "cap_sec")]
            != [start, end, workers, base_cap]):
        raise ValueError(f"invalid shard settlement at {start}")


def _validated_wall(initial, done, settled):
    start, base_cap = initial["start"], initial["cap_sec"]
    wall, cap = settled["wall_sec"], done["cap_sec"]
    elapsed = settled["settled_wall_sec"]
    if (done != dict(initial, cap_sec=cap, success=True, reaped_sec=done["reaped_sec"],
                            reaped_wall_sec=done["reaped_wall_sec"])
            or done["success"] is not True or type(cap) is not int or cap != base_cap
            or not 0 < done["reaped_sec"] <= elapsed <= cap
            or done["reaped_wall_sec"] != done["reaped_sec"] + SUPERVISOR_SLACK_SEC
            or elapsed + LAUNCH_BOOKKEEPING_SLACK_SEC > wall
            or settled != dict(done, settled_wall_sec=elapsed, wall_sec=wall)
            or wall != max(done["reaped_wall_sec"], elapsed) or not wall <= cap):
        raise ValueError(f"invalid shard settlement at {start}")
    return wall


def _check_shard_identity(initial, release_sha, task_id):
    if initial.get("release_ok_sha256") != release_sha:
        raise ValueError("changed settlement release since shard startup")
    if initial.get("task_id") != task_id:
        raise ValueError("shard task identity mismatch")


def _chargeable_observations(plan, observed_bytes):
    observed = _observations(plan, _parse_observations(observed_bytes), stored=True)
    rejected = [k[2] * math.ceil(v["observed_wall_sec"]) for k, v in observed.items()
                if isinstance(k, tuple)]
    check_budget_invariant(plan["spent_sec"], reservation_upper(plan["allocations"]), sum(rejected))
    if rejected:
        raise ValueError("unadmitted startup failure blocks settlement")
    return observed


def _charges(root, plan, observed_bytes, *, expected_release_sha=None, expected_task_ids=None):
    allocations = plan["allocations"]
    observed = _chargeable_observations(plan, observed_bytes)
    if (expected_release_sha is None) != (expected_task_ids is None):
        raise ValueError("incomplete release identity")
    if expected_release_sha is None and plan.get("stage") in RECOVERY_SEQUENCE:
        released = _release_bytes(root, plan, digest(encode(plan)))
        expected_release_sha = digest(released)
        expected_task_ids = _release_task_map(json.loads(released), plan)
    files = _ledger_entries(root)
    if files is None:
        return []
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
        _validate_start(initial, plan, [start, end, workers, base_cap])
        if expected_task_ids is not None:
            _check_shard_identity(initial, expected_release_sha, expected_task_ids[start])
        wall = _validated_wall(initial, done, settled)
        report = observed.get(str(start))
        if (not report or not report["final"] or report["exit_code"] != 0
                or report["observed_wall_sec"] > base_cap):
            return []
        charges.append((end - start, workers * math.ceil(max(wall, report["observed_wall_sec"]))))
    # Discard a scan that raced another publication or an interrupted write.
    return charges if files == _ledger_entries(root) else []


# Only the retired v2 cohort qualifies for this one-time exception.
_ACTIVE_CHECKS = ("active_v2_tasks", "active_v2_claims", "active_slurm_jobs")
_CLEARANCE_DIGESTS = ("scheduler_status_sha256", "scheduler_claims_sha256", "squeue_sha256")
_V2_TASK_IDS = tuple(f"t{i}" for i in range(231565, 231573))
_V2_FIT_CHARGES = {"0": 1194, "3": 3273, "6": 1618, "8": 17036}
_FAILED_NOTE = ("observed_wall_sec matches expected timeout cutoff (cap - 15s) within milliseconds; "
                "exact stopping fold unverified without intra-stage log; process cleanup attested "
                "via empty active tasks/claims/squeue and unlocked start-8.json")


def _parent_ledger_files(stage, locks):
    """Read each legacy file once. Keep all live-process checks held through transfer."""
    root = V2_REMOTE / "ledger" / stage
    names = _ledger_entries(root)
    if names is None:
        raise ValueError("interrupted v2 ledger publication")
    files = {}
    claims = {f"claim-{i}" for i in range(stage_counts()[stage])}
    for name in sorted(names):
        path = root / name
        if path.is_symlink():
            raise ValueError("unexpected v2 ledger link")
        if name in claims and path.is_dir() and not any(path.iterdir()):
            continue
        if not path.is_file():
            raise ValueError("unexpected v2 ledger entry")
        if name.startswith("start-"):
            f = locks.enter_context(path.open("rb"))
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"live v2 shard at {name}") from exc
            files[name] = f.read()
        else:
            files[name] = path.read_bytes()
    if names != _ledger_entries(root):
        raise ValueError("v2 ledger changed during termination")
    return files


def _check_scheduler_witness(tasks):
    """Pin each complete scheduler record and its normalized historical fields."""
    witness = design.V2_SCHEDULER_WITNESS
    if not isinstance(tasks, dict) or tasks.keys() != witness.keys():
        raise ValueError("incomplete v2 scheduler witness")
    for tid, expected in witness.items():
        task = tasks[tid]
        if (not isinstance(task, dict)
                or task.get("record_sha256") != design.V2_SCHEDULER_RECORD_SHA256[tid]
                or encode({k: task.get(k) for k in expected}) != encode(expected)):
            raise ValueError(f"v2 scheduler witness mismatch for {tid}")


def _check_process_clearance(clearance):
    if not isinstance(clearance, dict):
        raise ValueError("missing v2 process clearance")
    checked = clearance.get("checked_at")
    if (type(checked) not in (int, float) or not 0 < checked < math.inf
            or checked < max(t["finished_at"] for t in design.V2_SCHEDULER_WITNESS.values())
            or any(clearance.get(key) != [] for key in _ACTIVE_CHECKS)
            or clearance.get("historical_alive_pids_attested_inactive") is not True
            or any(not isinstance(clearance.get(key), str) or not re.fullmatch("[0-9a-fA-F]{64}", clearance[key])
                   for key in _CLEARANCE_DIGESTS)):
        raise ValueError("invalid or stale v2 process clearance")


def _attest_task(task, tid, stage, initial, observed, failed):
    start, end, w, cap = (initial[k] for k in ("start", "end", "workers", "cap_sec"))
    state, status = ("failed", 137) if failed else ("done", 0)
    if not isinstance(task, dict):
        raise ValueError(f"missing scheduler record for {tid}")
    stamps = [task.get(k) for k in ("started_at", "backend_finished_at", "finished_at")]
    if (any(type(t) not in (float, int) or not math.isfinite(t) for t in stamps)
            or not 0 < stamps[0] <= stamps[1] == stamps[2]):
        raise ValueError(f"invalid scheduler clocks for {tid}")
    elapsed = [end_time - stamps[0] for end_time in stamps[1:]]
    # An earlier high-water observation may never be discarded, even when
    # subtraction of two epoch floats incurs a small round-trip error.
    high = observed["observed_wall_sec"]
    if (observed["final"] is not True or observed["exit_code"] != status
            or observed["attested_final_wall_sec"] != high
            or task.get("attested_final_wall_sec", high) != high
            or task.get("observed_wall_sec", high) != high
            or high > cap or any(wall > cap or abs(wall - high) > 1e-6 for wall in elapsed)
            or task["status"] != state or type(task["exit_code"]) is not int
            or task["exit_code"] != status):
        raise ValueError(f"terminal status or wall mismatch for {tid}")
    if (type(task["dispatch_attempt_count"]) is not int or task["dispatch_attempt_count"] != 1
            or type(task["retry_count"]) is not int or task["retry_count"] != 0
            or any(task.get(k) is not None and task[k] is not False
                   for k in ("deferred", "terminal_transition_deferred"))
            or task.get("terminal_transition_deferred_at") is not None
            or task["current_pcpu"] not in (0, None) or task["current_ram_mb"] not in (0, None)):
        raise ValueError(f"unresolved or repeated v2 task {tid}")
    node = initial["node"]
    signature = f"KG_op/BMP/or_upgrade_v2/{stage}/{start}-{end}"
    limits = {"cpu_cores": w, "cpu_parallel_start": start, "cpu_parallel_end": end}
    if (node not in NODES or task.get("node") != node or task.get("id") != tid
            or any(type(task.get(k)) is not int or task[k] != v for k, v in limits.items())
            or any(k in task and task[k] != v for k, v in (("stage", stage), ("start", start), ("end", end)))
            or task.get("signature") != signature or task.get("cwd") != str(V2_REMOTE / "code")):
        raise ValueError(f"wrong scheduler allocation for {tid}")
    pin = initial["admission"]
    wait = task.get("wait_for_files")
    remote = str(V2_REMOTE / "ledger" / stage / "release.ok")
    mirror = f"/{pin}/ledger/{stage}/release.ok"
    if (not isinstance(wait, list) or any(not isinstance(p, str) or not p for p in wait)
            or not any(p == remote or p.endswith(mirror) for p in wait)):
        raise ValueError(f"wrong scheduler release path for {tid}")
    cmd = task.get("cmd")
    argv = shlex.split(cmd) if isinstance(cmd, str) else []
    for flag, value in (("--stage", stage), ("--release", design.V2_RELEASE_SHA256), ("--admission", pin)):
        options = [argv[i:i + 2] for i, arg in enumerate(argv) if arg == flag or arg.startswith(flag + "=")]
        if options != [[flag, value]]:
            raise ValueError(f"missing or contradictory scheduler {flag} for {tid}")
    pids = task.get("alive_pids")
    if not isinstance(pids, list) or not pids or any(type(pid) is not int or pid <= 0 for pid in pids):
        raise ValueError(f"missing historical scheduler PIDs for {tid}")
    fields = ("id", "node", *limits, "signature", "cwd", "cmd", "wait_for_files", "alive_pids",
              "terminal_transition_deferred", "terminal_transition_deferred_at",
              "status", "exit_code", "started_at", "backend_finished_at", "finished_at",
              "dispatch_attempt_count", "retry_count", "deferred", "current_pcpu", "current_ram_mb",
              "lease_slurm_job_id", "log_path", "peak_ram_mb")
    return dict({k: task.get(k) for k in fields}, stage=stage,
                record=task, record_sha256=digest(encode(task)),
                start=start, end=end, workers=w, cap_sec=cap, final=True, observed_wall_sec=high,
                attested_final_wall_sec=observed["attested_final_wall_sec"], backend_wall_sec=elapsed[0])


def _audit_parent_stage(stage, files, attestation, spent, prior):
    train = stage == STAGES[0]
    geometry = ([[a, a + 150, 38] for a in range(0, 600, 150)] if train else
                [[0, 3, 3], [3, 6, 3], [6, 8, 2], [8, 10, 2]])
    plan = _plan(dict(stage=stage, release=design.V2_RELEASE_SHA256, prior=prior,
                      spent_sec=spent, n_target=48, total=stage_counts()[stage], max_workers=None),
                 geometry, legacy=True)
    release = _parse_observations(files["release.ok"])
    _validate_release(release, plan, digest(files["admission.json"]))
    if (files["admission.json"] != encode(plan)
            or tuple(release["task_ids"]) != (_V2_TASK_IDS[:4] if train else _V2_TASK_IDS[4:])
            or attestation["mirror_release_ok_sha256"][stage] != digest(files["release.ok"])):
        raise ValueError("v2 admission or controller mirror changed")
    raw = _parse_observations(files["observed-wall.json"])
    if (set(raw) != {str(a) for a, _, _ in geometry}
            or any("attested_final_wall_sec" not in r for r in raw.values())):
        raise ValueError("missing final attestation or unadmitted v2 observation")
    reports = _observations(plan, raw, stored=True)
    summaries, charges = {}, {}
    for tid, allocation in zip(release["task_ids"], plan["allocations"], strict=True):
        start, _, w, cap = allocation
        failed = not train and start == 8
        initial = json.loads(files[f"start-{start}.json"])
        _validate_start(initial, plan, allocation)
        report = reports[str(start)]
        task = _attest_task(attestation["tasks"][tid], tid, stage, initial, report, failed)
        done, settled = f"done-{start}.json", f"settled-{start}.json"
        if failed:
            if tid != "t231572" or done in files or settled in files or cap != 8518:
                raise ValueError("contradictory evidence for failed shard 8")
            task.update(missing_markers_due_to_failure=[done, settled], forensic_note=_FAILED_NOTE)
            charge = w * cap
        else:
            wall = _validated_wall(initial, json.loads(files[done]), json.loads(files[settled]))
            task["settled_wall_sec"] = wall
            charge = w * math.ceil(max(wall, report["observed_wall_sec"]))
        summaries[tid] = dict(task, charge_sec=charge, mode="failed_full_cap" if failed else "succeeded_exact")
        charges[str(start)] = charge
    if train:
        expected = dict(stage=stage, n_target=48, prior=None, release=design.V2_RELEASE_SHA256,
                        seal=design.V2_TRAIN_SEAL_RAW_SHA256, spent_sec=sum(charges.values()),
                        observed_wall_sha256=digest(files["observed-wall.json"]))
        if (files["settlement.json"] != encode(expected)
                or expected["spent_sec"] != design.V2_EXPECTED_TRAIN_SPENT_SEC):
            raise ValueError("invalid v2 training settlement")
    elif "settlement.json" in files:
        raise ValueError("v2 fit cannot have a successful settlement")
    return summaries, charges, reservation_upper(plan["allocations"])


def _termination_breakdown(files, attestation, clearance):
    """Rebuild every charge and task from the independently pinned parent ledger."""
    if (not isinstance(attestation, dict)
            or set(attestation) != {*_ACTIVE_CHECKS, "tasks", "mirror_release_ok_sha256"}
            or any(attestation[key] != [] for key in _ACTIVE_CHECKS)
            or not isinstance(attestation["tasks"], dict)
            or set(attestation["tasks"]) != set(_V2_TASK_IDS)
            or not isinstance(attestation["mirror_release_ok_sha256"], dict)
            or set(attestation["mirror_release_ok_sha256"]) != set(STAGES[:2])):
        raise ValueError("missing scheduler evidence or active v2 work")
    hashes = {f"{s}/{name}": digest(data) for s, records in files.items() for name, data in records.items()}
    if set(files) != set(STAGES[:2]) or digest(encode(hashes)) != design.V2_LEDGER_WITNESS_SHA256:
        raise ValueError("v2 ledger differs from post-halt witness")
    training, train_charges, _ = _audit_parent_stage(STAGES[0], files[STAGES[0]], attestation, 0, None)
    train_spent = sum(train_charges.values())
    fits, fit_charges, fit_reservation = _audit_parent_stage(
        STAGES[1], files[STAGES[1]], attestation, train_spent, digest(files[STAGES[0]]["settlement.json"]))
    tasks = {**training, **fits}
    _check_scheduler_witness(tasks)
    _check_process_clearance(clearance)
    carried = train_spent + sum(fit_charges.values())
    reserved = train_spent + fit_reservation
    released, remaining = reserved - carried, BUDGET_SEC - carried
    if (fit_charges != _V2_FIT_CHARGES
            or carried != design.V2_EXPECTED_CARRIED_SPENT_SEC or reserved != design.V2_EXPECTED_RESERVED_SEC
            or released != design.V2_EXPECTED_RELEASED_RESERVATION_SEC or remaining != 62061
            or check_budget_invariant(carried, 0, 0) != carried):
        raise ValueError("v2 termination budget mismatch")
    fit_rows = {str(task["start"]): {k: task[k] for k in ("charge_sec", "mode", "exit_code")}
                for task in fits.values()}
    return dict(v2_ledger_digests=hashes, v2_ledger_witness_sha256=design.V2_LEDGER_WITNESS_SHA256,
                scheduler_attestation_summary=dict(attestation, tasks=tasks), process_clearance=clearance,
                train_spent_sec=train_spent, fit_shard_charges=fit_rows, carried_spent_sec=carried,
                v2_prior_reserved_sec=reserved, released_unconsumed_reservation_sec=released,
                remaining_budget_sec=remaining, witness_snapshot_sha256=design.V2_FORENSIC_WITNESS_SHA256)


def _verify_v21_voucher(voucher):
    """Replay the original eight scheduler records and 29 ledger records offline."""
    try:
        summary = voucher["scheduler_attestation_summary"]
        _check_scheduler_witness(summary["tasks"])
        # Rebuild all summary fields from the pinned originals, including those
        # outside the normalized witness (e.g. lease and peak memory).
        scheduler_records = {tid: task["record"] for tid, task in summary["tasks"].items()}
        files = {s: {name: encode(record) for name, record in records.items()}
                 for s, records in voucher["v2_ledger_records"].items()}
        expected = _termination_breakdown(files, dict(summary, tasks=scheduler_records),
                                          voucher["process_clearance"])
        if encode(expected) != encode({k: voucher[k] for k in expected}):
            raise ValueError("inconsistent v2 termination breakdown")
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("incomplete v2 termination breakdown") from exc


def _termination_voucher(attestation, pin, locks):
    from experiments import run_or_upgrade_suite as suite
    if not isinstance(attestation, dict):
        raise ValueError("missing v2 scheduler attestation")
    code, ledger = V2_REMOTE / "code", V2_REMOTE / "ledger"
    release = _verify_archive(code, design.V2_RELEASE_SHA256)
    if release["commit"] != design.V2_PARENT_COMMIT or suite._code_hash(code) != design.V2_CODE_HASH:
        raise ValueError("v2 parent version mismatch")
    if (ledger.is_symlink() or code.is_symlink() or any(p.is_symlink() for p in ledger.iterdir())
            or {p.name for p in ledger.iterdir()} - {".ledger.lock"} != set(STAGES[:2])):
        raise ValueError("unexpected v2 ledger layout")
    if (ledger / ".ledger.lock").exists():
        lock = locks.enter_context((ledger / ".ledger.lock").open("rb"))
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    files = {s: _parent_ledger_files(s, locks) for s in STAGES[:2]}
    summary = attestation.copy()
    clearance = summary.pop("process_clearance", None)
    breakdown = _termination_breakdown(files, summary, clearance)
    records = {s: {name: _parse_observations(data) for name, data in entries.items()}
               for s, entries in files.items()}
    body = dict(schema="or_upgrade_v2_termination_voucher_v1", parent_retired=True,
                parent_root=str(V2_REMOTE), parent_commit=design.V2_PARENT_COMMIT,
                parent_release_sha256=design.V2_RELEASE_SHA256, parent_code_hash=design.V2_CODE_HASH,
                child_root=str(REMOTE), child_release_sha256=pin, child_code_hash=suite._code_hash(),
                v2_ledger_records=records, **breakdown)
    return encode(dict(body, sha256=suite.digest(body)))


def _transfer_path():
    return BUDGET_REGISTRY / f"transfer_{digest(str(V2_REMOTE).encode())[:16]}.json"


def _check_transfer(raw):
    transfer = _transfer_path()
    for path in BUDGET_REGISTRY.glob("transfer_*.json"):
        data = path.read_bytes()
        if path == transfer:
            if path.is_symlink() or data != raw:
                raise ValueError("parent cohort already transferred or conflicting transfer")
            continue
        record = _parse_observations(data)
        if (record.get("parent_root") == str(V2_REMOTE)
                or record.get("parent_release_sha256") == design.V2_RELEASE_SHA256):
            raise ValueError("parent cohort already transferred or conflicting transfer")


def _check_transfer_destinations(raw):
    transfer, local = _transfer_path(), LEDGER / VOUCHER_NAME
    if ({p.name for p in LEDGER.iterdir()} - {".ledger.lock", local.name, local.with_suffix(".partial").name}
            or set(BUDGET_REGISTRY.glob("*.partial")) - {transfer.with_suffix(".partial")}):
        raise ValueError("child ledger already active or incomplete transfer")
    _check_transfer(raw)
    _check_publication(transfer, raw)
    _check_publication(local, raw)


def terminate_v2_and_import(attestation, child_release_pin):
    """Hold the read-only parent locks through verification and the entire commit."""
    from experiments import run_or_upgrade_suite as suite
    for path in (REMOTE, CODE, OUT, LEDGER, BUDGET_REGISTRY):
        if path.resolve().is_relative_to(V2_REMOTE.resolve()) or path.is_symlink():
            raise ValueError("recovery paths must be isolated from the parent")
    with ExitStack() as locks:
        try:
            # Phase 1 creates neither the registry nor any child file (even lock files).
            raw = _termination_voucher(attestation, child_release_pin, locks)
            voucher = suite._checked_record(raw)
            _verify_v21_voucher(voucher)
            _check_transfer_destinations(raw)
            _verify_archive(CODE, child_release_pin)
            if suite._code_hash(CODE) != suite._code_hash():
                raise ValueError("child code hash mismatch")
            verified = suite.verify_v2_import_readonly(V2_REMOTE / "out", raw, OUT, child_release_pin)

            # Phase 2 serializes transfers and rechecks destinations after acquiring both locks.
            BUDGET_REGISTRY.mkdir(parents=True, exist_ok=True)
            registry = locks.enter_context(_lock_file(BUDGET_REGISTRY / ".registry.lock"))
            fcntl.flock(registry, fcntl.LOCK_EX)
            locks.enter_context(_ledger_lock(exclusive=True))
            _check_transfer_destinations(raw)
            _save_idempotent(_transfer_path(), raw)
            _save_idempotent(LEDGER / VOUCHER_NAME, raw)
            suite._commit_v2_import(V2_REMOTE / "out", OUT, verified)
            manifest, _ = _verify_inheritance(child_release_pin, raw)
        except (KeyError, TypeError, OSError, OverflowError) as exc:
            raise ValueError("incomplete or invalid v2 termination evidence") from exc
        return dict(termination_voucher_sha256=digest(raw), import_manifest_sha256=manifest["sha256"],
                    child_release_sha256=child_release_pin, child_code_hash=voucher["child_code_hash"],
                    carried_spent_sec=voucher["carried_spent_sec"], remaining_budget_sec=voucher["remaining_budget_sec"],
                    released_unconsumed_reservation_sec=voucher["released_unconsumed_reservation_sec"])


def _verify_inheritance(pin, raw):
    from experiments import run_or_upgrade_suite as suite
    voucher = _parse_observations(raw)
    _verify_v21_voucher(voucher)
    signature = voucher.pop("sha256", None)
    if (signature != suite.digest(voucher) or voucher.get("schema") != "or_upgrade_v2_termination_voucher_v1"
            or voucher.get("parent_retired") is not True or voucher.get("parent_root") != str(V2_REMOTE)
            or voucher.get("parent_release_sha256") != design.V2_RELEASE_SHA256
            or voucher.get("parent_code_hash") != design.V2_CODE_HASH
            or voucher.get("parent_commit") != design.V2_PARENT_COMMIT
            or voucher.get("child_root") != str(REMOTE) or voucher.get("child_release_sha256") != pin
            or voucher.get("child_code_hash") != suite._code_hash()
            or not _transfer_path().is_file() or _transfer_path().read_bytes() != raw
            or (LEDGER / VOUCHER_NAME).is_symlink() or (LEDGER / VOUCHER_NAME).read_bytes() != raw
            or any(BUDGET_REGISTRY.glob("*.partial")) or any(LEDGER.glob("*.partial"))
            or any(OUT.glob("*.partial"))):
        raise ValueError("invalid parent termination voucher or registry transfer")
    _check_transfer(raw)
    manifest, train = suite._recovery_inputs(OUT)
    if (manifest.get("termination_voucher_sha256") != digest(raw)
            or manifest.get("child_release_sha256") != pin
            or manifest.get("child_code_hash") != voucher.get("child_code_hash")):
        raise ValueError("invalid v2 import manifest binding")
    return manifest, train


def finish(args):
    from experiments import run_or_upgrade_suite as suite
    stage = LEDGER / args.stage
    with _ledger_lock(exclusive=True):
        # A later rejection must never discard a scheduler charge or failed exit.
        with ExitStack() as intake:
            plan = check_admission(args, defer_until=intake)
            observed_bytes = _observation_snapshot(stage, plan, getattr(args, "observed_wall_sec", None))
        # Keep the single locked read and detect replacement or modification
        # of the published observations before the logical seal is linked.
        path = stage / "observed-wall.json"
        version = path.stat() if path.is_file() else None
        token = suite._settlement_snapshot.set((stage, observed_bytes, version))
        try:
            _settle(stage, args, plan, observed_bytes)
        finally:
            suite._settlement_snapshot.reset(token)


def _settled_spend(stage, plan, observed_bytes, *, expected_release_sha=None, expected_task_ids=None):
    charges = _charges(stage, plan, observed_bytes, expected_release_sha=expected_release_sha,
                       expected_task_ids=expected_task_ids)
    if sum(k for k, _ in charges) != plan["total"]:
        raise ValueError("incomplete, unconfirmed or over-budget batch")
    return check_budget_invariant(plan["spent_sec"] + sum(c for _, c in charges), 0, 0)


def _settle(stage, args, plan, observed_bytes):
    admission_pin = digest(encode(plan))
    try:
        released = _release_bytes(stage, plan, admission_pin)
    except ValueError:
        # An aborted submission can incur startup charges without a release.
        _chargeable_observations(plan, observed_bytes)
        raise
    spent = _settled_spend(stage, plan, observed_bytes, **_release_identity(released, plan))
    path = stage / "settlement.json"
    logical = STAGES[1] if args.stage == RECOVERY_STAGE else args.stage
    seal_path = OUT / f"{logical}.json"
    if path.exists():
        existing = path.read_bytes()
        try:
            sealed = seal_path.read_bytes()
            seal = json.loads(sealed)
        except (FileNotFoundError, ValueError) as exc:
            raise ValueError("changed settlement") from exc
        if (not isinstance(seal, dict) or seal.get("stage") != logical
                or seal.get("micro") is not False or seal.get("spent_sec") != spent
                or "n_target" not in seal):
            raise ValueError("changed settlement")
    else:
        from experiments import run_or_upgrade_suite as suite
        existing = None
        with suite.dispatcher_execution_context(
                OUT, stage=args.stage, ledger_root=LEDGER, admission_pin=admission_pin,
                release_ok_sha256=digest(released), action="finish_stage", expected_spent_sec=spent):
            seal = suite.finish_stage(OUT, args.stage, spent)
        sealed = seal_path.read_bytes()
    targets = seal["n_target"]
    record = dict(stage=args.stage, release=args.release, prior=plan["prior"],
                  n_target=targets, spent_sec=spent, release_ok_sha256=digest(released),
                  observed_wall_sha256=digest(observed_bytes), seal=digest(sealed))
    if args.stage == RECOVERY_STAGE:
        record["logical_stage"] = logical
    if existing is not None and existing != encode(record):
        raise ValueError("changed settlement")
    if (seal["spent_sec"] != spent or targets not in (0, 32, 48) or
            (args.stage != "stage2-seal" and targets != plan["n_target"])):
        raise ValueError("unexpected stage decision")
    if _ledger_entries(stage) is None:
        raise ValueError("pending settlement update")
    if _release_bytes(stage, plan, admission_pin) != released:
        raise ValueError("changed settlement release")
    if existing is None:
        save(path, record)
        if path.read_bytes() != encode(record) or _ledger_entries(stage) is None:
            raise ValueError("changed or pending settlement")
    print(encode(record).decode())


def _check_item_allocation(directory, plan, shard, family, index, *, release_ok_sha256=None):
    """Only the supervisor holding this shard's start lock can fund the item."""
    items = design.stage_items(plan["stage"], plan["n_target"])
    geometry = plan["geometry"]
    if (not isinstance(shard, (list, tuple)) or any(type(x) is not int for x in shard)
            or list(shard) not in geometry or type(index) is not int
            or (family, index) not in items[shard[0]:shard[1]]):
        raise ValueError("item outside authorized dispatcher shard")
    start = directory / f"start-{shard[0]}.json"
    if (start.is_symlink() or not start.is_file()
            or (directory / f"done-{shard[0]}.json").exists()):
        raise ValueError("missing active dispatcher allocation")
    with start.open("rb") as f:
        allocation = plan["allocations"][geometry.index(list(shard))]
        if allocation[:3] != list(shard):
            raise ValueError("mismatched dispatcher allocation")
        initial = json.load(f)
        _validate_start(initial, plan, allocation)
        released = _release_bytes(directory, plan, initial["admission"])
        current_release_sha = digest(released)
        if release_ok_sha256 is not None and current_release_sha != release_ok_sha256:
            raise ValueError("changed dispatcher release")
        task_id = _release_task_map(json.loads(released), plan)[shard[0]]
        _check_shard_identity(initial, current_release_sha, task_id)
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return
    raise ValueError("inactive dispatcher allocation")


def _run_item(stage, family, index, admission_pin, release_ok_sha256, shard):
    # Leave model payloads, traces and audit vectors in their server checkpoints.
    from experiments import run_or_upgrade_suite as suite
    with suite.dispatcher_execution_context(
            OUT, stage=stage, ledger_root=LEDGER, admission_pin=admission_pin,
            release_ok_sha256=release_ok_sha256, action="run_item",
            shard=shard, family=family, item_idx=index):
        suite.run_item(OUT, stage, family, index)


def _expire_pool(signum, frame):
    try:
        os.killpg(0, signal.SIGKILL)
    finally:
        os._exit(124)


def _parent_death(expected_ppid, signum):
    libc = ctypes.CDLL(None, use_errno=True)
    PR_SET_PDEATHSIG = 1
    if libc.prctl(PR_SET_PDEATHSIG, signum, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG failed")
    if os.getppid() != expected_ppid:
        os._exit(124)


def _arm_child(expected_ppid, pgid, began, child_deadline_sec):
    _parent_death(expected_ppid, signal.SIGKILL)
    if os.getpgrp() != pgid or os.getpgid(expected_ppid) != pgid:
        raise ValueError("child left the supervisor process group")
    signal.signal(signal.SIGALRM, _expire_pool)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    # Count all startup, including spawn and imports, against one clock.
    left = began + child_deadline_sec - time.monotonic()
    if not 0 < left <= child_deadline_sec:
        _expire_pool(None, None)
    signal.setitimer(signal.ITIMER_REAL, left)


def _init_worker(pool_pid, began, child_deadline_sec):
    _arm_child(pool_pid, os.getpgrp(), began, child_deadline_sec)


def run_pool(args, plan):
    import multiprocessing
    from experiments.or_upgrade_design import stage_items
    items = stage_items(args.stage, plan["n_target"])
    if len(items) != plan["total"] or len(set(items)) != len(items):
        raise ValueError("invalid item schedule")
    shard = (args.start, args.end, args.workers)
    jobs = [(args.stage, *item, args.admission, args.release_ok_sha256, shard)
            for item in items[args.start:args.end]]
    initargs = (os.getpid(), args.shard_began, args.child_deadline_sec)
    with multiprocessing.get_context("spawn").Pool(
            args.workers, initializer=_init_worker, initargs=initargs) as pool:
        pool.starmap(_run_item, jobs, chunksize=1)


def _guard_pool():
    """Stand between timeout and the pool without creating another process group.

    GNU timeout 8.32 stops waiting for --kill-after when its direct child
    exits. Kill the whole owned group on TERM before that can happen.
    """
    outer, shard_pid, deadline = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    pgid = os.getpgrp()
    if pgid != (outer or os.getppid()) or not os.path.samefile(f"/proc/{pgid}/exe", "/usr/bin/timeout"):
        raise ValueError("missing timeout group")
    signal.signal(signal.SIGTERM, _expire_pool)
    signal.signal(signal.SIGALRM, _expire_pool)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGALRM})
    _parent_death(shard_pid if outer else pgid, signal.SIGTERM)
    # Adopt ordinary grandchildren if their parent exits first, including
    # multiprocessing's resource tracker. Do not report success with live orphans.
    PR_SET_CHILD_SUBREAPER = 36
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER failed")
    left = deadline - time.monotonic()
    if left <= 0:
        _expire_pool(None, None)
    signal.setitimer(signal.ITIMER_REAL, left)
    status = subprocess.call([*sys.argv[4:], "--expected-ppid", str(os.getpid()),
                              "--expected-pgid", str(pgid)])
    if status:
        _expire_pool(None, None)
    while True:
        try:
            os.wait()
        except ChildProcessError:
            return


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
    child_deadline_sec = row["cap_sec"] - SUPERVISOR_SLACK_SEC
    deadline = began + child_deadline_sec
    left = deadline - time.monotonic()
    if left < .001:
        raise TimeoutError("allocation exhausted before pool start")
    outer = int(os.environ.get("OR_TIMEOUT_PID", "0"))
    if outer and (outer != os.getppid() or outer != os.getpgrp()
                  or not os.path.samefile(f"/proc/{outer}/exe", "/usr/bin/timeout")):
        raise ValueError("shard left the timeout group")
    parent = os.getpid()
    guard = [sys.executable, "-B", "-c",
             "from experiments.dispatch_or_upgrade_cluster import _guard_pool; _guard_pool()",
             str(outer), str(parent), str(deadline), *cmd, "--pool", "--shard-began", str(began),
             "--child-deadline-sec", str(child_deadline_sec)]
    if not outer:
        # A second non-foreground timeout would split the cluster process group.
        guard = ["/usr/bin/timeout", "--kill-after=1", "-s", "TERM", f"{left:.3f}", *guard]
    proc = subprocess.Popen(guard, preexec_fn=lambda: _parent_death(parent, signal.SIGTERM))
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
            try:
                os.killpg(outer or proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def _publish_shard(path, began, row, arm=None):
    """Keep the reservation through both durable closes and the final clock check."""
    row["reaped_sec"] = time.monotonic() - began
    row["reaped_wall_sec"] = row["reaped_sec"] + SUPERVISOR_SLACK_SEC
    row["success"] &= row["reaped_wall_sec"] <= row["cap_sec"]
    if arm is not None:
        # Bound even interpreter teardown by the wall we are about to charge.
        arm(began, min(row["cap_sec"], row["reaped_wall_sec"]) - LAUNCH_BOOKKEEPING_SLACK_SEC)
    settled = path.with_name(f"settled-{row['start']}.json")
    pending = path.with_name(f"publishing-{row['start']}.partial")
    try:
        save(path, row)
        with path.open("r+b") as record:
            fcntl.flock(record, fcntl.LOCK_EX)
            os.fsync(record.fileno())
        elapsed = time.monotonic() - began
        if elapsed + LAUNCH_BOOKKEEPING_SLACK_SEC > row["cap_sec"]:
            raise TimeoutError("shard completion exceeded reservation")
        if not row["success"]:
            return
        row.update(settled_wall_sec=elapsed, wall_sec=max(row["reaped_wall_sec"], elapsed))
        # This marker survives a crash even after save() has linked the
        # settlement and removed its own temporary file.
        os.link(path, pending)
        save(settled, row)
        print(encode(row).decode(), flush=True)
        if time.monotonic() - began + LAUNCH_BOOKKEEPING_SLACK_SEC > row["wall_sec"]:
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
    args.release_ok_sha256 = _check_release(args, plan)
    slots = scheduler_slots(args.stage, plan["n_target"], plan.get("max_workers"))
    first, last, workers = [int(os.environ["SCHEDULEURM_CPU_" + key])
                            for key in ("SHARD_START", "SHARD_END", "WORKERS")]
    if (not 0 <= first < last <= slots or
            coords != [first * plan["total"] // slots, last * plan["total"] // slots, workers]):
        raise ValueError("allocation mismatch")
    if (not args.admission or coords not in plan["geometry"] or
            args.allocation_plan != plan["allocations"]):
        raise ValueError("shard differs from approved allocation")
    released = (LEDGER / args.stage / "release.ok").read_bytes()
    if digest(released) != args.release_ok_sha256:
        raise ValueError("changed dispatcher release")
    expected_task_id = _release_task_map(json.loads(released), plan)[args.start]
    if os.environ.get("SCHEDULEURM_TASK_ID") != expected_task_id:
        raise ValueError("task identity mismatch")
    args.task_id = expected_task_id
    return plan, node


def shard(args, began):
    if args.pool:
        _arm_child(args.expected_ppid, args.expected_pgid, args.shard_began, args.child_deadline_sec)
        caps = {(a, b, w): cap for a, b, w, cap in args.allocation_plan}
        cap = caps[args.start, args.end, args.workers]
        if not 0 < args.child_deadline_sec <= cap - SUPERVISOR_SLACK_SEC:
            raise ValueError("invalid pool deadline")
        plan, _ = _check_allocation(args)
        initial = json.loads((LEDGER / args.stage / f"start-{args.start}.json").read_bytes())
        _check_shard_identity(initial, args.release_ok_sha256, args.task_id)
        run_pool(args, plan)
        return

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    began = _allocation_began(began)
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
        row["cap_sec"] = base_cap
        hard_wall = base_cap - LAUNCH_BOOKKEEPING_SLACK_SEC
        if base_cap < MIN_CAP_SEC or hard_wall - (time.monotonic() - began) <= 1:
            raise SystemExit(124)
        _arm_parent_deadline(began, hard_wall)
        signal.signal(signal.SIGTERM, terminate)
        _, row["node"] = _check_allocation(args)
        row.update(release_ok_sha256=args.release_ok_sha256, task_id=args.task_id)
        start = stage / f"start-{args.start}.json"
        save(start, row)
        _hold_until_exit(start)
    except BaseException as exc:
        if isinstance(exc, SystemExit) and exc.code == 124:
            # A depleted allocation cannot afford even a ledger write.
            raise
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
    for name in ("dry-run", "sync", "submit", "finish", "terminate-v2-and-import"):
        actions.add_argument("--" + name, action="store_true")
    for name in ("verify", "init-v2-1", "stage-inputs", "admit", "release-submit", "abort-submit", "settle", "shard"):
        actions.add_argument("--" + name, action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stage", choices=RECOVERY_SEQUENCE)
    parser.add_argument("--attestation", type=Path, help="v2 terminal scheduler evidence for one-time import")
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
    parser.add_argument("--submission", type=json.loads, help=argparse.SUPPRESS)
    for name in ("start", "end", "workers"):
        parser.add_argument("--" + name, type=int, help=argparse.SUPPRESS)
    parser.add_argument("--pool", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--expected-ppid", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--expected-pgid", type=int, help=argparse.SUPPRESS)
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
    if args.terminate_v2_and_import != (args.attestation is not None):
        parser.error("--terminate-v2-and-import requires --attestation PATH")
    if (args.terminate_v2_and_import or args.init_v2_1) and args.stage:
        parser.error("termination is a cohort action")
    if args.dry_run:
        targets = args.n_target or 48
        stages = [args.stage] if args.stage else RECOVERY_SEQUENCE
        if args.max_pool_workers and args.max_pool_workers > TARGET_MAX_POOL_WORKERS:
            parser.error("v2.1 target pools are capped at 16")
        caps = target_workers(targets, args.max_pool_workers or TARGET_MAX_POOL_WORKERS)
        spent = design.V2_EXPECTED_CARRIED_SPENT_SEC if args.spent_sec is None else args.spent_sec
        planners, commands, counts = {}, {}, {}
        for stage in stages:
            total = dispatch_stage_count(stage, targets)
            slots = scheduler_slots(stage, targets, caps)
            counts[stage] = dict(items=total, slots=slots)
            # One illustrative worker unless a scientific partition was supplied.
            geometry = [[0, total, 1]] if args.geometry is None else args.geometry
            allocations = allocation_plan(spent, total, geometry, stage=stage,
                                          n_target=targets, max_workers=caps)
            planners[stage] = cpu_plan_command(slots)
            commands[stage] = batch_command(stage, targets, "RELEASE_SHA256",
                                            "ADMISSION_SHA256", allocations, slots=slots)
        print(json.dumps(dict(dry_run=True, budget_core_hours=28.0,
              nodes=NODES, vram=0, n_target=targets, sync=sync_command("RELEASE_SHA256"),
              route="v2.1-Single", illustrative_spent_sec=spent, counts=counts,
              init=transport(remote_command("--init-v2-1", "RELEASE_SHA256")),
              max_workers=caps, planners=planners, commands=commands), indent=2))
        return
    if any(v is not None for v in (args.n_target, args.spent_sec, args.max_pool_workers)):
        parser.error("formal telemetry and target count are read from sealed records")
    if args.terminate_v2_and_import:
        _, pin = release_archive()
        attestation = _parse_observations(args.attestation.read_bytes())
        subprocess.run(transport(remote_command("--init-v2-1", pin)), input=encode(attestation), check=True)
        return
    if not (args.stage or args.sync or args.verify or args.init_v2_1):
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
    if args.init_v2_1:
        receipt = terminate_v2_and_import(_parse_observations(sys.stdin.read()), args.release)
        print(encode(receipt).decode())
    elif args.stage_inputs:
        print(encode(_stage_inputs(args.stage, args.release)).decode())
    elif args.admit:
        plan = admit_stage(args.stage, args.release, args.geometry, args.admission)
        print(encode(plan).decode())
    elif args.release_submit or args.abort_submit:
        _record_submission(args)
    elif args.settle:
        finish(args)
    else:
        print(args.release)


if __name__ == "__main__":
    main()
