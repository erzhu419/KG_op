#!/usr/bin/env python3
"""Prospective Study 2 worker.

Prepare freezes calibration, folds, models and objective choices before any
target evaluations. OPF replay blocks keep every paired arm together. Reduce
authenticates each block and restores whole tasks in canonical order. Only
custody receipts depend on output path, block size and shard count.
"""
import argparse
from datetime import datetime
import errno
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from study2_is import MANIFEST_SHA, study2_source_provenance
from study2_is import adaptive_cv, angle_sweep, domains, loao_v3, scoring_v3 as score

MANIFEST = ROOT / "manifests" / "protocol_manifest_study2_v3_0a.json"
RESERVATION = MANIFEST.parent / ".study2_v3_0a_live_reservation.json"
CASE57 = ROOT.parent / "data" / "pglib_opf_case57_ieee.m"
GROUPS = ("scalar", "rs", "shift", "angle", "null")
PROBS = (.005, .01, .02)
_NO_DIGEST = object()


def _numpy(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def encode(doc):
    return json.dumps(doc, default=_numpy, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, digest=_NO_DIGEST):
    if path.is_symlink() or path.resolve() != path.absolute():
        raise PermissionError("Redirected evidence")
    data = path.read_bytes()
    if digest is not _NO_DIGEST and sha(data) != digest:
        raise PermissionError(f"Evidence mismatch for {path.name}")
    doc = json.loads(data)
    if digest != MANIFEST_SHA and encode(doc) != data:
        raise PermissionError("Noncanonical receipt or duplicate keys")
    return doc


def publish(path, doc):
    """Durable, atomic, no-clobber publication even for racing workers."""
    data = encode(doc)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.fchmod(tmp.fileno(), 0o444)
            os.fsync(tmp.fileno())
            os.link(tmp.name, path)
        finally:
            os.unlink(tmp.name)
    try:
        fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.EBADF, errno.ENOSYS,
                             getattr(errno, "EOPNOTSUPP", errno.EINVAL)):
            raise
    return sha(data)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rehearsal", "live"), required=True)
    parser.add_argument("--stage", choices=("prepare", "shard", "reduce"), required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--opf-replay-block-size", type=int, default=16,
                        help="Maximum paired replays per OPF work item")
    parser.add_argument("--case-path", type=Path, default=CASE57)
    parser.add_argument("--acquisition-receipt", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--rehearsal-summary", type=Path)
    args = parser.parse_args(argv)
    if not 0 <= args.shard_index < args.num_shards or (args.stage != "shard" and args.shard_index):
        parser.error("Invalid zero-based shard index")
    if args.opf_replay_block_size < 1:
        parser.error("--opf-replay-block-size must be positive")
    if args.mode == "live" and not args.acquisition_receipt:
        parser.error("Live mode requires an independent --acquisition-receipt")
    if args.mode == "live" and not args.rehearsal_summary:
        parser.error("Live mode requires the completed --rehearsal-summary")
    return args


def configuration(manifest, mode, mini):
    if mode not in ("rehearsal", "live") or (mini and mode != "rehearsal"):
        raise PermissionError("Fixture cannot be used for live execution")
    seeds = {k: manifest["seeds"][f"{mode}_{k}_seed"]
             for k in ("master", "calibration", "archive", "target", "angle")}
    reps = {k: manifest["replays"][f"{mode}_{k}"] for k in
            ("scalar", "rs", "angle", "exact_null_uncond", "exact_null_strat_per_k", "reference_bank")}
    reps["shift"] = reps["scalar"]
    if mini:
        reps = {k: 2 for k in reps}
        reps["reference_bank"] = 32
    domains_spec = manifest["domains_and_regimes"]
    draws = {r: domains_spec["2A_case200_activ" if r != score.SUPPLY else r]["calibration_draws_per_day"]
             for r in score.REGIMES}
    return dict(mode=mode, mini=mini, seeds=seeds, replays=reps, manifest_sha256=MANIFEST_SHA,
                calibration_draws_per_day=draws,
                budgets=[256] if mini else manifest["budgets"], bootstraps=16 if mini else 2000,
                comparators=manifest["comparators"], provenance=study2_source_provenance())


def work_plan(cfg):
    """Each outage and reversal is paired with its twelve scalar profiles."""
    keys = []
    for regime in score.REGIMES:
        sizes = dict(scalar=12, rs=0 if regime == score.COMMON else 48 if regime == score.SUPPLY else 24,
                     shift=0 if regime == score.COMMON else 12,
                     angle=32 if regime == score.SUPPLY else 0, null=len(PROBS))
        for group, count in sizes.items():
            keys.extend((regime, group, i) for i in range(min(1, count) if cfg["mini"] else count))
    return keys


def _arms(cfg, group):
    if group in ("angle", "shift"):
        return score.SAFETY
    if group == "scalar":
        return score.SCALAR
    return tuple(a for a in cfg["comparators"] if a not in ("v3_decoupled", score.ARCHIVE)) + (
        score.SEVERITY, score.ARCHIVE)


def _call_budget(cfg, group):
    """Nominal simulator calls for one bank and one paired replay."""
    rs = group == "rs"
    policies = 6 if rs else 1
    arms = len(_arms(cfg, group)) - int(rs)  # archive-only uses zero target calls
    budget = 256 if rs else sum(cfg["budgets"])
    angles = len(angle_sweep.ANGLES) if group == "angle" else 1
    return cfg["replays"]["reference_bank"] * policies, budget * arms * policies * angles


def _shard_plan(cfg, count, block_size):
    """Partition [start, stop) without using outcomes or timing information.

    Level the cumulative OPF call count after each class, starting with
    common days. Charge the bank only to block zero. Smaller final blocks
    fill gaps left by indivisible replays and banks on large allocations.
    """
    if min(count, block_size) < 1:
        raise ValueError("Expected positive shard count and replay block size")
    keys, reps = work_plan(cfg), cfg["replays"]
    shards = [[] for _ in range(count)]
    loads = [(0, i) for i in range(count)]
    for regime, group in ((score.COMMON, "scalar"), (score.RARE, "rs"),
                          (score.RARE, "scalar"), (score.RARE, "shift")):
        pending = [(k, 0) for k in keys if k[:2] == (regime, group)]
        bank, per_replay = _call_budget(cfg, group)
        target = (sum(load for load, _ in loads)
                  + len(pending) * (bank + reps[group] * per_replay)) / count
        # Schedule all reference-bearing blocks before continuations.
        while pending:
            remaining = []
            for key, start in pending:
                load, i = heapq.heappop(loads)
                if start == 0:
                    load += bank
                room = max(1, int((target - load) / per_replay))
                stop = min(reps[group], start + min(room, block_size))
                shards[i].append((*key, start, stop))
                heapq.heappush(loads, (load + (stop - start) * per_replay, i))
                if stop < reps[group]:
                    remaining.append((key, stop))
            pending = remaining

    # Place longer vectorized tasks first on the least loaded workers.
    # Bound synthetic work by three routes, two active, up to four strata.
    costs = {"null": sum(cfg["budgets"]) * (
        3 * reps["exact_null_uncond"] + 8 * reps["exact_null_strat_per_k"])}
    for group in ("scalar", "rs", "shift", "angle"):
        bank, per_replay = _call_budget(cfg, group)
        costs[group] = bank + reps[group] * per_replay
    other = [k for k in keys if k[0] == score.SUPPLY or k[1] == "null"]
    for key in sorted(other, key=lambda k: -costs[k[1]]):
        load, i = heapq.heappop(loads)
        shards[i].append((*key, 0, reps.get(key[1], 0)))
        heapq.heappush(loads, (load + costs[key[1]], i))
    return shards


def _qualified_calibration(cal, regime, cfg):
    low, high = domains.BANDS[regime]
    days = cal["policies"]
    winners = {d["winner"] for d in days if d["resolved"]
               and d["gap"] > d["paired_simultaneous_ci95_half_width"]}
    return (cal["eligible"] and cal["valid"] and cal["regime"] == regime
            and cal["seed"] == cfg["seeds"]["calibration"] and cal["n_days"] == len(days) == 8
            and cal["draws"] == cfg["calibration_draws_per_day"][regime]
            and low <= cal["rate"] <= high and len(winners) >= 2
            and sorted(winners) == cal["resolved_winners"])


def _prepare_progress():
    return dict(regime=None, sub_stage="reservation", task_id=None, bisection_sigma=None,
                completed_regimes=[], completed_policy_evaluations=0, calibration_ledgers={},
                checkpoint_sha256={})


def _prepare_checkpoint(directory, progress, cal, ledger=None):
    """Publish calibration and archive ledgers before starting the next step."""
    phase = "calibration" if ledger is None else "archive"
    progress.update(sub_stage=f"{phase}_checkpoint", task_id=None, bisection_sigma=None)
    rows = [] if ledger is None else ledger
    record = dict(regime=cal["regime"], sub_stage=phase, calibration=cal,
                  policy_evaluations=cal["policy_calls"] + sum(row["policy_calls"] for row in rows),
                  completed_policy_evaluations=progress["completed_policy_evaluations"],
                  solver_fallbacks=cal["solver"].get("fallback_attempts", 0) + sum(
                      row["solver"].get("fallback_attempts", 0) for row in rows),
                  sigma=cal.get("rel_sigma"), c0=cal.get("c0"), resolved_winners=cal["resolved_winners"])
    if ledger is not None:
        record["ledger"] = ledger
    name = f"{cal['regime']}.{phase}.json"
    progress["checkpoint_sha256"][name] = publish(directory / name, record)


def prepare_archive(regime, grid, cfg, *, directory=None, progress=None):
    if progress is None:
        progress = _prepare_progress()
    progress.update(regime=regime, sub_stage="calibration", task_id=None, bisection_sigma=None)
    seeds = cfg["seeds"]
    mini = cfg["mini"]
    cal = domains.calibrate(regime, seeds["calibration"], grid=grid, n_days=2 if mini else 8,
                            draws=32 if mini else cfg["calibration_draws_per_day"][regime], smoke=mini,
                            progress=progress)
    if directory is not None:
        _prepare_checkpoint(directory, progress, cal)
    progress.update(sub_stage="calibration_validation")
    if not mini and not _qualified_calibration(cal, regime, cfg):
        raise RuntimeError(f"Unqualified calibration for {regime}")
    archive, costs, premiums, ledger = [], [], [], []
    pairs = 16 if mini else 2048
    domain = score.REGIMES.index(regime)
    for i in range(2 if mini else 12):
        progress.update(sub_stage="archive_dispatch",
                        task_id=domains.task_identifier(regime, seeds["archive"], i))
        task = domains.make_task(regime, seeds["archive"], i, cal, grid=grid)
        progress.update(sub_stage="archive_shocks")
        rng = np.random.default_rng([seeds["archive"], 30, domain, i])
        half = rng.standard_normal((pairs, task.d))
        z = np.vstack((half, -half))
        ids = (domain * 12 + i) * pairs + np.tile(np.arange(pairs), 2)
        progress.update(sub_stage="archive_policies")
        policies = domains.evaluate_for_prepare(task, z, task.evaluate_policies, progress)
        archive.append((z, policies[:, 0], ids))
        premiums.append(task.premiums)
        costs.append(policies)
        rate = (policies[:, 0] > 0).reshape(2, pairs).mean(axis=0)
        ledger.append(dict(task_id=task.task_id, rate=rate.mean(), se=rate.std(ddof=1) / np.sqrt(pairs),
                           group_range=[ids[0], ids[-1]], shock_sha256=sha(half.astype("<f8").tobytes()),
                           policy_calls=6 * len(z), solver=task.solver))
    if directory is not None:
        _prepare_checkpoint(directory, progress, cal, ledger)
    progress.update(sub_stage="archive_fit", task_id=None)
    fit = loao_v3.fit_loao(archive, seed=[seeds["archive"], 31, domain], mini=mini)
    model = {}
    for name in ("R", "A", "matched"):
        u, m, w = fit.pop(name)
        model[name] = dict(U=u, modes=m, weights=w, k=u.shape[1])
    model["tail"] = fit.pop("tail")
    progress.update(sub_stage="archive_choice")
    choice = loao_v3.archive_only_policy_selection(costs, premiums)
    progress["completed_regimes"].append(regime)
    return dict(fit, model=model, calibration=cal, ledger=ledger, archive_choice=choice)


def restore(archive):
    model = archive["model"]
    fit = dict(decision=archive["decision"])
    for name in ("R", "A", "matched"):
        basis = model[name]
        w = np.asarray(basis["weights"])
        fit[name] = loao_v3.Basis(np.asarray(basis["U"]),
                                  np.asarray(basis["modes"]).reshape(len(w), basis["k"]), w)
    fit["tail"] = np.asarray(model["tail"]).reshape(-1, len(fit["R"].U))
    return fit


def _controls(fit, cfg, index, stream, progress):
    p = PROBS[index]
    reps = cfg["replays"]
    controls = {}
    for B in cfg["budgets"]:
        joint = fit["decision"]["routes"][str(B)]["joint"]
        for j, alpha in enumerate(dict.fromkeys((.10, joint, "mc_full"))):
            progress.update(budget=B, arm=f"exact_null/{alpha}", phase="control", replay=None)
            controls[f"{B}/{alpha}"] = adaptive_cv.verify_stratified_exact_null_v3(
                fit, p, B, np.random.default_rng([*stream, B, j]), alpha=alpha,
                progress=progress,
                replays_per_k=reps["exact_null_strat_per_k"], uncond_replays=reps["exact_null_uncond"])
    return controls


def _task_id(key, cfg):
    regime, group, i = key[:3]
    if group == "null":
        return f"{regime}-null-{i}"
    seed = cfg["seeds"]["angle" if group == "angle" else "target"]
    return domains.task_identifier(regime, seed, i + (12 if group == "rs" else 0), group == "shift")


def run_item(key, archive, grid, cfg, *, progress=None):
    regime, group, i = key[:3]
    seeds, reps = cfg["seeds"], cfg["replays"]
    start, stop = key[3:] or (0, reps.get(group, 0))
    if progress is None:
        progress = {}
    rs = group == "rs"
    item = dict(regime=regime, group=group, index=i, task_id=_task_id(key, cfg))
    fit = restore(archive)
    stream = [seeds["master"], score.REGIMES.index(regime), GROUPS.index(group), i]
    if group == "null":
        return dict(item, controls=_controls(fit, cfg, i, stream, progress))
    seed = seeds["angle" if group == "angle" else "target"]
    progress.update(phase="dispatch")
    task = domains.make_task(regime, seed, i + (12 if rs else 0), archive["calibration"],
                             grid=grid, shift=group == "shift")
    if group == "angle":
        S = angle_sweep.union_basis(fit["R"].U, fit["A"].U)
    if start == 0:
        progress.update(phase="reference", arm="reference_bank")
        z = np.random.default_rng([*stream, 10]).standard_normal((reps["reference_bank"], task.d))
        evaluate = task.evaluate_policies if rs else task.evaluate
        loss = adaptive_cv._simulator_losses(evaluate, z, rs, "reference")
        item["reference"] = score.reference_bank(
            loss, task.premiums if rs else 0., [*stream, 11], cfg["bootstraps"])
        item["reference_calls"] = len(z) * (6 if rs else 1)
    else:
        # Keep duplicate dispatch setup in the custody record only. Logical
        # solver counters count one day-ahead solve and one bank per task.
        item["block_setup_solver"] = task.solver
        task.solver = domains._ledger()
    panels = {}
    for theta in angle_sweep.ANGLES if group == "angle" else (0,):
        panel = panels[str(theta)] = {}
        for B in [256] if rs else cfg["budgets"]:
            rows = panel[str(B)] = {name: [] for name in _arms(cfg, group)}
            for replay in range(start, stop):
                for name, results in rows.items():
                    progress.update(phase="estimator", angle=theta, budget=B, replay=replay, arm=name)
                    if name == score.ARCHIVE:
                        results.append(dict(choice=archive["archive_choice"], n_calls_used=0, total_calls=0))
                        continue
                    simulator = (angle_sweep.AngleTask(task, S, theta, [*stream, 12, B, replay])
                                 if group == "angle" else task)
                    rng = np.random.default_rng([*stream, 13, B, replay])
                    row = adaptive_cv.run_estimator(simulator, B, rng, fit, name, policies=rs)
                    if rs:
                        row["choice"] = int(np.argmin(task.premiums + row["policy_cvar"]))
                    results.append(row)
                if group in ("scalar", "rs"):
                    selected = score.R if fit["decision"]["selected"] == "R" else score.A
                    for arm in (score.AUTO, score.SEVERITY):
                        if encode(rows[arm][-1]) != encode(rows[selected][-1]):
                            progress.update(arm=arm, phase="pairing")
                            raise RuntimeError("Selected arm was not reproduced on the paired stream")
    return dict(item, panels=panels, task_id=task.task_id, solver=task.solver, premiums=task.premiums,
                outage=task.grid.outage if regime != score.SUPPLY else [])


def validate_item(item, key, cfg, archive, *, progress=None):
    """Check a block against the frozen design on publication and on reduction."""
    regime, group, i = key[:3]
    start, stop = key[3:] or (0, cfg["replays"].get(group, 0))
    if progress is None:
        progress = {}
    if (item["regime"], item["group"], item["index"]) != key[:3]:
        raise ValueError("Missing, duplicated or misplaced task")
    if group == "null":
        expected = {}
        for B in cfg["budgets"]:
            joint = archive["decision"]["routes"][str(B)]["joint"]
            for alpha in (.10, joint, "mc_full"):
                expected[f"{B}/{alpha}"] = (B, 1. if alpha == "mc_full" else alpha)
        if set(item["controls"]) != set(expected):
            raise ValueError("Incomplete control grid")
        for name, cell in item["controls"].items():
            if ((cell["B"], cell["alpha"]) != expected[name] or cell["p"] != PROBS[i]
                    or cell["uncond_replays"] != cfg["replays"]["exact_null_uncond"]
                    or cell["replays_per_k"] != cfg["replays"]["exact_null_strat_per_k"]
                    or [s["k"] for s in cell["strata"]] != (
                        [] if cell["deployed_bypass"] else list(range(cell["h_min"], 7)))):
                raise ValueError("Wrong control or missing active strata")
        return
    if item["task_id"] != _task_id(key, cfg) or item["solver"].get("unresolved", 0):
        raise ValueError("Incorrect task identity or unresolved classification")
    if start:
        if (regime == score.SUPPLY or "reference" in item or "reference_calls" in item
                or item["block_setup_solver"]["unresolved"]):
            raise ValueError("Invalid continuation ledger")
    else:
        ref = item["reference"]
        if (ref["n"] != cfg["replays"]["reference_bank"]
                or item["reference_calls"] != ref["n"] * (6 if group == "rs" else 1)
                or len(ref["p"]) != cfg["bootstraps"] + 1 or len(ref["cvar"]) != len(ref["p"])
                or (group == "rs" and np.shape(ref["policy"]) != (len(ref["p"]), 6))):
            raise ValueError("Invalid reference bank")
    if set(item["panels"]) != set(map(str, angle_sweep.ANGLES if group == "angle" else [0])):
        raise ValueError("Incomplete angle panel")
    for angle, panel in item["panels"].items():
        if set(panel) != set(map(str, [256] if group == "rs" else cfg["budgets"])):
            raise ValueError("Incomplete budget panel")
        for budget, rows in panel.items():
            progress.update(angle=int(angle), budget=int(budget), replay=None, arm=None)
            if set(rows) != set(_arms(cfg, group)) or any(
                    len(x) != stop - start for x in rows.values()):
                raise ValueError("Unmatched replay panel")
            if group in ("scalar", "rs"):
                selected = score.R if archive["decision"]["selected"] == "R" else score.A
                if rows[score.AUTO] != rows[selected] or rows[score.SEVERITY] != rows[selected]:
                    raise ValueError("Selector diverged from its frozen choice")
            route = archive["decision"]["routes"][budget]
            alphas = {score.JOINT: route["joint"], score.FREQ: route["decoupled_p"], score.AUTO: .10}
            alphas.update(zip(score.GRID, loao_v3.ALPHAS, strict=True))
            basis = archive["model"][archive["decision"]["selected"]]
            nominal = not basis["k"] or not len(basis["weights"])
            for arm, alpha in alphas.items():
                requested = 1. if alpha == "mc_full" else alpha
                n0 = 0 if nominal or requested == 1. else (16 if budget == "128" else 24)
                for replay, row in enumerate(rows.get(arm, []), start):
                    progress.update(arm=arm, replay=replay)
                    active = row["H"] >= (3 if budget == "128" else 4)
                    if (row["alpha_requested"] != requested or row["n0"] != n0
                            or row["alpha_eff"] != (requested if active else 1.)
                            or row["abstained"] == active or row["offline_bypass"] != (n0 == 0)):
                        raise ValueError("Route differs from the pre-target checkpoint")
            if group == "rs":
                for name, results in rows.items():
                    for replay, row in enumerate(results, start):
                        progress.update(arm=name, replay=replay)
                        if name != score.ARCHIVE and (len(row["policy_cvar"]) != 6
                                                       or len(row["policy_cvar_upper"]) != 6):
                            raise ValueError("Incomplete six-policy panel")
                        choice = (archive["archive_choice"] if name == score.ARCHIVE else
                                  np.argmin(np.asarray(row["policy_cvar"]) + item["premiums"]))
                        if row["choice"] != choice:
                            raise ValueError("Incorrect policy decision")


def _eligible(summary):
    cfg = summary["config"]
    controls = summary["gates"]["S2-5"]["nulls"]
    # Qualification concerns technical validity. Even perfect abstention in
    # 40 rehearsal trials has a CP lower limit of only 0.928.
    return bool(cfg["mode"] == "rehearsal" and not cfg["mini"]
                and summary["case_sha256"] == domains.CASE57_SHA256
                and summary["task_count"] == len(work_plan(cfg))
                and all(_qualified_calibration(summary["archives"][r]["calibration"], r, cfg)
                        for r in score.REGIMES)
                and summary["gates"]["S2-1"]["coverage"]["passed"]
                and summary["gates"]["S2-1"]["ledger"]["passed"]
                and len(controls) >= 54 and all(
                    cell["orthogonality"] < 1e-12 and cell["invariance"] and cell["forced_activation"]
                    and cell["offline_bypass"] and cell["weight_identity_error"] < 1e-12
                    and cell["ru_violations"] == 0 for cell in controls.values()))


def _rehearsal_proof(path, manifest, *, verify_shards=False):
    if path.name != "summary.json":
        raise PermissionError("Expected the completed rehearsal summary")
    receipt = read(path.parent / "completed.json")
    summary = read(path, receipt["summary_sha256"])
    cfg = configuration(manifest, "rehearsal", False)
    origin = receipt["reservation"]
    if (origin["out_dir"] != str(path.parent.resolve()) or origin["config"] != cfg
            or summary["config"] != cfg or not summary["rehearsal_eligible_for_live_unlock"]
            or not _eligible(summary) or origin["case_sha256"] != domains.CASE57_SHA256
            or any(path.parent.glob("*.failed.json"))
            or receipt["state"] != "completed" or read(path.parent / "reservation.json") != origin):
        raise PermissionError("Rehearsal is incomplete, relocated or stale")
    if verify_shards:
        # Check the full custody chain once before the single live reservation.
        # No simulator or fit is invoked by this verification.
        archives, batch = _checkpoint(path.parent, origin)
        if batch != receipt["batch"]:
            raise PermissionError("Rehearsal checkpoint changed")
        verified, digests = _reduce(path.parent, origin, archives, batch)
        if digests != receipt["shard_sha256"] or sha(encode(verified)) != receipt["summary_sha256"]:
            raise PermissionError("Rehearsal does not reproduce from its recorded shards")
    return receipt["summary_sha256"]


def _acquisition(path, case, manifest):
    """Bind the external receipt bytes independently of the supplied MATPOWER file."""
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate receipt field")
        return dict(pairs)

    spec = manifest["domains_and_regimes"]["2A_case200_activ"]
    if path is None or path.resolve() != path.absolute() or not path.is_file():
        raise PermissionError("Missing or redirected acquisition receipt")
    raw = path.read_bytes()
    try:
        doc = json.loads(raw, object_pairs_hook=unique)
        digest, size = doc["asset_sha256"], doc["byte_size"]
        if (doc["source_url"] != spec["source_url"] or doc["pglib_version"] != spec["pglib_version"]
                or not re.fullmatch("[0-9a-fA-F]{64}", digest) or type(size) is not int or size <= 0):
            raise ValueError("Invalid source, release, size or digest")
        datetime.fromisoformat(doc["acquired_at"].replace("Z", "+00:00"))
    except (AttributeError, KeyError, ValueError, TypeError) as exc:
        raise PermissionError("Invalid acquisition receipt") from exc
    asset = case.read_bytes()
    if len(asset) != size or sha(asset) != digest.lower():
        raise PermissionError("Case size or SHA-256 differs from acquisition receipt")
    return dict(receipt_sha256=sha(raw), asset_sha256=digest.lower(), byte_size=size,
                acquired_at=doc["acquired_at"], source_url=doc["source_url"],
                pglib_version=doc["pglib_version"])


def _reservation(args, cfg, manifest, folder):
    live = args.mode == "live"
    case = args.case_path.absolute()
    expected = "pglib_opf_case200_activ.m" if live else CASE57.name
    if case.name != expected or case.resolve() != case:
        raise PermissionError("Unexpected case for this mode")
    proof = (_rehearsal_proof(args.rehearsal_summary, manifest, verify_shards=args.stage == "prepare")
             if live else None)
    if live and args.stage == "prepare" and RESERVATION.exists():
        raise FileExistsError("Live reservation already exists")
    acquisition = _acquisition(args.acquisition_receipt, case, manifest) if live else None
    digest = acquisition["asset_sha256"] if live else domains.CASE57_SHA256
    return dict(config=cfg, out_dir=str(folder), case_path=str(case), case_sha256=digest,
                acquisition_receipt=acquisition, opf_replay_block_size=args.opf_replay_block_size,
                num_shards=args.num_shards, rehearsal_sha256=proof)


def _checkpoint(folder, reservation):
    receipt = read(folder / "prepared.json")
    if receipt["reservation"] != reservation:
        raise PermissionError("Checkpoint belongs to another reservation")
    payload = read(folder / "archives.json", receipt["archive_sha256"])
    if set(payload) != set(score.REGIMES):
        raise PermissionError("Missing fitted archive")
    for regime in score.REGIMES:
        for phase in ("calibration", "archive"):
            name = f"{regime}.{phase}.json"
            read(folder / "prepare_progress" / name, receipt["checkpoint_sha256"][name])
    return payload, sha(encode(receipt))


def _merge_blocks(blocks, key, cfg):
    """Reassemble validated blocks, summing counters and retaining residual maxima."""
    group = key[1]
    if not blocks:
        raise ValueError("Missing task")
    blocks.sort(key=lambda part: part[0])
    first = blocks[0][2]
    if group == "null":
        if len(blocks) != 1:
            raise ValueError("Duplicated control")
        return first
    cursor = 0
    for start, stop, part in blocks:
        if (start != cursor or stop <= start
                or any(part[k] != first[k] for k in ("premiums", "outage", "task_id"))
                or set(part["solver"]) != set(first["solver"])):
            raise ValueError("Missing, overlapping or incompatible replay blocks")
        cursor = stop
        if not start:
            continue
        for angle, panel in part["panels"].items():
            for budget, arms in panel.items():
                for arm, rows in arms.items():
                    first["panels"][angle][budget][arm].extend(rows)
        ledger = first["solver"]
        for name, value in part["solver"].items():
            ledger[name] = max(ledger[name], value) if name.startswith("max_") else ledger[name] + value
    if cursor != cfg["replays"][group]:
        raise ValueError("Missing replay block")
    return first


def _reduce(folder, reservation, archives, batch):
    cfg, count = reservation["config"], reservation["num_shards"]
    plan = work_plan(cfg)
    blocks, digests = {key: [] for key in plan}, {}
    shards = _shard_plan(cfg, count, reservation["opf_replay_block_size"])
    for i, keys in enumerate(shards):
        name = f"shard_{i:04d}"
        receipt = read(folder / f"{name}.receipt.json")
        if receipt["batch"] != batch or receipt["index"] != i:
            raise PermissionError("Replayed shard receipt")
        digest = digests[name] = receipt["sha256"]
        doc = read(folder / f"{name}.json", digest)
        if doc["batch"] != batch or doc["index"] != i:
            raise PermissionError("Replayed shard")
        directory = folder / "shards" / f"{name}.items"
        for j, (key, item_digest) in enumerate(zip(keys, doc["item_sha256"], strict=True)):
            record = read(directory / f"{j:06d}.json", item_digest)
            if (record["batch"] != batch or record["index"] != i or tuple(record["item_key"]) != key
                    or record["state"] != "completed"):
                raise PermissionError("Replayed or misplaced completion record")
            validate_item(record["item"], key, cfg, archives[key[0]])
            blocks[key[:3]].append((*key[3:], record["item"]))
    items = [_merge_blocks(blocks.pop(key), key, cfg) for key in plan]
    summary = score.scorecard(items, archives, cfg)
    ledgers = []
    for item in items:
        if "reference" in item:
            ref = item["reference"]
            ledgers.append(dict(task_id=item["task_id"], group=item["group"], rate=ref["p"][0],
                                p_se=ref["p_se"], cvar=ref["cvar"][0], cvar_se=ref["ru"]["full_se"],
                                reference_calls=item["reference_calls"], solver=item["solver"],
                                outage=item["outage"]))
    summary.update(config=cfg, case_sha256=reservation["case_sha256"], task_count=len(items),
                   task_ledger=ledgers, archives={r: {k: v for k, v in a.items() if k != "model"}
                                                for r, a in archives.items()})
    summary["rehearsal_eligible_for_live_unlock"] = _eligible(summary)
    return summary, digests


def main(argv=None, *, mini=False):
    args = parse_args(argv)
    manifest = read(args.manifest, MANIFEST_SHA)
    cfg = configuration(manifest, args.mode, mini)
    folder = args.out_dir.absolute()
    if folder.resolve() != folder or (not mini and
            (ROOT not in folder.parents or folder.relative_to(ROOT).parts[0] in
             ("src", "scripts", "tests", "manifests"))):
        raise PermissionError("Use an isolated Study 2 output directory")
    reservation = _reservation(args, cfg, manifest, folder)
    live = args.mode == "live"
    if args.stage == "prepare":
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError("Prepare requires a fresh directory")
    elif (read(folder / "reservation.json") != reservation
          or (live and read(RESERVATION) != reservation)
          or (folder / "completed.json").exists() or any(folder.glob("*.failed.json"))):
        raise PermissionError("Wrong or terminal reservation")
    stage = f"shard_{args.shard_index:04d}" if args.stage == "shard" else args.stage
    claim = dict(stage=stage, reservation=sha(encode(reservation)))
    if args.stage != "prepare":
        publish(folder / f"{stage}.claim.json", claim)
    progress = _prepare_progress() if args.stage == "prepare" else {}
    completed = []
    try:
        if args.stage == "prepare":
            if live:
                publish(RESERVATION, reservation)
            publish(folder / "reservation.json", reservation)
            progress.update(sub_stage="prepare_claim")
            publish(folder / "prepare.claim.json", claim)
            progress.update(sub_stage="load_grid")
        if args.stage != "reduce":
            grid = domains.load_study2_pglib_case(args.case_path, reservation["case_sha256"])
            if len(grid.bus) != (200 if live else 57):
                raise ValueError("Unexpected grid size")
        if args.stage == "prepare":
            progress.update(sub_stage="prepare_progress")
            directory = folder / "prepare_progress"
            directory.mkdir()
            archives = {}
            for regime in score.REGIMES:
                archives[regime] = prepare_archive(regime, grid, cfg, directory=directory, progress=progress)
            progress.update(regime=None, sub_stage="publication")
            digest = publish(folder / "archives.json", archives)
            return publish(folder / "prepared.json", dict(reservation=reservation, archive_sha256=digest,
                           checkpoint_sha256=progress["checkpoint_sha256"]))
        archives, batch = _checkpoint(folder, reservation)
        if args.stage == "shard":
            i = args.shard_index
            keys = _shard_plan(cfg, args.num_shards, args.opf_replay_block_size)[i]
            directory = folder / "shards" / f"{stage}.items"
            directory.mkdir(parents=True)
            for j, key in enumerate(keys):
                progress = dict(item_key=key, task_id=_task_id(key, cfg), phase="setup",
                                replay=None, arm=None, policy=None, scenario=None)
                item = run_item(key, archives[key[0]], grid, cfg, progress=progress)
                progress.update(phase="validation", replay=None, arm=None)
                validate_item(item, key, cfg, archives[key[0]], progress=progress)
                progress.update(phase="publication", replay=None, arm=None)
                record = dict(batch=batch, index=i, item_key=key, item=item, state="completed")
                completed.append(publish(directory / f"{j:06d}.json", record))
            progress = {}
            digest = publish(folder / f"{stage}.json", dict(batch=batch, index=i, item_sha256=completed))
            return publish(folder / f"{stage}.receipt.json", dict(batch=batch, index=i, sha256=digest))
        summary, digests = _reduce(folder, reservation, archives, batch)
        digest = publish(folder / "summary.json", summary)
        return publish(folder / "completed.json", dict(state="completed", batch=batch, reservation=reservation,
                       shard_sha256=digests, summary_sha256=digest))
    except BaseException as exc:
        if args.stage == "prepare":
            # A competing preparer owns the directory if we lost the reservation.
            if isinstance(exc, FileExistsError) and progress["sub_stage"] == "reservation":
                raise
            regime = progress["regime"]
            progress.update(failing_regime=regime, failing_sub_stage=progress["sub_stage"],
                            failing_task_id=progress["task_id"],
                            failing_bisection_point=progress["bisection_sigma"],
                            exception_type=type(exc).__name__, exception_message=str(exc))
            # A non-finite calibration must not prevent publication of earlier ledgers.
            ledgers = progress["calibration_ledgers"]
            try:
                encode(ledgers.get(regime))
            except (ValueError, TypeError, OverflowError):
                progress["invalid_calibration"] = repr(ledgers.pop(regime))
        for field in ("phase", "replay", "arm", "policy", "scenario"):
            if hasattr(exc, field):
                progress[field] = getattr(exc, field)
        publish(folder / f"{stage}.failed.json",
                dict(progress, stage=stage, error=type(exc).__name__, detail=str(exc),
                     exception=f"{type(exc).__name__}: {exc}", completed_item_sha256=completed))
        raise


if __name__ == "__main__":
    main()
