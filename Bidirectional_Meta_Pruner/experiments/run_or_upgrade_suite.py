"""Stage-barrier runner for the preregistered recurring FC-MCNF experiment.

The service routine never receives target references. Formal items are invoked
by the dispatcher. The only self-contained local run is micro-smoke.
"""
from __future__ import annotations

import argparse
import base64
import zlib
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import pickle
import platform
import socket
from statistics import fmean
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_variable] = "1"

import highspy
import numpy as np

from experiments import or_upgrade_design as design
from experiments.or_upgrade_design import (
    BUDGET_SEC as LIMIT_SEC, GRAPHS, MIN_CAP_SEC, RECOVERY_STAGE, SCIP_GRAPHS, STAGES,
    SUPERVISOR_SLACK_SEC, TARGET_MAX_POOL_WORKERS, V2_IMPORTED_FIT_GRAPHS, V2_RECOVERY_GRAPH,
    WORKER_CAP_LADDER, downstream_reserve_sec, stage_counts, stage_items, target_workers,
    worker_cap_sec,
)
from src.stalactite.or_upgrade import ExAnteContextV2, ExAntePolicySelectorV2
from src.benchmarks import first_delivery_runner as fd
from src.benchmarks import solver_backends as sb
from src.benchmarks.public_or_topologies import generate_public_mcnf_instance, verify_raw_manifest

HORIZONS = (48, 200, 500, 1000)
OWNERS = ("none", "train_only", "train_and_cal")
CONTRACTS = ("binary_marginal", "ub_crc_expected")
PREFIXES = (58, 59, 60, 78, 79, 80, 98, 99)
ARMS = ("Cold", "Retrieval", "WarmFullDomain", "CS-Warm-Fixed", "Grid",
        "Screened-Whole", "UB-CRC-Grid", "UB-CRC-Probed")
PAIRED = ("Cold", "Retrieval", "Screened-Whole", "UB-CRC-Grid")
SMOKE_PYTHON = "/home/erzhu419/anaconda3/envs/p3-scip-py310/bin/python"
SMOKE_SITE = Path(SMOKE_PYTHON).parents[1] / "lib/python3.10/site-packages"
SMOKE_FILE = ROOT / "experiments/or_upgrade_micro_smoke_receipt.json"
_TRAIN_FILES = {f"{i:03d}.{ext}" for i in range(60) for ext in ("json", "pkl")}
CODE_FILES = (
    "experiments/run_or_upgrade_suite.py", "src/benchmarks/first_delivery_runner.py",
    "src/benchmarks/solver_backends.py", "experiments/or_upgrade_design.py",
    "experiments/dispatch_or_upgrade_cluster.py", "experiments/OR_UPGRADE_PREREGISTRATION.md",
    "src/benchmarks/public_or_topologies.py", "src/benchmarks/optionc_loose_lp_families.py",
    "src/baselines/conformal_early_stopping.py", "src/stalactite/mcnf_localization.py",
    "src/stalactite/or_upgrade.py",
)


def seed_for(family, split, i=0, micro=False):
    if not 0 <= i < 100:
        raise ValueError("seed index out of range")
    base = 999000 if micro else 20270000 + GRAPHS.index(family) * 10000
    return base + 100 * ("train", "cal", "target", "cv", "eb", "cs", "order").index(split) + i


def _instance(family, split, i, micro):
    return generate_public_mcnf_instance(family, seed_for(family, split, i, micro))


def _json(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(obj):
    return sha256(_json(obj)).hexdigest()


def _code_hash(root=ROOT):
    """Hash either release in the frozen v2 order without importing parent code."""
    return sha256(b"".join((root / name).read_bytes() for name in CODE_FILES)).hexdigest()


def _save(path, data, *, before_publish=None):
    """Publish once. Concurrent or different writers cannot overwrite evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        if before_publish is not None:
            before_publish()
        try:
            os.link(f.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"checkpoint conflict: {path}")


def _checked_record(raw):
    record = json.loads(raw)
    if not isinstance(record, dict) or record.get("sha256") != digest(
            {k: v for k, v in record.items() if k != "sha256"}):
        raise ValueError("invalid record digest")
    return record


def _read_seal(root, stage, *, raw=None):
    seal = _checked_record((root / f"{stage}.json").read_bytes() if raw is None else raw)
    if seal.get("code") != _code_hash() or seal.get("stage") != stage:
        raise ValueError(f"invalid stage seal: {stage}")
    return seal


@dataclass(frozen=True)
class _DispatcherCall:
    operation: tuple[Path, str, str, str | None, int | None]
    revalidate: Callable[[], None]
    expected_spent_sec: int | None


_dispatcher_call = ContextVar("dispatcher_call", default=None)
_settlement_snapshot = ContextVar("settlement_snapshot", default=None)


@contextmanager
def dispatcher_execution_context(root, *, stage, ledger_root, admission_pin, release_ok_sha256,
                                 action, shard=None, family=None, item_idx=None, expected_spent_sec=None):
    """Bind one formal operation to the released batch and its physical allocation."""
    from experiments import dispatch_or_upgrade_cluster as dispatch
    resolved = root.resolve()
    if resolved != dispatch.OUT or resolved.is_relative_to(dispatch.V2_REMOTE.resolve()):
        raise ValueError("formal execution requires the dispatcher child output root")
    if (ledger_root.resolve() != dispatch.LEDGER or stage not in (*STAGES, RECOVERY_STAGE)
            or action not in ("run_item", "finish_stage")):
        raise ValueError("invalid dispatcher ledger, stage or action")
    directory = ledger_root / stage
    admission = directory / "admission.json"
    if directory.is_symlink() or admission.is_symlink() or not admission.is_file():
        raise ValueError("missing dispatcher admission")
    raw = admission.read_bytes()
    plan = dispatch._parse_observations(raw)
    if (dispatch.digest(raw) != admission_pin or plan.get("stage") != stage
            or type(plan.get("n_target")) is not int or plan["n_target"] not in (32, 48)
            or plan.get("total") != design.dispatch_stage_count(stage, plan["n_target"])):
        raise ValueError("invalid dispatcher admission")
    dispatch._partition(plan["total"], plan.get("geometry"))
    release = dispatch._release_bytes(directory, plan, admission_pin)
    if dispatch.digest(release) != release_ok_sha256:
        raise ValueError("changed dispatcher release")
    if action == "run_item":
        if expected_spent_sec is not None:
            raise ValueError("only dispatcher settlement binds expenditure")
        # A caller-owned list must not redirect later checks to another shard.
        if isinstance(shard, list):
            shard = tuple(shard)

        def revalidate():
            dispatch._check_item_allocation(directory, plan, shard, family, item_idx,
                                            release_ok_sha256=release_ok_sha256)

        revalidate()
    else:
        path = directory / "observed-wall.json"

        def observations():
            if path.is_symlink() or not path.is_file():
                raise ValueError("missing final dispatcher observations")
            # Only the exclusive ledger owner has an immutable high-water snapshot.
            active = _settlement_snapshot.get()
            if not active or active[0] != directory:
                return path.read_bytes()
            _, snapshot, version = active
            current = path.stat()
            if (version is None or not os.path.samestat(current, version)
                    or current.st_ctime_ns != version.st_ctime_ns):
                raise ValueError("dispatcher observations changed during settlement")
            return snapshot

        observed = observations()
        reports = dispatch._observations(plan, dispatch._parse_observations(observed), stored=True)
        starts = {str(a) for a, _, _ in plan["geometry"]}
        if (set(reports) != starts
                or any(r["final"] is not True or r["exit_code"] != 0 for r in reports.values())):
            raise ValueError("dispatcher requires final successful observations for every shard")
        identity = dispatch._release_identity(release, plan)
        spent = dispatch._settled_spend(directory, plan, observed, **identity)
        if expected_spent_sec is None:
            expected_spent_sec = spent
        if type(expected_spent_sec) is not int or expected_spent_sec != spent:
            raise ValueError("invalid dispatcher expenditure")

        def revalidate():
            if (admission.is_symlink() or admission.read_bytes() != raw
                    or dispatch._release_bytes(directory, plan, admission_pin) != release
                    or observations() != observed
                    or dispatch._settled_spend(directory, plan, observed, **identity) != expected_spent_sec):
                raise ValueError("dispatcher expenditure or settlement evidence changed")

    operation = (resolved, stage, action, family, item_idx)
    token = _dispatcher_call.set(_DispatcherCall(operation, revalidate, expected_spent_sec))
    try:
        yield
    finally:
        _dispatcher_call.reset(token)


def _require_execution(root, stage, micro, action, family=None, item_idx=None):
    if micro is True:
        return
    call = _dispatcher_call.get()
    if (micro is not False or call is None or (action == "run_item" and type(item_idx) is not int)
            or call.operation != (root.resolve(), stage, action, family, item_idx)):
        raise ValueError("formal execution requires dispatcher authorization")
    if stage != RECOVERY_STAGE and stage not in STAGES[2:]:
        raise ValueError("original Stage 1 is permanently retired")
    return call


def _require_physical_recovery(root):
    """A logical seal may exist even if the isolated training replay failed."""
    manifest = root / "v2_import_manifest.json"
    path = root.parent / "ledger" / RECOVERY_STAGE / "settlement.json"
    if not path.is_file() or path.is_symlink() or not manifest.is_file():
        raise ValueError("missing physical Sioux recovery settlement or import manifest")
    raw = (root / "stage1-fit.json").read_bytes()
    fit = _read_seal(root, STAGES[1], raw=raw)
    record = json.loads(path.read_bytes())
    if (not isinstance(record, dict) or record.get("stage") != RECOVERY_STAGE
            or record.get("logical_stage") != STAGES[1] or fit.get("micro") is not False
            or record.get("seal") != sha256(raw).hexdigest()
            or record.get("spent_sec") != fit["spent_sec"] or record.get("n_target") != fit["n_target"]
            or fit.get("import_manifest_sha256") != _checked_record(manifest.read_bytes())["sha256"]):
        raise ValueError("unbound physical Sioux recovery settlement")
    return fit


def _barrier(root, stage, micro):
    if stage == STAGES[0]:
        return dict(sha256=_code_hash(), n_target=4 if micro else 48, spent_sec=0.)
    previous = STAGES[STAGES.index(stage) - 1]
    fit = _require_physical_recovery(root) if not micro and stage in STAGES[2:] else None
    seal = fit if fit is not None and previous == STAGES[1] else _read_seal(root, previous)
    if seal["micro"] != micro or not seal["n_target"] or seal["spent_sec"] >= LIMIT_SEC:
        raise ValueError("closed release or compute gate")
    return seal


def _key(g, i):
    return f"{g}/{i:03d}"


def _path(root, stage, g, i):
    return root / stage / _key(g, i)


def _verify_fit_manifest_for_graph(root, g):
    """Validate the logical chain using only seals and the import manifest."""
    seal = _read_seal(root, STAGES[1])
    if seal.get("micro") is True:
        if (g != GRAPHS[0] or seal.get("n_target") != 4 or set(seal["items"]) != {_key(g, 0)}
                or "import_manifest_sha256" in seal or (root / "v2_import_manifest.json").exists()):
            raise ValueError("invalid smoke fit")
        return seal, None
    if seal.get("micro") is not False or g not in GRAPHS:
        raise ValueError("invalid formal fit")
    manifest, train = _recovery_metadata(root)
    if seal.get("parent") != train["sha256"]:
        raise ValueError("unbound recovered fit")
    _verify_imported_fit_metadata(seal, manifest)
    return seal, manifest["imported_fit_graphs"].get(g)


def _read_payload(path, expected, *witnesses):
    data = path.with_suffix(".pkl").read_bytes()
    payload_hash = sha256(data).hexdigest()
    if payload_hash != expected or any(payload_hash != pin for pin in witnesses):
        raise ValueError("checkpoint digest mismatch")
    # Trusted run-owned payloads only, including the fitted PyTorch modules.
    return pickle.loads(data)


def _read_fit(root, g, seal, pins):
    witnesses = () if pins is None else (pins["pkl_sha256"], design.V2_FIT_WITNESS[g]["pkl_sha256"])
    return _read_payload(_path(root, STAGES[1], g, 0), seal["items"][_key(g, 0)], *witnesses)


def _load(root, stage, g, i=0):
    if stage == STAGES[1]:
        if i != 0:
            raise ValueError("invalid fit index")
        return _read_fit(root, g, *_verify_fit_manifest_for_graph(root, g))
    seal = _read_seal(root, stage)
    return _read_payload(_path(root, stage, g, i), seal["items"][_key(g, i)])


def _load_model(root, g):
    """Charge only this model's read, digest verification and deserialization."""
    seal, pins = _verify_fit_manifest_for_graph(root, g)
    start = time.monotonic()
    bundle = _read_fit(root, g, seal, pins)["model"]
    return bundle, time.monotonic() - start


def _recover(row, family, split, i, micro):
    inst = _instance(family, split, i, micro)
    if sb.instance_sha256(inst) != row["instance_sha256"]:
        raise ValueError("changed generator or wrong archive")
    return dict(row, inst=inst)


def _train(root, g, micro):
    n = 6 if micro else 59
    rows = [_recover(_load(root, STAGES[0], g, i), g, "train", i, micro)
            for i in range(12 if micro else 60)]
    cv = fd.run_in_training_voi_cv(rows, n, seed_for(g, "cv", micro=micro), micro)
    start = time.monotonic()
    model = fd.fit_predictor(rows, seed_for(g, "eb", micro=micro), micro)
    fit_sec = time.monotonic() - start
    model["cs"] = fd.fit_cs(rows, model, seed_for(g, "cs", micro=micro), micro)
    train = dict(cv={k: v for k, v in cv.items() if k != "folds"},
                 train_sec=math.fsum(r["wall_sec"] for r in rows), fit_sec=fit_sec,
                 eb_fit_sec=fit_sec - model["retrieval_index_sec"],
                 retrieval_sec=model["retrieval_setup_sec"], cs_fit_sec=model["cs"].train_wall_sec)
    edges = np.column_stack((rows[0]["inst"].arc_u, rows[0]["inst"].arc_v)).tolist()
    return dict(train=train, model=model, folds=cv["folds"], edges=edges,
                before_cal=selector_seal(train))


def _cal_row(root, g, i, micro):
    inst = _instance(g, "cal", i, micro)
    row = fd.make_reference(inst, inst.seed)
    bundle, load_sec = _load_model(root, g)
    start = time.monotonic()
    row = fd.calibration_row(dict(row, inst=inst), bundle)
    row.pop("inst")
    row.update(map_sec=time.monotonic() - start, load_sec=load_sec)
    if i < (6 if micro else 59):
        run = fd.online_run(inst, "CS-Warm-Fixed", bundle, inst.seed, calibrating=True)
        score = (fd.compute_safe_cs_warm_score(run["ticks"], row["l_ref"], row["u_ref"])
                 if row["ref_valid"] else 0.)
        row.update(cs_run=run, cs_score=score)
    return row


def _settings():
    for contract in CONTRACTS:
        for h in HORIZONS:
            for owner in OWNERS:
                yield f"{contract}/{h}/{owner}", contract, h, owner


def _standalone_v2(c):
    """Compatibility entry point using the same exact selector as the suite."""
    context = ExAnteContextV2(**c)
    result = ExAntePolicySelectorV2(n_cal=context.n_cal).select(context)
    return result.policy, result.reason


def _policy(train, contract, horizon, owner, preprobe=None):
    cv = train["cv"]
    expected = contract == CONTRACTS[1]
    c = dict(contract=contract, horizon_N=horizon, refs_owned=owner, n_cal=cv["n_cal"],
             train_setup_sec=train["train_sec"], cal_setup_sec=cv["est_cal_ref_sec"],
             oof_sim_sec=train["fit_sec"] + cv["oof_sim_wall_sec"],
             est_cold_sec=cv["est_cold_sec"], est_retrieval_sec=cv["est_retrieval_sec"],
             mean_lp_gap=cv["mean_lp_gap"],
             est_loc_grid_sec=cv["est_ub_grid_sec" if expected else "est_loc_grid_sec"],
             est_probe_gain_sec=cv["est_ub_probe_gain_sec" if expected else "est_probe_gain_sec"],
             est_probe_cost_sec=cv["est_ub_probe_cost_sec" if expected else "est_probe_cost_sec"],
             oof_expected_fix_frac=cv["oof_ub_expected_fix_frac" if expected else "oof_expected_fix_frac"],
             stage2_n_pinned=None)
    names = dict(cold="Cold", retrieval="Retrieval", grid="Grid", screened_whole="Screened-Whole",
                 ub_crc_grid="UB-CRC-Grid", ub_crc_probed="UB-CRC-Probed")

    def select():
        result = ExAntePolicySelectorV2(n_cal=cv["n_cal"]).select(ExAnteContextV2(**c))
        return names[result.policy], result.reason

    # Stage 0 commits to a paid training trial when the archive is absent.
    train_fee = train["train_sec"] if owner == "none" else 0.
    outside = "Cold" if cv["est_cold_sec"] <= cv["est_retrieval_sec"] else "Retrieval"
    action, reason = select()
    buy = action not in ("Cold", "Retrieval")
    if buy and preprobe is not None:
        c["stage2_n_pinned"] = preprobe["pinned"]
        action, reason = select()
    return dict(action=action, reason=reason, outside=outside, buy_cal=buy,
                buy_probe=action in ("Screened-Whole", "UB-CRC-Probed"),
                train_fee=train_fee, policy_fee=train_fee + c["oof_sim_sec"],
                outside_fee=train_fee + train["retrieval_sec"] + cv["oof_outside_wall_sec"],
                context=c)


def selector_seal(train, preprobe=None):
    """Replayable decision boundary. Inputs are measured records, never new clocks."""
    choices = {key: _policy(train, c, n, owner, preprobe)
               for key, c, n, owner in _settings()}
    payload = dict(schema=ExAntePolicySelectorV2.__name__, train=train,
                   preprobe=preprobe, choices=choices)
    return dict(payload, sha256=digest(payload))


def _calibrate(root, g, micro, *, before_publish=None):
    size = 6 if micro else 59
    fit = _load(root, STAGES[1], g)
    train = fit["train"]
    if fit["before_cal"] != selector_seal(train):
        raise ValueError("changed Stage 1 decision")
    count = 99 if g in SCIP_GRAPHS and not micro else size
    rows = [_recover(_load(root, STAGES[2], g, i), g, "cal", i, micro)
            for i in range(count)]
    prefix = {}
    if count == 99:
        for n in PREFIXES:
            grid = fd.calibrate(rows[:n], "Grid")
            prefix[n] = dict(rank=grid["k"], pinned=grid["n_pinned"], cutoff=grid["cutoff_idx"],
                             fallback=grid["cutoff_idx"] == len(fd.OPTSET_GAMMA_GRID) - 1)
    rows = rows[:size]
    plans = {a: fd.calibrate(rows, a) for a in ("Grid", "UB-CRC-Grid")}
    grid = plans["Grid"]
    facts = dict(pinned=grid["n_pinned"], grid_idx=grid["cutoff_idx"],
                 ub_grid_idx=plans["UB-CRC-Grid"]["cutoff_idx"])
    decision = selector_seal(train, facts)
    # Publish the actual incremental decision before any formal probe runs.
    _save(root / "decisions" / f"{g}.json", _json(decision), before_publish=before_publish)
    for order in ("Whole", "Partial", "Screened-Whole", "DeferDF", "UB-CRC-Probed"):
        plans[order] = fd.calibrate(rows, order, lambda i, j: fd.probe_row(rows[i], j))
    scores = [r["cs_score"] for r in rows]
    return dict(policy=decision, plans=plans, prefix=prefix, scores=scores,
                kappa=fd.cs_threshold(scores), cal_sec=sum(r["wall_sec"] for r in rows),
                cal_map_sec=sum(r["map_sec"] + r["load_sec"] for r in rows),
                cal_load_sec=sum(r["load_sec"] for r in rows),
                cs_cal_sec=sum(r["cs_run"]["return_wall_sec"] for r in rows),
                cal_no_prediction=sum(not any(t["g_hat"] is not None for t in r["cs_run"]["ticks"])
                                      for r in rows))


def _audit_run(inst, run):
    receipt = run["first_delivery"]
    inp = run["shared_input"]
    restricted = any(a == b for a, b in zip(inp["lb"], inp["ub"]))
    scope = receipt["bound_scope"]
    if (scope != ("restricted_domain" if restricted else "full_domain")
            or (restricted and run["arm"] == "CS-Warm-Fixed")
            or receipt["mask_sha256"] != sb.mask_sha256(inp["lb"], inp["ub"])
            or receipt["instance_sha256"] != sb.instance_sha256(inst)
            or receipt["solver_backend"] != run["backend"]):
        raise ValueError("receipt identity mismatch")
    # Each run has one scope. Once observed, a best bound cannot disappear
    # or regress, including when a native full dual supersedes the initial LP.
    last, crossed = 0., False
    best_u = best_l = None
    for tick in run["crossing_history"]:
        t = tick["elapsed_sec"]
        u, lower = tick["u"], tick["l"]
        source = tick["l_source"]
        trigger, prediction = tick["trigger_source"], tick["prediction"]
        if (crossed or not last <= tick["event_sec"] <= t < math.inf
                or tick.get("bound_scope", scope) != scope
                or trigger not in ("warm_start_lp", "callback", "terminal")
                or (u is None and lower is None)
                or (u is not None and not math.isfinite(u))
                or (lower is not None and not math.isfinite(lower))
                or (best_u is not None and (u is None or u > best_u))
                or (best_l is not None and (lower is None or lower < best_l))
                or (lower is None) != (source is None)
                or (lower is not None and source not in fd.BOUND_SOURCES[scope])
                or (source == "initial_full_lp" and lower != inp["z_lp"])):
            raise ValueError("inconsistent crossing history")
        last, best_u, best_l = t, u, lower
        # Replay the solver's deterministic precedence on a statistical tie.
        cert_type = None
        if fd.certified(u, lower, restricted=restricted, bound_scope=scope):
            cert_type = "deterministic_restricted" if restricted else "deterministic_global"
        elif run["arm"] == "CS-Warm-Fixed":
            cert_type = fd.cs_warm_should_stop(u, lower, prediction, run["kappa"])
        crossed = cert_type is not None and t <= 30.
        if crossed != tick["certified"] or (
                crossed and tick.get("cert_type", cert_type) != cert_type):
            raise ValueError("non-reproducible crossing")
        if crossed and (t, u, lower, source, trigger, prediction, cert_type) != (
                receipt["issue_time_sec"], receipt["u_verified"], receipt["l_verified"],
                receipt["l_source"], receipt["trigger_source"], receipt["pred_gap_at_issue"],
                receipt["cert_type"]):
            raise ValueError("crossing disagrees with first-delivery receipt")
    if crossed != receipt["issued"]:
        raise ValueError("missing or spurious crossing")
    if receipt["issued"]:
        a = sb.verify_mcnf_primal_solution(inst, receipt["col_values"], inp["lb"], inp["ub"])
        if not (a["primal_verified"] and a["cost"] == receipt["u_verified"]
                and a["y_vec"] == receipt["y_vec"]
                and receipt["incumbent_time_sec"] <= receipt["issue_time_sec"]
                <= min(30., receipt["return_wall_sec"])):
            raise ValueError("non-reproducible first delivery")


def _paired_order(g, i, micro):
    order = np.random.default_rng(seed_for(g, "order", micro=micro)).permutation(ARMS)
    return np.roll(order, i).tolist()


def _target(root, g, i, micro, scip):
    inst = _instance(g, "target", i, micro)
    order = _paired_order(g, i, micro)
    runs = {}
    if scip:
        import pyscipopt
        if pyscipopt.__version__ != "6.2.1":
            raise ImportError("stage4 requires PySCIPOpt 6.2.1")
        paired = _load(root, STAGES[4], g, i)["runs"]
        order = [a for a in order if a in PAIRED]
        for a in order:
            run = fd.online_run(inst, a, None, inst.seed, shared_input=paired[a]["shared_input"])
            if (run["scip_binding"] != "pyscipopt" or run["first_delivery"]["mask_sha256"]
                    != paired[a]["first_delivery"]["mask_sha256"]):
                raise ValueError("cross-solver pairing failed")
            runs[a] = run
        extra = dict(pyscipopt=pyscipopt.__version__)
    else:
        cal = _load(root, STAGES[3], g)
        bundle, load_sec = _load_model(root, g)
        extra = dict(load_sec=load_sec)
        for a in order:
            cutoff = cal["plans"].get(a, {}).get("cutoff_idx")
            runs[a] = fd.online_run(inst, a, bundle, inst.seed, cutoff, kappa=cal["kappa"])
        # Separate reference after the high-level service calls, never supplied
        # to the service pipeline. Grading waits for the global stage 4 barrier.
        extra["reference"] = fd.make_reference(inst, inst.seed)
    for run in runs.values():
        _audit_run(inst, run)
    return dict(seed=inst.seed, order=order, runs=runs, **extra)


def _mean_loss_bracket(scores, field):
    # Retain the rational endpoints through aggregation, including unresolved [0, 1].
    cells = [s[field].get("loss_exact", s[field]["loss"]) for s in scores]
    lo, hi = [sum(map(Fraction, endpoints)) / len(cells) for endpoints in zip(*cells)]
    return [fd._fraction_to_float_down(lo), fd._fraction_to_float_up(hi)]


def _arm_summary(runs, refs):
    scores = [fd.grade_run(r, ref) for r, ref in zip(runs, refs, strict=True)]
    first = [r["first_delivery"] for r in runs]
    grades = Counter(s["grade"] for s in scores)
    issued = sum(r["issued"] for r in first)
    return dict(grades=dict(grades), issued=issued, n=len(first), issue_rate=issued / len(first),
                mean_issue_sec=fmean(r["issue_time_sec"] for r in first if r["issued"]) if issued else None,
                service_sec=fmean(s["service_sec"] for s in scores),
                ambiguity_as_good=fmean(r["issue_time_sec"] if s["grade"] == "AMBIGUOUS"
                                        else s["service_sec"] for s, r in zip(scores, first)),
                loss_bracket=_mean_loss_bracket(scores, "first"),
                terminal_loss_bracket=_mean_loss_bracket(scores, "terminal"),
                return_sec=fmean(r["return_wall_sec"] for r in first),
                overtime=sum(r["return_wall_sec"] > 30 for r in first),
                statistical=sum(r["cert_type"] == "conformal_early_stop" for r in first),
                certificates=dict(Counter(r["cert_type"] or "unissued" for r in first)),
                warm_hint_rejected_count=sum(r["warm_start_accepted"] is False for r in runs),
                solver_failure_count=sum(fd.solver_failed(r) for r in runs),
                terminal_missing_count=sum(not s["terminal_verified"] for s in scores),
                scores=scores)


def _economics(cal, scores, load_sec):
    train = cal["policy"]["train"]
    results = {}
    for key, c, n, owner in _settings():
        decision = cal["policy"]["choices"][key]
        action, outside = decision["action"], decision["outside"]
        paid_cal = 0. if owner == "train_and_cal" else cal["cal_sec"]
        grid = "Grid" if c == CONTRACTS[0] else "UB-CRC-Grid"
        probed = "Screened-Whole" if c == CONTRACTS[0] else "UB-CRC-Probed"
        mapping = cal["cal_map_sec"] + cal["plans"][grid]["wall_sec"]
        initial = decision["train_fee"]
        fixed_fee = {"Cold": 0., "Retrieval": initial + train["retrieval_sec"]}
        # The adaptive trial buys both components of fit_sec. Fixed EB arms
        # never build a retrieval index.
        eb_fit = train.get("eb_fit_sec", train["fit_sec"] - train["retrieval_sec"])
        for a in (grid, probed, "WarmFullDomain", "CS-Warm-Fixed"):
            fixed_fee[a] = initial + eb_fit + load_sec
        fixed_fee[grid] += paid_cal + mapping
        fixed_fee[probed] += paid_cal + mapping + cal["plans"][probed]["wall_sec"]
        if c == CONTRACTS[0]:
            fixed_fee["CS-Warm-Fixed"] += (paid_cal + train["cs_fit_sec"]
                                           + cal["cal_load_sec"] + cal["cs_cal_sec"])
        else:
            del fixed_fee["CS-Warm-Fixed"]
        costs = {a: scores[a]["service_sec"] + fee / n for a, fee in fixed_fee.items()}
        # Retain sunk costs on abstention and expose deployment as a fourth increment.
        setup = [decision["policy_fee"], (paid_cal + mapping) if decision["buy_cal"] else 0.,
                 cal["plans"][probed]["wall_sec"] if decision["buy_probe"] else 0.,
                 load_sec if action in (grid, probed) else 0.]
        fee = sum(setup)
        policy_total = scores[action]["service_sec"] + fee / n
        outside_total = scores[outside]["service_sec"] + decision["outside_fee"] / n
        diff = outside_total - policy_total
        def optimistic(a):
            return scores[a]["ambiguity_as_good"] - scores[a]["service_sec"]
        results[key] = dict(action=action, outside=outside, reason=decision["reason"],
                            setup_increments=setup, setup_sec=fee, outside_fee=decision["outside_fee"],
                            policy_total=policy_total, outside_total=outside_total,
                            saving=diff, saving_ambiguity_as_good=diff + optimistic(outside) - optimistic(action),
                            regret=policy_total - min(costs.values()), fixed_arm_costs=costs)
    return results


def _aggregate(root, n, micro):
    graphs = {}
    for g in GRAPHS[:1] if micro else GRAPHS:
        cal = _load(root, STAGES[3], g)
        targets = [_load(root, STAGES[4], g, i) for i in range(n)]
        refs = [r["reference"] for r in targets]
        summaries = {a: _arm_summary([r["runs"][a] for r in targets], refs) for a in ARMS}
        times = [r["load_sec"] for r in targets]
        cv = cal["policy"]["train"]["cv"]
        data = dict(economics=_economics(cal, summaries, fmean(times)),
                    training_estimates=cv, selector_sha256=cal["policy"]["sha256"],
                    prediction_errors={
                        a: summaries[a]["service_sec"] - forecast for a, forecast in (
                            ("Cold", cv["est_cold_sec"]), ("Retrieval", cv["est_retrieval_sec"]),
                            ("Grid", cv["est_loc_grid_sec"]),
                            ("Screened-Whole", cv["est_loc_grid_sec"] - cv["est_probe_gain_sec"]),
                            ("UB-CRC-Grid", cv["est_ub_grid_sec"]),
                            ("UB-CRC-Probed", cv["est_ub_grid_sec"] - cv["est_ub_probe_gain_sec"]))},
                    binary_marginal={a: summaries[a] for a in ARMS if a not in fd.CRC_ORDERS},
                    ub_crc_expected={a: summaries[a] for a in fd.CRC_ORDERS},
                    calibration={a: {k: v for k, v in plan.items() if k not in ("lo", "hi", "depth", "trace")}
                                 for a, plan in cal["plans"].items()},
                    prefix=cal["prefix"], cs_rank=(len(cal["scores"]) + 1) // 20,
                    cs_kappa="+inf" if math.isinf(cal["kappa"]) else cal["kappa"],
                    cs_no_prediction=cal["cal_no_prediction"],
                    cs_positive=cal["kappa"] > 0, invalid_ref=sum(not r["ref_valid"] for r in refs),
                    cs_paired_saving=summaries["WarmFullDomain"]["service_sec"]
                    - summaries["CS-Warm-Fixed"]["service_sec"])
        if g in SCIP_GRAPHS or micro:
            scip = [_load(root, STAGES[5], g, i) for i in range(n)]
            def matched(engine, a, i):
                return engine[a]["scores"][i]["service_sec"] - engine["Cold"]["scores"][i]["service_sec"]
            engines = {a: _arm_summary([r["runs"][a] for r in scip], refs) for a in PAIRED}
            data.update(scip=engines, scip_minus_highs_did={
                a: fmean(matched(engines, a, i) - matched(summaries, a, i) for i in range(n))
                for a in PAIRED})
        graphs[g] = data
    if not micro:
        edge_sets = {digest(sorted(_load(root, STAGES[1], g)["edges"])) for g in graphs}
        if len(edge_sets) != len(GRAPHS):
            raise ValueError("duplicate graph")
    scenarios = {}
    for key, *_ in _settings():
        diffs = {g: v["economics"][key]["saving"] for g, v in graphs.items()}
        scenarios[key] = dict(differences=diffs, mean_saving=fmean(diffs.values()),
                              worst_loss=max(0., -min(diffs.values())),
                              leave_one_out={} if micro else {
                                  g: fmean(v for h, v in diffs.items() if h != g) for g in graphs})
    primary = scenarios["binary_marginal/200/train_only"]
    return dict(formal=not micro, n_target=n, primary=primary,
                clears_threshold=not micro and primary["mean_saving"] > .25,
                graphs=graphs, scenarios=scenarios)


def target_gate(spent_sec, round_sec, max_pool_workers=96):
    """Choose target count first, then the largest jointly admissible pool."""
    if not (0 <= spent_sec <= LIMIT_SEC and 0 < round_sec < math.inf
            and type(max_pool_workers) is int and max_pool_workers > 0):
        raise ValueError("invalid resource telemetry")
    candidates = {str(n): spent_sec + 600 + 1.2 * n * round_sec for n in (48, 32)}
    for n in (48, 32):
        counts = stage_counts(n)
        for width in WORKER_CAP_LADDER:
            if width > max_pool_workers:
                continue
            caps = target_workers(n, width)
            workers = sum(caps.values())
            if (candidates[str(n)] + SUPERVISOR_SLACK_SEC * workers > LIMIT_SEC
                    or spent_sec + MIN_CAP_SEC * workers > LIMIT_SEC):
                continue
            spent = spent_sec
            for stage, w in caps.items():
                reserve = downstream_reserve_sec(stage, n, caps)
                try:
                    worker_cap_sec(spent, counts[stage], counts[stage], w,
                                   reserve_sec=reserve, pool_workers=w)
                except ValueError:
                    break
                spent += MIN_CAP_SEC * w
            else:
                return n, candidates, caps
    return 0, candidates, {}


def _project_round(cal, paired):
    cv = cal["policy"]["train"]["cv"]
    n = len(cal["scores"])
    model_time = cal["cal_map_sec"] / n
    # Six observed service means, plus warm and monitored arms priced at the
    # measured calibration monitor mean. Stage 4 reserves two times HiGHS.
    return (cal["cal_sec"] / n + math.fsum(cv["mean_return_by_arm"].values())
            + 2 * cal["cs_cal_sec"] / n + model_time
            + (2 * sum(cv["mean_return_by_arm"][a] for a in PAIRED) + model_time if paired else 0.))


def _compute(root, stage, g, i, n, micro, *, before_publish=None):
    if stage == STAGES[0]:
        inst = _instance(g, "train", i, micro)
        return fd.make_reference(inst, inst.seed, training=True)
    if stage == STAGES[1]:
        return _train(root, g, micro)
    if stage == STAGES[2]:
        return _cal_row(root, g, i, micro)
    if stage == STAGES[3]:
        return _calibrate(root, g, micro, before_publish=before_publish)
    if stage in STAGES[4:6]:
        return _target(root, g, i, micro, stage == STAGES[5])
    return _aggregate(root, n, micro)


def _file_digest(path):
    check = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            check.update(block)
    return check.hexdigest()


def _check_item(info, parents, stage, g, i, payload_hash):
    if (not isinstance(info, dict) or info.get("parent") not in parents
            or info.get("stage") != stage or info.get("key") != _key(g, i)
            or info.get("digest") != payload_hash):
        raise ValueError("corrupt or stale item")
    folds = f"stage1-fit/{g}/000.folds"
    required = {STAGES[1]: {folds, f"before_cal/{g}.json"},
                STAGES[3]: {f"decisions/{g}.json"}, STAGES[-1]: {"report.json"}}
    artifacts = info.get("artifacts", {})
    if (not isinstance(artifacts, dict) or set(artifacts) != required.get(stage, set())
            or (stage == STAGES[1] and info.get("folds_sha256") != artifacts[folds])):
        raise ValueError("incorrect required stage artifacts")
    return artifacts


def _item_metadata(path, prev, stage, g, i, *, allowed_parents=None):
    info = json.loads(path.with_suffix(".json").read_bytes())
    parents = {prev["sha256"]} if allowed_parents is None else allowed_parents
    artifacts = _check_item(info, parents, stage, g, i, _file_digest(path.with_suffix(".pkl")))
    for rel, expected in artifacts.items():
        if _file_digest(path.parents[2] / rel) != expected:
            raise ValueError("corrupt stage artifact")
    return info


def _entry_names(directory, *, files_only=False):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"expected a real directory: {directory}")
    entries = set()
    for path in directory.iterdir():
        if path.is_symlink() or not (path.is_file() or (not files_only and path.is_dir())):
            raise ValueError(f"unexpected evidence type: {path}")
        entries.add(path.name)
    return entries


def _check_parent_train(seal):
    keys = {_key(g, i) for g, i in stage_items(STAGES[0])}
    if (seal.get("stage") != STAGES[0] or seal.get("micro") is not False
            or seal.get("n_target") != 48 or seal.get("spent_sec") != design.V2_EXPECTED_TRAIN_SPENT_SEC
            or seal.get("parent") != design.V2_CODE_HASH or seal.get("code") != design.V2_CODE_HASH
            or not isinstance(seal.get("items"), dict) or set(seal["items"]) != keys
            or not isinstance(seal.get("telemetry"), dict) or set(seal["telemetry"]) != keys
            or seal.get("sha256") != design.V2_TRAIN_SEAL_INTERNAL_SHA256):
        raise ValueError("invalid v2 training seal")


def _verify_v2_train(src, seal):
    if _entry_names(src / STAGES[0]) != set(GRAPHS):
        raise ValueError("incomplete v2 training graphs")
    claims = {f"{i:03d}.claim" for i in range(60)}
    for g in GRAPHS:
        names = _entry_names(src / STAGES[0] / g, files_only=True)
        if not _TRAIN_FILES <= names <= _TRAIN_FILES | claims:
            raise ValueError(f"unexpected v2 training inventory for {g}")
    for g, i in stage_items(STAGES[0]):
        path, key = _path(src, STAGES[0], g, i), _key(g, i)
        raw = path.with_suffix(".json").read_bytes()
        data = path.with_suffix(".pkl").read_bytes()
        info = json.loads(raw)
        _check_item(info, {design.V2_CODE_HASH}, STAGES[0], g, i, sha256(data).hexdigest())
        if (info["digest"] != seal["items"][key] or digest(info) != seal["telemetry"][key]
                or _json(info) != raw):
            raise ValueError(f"v2 training evidence changed at {key}")
        row = pickle.loads(data)
        if (not isinstance(row, dict)
                or row.get("instance_sha256") != sb.instance_sha256(_instance(g, "train", i, False))
                or row.get("solver_seed") != seed_for(g, "train", i, False)):
            raise ValueError(f"wrong v2 training reference at {key}")


def _validate_fit_claim(data, expected_host, expected_parent):
    host, stamp, parent = data.decode("ascii").split()
    timestamp = float(stamp)
    if (host != expected_host or not math.isfinite(timestamp) or timestamp <= 0
            or parent != expected_parent):
        raise ValueError("invalid fit claim")


def _check_fit_claim(data, voucher, g):
    index = GRAPHS.index(g)
    tasks = voucher["scheduler_attestation_summary"]["tasks"]
    nodes = [task["node"] for task in tasks.values()
             if task["stage"] == STAGES[1] and task["start"] <= index < task["end"]]
    if len(nodes) != 1:
        raise ValueError(f"incorrect v2 fit claim for {g}")
    _validate_fit_claim(data, nodes[0], design.V2_TRAIN_SEAL_INTERNAL_SHA256)
    return nodes[0]


def _claim_evidence(data):
    claim_hash = sha256(data).hexdigest()
    if claim_hash != design.V2_SIOUX_CLAIM_SHA256:
        raise ValueError("v2 Sioux claim changed since the witness")
    return dict(graph=V2_RECOVERY_GRAPH, completed=False, claim_sha256=claim_hash,
                claim_text=data.decode("ascii"), claim_bytes_b64=base64.b64encode(data).decode("ascii"))


def _sioux_evidence(src, voucher):
    directory = src / STAGES[1] / V2_RECOVERY_GRAPH
    if _entry_names(directory, files_only=True) != {"000.claim"}:
        raise ValueError("expected only the witnessed v2 Sioux claim")
    data = (directory / "000.claim").read_bytes()
    _check_fit_claim(data, voucher, V2_RECOVERY_GRAPH)
    return _claim_evidence(data)


def _v2_fit_paths(g):
    base = Path(STAGES[1]) / g
    files = {ext: base / f"000.{ext}" for ext in ("pkl", "folds", "json")}
    files["before_cal"] = Path("before_cal") / f"{g}.json"
    return files


def _verify_v2_fit(src, voucher, g):
    files = _v2_fit_paths(g)
    base = Path(STAGES[1]) / g
    files["claim"] = base / "000.claim"
    if _entry_names(src / base, files_only=True) != {p.name for p in files.values() if p.parent == base}:
        raise ValueError(f"incomplete or contradictory v2 fit for {g}")
    data = {key: (src / rel).read_bytes() for key, rel in files.items()}
    hashes = {f"{key}_sha256": sha256(raw).hexdigest() for key, raw in data.items()}
    # v2 has no fit settlement. Bind even the metadata itself to the pre-edit witness.
    if hashes != design.V2_FIT_WITNESS[g]:
        raise ValueError(f"v2 fit differs from independent witness for {g}")
    info = json.loads(data["json"])
    artifacts = _check_item(info, {design.V2_TRAIN_SEAL_INTERNAL_SHA256}, STAGES[1], g, 0,
                            hashes["pkl_sha256"])
    if (info.get("host") != _check_fit_claim(data["claim"], voucher, g)
            or any(artifacts[str(files[k])] != hashes[f"{k}_sha256"] for k in ("folds", "before_cal"))):
        raise ValueError(f"invalid v2 fit artifacts for {g}")
    fit = pickle.loads(data["pkl"])
    before = json.loads(data["before_cal"])
    if (fit.get("folds_sha256") != info["folds_sha256"] or before != fit.get("before_cal")
            or before != _replay_folds(fit, data["folds"], g, False)
            or len(before["choices"]) != 24 or before["preprobe"] is not None):
        raise ValueError(f"v2 fit replay mismatch for {g}")
    return dict(hashes, telemetry_sha256=digest(info))


def _train_origin(manifest):
    return dict(manifest_sha256=manifest["sha256"],
                v2_seal_raw_sha256=design.V2_TRAIN_SEAL_RAW_SHA256,
                v2_seal_internal_sha256=design.V2_TRAIN_SEAL_INTERNAL_SHA256)


def _import_payloads(manifest, train):
    """Yield fixed relative paths and the raw digests verified in the read-only pass."""
    for g, i in stage_items(STAGES[0]):
        key = _key(g, i)
        base = Path(STAGES[0]) / key
        yield base.with_suffix(".pkl"), train["items"][key]
        # The parent training metadata was required to use canonical JSON.
        yield base.with_suffix(".json"), train["telemetry"][key]
    for g in V2_IMPORTED_FIT_GRAPHS:
        for field, rel in _v2_fit_paths(g).items():
            yield rel, manifest["imported_fit_graphs"][g][f"{field}_sha256"]


def verify_v2_import_readonly(v2_out, voucher_bytes, dst_out, child_release_pin):
    """Prove the full inheritance before publishing even the budget transfer."""
    from experiments.dispatch_or_upgrade_cluster import _check_publication

    src, dst = v2_out.resolve(), dst_out.resolve()
    if (dst.is_relative_to(src.parent) or src.is_relative_to(dst.parent)
            or v2_out.is_symlink() or dst_out.is_symlink()):
        raise ValueError("unsafe or overlapping evidence trees")
    _recovery_inventory(dst, complete=False, partial=True)
    voucher = _checked_record(voucher_bytes)
    code = _code_hash()
    if (voucher.get("schema") != "or_upgrade_v2_termination_voucher_v1"
            or voucher.get("parent_retired") is not True
            or voucher.get("parent_root") != str(src.parent) or voucher.get("child_root") != str(dst.parent)
            or voucher.get("parent_commit") != design.V2_PARENT_COMMIT
            or voucher.get("parent_release_sha256") != design.V2_RELEASE_SHA256
            or voucher.get("parent_code_hash") != design.V2_CODE_HASH
            or voucher.get("child_release_sha256") != child_release_pin
            or voucher.get("child_code_hash") != code
            or voucher.get("witness_snapshot_sha256") != design.V2_FORENSIC_WITNESS_SHA256
            or voucher.get("carried_spent_sec") != design.V2_EXPECTED_CARRIED_SPENT_SEC):
        raise ValueError("unbound v2 termination voucher")
    if (_entry_names(src) != {STAGES[0], "stage1-train.json", STAGES[1], "before_cal"}
            or _entry_names(src / "before_cal", files_only=True) != {f"{g}.json" for g in V2_IMPORTED_FIT_GRAPHS}
            or _entry_names(src / STAGES[1]) != set(GRAPHS)):
        raise ValueError("incomplete or non-training v2 output")
    evidence = _sioux_evidence(src, voucher)
    raw = (src / "stage1-train.json").read_bytes()
    if sha256(raw).hexdigest() != design.V2_TRAIN_SEAL_RAW_SHA256:
        raise ValueError("changed v2 training seal bytes")
    train = _checked_record(raw)
    _check_parent_train(train)
    _verify_v2_train(src, train)
    fits = {g: _verify_v2_fit(src, voucher, g) for g in V2_IMPORTED_FIT_GRAPHS}
    manifest = dict(schema="or_upgrade_v2_import_manifest_v1",
                    parent_release_sha256=design.V2_RELEASE_SHA256, parent_code_hash=design.V2_CODE_HASH,
                    child_release_sha256=child_release_pin, child_code_hash=code,
                    termination_voucher_sha256=sha256(voucher_bytes).hexdigest(),
                    v2_train_seal_raw_sha256=design.V2_TRAIN_SEAL_RAW_SHA256,
                    v2_train_seal_internal_sha256=train["sha256"], train_items=train["items"],
                    imported_fit_graphs=fits, recovery_graph_evidence=evidence,
                    downstream_absent_verified=True)
    manifest["sha256"] = digest(manifest)
    del train["sha256"]
    train.update(parent=manifest["sha256"], code=code, imported_from_v2=_train_origin(manifest))
    train["sha256"] = digest(train)
    for rel, expected in _import_payloads(manifest, train):
        path = dst / rel
        if path.exists() and _file_digest(path) != expected:
            raise ValueError(f"conflicting child payload at {rel}")
    _check_publication(dst / "v2_import_manifest.json", _json(manifest))
    _check_publication(dst / "stage1-train.json", _json(train))
    return manifest, train


def _check_payload_publication(path, data=None):
    """Validate both names without changing the tree during import preflight."""
    partial = path.with_name(path.name + ".partial")
    if path.is_symlink() or partial.is_symlink():
        raise ValueError("linked payload publication")
    published = path.exists()
    if published:
        current = path.read_bytes()
        if data is not None and current != data:
            raise ValueError(f"conflicting child payload at {path}")
        if partial.exists() and partial.read_bytes() != current:
            raise ValueError(f"conflicting partial payload at {path}")
    elif partial.exists():
        raise ValueError("interrupted incomplete payload publication")
    return partial, published


def _save_idempotent(path, data):
    """Publish a verified import payload under both dispatcher locks."""
    partial, published = _check_payload_publication(path, data)
    if published:
        if partial.exists():
            partial.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with partial.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.link(partial, path)
    partial.unlink()


def _commit_v2_import(v2_out, dst_out, verified):
    """Under both dispatcher locks, copy only the bytes proved by the first pass."""
    from experiments.dispatch_or_upgrade_cluster import _save_idempotent as save_record

    manifest, train = verified
    for rel, expected in _import_payloads(manifest, train):
        data = (v2_out / rel).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"v2 payload changed during import at {rel}")
        _save_idempotent(dst_out / rel, data)
    save_record(dst_out / "v2_import_manifest.json", _json(manifest))
    save_record(dst_out / "stage1-train.json", _json(train))


def _recovery_metadata(root):
    if root.is_symlink() or any(p.is_symlink() or not p.is_file() or p.with_suffix(".partial").exists()
                                for p in (root / "v2_import_manifest.json", root / "stage1-train.json")):
        raise ValueError("missing, linked or incomplete recovery inputs")
    manifest = _checked_record((root / "v2_import_manifest.json").read_bytes())
    train = _read_seal(root, STAGES[0])
    evidence = manifest.get("recovery_graph_evidence")
    if not isinstance(evidence, dict) or not isinstance(evidence.get("claim_text"), str):
        raise ValueError("missing Sioux evidence")
    fits = manifest.get("imported_fit_graphs")
    if (manifest.get("schema") != "or_upgrade_v2_import_manifest_v1"
            or evidence != _claim_evidence(evidence["claim_text"].encode("ascii"))
            or manifest.get("child_code_hash") != train["code"]
            or manifest.get("parent_release_sha256") != design.V2_RELEASE_SHA256
            or manifest.get("parent_code_hash") != design.V2_CODE_HASH
            or manifest.get("v2_train_seal_raw_sha256") != design.V2_TRAIN_SEAL_RAW_SHA256
            or manifest.get("v2_train_seal_internal_sha256") != design.V2_TRAIN_SEAL_INTERNAL_SHA256
            or manifest.get("downstream_absent_verified") is not True
            or not isinstance(fits, dict) or set(fits) != set(V2_IMPORTED_FIT_GRAPHS)
            or manifest.get("train_items") != train.get("items")
            or train.get("parent") != manifest["sha256"]
            or train.get("imported_from_v2") != _train_origin(manifest)):
        raise ValueError("broken v2 import chain")
    for g, pins in fits.items():
        if (not isinstance(pins, dict) or not isinstance(pins.get("telemetry_sha256"), str)
                or pins != dict(design.V2_FIT_WITNESS[g], telemetry_sha256=pins["telemetry_sha256"])):
            raise ValueError(f"changed v2 fit witness or telemetry for {g}")
    # Neither a rewritten logical seal nor a rehashed manifest may change v2 telemetry.
    original = {k: v for k, v in train.items() if k not in ("sha256", "imported_from_v2")}
    original.update(code=design.V2_CODE_HASH, parent=design.V2_CODE_HASH)
    original["sha256"] = digest(original)
    _check_parent_train(original)
    return manifest, train


def _recovery_inputs(root):
    manifest, train = _recovery_metadata(root)
    for g, pins in manifest["imported_fit_graphs"].items():
        raw = _path(root, STAGES[1], g, 0).with_suffix(".json").read_bytes()
        if (sha256(raw).hexdigest() != pins["json_sha256"]
                or digest(json.loads(raw)) != pins["telemetry_sha256"]):
            raise ValueError(f"changed v2 fit witness or telemetry for {g}")
    return manifest, train


def _recovery_inventory(root, *, complete, partial=False):
    """Only an interrupted import may contain a subset of the expected child paths."""
    if partial and not root.exists():
        return

    def check(path, expected, *, files_only=False):
        present = _entry_names(path, files_only=files_only)
        if partial and files_only:
            # Only the locked copy pass may remove an identical post-link partial.
            for name in present - expected:
                payload = name.removesuffix(".partial")
                if payload in expected:
                    _check_payload_publication(path / payload)
                    present.remove(name)
        if present - expected or (not partial and present != expected):
            raise ValueError(f"unexpected or incomplete recovery tree at {path}")
        return present

    top = {STAGES[0], STAGES[1], "stage1-train.json", "v2_import_manifest.json", "before_cal"}
    if partial:
        # Both partial files must pass _check_publication before any retry writes.
        top.update({"stage1-train.partial", "v2_import_manifest.partial"})
    if complete and (root / "stage1-fit.json").exists():
        top.add("stage1-fit.json")  # idempotent seal publication
    entries = check(root, top)
    graphs = set(GRAPHS if complete else V2_IMPORTED_FIT_GRAPHS)
    if "before_cal" in entries:
        check(root / "before_cal", {f"{g}.json" for g in graphs}, files_only=True)
    if STAGES[0] in entries:
        for g in check(root / STAGES[0], set(GRAPHS)):
            check(root / STAGES[0] / g, _TRAIN_FILES, files_only=True)
    if STAGES[1] in entries:
        for g in check(root / STAGES[1], graphs):
            files = {"000.pkl", "000.json", "000.folds"}
            if g == V2_RECOVERY_GRAPH:
                files.add("000.claim")
            check(root / STAGES[1] / g, files, files_only=True)


def run_item(root: Path, stage: str, family: str, item_idx: int, *, micro=False):
    call = _require_execution(root, stage, micro, "run_item", family, item_idx)
    check_active = call.revalidate if call else None
    if check_active:
        check_active()  # Reject an expired context before creating a durable claim.
    if stage == RECOVERY_STAGE:
        if micro or type(item_idx) is not int or (family, item_idx) != (V2_RECOVERY_GRAPH, 0):
            raise ValueError("only the formal Sioux fit may be recovered")
        _, prev = _recovery_inputs(root)
        _recovery_inventory(root, complete=False)
        stage = STAGES[1]
    else:
        if stage in STAGES[:2] and (root / "v2_import_manifest.json").exists():
            raise ValueError("cannot rerun inherited Stage 1")
        prev = _barrier(root, stage, micro)
        if (family, item_idx) not in stage_items(stage, prev["n_target"], micro=micro):
            raise ValueError("unregistered release item")
    path = _path(root, stage, family, item_idx)
    if path.with_suffix(".json").exists():
        return _item_metadata(path, prev, stage, family, item_idx)
    if (root / f"{stage}.json").exists():
        raise ValueError("cannot append to sealed stage")
    path.parent.mkdir(parents=True, exist_ok=True)
    # A crash leaves a durable claim, never a silent rerun.
    start, cpu = time.monotonic(), time.process_time()
    with path.with_suffix(".claim").open("x") as f:
        f.write(f"{socket.gethostname()} {time.time()} {prev['sha256']}")
    try:
        if check_active:
            check_active()
        product = _compute(root, stage, family, item_idx, prev["n_target"], micro,
                           before_publish=check_active)
        info = dict(parent=prev["sha256"], key=_key(family, item_idx), stage=stage,
                    host=socket.gethostname(), python=platform.python_version(),
                    highs=highspy.Highs().version(), numpy=np.__version__)
        def artifact(file, data):
            _save(file, data, before_publish=check_active)
            info.setdefault("artifacts", {})[str(file.relative_to(root))] = sha256(data).hexdigest()

        if stage == STAGES[1]:
            # Keep the bulk CV receipts separate from the model read on every job.
            data = pickle.dumps(product.pop("folds"), protocol=5)
            info["folds_sha256"] = product["folds_sha256"] = sha256(data).hexdigest()
            artifact(path.with_suffix(".folds"), data)
            artifact(root / "before_cal" / f"{family}.json", _json(product["before_cal"]))
        if stage == STAGES[3]:
            artifact(root / "decisions" / f"{family}.json", _json(product["policy"]))
            info["round_sec"] = _project_round(product, family in SCIP_GRAPHS)
        if stage == STAGES[5]:
            info["pyscipopt"] = product["pyscipopt"]
        if stage == STAGES[-1]:
            artifact(root / "report.json", _json(product))
        data = pickle.dumps(product, protocol=5)
        _save(path.with_suffix(".pkl"), data, before_publish=check_active)
        info.update(digest=sha256(data).hexdigest(), wall_sec=time.monotonic() - start,
                    cpu_sec=time.process_time() - cpu)
        _save(path.with_suffix(".json"), _json(info), before_publish=check_active)
        return info
    except Exception as exc:
        _save(path.with_suffix(".failure"), _json(dict(error=repr(exc), wall_sec=time.monotonic() - start)))
        raise


def _recovery_fit_item(path, prev, g, manifest):
    if g == V2_RECOVERY_GRAPH:
        info = _item_metadata(path, prev, STAGES[1], g, 0)
        _validate_fit_claim(path.with_suffix(".claim").read_bytes(), info.get("host"), prev["sha256"])
        return info
    info = _item_metadata(path, prev, STAGES[1], g, 0,
                          allowed_parents={manifest["v2_train_seal_internal_sha256"]})
    expected = manifest["imported_fit_graphs"][g]
    if (_file_digest(path.with_suffix(".json")) != expected["json_sha256"]
            or info["digest"] != expected["pkl_sha256"] or digest(info) != expected["telemetry_sha256"]
            or info["folds_sha256"] != expected["folds_sha256"]
            or info["artifacts"][f"before_cal/{g}.json"] != expected["before_cal_sha256"]):
        raise ValueError(f"inherited fit changed for {g}")
    return info


def _verify_imported_fit_metadata(seal, manifest):
    keys = {_key(g, 0) for g in GRAPHS}
    if (seal.get("import_manifest_sha256") != manifest["sha256"]
            or any(not isinstance(seal.get(k), dict) or set(seal[k]) != keys for k in ("items", "telemetry"))):
        raise ValueError("incomplete or unbound recovered fit")
    for g, pins in manifest["imported_fit_graphs"].items():
        key = _key(g, 0)
        if (seal["items"][key] != pins["pkl_sha256"]
                or seal["telemetry"][key] != pins["telemetry_sha256"]):
            raise ValueError(f"unwitnessed logical fit for {g}")


def _verify_imported_fit_seal(root, seal, manifest):
    """Full physical audit at the successor barrier, outside model-load timing."""
    _verify_imported_fit_metadata(seal, manifest)
    for g, pins in manifest["imported_fit_graphs"].items():
        for field, rel in _v2_fit_paths(g).items():
            if _file_digest(root / rel) != pins[f"{field}_sha256"]:
                raise ValueError(f"unwitnessed imported fit artifact at {rel}")


def _gate_telemetry(spent, n, caps):
    # The scheduler has no live geometry at this barrier. Record the full-width
    # caps assuming every earlier pool consumes its entire reservation.
    thresholds = {}
    for width in WORKER_CAP_LADDER:
        if width <= TARGET_MAX_POOL_WORKERS:
            workers = 2 * width + 1
            thresholds[str(width)] = dict(max_projected_sec=LIMIT_SEC - SUPERVISOR_SLACK_SEC * workers,
                                          min_remaining_sec=MIN_CAP_SEC * workers)
    budgets, cumulative = {}, spent
    for stage, workers in caps.items():
        total = stage_counts(n)[stage]
        reserve = downstream_reserve_sec(stage, n, caps)
        cap = worker_cap_sec(cumulative, total, total, workers, reserve_sec=reserve, pool_workers=workers)
        budgets[stage] = dict(workers=workers, downstream_reserve_sec=reserve,
                              cap_sec=cap, net_sec=cap - SUPERVISOR_SLACK_SEC)
        cumulative += workers * cap
    return dict(remaining_budget_sec=LIMIT_SEC - spent, max_pool_workers=TARGET_MAX_POOL_WORKERS,
                gate_thresholds=thresholds, target_budget_at_full_caps=budgets)


def _verified_round(path, info, g):
    """Check the exact bytes used to reconstruct this graph's gate contribution."""
    data = path.with_suffix(".pkl").read_bytes()
    if sha256(data).hexdigest() != info["digest"]:
        raise ValueError(f"calibration product changed for {g}")
    recomputed = _project_round(pickle.loads(data), g in SCIP_GRAPHS)
    if (not math.isfinite(recomputed) or recomputed <= 0
            or type(info.get("round_sec")) not in (int, float) or info["round_sec"] != recomputed):
        raise ValueError(f"invalid calibration round_sec for {g}")
    return recomputed


def finish_stage(root: Path, stage: str, spent_sec: float, *, micro=False):
    call = _require_execution(root, stage, micro, "finish_stage")
    if call:
        if type(spent_sec) is not int or spent_sec != call.expected_spent_sec:
            raise ValueError("cumulative spending differs from dispatcher expenditure")
        call.revalidate()
    recovery = stage == RECOVERY_STAGE
    if recovery:
        if micro or not 0 < spent_sec - design.V2_EXPECTED_CARRIED_SPENT_SEC <= design.SIOUX_RECOVERY_CAP_SEC:
            raise ValueError("recovery requires formal cumulative spending")
        manifest, prev = _recovery_inputs(root)
        _recovery_inventory(root, complete=True)
        stage = STAGES[1]
    else:
        if stage in STAGES[:2] and (root / "v2_import_manifest.json").exists():
            raise ValueError("cannot reseal inherited Stage 1")
        prev = _barrier(root, stage, micro)
    if not prev["spent_sec"] <= spent_sec <= LIMIT_SEC:
        raise ValueError("invalid cumulative allocation")
    items, telemetry, by_graph = {}, {}, {}
    for g, i in stage_items(stage, prev["n_target"], micro=micro):
        path = _path(root, stage, g, i)
        info = (_recovery_fit_item(path, prev, g, manifest) if recovery
                else _item_metadata(path, prev, stage, g, i))
        if stage == STAGES[3] and not micro:
            by_graph[g] = _verified_round(path, info, g)
        items[_key(g, i)] = info["digest"]
        telemetry[_key(g, i)] = digest(info)
    n, projection, max_workers = prev["n_target"], {}, None
    if stage == STAGES[3] and not micro:
        forecast = sum(by_graph.values())
        n, projection, max_workers = target_gate(spent_sec, forecast, max_pool_workers=TARGET_MAX_POOL_WORKERS)
    seal = dict(stage=stage, micro=micro, n_target=n, parent=prev["sha256"], code=_code_hash(),
                spent_sec=spent_sec, items=items, telemetry=telemetry, projected_sec=projection)
    if max_workers is not None:
        seal.update(max_workers=max_workers, round_sec=forecast, round_sec_by_graph=by_graph,
                    **_gate_telemetry(spent_sec, n, max_workers))
    if recovery:
        seal.update(import_manifest_sha256=manifest["sha256"],
                    imported_keys=[_key(g, 0) for g in V2_IMPORTED_FIT_GRAPHS],
                    recovered_keys=[_key(V2_RECOVERY_GRAPH, 0)])
    seal["sha256"] = digest(seal)
    _save(root / f"{stage}.json", _json(seal), before_publish=call.revalidate if call else None)
    if recovery:
        # The dispatcher cannot settle the physical stage until every replay succeeds.
        for g in GRAPHS:
            _stage1_only_replay(root, g)
    return seal


def _replay_folds(fit, data, family, micro):
    if sha256(data).hexdigest() != fit.get("folds_sha256"):
        raise ValueError("damaged training folds")
    train = fit["train"]
    obs = train["cv"]
    if (obs["n_cal"] != (6 if micro else 59) or obs["seed"] != seed_for(family, "cv", micro=micro)
            or not 0 <= obs["oof_outside_wall_sec"] <= obs["oof_sim_wall_sec"] < math.inf):
        raise ValueError("invalid training-only telemetry")
    cv = fd.summarize_voi(pickle.loads(data), obs["n_cal"], obs["seed"], obs["oof_outside_wall_sec"])
    cv["oof_sim_wall_sec"] = obs["oof_sim_wall_sec"]
    if cv != obs:
        raise ValueError("training-only forecast mismatch")
    replay = selector_seal(dict(train, cv=cv))
    if replay != fit.get("before_cal"):
        raise ValueError("training-only selector mismatch")
    return replay


def replay_training(root, family):
    """Read only Stage 1, recomputing every VOI forecast from its fold observations."""
    seal, pins = _verify_fit_manifest_for_graph(root, family)
    files = _v2_fit_paths(family)
    raw = {k: (root / files[k]).read_bytes() for k in ("json", "folds", "before_cal")}
    if pins is not None:
        for field, data in raw.items():
            if sha256(data).hexdigest() != pins[f"{field}_sha256"]:
                raise ValueError(f"unwitnessed training artifact at {files[field]}")
    key = _key(family, 0)
    info = json.loads(raw["json"])
    parent = design.V2_TRAIN_SEAL_INTERNAL_SHA256 if pins is not None else seal["parent"]
    artifacts = _check_item(info, {parent}, STAGES[1], family, 0, seal["items"][key])
    if (digest(info) != seal["telemetry"][key] or any(
            sha256(raw[k]).hexdigest() != artifacts[str(files[k])] for k in ("folds", "before_cal"))):
        raise ValueError("changed training metadata or artifact")
    fit = _read_fit(root, family, seal, pins)
    replay = _replay_folds(fit, raw["folds"], family, seal["micro"])
    if replay != json.loads(raw["before_cal"]):
        raise ValueError("training-only decision mismatch")
    return replay


def replay_selector(root, family):
    """Replay only the two sealed information sets. No service or probe reads."""
    record = json.loads((root / "decisions" / f"{family}.json").read_bytes())
    decision = selector_seal(record["train"], record["preprobe"])
    if decision != record:
        raise ValueError("selector replay mismatch")
    return dict(before_cal=selector_seal(record["train"])["sha256"],
                before_probes=decision["sha256"])


def _smoke_stage(root, stage, start):
    prev = _barrier(root, stage, True)
    for g, i in stage_items(stage, 4, micro=True):
        run_item(root, stage, g, i, micro=True)
    return finish_stage(root, stage, max(prev["spent_sec"], time.monotonic() - start), micro=True)


def _stage1_only_replay(root, family):
    """Rebuild forecasts before the scratch tree contains any later data."""
    allowed = {"before_cal", *STAGES[:2], *(f"{s}.json" for s in STAGES[:2])}
    entries = {path.name for path in root.iterdir()}
    if "v2_import_manifest.json" in entries:
        allowed.add("v2_import_manifest.json")
    if entries != allowed:
        raise ValueError("Stage 1 replay requires an isolated training tree")
    replay = replay_training(root, family)
    saved = json.loads((root / "before_cal" / f"{family}.json").read_bytes())
    if replay != saved or replay["preprobe"] is not None:
        raise ValueError("training-only decision mismatch")
    return dict(before_cal=replay["sha256"], selector=replay["schema"],
                scenario_count=len(replay["choices"]), root_entries=sorted(entries),
                later_stage_files=0, matches_saved=True)


def _expense_reconciliation(graph):
    """Audit the published economic totals against the selected arm's mean Y."""
    rows = {}
    for key, contract, n, owner in _settings():
        bill = graph["economics"][key]
        arm = bill["action"]
        board = CONTRACTS[1] if arm in fd.CRC_ORDERS else CONTRACTS[0]
        service = graph[board][arm]["service_sec"]
        increments, setup = bill["setup_increments"], bill["setup_sec"]
        setup_residual = sum(increments) - setup
        total_residual = bill["policy_total"] - (service + setup / n)
        if len(increments) != 4 or setup_residual != 0. or total_residual != 0.:
            raise ValueError(f"expense reconciliation failed for {key}")
        rows[key] = dict(contract=contract, N=n, ownership=owner, action=arm,
                         setup_increments=increments, setup_sec=setup, service_sec=service,
                         policy_total=bill["policy_total"], setup_residual=setup_residual,
                         policy_total_residual=total_residual)
    return rows


def _trigger_control(root, backend="highs"):
    """Positive control only. Six rows force the actual CS threshold to zero."""
    from src.stalactite.mcnf_localization import extract_mcnf_predecision_features
    from dataclasses import asdict

    # The two extra LSTM controls use fresh monitors in the training process.
    # Load just the local SCIP binding here to avoid importing Torch twice.
    version = None
    if backend == "scip":
        sys.path.append(str(SMOKE_SITE))
        try:
            import pyscipopt
        finally:
            sys.path.pop()
        version = pyscipopt.__version__
        if version != "6.2.1":
            raise ImportError("SCIP callback control requires PySCIPOpt 6.2.1")
    model = _load(root, STAGES[1], GRAPHS[0])["model"]["cs"]
    inst = _instance(GRAPHS[0], "target", 0, True)
    started = time.monotonic()
    lp = extract_mcnf_predecision_features(inst, deadline_monotonic=started + 30.).z_lp
    monitor = fd.CSWarmFixed(model, lp, kappa=1., origin_mono=started)
    result = sb.solve_mcnf_unified(
        inst, backend=backend, solver_seed=inst.seed, warm_start_y=np.ones(inst.n_arcs),
        require_pyscipopt=True, cs_callback=monitor,
        initial_full_lp_bound=lp, origin_mono=started)
    r = result.first_delivery
    if not (r.issued and r.cert_type == "conformal_early_stop" and r.trigger_source == "callback"
            and 0 <= r.pred_gap_at_issue < 1 and not fd.certified(r.u_verified, r.l_verified)
            and sb.verify_mcnf_primal_solution(inst, r.col_values)["cost"] == r.u_verified):
        raise RuntimeError("live CS control failed")
    return dict(formal=False, kappa=1., hint="all-open", seed=inst.seed, ticks=len(monitor.ticks),
                highs_version=highspy.Highs().version(), pyscipopt_version=version,
                status=result.status, receipt=_compact(asdict(r)), crossing_history=result.crossing_history)


def _compact(receipt):
    # Lossless IEEE binary64 columns, independently auditable after scratch cleanup.
    raw = np.asarray(receipt["col_values"] or (), dtype="<f8").tobytes()
    return dict({k: v for k, v in receipt.items() if k not in ("col_values", "repaired_witness")},
                columns_sha256=sha256(raw).hexdigest(), n_columns=len(raw) // 8,
                columns_f64le_zlib_base64=base64.b64encode(zlib.compress(raw)).decode("ascii"))


def _mask_string(lb, ub):
    return "".join("." if l != u else str(int(l)) for l, u in zip(lb, ub))


def _restricted_delivery(inst, run):
    _audit_run(inst, run)
    receipt = run["first_delivery"]
    if not (receipt["issued"] and receipt["primal_verified"]
            and receipt["bound_scope"] == "restricted_domain"
            and receipt["cert_type"] == "deterministic_restricted"
            and receipt["l_source"] == "native_restricted_dual"):
        raise RuntimeError("missing verified restricted-domain control")
    entry = dict(receipt=_compact(receipt), crossing_history=run["crossing_history"],
                 highs_version=highspy.Highs().version())
    if run["backend"] == "scip":
        import pyscipopt
        if run["scip_binding"] != "pyscipopt" or pyscipopt.__version__ != "6.2.1":
            raise RuntimeError("restricted control requires PySCIPOpt 6.2.1")
        entry["pyscipopt_version"] = pyscipopt.__version__
    return entry


def _restricted_control(root):
    """Exercise h=1 by cycling the six genuine calibration rows to 19 slots.

    This repeated archive tests wiring only. Keep it out of all seven stages.
    As in training CV, charge each slot but solve identical probe requests once.
    """
    family = GRAPHS[0]
    rows = [_recover(_load(root, STAGES[2], family, i), family, "cal", i, True)
            for i in range(6)]
    archive = [rows[i % len(rows)] for i in range(19)]
    cache = {}

    def buy(i, j):
        row = archive[i]
        key = row["seed"], j
        if key not in cache:
            cache[key] = fd.probe_row(row, j)
        return cache[key]

    plan = fd.calibrate(archive, "UB-CRC-Probed", buy)
    cutoff = plan["cutoff_idx"]
    if not cache or plan["contradicted"] or not 0 < cutoff < len(fd.OPTSET_GAMMA_GRID) - 1:
        raise RuntimeError("missing positive-threshold probe control")
    probes = []
    for (seed, j), reply in cache.items():
        slots = [t["i"] for t in plan["trace"] if archive[t["i"]]["seed"] == seed
                 and t["grid_idx"] == j]
        row = archive[slots[0]]
        lb, ub, fixed = fd._mask(row["p_arc"], j)
        if not (fixed and reply["primal_verified"] and 0 <= reply["elapsed_sec"] <= 1.):
            raise RuntimeError("missing on-time restricted calibration witness")
        probes.append(dict(seed=seed, charged_slots=slots, mask=_mask_string(lb, ub),
                           l_ref=row["l_ref"], audit=_compact(reply["audit"]),
                           **{k: v for k, v in reply.items() if k != "audit"}))

    inst = _instance(family, "target", 0, True)
    bundle = _load(root, STAGES[1], family)["model"]
    run = fd.online_run(inst, plan["order"], bundle, inst.seed, cutoff)
    highs = _restricted_delivery(inst, run)
    shared = run["shared_input"]
    _save(root / "restricted-input.json", _json(shared))
    mask = _mask_string(shared["lb"], shared["ub"])
    fields = ("seed", "instance_id", "instance_sha256", "l_ref", "u_ref", "ref_valid", "idx_wit")
    return dict(formal=False, seed=inst.seed, arm=plan["order"], cutoff_idx=cutoff,
                gamma=fd.OPTSET_GAMMA_GRID[cutoff], mask=mask, n_fixed=len(mask) - mask.count("."),
                n_cal=plan["n_cal"], h=(plan["n_cal"] + 1) // 20, distinct_cal_rows=len(rows),
                calibration_rows=[dict({k: r[k] for k in fields}, p_arc=r["p_arc"].tolist()) for r in rows],
                cyclic_archive_seeds=[r["seed"] for r in archive], probe_limit_sec=1.,
                charged_probe_count=plan["probe_count"], charged_probe_wall_sec=plan["probe_wall_sec"],
                probes=probes, highs=highs)


def _smoke_receipts(root):
    result = {}
    for stage in STAGES[4:6]:
        entries = []
        for i in range(4):
            item = _load(root, stage, GRAPHS[0], i)
            info = json.loads(_path(root, stage, GRAPHS[0], i).with_suffix(".json").read_bytes())
            for a, run in item["runs"].items():
                shared = run["shared_input"]
                mask = _mask_string(shared["lb"], shared["ub"])
                entries.append(dict(seed=item["seed"], arm=a, receipt=_compact(run["first_delivery"]),
                                    crossing_history=run["crossing_history"],
                                    mask=mask, warm_start_lp_obj=run["warm_start_lp_obj"],
                                    warm_start_accepted=run["warm_start_accepted"],
                                    n_primal=run["n_primal_callbacks"], n_dual=run["n_dual_callbacks"]))
        issued = sum(e["receipt"]["issued"] for e in entries)
        hints = [e["warm_start_accepted"] for e in entries if e["arm"] != "Cold"]
        if not (issued == len(entries) and all(hints) and any(e["n_primal"] for e in entries)
                and any(e["n_dual"] for e in entries)
                and any(e["receipt"]["trigger_source"] == "callback" for e in entries)):
            raise RuntimeError(f"missing live evidence for {stage}")
        result[stage] = dict(issued=issued, runs=len(entries), warm_accepted=sum(hints),
                             highs_version=info["highs"], pyscipopt_version=info.get("pyscipopt"),
                             entries=entries)
    return result


def micro_smoke():
    start = time.monotonic()
    g = GRAPHS[0]
    verify_raw_manifest()
    with tempfile.TemporaryDirectory(prefix="bmp-or-micro-") as directory:
        root = Path(directory)
        for stage in STAGES[:2]:
            _smoke_stage(root, stage, start)
        isolated = _stage1_only_replay(root, g)
        for stage in STAGES[2:4]:
            _smoke_stage(root, stage, start)
        before = replay_selector(root, g)
        train = replay_training(root, g)
        if (before["before_cal"] != train["sha256"] or isolated["before_cal"] != train["sha256"]
                or any((root / stage).exists() for stage in STAGES[4:])):
            raise ValueError("selector was not sealed before target creation")
        _smoke_stage(root, STAGES[4], start)
        restricted = _restricted_control(root)
        # Stage 4 and the paired restricted solve use p3's own LP and MIP bindings.
        env = dict(os.environ, PYTHONPATH=str(SMOKE_SITE), PYTHONNOUSERSITE="1")
        subprocess.run([SMOKE_PYTHON, "-B", str(Path(__file__).resolve()), "_smoke-scip",
                        "--root", str(root), "--started", str(start)], check=True, env=env,
                       timeout=max(.01, 60 - (time.monotonic() - start)))
        restricted["scip"] = json.loads((root / "restricted-scip.json").read_bytes())
        if restricted["scip"]["receipt"]["mask_sha256"] != restricted["highs"]["receipt"]["mask_sha256"]:
            raise ValueError("control mask mismatch")
        _smoke_stage(root, "aggregate", start)
        after = replay_selector(root, g)
        if before != after or replay_training(root, g) != train:
            raise ValueError("selector changed with targets present")
        report = json.loads((root / "report.json").read_bytes())
        cal = _load(root, STAGES[3], g)
        seals = {s: _read_seal(root, s) for s in STAGES}
        summary = dict(formal=False, family=g, seed_base=999000, n_trn=12, n_cal=6, n_target=4,
                       code_hash=_code_hash(), v2_selector_active=train["schema"] == "ExAntePolicySelectorV2",
                       folds=3, selector_before_targets=before, selector_after_targets=after,
                       stage1_only_replay=isolated,
                       expense_reconciliation_24=_expense_reconciliation(report["graphs"][g]),
                       selector_invariant=True, cv=train["train"]["cv"], cs_kappa=cal["kappa"],
                       cs_control=_trigger_control(root), backends=_smoke_receipts(root),
                       restricted_domain_control=restricted,
                       scip_cs_control=_trigger_control(root, "scip"),
                       calibration=report["graphs"][g]["calibration"],
                       stage_summaries=seals, stage_sha256={s: seal["sha256"] for s, seal in seals.items()})
    summary["wall_sec"] = time.monotonic() - start
    if summary["wall_sec"] >= 60:
        raise TimeoutError("micro smoke exceeded 60 seconds")
    SMOKE_FILE.write_text(json.dumps(summary, allow_nan=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps(dict(wall_sec=summary["wall_sec"], selector=before,
                          backends={s: (r["issued"], r["runs"]) for s, r in summary["backends"].items()},
                          control=summary["cs_control"]["receipt"]["cert_type"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("stage", nargs="?", choices=("micro-smoke", "_smoke-scip"))
    stage.add_argument("--micro-smoke", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.micro_smoke or args.stage == "micro-smoke":
        micro_smoke()
        return
    if args.root is None or args.started is None:
        parser.error("the internal SCIP smoke requires --root and --started")
    _smoke_stage(args.root, STAGES[5], args.started)
    shared = json.loads((args.root / "restricted-input.json").read_bytes())
    inst = _instance(GRAPHS[0], "target", 0, True)
    run = fd.online_run(inst, shared["arm"], None, inst.seed, shared_input=shared)
    _save(args.root / "restricted-scip.json", _json(_restricted_delivery(inst, run)))


if __name__ == "__main__":
    main()
