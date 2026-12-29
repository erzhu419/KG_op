#!/usr/bin/env python3
"""Run the development study locally or one deterministic task shard at a time.

Prepare once in the shared output directory. Run workers with the same options
and distinct zero-based shard indices. The last worker reduces automatically.
The default stage also prepares any missing domains under an exclusive lock.
"""

from __future__ import annotations

import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import fcntl
import hashlib
import json
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import ndtr
from scipy.stats import beta, t

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "workflow" / "02_plan" / "protocol_manifest_v2.json"
sys.path.insert(0, str(PROJECT / "src"))
import archive_subspace_is as core
from archive_subspace_is import baselines, gates_and_estimators
from archive_subspace_is.benchmarks import make_ieee118_suite, make_kf49_suite, make_supply80_suite


DOMAINS = ("ieee118", "kf49", "supply80")
COST_SDS = (0.04, 0.08, 0.18, 0.35)
SEED = 20261229
MC = "crude_mc"
OMC = "omc_structural_trigger_is"
DEFENSIVE_OMC = "omc_structural_trigger_defensive"
CE = "archive_projected_ce_is"
AXIS = "axis_aligned_matched_rank"
STATIC = "rot_static_dis_nopilot"
SYMMETRIC = "as_dis_sym0_nopilot"
PRIMARY = "focused_G_C"
RULES = {"G_A": "G_A_hierarchical", "G_B": "G_B_pairwise",
         "G_C": "G_C_global_local_model_averaging"}
V1_BASELINES = (MC, "cold_full_ce_is", "cold_projected_ce_is", "deo_murthy_ssis",
                "naive_warm_is", "naive_warm_is_nondefensive", "zerosim_proxy_best_is",
                AXIS, "axis_aligned_tuned_rank", "unimodal_single", "unimodal_antipodal")
BASELINES = V1_BASELINES + (OMC, DEFENSIVE_OMC, CE, STATIC, SYMMETRIC)
RS_BASELINES = (MC, OMC, "cold_full_ce_is", "cold_projected_ce_is", "deo_murthy_ssis",
                CE, "naive_warm_is", "zerosim_proxy_best_is", AXIS, "axis_aligned_tuned_rank",
                "unimodal_single", "unimodal_antipodal", STATIC, SYMMETRIC)
RS_ARMS = (*RS_BASELINES, PRIMARY)
SAFETY_ARMS = (MC, SYMMETRIC, STATIC, "broad_G_C", PRIMARY, "focused_G_A", "focused_G_B", CE)
CURVE_ARMS = (MC, OMC, STATIC, PRIMARY)
METRICS = ("p_raw", "p_cv", "cvar_99")
RS_BUDGET = 256
POLICIES = 6
BOOTSTRAPS = 1000
REPLAY_FIELDS = (*METRICS, "cvar_upper", "ess", "abstained", "proposal_frac_zero",
                 "target_frac_zero_is")
POLICY_FIELDS = ("regret", "selected", "pcs_exact", "pcs_tol")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--domains", default=",".join(DOMAINS))
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--ieee-replay-block-size", type=int, default=20,
                        help="Replays per IEEE aligned, shift or response-curve work item")
    parser.add_argument("--stage", choices=("prepare", "run", "reduce", "all"), default="all")
    parser.add_argument("--kf49-data-dir", type=Path)
    parser.add_argument("--ieee-case-path", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--use-kf49-fixture", action="store_true", help="Synthetic unit-test data only")
    args = parser.parse_args()
    domains = [name.strip() for name in args.domains.split(",")]
    if set(domains) - set(DOMAINS) or len(set(domains)) != len(domains):
        parser.error(f"Specify distinct domains from {DOMAINS}")
    args.domains = [name for name in DOMAINS if name in domains]
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("Require 0 <= shard-index < num-shards")
    if args.ieee_replay_block_size < 1:
        parser.error("Require a positive IEEE replay block size")
    return args


def configuration(args):
    smoke = args.smoke
    if args.use_kf49_fixture and not smoke:
        raise ValueError("--use-kf49-fixture requires --smoke")
    return dict(
        protocol="2.0", seed=SEED, suite_seed=2026, smoke=smoke,
        ieee_replay_block_size=args.ieee_replay_block_size,
        domains=args.domains, num_shards=args.num_shards, use_kf49_fixture=args.use_kf49_fixture,
        n_archive=2 if smoke else 12, n_targets=2 if smoke else 12,
        n_archive_draws=256 if smoke else 4096, q0=0.05,
        n_oracle={d: 2000 if smoke else (40000 if d == "ieee118" else 80000)
                  for d in args.domains},
        budgets=[128, 256] if smoke else [128, 256, 512],
        dev_replays=4 if smoke else 80, null_replays=8 if smoke else 200,
        n_mc=400, k_max=8, alpha_rank=0.05, bootstrap_draws=BOOTSTRAPS,
        cost_sds=[] if smoke or "ieee118" not in args.domains else list(COST_SDS),
    )


def stream(domain, *indices):
    """Keep random streams independent of worker count, order and domain selection."""
    return np.random.SeedSequence([SEED, DOMAINS.index(domain), *indices])


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


@contextmanager
def atomic_file(path):
    """Publish only complete files, using a rename on the same filesystem."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            yield handle
            handle.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def json_value(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Unexpected JSON value {type(obj)}")


def write_json(path, obj):
    data = json.dumps(obj, default=json_value, allow_nan=False, separators=(",", ":"))
    with atomic_file(path) as handle:
        handle.write(data.encode())


def read_json(path):
    return json.loads(path.read_bytes())


def file_sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def source_provenance():
    sources = [Path(__file__).resolve(), *sorted((PROJECT / "src" / "archive_subspace_is").rglob("*.py"))]
    return dict(manifest_sha256=file_sha256(MANIFEST),
                source_sha256={str(path.relative_to(PROJECT)): file_sha256(path)
                               for path in sources})


def make_suite(args, cfg, domain, *, archive=False, basis=None, near_tie=False, cost_sd=None):
    options = dict(seed=cfg["suite_seed"], near_tie=near_tie, archive_basis=basis,
                   n_archive=cfg["n_archive"] if archive else 0,
                   n_targets=2 if near_tie else (4 if cost_sd is not None else cfg["n_targets"]))
    if domain == "ieee118":
        if args.ieee_case_path is not None:
            options["path"] = args.ieee_case_path
        if cost_sd is not None:
            options["cost_sd"] = cost_sd
        return make_ieee118_suite(**options)
    if domain == "kf49":
        return make_kf49_suite(**options, data_dir=args.kf49_data_dir,
                               use_fixture=args.use_kf49_fixture)
    return make_supply80_suite(**options)


def fit_archive(suite, cfg, domain):
    archive = core.collect_antithetic_archive(
        suite.archive_tasks, cfg["n_archive_draws"], np.random.default_rng(stream(domain, 0))
    )
    ops = {
        "m1": core.M1_sample_weighted_delta(archive, q0=cfg["q0"]),
        "m1b": core.M1b_capped_task_weighted_delta(archive, q0=cfg["q0"]),
        "m2": core.M2_indep_block_symmetrized_sq_excess(
            archive, threshold=0.0, rng=stream(domain, 1)
        ),
    }
    rank_options = {key: cfg[key] for key in ("k_max", "n_mc", "alpha_rank")}
    k = core.select_rank_wishart_interlacing(ops["m1"], rng=stream(domain, 2), **rank_options)
    kb = core.select_rank_wishart_interlacing(ops["m1b"], rng=stream(domain, 3), **rank_options)
    calls = sum(len(block[1]) for block in archive)
    meta = dict(k_wishart=k, k_wishart_m1b=kb,
                k_mp=core.select_rank_mp(ops["m1"], k_max=cfg["k_max"]),
                archive_calls=calls, amortization_ratio=calls / 256, operators={})
    arrays = {"archive_" + name: np.stack(rows)
              for name, rows in zip(("Z", "loss", "ids"), zip(*archive))}
    for name, op in ops.items():
        # All pooling ablations use the primary rank. M2 can have fewer positive roots.
        U = core.leading_subspace(op, k)
        modes, weights = core.fit_archive_modes(op.tail_Z, U, max_modes=6)
        arrays.update({name.upper() if name != "m1b" else "M1b": op.matrix,
                       "tail_" + name: op.tail_Z, "group_weights_" + name: op.group_weights,
                       "U_" + name: U, "modes_" + name: modes, "weights_" + name: weights})
        meta["operators"][name] = dict(n_tail=op.n_tail, task_counts=op.task_counts,
                                       rank=U.shape[1], n_modes=len(modes),
                                       eigenvalues=np.linalg.eigvalsh(op.matrix)[::-1])
    # Cache exactly the coordinate fits used by axis_aligned_archive_dis.
    # In particular, the predictive rank search sees only the archive rows.
    tail = ops["m1"].tail_Z
    meta["k_axis_tuned"] = baselines._tune_axis_rank(tail, cfg["k_max"])
    for name, rank in (("axis_matched", k), ("axis_tuned", meta["k_axis_tuned"])):
        U = core.fit_axis_aligned_subspace(tail, rank)
        arrays["U_" + name] = U
        arrays["modes_" + name], arrays["weights_" + name] = core.fit_archive_modes(tail, U)
    return meta, arrays


def projection(Z, hit, model):
    """Compare the static archive mixture with the empirical target tail eigenspace."""
    U = model["U_m1"]
    tail = Z[hit]
    rank = min(len(tail), U.shape[1])
    target = np.linalg.eigh(tail.T @ tail)[1][:, ::-1][:, :rank] if rank else U[:, :0]
    diag = core.compute_projection_and_leakage_diagnostics(
        Z, hit, U, model["modes_m1"], model["weights_m1"], U_true=target
    )
    # Undefined conditional estimates and vacuous bounds are not finite measurements.
    for key in ("delta", "ceiling", "vrf_ceiling"):
        diag[key] = [float(x) if np.isfinite(x) else None for x in diag[key]]
    for key in ("conditional_mean_weight", "second_moment", "variance_ratio"):
        if not np.isfinite(diag[key]):
            diag[key] = None
    diag.update(n_hits=len(tail), proposal=STATIC, D_over_delta=diag["ceiling"],
                rho_rms=np.sqrt(np.mean(diag["rho"] ** 2)) if rank else None)
    return diag


def policy_truth(costs):
    if costs.shape[1] != POLICIES:
        raise ValueError("Expected six policy columns")
    values = np.array([core.weighted_ru_cvar(col, np.ones(len(col))) for col in costs.T])
    best, second = np.sort(values)[:2]
    return dict(policy_cvar_true=values, best_two_gap=second - best, tol=0.02 * best)


def oracle(task, Z, model, group, near, save):
    """Use nominal independent rows. The RU standard error uses the fitted hinge."""
    if (group == "exact_null") != task.is_exact_null:
        raise ValueError("Exact-null labels disagree with the task group")
    directions, thresholds = task.omc_halfspaces()
    if task.is_exact_null:
        overlap = directions @ model["U_m1"]
        max_abs_overlap = np.max(np.abs(overlap), initial=0.0)
        if not max_abs_overlap < 1e-10:
            raise ValueError(f"{task.task_id} is not orthogonal to the fitted archive")
    if group == "aligned":
        costs = task.evaluate_policies(Z)
        save("policies", costs)
        losses = costs[:, 0] if task.domain == "ieee118" else task.evaluate(Z)
    else:
        losses = task.evaluate(Z)
    save("loss", losses)
    hit = losses > task.gamma
    n = len(Z)
    p = hit.mean()
    value, eta = core.weighted_ru_cvar(losses, np.ones(n), return_eta=True)
    S = ndtr(-thresholds / np.linalg.norm(directions, axis=1)).sum()
    truth = dict(task_id=task.task_id, domain=task.domain, truth_source="oracle_mc",
                 n_oracle=n, p_bank=p, p_true=p, cvar_99_bank=value,
                 p_se=np.sqrt(p * (1 - p) / n), frac_zero=np.mean(losses == 0),
                 cvar_99_true=value, cvar_99_se=np.maximum(losses - eta, 0).std(ddof=1)
                 / (0.01 * np.sqrt(n)), omc_S_sum=S)
    if task.is_exact_null:
        truth.update(p_true=task.p_null, p_se=0.0, archive_overlap=np.linalg.norm(overlap),
                     max_abs_overlap=max_abs_overlap)
        analytical = getattr(task, "analytical_truth", lambda: None)()
        if analytical is not None:
            truth.update(truth_source="analytical", p_true=analytical["p_true"],
                         cvar_99_true=analytical["cvar_99_true"], cvar_99_se=0.0)
    if group == "aligned" or group.startswith("rho_"):
        truth["projection"] = projection(Z, hit, model)
    if group == "aligned":
        truth.update(policy_truth(costs))
        if near is not None:
            close = near.evaluate_policies(Z)
            save("near_tie_policies", close)
            truth["near_tie"] = policy_truth(close)
    return truth


def task_groups(args, cfg, domain, suite, assigned=None):
    yield "aligned", suite.target_tasks
    yield "exact_null", suite.exact_null_tasks
    yield "shift", suite.shift_tasks
    if domain == "ieee118":
        for sd in cfg["cost_sds"]:
            group = f"rho_{sd}"
            if assigned is None or group in assigned:
                yield group, make_suite(args, cfg, domain, cost_sd=sd).target_tasks


def group_id(group):
    # Pair the cost-dispersion experiments across levels, holding the archive fixed.
    return 3 if group.startswith("rho_") else ("aligned", "exact_null", "shift").index(group)


def prepare_domain(args, cfg, domain, path):
    start = time.perf_counter()
    suite = make_suite(args, cfg, domain, archive=True)
    meta, model = fit_archive(suite, cfg, domain)
    meta["archive_wall_sec"] = time.perf_counter() - start
    U = model["U_m1"]
    if U.shape[1]:
        suite = make_suite(args, cfg, domain, archive=True, basis=U)
    near = make_suite(args, cfg, domain, near_tie=True).target_tasks
    meta["truths"] = {}
    # Stream individual NPY entries into the NPZ. Workers load only the fitted
    # proposal arrays, even when the oracle banks are several gigabytes.
    with atomic_file(path) as handle, ZipFile(handle, "w") as bank:
        def save(name, value):
            with bank.open(name + ".npy", "w") as entry:
                np.save(entry, value, allow_pickle=False)

        for name, value in model.items():
            save(name, value)
        for group, tasks in task_groups(args, cfg, domain, suite):
            truths = meta["truths"][group] = []
            for i, task in enumerate(tasks):
                prefix = f"{group}_{i}_"
                rng = np.random.default_rng(stream(domain, 4, group_id(group), i))
                Z = rng.standard_normal((cfg["n_oracle"][domain], task.d))
                save(prefix + "Z", Z)
                close = near[i] if group == "aligned" and i < len(near) else None
                truths.append(oracle(task, Z, model, group, close,
                                     lambda key, a: save(prefix + key, a)))
    return meta


def prepared_files(args, cfg, sources):
    folder = args.output_dir / "prepared"
    prepared = {}
    for domain in args.domains:
        data = folder / f"{domain}_prepared.npz"
        info = data.with_suffix(".json")
        # The archive and oracle banks do not depend on the partition.
        spec = {key: cfg[key] for key in ("protocol", "seed", "suite_seed", "smoke", "n_archive",
                                         "n_targets", "n_archive_draws", "q0", "k_max",
                                         "n_mc", "alpha_rank")}
        spec.update(domain=domain, n_oracle=cfg["n_oracle"][domain], **sources)
        if domain == "ieee118":
            spec["cost_sds"] = cfg["cost_sds"]
        if domain == "kf49":
            spec["use_fixture"] = args.use_kf49_fixture
        with locked(folder / f".{domain}.lock"):
            if not (info.exists() and data.exists()):
                if args.stage not in ("prepare", "all"):
                    raise FileNotFoundError(f"Run --stage prepare first for {domain}")
                meta = prepare_domain(args, cfg, domain, data)
                write_json(info, dict(spec=spec, npz_sha256=file_sha256(data), **meta))
            meta = read_json(info)
            if meta["spec"] != spec:
                raise ValueError(f"Incompatible {info}. Use a separate output directory.")
        # Hash outside the preparation lock so workers can verify large banks concurrently.
        if meta.get("npz_sha256") != file_sha256(data):
            raise ValueError(f"Prepared NPZ SHA-256 mismatch for {domain}")
        prepared[domain] = meta
    return prepared


def load_model(folder, domain):
    with np.load(folder / "prepared" / f"{domain}_prepared.npz", allow_pickle=False) as bank:
        return {key: bank[key] for key in bank.files
                if key.startswith(("U_", "modes_", "weights_")) or key == "tail_m1"}


def arm_matrix(domain, model):
    """Map reported names to a core estimator, positional arguments and options."""
    def fit(name):
        return tuple(model[prefix + name] for prefix in ("U_", "modes_", "weights_"))

    m1 = fit("m1")
    U, tail = m1[0], model["tail_m1"]
    focused = dict(pilot="focused", h_min=3)
    gate = dict(alpha=0.10, comp_scale=1.15, clip_cv=True, h_min=3)
    arms = {
        MC: (core.crude_mc, (), {}),
        OMC: (core.omc_structural_trigger_is, (),
              dict(defensive_alpha=0.0 if domain == "ieee118" else 0.10)),
        "cold_full_ce_is": (core.cold_full_ce_is, (), {}),
        "cold_projected_ce_is": (core.cold_projected_ce_is, (), {}),
        "deo_murthy_ssis": (core.deo_murthy_ssis, (), {}),
        CE: (core.archive_projected_ce_is, (U, tail), focused),
        "naive_warm_is": (core.naive_warm_is, m1, dict(alpha=0.10)),
        "naive_warm_is_nondefensive": (core.naive_warm_is, m1, dict(alpha=0.0)),
        "zerosim_proxy_best_is": (core.zerosim_proxy_best_is, (), {}),
        "unimodal_single": (core.unimodal_archive_dis_single, (U, tail), focused),
        "unimodal_antipodal": (core.unimodal_archive_dis_antipodal, (U, tail), focused),
        STATIC: (core.rot_static_dis_nopilot, m1, {}),
        SYMMETRIC: (core.as_dis_sym0_nopilot, m1, {}),
    }
    if domain == "ieee118":
        arms[DEFENSIVE_OMC] = (
            core.omc_structural_trigger_is, (), dict(defensive_alpha=0.10)
        )
    for pilot in ("broad", "focused"):
        for name, rule in RULES.items():
            arms[f"{pilot}_{name}"] = (core.run_as_dis_estimator, m1,
                                       dict(gate, pilot=pilot, sign_rule=rule))
    for label, key in ((AXIS, "axis_matched"), ("axis_aligned_tuned_rank", "axis_tuned"),
                       ("M1b_focused_G_C", "m1b"), ("M2_focused_G_C", "m2")):
        arms[label] = (core.run_as_dis_estimator, fit(key),
                       dict(gate, pilot="focused", sign_rule=RULES["G_C"]))
    return arms


class MeasuredTask:
    """Count simulator rows independently of the estimator's own ledger."""

    def __init__(self, task):
        self.task = task
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.task, name)

    def evaluate(self, Z):
        self.calls += len(Z)
        self.last_Z = Z
        return self.task.evaluate(Z)


@contextmanager
def integration_weights():
    """Observe the exact weights passed to the core's common stage-two summary.

    EstimatorOutput omits these weights. Both modules bind the same summary
    function locally. Scope the observer to one single-threaded worker call so
    policy ranking uses the actual proposal, including every CE fallback.
    """
    original = gates_and_estimators.summarize_stage2
    captured = []

    def observe(losses, W, *args, **kwargs):
        captured.append(W)
        return original(losses, W, *args, **kwargs)

    try:
        baselines.summarize_stage2 = gates_and_estimators.summarize_stage2 = observe
        yield captured
    finally:
        baselines.summarize_stage2 = gates_and_estimators.summarize_stage2 = original


def policy_ledger(ledger):
    """Per replay, the scalar pilot is shared across all six policy columns."""
    n0, n2 = ledger["n0"], ledger["n2"]
    return dict(calls_per_policy=n0 + n2, total_calls=POLICIES * (n0 + n2),
                allocated_calls_per_policy=n0 + n2, allocated_total_calls=POLICIES * (n0 + n2),
                physical_policy_rows_executed=POLICIES * n2,
                physical_rs_rows_including_shared_pilot=n0 + POLICIES * n2,
                joint_scalar_and_policy_rows=n0 + n2 + POLICIES * n2)


def record_policy(rows, arm, task, truth, Z, W, ledger, tie_seed):
    # Each shared pilot row is charged once to EACH policy. Only the fresh
    # integration shocks go to the six policy simulators, with common weights.
    start = time.perf_counter()
    costs = task.evaluate_policies(Z)
    if costs.shape != (ledger["n2"], POLICIES) or len(W) != len(Z):
        raise ValueError("Policy integration rows disagree with the estimator")
    values = np.asarray(truth["policy_cvar_true"])
    rng = np.random.default_rng(tie_seed)
    if arm == OMC and task.domain == "ieee118":
        # The trigger covers all positive blackout losses, but fixed premiums
        # also accrue off the trigger. Add the constants outside the RU fit.
        estimates = np.array([p.cost + core.weighted_ru_cvar(col - p.cost, W)
                              for col, p in zip(costs.T, task.policies, strict=True)])
        choice = int(rng.choice(np.flatnonzero(estimates == estimates.min())))
        regret = values[choice] - values.min()
        result = dict(selected=choice, regret=regret, pcs_exact=regret == 0,
                      pcs_tol=regret <= truth["tol"], calls_per_policy=ledger["n0"] + len(Z),
                      total_calls=POLICIES * (ledger["n0"] + len(Z)))
    else:
        result = core.select_policy(costs, W, values, rng, tol=truth["tol"], n0=ledger["n0"])
    if result["calls_per_policy"] != RS_BUDGET or result["total_calls"] != POLICIES * RS_BUDGET:
        raise ValueError("Invalid policy call budget")
    row = rows.setdefault(arm, dict(ledger, **policy_ledger(ledger), rs_wall_sec=0.0))
    row["rs_wall_sec"] += time.perf_counter() - start
    for key in POLICY_FIELDS:
        row.setdefault(key, []).append(result[key])


def replay(task, arm_spec, budget, seed, rank_policies, row):
    estimator, params, options = arm_spec
    counter = MeasuredTask(task)
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    W = None
    if rank_policies:
        with integration_weights() as weights:
            result = estimator(counter, budget, rng, *params, **options)
        W, = weights
    else:
        result = estimator(counter, budget, rng, *params, **options)
    elapsed = time.perf_counter() - start
    n0, n2 = result.extra["n0"], result.extra["n2"]
    if not (counter.calls == result.n_calls_used == n0 + n2 == budget
            and len(counter.last_Z) == n2):
        raise ValueError(f"Incorrect pilot or integration accounting for {task.task_id}")
    ledger = dict(n_calls_used=counter.calls, n0=n0, n2=n2)
    for key, value in ledger.items():
        if row.setdefault(key, value) != value:
            raise ValueError("Inconsistent ledger across replays")
    row["wall_sec_total"] = row.get("wall_sec_total", 0.0) + elapsed
    for key in (*METRICS, "cvar_upper", "ess", "abstained"):
        row.setdefault(key, []).append(getattr(result, key))
    for key in ("proposal_frac_zero", "target_frac_zero_is"):
        row.setdefault(key, []).append(result.extra[key])
    return counter.last_Z, W, ledger


def design(cfg, group, domain):
    if group.startswith("rho_"):
        return [RS_BUDGET], CURVE_ARMS, cfg["dev_replays"]
    if group == "exact_null":
        return cfg["budgets"], SAFETY_ARMS, cfg["null_replays"]
    if group == "shift":
        return cfg["budgets"], SAFETY_ARMS, cfg["dev_replays"]
    arms = [a for a in BASELINES if a != DEFENSIVE_OMC or domain == "ieee118"]
    arms.extend(f"{pilot}_{rule}" for pilot in ("broad", "focused") for rule in RULES)
    arms.extend(("M1b_focused_G_C", "M2_focused_G_C"))
    return cfg["budgets"], arms, cfg["dev_replays"]


def run_task(cfg, task, group, index, truth, near, arms, replay_start=0, replay_stop=None):
    domain = task.domain
    if task.task_id != truth["task_id"]:
        raise ValueError("Prepared truth and worker task disagree")
    budgets, names, replays = design(cfg, group, domain)
    if replay_stop is None:
        replay_stop = replays
    item = dict(domain=domain, group=group, task_idx=index, task_id=task.task_id,
                replay_start=replay_start, replay_stop=replay_stop, budgets={}, rs={})
    for B in budgets:
        rows = item["budgets"][str(B)] = {name: {} for name in names}
        for r in range(replay_start, replay_stop):
            # Reinitializing from the same seed couples Gaussian rows across arms.
            seed = stream(domain, 5, group_id(group), index, B, r)
            for arm in names:
                rs = group == "aligned" and B == RS_BUDGET and arm in RS_ARMS
                Z, W, ledger = replay(task, arms[arm], B, seed, rs, rows[arm])
                if rs:
                    tie_seed = stream(domain, 6, index, r)
                    record_policy(item["rs"].setdefault("aligned", {}), arm, task,
                                  truth, Z, W, ledger, tie_seed)
                    if near is not None:
                        record_policy(item["rs"].setdefault("near_tie", {}), arm, near,
                                      truth["near_tie"], Z, W, ledger, tie_seed)
    return item


def work_plan(cfg, prepared):
    """Use absolute, half-open replay ranges, keeping all paired arms together."""
    for domain, meta in prepared.items():
        for group, truths in meta["truths"].items():
            nr = design(cfg, group, domain)[2]
            split = domain == "ieee118" and group != "exact_null"
            size = cfg["ieee_replay_block_size"] if split else nr
            for i in range(len(truths)):
                for start in range(0, nr, size):
                    yield domain, group, i, start, min(start + size, nr)


def run_items(args, cfg, prepared, work):
    items = []
    for domain in args.domains:
        subset = {}
        for d, group, i, start, stop in work:
            if d == domain:
                subset.setdefault((group, i), []).append((start, stop))
        if not subset:
            continue
        model = load_model(args.output_dir, domain)
        arms = arm_matrix(domain, model)
        U = model["U_m1"]
        assigned = {group for group, _ in subset}
        # The IEEE null factory uses archive-day PTDFs to choose its residual
        # coordinates. It needs the operating days but no archive simulations.
        need_days = domain == "ieee118" and "exact_null" in assigned
        suite = make_suite(args, cfg, domain, archive=need_days, basis=U if U.shape[1] else None)
        near = (make_suite(args, cfg, domain, near_tie=True).target_tasks
                if any(("aligned", i) in subset for i in range(2)) else [])
        for group, tasks in task_groups(args, cfg, domain, suite, assigned):
            for i, task in enumerate(tasks):
                if (group, i) in subset:
                    truth = prepared[domain]["truths"][group][i]
                    close = near[i] if group == "aligned" and i < len(near) else None
                    for start, stop in subset[group, i]:
                        items.append(run_task(cfg, task, group, i, truth, close, arms, start, stop))
    return items


def ratio(numerator, denominator):
    """Leave zero-denominator ratios undefined without deleting a task."""
    return float(numerator / denominator) if denominator else None


def budget_ledger(rows, B):
    ledger = {key: rows[0][key] for key in ("n_calls_used", "n0", "n2")}
    if (ledger["n_calls_used"] != B or ledger["n0"] + ledger["n2"] != B
            or ledger["n0"] < 0 or ledger["n2"] < 2
            or any(row[k] != v for row in rows for k, v in ledger.items())):
        raise ValueError(f"Inconsistent call ledger for B={B}")
    return ledger


def paired_upper_limits(squared, mc, counts):
    """Resample paired replays within each fixed task, using identical counts for all arms."""
    totals = counts @ squared.reshape(len(squared), -1).T
    denominator = totals[:, mc, None]
    ratios = np.divide(totals, denominator, out=np.full_like(totals, np.inf),
                       where=denominator > 0)
    upper = np.quantile(ratios, 0.95, axis=0, method="higher")
    return [float(x) if np.isfinite(x) else None for x in upper]


def efficiencies(names, mse):
    """Compare paired task MSEs directly, with no filtering of zero-error tasks."""
    mc = names.index(MC)
    pooled = mse.mean(axis=1)
    # Column j is the mean of MSE_i,t / MSE_j,t. One zero denominator
    # invalidates the entire comparison against j, independently of MC.
    relative = [np.mean(mse / ref, axis=1) if np.all(ref > 0) else None for ref in mse]

    def harmonic(i, j):
        return None if relative[j] is None else ratio(1.0, relative[j][i])

    refs = [i for i, name in enumerate(names) if name in BASELINES]
    best = min(refs, key=pooled.__getitem__)
    # MC determines the harmonic baseline ranking only.
    best_h = min(refs, key=relative[mc].__getitem__) if relative[mc] is not None else None

    for i in range(len(names)):
        row = dict(mse=pooled[i], mse_ratio_vs_mc=ratio(pooled[i], pooled[mc]),
                   pooled_vrf_vs_mc=ratio(pooled[mc], pooled[i]),
                   best_baseline=names[best], pooled_vrf_vs_best_baseline=ratio(pooled[best], pooled[i]),
                   equal_task_harmonic_vrf_vs_mc=harmonic(i, mc),
                   best_harmonic_baseline=names[best_h] if best_h is not None else None,
                   equal_task_harmonic_vrf_vs_best_baseline=(
                       harmonic(i, best_h) if best_h is not None else None))
        for j, ref in enumerate(names):
            if ref != MC:
                row["pooled_vrf_vs_" + ref] = ratio(pooled[j], pooled[i])
                row["equal_task_harmonic_vrf_vs_" + ref] = harmonic(i, j)
        yield row


def summarize(rows, truths, B, *, bootstrap=None):
    """Reduce arrays in arm, task, replay order. Keep the oracle error shared by replays."""
    names = list(rows[0])
    nt = len(rows)
    nr = len(rows[0][MC]["p_raw"])
    results = {}
    counts = None
    if bootstrap is not None:
        rng = np.random.default_rng(bootstrap)
        counts = rng.multinomial(nr, np.full(nr, 1 / nr), size=(BOOTSTRAPS, nt))
        counts = counts.reshape(BOOTSTRAPS, nt * nr)

    for arm in names:
        records = [r[arm] for r in rows]
        total = nt * nr
        abstain = int(np.sum([r["abstained"] for r in records]))
        summary = results[arm] = dict(
            budget_ledger(records, B), n_tasks=nt, replays_per_task=nr, n_total=total,
            n_abstain=abstain, abstention_rate=abstain / total,
            median_ess=np.median([r["ess"] for r in records]),
            wall_sec_total=sum(r["wall_sec_total"] for r in records),
        )
        if counts is not None:
            summary["clopper_pearson_lcl"] = (
                beta.ppf(0.05, abstain, total - abstain + 1) if abstain else 0.0
            )

    for metric in METRICS:
        prefix = "cvar_99" if metric == "cvar_99" else "p"
        true = np.array([x[prefix + "_true"] for x in truths])
        oracle_se = np.array([x[prefix + "_se"] for x in truths])
        estimates = np.array([[r[name][metric] for r in rows] for name in names])
        errors = estimates - true[None, :, None]
        squared = errors**2
        bias = errors.mean(axis=(1, 2))
        bias_se = np.sqrt((estimates.var(axis=2, ddof=1) / nr + oracle_se**2).sum(axis=1)) / nt
        if counts is not None:
            upper = paired_upper_limits(squared, names.index(MC), counts)
        for i, stats in enumerate(efficiencies(names, squared.mean(axis=2))):
            arm = names[i]
            stats.update(mean=estimates[i].mean(), true_mean=true.mean(), bias=bias[i],
                         bias_se=bias_se[i], bias_zscore=ratio(bias[i], bias_se[i]))
            if counts is not None:
                stats["mse_ratio_vs_mc_upper_95"] = upper[i]
            if metric == "cvar_99":
                u = np.mean([r[arm]["cvar_upper"] for r in rows])
                # Undefended IEEE OMC samples the trigger union only. The direct
                # weighted mass then omits off-trigger zeros. All losses are
                # nonnegative with gamma=0, so the complement still covers them.
                stats.update(cvar_upper_mean=u, bracket_holds=stats["mean"] <= true.mean() <= u,
                             proposal_frac_zero_mean=np.mean([r[arm]["proposal_frac_zero"] for r in rows]),
                             target_frac_zero_is_mean=np.mean([r[arm]["target_frac_zero_is"] for r in rows]),
                             target_frac_zero_is_full_support=not (
                                 arm == OMC and any(x["domain"] == "ieee118" for x in truths)),
                             target_frac_zero_complement_mean=1.0 - results[arm]["p_raw"]["mean"],
                             oracle_frac_zero_mean=np.mean([x["frac_zero"] for x in truths]))
            results[arm][metric] = stats
    return results


def check_policy_ledger(row):
    if (any(row.get(k) != v for k, v in policy_ledger(row).items())
            or not row.get("rs_wall_sec", -1) >= 0):
        raise ValueError("Inconsistent policy budget or timing")


def summarize_rs(items, regime):
    """Pointwise Student intervals use task means of paired replay differences."""
    records = [item["rs"][regime] for item in items if regime in item["rs"]]
    if not records or any(set(row) != set(RS_ARMS) for row in records):
        raise ValueError(f"Incomplete R&S arm matrix for {regime}")
    outcomes = {
        name: {key: np.array([row[name][key] for row in records], dtype=float)
               for key in ("regret", "pcs_exact", "pcs_tol")}
        for name in RS_ARMS
    }
    best = min(RS_BASELINES, key=lambda a: outcomes[a]["regret"].mean())
    nt = len(records)
    critical = t.ppf(0.975, nt - 1) if nt > 1 else None

    def paired_stats(name, ref):
        stats = {}
        for key, samples in outcomes[name].items():
            paired = (samples - outcomes[ref][key]).mean(axis=1)
            center = paired.mean()
            stats[key + "_diff"] = center
            interval = None
            if nt > 1:
                radius = critical * paired.std(ddof=1) / np.sqrt(nt)
                interval = [center - radius, center + radius]
            stats[key + "_diff_ci95"] = interval
        return stats

    results = {}
    for name in RS_ARMS:
        rows = [row[name] for row in records]
        ledger = budget_ledger(rows, RS_BUDGET)
        for row in rows:
            check_policy_ledger(row)
        comparisons = {ref: paired_stats(name, ref) for ref in RS_BASELINES}
        values = outcomes[name]
        results[name] = dict(
            ledger, **policy_ledger(ledger), rs_wall_sec=sum(row["rs_wall_sec"] for row in rows),
            n_tasks=nt, replays_per_task=values["regret"].shape[1],
            mean_cvar_regret=values["regret"].mean(), best_baseline=best,
            paired_vs_baselines=comparisons,
            paired_difference=comparisons[best]["regret_diff"],
            paired_difference_ci95=comparisons[best]["regret_diff_ci95"],
            pcs_exact=values["pcs_exact"].mean(), pcs_tol=values["pcs_tol"].mean(),
        )
    return results


def passes_bias(row):
    return row["bias_zscore"] is not None and abs(row["bias_zscore"]) < 3.0


def passes_safety(row, strict):
    abstain = row["clopper_pearson_lcl"] >= 0.95 if strict else row["abstention_rate"] >= 0.90
    field = "mse_ratio_vs_mc_upper_95" if strict else "mse_ratio_vs_mc"
    ratios = (row[metric].get(field) for metric in METRICS)
    return abstain and all(x is not None and x <= 1.25 for x in ratios)


def original_gates(summary):
    """Retain the original comparator families for G2 and the original safety budgets."""
    checks = {f"G{i}": {} for i in range(1, 6)}
    for domain, aligned in summary["aligned_results"].items():
        checks["G1"][domain] = {}
        for B, arms in aligned.items():
            primary = arms[PRIMARY]
            risk = primary["cvar_99"]
            bound = max(3 * risk["bias_se"], abs(arms[MC]["cvar_99"]["bias"]))
            checks["G1"][domain][B] = dict(
                p_raw=passes_bias(primary["p_raw"]), p_cv=passes_bias(primary["p_cv"]),
                cvar_99=abs(risk["bias"]) <= bound,
            )
        arms = aligned["256"]
        checks["G2"][domain] = {}
        for metric in METRICS:
            ours = arms[PRIMARY][metric]["mse"]
            best = min(arms[a][metric]["mse"] for a in V1_BASELINES)
            checks["G2"][domain][metric] = (
                best > 0 and 5 * ours <= arms[MC][metric]["mse"] and 3 * ours <= best
            )
        if domain in ("ieee118", "kf49"):
            checks["G3"][domain] = {}
            for metric in METRICS:
                axis = arms[AXIS][metric]["mse"]
                checks["G3"][domain][metric] = axis > 0 and 2 * arms[PRIMARY][metric]["mse"] <= axis
        rs = summary["rs_results"][domain]["aligned"]
        ours = rs.get(PRIMARY)
        checks["G4"][domain] = {
            name: ours is not None and name in rs and rs[name]["mean_cvar_regret"] > 0
            and 1.5 * ours["mean_cvar_regret"] <= rs[name]["mean_cvar_regret"]
            and ours["pcs_exact"] > rs[name]["pcs_exact"]
            for name in RS_BASELINES
        }
        safety = summary["exact_null_safety"][domain]
        checks["G5"][domain] = {
            B: {key: passes_safety(cell, False) for key, cell in arms[PRIMARY]["per_task"].items()}
            for B, arms in safety.items() if B in ("256", "512")
        }

    def all_pass(value):
        if isinstance(value, dict):
            return all(all_pass(child) for child in value.values())
        return bool(value)

    return {gate: dict(passed=all_pass(cells) if cells else None, checks=cells)
            for gate, cells in checks.items()}


def scorecard(summary, per_task, combined):
    aligned = summary["aligned_results"]
    null = summary["exact_null_safety"]
    v2 = dict(primary=PRIMARY, per_task=per_task, all_domains=combined,
              G1_v2={}, G2_v2={}, G4_v2={}, G5_v2={}, empirical_shift={})
    for domain, budgets in aligned.items():
        v2["G1_v2"][domain] = {}
        v2["G2_v2"][domain] = {}
        v2["G4_v2"][domain] = {
            regime: result[PRIMARY] for regime, result in summary["rs_results"][domain].items()
        }
        v2["G5_v2"][domain] = {}
        v2["empirical_shift"][domain] = {
            B: arms[PRIMARY] for B, arms in summary["empirical_shift"][domain].items()
        }
        for B, arms in budgets.items():
            primary = arms[PRIMARY]
            v2["G1_v2"][domain][B] = dict(
                p_raw=passes_bias(primary["p_raw"]), p_cv=passes_bias(primary["p_cv"]),
                cvar_99=primary["cvar_99"],
            )
            v2["G2_v2"][domain][B] = {key: primary[key] for key in METRICS}
            safety = null[domain][B][PRIMARY]
            by_task = {key: passes_safety(row, True) for key, row in safety["per_task"].items()}
            v2["G5_v2"][domain][B] = dict(
                passed=all(by_task.values()), checks=by_task, statistics=safety
            )
    return dict(v1_original_gates=original_gates(summary), v2_scorecard=v2,
                smoke_only=summary["config"]["smoke"])


def reduce_results(cfg, prepared, items):
    summary = dict(config=cfg, prepared_archives=prepared, aligned_results={}, rs_results={},
                   exact_null_safety={}, empirical_shift={}, rho_response_curve={})
    per_task = {}
    all_targets, all_truths = [], []
    sections = dict(aligned="aligned_results", exact_null="exact_null_safety",
                    shift="empirical_shift")
    for domain, meta in prepared.items():
        per_task[domain] = {}
        for group, truths in meta["truths"].items():
            work = [items[domain, group, i] for i in range(len(truths))]
            if group.startswith("rho_"):
                # A curve point covers all four paired days, including zero-hit banks.
                rows = [item["budgets"]["256"] for item in work]
                points = [dict(task_id=x["task_id"], rho=x["projection"]["rho"],
                               rho_rms=x["projection"]["rho_rms"],
                               arms=summarize([row], [x], RS_BUDGET))
                          for row, x in zip(rows, truths, strict=True)]
                summary["rho_response_curve"][group[4:]] = dict(
                    cost_sd=float(group[4:]), budget=RS_BUDGET, per_task=points,
                    arms=summarize(rows, truths, RS_BUDGET),
                )
                continue
            results = summary[sections[group]][domain] = {}
            if not work:
                continue
            if group == "aligned":
                all_targets.extend(work)
                all_truths.extend(truths)
                summary["rs_results"][domain] = {
                    regime: summarize_rs(work, regime) for regime in ("aligned", "near_tie")
                }
            for B in cfg["budgets"]:
                key = str(B)
                rows = [item["budgets"][key] for item in work]
                null = group == "exact_null"
                stats = results[key] = summarize(
                    rows, truths, B, bootstrap=stream(domain, 7, B) if null else None
                )
                if group == "aligned":
                    per_task[domain][key] = [
                        dict(task_id=x["task_id"], p_true=x["p_true"], cvar_99_true=x["cvar_99_true"],
                             arms=summarize([row], [x], B))
                        for row, x in zip(rows, truths, strict=True)
                    ]
                elif null:
                    # The power guarantee is per fixed control, not for an
                    # aggregate that could conceal a failure at one rarity.
                    cells = {x["task_id"]: summarize([row], [x], B, bootstrap=stream(domain, 8, B, i))
                             for i, (row, x) in enumerate(zip(rows, truths, strict=True))}
                    for name, result in stats.items():
                        result["per_task"] = {tid: cell[name] for tid, cell in cells.items()}
    combined = {}
    for B in cfg["budgets"]:
        rows = [item["budgets"][str(B)] for item in all_targets]
        # Only the extra IEEE defensive comparator lacks matches in other domains.
        common = set.intersection(*(set(row) for row in rows))
        rows = [{arm: value for arm, value in row.items() if arm in common} for row in rows]
        combined[str(B)] = summarize(rows, all_truths, B)[PRIMARY]
    summary["scorecard"] = scorecard(summary, per_task, combined)
    return summary


def item_key(item):
    return item["domain"], item["group"], item["task_idx"]


def block_key(item):
    return (*item_key(item), item["replay_start"], item["replay_stop"])


def merge_replay_blocks(blocks, cfg):
    """Reassemble verified shard rows in global replay order before any statistics."""
    items = {}
    for block in sorted(blocks, key=block_key):
        key = item_key(block)
        if key not in items:
            if block["replay_start"] != 0:
                raise ValueError(f"Missing initial replay block for {key}")
            items[key] = block
            continue
        item = items[key]
        if item["replay_stop"] != block["replay_start"]:
            raise ValueError(f"Missing or overlapping replay blocks for {key}")
        for section, fields, timer in (("budgets", REPLAY_FIELDS, "wall_sec_total"),
                                       ("rs", POLICY_FIELDS, "rs_wall_sec")):
            for label, arms in block[section].items():
                for name, row in arms.items():
                    merged = item[section][label][name]
                    budget_ledger([merged, row], merged["n_calls_used"])
                    for field in fields:
                        merged[field].extend(row[field])
                    merged[timer] += row[timer]
        item["replay_stop"] = block["replay_stop"]
    for (domain, group, i), item in items.items():
        if item["replay_stop"] != design(cfg, group, domain)[2]:
            raise ValueError(f"Incomplete replay count for {domain} {group} {i}")
    return items


def check_replays(rows, names, fields, nr, budget, path):
    if set(rows) != set(names):
        raise ValueError(f"Unexpected arm matrix in {path}")
    for record in rows.values():
        budget_ledger([record], budget)
        if any(len(record[key]) != nr for key in fields):
            raise ValueError(f"Incomplete replay data in {path}")


def batch_identity(cfg, prepared, sources):
    provenance = dict(sources, prepared_npz_sha256={
        domain: meta["npz_sha256"] for domain, meta in prepared.items()
    })
    payload = json.dumps([cfg, prepared, provenance], sort_keys=True, allow_nan=False)
    return dict(batch=hashlib.sha256(payload.encode()).hexdigest(), config=cfg,
                provenance=provenance)


def read_shard(path, identity, index, expected, prepared):
    shard = read_json(path)
    if shard.get("shard_index") != index or any(shard.get(k) != v for k, v in identity.items()):
        raise ValueError(f"Incompatible shard {path}. Use a separate output directory.")
    items = shard["items"]
    if [block_key(item) for item in items] != expected:
        raise ValueError(f"Missing, duplicate or misplaced replay blocks in {path}")
    for item in items:
        domain, group, i = item_key(item)
        truth = prepared[domain]["truths"][group][i]
        budgets, names, _ = design(identity["config"], group, domain)
        nr = item["replay_stop"] - item["replay_start"]
        if item["task_id"] != truth["task_id"] or set(item["budgets"]) != set(map(str, budgets)):
            raise ValueError(f"Unexpected task or budgets in {path}")
        for B in budgets:
            check_replays(item["budgets"][str(B)], names, REPLAY_FIELDS, nr, B, path)
        regimes = {"aligned"} if group == "aligned" else set()
        if "near_tie" in truth:
            regimes.add("near_tie")
        if set(item["rs"]) != regimes:
            raise ValueError(f"Unexpected policy regimes in {path}")
        for rows in item["rs"].values():
            check_replays(rows, RS_ARMS, POLICY_FIELDS, nr, RS_BUDGET, path)
            for arm, row in rows.items():
                check_policy_ledger(row)
                if row["n0"] != item["budgets"][str(RS_BUDGET)][arm]["n0"]:
                    raise ValueError(f"Policy pilot differs from scalar pilot in {path}")
    return items


def main():
    args = parse_args()
    cfg = configuration(args)
    sources = source_provenance()
    prepared = prepared_files(args, cfg, sources)
    if args.stage == "prepare":
        return

    # Include the precise preparation in the partition identity. Incompatible
    # retries must never blend workers from different archives or protocols.
    identity = batch_identity(cfg, prepared, sources)
    work = list(work_plan(cfg, prepared))
    paths = [args.output_dir / "shards" / f"shard_{i:04d}.json" for i in range(args.num_shards)]
    if args.stage in ("run", "all"):
        index = args.shard_index
        path = paths[index]
        expected = work[index::args.num_shards]
        with locked(path.with_suffix(".lock")):
            if path.exists():
                read_shard(path, identity, index, expected, prepared)
            else:
                items = run_items(args, cfg, prepared, expected)
                write_json(path, dict(identity, shard_index=index, items=items))

    with locked(args.output_dir / ".reduce.lock"):
        for path in paths:
            if not path.exists():
                if args.stage == "reduce":
                    raise FileNotFoundError(f"Cannot reduce without {path}")
                return
        blocks = []
        for index, path in enumerate(paths):
            blocks.extend(read_shard(path, identity, index, work[index::args.num_shards], prepared))
        output = args.output_dir / "phase1_dev_summary.json"
        if output.exists():
            previous = read_json(output)
            if any(previous.get(k) != v for k, v in identity.items()):
                raise ValueError(f"Incompatible summary {output}. Use a separate output directory.")
        summary = reduce_results(cfg, prepared, merge_replay_blocks(blocks, cfg))
        summary.update(identity)
        write_json(output, summary)


if __name__ == "__main__":
    main()
