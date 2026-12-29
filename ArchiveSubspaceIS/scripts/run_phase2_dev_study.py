#!/usr/bin/env python3
"""Run the v2.1 development study locally or one deterministic task shard at a time.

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
from inspect import signature
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr
from scipy.stats import beta, rankdata, t

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "workflow" / "02_plan" / "protocol_manifest_v2_1.json"
sys.path.insert(0, str(PROJECT / "src"))
import archive_subspace_is as core
from archive_subspace_is import baselines, gates_and_estimators
from archive_subspace_is.benchmarks import make_ieee118_suite, make_kf49_suite, make_supply80_suite
from archive_subspace_is.benchmarks.ieee_corrective_opf import IEEE118Task


DOMAINS = ("ieee118", "kf49", "supply80")
COST_SDS = (0.04, 0.08, 0.18, 0.35)
SEED = 20261230
SUITE_SEED = 2027
H_SCHEDULE = {128: 3, 256: 4, 512: 4}
N0_SCHEDULE = {128: 16, 256: 24, 512: 24}
K_VALUES = (3, 4, 5, 6)
MC = "crude_mc"
OMC = "omc_structural_trigger_is"
DEFENSIVE_OMC = "omc_structural_trigger_defensive"
CE = "archive_projected_ce_is"
AXIS = "axis_aligned_matched_rank"
STATIC = "rot_static_dis_nopilot"
SYMMETRIC = "as_dis_sym0_nopilot"
PAIR_OMC = "omc_kf49_pair_intersection"
PRIMARY = "focused_G_C_h344"
ADAPT_ALPHA = "focused_G_C_adapt_alpha"
M1B = "M1b_focused_G_C_adapt"
CANDIDATES = (PRIMARY, "focused_G_C_sqrt", "focused_G_C_adapt", ADAPT_ALPHA)
RULES = {
    PRIMARY: "G_C_global_local_model_averaging",
    "focused_G_C_sqrt": "G_C_sqrt",
    "focused_G_C_adapt": "G_C_adapt",
    ADAPT_ALPHA: "G_C_adapt",
    "focused_G_A_h344": "G_A_hierarchical",
    "focused_G_B_h344": "G_B_pairwise",
}
COMMON_BASELINES = (
    MC, OMC, CE, "deo_murthy_ssis_published", "quadratic_ssis_variant", AXIS,
    "axis_aligned_tuned_rank", STATIC, SYMMETRIC, "unimodal_antipodal",
    "cold_projected_ce_is", "cold_full_ce_is", "zerosim_proxy_best_is",
)
BASELINES = (*COMMON_BASELINES, DEFENSIVE_OMC, PAIR_OMC)
SAFETY_ARMS = (MC, STATIC, SYMMETRIC, CE, *RULES)
CURVE_ARMS = (MC, OMC, STATIC, *CANDIDATES)
BOOTSTRAP_REFS = (MC, CE, SYMMETRIC)
METRICS = ("p_raw", "p_cv", "cvar_99")
RS_BUDGET = 256
POLICIES = 6
BOOTSTRAPS = 1000
TAIL_FIELDS = ("tail_fill_frac", "tail_underfilled", "pos_loss_max_weight", "eff_tail_obs")
REPLAY_FIELDS = (*METRICS, "cvar_upper", "ess", "abstained", "proposal_frac_zero",
                 "target_frac_zero_is", *TAIL_FIELDS, "alpha_eff", "raw_second_moment",
                 "pilot_hit_rate", "max_sign_margin")
POLICY_FIELDS = ("regret", "tie_aware_regret", "selected", "pcs_exact", "pcs_tol")


def rs_arms(domain):
    extra = {"ieee118": (DEFENSIVE_OMC,), "kf49": (PAIR_OMC,), "supply80": ()}
    return (*COMMON_BASELINES, *extra[domain], *RULES)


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
    case = args.ieee_case_path
    if case is not None and any("case300" in p.name.lower() for p in (case, case.resolve())):
        raise PermissionError("IEEE-300 is sealed for confirmation")
    protocol = read_json(MANIFEST)
    design = protocol["prospective_phase2_dev_design"]
    rules = protocol["primary_and_challenger_rules"]
    h = {str(B): value for B, value in H_SCHEDULE.items()}
    n0 = {str(B): value for B, value in N0_SCHEDULE.items()}
    if (protocol["protocol_version"] != "2.1" or design["fresh_dev_suite_seed"] != SUITE_SEED
            or design["fresh_dev_stream_seed"] != SEED or not design["sealed_confirmation_strictly_locked"]
            or list(H_SCHEDULE) != design["budgets"] or list(K_VALUES) != design["null_stratified_k_range"]
            or rules["pilot_sizes"] != n0 or rules["activation_h_min_schedule"] != h
            or set(rules["candidates"]) != set(CANDIDATES)):
        raise ValueError("Runner and v2.1 manifest disagree")
    return dict(
        protocol="2.1", seed=SEED, suite_seed=SUITE_SEED, smoke=smoke,
        h_schedule=h, n0_schedule=n0, k_values=list(K_VALUES),
        # Keep the full-design count explicit even in reduced smoke runs.
        manifest_stratified_replays_per_k=design["null_stratified_replays_per_stratum"],
        stratified_replays_per_k=20 if smoke else design["null_stratified_replays_per_stratum"],
        ieee_replay_block_size=args.ieee_replay_block_size,
        domains=args.domains, num_shards=args.num_shards, use_kf49_fixture=args.use_kf49_fixture,
        n_archive=2 if smoke else design["archive_tasks_per_domain"],
        n_targets=2 if smoke else design["target_tasks_per_domain"],
        # Keep enough smoke tail rows to exercise nonzero fitted ranks on all domains.
        n_archive_draws=2048 if smoke else design["n_archive_draws"], q0=0.05,
        n_oracle={d: 2000 if smoke else (40000 if d == "ieee118" else 80000)
                  for d in args.domains},
        budgets=[128, 256] if smoke else design["budgets"],
        dev_replays=4 if smoke else design["dev_replays"],
        null_replays=8 if smoke else design["null_unconditional_replays"],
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
    sources = [Path(__file__).resolve(), *sorted((PROJECT / "src").rglob("*.py"))]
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
    meta = dict(d=suite.archive_tasks[0].d, k_wishart=k, k_wishart_m1b=kb,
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
    diag.update(n_hits=len(tail), proposal=STATIC,
                scope="Static proposal only. Bounds apply to raw IS, excluding cross-fitted p_cv.",
                D_over_delta=diag["ceiling"],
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
        if not np.linalg.norm(overlap) <= 1e-10:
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
    masses = ndtr(-thresholds / np.linalg.norm(directions, axis=1))
    truth = dict(task_id=task.task_id, domain=task.domain, truth_source="oracle_mc",
                 n_oracle=n, p_bank=p, p_true=p, cvar_99_bank=value,
                 p_se=np.sqrt(p * (1 - p) / n), frac_zero=np.mean(losses == 0),
                 cvar_99_true=value, cvar_99_se=np.maximum(losses - eta, 0).std(ddof=1)
                 / (0.01 * np.sqrt(n)), omc_S_sum=masses.sum())
    if task.domain == "ieee118" and not task.is_exact_null:
        if not task.omc_trigger_covers_aggregate_bounds:
            raise ValueError("IEEE structural trigger lacks aggregate ramp coverage")
        lines = 2 * len(task.grid.rateA)
        truth.update(omc_S_ptdf=masses[:lines].sum(), omc_S_aggregate=masses[-2:].sum(),
                     omc_S_thermal_cover=masses[lines:-2].sum(),
                     thermal_severity_threshold=task.sev_thresh,
                     omc_trigger_covers_severe_blackouts=task.omc_trigger_covers_severe_blackouts,
                     omc_trigger_covers_all_thermal_infeasibilities=task.omc_trigger_covers_all_thermal_infeasibilities,
                     omc_full_support_arm=DEFENSIVE_OMC, omc_defensive_alpha=task.omc_defensive_alpha)
    if task.is_exact_null:
        truth.update(p_true=task.p_null, p_se=0.0, frac_zero_bank=truth["frac_zero"],
                     frac_zero=1.0 - task.p_null, archive_overlap=np.linalg.norm(overlap),
                     max_abs_overlap=max_abs_overlap)
        analytical = getattr(task, "analytical_truth", lambda: None)()
        if analytical is not None:
            truth.update(truth_source="analytical", p_true=analytical["p_true"],
                         cvar_99_true=analytical["cvar_99_true"], cvar_99_se=0.0)
    if group == "aligned" or group.startswith("rho_"):
        truth["static_proposal_leakage"] = projection(Z, hit, model)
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


def gate_options(name, B):
    h = gates_and_estimators.default_h_min(B)
    if h != H_SCHEDULE[B]:
        raise ValueError(f"Unexpected activation threshold for B={B}")
    return dict(sign_rule=RULES[name], n0=N0_SCHEDULE[B], h_min=h, alpha=0.10,
                alpha_rule="adaptive_h" if name == ADAPT_ALPHA else "fixed")


def arm_matrix(domain, model, B):
    """Bind the same activation schedule to every focused arm at this budget."""
    def fit(name):
        return tuple(model[prefix + name] for prefix in ("U_", "modes_", "weights_"))

    def gated(name, op="m1"):
        return (gates_and_estimators.run_as_dis_estimator, fit(op),
                dict(pilot="focused", clip_cv=True, **gate_options(name, B)))

    m1 = fit("m1")
    projected = (m1[0], model["tail_m1"])
    focused = dict(pilot="focused", h_min=H_SCHEDULE[B], n0=N0_SCHEDULE[B])
    defensive = dict(alpha=0.10, clip_cv=True)
    arms = {
        MC: (baselines.crude_mc, (), {}),
        OMC: (baselines.omc_structural_trigger_is, (),
              dict(defensive_alpha=0.0 if domain == "ieee118" else 0.10)),
        CE: (baselines.archive_projected_ce_is, projected, focused),
        "deo_murthy_ssis_published": (baselines.deo_murthy_ssis_published, (), defensive),
        "quadratic_ssis_variant": (baselines.quadratic_ssis_variant, (), dict(alpha=0.10)),
        AXIS: gated(PRIMARY, "axis_matched"),
        "axis_aligned_tuned_rank": gated(PRIMARY, "axis_tuned"),
        STATIC: (gates_and_estimators.run_as_dis_estimator, m1, dict(sign_rule=STATIC)),
        SYMMETRIC: (gates_and_estimators.run_as_dis_estimator, m1, dict(sign_rule=SYMMETRIC)),
        "unimodal_antipodal": (baselines.unimodal_archive_dis_antipodal, projected, focused),
        "cold_projected_ce_is": (baselines.cold_projected_ce_is, (), {}),
        "cold_full_ce_is": (baselines.cold_full_ce_is, (), {}),
        "zerosim_proxy_best_is": (baselines.zerosim_proxy_best_is, (), {}),
        M1B: gated("focused_G_C_adapt", "m1b"),
        **{name: gated(name) for name in RULES},
    }
    if domain == "ieee118":
        arms[DEFENSIVE_OMC] = (baselines.omc_structural_trigger_is, (),
                               dict(defensive_alpha=IEEE118Task.omc_defensive_alpha))
    if domain == "kf49":
        arms[PAIR_OMC] = (baselines.omc_kf49_pair_intersection, (), defensive)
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
def integration_sample():
    """Observe the exact weights passed to the core's common stage-two summary.

    EstimatorOutput omits these weights. Both modules bind the same summary
    function locally. Scope the observer to one single-threaded worker call so
    policy ranking uses the actual proposal, including every CE fallback.
    """
    original = gates_and_estimators.summarize_stage2
    baseline_summary = baselines.summarize_stage2
    captured = []

    def observe(losses, W, *args, **kwargs):
        captured.append((losses, W))
        return original(losses, W, *args, **kwargs)

    try:
        baselines.summarize_stage2 = gates_and_estimators.summarize_stage2 = observe
        yield captured
    finally:
        baselines.summarize_stage2 = baseline_summary
        gates_and_estimators.summarize_stage2 = original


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
    # Charge only regret in excess of the prespecified practical tie tolerance.
    result["tie_aware_regret"] = max(0.0, result["regret"] - truth["tol"])
    row = rows.setdefault(arm, dict(ledger, **policy_ledger(ledger), rs_wall_sec=0.0))
    row["rs_wall_sec"] += time.perf_counter() - start
    for key in POLICY_FIELDS:
        row.setdefault(key, []).append(result[key])


def pilot_features(extra):
    """Only focused pilot counts and exposures can enter the two online features."""
    def rate(hits, exposures):
        return np.divide(hits, exposures, out=np.zeros_like(hits, dtype=float), where=exposures > 0)

    plus, minus = np.asarray(extra["np_"]), np.asarray(extra["nm"])
    gap = rate(extra["hp"], plus) - rate(extra["hm"], minus)
    margin = np.max(np.abs(gap), initial=0.0, where=(plus > 0) & (minus > 0))
    return extra["H"] / extra["n0"], margin


def replay(task, arm, arm_spec, budget, seed, row):
    estimator, params, options = arm_spec
    counter = MeasuredTask(task)
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    with integration_sample() as samples:
        result = estimator(counter, budget, rng, *params, **options)
    elapsed = time.perf_counter() - start
    (losses, W), = samples
    extra = result.extra
    n0, n2 = extra["n0"], extra["n2"]
    if not (counter.calls == result.n_calls_used == n0 + n2 == budget
            and len(counter.last_Z) == len(losses) == len(W) == n2):
        raise ValueError(f"Incorrect pilot or integration accounting for {task.task_id}")
    ledger = dict(n_calls_used=counter.calls, n0=n0, n2=n2)
    for key, value in ledger.items():
        if row.setdefault(key, value) != value:
            raise ValueError("Inconsistent ledger across replays")
    row["wall_sec_total"] = row.get("wall_sec_total", 0.0) + elapsed
    for key in (*METRICS, "cvar_upper", "ess", "abstained"):
        row.setdefault(key, []).append(getattr(result, key))
    for key in ("proposal_frac_zero", "target_frac_zero_is", *TAIL_FIELDS):
        row.setdefault(key, []).append(extra[key])
    # E_Q[(W * I)^2] uses the realized integration sample for this pilot.
    # Cross-fitted variance reduction is measured separately at reduction.
    row.setdefault("raw_second_moment", []).append(np.mean(np.square(W * (losses > task.gamma))))
    hit_rate, margin = pilot_features(extra) if arm in RULES else (None, None)
    row.setdefault("pilot_hit_rate", []).append(hit_rate)
    row.setdefault("max_sign_margin", []).append(margin)
    row.setdefault("alpha_eff", []).append(extra["alpha_eff"] if arm in RULES else extra.get("alpha_eff"))
    return counter.last_Z, W, ledger


def design(cfg, group, domain):
    if group.startswith("rho_"):
        return [RS_BUDGET], CURVE_ARMS, cfg["dev_replays"]
    if group == "exact_null":
        return cfg["budgets"], SAFETY_ARMS, cfg["null_replays"]
    if group == "shift":
        return cfg["budgets"], SAFETY_ARMS, cfg["dev_replays"]
    return cfg["budgets"], (*rs_arms(domain), M1B), cfg["dev_replays"]


def stratified_verification(task, B, params, arm, index, cfg):
    from archive_subspace_is import safety_certificates

    # Reuse the same conditional streams for all four sign and mass rules.
    seed = int(stream(task.domain, 7, index, B).generate_state(1)[0])
    verify = safety_certificates.run_stratified_null_verification
    options = dict(gate_options(arm, B), k_values=K_VALUES,
                   replays_per_k=cfg["stratified_replays_per_k"])
    # Support the generator-based Track 1 entry point as well as the seed API.
    parameters = signature(verify).parameters
    if "rng" in parameters and "seed" not in parameters:
        return verify(task, B, np.random.default_rng(seed), *params, **options)
    return verify(task, B, *params, seed=seed, **options)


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
        if group == "exact_null":
            for arm in CANDIDATES:
                rows[arm]["stratified_verification"] = stratified_verification(
                    task, B, arms[B][arm][1], arm, index, cfg
                )
        for r in range(replay_start, replay_stop):
            # Reinitializing from the same seed couples Gaussian rows across arms.
            seed = stream(domain, 5, group_id(group), index, B, r)
            for arm in names:
                rs = group == "aligned" and B == RS_BUDGET and arm in rs_arms(domain)
                Z, W, ledger = replay(task, arm, arms[B][arm], B, seed, rows[arm])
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
        arms = {B: arm_matrix(domain, model, B) for B in cfg["budgets"]}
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


def harmonic_lower_bounds(squared, names, domains, seed):
    """Paired one-sided percentile limits for candidate CVaR harmonic VRFs.

    Keep each domain's task count fixed. Each sampled task occurrence gets an
    independent replay resample, shared across all candidates and comparators.
    Any undefined sampled denominator invalidates that comparison in full.
    """
    rng = np.random.default_rng(seed)
    _, nt, nr = squared.shape
    tasks = np.empty((BOOTSTRAPS, nt), dtype=int)
    for domain in dict.fromkeys(domains):
        idx = np.flatnonzero(np.asarray(domains) == domain)
        tasks[:, idx] = rng.choice(idx, size=(BOOTSTRAPS, len(idx)))
    draws = rng.integers(nr, size=(BOOTSTRAPS, nt, nr))
    resampled = {}
    for arm in (*CANDIDATES, *BOOTSTRAP_REFS):
        errors = squared[names.index(arm)]
        mse = errors[tasks[:, :, None], draws].mean(axis=2)
        # Also check every original task, even if it never appears in a draw.
        valid = np.all(errors.mean(axis=1) > 0) and np.all(mse > 0) and np.isfinite(mse).all()
        resampled[arm] = mse if valid else None

    def lower(arm, ref):
        a, b = resampled[arm], resampled[ref]
        if a is None or b is None:
            return None
        denominator = np.mean(a / b, axis=1)
        if not np.all(denominator > 0) or not np.isfinite(denominator).all():
            return None
        return float(np.quantile(1.0 / denominator, 0.05, method="lower"))

    return {arm: {ref: lower(arm, ref) for ref in BOOTSTRAP_REFS} for arm in CANDIDATES}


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


def summarize(rows, truths, B, *, bootstrap=None, null=False):
    """Reduce arrays in arm, task, replay order. Keep the oracle error shared by replays."""
    names = list(rows[0])
    nt = len(rows)
    nr = len(rows[0][MC]["p_raw"])
    results = {}
    for arm in names:
        records = [r[arm] for r in rows]
        total = nt * nr
        abstain = int(np.sum([r["abstained"] for r in records]))
        alphas = [a for r in records for a in r["alpha_eff"] if a is not None]
        summary = results[arm] = dict(
            budget_ledger(records, B), n_tasks=nt, replays_per_task=nr, n_total=total,
            n_abstain=abstain, abstention_rate=abstain / total,
            median_ess=np.median([r["ess"] for r in records]),
            tail_fill_frac_mean=np.mean([r["tail_fill_frac"] for r in records]),
            tail_underfilled_rate=np.mean([r["tail_underfilled"] for r in records]),
            pos_loss_max_weight_p95=np.quantile([r["pos_loss_max_weight"] for r in records], 0.95),
            eff_tail_obs_mean=np.mean([r["eff_tail_obs"] for r in records]),
            alpha_eff_mean=np.mean(alphas) if alphas else None,
            raw_second_moment_mean=np.mean([r["raw_second_moment"] for r in records]),
            wall_sec_total=sum(r["wall_sec_total"] for r in records),
        )
        if null:
            if nt == 1 and arm in CANDIDATES:
                summary["stratified_verification"] = records[0]["stratified_verification"]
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
        bounds = {}
        if metric == "cvar_99" and bootstrap is not None:
            bounds = harmonic_lower_bounds(squared, names, [x["domain"] for x in truths], bootstrap)
        for i, stats in enumerate(efficiencies(names, squared.mean(axis=2))):
            arm = names[i]
            stats.update(mean=estimates[i].mean(), true_mean=true.mean(), bias=bias[i],
                         bias_se=bias_se[i], bias_zscore=ratio(bias[i], bias_se[i]))
            stats["within_task_variance"] = estimates[i].var(axis=1, ddof=1).mean()
            if metric == "p_cv":
                results[arm]["crossfit_variance_gain"] = ratio(
                    results[arm]["p_raw"]["within_task_variance"], stats["within_task_variance"]
                )
            if arm in bounds:
                stats["harmonic_vrf_lcl95"] = bounds[arm]
            if metric == "cvar_99":
                u = np.mean([r[arm]["cvar_upper"] for r in rows])
                # Undefended IEEE OMC samples the trigger union only. The direct
                # weighted mass then omits off-trigger zeros. All losses are
                # nonnegative with gamma=0, so the complement still covers them.
                zero = np.array([r[arm]["target_frac_zero_is"] for r in rows])
                zero_bias = zero.mean() - np.mean([x["frac_zero"] for x in truths])
                zero_se = np.sqrt((zero.var(axis=1, ddof=1) / nr +
                                   np.square([x["p_se"] for x in truths])).sum()) / nt
                stats.update(target_frac_zero_bias_zscore=ratio(zero_bias, zero_se),
                             cvar_upper_mean=u, bracket_holds=stats["mean"] <= true.mean() <= u,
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


def paired_tost(differences, margin):
    """Two one-sided paired t tests at 5%, using one difference per task."""
    n = len(differences)
    result = dict(margin=margin, equivalent=False, ci90=None, p_lower=None, p_upper=None)
    if n < 2 or margin <= 0:
        return result
    mean = np.mean(differences)
    se = np.std(differences, ddof=1) / np.sqrt(n)
    if se == 0:
        # Limiting one-sided tests for identical paired differences.
        lower, upper = float(mean <= -margin), float(mean >= margin)
    else:
        lower = t.sf((mean + margin) / se, n - 1)
        upper = t.cdf((mean - margin) / se, n - 1)
    radius = t.ppf(0.95, n - 1) * se
    result.update(ci90=[mean - radius, mean + radius], p_lower=lower, p_upper=upper,
                  equivalent=max(lower, upper) < 0.05)
    return result


def summarize_rs(items, regime):
    """Pointwise Student intervals use task means of paired replay differences."""
    domain = items[0]["domain"]
    names = rs_arms(domain)
    references = [name for name in names if name in BASELINES]
    records = [item["rs"][regime] for item in items if regime in item["rs"]]
    if not records or any(set(row) != set(names) for row in records):
        raise ValueError(f"Incomplete R&S arm matrix for {regime}")
    outcomes = {
        name: {key: np.array([row[name][key] for row in records], dtype=float)
               for key in ("regret", "tie_aware_regret", "pcs_exact", "pcs_tol")}
        for name in names
    }
    best = min(references, key=lambda a: outcomes[a]["regret"].mean())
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
            if domain == "kf49" and ref == OMC and key == "regret":
                stats["tost"] = paired_tost(paired, 0.15 * outcomes[MC]["regret"].mean())
        return stats

    results = {}
    for name in names:
        rows = [row[name] for row in records]
        ledger = budget_ledger(rows, RS_BUDGET)
        for row in rows:
            check_policy_ledger(row)
        comparisons = {ref: paired_stats(name, ref) for ref in references}
        values = outcomes[name]
        results[name] = dict(
            ledger, **policy_ledger(ledger), rs_wall_sec=sum(row["rs_wall_sec"] for row in rows),
            n_tasks=nt, replays_per_task=values["regret"].shape[1],
            mean_cvar_regret=values["regret"].mean(), best_baseline=best,
            mean_tie_aware_regret=values["tie_aware_regret"].mean(),
            paired_vs_baselines=comparisons,
            paired_difference=comparisons[best]["regret_diff"],
            paired_difference_ci95=comparisons[best]["regret_diff_ci95"],
            pcs_exact=values["pcs_exact"].mean(), pcs_tol=values["pcs_tol"].mean(),
        )
    return results


def held_out_scores(X, y, clusters):
    """Ridge logistic regression with training-only standardization in each fold."""
    scores = np.empty(len(y))
    for cluster in np.unique(clusters):
        test = clusters == cluster
        train = ~test
        targets = y[train]
        if not len(targets) or np.ptp(targets) == 0:
            scores[test] = (targets.sum() + 0.5) / (len(targets) + 1)
            continue
        scale = X[train].std(axis=0)
        Z = (X - X[train].mean(axis=0)) / np.where(scale > 1e-12, scale, 1.0)
        design = np.column_stack((np.ones(len(y)), Z))
        A = design[train]

        def objective(coef):
            z = A @ coef
            penalty = np.r_[0.0, coef[1:]]
            value = np.sum(np.logaddexp(0, z) - targets * z) + 0.5 * penalty @ penalty
            return value, A.T @ (expit(z) - targets) + penalty

        fit = minimize(objective, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(f"Transfer predictor did not converge: {fit.message}")
        scores[test] = expit(design[test] @ fit.x)
    return scores


def transfer_predictor(prepared, items, budget, candidate):
    """Reserve replay zero for features and use later paired replays for labels.

    With common random numbers, the focused pilot can share outcomes with MC
    on exact nulls. Drop the entire feature replay from both arms' label MSEs.
    Keep matched operating days and their empirical shifts in the same fold.
    """
    observations = []
    label_ranges = {}
    for domain, meta in prepared.items():
        spectrum = meta["operators"]["m1"]["eigenvalues"]
        for group in ("aligned", "shift", "exact_null"):
            for index, truth in enumerate(meta["truths"][group]):
                arms = items[domain, group, index]["budgets"][budget]
                pilot = arms[candidate]
                features = dict(k_wishart_over_d=meta["k_wishart"] / meta["d"],
                                top_eigenvalue_gap=spectrum[0] - spectrum[1],
                                pilot_hit_rate=pilot["pilot_hit_rate"][0],
                                max_sign_margin=pilot["max_sign_margin"][0])
                cluster = group
                if group == "shift" and domain in ("ieee118", "supply80"):
                    cluster = "aligned"
                nr = len(pilot["cvar_99"])
                label_ranges[group] = [1, nr]

                def label_vrf(metric, target):
                    if nr < 2:
                        return None
                    mc_error = np.asarray(arms[MC][metric][1:]) - target
                    candidate_error = np.asarray(pilot[metric][1:]) - target
                    return ratio(np.mean(mc_error**2), np.mean(candidate_error**2))

                vrf = label_vrf("cvar_99", truth["cvar_99_true"])
                observations.append(dict(task_id=truth["task_id"], group=group, domain=domain,
                                         fold=f"{domain}/{cluster}/{index}", features=features,
                                         feature_replay_index=0, label_replay_range=label_ranges[group],
                                         vrf_cvar=vrf, beats_mc_cvar=None if vrf is None else vrf > 1.0,
                                         vrf_p_cv=label_vrf("p_cv", truth["p_true"]), score=None))

    valid = [row for row in observations if row["vrf_cvar"] is not None]
    # Ranges are half-open. Exact nulls have more replays than aligned tasks.
    result = dict(method="Leave one task cluster out, ridge logistic regression",
                  pilot_replay=0, feature_replay_index=0,
                  label_replay_range=label_ranges.get("aligned", next(iter(label_ranges.values()), None)),
                  label_replay_range_by_group=label_ranges,
                  n_tasks=len(observations), n_undefined=len(observations) - len(valid),
                  auc=None, accuracy=None, positive_vrf_precision=None, predictions=observations)
    if not valid:
        return result
    X = np.array([list(row["features"].values()) for row in valid], dtype=float)
    y = np.array([row["beats_mc_cvar"] for row in valid], dtype=int)
    scores = held_out_scores(X, y, np.array([row["fold"] for row in valid]))
    for row, score in zip(valid, scores, strict=True):
        row["score"] = score
    positive = scores >= 0.5
    n = y.sum()
    result.update(auc=ratio(rankdata(scores)[y == 1].sum() - n * (n + 1) / 2, n * (len(y) - n)),
                  accuracy=np.mean(positive == y),
                  positive_vrf_precision=ratio(y[positive].sum(), positive.sum()),
                  n_positive=n, n_predicted_positive=positive.sum())
    return result


def gate_result(checks):
    return dict(passed=bool(checks) and all(checks.values()), checks=checks)


def passes_z(value):
    return value is not None and abs(value) <= 2.58


def harmonic(stats, metric, reference):
    return stats[metric]["equal_task_harmonic_vrf_vs_" + reference]


def estimation_gates(summary, arm):
    """G1 covers all budgets. G2 and G3 use paired, equally weighted tasks at 256."""
    aligned = summary["aligned_results"]
    g1, g2, g3 = {}, {}, {}
    interaction = {}
    for domain, budgets in aligned.items():
        for budget, arms in budgets.items():
            cell = arms[arm]
            for metric in ("p_raw", "p_cv"):
                g1[f"{domain}/{budget}/{metric}"] = passes_z(cell[metric]["bias_zscore"])
            risk = cell["cvar_99"]
            g1[f"{domain}/{budget}/ru_bracket"] = risk["bracket_holds"]
            g1[f"{domain}/{budget}/target_zero_mass"] = (
                risk["target_frac_zero_is_full_support"] and passes_z(risk["target_frac_zero_bias_zscore"])
            )

        cell = budgets["256"][arm]
        for ref in (MC, CE):
            bound = cell["cvar_99"]["harmonic_vrf_lcl95"][ref]
            g2[f"{domain}/lcl95_vs_{ref}"] = bound is not None and bound > 1.0
        if domain in ("ieee118", "kf49"):
            for metric in METRICS:
                value = harmonic(cell, metric, AXIS)
                g3[f"{domain}/{metric}/vs_axis"] = value is not None and value >= 2.0
            interaction[domain] = {}
            for metric in ("p_cv", "cvar_99"):
                value = harmonic(cell, metric, OMC)
                interaction[domain][metric] = dict(
                    harmonic_vrf_vs_omc=value,
                    direction=None if value is None else int(np.sign(value - 1.0)),
                )
                if domain == "ieee118":
                    g2[f"{domain}/{metric}/vs_omc"] = value is not None and value > 2.0
                else:
                    interaction[domain][metric]["harmonic_vrf_vs_pair_omc"] = harmonic(cell, metric, PAIR_OMC)
                    g2[f"{domain}/{metric}/omc_direction_reported"] = value is not None

    combined = summary["all_domains"]
    bound = combined["256"][arm]["cvar_99"]["harmonic_vrf_lcl95"][SYMMETRIC]
    g2["cross_domain/lcl95_vs_sym0"] = bound is not None and bound > 1.0
    g2["all_common_arms"] = all(
        set.intersection(*(set(rows[B]) for rows in aligned.values())) == set(arms)
        for B, arms in combined.items()
    )
    g1["all_nine_domain_budget_cells"] = len(aligned) == 3 and all(
        set(budgets) == {"128", "256", "512"} for budgets in aligned.values()
    )
    g2["all_36_targets"] = len(aligned) == 3 and all(
        budgets["256"][arm]["n_tasks"] == 12 for budgets in aligned.values()
    )
    g3["both_non_axis_domains"] = {"ieee118", "kf49"} <= set(aligned)
    return dict(G1=gate_result(g1), G2=dict(gate_result(g2), omc_interaction=interaction),
                G3=gate_result(g3))


def decision_gate(summary, arm):
    """Gate on 12 aligned tasks per domain and report two-task near ties separately."""
    aligned, near_tie, diagnostics = {}, {}, {}
    for domain in DOMAINS:
        for regime, expected, checks in (("aligned", 12, aligned), ("near_tie", 2, near_tie)):
            key = f"{domain}/{regime}"
            rows = summary["rs_results"].get(domain, {}).get(regime, {})
            checks[key + "/complete_matrix"] = set(rows) == set(rs_arms(domain))
            if arm not in rows:
                continue
            row = rows[arm]
            checks[key + "/task_count"] = row["n_tasks"] == expected
            checks[key + "/tie_metrics"] = (0 <= row["pcs_exact"] <= row["pcs_tol"] <= 1
                                            and 0 <= row["mean_tie_aware_regret"] <= row["mean_cvar_regret"])
            comparisons = row["paired_vs_baselines"]
            if regime == "near_tie":
                diagnostics[domain] = dict(
                    n_tasks=row["n_tasks"], df=row["n_tasks"] - 1,
                    mean_cvar_regret=row["mean_cvar_regret"],
                    mean_tie_aware_regret=row["mean_tie_aware_regret"],
                    pcs_exact=row["pcs_exact"], pcs_tol=row["pcs_tol"],
                    paired_vs_baselines={ref: comparisons[ref] for ref in (MC, OMC)},
                )
            if domain == "kf49":
                checks[key + "/tost_vs_omc"] = comparisons[OMC]["tost"]["equivalent"]
            else:
                for ref in (MC, OMC):
                    ci = comparisons[ref]["regret_diff_ci95"]
                    checks[key + "/regret_vs_" + ref] = ci is not None and ci[1] < 0.0
    return dict(gate_result(aligned),
                near_tie_diagnostic=dict(gate_result(near_tie), by_domain=diagnostics))


def exact_null_certificate():
    """Use the minimum active defense for all rules, including adaptive alpha."""
    from archive_subspace_is import safety_certificates

    certify = safety_certificates.certify_all_27_exact_nulls
    if set(signature(certify).parameters) != {"h_schedule", "alpha"}:
        return certify(h_schedule=H_SCHEDULE, n0_schedule=N0_SCHEDULE, alpha=0.10)
    # The initial Track 1 interface derived n0 from B. Check both schedules
    # in every returned cell under either interface.
    return certify(h_schedule=tuple(H_SCHEDULE.values()), alpha=0.10)


def certificate_passes(report):
    """Require all 27 distinct controls and their numerical error enclosures."""
    expected = {(d, p, B) for d in DOMAINS for p in (0.005, 0.010, 0.020) for B in H_SCHEDULE}
    if report.get("alpha") != 0.10 or not report.get("all_27_below_1_25"):
        return False
    for cell in report.get("cells", []):
        key = (cell.get("domain"), cell.get("p"), cell.get("B"))
        if key not in expected:
            return False
        expected.remove(key)
        B = cell["B"]
        if (not cell.get("passed") or cell.get("h_min") != H_SCHEDULE[B]
                or cell.get("n0") != N0_SCHEDULE[B]
                or any(not 0 < cell.get(metric + "_upper", 0) <= 1.25 for metric in METRICS)):
            return False
        errors = cell.get("errors", {})
        err, tail = errors.get("quadrature_error", -1), errors.get("outer_tail_bound", -1)
        denom = cell.get("denominator_lower", 0)
        active = cell.get("activation_upper", -1)
        if not (0 < cell.get("M_n", 0) <= cell.get("A", 0)
                and 0 <= err and 0 <= tail and 0 < denom <= cell.get("M_B", 0) - err - tail
                and 0 <= active <= 1):
            return False
        numerator = (1 - active) * (cell["M_n"] + err) + active * (cell["A"] + err) + tail
        if not numerator / denom <= cell["cvar_99_upper"]:
            return False
    return not expected


def stratified_passes(report, cfg, arm, B, truth, rank):
    """Check simulated active strata separately from the unconditional CP test."""
    expected = dict(gate_options(arm, B), B=B, p=truth["p_true"], domain=truth["domain"],
                    replays_per_k=cfg["stratified_replays_per_k"])
    if any(report.get(key) != value for key, value in expected.items()):
        return False
    active = [k for k in K_VALUES if k >= H_SCHEDULE[B]] if rank else []
    strata = report.get("strata", [])
    if [row["k"] for row in strata] != active:
        return False
    for row in strata:
        alpha = 0.25 if arm == ADAPT_ALPHA and row["k"] <= 5 else 0.10
        if row.get("alpha_eff") != alpha:
            return False
    ratios = report.get("ratios", {})
    return bool(report.get("all_below_1_25") and report.get("within_analytical_bounds")
                and 0 <= report.get("orthogonality_frob", -1) <= 1e-10
                and all(0 <= ratios.get(m, -1) <= 1.25 for m in METRICS))


def safety_gate(summary, arm):
    """Combine independent analytical, unconditional and stratified evidence."""
    checks = dict(all_27_certificates=certificate_passes(summary["exact_null_certificate"]))
    cfg = summary["config"]
    controls, shifts = {}, {}
    for domain, budgets in summary["exact_null_safety"].items():
        meta = summary["prepared_archives"][domain]
        truths = meta["truths"]["exact_null"]
        for B, rows in budgets.items():
            cells = rows[arm]["per_task"]
            for truth in truths:
                tid = truth["task_id"]
                cell = cells[tid]
                verification = cell["stratified_verification"]
                controls[f"{domain}/{B}/{tid}"] = dict(
                    orthogonal=truth["archive_overlap"] <= 1e-10,
                    abstention=cell["n_total"] == 200 and cell["clopper_pearson_lcl"] >= 0.95,
                    stratified=stratified_passes(verification, cfg, arm, int(B), truth, meta["k_wishart"]),
                )
            shift = summary["empirical_shift"][domain][B][arm]
            for ref in (STATIC, SYMMETRIC):
                for metric in METRICS:
                    vrf = harmonic(shift, metric, ref)
                    shifts[f"{domain}/{B}/{metric}/vs_{ref}"] = vrf is not None and vrf > 1.0

    checks.update(all_27_controls=len(controls) == 27,
                  orthogonality=all(row["orthogonal"] for row in controls.values()),
                  unconditional_cp=all(row["abstention"] for row in controls.values()),
                  stratified=all(row["stratified"] for row in controls.values()),
                  empirical_shift=bool(shifts) and all(shifts.values()))
    return dict(gate_result(checks), per_control=controls, empirical_shift=shifts)


def promotion_scorecard(summary):
    """Require a single global candidate and keep smoke and partial runs ineligible."""
    cfg = summary["config"]
    full = (not cfg["smoke"] and tuple(cfg["domains"]) == DOMAINS
            and cfg["budgets"] == list(H_SCHEDULE) and cfg["dev_replays"] == 80
            and cfg["null_replays"] == 200
            and cfg["stratified_replays_per_k"] == cfg["manifest_stratified_replays_per_k"])

    def score(name):
        return summary["all_domains"]["256"][name]["cvar_99"]["harmonic_vrf_lcl95"][MC]

    candidates = {}
    eligible = []
    for arm in CANDIDATES:
        gates = estimation_gates(summary, arm)
        gates["G4"] = decision_gate(summary, arm)
        gates["G5"] = safety_gate(summary, arm)
        passed = full and score(arm) is not None and all(gate["passed"] for gate in gates.values())
        candidates[arm] = dict(gates, selection_lcl95=score(arm), passed=passed)
        if passed:
            eligible.append(arm)

    winner = max(eligible, key=score, default=None)
    return dict(
        candidates=candidates, full_dev_design=full, smoke_only=cfg["smoke"],
        selected_rule=winner, passed=winner is not None, promotion=winner is not None,
        sealed_confirmation_locked=True,
        selection_rule="Highest global CVaR harmonic VRF lower bound vs MC among passing rules. "
                       "Break ties in manifest order.",
        bootstrap="1000 paired draws of tasks within domains and replays within tasks. "
                  "Undefined ratios invalidate the lower bound.",
        zero_mass_test="Full-support weighted zero mass, absolute z at most 2.58.",
        decision_regimes=["aligned"], diagnostic_regimes=["near_tie"],
        empirical_shift_test="Harmonic VRF above one vs both ungated proposals for each "
                             "domain, budget and metric.",
        stratified_test="Require active strata, ratios within the analytical bounds "
                        "and all ratios at most 1.25.",
        tie_aware_regret="Positive part of regret minus 2% of the best policy CVaR.",
    )


def reduce_results(cfg, prepared, items):
    summary = dict(config=cfg, prepared_archives=prepared, aligned_results={}, rs_results={},
                   exact_null_safety={}, empirical_shift={}, rho_response_curve={})
    summary["per_task"] = per_task = {}
    summary["all_domains"] = combined = {}
    summary["transfer_predictor"] = {}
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
                points = [dict(task_id=x["task_id"], rho=x["static_proposal_leakage"]["rho"],
                               rho_rms=x["static_proposal_leakage"]["rho_rms"],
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
                    rows, truths, B, null=null,
                    bootstrap=stream(domain, 8, B) if group == "aligned" else None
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
                    cells = {x["task_id"]: summarize([row], [x], B, null=True)
                             for row, x in zip(rows, truths, strict=True)}
                    for name, result in stats.items():
                        result["per_task"] = {tid: cell[name] for tid, cell in cells.items()}
    for B in cfg["budgets"]:
        rows = [item["budgets"][str(B)] for item in all_targets]
        # Domain-specific OMC arms have no counterparts in the other domains.
        common = set.intersection(*(set(row) for row in rows))
        rows = [{arm: value for arm, value in row.items() if arm in common} for row in rows]
        combined[str(B)] = summarize(rows, all_truths, B, bootstrap=np.random.SeedSequence([SEED, 9, B]))
        summary["transfer_predictor"][str(B)] = {
            arm: transfer_predictor(prepared, items, str(B), arm) for arm in CANDIDATES
        }
    summary["exact_null_certificate"] = exact_null_certificate()
    summary["v2_1_promotion_scorecard"] = promotion_scorecard(summary)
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
            rows = item["budgets"][str(B)]
            check_replays(rows, names, REPLAY_FIELDS, nr, B, path)
            if any(rows[arm]["n0"] != N0_SCHEDULE[B] for arm in RULES if arm in rows):
                raise ValueError(f"Unexpected focused pilot schedule in {path}")
            if group == "exact_null" and any(
                    not rows[arm].get("stratified_verification") for arm in CANDIDATES):
                raise ValueError(f"Missing stratified verification in {path}")
        regimes = {"aligned"} if group == "aligned" else set()
        if "near_tie" in truth:
            regimes.add("near_tie")
        if set(item["rs"]) != regimes:
            raise ValueError(f"Unexpected policy regimes in {path}")
        for rows in item["rs"].values():
            check_replays(rows, rs_arms(domain), POLICY_FIELDS, nr, RS_BUDGET, path)
            for arm, row in rows.items():
                check_policy_ledger(row)
                if row["n0"] != item["budgets"][str(RS_BUDGET)][arm]["n0"]:
                    raise ValueError(f"Policy pilot differs from scalar pilot in {path}")
    return items


def main():
    args = parse_args()
    cfg = configuration(args)
    if args.stage != "prepare" and not hasattr(gates_and_estimators, "default_h_min"):
        raise RuntimeError("Phase 2 execution requires the Track 1 estimators and safety certificates")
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
        output = args.output_dir / "phase2_dev_summary.json"
        if output.exists():
            previous = read_json(output)
            if any(previous.get(k) != v for k, v in identity.items()):
                raise ValueError(f"Incompatible summary {output}. Use a separate output directory.")
        summary = reduce_results(cfg, prepared, merge_replay_blocks(blocks, cfg))
        summary.update(identity)
        write_json(output, summary)


if __name__ == "__main__":
    main()
