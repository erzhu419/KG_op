#!/usr/bin/env python3
"""Run the frozen v2.2 development study locally or one deterministic task shard at a time.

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
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr
from scipy.stats import beta, rankdata, t

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "workflow" / "02_plan" / "protocol_manifest_v2_2.json"
sys.path.insert(0, str(PROJECT / "src"))
import archive_subspace_is as core
from archive_subspace_is import baselines, gates_and_estimators
from archive_subspace_is.benchmarks import make_ieee118_suite, make_kf49_suite, make_supply80_suite
from archive_subspace_is.benchmarks import kf49_nonlinear as kf
from archive_subspace_is.benchmarks.ieee_corrective_opf import CASE118_PATH, CASE118_SHA256, IEEE118Task
from archive_subspace_is.benchmarks.kf49_nonlinear import KF49_SHA256


DOMAINS = ("ieee118", "kf49", "supply80")
MANIFEST_SHA256 = "bb457d5aed1a765202d8c6413aa28ef4fc80c442cd812070169fbaff0d371da9"
SEED = 20261231
SUITE_SEED = 2028
BOOTSTRAP_SEED = 2026123101
SHIFT_REPLAYS = {"ieee118": 80, "kf49": 320, "supply80": 320}
RS_TASKS = {"ieee118": 12, "kf49": 48, "supply80": 12}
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
PRIMARY = "focused_G_C_sqrt"
P1 = "focused_G_C_sqrt_p1_q75"
LEGACY = "focused_G_C_h344_r120"
M1B = "M1b_focused_G_C_sqrt"
CE_MATCHED = "archive_projected_ce_is_r145"
RULES = {
    PRIMARY: "G_C_sqrt",
    "focused_G_C_adapt": "G_C_adapt",
    P1: "G_C_sqrt",
    LEGACY: "G_C_global_local_model_averaging",
    M1B: "G_C_sqrt",
    "focused_G_A_h344": "G_A_hierarchical",
    "focused_G_B_h344": "G_B_pairwise",
}
ABLATIONS = (*tuple(RULES)[1:], CE_MATCHED)
COMMON_BASELINES = (
    MC, OMC, CE, "deo_murthy_ssis_published", "quadratic_ssis_variant", AXIS,
    "axis_aligned_tuned_rank", STATIC, SYMMETRIC, "unimodal_antipodal",
    "cold_projected_ce_is", "cold_full_ce_is", "zerosim_proxy_best_is",
)
BASELINES = (*COMMON_BASELINES, DEFENSIVE_OMC, PAIR_OMC)
SAFETY_ARMS = (MC, STATIC, SYMMETRIC, CE, PRIMARY)
BOOTSTRAP_REFS = (MC, CE, SYMMETRIC)
METRICS = ("p_raw", "p_cv", "cvar_99")
RS_BUDGET = 256
POLICIES = 6
TAIL_FIELDS = ("tail_fill_frac", "tail_underfilled", "pos_loss_max_weight", "eff_tail_obs")
REPLAY_FIELDS = (*METRICS, "cvar_upper", "ess", "abstained", "proposal_frac_zero",
                 "target_frac_zero_is", *TAIL_FIELDS, "alpha_eff", "raw_second_moment",
                 "pilot_hit_rate", "max_sign_margin", "signed_hits")
POLICY_FIELDS = ("regret", "tie_aware_regret", "selected", "pcs_exact", "pcs_tol")


def rs_arms(domain):
    extra = {"ieee118": (DEFENSIVE_OMC,), "kf49": (PAIR_OMC,), "supply80": ()}
    return (*COMMON_BASELINES, *extra[domain], *RULES, CE_MATCHED)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--domains", default=",".join(DOMAINS))
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--ieee-replay-block-size", type=int, default=10,
                        help="Replays per IEEE aligned or any shift work item")
    parser.add_argument("--stage", choices=("prepare", "shard", "run", "reduce", "all"), default="all")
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


def development_input(args, domain):
    """Check the entire path before either hashing or invoking the benchmark loader."""
    if domain == "ieee118":
        path = args.ieee_case_path or CASE118_PATH
        expected = "pglib_opf_case118_ieee.m"
    elif domain == "kf49":
        folder = args.kf49_data_dir
        if folder is None:
            folder = os.getenv("KF49_DATA_DIR", kf._DEFAULT_DIR)
        path = Path(folder) / kf.KF49_FILENAME
        expected = "49_Industry_Portfolios_daily_CSV.zip"
    else:
        raise ValueError(f"No external input for {domain}")
    if (path.name != expected or "case300" in str(path).lower()
            or any(p.is_symlink() for p in (path, *path.parents))
            or "case300" in str(path.resolve()).lower()):
        raise PermissionError(f"Expected {expected} on a development path without symlinks")
    return path


def configuration(args):
    if args.use_kf49_fixture and not args.smoke:
        raise ValueError("--use-kf49-fixture requires --smoke")
    if args.ieee_case_path is not None:
        if file_sha256(development_input(args, "ieee118")) != CASE118_SHA256:
            raise PermissionError("Only the pinned IEEE-118 development case is allowed")
    protocol = read_json(MANIFEST)
    design = protocol["prospective_v2_2_dev_design"]
    rules = protocol["frozen_primary_estimator"]
    h = {str(B): value for B, value in H_SCHEDULE.items()}
    n0 = {str(B): value for B, value in N0_SCHEDULE.items()}
    if (protocol["protocol_version"] != "2.2" or file_sha256(MANIFEST) != MANIFEST_SHA256
            or design["fresh_dev_suite_seed"] != SUITE_SEED
            or design["fresh_dev_stream_seed"] != SEED or design["bootstrap_seed"] != BOOTSTRAP_SEED
            or design["shift_replays_by_domain"] != SHIFT_REPLAYS
            or design.get("bootstrap_percentile_convention") != {"lower": "lower", "upper": "higher"}
            or design["rs_aligned_tasks_by_domain"] != RS_TASKS
            or rules["primary_arm"] != PRIMARY or rules["automatic_challenger_promotion"]
            or set(rules["labeled_ablations_only"]) != set(ABLATIONS) - {CE_MATCHED}
            or rules["pilot_radius_mult"] != core.V22_PILOT_RADIUS_MULT
            or rules["pilot_radius_cap"] != core.V22_PILOT_RADIUS_CAP
            or rules["pilot_sizes"] != n0 or rules["activation_h_min_schedule"] != h):
        raise ValueError("Runner and frozen v2.2 manifest disagree")
    smoke = args.smoke
    # Smoke runs exercise all schedules and all 48 distinct KF49 decisions.
    return dict(
        protocol="2.2", protocol_version="2.2", seed=SEED, suite_seed=SUITE_SEED, bootstrap_seed=BOOTSTRAP_SEED,
        smoke=smoke, h_schedule=h, n0_schedule=n0, k_values=list(K_VALUES),
        primary=PRIMARY, ablations=list(ABLATIONS), domains=args.domains, num_shards=args.num_shards,
        stratified_replays_per_k=3 if smoke else design["null_stratified_replays_per_stratum"],
        ieee_replay_block_size=args.ieee_replay_block_size,
        use_kf49_fixture=smoke and (args.use_kf49_fixture or args.kf49_data_dir is None),
        n_archive=2 if smoke else design["archive_tasks_per_domain"],
        n_targets=2 if smoke else design["scalar_target_tasks_per_domain"],
        rs_tasks={d: 2 if smoke and d != "kf49" else RS_TASKS[d] for d in args.domains},
        n_near=design["rs_near_tie_tasks_per_domain"],
        n_archive_draws=2048 if smoke else design["n_archive_draws"], q0=design["q0"],
        n_oracle={d: 2000 if smoke else design["n_oracle"][d] for d in args.domains},
        budgets=design["budgets"], dev_replays=4 if smoke else design["dev_replays"],
        rs_replays=4 if smoke else design["rs_replays"],
        shift_replays={d: 8 if smoke else SHIFT_REPLAYS[d] for d in args.domains},
        null_replays=8 if smoke else design["null_unconditional_replays"],
        n_mc=design["n_mc_wishart"], k_max=design["k_max"], alpha_rank=design["alpha_rank"],
        aligned_bootstrap_draws=64 if smoke else design["aligned_bootstrap_draws"],
        shift_bootstrap_draws=128 if smoke else design["shift_bootstrap_draws"],
        overlap_replays=32 if smoke else 2000,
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


def source_provenance(use_kf49_fixture=False):
    # Keep this list restricted to the development implementation.
    package = PROJECT / "src" / "archive_subspace_is"
    paths = [Path(__file__).resolve(), *(package / (name + ".py") for name in
             ("__init__", "baselines", "gates_and_estimators", "subspace", "safety_certificates"))]
    paths.extend(package / "benchmarks" / (name + ".py") for name in
                 ("__init__", "ieee_corrective_opf", "kf49_nonlinear", "supply_recourse"))
    hashes = {str(path.relative_to(PROJECT)): file_sha256(path) for path in paths}
    inputs = {"ieee118": CASE118_SHA256}
    if not use_kf49_fixture:
        inputs["kf49"] = KF49_SHA256
    return dict(manifest_sha256=file_sha256(MANIFEST), source_sha256=hashes, input_sha256=inputs,
                source_code_sha=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest())


def make_suite(args, cfg, domain, *, archive=False, basis=None, near_tie=False, n_targets=None):
    options = dict(seed=cfg["suite_seed"], near_tie=near_tie, archive_basis=basis,
                   n_archive=cfg["n_archive"] if archive else 0,
                   n_targets=cfg["n_targets"] if n_targets is None else n_targets)
    if domain == "ieee118":
        # The development OPF factory passes threads=1 to HiGHS via linprog.
        options["path"] = development_input(args, domain)
        return make_ieee118_suite(**options)
    if domain == "kf49":
        # The development factory restricts the checked archive to 1999–2010.
        folder = None if cfg["use_kf49_fixture"] else development_input(args, domain).parent
        suite = make_kf49_suite(**options, data_dir=folder,
                                use_fixture=cfg["use_kf49_fixture"])
        if not cfg["use_kf49_fixture"] and suite.target_tasks[0].data.sha256 != KF49_SHA256:
            raise ValueError("Unexpected KF49 development input")
        return suite
    return make_supply80_suite(**options)


ODD_PATTERNS = {s for s in product((-1, 1), repeat=4) if np.prod(s) == -1}


def kf49_balance(tasks):
    counts = Counter(tuple(task.signs) for task in tasks)
    if counts != {s: 6 for s in ODD_PATTERNS} or len({task.task_id for task in tasks}) != 48:
        raise ValueError("KF49 R&S requires six distinct targets per odd sign pattern")
    return {"".join("+" if sign > 0 else "-" for sign in s): counts[s] for s in sorted(counts)}


def kf49_rs_panel(args, cfg, *, near_tie=False):
    # Skip the first two complete octets, preserving the scalar suite verbatim.
    tasks = make_suite(args, cfg, "kf49", near_tie=near_tie, n_targets=64).target_tasks[16:]
    kf49_balance(tasks)
    return tasks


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
    arrays = {"tail_m1": ops["m1"].tail_Z}
    for name, op in ops.items():
        # All pooling ablations use the primary rank. M2 can have fewer positive roots.
        U = core.leading_subspace(op, k)
        modes, weights, radii = core.fit_archive_modes_with_cluster_radii(op.tail_Z, U)
        if name == "m1":
            arrays["q75_m1"] = radii
        arrays.update({"U_" + name: U, "modes_" + name: modes, "weights_" + name: weights})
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
    # Leave out the same block for every policy when diagnosing truth-bank noise.
    folds = np.split(costs, 8)
    jackknife = []
    for i in range(len(folds)):
        rest = np.concatenate(folds[:i] + folds[i+1:])
        jackknife.append([core.weighted_ru_cvar(c, np.ones(len(c))) for c in rest.T])
    return dict(policy_cvar_true=values, best_two_gap=second - best, tol=0.02 * best,
                policy_cvar_delete_block=jackknife)


def bootstrap_oracle(losses, draws, rng):
    """Exact pairs bootstrap of a nonnegative empirical loss bank with gamma zero.

    Simulate the top m uniform order statistics by exponential spacings.
    Given the mth, the other n-m uniforms lie independently below it. Only
    their hit count is needed. This costs O(draws * m), even for 80k banks.
    """
    n = len(losses)
    if n % 100 or np.min(losses) < 0:
        raise ValueError("The 1% bootstrap needs a nonnegative bank divisible by 100")
    m = n // 100
    descending = np.sort(losses)[::-1]
    p = np.mean(descending > 0)
    samples = np.empty((draws, 2))
    for start in range(0, draws, 512):
        block = samples[start:start + 512]
        u = rng.exponential(size=(len(block), m)).cumsum(axis=1)
        u /= u[:, -1:] + rng.gamma(n - m + 1, size=(len(block), 1))
        top = descending[(n * u).astype(int)]
        remaining = np.maximum(0, (p - u[:, -1]) / (1 - u[:, -1]))
        hits = (top > 0).sum(axis=1) + rng.binomial(n - m, remaining)
        block[:, 0] = hits / n
        block[:, 1] = top.mean(axis=1)
    return samples


def shift_marginal_truth(task):
    """Reuse the calibrated marginal laws without treating shifts as orthogonal."""
    if task.domain == "kf49":
        p = float(task.task_id.rsplit("_", 1)[1])
        if not np.allclose(task.trigger_normals @ task.trigger_normals.T, np.eye(4)):
            raise ValueError("KF49 shift books are not independent")
        return replace(task, shift_volatility=None, p_null=p).analytical_truth()
    if task.domain == "supply80" and task.shift_threshold is not None:
        p = float(task.task_id.rsplit("-", 1)[1])
        routes = task.omc_halfspaces()[0].reshape(5, 4, -1)
        return replace(task, shift_kind="exact_null", p_null=p, shift_threshold=None,
                       null_routes=routes).analytical_truth()
    return None


def oracle(task, Z, model, group, near):
    """Use nominal independent rows. The RU standard error uses the fitted hinge."""
    if (group == "exact_null") != task.is_exact_null:
        raise ValueError("Exact-null labels disagree with the task group")
    directions, thresholds = task.omc_halfspaces()
    if task.is_exact_null:
        overlap = directions @ model["U_m1"]
        max_abs_overlap = np.max(np.abs(overlap), initial=0.0)
        if not np.linalg.norm(overlap) < 1e-10:
            raise ValueError(f"{task.task_id} is not orthogonal to the fitted archive")
    if group == "rs":
        costs = task.evaluate_policies(Z)
        truth = dict(task_id=task.task_id, domain=task.domain, signs=task.signs, **policy_truth(costs))
        if near is not None:
            close = near.evaluate_policies(Z)
            truth["near_tie"] = policy_truth(close)
        return truth, None
    if group == "aligned" and task.domain != "kf49":
        costs = task.evaluate_policies(Z)
        losses = costs[:, 0] if task.domain == "ieee118" else task.evaluate(Z)
    else:
        losses = task.evaluate(Z)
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
    if group == "shift":
        marginal = shift_marginal_truth(task)
        if marginal is not None:
            truth.update(marginal, truth_source="analytical_marginal", p_se=0., cvar_99_se=0.,
                         frac_zero=1.0 - marginal["p_true"])
    if group == "aligned":
        truth["ru_reference"] = core.eight_block_ru_reference(losses)
        truth["static_proposal_leakage"] = projection(Z, hit, model)
        if task.domain == "kf49":
            truth["signs"] = task.signs
            return truth, losses
        truth.update(policy_truth(costs))
        if near is not None:
            close = near.evaluate_policies(Z)
            truth["near_tie"] = policy_truth(close)
    return truth, losses


def partial_overlap_sweep(task, model, B, replays):
    """Rotate the aligned activation subspace into a common orthogonal complement."""
    U, modes, b = (model[key + "_m1"] for key in ("U", "modes", "weights"))
    normals = task.V_true if task.domain == "kf49" else task.omc_halfspaces()[0]
    V = np.linalg.qr(normals.T)[0]
    complement = np.linalg.qr(np.column_stack((V, U)), mode="complete")[0][:, -V.shape[1]:]
    n0 = N0_SCHEDULE[B]
    rng = np.random.default_rng(stream(task.domain, 11, B))
    if len(b):
        arms = gates_and_estimators._probe_arms(b, n0, rng)
        centers = np.vstack((modes, -modes))[arms]
    else:
        centers = np.empty((n0, 0))
    old, new = (gates_and_estimators._focused_centers(centers, m) for m in
                (1.20, core.V22_PILOT_RADIUS_MULT))
    noise = rng.standard_normal((n0 * replays, task.d))
    noise += (0.35 - 1) * (noise @ U) @ U.T
    results = []
    for theta in range(0, 91, 15):
        angle = np.deg2rad(theta)
        target = np.cos(angle) * V + np.sin(angle) * complement
        projected = noise @ target

        def activation(mu):
            shift = np.tile(mu @ (U.T @ target), (replays, 1))
            hits = task.evaluate((projected + shift) @ V.T) > task.gamma
            return (hits.reshape(replays, n0).sum(axis=1) >= H_SCHEDULE[B]) & bool(len(b))

        a, b_new = activation(old), activation(new)
        delta = b_new.astype(float) - a
        results.append(dict(theta_deg=theta, activation_120=a.mean(), activation_145=b_new.mean(),
                            abs_activation_shift=abs(delta.mean()), paired_se=delta.std(ddof=1)/np.sqrt(replays),
                            tv_bound=core.gaussian_tv_overlap_bound(target, U, old, new)))
    return dict(task_id=task.task_id, replays=replays, aligned_angle_deg=0, sweep=results)


def task_groups(args, cfg, domain, suite, assigned=None):
    yield "aligned", suite.target_tasks
    yield "exact_null", suite.exact_null_tasks
    yield "shift", suite.shift_tasks
    if domain == "kf49" and (assigned is None or "rs" in assigned):
        yield "rs", kf49_rs_panel(args, cfg)


def group_id(group):
    return ("aligned", "exact_null", "shift", "rs").index(group)


def near_tasks(args, cfg, domain):
    if domain == "kf49":
        return kf49_rs_panel(args, cfg, near_tie=True)[:cfg["n_near"]]
    return make_suite(args, cfg, domain, near_tie=True, n_targets=cfg["n_near"]).target_tasks


def rs_group(domain):
    return "rs" if domain == "kf49" else "aligned"


def prepare_domain(args, cfg, domain, path):
    start = time.perf_counter()
    suite = make_suite(args, cfg, domain, archive=True)
    meta, model = fit_archive(suite, cfg, domain)
    meta["archive_wall_sec"] = time.perf_counter() - start
    U = model["U_m1"]
    if U.shape[1]:
        suite = make_suite(args, cfg, domain, archive=True, basis=U)
    near = near_tasks(args, cfg, domain)
    if domain in ("kf49", "supply80"):
        meta["partial_overlap"] = {str(B): partial_overlap_sweep(
            suite.target_tasks[0], model, B, cfg["overlap_replays"]) for B in cfg["budgets"]}
    meta["truths"] = {}
    # Only proposal parameters and the shared bootstrap references cross stages.
    # Raw Gaussian draws and policy costs are local to a single oracle evaluation.
    references = {}
    for group, tasks in task_groups(args, cfg, domain, suite):
        if group == "rs":
            meta["rs_sign_counts"] = kf49_balance(tasks)
            if {t.task_id for t in tasks} & {t.task_id for t in suite.target_tasks}:
                raise ValueError("Scalar tasks reused in KF49 decision panel")
        truths = meta["truths"][group] = []
        for i, task in enumerate(tasks):
            rng = np.random.default_rng(stream(domain, 4, group_id(group), i))
            Z = rng.standard_normal((cfg["n_oracle"][domain], task.d))
            close = near[i] if group == rs_group(domain) and i < len(near) else None
            truth, losses = oracle(task, Z, model, group, close)
            truths.append(truth)
            if group in ("aligned", "shift") and truth["truth_source"] == "oracle_mc":
                if task.gamma != 0:
                    raise ValueError("The bank bootstrap requires gamma zero")
                draws = cfg[group + "_bootstrap_draws"]
                seed = [BOOTSTRAP_SEED, 0, DOMAINS.index(domain), group_id(group), i]
                references[f"{group}_{i}_bootstrap"] = bootstrap_oracle(
                    losses, draws, np.random.default_rng(seed))
    with atomic_file(path) as handle:
        np.savez(handle, **model, **references)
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
        if domain == "kf49":
            spec["use_fixture"] = cfg["use_kf49_fixture"]
        with locked(folder / f".{domain}.lock"):
            if not (info.exists() and data.exists()):
                if args.stage not in ("prepare", "all"):
                    raise FileNotFoundError(f"Run --stage prepare first for {domain}")
                meta = prepare_domain(args, cfg, domain, data)
                write_json(info, dict(spec=spec, npz_sha256=file_sha256(data), **meta))
            meta = read_json(info)
            if meta["spec"] != spec:
                raise ValueError(f"Incompatible {info}. Use a separate output directory.")
        # Workers can verify their compact banks concurrently.
        if meta.get("npz_sha256") != file_sha256(data):
            raise ValueError(f"Prepared NPZ SHA-256 mismatch for {domain}")
        prepared[domain] = meta
    return prepared


def load_model(folder, domain):
    with np.load(folder / "prepared" / f"{domain}_prepared.npz", allow_pickle=False) as bank:
        return {key: bank[key] for key in bank.files
                if key.startswith(("U_", "modes_", "weights_")) or key in ("tail_m1", "q75_m1")}


def gate_options(name, B):
    return dict(sign_rule=RULES[name], n0=N0_SCHEDULE[B], h_min=H_SCHEDULE[B],
                alpha=0.10, alpha_rule="fixed", comp_scale=1.15)


def arm_matrix(domain, model, B):
    """Bind the same activation schedule to every focused arm at this budget."""
    def fit(name):
        return tuple(model[prefix + name] for prefix in ("U_", "modes_", "weights_"))

    def gated(name, op="m1"):
        options = dict(pilot="focused", pilot_width=0.35, clip_cv=True, **gate_options(name, B),
                       radius_mult=1.20 if name == LEGACY else core.V22_PILOT_RADIUS_MULT)
        if name == P1:
            options["pilot_radii"] = model["q75_m1"]
        return gates_and_estimators.run_as_dis_estimator, fit(op), options

    m1 = fit("m1")
    projected = (m1[0], model["tail_m1"])
    focused = dict(pilot="focused", h_min=H_SCHEDULE[B], n0=N0_SCHEDULE[B], pilot_width=0.35,
                   clip_cv=True, alpha=0.10, radius_mult=1.20)
    defensive = dict(alpha=0.10, clip_cv=True)
    arms = {
        MC: (baselines.crude_mc, (), {}),
        OMC: (baselines.omc_structural_trigger_is, (),
              dict(defensive_alpha=0.0 if domain == "ieee118" else 0.10)),
        CE: (baselines.archive_projected_ce_is, projected, focused),
        CE_MATCHED: (baselines.archive_projected_ce_is, projected,
                     dict(focused, radius_mult=core.V22_PILOT_RADIUS_MULT)),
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
        **{name: gated(name, "m1b" if name == M1B else "m1") for name in RULES},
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
    signed_hits = np.r_[extra["hp"], extra["hm"]] if arm == PRIMARY else None
    row.setdefault("signed_hits", []).append(signed_hits)
    return counter.last_Z, W, ledger, result


def design(cfg, group, domain):
    if group == "exact_null":
        return cfg["budgets"], SAFETY_ARMS, cfg["null_replays"]
    if group == "shift":
        return cfg["budgets"], SAFETY_ARMS, cfg["shift_replays"][domain]
    if group == "rs":
        return [RS_BUDGET], rs_arms(domain), cfg["rs_replays"]
    return cfg["budgets"], rs_arms(domain), cfg["dev_replays"]


def pilot_invariance(task, B, params, seed, new=None):
    """Compare the entire hit vector, frozen proposal and fresh stage-two outputs."""
    def run(radius):
        return core.run_as_dis_estimator(task, B, np.random.default_rng(seed), *params,
                                         pilot="focused", pilot_width=0.35, radius_mult=radius,
                                         clip_cv=True, **gate_options(PRIMARY, B))

    old = run(1.20)
    if new is None:
        new = run(core.V22_PILOT_RADIUS_MULT)
    checks = dict(
        hit_vector=np.array_equal(old.extra["pilot_hits"], new.extra["pilot_hits"]),
        proposal=(old.extra["alpha_eff"] == new.extra["alpha_eff"] and
                  np.array_equal(old.extra["proposal_weights"], new.extra["proposal_weights"])),
        stage2=all(getattr(old, key) == getattr(new, key)
                   for key in (*METRICS, "cvar_upper", "ess", "abstained")),
    )
    return dict(checks, passed=all(checks.values()), activated=not new.abstained, H=new.extra["H"])


def targeted_activation(task, B, params):
    """Rejection sample a real activating pilot on a disjoint validation stream."""
    U, modes, weights = params
    if not len(weights):
        return dict(passed=False, activated=False, attempts=0)
    centers = np.vstack((modes, -modes))
    n0 = N0_SCHEDULE[B]
    for attempt in range(100000):
        seed = stream(task.domain, 10, B, attempt)
        rng = np.random.default_rng(seed)
        arms = gates_and_estimators._probe_arms(weights, n0, rng)
        pilot = gates_and_estimators._draw_pilot(
            U, centers[arms], n0, rng, "focused", 1.15, core.V22_PILOT_RADIUS_MULT, 0.35)
        if np.count_nonzero(task.evaluate(pilot) > task.gamma) >= H_SCHEDULE[B]:
            return dict(pilot_invariance(task, B, params, seed), attempts=attempt + 1)
    return dict(passed=False, activated=False, attempts=100000)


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
            params = arms[B][PRIMARY][1]
            primary = rows[PRIMARY]
            primary["stratified_verification"] = core.run_stratified_null_verification(
                task, B, np.random.default_rng(stream(domain, 7, index, B)), *params,
                k_values=K_VALUES, replays_per_k=cfg["stratified_replays_per_k"],
                **gate_options(PRIMARY, B))
            primary["pilot_invariance"] = []
            if task.p_null == 0.020:
                primary["targeted_activation"] = targeted_activation(task, B, params)
        for r in range(replay_start, replay_stop):
            seed = stream(domain, 5, group_id(group), index, B, r)
            for arm in names:
                Z, W, ledger, result = replay(task, arm, arms[B][arm], B, seed, rows[arm])
                if group == "exact_null" and arm == PRIMARY:
                    primary["pilot_invariance"].append(pilot_invariance(task, B, params, seed, result))
                if group == rs_group(domain) and B == RS_BUDGET:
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
            split = group == "shift" or (domain == "ieee118" and group == "aligned")
            size = cfg["ieee_replay_block_size"] if split else nr
            if group == "rs":
                # Two halves per KF49 decision task give 96 equally sized jobs.
                size = (nr + 1) // 2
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
        near = (near_tasks(args, cfg, domain)
                if any((rs_group(domain), i) in subset for i in range(cfg["n_near"])) else [])
        for group, tasks in task_groups(args, cfg, domain, suite, assigned):
            for i, task in enumerate(tasks):
                if (group, i) in subset:
                    truth = prepared[domain]["truths"][group][i]
                    close = near[i] if group == rs_group(domain) and i < len(near) else None
                    for start, stop in subset[group, i]:
                        items.append(run_task(cfg, task, group, i, truth, close, arms, start, stop))
    return items


def ratio(numerator, denominator):
    """Leave zero-denominator ratios undefined without deleting a task."""
    if denominator <= 0 or not np.isfinite([numerator, denominator]).all():
        return None
    value = float(numerator / denominator)
    return value if np.isfinite(value) else None


def budget_ledger(rows, B):
    ledger = {key: rows[0][key] for key in ("n_calls_used", "n0", "n2")}
    if (ledger["n_calls_used"] != B or ledger["n0"] + ledger["n2"] != B
            or ledger["n0"] < 0 or ledger["n2"] < 2
            or any(row[k] != v for row in rows for k, v in ledger.items())):
        raise ValueError(f"Inconsistent call ledger for B={B}")
    return ledger


def ru_diagnostics(lower, upper, references):
    """Average task means, counting a shared independent oracle only once per task."""
    L, U = np.asarray(lower, float), np.asarray(upper, float)
    if (L.ndim != 2 or L.shape != U.shape or L.shape[1] < 2 or len(L) != len(references)
            or not len(L) or any(r["n_blocks"] != 8 for r in references)):
        raise ValueError("Expected paired replay arrays and eight-block references")
    violations = sum(not core.check_replay_ru_inequality(l, u) for l, u in zip(L.flat, U.flat))
    diagnostics = dict(violations=violations, n_replays=L.size,
                       block_gap=np.mean([r["block_upper_mean"] - r["block_lower_mean"]
                                          for r in references]))
    for label, X, side in (("L", L, "upper"), ("U", U, "lower")):
        replay_variance = X.var(axis=1, ddof=1) / X.shape[1]
        for full in (False, True):
            key = label + ("_full" if full else "")
            if full:
                reference = np.mean([r["full_cvar"] for r in references])
                variance = np.square([r["full_se"] for r in references])
            else:
                reference = np.mean([r[f"block_{side}_mean"] for r in references])
                variance = np.array([r[f"block_{side}_var"] / 8 for r in references])
            se = np.sqrt(np.sum(replay_variance + variance)) / len(X)
            z = ratio(X.mean() - reference, se)
            if se == 0:
                pair = (X.mean(), reference) if label == "L" else (reference, X.mean())
                passed = core.check_replay_ru_inequality(*pair)
            else:
                passed = z is not None and (z <= 2 if label == "L" else z >= -2)
            diagnostics.update({"se_" + key: se, "z_" + key: z, "passed_" + key: passed})
    diagnostics["passed"] = not violations and diagnostics["passed_L"] and diagnostics["passed_U"]
    return diagnostics


def harmonic_lower_bounds(rows, truths, oracle_draws, seed):
    """Joint task/replay bootstrap, stratified by domain, conditional on each archive."""
    rng = np.random.default_rng(seed)
    nt, draws = oracle_draws.shape
    nr = len(rows[0][MC]["cvar_99"])
    domains = np.array([t["domain"] for t in truths])
    tasks = np.empty((draws, nt), dtype=int)
    for domain in dict.fromkeys(domains):
        idx = np.flatnonzero(domains == domain)
        tasks[:, idx] = rng.choice(idx, size=(draws, len(idx)))
    replicas = rng.integers(nr, size=(draws, nt, nr))
    bank = oracle_draws[tasks, np.arange(draws)[:, None]]
    point = np.array([t["cvar_99_true"] for t in truths])
    errors = {}
    for name in (PRIMARY, *BOOTSTRAP_REFS):
        y = np.array([row[name]["cvar_99"] for row in rows])
        errors[name] = np.square(y[tasks[:, :, None], replicas] - bank[:, :, None]).mean(axis=2)
        if np.any(np.mean((y - point[:, None])**2, axis=1) <= 0):
            errors[name] = None

    def lower(ref):
        a, b = errors[PRIMARY], errors[ref]
        if a is None or b is None or np.any(b <= 0):
            return None
        denominator = (a / b).mean(axis=1)
        if not np.isfinite(denominator).all() or np.any(denominator <= 0):
            return None
        return float(np.quantile(1 / denominator, .05, method="lower"))

    return {ref: lower(ref) for ref in BOOTSTRAP_REFS}


def empirical_shift_conjunction(u95_G, u975_G_minus_1, u975_G_minus_S, u975_G_minus_Y):
    bounds = (u95_G, u975_G_minus_1, u975_G_minus_S, u975_G_minus_Y)
    if any(x is None or not np.isfinite(x) for x in bounds):
        return False
    return bool(u95_G <= 1.25 and (u975_G_minus_1 < 0 or
                (u975_G_minus_S < 0 and u975_G_minus_Y < 0)))


def shift_statistics(rows, truths, oracle_draws, B, seed):
    """Resample fixed tasks' entire replay vectors across methods and metrics.

    Counts represent draws of replay indices with replacement. The same
    count matrix and resampled oracle apply to G, S, Y and the MC denominator.
    """
    rng = np.random.default_rng(seed)
    nt, draws, _ = oracle_draws.shape
    names = (PRIMARY, STATIC, SYMMETRIC, MC)
    ratios = np.zeros((draws, 3, 3))
    point = np.empty((nt, 3, 3))
    valid = np.ones(3, dtype=bool)
    for i, (row, truth) in enumerate(zip(rows, truths, strict=True)):
        y = np.array([[row[a][m] for m in METRICS] for a in names]).transpose(2, 0, 1)
        nr = len(y)
        target = np.array([truth["p_true"], truth["p_true"], truth["cvar_99_true"]])
        errors = y - target
        mse = (errors**2).mean(axis=0)
        valid &= mse[-1] > 0
        point[i] = np.divide(mse[:3], mse[-1], out=np.zeros((3, 3)), where=mse[-1] > 0)
        for start in range(0, draws, 1024):
            block = ratios[start:start + 1024]
            size = len(block)
            # One multinomial count per replay, shared across all columns.
            index = rng.integers(nr, size=(size, nr)) + np.arange(size)[:, None] * nr
            counts = np.bincount(index.ravel(), minlength=size * nr).reshape(size, nr)
            delta = oracle_draws[i, start:start + size][:, [0, 0, 1]] - target
            # Center first to avoid subtracting large uncentered second moments.
            mean = (counts @ errors.reshape(nr, -1) / nr).reshape(size, 4, 3)
            second = (counts @ (errors**2).reshape(nr, -1) / nr).reshape(size, 4, 3)
            sampled = second + delta[:, None, :] * (delta[:, None, :] - 2 * mean)
            denom = sampled[:, -1:, :]
            valid &= np.all(denom[:, 0] > 0, axis=0)
            block += np.divide(sampled[:, :3], denom, where=denom > 0,
                               out=np.zeros_like(block)) / nt
    result = {}
    for j, metric in enumerate(METRICS):
        G, S, Y = ratios[:, :, j].T
        worst = np.argmax(point[:, 0, j])
        ok = valid[j] and np.isfinite(ratios[:, :, j]).all() and np.isfinite(point[:, :, j]).all()

        def upper(x, level=.975):
            return float(np.quantile(x, level, method="higher")) if ok else None

        bounds = dict(u95_G=upper(G, .95), u975_G_minus_1=upper(G - 1),
                      u975_G_minus_S=upper(G - S), u975_G_minus_Y=upper(G - Y))
        means = point[:, :, j].mean(axis=0) if ok else [None] * 3
        result[metric] = dict(
            x_G=means[0], x_S=means[1], x_Y=means[2], **bounds,
            worst_task=truths[worst]["task_id"] if ok else None,
            worst_task_x_G=point[worst, 0, j] if ok else None,
            abstention_rate=np.mean([r[PRIMARY]["abstained"] for r in rows]),
            pilot_fraction=N0_SCHEDULE[B] / B, bootstrap_draws=draws, n_tasks=nt,
            replays_per_task=nr, passed=empirical_shift_conjunction(**bounds))
    return result


def contributions(values, abstained):
    """Unconditional contributions add to the total, including empty strata."""
    x, mask = np.asarray(values), np.asarray(abstained, bool)
    return {key: dict(n=int(part.sum()), contribution=x[part].sum() / len(x),
                      conditional_mean=x[part].mean() if part.any() else None)
            for key, part in (("activated", ~mask), ("abstained", mask))}


def scalar_decomposition(row, truth):
    primary = row[PRIMARY]
    result = dict(task_id=truth["task_id"], signed_ray_hits=np.sum(primary["signed_hits"], axis=0),
                  mean_sign_margin=np.mean(primary["max_sign_margin"]),
                  abstention_rate=np.mean(primary["abstained"]))
    for metric in METRICS:
        target = truth["cvar_99_true" if metric == "cvar_99" else "p_true"]
        result[metric] = contributions((np.array(primary[metric]) - target)**2, primary["abstained"])
    return result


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


def summarize(rows, truths, B, *, oracle_draws=None, seed=None, null=False):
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
            if nt == 1 and arm == PRIMARY:
                summary["stratified_verification"] = records[0]["stratified_verification"]
                checks = records[0]["pilot_invariance"]
                summary["pilot_invariance"] = dict(n=len(checks), passed=all(c["passed"] for c in checks),
                                                    targeted=records[0].get("targeted_activation"))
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
        for i, stats in enumerate(efficiencies(names, squared.mean(axis=2))):
            arm = names[i]
            stats.update(mean=estimates[i].mean(), true_mean=true.mean(), bias=bias[i],
                         bias_se=bias_se[i], bias_zscore=ratio(bias[i], bias_se[i]))
            stats["within_task_variance"] = estimates[i].var(axis=1, ddof=1).mean()
            if metric == "p_cv":
                results[arm]["crossfit_variance_gain"] = ratio(
                    results[arm]["p_raw"]["within_task_variance"], stats["within_task_variance"]
                )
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
    risk = results[PRIMARY]["cvar_99"]
    if "ru_reference" in truths[0]:
        risk["ru_diagnostics"] = ru_diagnostics(
            [r[PRIMARY]["cvar_99"] for r in rows], [r[PRIMARY]["cvar_upper"] for r in rows],
            [x["ru_reference"] for x in truths])
    if oracle_draws is not None:
        risk["harmonic_vrf_lcl95"] = harmonic_lower_bounds(rows, truths, oracle_draws, seed)
    return results


def check_policy_ledger(row):
    if (any(row.get(k) != v for k, v in policy_ledger(row).items())
            or not row.get("rs_wall_sec", -1) >= 0):
        raise ValueError("Inconsistent policy budget or timing")


def paired_relative_tost(differences, mc_regret):
    """One paired contrast per task, retaining covariance with the random MC margin."""
    D, M = np.asarray(differences, float), np.asarray(mc_regret, float)
    n = len(D)
    if (D.shape != (n,) or M.shape != D.shape or n < 2 or np.any(M < 0)
            or not np.isfinite([D, M]).all()):
        raise ValueError("Expected paired finite task means and nonnegative MC regrets")

    def upper(x):
        return float(x.mean() + t.ppf(.95, n - 1) * x.std(ddof=1) / np.sqrt(n))

    u1, u2 = upper(D - .15 * M), upper(-D - .15 * M)
    return dict(n_tasks=n, df=n - 1, margin_fraction=.15, mean_D=D.mean(), mean_M=M.mean(),
                u95_X1=u1, u95_X2=u2, equivalent=u1 < 0 and u2 < 0)


def policy_bank_sensitivity(rows, truth, refs):
    """Re-rank all policies after deleting each common oracle block.

    Report the paired regret contrast jackknife SE separately from the
    registered task-level intervals and relative TOST.
    """
    costs = np.array(truth["policy_cvar_delete_block"])
    regret = costs - costs.min(axis=1, keepdims=True)

    def means(arm):
        return regret[:, rows[arm]["selected"]].mean(axis=1)

    result = {}
    for ref in refs:
        contrast = means(PRIMARY) - means(ref)
        result[ref] = np.sqrt((len(costs) - 1) * contrast.var())
    return result


def summarize_rs(items, regime, truths):
    """Pointwise Student intervals use task means of paired replay differences."""
    domain = items[0]["domain"]
    names = rs_arms(domain)
    references = [name for name in names if name in BASELINES]
    selected = [(item, truth) for item, truth in zip(items, truths, strict=True) if regime in item["rs"]]
    records = [item["rs"][regime] for item, _ in selected]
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
            if domain == "kf49" and regime == "aligned" and ref == OMC and key == "regret":
                stats["tost"] = paired_relative_tost(paired, outcomes[MC]["regret"].mean(axis=1))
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
    tasks = results[PRIMARY]["per_task"] = []
    for item, truth in selected:
        rows = item["rs"][regime]
        abstained = item["budgets"][str(RS_BUDGET)][PRIMARY]["abstained"]
        bank = truth if regime == "aligned" else truth["near_tie"]
        refs = (MC, OMC, PAIR_OMC) if domain == "kf49" else (MC, OMC)
        tasks.append(dict(task_id=truth["task_id"], signs=truth.get("signs"),
                          regret=contributions(rows[PRIMARY]["regret"], abstained),
                          paired_bank_jackknife_se=policy_bank_sensitivity(rows, bank, refs)))
    return results


FEATURES = ("k_wishart_over_d", "top_eigenvalue_gap", "pilot_hit_rate", "max_sign_margin")


def fit_predictor(X, y):
    means, stds = X.mean(axis=0), X.std(axis=0)
    stds = np.where(stds > 1e-12, stds, 1.)
    design = np.column_stack((np.ones(len(y)), (X - means) / stds))

    def objective(coef):
        z = design @ coef
        penalty = np.r_[0.0, coef[1:]]
        value = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * penalty @ penalty
        return value, design.T @ (expit(z) - y) + penalty

    if np.ptp(y) == 0:
        # Finite intercept for a single-class training fold.
        coef = np.r_[np.log((y.sum() + .5) / (len(y) - y.sum() + .5)), np.zeros(X.shape[1])]
    else:
        fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(f"Transfer predictor did not converge: {fit.message}")
        coef = fit.x
    return dict(means=means, stds=stds, intercept=coef[0], coef=coef[1:], threshold=.5)


def classification_metrics(y, scores):
    positive = scores >= .5
    n = y.sum()
    return dict(auc=ratio(rankdata(scores)[y == 1].sum() - n * (n + 1) / 2, n * (len(y) - n)),
                accuracy=np.mean(positive == y),
                positive_vrf_precision=ratio(y[positive].sum(), positive.sum()),
                n=len(y), n_positive=n, n_predicted_positive=positive.sum())


def predictor_comparison(observations):
    data = [r for r in observations if r["beats_mc_cvar"] is not None]
    if not data:
        return dict(n=0), None
    X = np.array([[r["features"][name] for name in FEATURES] for r in data])
    y = np.array([r["beats_mc_cvar"] for r in data], dtype=int)
    clusters = np.array([r["fold"] for r in data])
    scores = np.empty(len(y))
    for cluster in np.unique(clusters):
        test = clusters == cluster
        if test.all():
            scores[test] = .5
            continue
        model = fit_predictor(X[~test], y[~test])
        Z = (X[test] - model["means"]) / model["stds"]
        scores[test] = expit(model["intercept"] + Z @ model["coef"])
    simple = np.array([r["H"] >= H_SCHEDULE[r["budget"]] for r in data], float)
    return dict(ridge=classification_metrics(y, scores),
                hit_threshold=classification_metrics(y, simple), held_out_scores=scores), fit_predictor(X, y)


def transfer_predictor(prepared, items, cfg, source_code_sha):
    """Pool budgets, holding out all observations for a given operating day together."""
    observations = []
    for domain, meta in prepared.items():
        spectrum = meta["operators"]["m1"]["eigenvalues"]
        for group in ("aligned", "shift", "exact_null"):
            for index, truth in enumerate(meta["truths"][group]):
                cluster = group
                if group == "shift" and domain in ("ieee118", "supply80") and index < cfg["n_targets"]:
                    cluster = "aligned"
                for B in cfg["budgets"]:
                    arms = items[domain, group, index]["budgets"][str(B)]
                    pilot = arms[PRIMARY]
                    features = dict(k_wishart_over_d=meta["k_wishart"] / meta["d"],
                                    top_eigenvalue_gap=spectrum[0] - spectrum[1],
                                    pilot_hit_rate=pilot["pilot_hit_rate"][0],
                                    max_sign_margin=pilot["max_sign_margin"][0])
                    target = truth["cvar_99_true"]
                    # Replay zero contributes to neither arm's label errors.
                    mse = [np.mean((np.array(arms[a]["cvar_99"][1:]) - target)**2) for a in (MC, PRIMARY)]
                    vrf = ratio(*mse)
                    observations.append(dict(
                        task_id=truth["task_id"], domain=domain, group=group, budget=B,
                        fold=f"{domain}/{cluster}/{index}", features=features,
                        H=round(features["pilot_hit_rate"] * N0_SCHEDULE[B]), feature_replay_index=0,
                        label_replay_range=[1, len(pilot["cvar_99"])], vrf_cvar=vrf,
                        beats_mc_cvar=None if vrf is None else vrf > 1))
    scores, model = predictor_comparison(observations)
    sensitivity, _ = predictor_comparison([r for r in observations if r["group"] != "exact_null"])
    if model is None:
        raise ValueError("No finite training labels")
    frozen = dict(model, primary=PRIMARY, feature_names=FEATURES, source_code_sha=source_code_sha,
                  protocol="2.2", smoke=cfg["smoke"], budgets=cfg["budgets"])
    return dict(primary=PRIMARY, method="Leave one task cluster out across budgets",
                predictions=observations, all_tasks=scores, excluding_exact_null=sensitivity,
                n_undefined=sum(r["beats_mc_cvar"] is None for r in observations)), frozen


def gate_result(checks):
    return dict(passed=bool(checks) and all(checks.values()), checks=checks)


def passes_z(value):
    return value is not None and abs(value) <= 2.58


def harmonic(stats, metric, reference):
    return stats[metric]["equal_task_harmonic_vrf_vs_" + reference]


def estimation_gates(summary):
    """G1 covers all budgets. G2 and G3 use paired, equally weighted tasks at 256."""
    arm = PRIMARY
    aligned = summary["aligned_results"]
    g1, g2, g3 = {}, {}, {}
    interaction = {}
    for domain, budgets in aligned.items():
        for budget, arms in budgets.items():
            cell = arms[arm]
            for metric in ("p_raw", "p_cv"):
                g1[f"{domain}/{budget}/{metric}"] = passes_z(cell[metric]["bias_zscore"])
            risk = cell["cvar_99"]
            ru = risk["ru_diagnostics"]
            g1[f"{domain}/{budget}/ru_replays"] = (
                ru["violations"] == 0 and ru["n_replays"] == 12 * 80)
            for side in ("L", "U"):
                z, se = ru["z_" + side], ru["se_" + side]
                direction = (z is not None and np.isfinite(z)
                             and (z <= 2.0 if side == "L" else z >= -2.0))
                g1[f"{domain}/{budget}/z_{side}"] = bool(
                    ru["passed_" + side] and (se == 0 or (0 < se < np.inf and direction)))
            g1[f"{domain}/{budget}/target_zero_mass"] = (
                risk["target_frac_zero_is_full_support"] and passes_z(risk["target_frac_zero_bias_zscore"])
            )

        cell = budgets["256"][arm]
        for ref in (MC, CE):
            bound = cell["cvar_99"]["harmonic_vrf_lcl95"][ref]
            g2[f"{domain}/lcl95_vs_{ref}"] = bound is not None and 1.0 < bound < np.inf
        if domain in ("ieee118", "kf49"):
            for metric in METRICS:
                value = harmonic(cell, metric, AXIS)
                g3[f"{domain}/{metric}/vs_axis"] = value is not None and 2.0 <= value < np.inf
            interaction[domain] = {}
            for metric in ("p_cv", "cvar_99"):
                value = harmonic(cell, metric, OMC)
                interaction[domain][metric] = dict(
                    harmonic_vrf_vs_omc=value,
                    direction=None if value is None else int(np.sign(value - 1.0)),
                )
                if domain == "ieee118":
                    g2[f"{domain}/{metric}/vs_omc"] = value is not None and 2.0 < value < np.inf
                else:
                    pair = harmonic(cell, metric, PAIR_OMC)
                    interaction[domain][metric].update(harmonic_vrf_vs_pair_omc=pair,
                        pair_direction=None if pair is None else int(np.sign(pair - 1)))
                    g2[f"{domain}/{metric}/omc_direction_reported"] = all(
                        v is not None and 0 < v < np.inf for v in (pair, value))

    combined = summary["all_domains"]
    bound = combined["256"][arm]["cvar_99"]["harmonic_vrf_lcl95"][SYMMETRIC]
    g2["cross_domain/lcl95_vs_sym0"] = bound is not None and 1.0 < bound < np.inf
    g2["complete_arms"] = all(set(rows) == set(rs_arms(d))
                              for d, budgets in aligned.items() for rows in budgets.values())
    g2["all_common_arms"] = all(
        set.intersection(*(set(rows[B]) for rows in aligned.values())) == set(arms)
        for B, arms in combined.items()
    )
    g1["all_nine_domain_budget_cells"] = set(aligned) == set(DOMAINS) and all(
        set(budgets) == {"128", "256", "512"} for budgets in aligned.values()
    )
    g2["all_36_targets"] = len(aligned) == 3 and all(
        cell[arm]["n_tasks"] == 12 and cell[arm]["replays_per_task"] == 80
        for budgets in aligned.values() for cell in budgets.values()
    )
    g3["both_non_axis_domains"] = {"ieee118", "kf49"} <= set(aligned)
    return dict(G1=gate_result(g1), G2=dict(gate_result(g2), omc_interaction=interaction),
                G3=gate_result(g3))


def decision_gate(summary):
    checks, near_tie, kf49 = {}, {}, {}
    for domain, regimes in summary["rs_results"].items():
        aligned = regimes["aligned"]
        row = aligned[PRIMARY]
        checks[domain + "/matrix"] = (set(aligned) == set(rs_arms(domain))
                                      and row["n_tasks"] == RS_TASKS[domain]
                                      and row["replays_per_task"] == 80)
        comparisons = row["paired_vs_baselines"]
        if domain == "kf49":
            balance = summary["prepared_archives"][domain]["rs_sign_counts"]
            checks["kf49/balance"] = len(balance) == 8 and set(balance.values()) == {6}
            tost = comparisons[OMC]["tost"]
            checks["kf49/relative_tost"] = (tost["df"] == 47 and all(
                -np.inf < tost[key] < 0 for key in ("u95_X1", "u95_X2")))
            kf49 = {arm: dict(mean_regret=aligned[arm]["mean_cvar_regret"],
                               primary_vs_arm=comparisons[arm])
                    for arm in (MC, OMC, PAIR_OMC)}
        else:
            for ref in (MC, OMC):
                ci = comparisons[ref]["regret_diff_ci95"]
                checks[domain + "/regret_vs_" + ref] = ci is not None and -np.inf < ci[1] < 0
        near = regimes["near_tie"][PRIMARY]
        near_tie[domain] = {k: near[k] for k in ("n_tasks", "mean_cvar_regret", "mean_tie_aware_regret",
                                                "pcs_exact", "pcs_tol")}
    checks["all_domains"] = set(summary["rs_results"]) == set(DOMAINS)
    return dict(gate_result(checks), kf49_comparisons=kf49, near_tie_diagnostic=near_tie)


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
                or any(not 0 < cell.get(metric + "_upper", 0) < 1.25 for metric in METRICS)):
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
    expected.pop("comp_scale")
    if any(report.get(key) != value for key, value in expected.items()):
        return False
    active = [k for k in K_VALUES if k >= H_SCHEDULE[B]] if rank else []
    strata = report.get("strata", [])
    if [row["k"] for row in strata] != active:
        return False
    for row in strata:
        if row.get("alpha_eff") != 0.10:
            return False
    ratios = report.get("ratios", {})
    return bool(report.get("all_below_1_25") and report.get("within_analytical_bounds")
                and 0 <= report.get("orthogonality_frob", -1) < 1e-10
                and all(0 <= ratios.get(m, -1) < 1.25 and
                        ratios[m] <= report["analytical_upper"][m] + 1e-12 for m in METRICS))


def safety_gate(summary):
    cfg = summary["config"]
    controls, shifts, targeted = {}, {}, {}
    expected = {(d, str(B), p) for d in DOMAINS for B in H_SCHEDULE for p in (.005, .010, .020)}
    for domain, budgets in summary["exact_null_safety"].items():
        meta = summary["prepared_archives"][domain]
        for B, rows in budgets.items():
            for truth in meta["truths"]["exact_null"]:
                expected.discard((domain, B, truth["p_true"]))
                tid = truth["task_id"]
                cell = rows[PRIMARY]["per_task"][tid]
                verification = cell["stratified_verification"]
                inv = cell["pilot_invariance"]
                if truth["p_true"] == .02:
                    trial = inv["targeted"]
                    targeted[f"{domain}/{B}"] = bool(trial and trial["activated"] and trial["passed"])
                controls[f"{domain}/{B}/{tid}"] = dict(
                    orthogonal=0 <= truth["archive_overlap"] < 1e-10,
                    abstention=cell["n_total"] == 200 and .95 <= cell["clopper_pearson_lcl"] <= 1,
                    pilot_invariance=inv["n"] == 200 and inv["passed"],
                    stratified=stratified_passes(verification, cfg, PRIMARY, int(B), truth, meta["k_wishart"]),
                )
            for metric in METRICS:
                cell = summary["shift_conjunction"][domain][B][metric]
                shifts[f"{domain}/{B}/{metric}"] = (
                    cell["replays_per_task"] == SHIFT_REPLAYS[domain]
                    and cell["n_tasks"] == {"ieee118": 12, "kf49": 3, "supply80": 15}[domain]
                    and cell["bootstrap_draws"] == 20000
                    and all(cell[k] is not None and 0 <= cell[k] < np.inf for k in ("x_G", "x_S", "x_Y"))
                    and empirical_shift_conjunction(cell["u95_G"], cell["u975_G_minus_1"],
                                                   cell["u975_G_minus_S"], cell["u975_G_minus_Y"]))
    checks = dict(all_27_certificates=certificate_passes(summary["exact_null_certificate"]),
                  all_27_controls=not expected and len(controls) == 27,
                  targeted_activation=len(targeted) == 9 and all(targeted.values()),
                  empirical_shift=len(shifts) == 27 and all(shifts.values()))
    for field in ("orthogonal", "abstention", "pilot_invariance", "stratified"):
        checks[field] = all(row[field] for row in controls.values())
    return dict(gate_result(checks), per_control=controls, targeted=targeted, empirical_shift=shifts)


def full_design(cfg):
    """Only worker partitioning may differ from the full registered configuration."""
    args = argparse.Namespace(smoke=False, domains=list(DOMAINS), use_kf49_fixture=False,
                              ieee_case_path=None, ieee_replay_block_size=10, num_shards=1)
    expected = configuration(args)
    return all(cfg.get(k) == v for k, v in expected.items()
               if k not in ("num_shards", "ieee_replay_block_size"))


def v2_2_promotion_scorecard(summary):
    """One prospective primary. No sensitivity result can replace a failed gate."""
    full = full_design(summary.get("config") or {})
    try:
        gates = dict(estimation_gates(summary), G4=decision_gate(summary), G5=safety_gate(summary))
    except (KeyError, TypeError, IndexError, ValueError, OverflowError) as exc:
        return dict(primary=PRIMARY, primary_arm=PRIMARY, all_passed=False, full_dev_design=full,
                    sealed_confirmation_locked=True, incomplete_evidence=str(exc))
    passed = full and all(result["passed"] for result in gates.values())
    return dict(primary=PRIMARY, primary_arm=PRIMARY, **gates, all_passed=passed, full_dev_design=full,
                selected_rule=PRIMARY if passed else None, sealed_confirmation_locked=True,
                automatic_challenger_promotion=False, diagnostic_regimes=["near_tie"])


def reduce_results(cfg, prepared, items, folder, source_code_sha):
    """Reduce only complete, protocol-matched replay panels."""
    summary = dict(config=cfg, prepared_archives=prepared, aligned_results={}, rs_results={},
                   exact_null_safety={}, empirical_shift={}, shift_conjunction={}, per_task={},
                   partial_overlap={}, all_domains={}, scalar_mse_decomposition={},
                   inference_scope="Conditional on each fitted archive. Aligned tasks resampled "
                                   "within domain. Shift tasks fixed. Whole paired replays and "
                                   "one shared empirical bank resample per task per draw. "
                                   "Analytical marginals where available. Bank intervals approximate.",
                   percentile_convention=dict(lower="lower", upper="higher"))
    all_targets, all_truths, all_banks = [], [], []
    sections = dict(aligned="aligned_results", exact_null="exact_null_safety", shift="empirical_shift")
    for domain, meta in prepared.items():
        summary["per_task"][domain] = {}
        summary["shift_conjunction"][domain] = {}
        summary["scalar_mse_decomposition"][domain] = {}
        if "partial_overlap" in meta:
            summary["partial_overlap"][domain] = meta["partial_overlap"]
        group = rs_group(domain)
        truths = meta["truths"][group]
        panel = [items[domain, group, i] for i in range(len(truths))]
        summary["rs_results"][domain] = {
            regime: summarize_rs(panel, regime, truths) for regime in ("aligned", "near_tie")
        }
        with np.load(folder / "prepared" / f"{domain}_prepared.npz", allow_pickle=False) as bank:
            aligned_bank = np.stack([bank[f"aligned_{i}_bootstrap"][:, 1]
                                     for i in range(len(meta["truths"]["aligned"]))])
            shift_bank = np.stack([
                bank[f"shift_{i}_bootstrap"] if truth["truth_source"] == "oracle_mc" else
                np.tile([truth["p_true"], truth["cvar_99_true"]], (cfg["shift_bootstrap_draws"], 1))
                for i, truth in enumerate(meta["truths"]["shift"])])
        all_banks.append(aligned_bank)
        for group, section in sections.items():
            truths = meta["truths"][group]
            work = [items[domain, group, i] for i in range(len(truths))]
            if group == "aligned":
                all_targets.extend(work)
                all_truths.extend(truths)
            results = summary[section][domain] = {}
            decomposed = summary["scalar_mse_decomposition"][domain][group] = {}
            for B in cfg["budgets"]:
                key = str(B)
                rows = [item["budgets"][key] for item in work]
                null = group == "exact_null"
                seed = [BOOTSTRAP_SEED, 1, DOMAINS.index(domain), group_id(group), B]
                stats = results[key] = summarize(
                    rows, truths, B, null=null, seed=seed,
                    oracle_draws=aligned_bank if group == "aligned" and B == 256 else None)
                decomposed[key] = [scalar_decomposition(row, truth)
                                   for row, truth in zip(rows, truths, strict=True)]
                if group == "aligned":
                    summary["per_task"][domain][key] = [
                        dict(task_id=x["task_id"], p_true=x["p_true"], cvar_99_true=x["cvar_99_true"],
                             arms=summarize([row], [x], B))
                        for row, x in zip(rows, truths, strict=True)]
                elif null:
                    cells = {x["task_id"]: summarize([row], [x], B, null=True)
                             for row, x in zip(rows, truths, strict=True)}
                    for name, result in stats.items():
                        result["per_task"] = {tid: cell[name] for tid, cell in cells.items()}
                else:
                    summary["shift_conjunction"][domain][key] = shift_statistics(
                        rows, truths, shift_bank, B, seed)
    for B in cfg["budgets"]:
        rows = [item["budgets"][str(B)] for item in all_targets]
        common = set.intersection(*(set(row) for row in rows))
        rows = [{arm: value for arm, value in row.items() if arm in common} for row in rows]
        summary["all_domains"][str(B)] = summarize(
            rows, all_truths, B, seed=[BOOTSTRAP_SEED, 2, B],
            oracle_draws=np.vstack(all_banks) if B == 256 else None)
    summary["transfer_predictor"], frozen = transfer_predictor(prepared, items, cfg, source_code_sha)
    summary["exact_null_certificate"] = core.certify_all_27_exact_nulls(H_SCHEDULE, alpha=0.10)
    summary["v2_2_promotion_scorecard"] = v2_2_promotion_scorecard(summary)
    return summary, frozen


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
            focused = (*RULES, AXIS, "axis_aligned_tuned_rank", CE, CE_MATCHED)
            if any(rows[arm]["n0"] != N0_SCHEDULE[B] for arm in focused if arm in rows):
                raise ValueError(f"Unexpected focused pilot schedule in {path}")
            if group == "exact_null" and (not rows[PRIMARY].get("stratified_verification")
                                          or len(rows[PRIMARY]["pilot_invariance"]) != nr):
                raise ValueError(f"Missing stratified verification in {path}")
        regimes = {"aligned"} if group == rs_group(domain) else set()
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
    sources = source_provenance(cfg["use_kf49_fixture"])
    # Verify selected external inputs even on reducers and workers that reuse
    # an existing shard and therefore never reconstruct a benchmark suite.
    for domain, digest in sources["input_sha256"].items():
        if domain in args.domains and file_sha256(development_input(args, domain)) != digest:
            raise PermissionError(f"Unexpected {domain} development input")
    prepared = prepared_files(args, cfg, sources)
    if args.stage == "prepare":
        return

    # Include the precise preparation in the partition identity. Incompatible
    # retries must never blend workers from different archives or protocols.
    identity = batch_identity(cfg, prepared, sources)
    work = list(work_plan(cfg, prepared))
    paths = [args.output_dir / "shards" / f"shard_{i:04d}.json" for i in range(args.num_shards)]
    output = args.output_dir / "phase2_v22_summary.json"
    predictor = args.output_dir / "frozen_transfer_predictor_v22.json"
    if args.stage in ("shard", "run", "all"):
        index = args.shard_index
        path = paths[index]
        expected = work[index::args.num_shards]
        with locked(path.with_suffix(".lock")):
            if path.exists():
                read_shard(path, identity, index, expected, prepared)
            elif output.exists():
                raise ValueError(f"Missing released shard {path}")
            else:
                items = run_items(args, cfg, prepared, expected)
                write_json(path, dict(identity, shard_index=index, items=items))

    with locked(args.output_dir / ".reduce.lock"):
        released = output.exists()
        if released != predictor.exists():
            raise ValueError("Incomplete frozen release. Expected both summary and predictor.")
        for path in paths:
            if not path.exists():
                if released:
                    raise ValueError(f"Missing released shard {path}")
                if args.stage == "reduce":
                    raise FileNotFoundError(f"Cannot reduce without {path}")
                return
        shard_sha256 = {path.name: file_sha256(path) for path in paths}
        if released:
            previous = read_json(output)
            if any(previous.get(k) != v for k, v in identity.items()):
                raise ValueError(f"Incompatible summary {output}. Use a separate output directory.")
            if previous.get("release_digests") != dict(
                    shard_sha256=shard_sha256, frozen_predictor_sha256=file_sha256(predictor)):
                raise ValueError("Released shard or frozen predictor SHA-256 mismatch")
            return
        blocks = []
        for index, path in enumerate(paths):
            blocks.extend(read_shard(path, identity, index, work[index::args.num_shards], prepared))
        summary, frozen = reduce_results(cfg, prepared, merge_replay_blocks(blocks, cfg),
                                         args.output_dir, sources["source_code_sha"])
        write_json(predictor, frozen)
        summary.update(identity, release_digests=dict(
            shard_sha256=shard_sha256, frozen_predictor_sha256=file_sha256(predictor)))
        write_json(output, summary)


if __name__ == "__main__":
    main()
