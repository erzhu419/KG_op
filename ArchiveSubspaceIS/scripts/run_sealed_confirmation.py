#!/usr/bin/env python3
"""Prepare, shard and reduce the two-domain confirmation experiment.

Omitting --stage runs all three steps locally. Use the same flags and output
directory across stages. Sealed execution requires a completed development
rehearsal (--dry-run-dev --rehearsal --frozen-predictor PATH), the pinned failed v2.2 study, its frozen
predictor, the verified Round 4 amendment and the preserved failed preparation receipt.
The protocol directory holds the single reservation for the live run. No stage
reopens the raw assets after preparation. Inference conditions on one fitted
archive per domain. A scientific failure is a result, never a retry signal.

Both domain suites use the registered suite seed within a run. The frozen
archive clustering and comparator axis fits retain their internal seed 0.
Replay, policy and bootstrap streams include the domain and absolute indices.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import inspect
import json
import os
import re
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.special import expit
from scipy.stats import beta, norm, rankdata, t

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]

import run_phase2_dev_study as dev
import archive_subspace_is as core
from archive_subspace_is import baselines, gates_and_estimators as gates, safety_certificates as safety
from archive_subspace_is.benchmarks import confirmation_domains as domains
from archive_subspace_is.benchmarks import ieee_corrective_opf as opf, kf49_nonlinear as kf

PRIMARY = "focused_G_C_sqrt"
ADAPT = "focused_G_C_adapt"
MC, CE, AXIS, OMC = dev.MC, dev.CE, dev.AXIS, dev.OMC
STATIC, SYM, PAIR = dev.STATIC, dev.SYMMETRIC, dev.PAIR_OMC
METRICS = ("p_raw", "p_cv", "cvar_99")
BUDGETS = (128, 256, 512)
N0 = {128: 16, 256: 24, 512: 24}
H_MIN = {128: 3, 256: 4, 512: 4}
LIVE_SEEDS = domains.LIVE_SEEDS
REHEARSAL_SEEDS = domains.REHEARSAL_SEEDS
FEATURES = domains.FEATURES
MANIFEST = domains.CONFIRM_MANIFEST
RESERVATION_REGISTRY = domains.RESERVATION_REGISTRY
CASE57 = PROJECT / "data/pglib_opf_case57_ieee.m"
OPF, KF = "ieee300", "kf49_2018_2025"
GROUPS = ("aligned", "shift", "exact_null", "rs", "near_tie")
SCALAR_GROUPS = ("aligned", "shift", "exact_null")
PILOT_FIELDS = ("proposal_weights", "pilot_H", "pilot_hp", "pilot_hm")
BLOCKS = 8
CELL_KEYS = {f"{domain}/{B}" for domain in (OPF, KF) for B in BUDGETS}
Z_METRICS = ("p_raw", "p_cv", "target_zero_mass")


def _validate_incident(incident):
    text = " ".join(incident.casefold().replace("_", " ").replace("-", " ").split())
    source = re.search(r"\b(?:scheduler|scheduleurm|slurm|pbs|cluster|node\d*|host\d*|worker\d*)\b", text)
    event = re.search(r"\b(?:crash(?:ed)?|oom|out of memory|sigkill|sigterm|killed|preempt(?:ed|ion)|"
                      r"evict(?:ed|ion)|reboot(?:ed)?|power outage|node(?: ?\d+)? (?:down|failure)|"
                      r"hardware failure|disk failure|interrupted)\b", text)
    if len("".join(incident.split())) < 12 or not source or not event:
        raise PermissionError("--infrastructure-retry requires a documented infrastructure incident "
                              "of at least 12 non-whitespace characters, e.g. 'node 42 crashed'")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("prepare", "shard", "reduce"))
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--opf-replay-block-size", type=int, default=10,
                        help="Replays per IEEE aligned, shift or near-tie work item")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run-dev", dest="dry_run_dev", action="store_true", default=True)
    mode.add_argument("--execute-sealed", dest="dry_run_dev", action="store_false")
    parser.add_argument("--dry-run-opf-case", type=Path)
    parser.add_argument("--use-kf49-fixture", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rehearsal", action="store_true",
                        help="Use the registered development replay counts for live eligibility")
    parser.add_argument("--v22-summary", type=Path)
    parser.add_argument("--frozen-predictor", type=Path)
    parser.add_argument("--dry-run-summary", type=Path)
    parser.add_argument("--reservation-registry", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--infrastructure-retry", metavar="INCIDENT",
                        help="Document a scheduler or node crash interrupting this sealed stage")
    args = parser.parse_args(argv)
    if args.rehearsal and not args.smoke and not args.frozen_predictor:
        raise PermissionError("--rehearsal requires --frozen-predictor for live-unlock eligibility")
    if args.opf_replay_block_size < 1:
        parser.error("Require --opf-replay-block-size >= 1")
    if args.reservation_registry is not None:
        # Test registries can exercise bookkeeping but cannot authorize raw loaders.
        root = Path(tempfile.gettempdir()).resolve()
        registry = args.reservation_registry.resolve()
        if (argv is None or "pytest" not in sys.modules or not registry.is_relative_to(root)
                or registry.is_relative_to(PROJECT) or not args.output_dir.resolve().is_relative_to(root)):
            raise PermissionError("The reservation registry override is restricted to isolated unit tests")
    else:
        args.reservation_registry = RESERVATION_REGISTRY
    if args.infrastructure_retry is not None:
        if args.dry_run_dev:
            raise PermissionError("--infrastructure-retry requires a documented live incident")
        _validate_incident(args.infrastructure_retry)
    if not args.dry_run_dev:
        if args.use_kf49_fixture:
            raise PermissionError("--use-kf49-fixture is forbidden with --execute-sealed")
        if args.smoke or args.rehearsal or args.dry_run_opf_case:
            raise PermissionError("Smoke, rehearsal and development cases cannot be used for sealed execution")
        if not args.v22_summary or not args.frozen_predictor:
            raise PermissionError("--execute-sealed requires --v22-summary and --frozen-predictor")
        args.dry_run_summary = args.dry_run_summary or args.v22_summary.parent / "confirmation_summary.json"
    else:
        args.dry_run_opf_case = args.dry_run_opf_case or CASE57
        if "case300" in str(args.dry_run_opf_case).lower():
            raise PermissionError("case300 is sealed")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("Require 0 <= shard-index < num-shards")
    if args.stage is None and args.num_shards != 1:
        parser.error("Specify --stage for a multi-shard run")
    return args


def _predictor(args):
    if not args.dry_run_dev:
        return domains._live_evidence(args.v22_summary, args.frozen_predictor, args.dry_run_summary)
    if not args.frozen_predictor:
        return None, {}
    document, digest = domains._document_digest(args.frozen_predictor, "frozen predictor")
    if args.rehearsal and not args.smoke:
        provenance = domains.confirmation_manifest()["amendment_provenance"]
        if digest != provenance["frozen_predictor_v22_sha256"]:
            raise PermissionError("Rehearsal requires the pinned v2.2 frozen predictor")
    model = domains._validated_predictor(document)
    if set(model["feature_names"]) != set(FEATURES):
        raise PermissionError("Expected the four registered frozen predictor features")
    return model, dict(frozen_predictor_sha256=digest)


def configuration(args, predictor, evidence=None):
    manifest = domains.confirmation_manifest()
    evidence = evidence or {}
    frozen = manifest["frozen_algorithm_under_test"]
    expected = dict(primary_arm=PRIMARY, pair_mass_rule="sqrt_archive_b",
                    sign_rule="G_C_global_local_model_averaging", pilot="focused",
                    pilot_radius_mult=1.45, pilot_radius_cap=4.0, pilot_width=0.35,
                    comp_scale=1.15, alpha=0.10, clip_cv=True, cv_clip_bounds=[0.0, 0.01],
                    pilot_sizes={str(b): N0[b] for b in BUDGETS},
                    activation_h_min_schedule={str(b): H_MIN[b] for b in BUDGETS})
    spec = manifest["sealed_domains"]
    if (manifest["protocol_version"] != domains.CONFIRM_VERSION or manifest["budgets"] != list(BUDGETS)
            or manifest["confirmation_seeds"] != LIVE_SEEDS or manifest["rehearsal_seeds"] != REHEARSAL_SEEDS
            or not set(LIVE_SEEDS.values()).isdisjoint(REHEARSAL_SEEDS.values()) or set(spec) != {OPF, KF}
            or spec[OPF]["expected_sha256"] != domains.CASE300_SHA256
            or spec[KF]["expected_sha256"] != kf.KF49_SHA256
            or any(frozen[k] != v for k, v in expected.items())):
        raise ValueError("Runner disagrees with the frozen confirmation manifest")
    active_seeds = REHEARSAL_SEEDS if args.dry_run_dev else LIVE_SEEDS
    smoke = args.smoke
    requirements = manifest["unlock_preconditions"]["release_eligible_rehearsal_requirements"]
    design = {}
    for domain, settings in spec.items():
        panels = settings["target_panels"]
        scalar = 2 if smoke else panels.get("aligned_scalar_tasks", panels.get("aligned_scalar_and_rs_tasks"))
        design[domain] = dict(
            counts=dict(aligned=scalar, exact_null=panels["exact_null_tasks"],
                        shift=2 if smoke and domain == OPF else panels["empirical_shift_tasks"],
                        near_tie=panels["near_tie_diagnostic_tasks"],
                        rs=0 if domain == OPF else (8 if smoke else panels["rs_aligned_balanced_tasks"])),
            n_oracle=800 if smoke else settings["n_oracle"],
            dev_replays=3 if smoke else settings["dev_replays"],
            shift_replays=4 if smoke else settings["shift_replays"],
            null_replays=8 if smoke else settings["null_replays"],
            comparators=[s.split()[0] for s in manifest["confirmation_comparators"]
                         if " (" not in s or s.endswith(f"({domain})")],
        )
        if args.rehearsal and not smoke:
            design[domain].update(dev_replays=requirements["rehearsal_replays_per_task"],
                                  shift_replays=requirements["rehearsal_shift_replays"],
                                  null_replays=requirements["rehearsal_null_replays"])
    sources = domains.confirmation_sources()
    return dict(
        protocol_version=manifest["protocol_version"], dry_run_dev=args.dry_run_dev,
        smoke=smoke, rehearsal=args.rehearsal, use_kf49_fixture=args.use_kf49_fixture, num_shards=args.num_shards,
        opf_replay_block_size=args.opf_replay_block_size,
        case=str(args.dry_run_opf_case.resolve()) if args.dry_run_dev else None,
        design=design, budgets=list(BUDGETS), algorithm=expected, seeds=active_seeds.copy(),
        n_archive=2 if smoke else 12, n_archive_draws=2048 if smoke else 4096,
        q0=0.05, k_max=8, n_mc=400, alpha_rank=0.05, stratified_replays=4 if smoke else 250,
        aligned_bootstraps=128 if smoke else 2000, shift_bootstraps=20000,
        predictor=predictor, manifest_sha256=domains.CONFIRM_MANIFEST_SHA256,
        confirm_v1_0_manifest_sha256=domains.CONFIRM_V1_0_MANIFEST_SHA256,
        confirm_v1_1_manifest_sha256=domains.CONFIRM_V1_1_MANIFEST_SHA256,
        prior_failed_receipt_sha256=domains.PRIOR_FAILED_RECEIPT_SHA256,
        round4_ruling_delta_sha256=manifest["amendment_provenance"]["round4_ruling_delta_sha256"],
        v22_original_all_passed=evidence.get("v22_original_all_passed"),
        rehearsal_seeds=manifest["rehearsal_seeds"],
        source_sha256=sources, code_sha=domains._code_sha(sources),
        frozen_predictor_sha256=evidence.get("frozen_predictor_sha256"),
        release_sha256=evidence.get("v22_summary_sha256"),
        dry_run_summary_sha256=evidence.get("dry_run_summary_sha256"),
    )


def seed(cfg, domain, *indices, bootstrap=False):
    root = cfg["seeds"]["bootstrap_seed" if bootstrap else "stream_seed"]
    return np.random.SeedSequence([root, (OPF, KF).index(domain), *indices])


def _options(function, **options):
    """Track 1 exposes pilot arguments either explicitly or through **gate."""
    params = inspect.signature(function).parameters
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        missing = set(options) - set(params)
        if missing:
            raise TypeError(f"{function.__name__} cannot implement frozen options {missing}")
    return options


def arm_matrix(domain, model, B):
    U, modes, weights, tail = (model[k] for k in ("U", "modes", "weights", "tail"))
    fit, projected = (U, modes, weights), (U, tail)
    focused = dict(pilot="focused", n0=N0[B], h_min=H_MIN[B])
    defense = dict(alpha=0.10, clip_cv=True)
    primary = dict(focused, **defense, sign_rule="G_C_sqrt", alpha_rule="fixed",
                   radius_mult=1.45, comp_scale=1.15, pilot_width=0.35)
    estimator = gates.run_as_dis_estimator
    axis = baselines.axis_aligned_archive_dis
    ce = baselines.archive_projected_ce_is

    def projected_ce(radius):
        return ce, projected, _options(ce, **focused, **defense, radius_mult=radius, pilot_width=0.35)

    arms = {
        MC: (baselines.crude_mc, (), {}),
        PRIMARY: (estimator, fit, primary),
        ADAPT: (estimator, fit, dict(primary, sign_rule="G_C_adapt")),
        SYM: (estimator, fit, dict(sign_rule=SYM)),
        STATIC: (estimator, fit, dict(sign_rule=STATIC)),
        CE: projected_ce(1.20),
        CE + "_r145": projected_ce(1.45),
        AXIS: (axis, (tail,), _options(axis, k=U.shape[1], **primary)),
        "axis_aligned_tuned_rank": (axis, (tail,), _options(
            axis, tuned=True, k_ax=int(model["k_axis"]), **primary)),
        "unimodal_antipodal": (baselines.unimodal_archive_dis_antipodal, projected, focused),
        "zerosim_proxy_best_is": (baselines.zerosim_proxy_best_is, (), {}),
        "cold_projected_ce_is": (baselines.cold_projected_ce_is, (), {}),
        "cold_full_ce_is": (baselines.cold_full_ce_is, (), {}),
        "deo_murthy_ssis_published": (baselines.deo_murthy_ssis_published, (), defense),
        "quadratic_ssis_variant": (baselines.quadratic_ssis_variant, (), dict(alpha=0.10)),
        OMC: (baselines.omc_structural_trigger_is, (), dict(defensive_alpha=0.0 if domain == OPF else 0.10)),
    }
    if domain == OPF:
        arms[dev.DEFENSIVE_OMC] = (baselines.omc_structural_trigger_is, (), dict(defensive_alpha=0.10))
    else:
        arms[PAIR] = (baselines.omc_kf49_pair_intersection, (), defense)
    return arms


def make_panels(cfg, domain, data, basis=None):
    n = cfg["design"][domain]["counts"]
    options = dict(seed=cfg["seeds"]["suite_seed"], n_archive=cfg["n_archive"], archive_basis=basis)
    if domain == OPF:
        name = {opf.CASE57_SHA256: "ieee57_dryrun", opf.CASE118_SHA256: "ieee118_dryrun",
                domains.CASE300_SHA256: OPF}[data.source_sha256]
        suite = domains.make_opf_confirmation_suite(
            data, domain_name=name, n_targets=n["aligned"], n_shift=n["shift"], **options)
        rs = []
    else:
        suite = domains.make_kf49_confirmation_suite(
            data, n_scalar_targets=n["aligned"], n_rs_targets=n["rs"], **options)
        rs = suite.rs_target_tasks
        patterns, counts = np.unique([task.signs for task in rs], axis=0, return_counts=True)
        if len(patterns) != 8 or np.any(patterns.prod(axis=1) != -1) or np.ptp(counts):
            raise ValueError("Unbalanced KF49 decision panel")
    panels = dict(aligned=suite.target_tasks, exact_null=suite.exact_null_tasks, shift=suite.shift_tasks,
                  rs=rs, near_tie=suite.near_tie_tasks)
    if {k: len(v) for k, v in panels.items()} != n:
        raise ValueError("Incomplete confirmation task panel")
    return suite.archive_tasks, panels


def fit_archive(cfg, domain, tasks):
    blocks = core.collect_antithetic_archive(tasks, cfg["n_archive_draws"], seed(cfg, domain, 0))
    op = core.M1_sample_weighted_delta(blocks, q0=cfg["q0"])
    rank = core.select_rank_wishart_interlacing(
        op, rng=seed(cfg, domain, 1), **{k: cfg[k] for k in ("k_max", "n_mc", "alpha_rank")})
    U = core.leading_subspace(op, rank)
    modes, weights = core.fit_archive_modes(op.tail_Z, U)
    k_axis = baselines._tune_axis_rank(op.tail_Z, cfg["k_max"])
    spectrum = np.linalg.eigvalsh(op.matrix)[::-1]
    meta = dict(d=len(U), k_wishart=rank, k_axis_tuned=k_axis, n_modes=len(modes),
                top_eigenvalue_gap=spectrum[0] - spectrum[1], n_tail=op.n_tail,
                archive_calls=sum(len(block[1]) for block in blocks))
    if meta["archive_calls"] != cfg["n_archive"] * cfg["n_archive_draws"]:
        raise ValueError("Incorrect archive budget")
    return meta, dict(U=U, modes=modes, weights=weights, tail=op.tail_Z, k_axis=k_axis)


def _policy_panel(domain, group):
    return group in ("rs", "near_tie") or (domain == OPF and group == "aligned")


def oracle(cfg, domain, group, i, task, n, U, arrays):
    """Use disjoint streams for references and replays. Keep shared policy banks."""
    truth = dict(task_id=task.task_id, gamma=task.gamma)
    if group == "exact_null":
        overlap = np.linalg.norm(task.omc_halfspaces()[0] @ U)
        if not overlap <= 1e-10:
            raise ValueError("Null is not orthogonal to the fitted archive")
        return dict(truth, **task.analytical_truth(), orthogonality_frob=overlap, source="analytical")
    if group == "shift" and domain == KF:
        p = (0.005, 0.010, 0.018)[i]
        if not np.isclose(task.shift_volatility, kf._null_volatility(p)):
            raise ValueError("Inconsistent independent-book calibration")
        return dict(truth, p_true=p, cvar_99_true=kf._null_cvar(p), source="analytical")
    rng = np.random.default_rng(seed(cfg, domain, 2, GROUPS.index(group), i))
    Z = rng.standard_normal((n, task.d))
    key = f"{group}_{i}"
    if _policy_panel(domain, group):
        costs = arrays[key + "_costs"] = task.evaluate_policies(Z)
        truth.update(dev.policy_truth(costs))
        loss = costs[:, 0]
        if group != "aligned":
            _, eta = core.weighted_ru_cvar(loss, np.ones(n), return_eta=True)
            return dict(truth, eta_99=float(eta))
    else:
        loss = task.evaluate(Z)
    arrays[key + "_loss"] = loss
    hit = loss > task.gamma
    if domain == OPF and group in ("aligned", "shift"):
        arrays[key + "_hit_Y"] = (Z[hit] @ U).astype(np.float64)
        arrays[key + "_hit_loss"] = loss[hit].astype(np.float64)
    p = np.mean(hit)
    L, eta = core.weighted_ru_cvar(loss, np.ones(n), return_eta=True)
    units = np.ones(n // BLOCKS)
    blocks = np.split(loss, BLOCKS)
    return dict(truth, source="oracle", gamma=task.gamma, eta_99=float(eta), p_true=p, p_se=np.sqrt(p * (1-p) / n),
                cvar_99_true=L, cvar_se=np.maximum(loss-eta, 0).std(ddof=1) / (0.01*np.sqrt(n)),
                lower=[core.weighted_ru_cvar(x, units) for x in blocks],
                upper=[core.cvar_upper_bracket(x, units) for x in blocks])


@contextmanager
def _durable_file(path):
    with dev.atomic_file(path) as handle:
        yield handle
        handle.flush()
        os.fsync(handle.fileno())
    # The rename has completed. Only ignore explicitly unsupported dir fsync.
    try:
        fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.EBADF, errno.ENOSYS, getattr(errno, "EOPNOTSUPP", errno.EINVAL)):
            raise


def _atomic_write_json(path, obj):
    data = json.dumps(obj, default=dev.json_value, allow_nan=False, separators=(",", ":")).encode()
    with _durable_file(path) as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def prepare_domain(cfg, domain, data, path):
    tasks, _ = make_panels(cfg, domain, data)
    meta, arrays = fit_archive(cfg, domain, tasks)
    meta["archive_mode_weights"] = arrays["weights"].tolist()
    _, panels = make_panels(cfg, domain, data, arrays["U"])
    # Workers need the checked physical model, never the historical return rows.
    if domain == OPF:
        arrays.update(bus=data.bus, gen=data.gen, branch=data.branch, cost=data.gencost)
        f_shift = getattr(data, "f_shift", np.zeros(len(data.branch)))
        meta.update(asset_sha256=data.source_sha256, name=tasks[0].domain,
                    corr_heat_sha256=data.corr_heat_sha256,
                    base_mva=float(getattr(data, "base_mva", 100.0)),
                    f_shift_max_abs_mw=float(np.max(np.abs(f_shift))))
    else:
        arrays.update({k: getattr(data, k) for k in ("covariance", "L_std", "V_true", "V_adv", "pca")})
        window = domains._DEV_WINDOW if cfg["dry_run_dev"] else domains._SEALED_WINDOW
        meta.update(asset_sha256=data.sha256, name="kf49_dryrun" if cfg["dry_run_dev"] else KF,
                    observations=len(data.returns), window=list(map(str, window)) if data.sha256 else None)
    n = cfg["design"][domain]["n_oracle"]
    meta["truths"] = {
        group: [oracle(cfg, domain, group, i, task, n, arrays["U"], arrays) for i, task in enumerate(tasks)]
        for group, tasks in panels.items()
    }
    with _durable_file(path) as handle:
        np.savez(handle, **arrays)
    return dict(meta, sha256=dev.file_sha256(path))


def restore(cfg, domain, meta, bank):
    model = {name: bank[name] for name in ("U", "modes", "weights", "tail", "k_axis")}
    if domain == OPF:
        data = domains._confirmation_grid(
            bank["bus"], bank["gen"], bank["branch"], bank["cost"], meta["asset_sha256"],
            base_mva=float(meta.get("base_mva", 100.0)))
        if data.corr_heat_sha256 != meta["corr_heat_sha256"]:
            raise ValueError("OPF coordinate map changed")
    else:
        data = kf.KF49Data(np.empty((0, 49)), kf._INDUSTRIES, meta["asset_sha256"],
                           bank["covariance"], bank["L_std"], bank["V_true"], bank["V_adv"], bank["pca"])
    _, panels = make_panels(cfg, domain, data, model["U"])
    return model, panels


class _LawTask:
    """Dispatch shared premium accounting and null quadrature by loss law.

    Only the old helpers see the law identifier. They simulate the actual task
    with its original coordinate map, policies, dimension and fitted complement.
    """

    def __init__(self, task, domain):
        self.task = task
        self.domain = "ieee118" if domain == OPF else "kf49"

    def __getattr__(self, key):
        return getattr(self.task, key)


def null_verification(task, B, i, domain, fit, cfg):
    options = dict(sign_rule="G_C_sqrt", n0=N0[B], h_min=H_MIN[B], alpha=0.10, alpha_rule="fixed")
    view = _LawTask(task, domain)
    law = safety._law(view.domain, task.p_null, safety._SIZES)
    cell = safety._certificate_cell(task.domain, task.p_null, B, N0[B], H_MIN[B], 0.10, law)
    report = safety.run_stratified_null_verification(
        view, B, np.random.default_rng(seed(cfg, domain, 4, i, B)), *fit,
        k_values=(3, 4, 5, 6), replays_per_k=cfg["stratified_replays"], **options)
    report["domain"] = task.domain
    return dict(certificate=cell, stratified=report)


def pilot_invariance(task, B, fit, seeds):
    """Replay the full probe sampler. Exercise an active history separately."""
    U, modes, b = fit
    n, h = N0[B], H_MIN[B]
    centers = np.vstack((modes, -modes))
    if len(b):
        _, b = gates._centers(modes, b, U.shape[1])

    def probe(stream, radius, force):
        rng = np.random.default_rng(stream)
        arms = gates._probe_arms(b, n, rng) if len(b) else np.empty(0, int)
        Z = gates._draw_pilot(U, centers[arms], n, rng, "focused", 1.15, radius, 0.35)
        if force:
            # Place h points far into the triggering region of the independent
            # residual factors. No targeted history enters unconditional counts.
            V = task.V_adv
            Z[:h] += (8.0 - Z[:h] @ V.T) @ V
        hits = task.evaluate(Z) > task.gamma
        abstain, info = gates._pilot_proposal(arms, hits, b, "G_C_sqrt", h, 0.1, "fixed")
        return hits, abstain, info["proposal_weights"], info["alpha_eff"]

    def matches(stream, force=False):
        left, right = [probe(stream, radius, force) for radius in (1.20, 1.45)]
        return (np.array_equal(left[0], right[0]) and left[1] == right[1]
                and np.array_equal(left[2], right[2]) and left[3] == right[3]
                and (not force or not left[1]))

    failures = sum(not matches(s) for s in seeds)
    active = matches(seeds[0], force=True) if len(b) else None
    return dict(replays=len(seeds), mismatches=failures, active_history=active,
                rank_zero=not len(b), passed=failures == 0 and active is not False)


def design(cfg, domain, group):
    d = cfg["design"][domain]
    if group == "exact_null":
        return BUDGETS, (MC, PRIMARY), d["null_replays"]
    if group == "shift":
        return BUDGETS, (MC, PRIMARY, STATIC, SYM), d["shift_replays"]
    return (BUDGETS if group == "aligned" else (256,)), d["comparators"], d["dev_replays"]


def _replay_confirmation(task, arm, arm_spec, budget, stream, row, domain, group):
    """Observe the single estimator call inside the frozen replay and its measured ledger."""
    if arm == PRIMARY and domain == OPF and group in ("aligned", "shift"):
        estimator, params, options = arm_spec

        def capture(*args, **kwargs):
            result = estimator(*args, **kwargs)
            extra = result.extra
            row.setdefault("proposal_weights", []).append(extra["proposal_weights"].astype(float).tolist())
            row.setdefault("pilot_H", []).append(int(extra["H"]))
            for key in ("hp", "hm"):
                row.setdefault("pilot_" + key, []).append(extra[key].astype(int).tolist())
            # dev.replay also records alpha_eff from this very result.
            return result

        arm_spec = capture, params, options
    Z, W, ledger = dev.replay(task, arm, arm_spec, budget, stream, row)
    row.setdefault("mean_weight", []).append(float(W.mean()))
    return Z, W, ledger


def run_item(cfg, domain, group, i, r_start, r_stop, task, truth, arms):
    if task.task_id != truth["task_id"]:
        raise ValueError("Reconstructed task differs from prepared oracle")
    budgets, names, nr = design(cfg, domain, group)
    if not 0 <= r_start < r_stop <= nr:
        raise ValueError("Invalid replay range")
    item = dict(domain=domain, group=group, task_idx=i, replay_start=r_start, replay_stop=r_stop,
                task_id=task.task_id, budgets={}, rs={})
    for B in budgets:
        rows = item["budgets"][str(B)] = {name: {} for name in names}
        seeds = [seed(cfg, domain, 3, GROUPS.index(group), i, B, r) for r in range(r_start, r_stop)]
        if group == "exact_null" and r_start == 0:
            fit = arms[B][PRIMARY][1]
            rows[PRIMARY].update(null_verification(task, B, i, domain, fit, cfg),
                                 pilot_invariance=pilot_invariance(task, B, fit, seeds))
        for r, stream in enumerate(seeds, start=r_start):
            for name, row in rows.items():
                Z, W, ledger = _replay_confirmation(task, name, arms[B][name], B, stream, row, domain, group)
                if B == 256 and _policy_panel(domain, group):
                    dev.record_policy(item["rs"], name, _LawTask(task, domain), truth, Z, W, ledger,
                                      seed(cfg, domain, 5, GROUPS.index(group), i, r))
    return item


def plan(cfg):
    """Spread heavy OPF blocks first, independent of manifest dictionary order."""
    work = []
    for domain, groups in ((OPF, ("aligned", "shift", "near_tie", "exact_null")),
                           (KF, ("rs", "aligned", "shift", "near_tie", "exact_null"))):
        for group in groups:
            nr = design(cfg, domain, group)[2]
            size = cfg["opf_replay_block_size"] if domain == OPF and group != "exact_null" else nr
            for i in range(cfg["design"][domain]["counts"][group]):
                work.extend((domain, group, i, start, min(start + size, nr))
                            for start in range(0, nr, size))
    return work


def run_shard(banks, cfg, meta, keys):
    items = {}
    for domain in cfg["design"]:
        group_keys = [key for key in keys if key[0] == domain]
        if not group_keys:
            continue
        model, panels = restore(cfg, domain, meta[domain], banks[domain])
        arms = {B: arm_matrix(domain, model, B) for B in BUDGETS}
        if any(set(matrix) != set(cfg["design"][domain]["comparators"]) for matrix in arms.values()):
            raise ValueError("Confirmation comparator matrix differs from the manifest")
        for key in group_keys:
            _, group, i, _, _ = key
            items[key] = run_item(cfg, *key, panels[group][i], meta[domain]["truths"][group][i], arms)
    return [items[key] for key in keys]


def _finite_number(x):
    return isinstance(x, (int, float, np.floating)) and not isinstance(x, bool) and np.isfinite(x)


def _check_pilots(row, nr, B, model):
    """Reconstruct the fixed gate from its signed counts without drawing any samples."""
    n_modes = model["n_modes"]
    masses = np.asarray(model["archive_mode_weights"], dtype=float)
    if (masses.shape != (n_modes,) or not np.isfinite(masses).all() or np.any(masses < 0)
            or (n_modes and not np.isclose(masses.sum(), 1, rtol=1e-9, atol=1e-12))):
        raise ValueError("Invalid archive mode masses for pilot")
    # N0 is even. Rank zero spends N0 on nominal probes, with no effective gate hits.
    if n_modes:
        masses = masses / masses.sum()
    arms = gates._probe_arms(masses, N0[B], None) if n_modes else np.empty(0, dtype=int)
    plus, minus = np.split(np.bincount(arms, minlength=2 * n_modes), 2)
    fields = (*PILOT_FIELDS, "alpha_eff", "abstained", "pilot_hit_rate", "max_sign_margin")
    if any(not isinstance(row.get(k), list) or len(row[k]) != nr for k in fields):
        raise ValueError("Incomplete pilot histories")
    for weights, H, hp, hm, alpha, abstained, rate, margin in zip(*(row[k] for k in fields), strict=True):
        if (type(H) is not int or not 0 <= H <= N0[B]
                or any(not isinstance(v, list) or len(v) != n_modes
                       or any(type(h) is not int or not 0 <= h <= n for h, n in zip(v, limits, strict=True))
                       for v, limits in ((hp, plus), (hm, minus)))
                or sum(hp) + sum(hm) != H or abstained is not (H < H_MIN[B])
                or not _finite_number(alpha) or alpha != (1.0 if abstained else 0.10)
                or not isinstance(weights, list) or len(weights) != (0 if abstained else 2 * n_modes)
                or any(not _finite_number(w) or w < 0 for w in weights)):
            raise ValueError("Invalid signed pilot history")
        expected = [] if abstained else gates.pilot_arm_weights(hp, hm, plus, minus, masses, "G_C_sqrt")
        expected_rate, expected_margin = dev.pilot_features(
            dict(hp=hp, hm=hm, np_=plus, nm=minus, H=H, n0=N0[B]))
        if (not np.allclose(weights, expected, atol=1e-12, rtol=0)
                or not _finite_number(rate) or abs(rate - expected_rate) > 1e-12
                or not _finite_number(margin) or abs(margin - expected_margin) > 1e-12):
            raise ValueError("Signed pilot proposal or features disagree with counts")


def _identity_error(row, truth, domain, arm):
    # The analytical shifts and exact nulls also have zero threshold.
    if truth.get("gamma", 0) != 0 or (domain == OPF and arm == OMC):
        return 0.0
    residual = np.asarray(row["p_raw"]) + row["target_frac_zero_is"] - row["mean_weight"]
    return float(np.max(np.abs(residual)))


def read_shard(path, batch, index, keys, cfg, meta):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    shard = json.loads(data)
    if (shard["batch"] != batch or shard["index"] != index or len(shard["items"]) != len(keys)
            or len(set(keys)) != len(keys)):
        raise ValueError(f"Incompatible or incomplete shard {path}")
    for key, item in zip(keys, shard["items"], strict=True):
        domain, group, i, start, stop = key
        budgets, names, total = design(cfg, domain, group)
        nr = stop - start
        truth = meta[domain]["truths"][group][i]
        if (any(type(item.get(k)) is not int for k in ("task_idx", "replay_start", "replay_stop"))
                or dev.block_key(item) != key or not 0 <= start < stop <= total):
            raise ValueError(f"Invalid or misplaced replay block in {path}")
        if (item["task_id"] != truth["task_id"]
                or set(item["budgets"]) != set(map(str, budgets))):
            raise ValueError(f"Missing or misplaced task in {path}")
        for B in budgets:
            rows = item["budgets"][str(B)]
            if domain == OPF and group in ("aligned", "shift") and PRIMARY in rows:
                _check_pilots(rows[PRIMARY], nr, B, meta[domain])
            dev.check_replays(rows, names, dev.REPLAY_FIELDS, nr, B, path)
            for arm, row in rows.items():
                weights = row.get("mean_weight")
                if (not isinstance(weights, list) or len(weights) != nr
                        or any(not _finite_number(w) or w < 0 for w in weights)):
                    raise ValueError(f"Invalid mean_weight in {path}")
                if arm in (PRIMARY, ADAPT, AXIS, "axis_aligned_tuned_rank", CE, CE + "_r145"):
                    if row["n0"] != N0[B]:
                        raise ValueError("Incorrect focused pilot size")
                for field in (*METRICS, "cvar_upper", "target_frac_zero_is"):
                    if not np.isfinite(row[field]).all():
                        raise ValueError(f"Nonfinite {field} in {path}")
                if group in SCALAR_GROUPS and not _identity_error(row, truth, domain, arm) <= 1e-10:
                    raise ValueError(f"Weight identity failed for {key}, B={B}, {arm} in {path}")
        if _policy_panel(domain, group):
            dev.check_replays(item["rs"], names, dev.POLICY_FIELDS, nr, 256, path)
            for arm, record in item["rs"].items():
                dev.check_policy_ledger(record)
                if record["n0"] != item["budgets"]["256"][arm]["n0"]:
                    raise ValueError("Policy budget disagrees with scalar ledger")
        elif item["rs"]:
            raise ValueError("Unexpected decision panel")
    return dict(zip(keys, shard["items"], strict=True)), digest


def _merge_row(merged, row, fields, timer):
    dev.budget_ledger([merged, row], merged["n_calls_used"])
    for field in fields:
        merged[field].extend(row[field])
    merged[timer] += row[timer]


def merge_replay_blocks(blocks, cfg):
    """Consume validated blocks in global replay order, checking complete task coverage."""
    items, stops = {}, {}
    for block in sorted(blocks, key=dev.block_key):
        key = dev.item_key(block)
        domain, group, _ = key
        if block["replay_start"] != stops.get(key, 0) or block["replay_stop"] <= block["replay_start"]:
            raise ValueError(f"Missing or overlapping replay blocks for {key}")
        stops[key] = block["replay_stop"]
        if key not in items:
            items[key] = {k: block[k] for k in ("task_id", "budgets", "rs")}
            continue
        item = items[key]
        for budget, rows in block["budgets"].items():
            for arm, row in rows.items():
                fields = (*dev.REPLAY_FIELDS, "mean_weight")
                if domain == OPF and group in ("aligned", "shift") and arm == PRIMARY:
                    fields += PILOT_FIELDS
                _merge_row(item["budgets"][budget][arm], row, fields, "wall_sec_total")
        for arm, row in block["rs"].items():
            _merge_row(item["rs"][arm], row, dev.POLICY_FIELDS, "rs_wall_sec")
    if (set(items) != {key[:3] for key in plan(cfg)}
            or any(stop != design(cfg, d, g)[2] for (d, g, _), stop in stops.items())):
        raise ValueError("Incomplete task or replay coverage")
    return items


def _z(samples, reference, se, direction=0):
    diff = samples.mean() - np.mean(reference)
    # The shared reference variance enters once per task.
    error = np.sqrt(np.sum(samples.var(axis=1, ddof=1) / samples.shape[1] + np.square(se))) / len(samples)
    if not np.isfinite(diff) or not np.isfinite(error):
        return None
    if error > 0:
        z = float(diff / error)
        return z if np.isfinite(z) else None
    tol = 1e-10 * max(1.0, abs(samples.mean()), abs(np.mean(reference)))
    ok = direction * diff <= tol if direction else abs(diff) <= tol
    return 0.0 if ok else None


def _weight_diagnostics(rows, truths, domain):
    weights = np.array([r[PRIMARY]["mean_weight"] for r in rows])
    errors = [(arm, _identity_error(row, truth, domain, arm))
              for arms, truth in zip(rows, truths, strict=True) for arm, row in arms.items()]
    maximum = max(error for _, error in errors)
    mean = float(weights.mean())
    return dict(max_abs_err=max(error for arm, error in errors if arm == PRIMARY),
                all_full_support_max_abs_err=maximum, passed=maximum <= 1e-10,
                mean_weight_mean=mean, mean_weight_drift=mean - 1.0,
                mean_weight_z=_z(weights, np.ones(len(rows)), np.zeros(len(rows))))


def _bracket_passed(cell):
    violations, lo, hi = cell.get("replay_violations"), cell.get("z_L"), cell.get("z_U")
    return bool(type(violations) is int and violations == 0
                and _finite_number(lo) and lo <= 2.0 and _finite_number(hi) and hi >= -2.0)


def integrity(rows, truths, weight_diagnostics=None):
    def values(field):
        return np.array([r[PRIMARY][field] for r in rows])

    p = np.array([x["p_true"] for x in truths])
    se = [x["p_se"] for x in truths]
    z = {m: _z(values(m), p, se) for m in METRICS[:2]}
    z["target_zero_mass"] = _z(values("target_frac_zero_is"), 1 - p, se)
    L, U = values("cvar_99"), values("cvar_upper")
    violations = np.sum(L > U + 1e-10 * np.maximum(1, np.maximum(abs(L), abs(U))))
    lower, upper = (np.array([x[key] for x in truths]) for key in ("lower", "upper"))
    z_L = _z(L, upper.mean(axis=1), upper.std(axis=1, ddof=1) / np.sqrt(BLOCKS), 1)
    z_U = _z(U, lower.mean(axis=1), lower.std(axis=1, ddof=1) / np.sqrt(BLOCKS), -1)
    full, errors = ([x[key] for x in truths] for key in ("cvar_99_true", "cvar_se"))
    if weight_diagnostics is None:
        weight_diagnostics = {"aligned": _weight_diagnostics(rows, truths, None)}
    cell = dict(weight_diagnostics["aligned"], oracle_blocks=BLOCKS,
                replay_violations=int(violations), z=z, z_L=z_L, z_U=z_U,
                weight_identity_passed=all(d["passed"] for d in weight_diagnostics.values()),
                mean_block_gap=np.mean(upper - lower), full_bank_z_L=_z(L, full, errors, 1),
                full_bank_z_U=_z(U, full, errors, -1))
    cell["passed"] = _bracket_passed(cell) and cell["weight_identity_passed"]
    return cell


def _holm(cells):
    """One prespecified family across both domains, three budgets and three statistics."""
    tests = {}
    report = dict(alpha=0.05, n_tests=18, min_raw_p=None, min_holm_p=None,
                  n_rejected=None, passed=False, tests=tests)
    if set(cells) != CELL_KEYS or any(set(c["z"]) != set(Z_METRICS) for c in cells.values()):
        return report
    for key, cell in cells.items():
        for metric, z in cell["z"].items():
            p = float(2.0 * norm.sf(abs(z))) if _finite_number(z) else None
            tests[f"{key}/{metric}"] = dict(p_raw=p, p_holm=None, rejected=None)
    if len(tests) != 18 or any(t["p_raw"] is None for t in tests.values()):
        return report
    ordered = sorted(tests.values(), key=lambda t: t["p_raw"])
    adjusted = 0.0
    for j, test in enumerate(ordered):
        adjusted = min(1.0, max(adjusted, (18 - j) * test["p_raw"]))
        test.update(p_holm=adjusted, rejected=adjusted <= report["alpha"])
    rejected = sum(t["rejected"] for t in ordered)
    return dict(report, min_raw_p=ordered[0]["p_raw"], min_holm_p=ordered[0]["p_holm"],
                n_rejected=rejected, passed=rejected == 0)


def _integrity_cards(cells):
    # Missing or nonfinite statistics must produce a serializable failure on both cards.
    def finite(value):
        return value if _finite_number(value) else None

    def clean(cell):
        if not isinstance(cell, dict):
            cell = {}
        z = cell.get("z")
        violations, weights = cell.get("replay_violations"), cell.get("weight_identity_passed")
        return dict(cell, z={k: finite(v) for k, v in z.items()} if isinstance(z, dict) else {},
                    replay_violations=violations if type(violations) is int else None,
                    weight_identity_passed=weights if type(weights) is bool else None,
                    z_L=finite(cell.get("z_L")), z_U=finite(cell.get("z_U")))

    cells = {key: clean(cell) for key, cell in cells.items()}
    holm = _holm(cells)
    amended, original = {}, {}
    for key, cell in cells.items():
        bracket = _bracket_passed(cell)
        adjusted = all(holm["tests"].get(f"{key}/{m}", {}).get("rejected") is False for m in Z_METRICS)
        unadjusted = set(cell["z"]) == set(Z_METRICS) and all(dev.passes_z(z) for z in cell["z"].values())
        amended[key] = dict(cell, passed=bracket and adjusted and cell["weight_identity_passed"] is True)
        original[key] = dict(cell, passed=bool(bracket and unadjusted and cell["weight_identity_passed"] is not None))
    weights_ok = set(cells) == CELL_KEYS and all(c["weight_identity_passed"] is True for c in cells.values())
    return (dict(cells=amended, holm=holm, weight_identity_passed=weights_ok,
                 passed=holm["passed"] and all(c["passed"] for c in amended.values())),
            dict(cells=original, passed=set(cells) == CELL_KEYS and all(c["passed"] for c in original.values())))


def _bank_draws(x, multiplicity):
    """Recompute RU on resampled equal-sized blocks, sharing counts across policies.

    Find each draw's top 1% cutoff by binary search in the original sorted
    rows. Cumulative block counts and sums avoid expanding thousands of banks.
    """
    n = len(x)
    order = np.argsort(x)[::-1]
    block = np.eye(BLOCKS)[order // (n // BLOCKS)]
    counts = block.cumsum(axis=0)
    sums = (block * x[order, None]).cumsum(axis=0)
    tail = n * 0.01
    lo = np.zeros(len(multiplicity), dtype=int)
    hi = lo + n - 1
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        enough = (counts[mid] * multiplicity).sum(axis=1) >= tail
        lo, hi = np.where(enough, lo, mid + 1), np.where(enough, mid, hi)
    excess = (counts[lo] * multiplicity).sum(axis=1) - tail
    return ((sums[lo] * multiplicity).sum(axis=1) - x[order[lo]] * excess) / tail


def _reference(truth, bank, key, multiplicity):
    if truth["source"] == "analytical":
        return np.tile([truth["p_true"], truth["p_true"], truth["cvar_99_true"]], (len(multiplicity), 1))
    loss = bank[key + "_loss"]
    hit = (loss > 0).reshape(BLOCKS, -1).sum(axis=1)
    p = multiplicity @ hit / len(loss)
    return np.column_stack((p, p, _bank_draws(loss, multiplicity)))


def _mse(rows, truths, arm, metric):
    key = "cvar_99_true" if metric == "cvar_99" else "p_true"
    return np.array([np.mean(np.square(np.array(r[arm][metric]) - x[key]))
                     for r, x in zip(rows, truths, strict=True)])


def _harmonic(a, b):
    if np.any(b <= 0):
        return None
    return dev.ratio(1.0, (a / b).mean())


def _task_breakdown(rows, truths):
    tasks = {x["task_id"]: dict(abstention_rate=float(np.mean(row[PRIMARY]["abstained"])))
             for row, x in zip(rows, truths, strict=True)}
    worst = {}
    for metric in METRICS:
        primary = _mse(rows, truths, PRIMARY, metric)
        mc = _mse(rows, truths, MC, metric)
        for task, g, c in zip(tasks.values(), primary, mc, strict=True):
            task[metric + "_mse_ratio"] = dev.ratio(g, c)
            task[metric + "_vrf"] = dev.ratio(c, g)
        ratios = {k: v[metric + "_mse_ratio"] for k, v in tasks.items() if v[metric + "_mse_ratio"] is not None}
        key = max(ratios, key=ratios.get, default=None)
        worst[metric] = dict(worst_task=key, worst_ratio=ratios.get(key))
    return tasks, worst


def _hit_leakage(bank, key, truth, row, B, task):
    """Cross nominal hits with realized signed proposals, including nominal abstentions."""
    Y, loss = bank[key + "_hit_Y"], bank[key + "_hit_loss"]
    n = len(bank[key + "_loss"])
    p, eta = truth["p_true"], truth["eta_99"]
    k = bank["U"].shape[1]
    if (Y.shape != (len(loss), k) or len(loss) / n != p
            or not np.isfinite(Y).all() or not np.isfinite(loss).all() or np.any(loss <= 0)):
        raise ValueError("Inconsistent IEEE oracle hit bank")
    eps = [0.001, 0.01, 0.05, 0.1, 0.25]
    result = dict(n_oracle=n, n_hits=len(loss), p_oracle=p, eta_99=eta,
                  abstention_rate=task["abstention_rate"], m=None, raw_plugin=None, low_frac=None,
                  W_low=None, share_low=None, frac_W_gt_9=None, frac_W_gt_9_low=None,
                  share_small=None, hinge_second_moment_ratio=None, eps_grid=eps, delta_eps=[None] * len(eps),
                  empirical_mse_ratio_vs_mc={m: task[m + "_mse_ratio"] for m in METRICS},
                  empirical_vrf_vs_mc={m: task[m + "_vrf"] for m in METRICS})
    if not len(loss):
        return result
    if k:
        modes, _ = gates._centers(bank["modes"], bank["weights"], k)
        centers = np.vstack((modes, -modes))
        scale = gates._scale(1.15, k)
    W = np.ones((len(row["abstained"]), len(loss)))
    log_ratio = np.zeros_like(W)
    histories = zip(row["abstained"], row["proposal_weights"], row["alpha_eff"], strict=True)
    for r, (abstained, weights, alpha) in enumerate(histories):
        if abstained or not k:
            continue
        _, pi = gates._centers(centers, weights, k)
        log_ratio[r] = gates._log_tilt_ratio(Y, centers, pi, scale)
        W[r] = gates._defensive_weights(log_ratio[r], alpha)

    low = np.linalg.norm(Y, axis=1) < 2
    small = (0 < loss) & (loss <= eta)
    hinge2 = np.maximum(loss - eta, 0)**2
    m = float(W.mean())
    result.update(
        m=m, raw_plugin=B / (B - N0[B]) * (m - p) / (1 - p) if 0 < p < 1 else None,
        low_frac=float(low.mean()), W_low=float(W[:, low].mean()) if low.any() else None,
        share_low=dev.ratio(W[:, low].sum(), W.sum()), frac_W_gt_9=float((W > 9).mean()),
        frac_W_gt_9_low=float((W[:, low] > 9).mean()) if low.any() else None,
        share_small=dev.ratio(W[:, small].sum(), W.sum()),
        hinge_second_moment_ratio=dev.ratio(np.mean(W @ hinge2), hinge2.sum()),
        delta_eps=[float((log_ratio <= np.log(e)).mean()) for e in eps])
    return result


def scalar_results(rows, truths):
    stats = {}
    for m in METRICS:
        errors = {a: _mse(rows, truths, a, m) for a in rows[0]}
        for arm, e in errors.items():
            stats.setdefault(arm, {})[m] = dict(mse=e.mean(), vrf_vs_mc=_harmonic(e, errors[MC]),
                                                 primary_vrf_vs_arm=_harmonic(errors[PRIMARY], e))
    for arm, values in stats.items():
        values["ledger"] = dev.budget_ledger([r[arm] for r in rows], rows[0][arm]["n_calls_used"])
        values["abstention_rate"] = np.mean([r[arm]["abstained"] for r in rows])
    return stats


def _resample_mse(rng, estimates, references):
    """Resample entire replay vectors together, holding a common oracle per draw."""
    nr = len(estimates)
    result = np.empty((len(references), *estimates.shape[1:]))
    for start in range(0, len(result), 256):
        part = slice(start, start + 256)
        idx = rng.integers(nr, size=(len(references[part]), nr))
        diff = estimates[idx] - references[part, None, None, :]
        result[part] = np.mean(diff**2, axis=1)
    return result


def _multiplicity(rng, size):
    return rng.multinomial(BLOCKS, np.full(BLOCKS, 1/BLOCKS), size=size)


def aligned_draws(cfg, rows, truths, domain, bank, draws):
    """Paired harmonic CVaR comparisons. Sample tasks within domain."""
    rng = np.random.default_rng(seed(cfg, domain, 0, bootstrap=True))
    refs = (MC, CE, SYM)
    n = len(rows)
    indices = rng.integers(n, size=(draws, n))
    ratios = np.zeros((draws, len(refs)))
    for i, (row, truth) in enumerate(zip(rows, truths, strict=True)):
        reference = _reference(truth, bank, f"aligned_{i}", _multiplicity(rng, draws))
        draw_idx = np.where(indices == i)[0]
        values = np.stack([row[a]["cvar_99"] for a in (PRIMARY, *refs)], axis=1)
        mse = _resample_mse(rng, values[:, :, None], reference[draw_idx, 2:])[:, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            np.add.at(ratios, draw_idx, mse[:, :1] / mse[:, 1:])
        invalid = np.mean((values[:, 1:] - truth["cvar_99_true"])**2, axis=0) <= 0
        ratios[:, invalid] = np.nan
    return dict(zip(refs, (ratios / n).T, strict=True))


def _lcl(scale):
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        return None
    return float(np.quantile(1 / scale, 0.05, method="lower"))


def estimation(stats, draws):
    bounds, rotation = {}, {}
    for domain in (OPF, KF):
        for ref in (MC, CE):
            bounds[f"{domain}/{ref}"] = _lcl(draws[domain][ref])
        for m in METRICS:
            rotation[f"{domain}/{m}"] = stats[domain]["256"][AXIS][m]["primary_vrf_vs_arm"]
    bounds[f"equal_weight/{SYM}"] = _lcl((draws[OPF][SYM] + draws[KF][SYM]) / 2)
    omc = {m: stats[OPF]["256"][OMC][m]["primary_vrf_vs_arm"] for m in METRICS[1:]}
    c2 = dict(lcl95=bounds, opf_vs_omc=omc,
              secondary_opf_p_cv_vs_omc_ge_2=omc["p_cv"] is not None and omc["p_cv"] >= 2,
              passed=all(v is not None and v > 1 for v in bounds.values())
              and omc["cvar_99"] is not None and omc["cvar_99"] >= 2)
    c3 = dict(harmonic_vrf=rotation, passed=all(v is not None and v >= 2 for v in rotation.values()))
    return c2, c3


def _interval(x, q):
    radius = t.ppf(q, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return [x.mean() - radius, x.mean() + radius]


def decisions(cfg, items, banks):
    results, regrets, sensitivity = {}, {}, {}
    for domain in (OPF, KF):
        results[domain] = {}
        main = "aligned" if domain == OPF else "rs"
        for group in (main, "near_tie"):
            n = cfg["design"][domain]["counts"][group]
            rows = [items[domain, group, i]["rs"] for i in range(n)]
            panel = results[domain][group] = {}
            for name in rows[0]:
                panel[name] = dict(n_tasks=n, calls_per_policy=256, total_calls=6 * 256,
                                   **{"mean_" + key: np.mean([r[name][key] for r in rows])
                                      for key in ("regret", "tie_aware_regret", "pcs_exact", "pcs_tol")})
            if group == "near_tie":
                continue
            regrets[domain] = {a: np.array([np.mean(r[a]["regret"]) for r in rows]) for a in rows[0]}
            # Sensitivity to finite policy banks. Preserve common shocks across
            # policies and rankings, including changes in the oracle-best policy.
            rng = np.random.default_rng(seed(cfg, domain, 1, bootstrap=True))
            draws = cfg["aligned_bootstraps"]
            names = (PRIMARY, MC, OMC) if domain == OPF else (PRIMARY, MC, OMC, PAIR)
            means = np.zeros((draws, len(names)))
            for i, row in enumerate(rows):
                mult = _multiplicity(rng, draws)
                costs = banks[domain][f"{group}_{i}_costs"]
                values = np.column_stack([_bank_draws(col, mult) for col in costs.T])
                freq = np.array([np.bincount(row[a]["selected"], minlength=6) for a in names])
                means += (values - values.min(axis=1, keepdims=True)) @ (freq / freq.sum(axis=1)[:, None]).T / n
            contrasts = {a: means[:, 0] - means[:, j] for j, a in enumerate(names) if j}
            if domain == KF:
                for sign in (-1, 1):
                    contrasts[f"{sign}D-0.15M"] = sign * contrasts[OMC] - 0.15 * means[:, names.index(OMC)]
            sensitivity[domain] = {a: np.quantile(x, [0.025, 0.975]) for a, x in contrasts.items()}

    op = regrets[OPF]
    ci = {a: _interval(op[PRIMARY] - op[a], 0.975) for a in (MC, OMC)}
    desk = regrets[KF]
    D, M = desk[PRIMARY] - desk[OMC], desk[OMC]
    tost = dict(n_tasks=len(D), mean_difference=D.mean(), mean_mc=desk[MC].mean(), mean_omc=M.mean(),
                margin_reference=OMC,
                upper_plus=_interval(D - 0.15 * M, 0.95)[1],
                upper_minus=_interval(-D - 0.15 * M, 0.95)[1])
    passed = (len(D) == 48 and len(op[PRIMARY]) == 12 and all(x[1] < 0 for x in ci.values())
              and tost["upper_plus"] < 0 and tost["upper_minus"] < 0)
    return dict(passed=passed, opf_ci95=ci, kf49_tost=tost, omc_kf49_pair_intersection=results[KF]["rs"][PAIR],
                policy_bank_sensitivity_ci95=sensitivity, panels=results)


def null_result(row, truth, B, cfg, rank):
    cert, strat = row["certificate"], row["stratified"]
    n, count = len(row["abstained"]), sum(row["abstained"])
    lcl = beta.ppf(0.05, count, n - count + 1) if count else 0.0
    overlap = truth["orthogonality_frob"]
    invariant = row["pilot_invariance"]
    expected_k = list(range(H_MIN[B], 7)) if rank else []
    valid = (cert["passed"] and strat["within_analytical_bounds"]
             and cert["domain"] == strat["domain"]
             and cert["p"] == strat["p"] == truth["p_true"]
             and cert["B"] == strat["B"] == B and cert["n0"] == strat["n0"] == N0[B]
             and cert["h_min"] == strat["h_min"] == H_MIN[B]
             and strat["alpha"] == 0.10 and strat["alpha_rule"] == "fixed"
             and strat["sign_rule"] == "G_C_sqrt"
             and strat["replays_per_k"] == cfg["stratified_replays"]
             and [s["k"] for s in strat["strata"]] == expected_k
             and all(s["alpha_eff"] == 0.10 for s in strat["strata"])
             and all(0 < cert[m + "_upper"] < 1.25 and 0 <= strat["ratios"][m] < 1.25
                     and strat["ratios"][m] <= strat["analytical_upper"][m] + 1e-12 for m in METRICS))
    controls = (invariant["passed"] and invariant["mismatches"] == 0
                and (not rank or invariant["active_history"] is True) and invariant["replays"] == n
                and max(overlap, strat["orthogonality_frob"]) <= 1e-10)
    # Only the ineligible smoke fixture reduces the stratified check to four samples per stratum.
    return dict(passed=bool(controls and valid and n == 200 and lcl >= 0.95),
                rehearsal_controls_passed=bool(controls and (cert["passed"] if cfg["smoke"] else valid)),
                n_replays=n, n_abstain=count, clopper_pearson_lcl=lcl, orthogonality_frob=overlap,
                certificate=cert, stratified=strat, pilot_invariance=invariant)


def shift_result(cfg, rows, truths, domain, B, bank, draws):
    rng = np.random.default_rng(seed(cfg, domain, 2, B, bootstrap=True))
    arms = (PRIMARY, STATIC, SYM, MC)
    ratios = np.zeros((draws, 3, 3))
    point = []
    for i, (row, truth) in enumerate(zip(rows, truths, strict=True)):
        values = np.array([[row[a][m] for m in METRICS] for a in arms]).transpose(2, 0, 1)
        target = [truth["p_true"], truth["p_true"], truth["cvar_99_true"]]
        empirical = np.mean((values - target)**2, axis=0)
        ref = _reference(truth, bank, f"shift_{i}", _multiplicity(rng, draws))
        mse = _resample_mse(rng, values, ref)
        with np.errstate(invalid="ignore", divide="ignore"):
            point.append(empirical[:3] / empirical[3])
            ratios += (mse[:, :3] / mse[:, 3:]) / len(rows)
    metrics = {}
    for j, name in enumerate(METRICS):
        task_ratios = np.array(point)[:, :, j]
        per_task = {truth["task_id"]: {a: float(x) if np.isfinite(x) else None
                                      for a, x in zip(arms[:3], values, strict=True)}
                    for truth, values in zip(truths, task_ratios, strict=True)}
        defined = {k: v[PRIMARY] for k, v in per_task.items() if v[PRIMARY] is not None}
        worst = max(defined, key=defined.get, default=None)
        metric = metrics[name] = dict(
            passed=False, task_ratios=per_task, worst_task=worst, worst_ratio=defined.get(worst),
            x={a: float(v.mean()) if np.isfinite(v).all() else None
               for a, v in zip(arms[:3], task_ratios.T, strict=True)},
            u95_g=None, u975_g_minus_one=None, u975_g_minus_static=None, u975_g_minus_sym=None)
        g, s, y = ratios[:, :, j].T
        if not np.isfinite(task_ratios).all() or not np.isfinite(ratios[:, :, j]).all():
            metric["error"] = "Undefined MC denominator"
            continue
        cap = np.quantile(g, 0.95, method="higher")
        benefit, static, sym = np.quantile([g - 1, g - s, g - y], 0.975, axis=1, method="higher")
        metric.update(passed=bool(cap <= 1.25 and (benefit < 0 or (static < 0 and sym < 0))),
                      u95_g=cap, u975_g_minus_one=benefit, u975_g_minus_static=static, u975_g_minus_sym=sym)
    return dict(passed=all(m["passed"] for m in metrics.values()), metrics=metrics, bootstraps=draws,
                pilot_overhead=N0[B]/B, abstention_rate=np.mean([r[PRIMARY]["abstained"] for r in rows]))


def _accuracy(obs):
    valid = [x for x in obs if x["beats_mc"] is not None]
    result = dict(n_tasks=len(obs), n_undefined=len(obs) - len(valid))
    y = np.array([x["beats_mc"] for x in valid], dtype=bool)
    n = int(y.sum())
    for rule, prefix in (("ridge", ""), ("baseline", "baseline_")):
        predicted = np.array([x[prefix + "positive"] for x in valid], dtype=bool)
        tp, fp = int(predicted[y].sum()), int(predicted[~y].sum())
        tn, fn = len(y) - n - fp, n - tp
        recall = dev.ratio(tp, n)
        balanced = (recall + tn / (tn + fp)) / 2 if 0 < n < len(y) else None
        # For a binary score, counting ties at half credit gives exactly balanced accuracy.
        auc = balanced
        if rule == "ridge" and balanced is not None:
            ranks = rankdata([x["score"] for x in valid])
            auc = dev.ratio(ranks[y].sum() - n * (n + 1) / 2, n * (len(y) - n))
        result[rule] = dict(tp=tp, fp=fp, tn=tn, fn=fn, precision=dev.ratio(tp, tp + fp),
                            recall=recall, balanced_accuracy=balanced,
                            accuracy=dev.ratio(tp + tn, len(y)), auc=auc)
        for key in ("accuracy", "auc", "balanced_accuracy"):
            result[prefix + key] = result[rule][key]
    return result


def _predictor_report(predictions, threshold):
    def breakdown(*fields):
        subsets = {}
        for x in predictions:
            key = "/".join(x[field] for field in fields)
            subsets.setdefault(key, []).append(x)
        return {key: _accuracy(rows) for key, rows in subsets.items()}

    return dict(
        evaluated=True, refit=False, threshold=threshold, predictions=predictions,
        label_target="cvar_99_vrf_gt_1_replays_1_to_R_minus_1",
        label_scope_note="CVaR_99 transfer benefit only; does not certify probability safety.",
        pilot_hit_rate_note="Effective gate hits divided by the pilot budget. At rank zero the gate "
                            "abstains and counts zero hits even if nominal pilot losses are positive.",
        ridge_model="frozen_transfer_predictor_v22", baseline_rule="H >= h_min",
        excluding_exact_null=_accuracy([x for x in predictions if x["group"] != "exact_null"]),
        by_domain=breakdown("domain"), by_group=breakdown("group"),
        by_domain_and_group=breakdown("domain", "group"), **_accuracy(predictions))


def transfer_predictor(model, meta, items, B):
    if model is None:
        return dict(evaluated=False, refit=False, reason="No frozen predictor supplied for rehearsal")
    predictions = []
    for domain, archive in meta.items():
        for group in ("aligned", "shift", "exact_null"):
            for i, truth in enumerate(archive["truths"][group]):
                rows = items[domain, group, i]["budgets"][str(B)]
                row = rows[PRIMARY]
                features = dict(k_wishart_over_d=archive["k_wishart"] / archive["d"],
                                top_eigenvalue_gap=archive["top_eigenvalue_gap"],
                                pilot_hit_rate=row["pilot_hit_rate"][0], max_sign_margin=row["max_sign_margin"][0])
                x = np.array([features[k] for k in model["feature_names"]])
                score = expit(model["intercept"] + ((x - model["means"]) / model["stds"]) @ model["coef"])
                H = round(features["pilot_hit_rate"] * N0[B])
                errors = [np.mean((np.array(rows[a]["cvar_99"][1:]) - truth["cvar_99_true"])**2)
                          for a in (MC, PRIMARY)]
                vrf = dev.ratio(*errors)
                predictions.append(dict(
                    task_id=truth["task_id"], domain=domain, group=group, budget=B, features=features,
                    feature_replay_index=0, label_replay_range=[1, len(row["cvar_99"])],
                    vrf=vrf, beats_mc=None if vrf is None else vrf > 1, score=score,
                    positive=score >= model["threshold"], H=H, h_min=H_MIN[B],
                    baseline_positive=H >= H_MIN[B], baseline_score=int(H >= H_MIN[B])))
    return _predictor_report(predictions, model["threshold"])


_IEEE_DOMAINS = (OPF, "ieee57_dryrun", "ieee118_dryrun")


def _task_clustered_ci95(cfg, predictions, *, paired_day=False):
    """Carry all budgets together and optionally pair the IEEE tasks from each operating day."""
    tasks = {}
    for i, x in enumerate(predictions):
        tasks.setdefault((x["domain"], x["group"], x["task_id"]), []).append(i)
    if not tasks or any([predictions[i]["budget"] for i in rows] != list(BUDGETS)
                        for rows in tasks.values()):
        raise ValueError("Expected exactly one prediction per task and budget")
    clusters = {}
    for (domain, group, task_id), rows in tasks.items():
        key = (domain, group, task_id)
        if paired_day and domain in _IEEE_DOMAINS and group in ("aligned", "shift"):
            day = re.search(r"-(\d+)$", task_id)
            if day is None:
                raise ValueError(f"Missing IEEE operating-day index in {task_id}")
            key = (domain, "day", int(day[1]))
        clusters.setdefault(key, []).extend(rows)
    draws, n = cfg["aligned_bootstraps"], len(clusters)
    # A paired day has six observations, other clusters only three. Mask padding in every statistic.
    indices = np.full((n, max(map(len, clusters.values()))), -1, dtype=int)
    for i, key in enumerate(sorted(clusters)):
        indices[i, :len(clusters[key])] = clusters[key]
    rng = np.random.default_rng(seed(cfg, OPF, 9, bootstrap=True))
    sampled = indices[rng.integers(n, size=(draws, n))].reshape(draws, -1)
    valid = (sampled >= 0) & np.array([x["beats_mc"] is not None for x in predictions])[sampled]
    y = valid & np.array([x["beats_mc"] for x in predictions], dtype=bool)[sampled]
    total, pos = valid.sum(axis=1), y.sum(axis=1)
    pairs = pos * (total - pos)
    result = dict(n_clusters=n, n_draws=draws, n_valid_accuracy=int((total > 0).sum()),
                  n_valid_auc=int((pairs > 0).sum()))

    def interval(numerator, denominator):
        keep = denominator > 0
        if not keep.any():
            return None
        return np.quantile(numerator[keep] / denominator[keep], [0.025, 0.975]).tolist()

    for rule, prefix in (("ridge", ""), ("baseline", "baseline_")):
        predicted = np.array([x[prefix + "positive"] for x in predictions])[sampled]
        scores = np.array([x[prefix + "score"] for x in predictions])[sampled]
        correct = (valid & (predicted == y)).sum(axis=1)
        # Leave undefined labels out of ranks and single-class draws out of AUC intervals.
        ranks = rankdata(np.where(valid, scores, np.inf), axis=1)
        wins = (ranks * y).sum(axis=1) - pos * (pos + 1) / 2
        result[rule] = dict(accuracy=interval(correct, total), auc=interval(wins, pairs))
    return result


def pooled_transfer_predictor(cfg, reports):
    budgets = [reports[str(B)] for B in BUDGETS]
    if not all(r["evaluated"] and not r["refit"] for r in budgets):
        return dict(evaluated=False, refit=any(r["refit"] for r in budgets),
                    reason="Frozen predictions unavailable for one or more budgets")
    predictions = [x for r in budgets for x in r["predictions"]]
    pooled = _predictor_report(predictions, budgets[0]["threshold"])
    pooled["task_clustered_bootstrap_ci95"] = _task_clustered_ci95(cfg, predictions)
    pooled["paired_day_clustered_bootstrap_ci95"] = _task_clustered_ci95(cfg, predictions, paired_day=True)
    errors = []
    for x in predictions:
        if x["domain"] not in _IEEE_DOMAINS or x["group"] != "shift":
            continue
        label = x["beats_mc"]
        if label is None or x["positive"] == x["baseline_positive"] == label:
            continue
        error = "false_negative" if label else "false_positive"
        errors.append(dict(domain=x["domain"], group=x["group"], task_id=x["task_id"], budget=x["budget"],
                           vrf=x["vrf"], score=x["score"], H=x["H"], beats_mc=label,
                           ridge_positive=x["positive"], baseline_positive=x["baseline_positive"],
                           ridge_error=error if x["positive"] != label else None,
                           baseline_error=error if x["baseline_positive"] != label else None))
    pooled["partial_overlap_errors"] = errors
    return pooled


def _predictors_complete(predictor, cfg=None):
    return domains.predictors_complete(predictor, cfg)


def _nulls_complete(nulls, meta):
    expected = set()
    for domain in (OPF, KF):
        if meta is None:
            # Without archives, at least require identical IDs at every budget.
            prefix = f"{domain}/{BUDGETS[0]}/"
            ids = {k[len(prefix):] for k in nulls if k.startswith(prefix)}
        else:
            truths = meta.get(domain, {}).get("truths", {}).get("exact_null", [])
            if len(truths) != 3:
                return False
            ids = {x.get("task_id") for x in truths}
        if len(ids) != 3 or not all(isinstance(i, str) and i for i in ids):
            return False
        expected.update(f"{domain}/{B}/{i}" for i in ids for B in BUDGETS)
    return set(nulls) == expected


def _scorecards(cfg, cells, stats, draws, c4, nulls, shifts, predictor, meta=None):
    """Score each registered hypothesis once from the same comparisons and bootstrap draws."""
    c1, original_c1 = _integrity_cards(cells)
    c2, c3 = estimation(stats, draws)
    original_c2 = dict(c2, passed=c2["passed"] and c2["secondary_opf_p_cv_vs_omc_ge_2"])

    binding, secondary = {}, {}
    for key, shift in shifts.items():
        for name, metric in shift.get("metrics", {}).items():
            subset = secondary if key.startswith(OPF + "/") and name in METRICS[:2] else binding
            subset[f"{key}/{name}"] = metric
    controls = (_nulls_complete(nulls, meta) and all(c.get("passed") is True for c in nulls.values())
                and set(shifts) == CELL_KEYS and all(set(x.get("metrics", {})) == set(METRICS) for x in shifts.values())
                and len(binding) == 12 and len(secondary) == 6 and _predictors_complete(predictor, cfg))
    passed = controls and all(m.get("passed") is True for m in binding.values())
    common = dict(exact_null=nulls, empirical_shift=shifts, transfer_predictor=predictor)
    c5 = dict(common, passed=passed, binding_shift_cells=sorted(binding), secondary_opf_prob_shift=secondary)
    original_c5 = dict(common, passed=passed and all(m.get("passed") is True for m in secondary.values()))

    def card(version, binding, **endpoints):
        return dict(protocol_version=version, binding=binding, endpoints=endpoints,
                    all_passed=all(e["passed"] for e in endpoints.values()))

    amended = card(domains.CONFIRM_VERSION, True, C1=c1, C2=c2, C3=c3, C4=c4, C5=c5)
    original = card("confirm_v1.0", False, C1=original_c1, C2=original_c2, C3=c3, C4=c4, C5=original_c5)
    return dict(protocol_version=amended["protocol_version"], endpoints=amended["endpoints"],
                confirm_v1_1_scorecard=amended, confirm_v1_0_original_scorecard=original,
                all_passed=not cfg["dry_run_dev"] and amended["all_passed"])


def reduce_results(cfg, meta, items, banks, *, batch=None, shard_sha256=None):
    cells, stats, draws, nulls, shifts = {}, {}, {}, {}, {}
    breakdown, worst, weights = {}, {}, {}
    leakage = {"aligned": {}, "shift": {}}
    for domain, archive in meta.items():
        truths = archive["truths"]
        stats[domain], breakdown[domain], worst[domain] = {}, {}, {}
        for B in BUDGETS:
            panels = {g: [items[domain, g, i]["budgets"][str(B)] for i in range(len(truths[g]))]
                      for g in SCALAR_GROUPS}
            key = f"{domain}/{B}"
            diagnostics = {g: _weight_diagnostics(panels[g], truths[g], domain) for g in SCALAR_GROUPS}
            weights.update({f"{domain}/{g}/{B}": report for g, report in diagnostics.items()})
            rows = panels["aligned"]
            cells[key] = integrity(rows, truths["aligned"], diagnostics)
            stats[domain][str(B)] = scalar_results(rows, truths["aligned"])
            aligned, worst[domain][str(B)] = _task_breakdown(rows, truths["aligned"])
            breakdown[domain][str(B)] = aligned
            if B == 256:
                draws[domain] = aligned_draws(cfg, rows, truths["aligned"], domain, banks[domain],
                                              cfg["aligned_bootstraps"])
            for r, x in zip(panels["exact_null"], truths["exact_null"], strict=True):
                nulls[key + "/" + x["task_id"]] = null_result(r[PRIMARY], x, B, cfg, archive["k_wishart"])
            shifted = panels["shift"]
            shifts[key] = shift_result(cfg, shifted, truths["shift"], domain, B, banks[domain],
                                       cfg["shift_bootstraps"])
            if domain == OPF:
                for group, group_rows in (("aligned", rows), ("shift", shifted)):
                    tasks = aligned if group == "aligned" else _task_breakdown(shifted, truths[group])[0]
                    leakage[group][str(B)] = {
                        x["task_id"]: _hit_leakage(banks[domain], f"{group}_{i}", x, group_rows[i][PRIMARY],
                                                   B, tasks[x["task_id"]])
                        for i, x in enumerate(truths[group])}
    predictor = {str(B): transfer_predictor(cfg["predictor"], meta, items, B) for B in BUDGETS}
    predictor["pooled"] = pooled_transfer_predictor(cfg, predictor)
    scores = _scorecards(cfg, cells, stats, draws, decisions(cfg, items, banks), nulls, shifts, predictor, meta)
    # A rehearsal tests the pipeline and its deterministic invariants. In
    # particular eight smoke replays cannot certify a 95% abstention floor.
    rehearsal = dict(
        complete_panels=set(cells) == set(shifts) == CELL_KEYS and _nulls_complete(nulls, meta),
        replay_bracket=set(cells) == CELL_KEYS and all(map(_bracket_passed, cells.values())),
        exact_controls=all(x["rehearsal_controls_passed"] for x in nulls.values()),
        predictor_applied=_predictors_complete(predictor, cfg),
        mean_weight_identity=len(weights) == 18 and all(w["passed"] for w in weights.values()),
        ieee_leakage_diagnostics=all(
            len(reports[str(B)]) == cfg["design"][OPF]["counts"][group]
            for group, reports in leakage.items() for B in BUDGETS),
        dual_scorecards_present=all(set(scores[name]["endpoints"]) == {"C1", "C2", "C3", "C4", "C5"}
                                    for name in ("confirm_v1_1_scorecard", "confirm_v1_0_original_scorecard")),
    )
    summary = dict(
        scores, config=cfg, prepared_archives=meta, aligned_results=stats, batch=batch, shard_sha256=shard_sha256,
        weight_identity_diagnostics=weights,
        ieee_leakage_diagnostics=leakage, aligned_task_breakdown=breakdown, worst_tasks=worst,
        frozen_predictor_sha256=cfg["frozen_predictor_sha256"], confirm_manifest_sha256=cfg["manifest_sha256"],
        primary_arm=PRIMARY,
        dry_run_dev_passed=cfg["dry_run_dev"] and all(rehearsal.values()),
        rehearsal_checks=rehearsal if cfg["dry_run_dev"] else None,
        inference="Conditional on the fitted archive. Paired task and replay bootstrap for aligned CVaR, "
                  "fixed tasks for shifts. Oracle resampling uses eight shared blocks per task. "
                  "Lower and upper percentiles round outwards. Decision tests use paired task means.",
    )
    # Verify the same JSON values (including NumPy scalars and arrays) seen at live unlock.
    summary = json.loads(json.dumps(summary, default=dev.json_value, allow_nan=False))
    summary["rehearsal_eligible_for_live_unlock"] = domains.rehearsal_eligible(summary)
    return summary


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _binding(args, cfg):
    return dict(execute_sealed=True, v22_summary_sha256=cfg["release_sha256"],
                v22_original_all_passed=cfg["v22_original_all_passed"],
                confirm_v1_0_manifest_sha256=cfg["confirm_v1_0_manifest_sha256"],
                confirm_v1_1_manifest_sha256=cfg["confirm_v1_1_manifest_sha256"],
                prior_failed_receipt_sha256=cfg["prior_failed_receipt_sha256"],
                round4_ruling_delta_sha256=cfg["round4_ruling_delta_sha256"],
                rehearsal_seeds=cfg["rehearsal_seeds"],
                frozen_predictor_sha256=cfg["frozen_predictor_sha256"],
                dry_run_summary_sha256=cfg["dry_run_summary_sha256"],
                confirm_manifest_sha256=cfg["manifest_sha256"], output_dir=str(args.output_dir.resolve()),
                seeds=cfg["seeds"], code_sha=cfg["code_sha"], config_sha256=_digest(cfg))


def _active_record(args, cfg):
    record = domains._read_document(args.reservation_registry, "sealed reservation")
    if record.get("state") == "completed":
        raise PermissionError("The single sealed confirmation has already completed")
    if record.get("state") == "failed_terminal":
        raise PermissionError("The sealed confirmation is permanently closed (failed_terminal)")
    if (record.get("state") not in ("preparing", "sharding", "running_prepare", "running_shard",
                                    "running_reduce", "interrupted_infra")
            or any(record.get(k) != v for k, v in _binding(args, cfg).items())):
        raise PermissionError("Incompatible sealed confirmation reservation")
    return record


def _reservation(args, cfg):
    """Reserve once, before issuing a receipt. Never recreate a missing retry record."""
    path = args.reservation_registry
    if path.is_symlink() or path.with_suffix(".lock").is_symlink():
        raise PermissionError("Symlinked reservation registry or lock")
    with dev.locked(path.with_suffix(".lock")):
        if path.exists():
            record = _active_record(args, cfg)
            if not args.infrastructure_retry and (args.stage in (None, "prepare")
                                                  or record["state"] == "interrupted_infra"):
                raise PermissionError("Incomplete live work requires --infrastructure-retry INCIDENT")
            return record
        if args.infrastructure_retry or args.stage not in (None, "prepare"):
            raise PermissionError("No existing sealed preparation reservation")
        if any((args.output_dir / name).exists() for name in ("prepared.json", "confirmation_summary.json")):
            raise PermissionError("Use a dedicated output directory for the single sealed run")
        record = dict(_binding(args, cfg), state="preparing", pending=[], finished={}, incidents=[])
        _atomic_write_json(path, record)
        return record


@contextmanager
def _stage(args, cfg, stage, output):
    """Keep a persistent stage ledger without serializing the shard computations."""
    publication = {}
    if args.dry_run_dev:
        yield publication
        return
    registry = args.reservation_registry
    lock = registry.with_suffix(".lock")
    ready = "preparing" if stage == "prepare" else "sharding"
    running = "running_shard" if stage.startswith("shard_") else f"running_{stage}"
    with dev.locked(lock):
        record = _active_record(args, cfg)
        current = record["state"]
        if current == "interrupted_infra":
            if stage not in record["pending"]:
                raise PermissionError("Retry the interrupted stage before starting new work")
            current = record.get("resume_state")
        if stage in record["finished"] or current not in (ready, running):
            raise PermissionError(f"Invalid or completed sealed stage {stage}")
        if stage == "reduce" and (record["pending"] not in ([], ["reduce"]) or
                any(f"shard_{i:04d}" not in record["finished"] for i in range(args.num_shards))):
            raise PermissionError("All reserved shards must finish before reduction")
        # A killed process may leave its stage pending in the running phase
        # without ever reaching the interrupted_infra handler.
        if stage in record["pending"]:
            if current != running or not args.infrastructure_retry:
                raise PermissionError("Incomplete live stage requires --infrastructure-retry INCIDENT")
            _validate_incident(args.infrastructure_retry)
            record["incidents"].append(dict(stage=stage, incident=args.infrastructure_retry))
            args.infrastructure_retry = None
        elif args.infrastructure_retry:
            if stage == "prepare" and current == "preparing" and not record["pending"]:
                _validate_incident(args.infrastructure_retry)
                record["incidents"].append(dict(stage=stage, incident=args.infrastructure_retry))
                record["pending"].append(stage)
                args.infrastructure_retry = None
            else:
                raise PermissionError("Cannot retry an unstarted sealed stage")
        elif output.exists():
            raise PermissionError("Unexpected output for an unstarted sealed stage")
        else:
            record["pending"].append(stage)
        record.pop("resume_state", None)
        record["state"] = running
        _atomic_write_json(registry, record)
    try:
        yield publication
        digest = publication["sha256"]
    except BaseException as exc:
        with dev.locked(lock):
            record = _active_record(args, cfg)
            if (isinstance(exc, (OSError, MemoryError, KeyboardInterrupt))
                    and not isinstance(exc, (PermissionError, FileNotFoundError))):
                record.update(state="interrupted_infra", resume_state=running, exception_type=type(exc).__name__)
            else:
                record["pending"].remove(stage)
                record.pop("resume_state", None)
                record.update(state="failed_terminal", failure=dict(
                    stage=stage, exception=type(exc).__name__, message=str(exc)))
            _atomic_write_json(registry, record)
        raise
    with dev.locked(lock):
        record = _active_record(args, cfg)
        record["pending"].remove(stage)
        record["finished"][stage] = digest
        if stage == "reduce":
            record["state"] = "completed"
        elif not record["pending"]:
            record["state"] = "sharding"
        _atomic_write_json(registry, record)


def _checked_preparation(info, cfg, domains_needed=None, *, expected_sha256=None, bank_files=None):
    data = info.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise PermissionError("Sealed preparation is already frozen")
    prepared = json.loads(data)
    if prepared["config"] != cfg:
        raise ValueError("Incompatible preparation, code, settings or predictor")
    for domain in (OPF, KF) if domains_needed is None else domains_needed:
        if bank_files is None:
            digest = dev.file_sha256(info.parent / f"{domain}.npz")
        else:
            handle = bank_files[domain]
            digest = kf._stream_sha256(handle)
            handle.seek(0)
        if digest != prepared["domains"][domain]["sha256"]:
            raise ValueError(f"Prepared data SHA-256 mismatch for {domain}")
    return prepared


def _prepare(args, cfg):
    folder = args.output_dir
    info = folder / "prepared.json"
    with dev.locked(folder / ".prepare.lock"), _stage(args, cfg, "prepare", info) as publication:
        if not info.exists() or not args.dry_run_dev:
            receipt = None
            if not args.dry_run_dev:
                receipt = domains.verify_confirmation_unlock(
                    args.v22_summary, args.frozen_predictor, dry_run_summary_path=args.dry_run_summary,
                    reservation_path=args.reservation_registry)
            options = dict(dry_run_dev=args.dry_run_dev, unlock_receipt=receipt)
            grid = domains.load_pglib_confirmation_case(args.dry_run_opf_case or domains.CASE300_PATH, **options)
            data = domains.load_kf49_confirmation(use_fixture=args.use_kf49_fixture, **options)
            meta = {d: prepare_domain(cfg, d, x, folder / f"{d}.npz") for d, x in ((OPF, grid), (KF, data))}
            digest = _atomic_write_json(info, dict(config=cfg, domains=meta))
        else:
            digest = dev.file_sha256(info)
        _checked_preparation(info, cfg, expected_sha256=digest)
        publication["sha256"] = digest
        return digest


@contextmanager
def _prepared_banks(folder, cfg, expected_sha256, domains_needed):
    """Keep the authenticated file descriptors open through all NumPy reads."""
    with ExitStack() as stack:
        files = {d: stack.enter_context((folder / f"{d}.npz").open("rb")) for d in sorted(domains_needed)}
        prepared = _checked_preparation(folder / "prepared.json", cfg, domains_needed,
                                        expected_sha256=expected_sha256, bank_files=files)
        banks = {d: stack.enter_context(np.load(handle, allow_pickle=False)) for d, handle in files.items()}
        yield prepared["domains"], _digest(prepared), banks


def main(argv=None):
    args = parse_args(argv)
    predictor, evidence = _predictor(args)
    cfg = configuration(args, predictor, evidence)
    folder = args.output_dir
    output = folder / "confirmation_summary.json"
    live = not args.dry_run_dev
    finished = _reservation(args, cfg)["finished"] if live else {}
    if args.stage in (None, "prepare") and "prepare" not in finished:
        finished["prepare"] = _prepare(args, cfg)
    elif args.stage == "prepare":
        raise PermissionError("Sealed preparation is already frozen")
    if args.stage == "prepare":
        return
    if live and not domains._valid_digest(finished.get("prepare")):
        raise PermissionError("Missing sealed preparation digest")
    if not live and not (folder / "prepared.json").exists():
        raise FileNotFoundError("Run --stage prepare first")
    work = plan(cfg)
    paths = [folder / f"shard_{i:04d}.json" for i in range(args.num_shards)]
    if args.stage in (None, "shard"):
        index = args.shard_index
        path = paths[index]
        keys = work[index::args.num_shards]
        needed = {key[0] for key in keys} if args.stage == "shard" else {OPF, KF}
        with dev.locked(path.with_suffix(".lock")):
            if live and path.stem in finished:
                if args.stage == "shard":
                    raise PermissionError("Sealed shard is already frozen")
            else:
                with _stage(args, cfg, path.stem, path) as publication, \
                        _prepared_banks(folder, cfg, finished.get("prepare"), needed) as (meta, batch, banks):
                    written = None
                    if not path.exists() or live:
                        items = run_shard(banks, cfg, meta, keys)
                        written = _atomic_write_json(path, dict(index=index, batch=batch, items=items))
                    _, digest = read_shard(path, batch, index, keys, cfg, meta)
                    if written is not None and digest != written:
                        raise ValueError("Published shard changed before validation")
                    publication["sha256"] = digest
        if args.stage == "shard":
            return
    with dev.locked(folder / ".reduce.lock"), _stage(args, cfg, "reduce", output) as publication, \
            _prepared_banks(folder, cfg, finished.get("prepare"), (OPF, KF)) as (meta, batch, banks):
        blocks, hashes = [], {}
        for index, path in enumerate(paths):
            parsed, digest = read_shard(path, batch, index, work[index::args.num_shards], cfg, meta)
            blocks.extend(parsed.values())
            hashes[path.name] = digest
        if live:
            finished = _active_record(args, cfg)["finished"]
            if any(finished.get(p.stem) != hashes[p.name] for p in paths):
                raise ValueError("Sealed shard differs from reservation")
        items = merge_replay_blocks(blocks, cfg)
        if output.exists():
            previous = dev.read_json(output)
            if previous.get("batch") != batch or previous.get("shard_sha256") != hashes:
                raise ValueError("Incompatible summary or changed shards")
            if not live:
                return
        # A crash can leave a published summary without a finished digest. Rebuild
        # every scientific field from the authenticated inputs before finalization.
        summary = reduce_results(cfg, meta, items, banks, batch=batch, shard_sha256=hashes)
        publication["sha256"] = _atomic_write_json(output, summary)


if __name__ == "__main__":
    main()
