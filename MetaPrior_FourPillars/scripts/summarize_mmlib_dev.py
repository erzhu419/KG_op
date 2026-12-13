"""Summarize checksummed dev shards with class and DAG-component clustering."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy.optimize import brentq
from scipy.stats import nct, t

from metaprior_mmlib import dev_gate
from metaprior_mmlib.categorical_transfer import COLD, METHODS
from metaprior_mmlib.controls import HORIZONS, PENALTIES, amortized_budget, lock_penalties
from metaprior_mmlib.dev_gate import INVARIANT, REGIMES, SOURCE_DEPTHS, atomic_write, read_shard
from metaprior_mmlib.manifest import DEFAULT_OUT, dev_templates, guard

CONTROLS = ("FullBudgetCold", "DirectSAA", "DirectAdaptiveRace", "QuantileRegression",
            "DirectESRegression", "NominalSchedule")
N_CONFIRM = 78
N_CONFIRM_COMPONENTS = 25
JOINT_POWER = .80
JOINT_TARGET = 1 - (1 - JOINT_POWER)/17
BOOTSTRAPS = 10000
ES_OBJECTIVE = (
    "DirectESRegression selects its penalty by squared error against the cross-fitted "
    "Rockafellar–Uryasev pseudo-response ẑ(x) + 20(T − ẑ(x))₊. Under quantile "
    "misspecification this surrogate differs from population CVaR squared error."
)
GRID_CROSSING = (
    "An empirical dev-grid crossing is the first tested advance-menu horizon with "
    "nonpositive class-average conservative difference. These noisy race comparisons "
    "can be nonmonotone and do not establish the Proposition 2 frontier."
)
DELAYED_MENU = (
    "Offline capacity expires before the menu is revealed and cannot finance later calls "
    "or simulate the target menu. The race has only the online budget B_t = 4096 − 12B_s "
    "for any horizon. Its draws coincide with the sunk-archive race at H = ∞, so these "
    "estimates reuse that decision. Economic payback also depends on the offline price."
)


PROVENANCE = ("git_commit", "git_dirty", "mmlib_source_digest", "numpy_version",
              "scipy_version", "scheduler_backend", "compiler_version", "cpu_identifier")
LOCK = ("penalties", "tuning", "timing", "timing_cap_ms", "lock_digest")
CONFIG = ("mode", "smoke", "seed", "producer", *PROVENANCE, *LOCK)
DATA_ERRORS = (KeyError, TypeError, ValueError, IndexError, OverflowError, AttributeError,
               PermissionError)


def _design(smoke, mode):
    if smoke:
        budgets, regimes, rs, rt = (256,), (0,), (16,), (8,)
    else:
        budgets, regimes, rs = tuple(INVARIANT), range(len(REGIMES)), SOURCE_DEPTHS
        rt = (4,) if mode == "fast_gate" else (2, 4, 8)
    policies = {*CONTROLS, *METHODS, "Primary", "KnownScale", "IncrementalCold",
                "TimedPrimary", "TimedRace", "OracleMomentDiagnostic", "PrecedenceCP",
                "BalancedDesign", *(f"Race_H{h}" for h in HORIZONS),
                *(f"Depth_{s}_{r}" for s in rs for r in rt)}
    return budgets, regimes, rs, policies


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _check_lock(row, filenames, reasons):
    """Validate the shared lock once. Every shard must carry this exact lock."""
    tuning, timing, cap = row["tuning"], row["timing"], row["timing_cap_ms"]
    n = tuning["templates"]
    if (tuning["filenames"] != filenames or timing["filenames"] != filenames
            or n != len(filenames) or tuning["classes"] != 30 or timing["templates"] != n):
        reasons.add("penalty and timing locks require all 150 dev templates and 30 classes")
    regimes = 1 if row["smoke"] else len(REGIMES)
    if (tuning["namespace"] != "dev_penalty_tune"
            or tuning["calls"] != n * regimes * 3584):
        reasons.add("invalid dev_penalty_tune namespace or tuning calls")
    if row["penalties"] != lock_penalties([tuning["losses"]]):
        reasons.add("penalties disagree with development losses")
    samples = n * regimes * (1 if row["smoke"] else len(INVARIANT))
    ms, setup = timing["primary_ms"], timing["primary_specific_setup_ms"]
    common = timing["common_preprocessing_ms"]
    if (timing["namespace"] != "dev_timing_calibration" or timing["samples"] != samples
            or timing["calls"] != samples * 4096 or timing["warmup_calls"] != n * 4096
            or len(timing["preprocessing_seconds"]) != n
            or len(common) != n or any(not _finite(x) or not _finite(seconds)
                                       or x < 0 or x != 1000 * seconds
                                       for x, seconds in zip(common, timing["preprocessing_seconds"]))
            or len(setup) != samples or any(not _finite(x) or not 0 <= x <= total
                                            for x, total in zip(setup, ms))
            or len(ms) != samples or any(not _finite(x) or x <= 0 for x in ms)):
        reasons.add("invalid independent timing calibration samples or calls")
    if (type(cap) is not int or cap <= 0 or not ms
            or cap != math.ceil(np.percentile(ms, 95))):
        reasons.add("timing_cap_ms must be positive and equal the rounded-up calibration p95")
    if row["lock_digest"] != dev_gate.lock_digest(row["penalties"], tuning, timing, cap):
        reasons.add("lock_digest mismatch")


def _check_timed(name, p, nominal, bs, cap_ms, label, reasons):
    if type(p.get("cap_ms")) is not int or p["cap_ms"] != cap_ms or cap_ms <= 0:
        reasons.add(f"{label} cap_ms differs from positive locked timing_cap_ms")
    elapsed, valid, calls = p["elapsed_ms"], p["valid_elapsed_ms"], p["paid_calls"]
    if not _finite(elapsed) or elapsed <= 0:
        reasons.add(f"{label} invalid elapsed time")
        return
    if not _finite(p["elapsed_seconds"]) or elapsed != 1000 * p["elapsed_seconds"]:
        reasons.add(f"{label} elapsed_ms disagrees with elapsed_seconds")
    if p["fallback"]:
        if p["choice"] != nominal:
            reasons.add(f"{label} fallback must select NominalSchedule")
        max_calls = 4096 if name == "TimedPrimary" else float("inf")
        if calls < 0 or calls > max_calls or valid is not None:
            limit_desc = "0..4096" if name == "TimedPrimary" else "nonnegative"
            reasons.add(f"{label} fallback requires {limit_desc} paid_calls and no valid result")
        # A race cannot start stage two if even its first 64-action round
        # failed to finish by the half-cap cutoff (including generator setup).
        no_round = (name == "TimedRace" and p.get("fallback_reason") == "no_complete_first_round"
                    and p["finalists_seconds"] is None and p["result_seconds"] is None
                    and calls in (0, 64) and elapsed >= cap_ms / 2)
        if elapsed < cap_ms and not no_round:
            reasons.add(f"{label} premature fallback (elapsed_ms={elapsed} < cap_ms={cap_ms})")
    elif not _finite(valid) or not 0 < valid < cap_ms or valid > elapsed:
        reasons.add(f"{label} invalid or late valid_elapsed_ms")

    if name == "TimedPrimary":
        setup = p["primary_specific_setup_ms"]
        if not _finite(setup) or not 0 <= setup <= elapsed:
            reasons.add(f"{label} primary_specific_setup_ms outside elapsed time")
        elif setup >= cap_ms and (calls != 0 or elapsed != setup):
            reasons.add(f"{label} setup exhausted the cap before any paid calls")
        # There are 12 whole source batches, one target batch and one ranking batch.
        if (p["fallback"] and calls not in (3584, 4096)
                and not (bs > 0 and 0 <= calls <= 12*bs and calls % bs == 0)):
            reasons.add(f"{label} unreachable fallback paid_calls")
        if not p["fallback"] and calls != 4096:
            reasons.add(f"{label} invalid primary call count")
        if not p["fallback"] and valid != elapsed:
            reasons.add(f"{label} primary result time must equal elapsed_ms")
    else:
        # Extra batches can return late. Check when the retained result was ready.
        finalists, result = p["finalists_seconds"], p["result_seconds"]
        if ((finalists is None and calls not in (0, 64))
                or (finalists is not None and (calls < 64 or calls % 8))
                or (p["fallback"] and calls % 64 not in (0, 8))
                or (not p["fallback"] and calls < 72)):
            reasons.add(f"{label} incomplete race rounds")
        if (finalists is not None or not p["fallback"]) and (
                not _finite(finalists) or not 0 < 1000 * finalists < cap_ms/2
                or 1000 * finalists > elapsed):
            reasons.add(f"{label} invalid or late finalists_seconds")
        if p["fallback"]:
            if result is not None:
                reasons.add(f"{label} fallback has a race result")
        elif (not _finite(result) or valid != 1000 * result
              or (_finite(finalists) and result < finalists)):
            reasons.add(f"{label} invalid or late result_seconds")


def _check_contrast(candidate, rival, contrast, label, reasons):
    if candidate == rival:
        for key in ("conservative", "ordinary"):
            value = contrast[key]
            if not _finite(value) or abs(value) > 1e-12:
                reasons.add(f"{label} identical choices ({candidate}) require zero {key} "
                            f"contrast within 1e-12, got {value}")


def _check_decision(row, decision, policies, primary, reasons):
    b, r = decision["bs"], decision["regime"]
    where = f"{row['filename']} B_s={b} regime={r}"
    if type(b) is not int or type(r) is not int:
        reasons.add(f"{where} invalid budget or regime")
    if type(decision["wall_cap_ms"]) is not int or decision["wall_cap_ms"] != row["timing_cap_ms"]:
        reasons.add(f"{where} wall_cap_ms differs from locked timing_cap_ms")
    if decision["timed_order"] != dev_gate.timed_order(row["sha256"], row["seed"], r, b):
        reasons.add(f"{where} timed_order differs from seeded randomized order")
    observed = decision["policies"]
    if set(observed) != policies:
        reasons.add(f"{where} missing policies {sorted(policies - set(observed))}, "
                    f"unexpected policies {sorted(set(observed) - policies)}")
    # Nominal and precedence consume no paid paths. All 4096 remain unused.
    charges = dict(NominalSchedule=0, PrecedenceCP=0, OracleMomentDiagnostic=0,
                   IncrementalCold=4096-12*b)
    charges[COLD] = 4096-12*b
    for h in HORIZONS:
        # The race discards any remainder smaller than one finalist round.
        charges[f"Race_H{h}"] = amortized_budget(b, h) // 8 * 8
    for name, p in observed.items():
        label = f"{where} {name}"
        if (type(p["calls"]) is not int or p["calls"] < 0 or type(p["paid_calls"]) is not int
                or p["calls"] != p["paid_calls"]):
            reasons.add(f"{label} invalid calls or paid_calls mismatch")
        if (type(p["choice"]) is not int or not 0 <= p["choice"] < (
                len(row["truth_rows"]) if name == "PrecedenceCP" else 64)
                or type(p["fallback"]) is not bool
                or not all(_finite(p[k]) for k in ("conservative", "ordinary", "cvar", "congestion"))):
            reasons.add(f"{label} invalid choice, fallback or nonfinite estimate")
        candidate = dev_gate.contrast_candidate(name)
        _check_contrast(observed[candidate]["choice"], p["choice"], p,
                        f"{label} vs {candidate}", reasons)
        if name in ("TimedPrimary", "TimedRace"):
            _check_timed(name, p, observed["NominalSchedule"]["choice"], b,
                         row["timing_cap_ms"], label, reasons)
        elif p["calls"] != charges.get(name, 4096) or p["fallback"]:
            reasons.add(f"{label} expected {charges.get(name, 4096)} paid_calls without fallback")
    shares = decision["share_contrasts"]
    if set(shares) != {str(k) for k in primary[r] if k != b}:
        reasons.add(f"{where} invalid share_contrasts grid")
    for other, contrast in shares.items():
        _check_contrast(primary[r][b], primary[r][int(other)], contrast,
                        f"{where} share_contrasts vs B_s={other}", reasons)


def validate_full_gate_eligibility(shards):
    """Check every dev identity and cell before allowing any joint decision."""
    expected = sorted(r["filename"] for r in dev_templates())
    current = dev_gate.producer_provenance()
    reasons, seen = set(), set()
    first, fast, incomplete = None, False, False
    full_depths = {f"Depth_{s}_{r}" for s in SOURCE_DEPTHS for r in (2, 4, 8)}
    for index, row in enumerate(shards):
        where = f"shard {index}"
        try:
            # Guard first. Never examine choices of an unverified template.
            if not isinstance(row, dict):
                raise ValueError("expected a JSON record")
            pinned = guard(row)
            where = pinned["filename"]
            if any(row[k] != pinned[k] or type(row[k]) is not type(pinned[k]) for k in
                   ("filename", "class_id", "dag_component_id", "split", "sha256")):
                raise ValueError("incomplete or mismatched dev identity")
            if where in seen:
                reasons.add(f"duplicate template {where}")
            seen.add(where)
            if row.get("mode") == "fast_gate":
                fast = incomplete = True
                reasons.add("fast_gate_diagnostic_only")
            elif row.get("mode") != "full_45cell":
                reasons.add(f"{where} mode must be full_45cell")
            if row.get("smoke") is not False:
                reasons.add("smoke_diagnostic_only")
                incomplete = True
            if type(row.get("seed")) is not int:
                reasons.add(f"{where} invalid run seed")
            if type(row.get("timing_cap_ms")) is not int or row["timing_cap_ms"] <= 0:
                reasons.add(f"{where} invalid timing_cap_ms")
            if first is None:
                first = row
                try:
                    _check_lock(row, expected, reasons)
                except DATA_ERRORS as e:
                    reasons.add(f"invalid or missing development lock ({e})")
            for key in CONFIG:
                if key not in row or row[key] != first.get(key):
                    reasons.add(f"{where} missing or mixed {key}")
            if row.get("git_dirty") is not False:
                reasons.add(f"{where} git_dirty must be False")
            for key in ("git_commit", "git_dirty", "mmlib_source_digest",
                        "numpy_version", "scipy_version"):
                if row.get(key) != current[key] or type(row.get(key)) is not type(current[key]):
                    reasons.add(f"{where} missing or stale {key}")
            if row.get("producer") != current["mmlib_source_digest"]:
                reasons.add(f"{where} stale producer digest")
            if row.get("scheduler_backend") != "c_compiled":
                reasons.add(f"{where} scheduler_backend must be c_compiled")
            for key in ("cpu_identifier", "compiler_version", "git_commit"):
                if not isinstance(row.get(key), str) or row[key].strip().lower() in ("", "unknown"):
                    reasons.add(f"{where} invalid {key}")
            for key, required in dict(n_pool=2048, n_menu=64, truth_size=4096,
                                      truth_panel_size=4096, oracle_selection_panel_size=4096,
                                      oracle_namespace="oracle_selection_panel").items():
                if row.get(key) != required or type(row.get(key)) is not type(required):
                    reasons.add(f"{where} requires {key}={required}")
            if not _finite(row.get("D")) or row["D"] <= 0:
                reasons.add(f"{where} requires D > 0")
            common = row["common_preprocessing_ms"]
            if (not _finite(common) or common < 0 or not _finite(row["preprocessing_seconds"])
                    or common != 1000 * row["preprocessing_seconds"]):
                reasons.add(f"{where} invalid common_preprocessing_ms")
            menu, truth = row["menu"], row["truth_rows"]
            if (len(menu) != 64 or len(truth) not in (64, 65) or truth[:64] != menu
                    or len(set(truth)) != len(truth)
                    or any(type(x) is not int or not 0 <= x < 2048 for x in truth)):
                reasons.add(f"{where} invalid menu or truth row indices")
            budgets, regimes, rs, policies = _design(row["smoke"], row["mode"])
            if set(row["archives"]) != {f"{b}_{s}" for b in budgets for s in rs}:
                reasons.add(f"{where} incomplete archive grid")
            cells = [(d["bs"], d["regime"]) for d in row["decisions"]]
            if sorted(cells) != sorted((b, r) for b in budgets for r in regimes):
                reasons.add(f"{where} incomplete or duplicated budget/regime cells")
                incomplete = True
            primary = defaultdict(dict)
            for d in row["decisions"]:
                primary[d["regime"]][d["bs"]] = d["policies"]["Primary"]["choice"]
            for decision in row["decisions"]:
                if not full_depths <= set(decision["policies"]):
                    incomplete = True
                    reasons.add("gate_7_incomplete (requires all 15 constant depth pairs)")
                _check_decision(row, decision, policies, primary, reasons)
        except DATA_ERRORS as e:
            reasons.add(f"{where} malformed or non-dev shard ({e})")
            incomplete = True
    if seen != set(expected) or len(shards) != len(expected):
        missing = sorted(set(expected) - seen)
        reasons.add(f"incomplete dev coverage ({len(seen)}/150 unique, {len(missing)} missing)")
        incomplete = True
    return dict(joint_gate_eligible=not reasons, ineligibility_reasons=sorted(reasons),
                gate_7_incomplete=incomplete, fast_gate_diagnostic_only=fast)


def _stats(units):
    x = np.array(list(units.values()))
    n, mean = len(x), float(x.mean())
    sd = float(x.std(ddof=1)) if n >= 2 else None
    upper = mean + t.ppf(.95, n-1)*sd/math.sqrt(n) if n >= 2 else None
    return dict(n=n, mean=mean, sd=sd, upper_95=upper, values=units)


def _aggregate(shards, name, *, bs=None, regime=None, rival_bs=None):
    """Pool the relevant cells within each template before averaging siblings."""
    rows = [[d["policies"][name] if rival_bs is None else d["share_contrasts"][str(rival_bs)]
             for d in shard["decisions"]
             if (bs is None or d["bs"] == bs) and (regime is None or d["regime"] == regime)]
            for shard in shards]
    fields = ["conservative", "ordinary"]
    if rival_bs is None:
        fields.extend(["cvar", "calls", "congestion"])
    if all("unrefined_cvar" in p for group in rows for p in group):
        fields.extend(["unrefined_cvar", "score"])
    classes, component = defaultdict(list), {}
    for shard, group in zip(shards, rows):
        cid = shard["class_id"]
        classes[cid].append(np.mean([[p[k] for k in fields] for p in group], axis=0))
        component[cid] = shard["dag_component_id"]
    means = {cid: np.mean(v, axis=0) for cid, v in classes.items()}
    clusters = defaultdict(list)
    for cid, v in means.items():
        clusters[component[cid]].append(v)
    by_component = {c: np.mean(v, axis=0) for c, v in clusters.items()}
    result = dict(zip(fields[2:], np.mean(list(means.values()), axis=0)[2:].tolist()))
    result["component_class_counts"] = {str(c): len(v) for c, v in clusters.items()}
    if rival_bs is None:
        result["fallbacks"] = sum(p["fallback"] for group in rows for p in group)
    if "unrefined_cvar" in result:
        result["ranking_gain"] = result["unrefined_cvar"] - result["cvar"]
    for unit, values in (("class", means), ("component", by_component)):
        result[unit] = {key: _stats({str(i): float(v[j]) for i, v in sorted(values.items())})
                        for j, key in enumerate(fields[:2])}
    return result


def _cluster_uncertainty(data):
    """Resample whole DAGs with paired indices and retain each class once per copy.

    In each draw the denominator is the number of classes actually sampled.
    The linearized cluster SE uses the centered component totals for the same
    class-average estimand, with the G/(G-1) small-sample correction.
    """
    values = data["component"]["conservative"]["values"]
    counts = np.array([data["component_class_counts"][k] for k in values])
    means = np.array(list(values.values()))
    g = len(means)
    mean = float(counts @ means / counts.sum())
    result = dict(n_components=g, mean=mean, se=None, upper_95=None,
                  bootstrap_se=None, bootstrap_upper_95=None)
    if g >= 2:
        draws = np.random.default_rng(419).integers(g, size=(BOOTSTRAPS, g))
        boot = (counts * means)[draws].sum(axis=1) / counts[draws].sum(axis=1)
        residual = counts * (means - mean)
        se = math.sqrt(g/(g-1) * (residual @ residual)) / counts.sum()
        result.update(se=float(se), upper_95=float(mean + t.ppf(.95, g-1)*se),
                      bootstrap_se=float(boot.std(ddof=1)),
                      bootstrap_upper_95=float(np.quantile(boot, .95)))
    return result


def _project(distance, n=N_CONFIRM):
    # Gaussian planning model for P(upper limit < margin).
    nc = np.clip(math.sqrt(n)*distance, -100, 100)
    return float(nct.sf(t.ppf(.95, n-1), n-1, nc))


def _projection(n):
    single, joint = [brentq(lambda x: _project(x, n) - target, 0, 2)
                     for target in (.8, JOINT_TARGET)]
    return dict(effective_n=n, standardized_80=single, standardized_joint_80=joint,
                marginal_joint_target=JOINT_TARGET, max_sd_80=.010/single,
                max_sd_joint_80=.010/joint)


def _power(projection, margin, gap, sigma):
    n = projection["effective_n"]
    return dict(alternative=margin-.010, sigma=sigma,
                at_alternative=_project(.010/sigma, n), at_dev_mean=_project(gap/sigma, n),
                distance_80=projection["standardized_80"]*sigma,
                distance_joint_80=projection["standardized_joint_80"]*sigma)


def _gates(policies, by_regime, best, complete):
    conditions = ([(f"Depth_{s}_4", 0., None) for s in SOURCE_DEPTHS]
                  + [("KnownScale", 0., None), (best, 0., None)]
                  + [(name, -.010, None) for name in (*CONTROLS, "TimedRace")]
                  + [("DirectAdaptiveRace", .005, r) for r in (1, 2)]
                  + [("IncrementalCold", 0., None)])
    projection = dict(_projection(N_CONFIRM), confirm_classes=N_CONFIRM)
    cluster = projection["cluster"] = dict(
        _projection(N_CONFIRM_COMPONENTS), confirm_components=N_CONFIRM_COMPONENTS,
        assumption="25 independent DAG units. Planning SD is the larger of the class SD "
                   "and the class-weighted cluster SE times the square root of the dev "
                   "component count. This sensitivity assumes similar clustering in confirmation.",
        bootstrap="Sample dev DAGs uniformly with replacement, weight each copy by its "
                  "class count and divide by the total sampled class count.",
        resamples=BOOTSTRAPS,
    )
    rows = []
    for i, (name, margin, regime) in enumerate(conditions, 1):
        source = policies if regime is None else by_regime.get(str(regime), {})
        data = source.get(name)
        row = dict(id=i, policy=name, regime=regime, margin=margin, available=data is not None,
                   point_pass=None, upper_pass=None, p=None, holm=None, bootstrap_upper_95=None,
                   power=None, sigma_class=None, cluster_uncertainty=None, cluster_power=None)
        rows.append(row)
        if data is None:
            continue
        row.update({k: data[k] for k in ("class", "component", "component_class_counts")})
        uncertainty = row["cluster_uncertainty"] = _cluster_uncertainty(data)
        stat = data["class"]["conservative"]
        n, sigma = stat["n"], stat["sd"]
        row.update(sigma_class=sigma, point_pass=stat["mean"] < margin)
        if n < 2:
            continue
        row["upper_pass"] = bool(stat["upper_95"] < margin)
        values = np.array(list(stat["values"].values()))
        # Same class resamples for every condition, preserving pairing.
        boot = np.random.default_rng(419).choice(values, size=(BOOTSTRAPS, n)).mean(axis=1)
        row["bootstrap_upper_95"] = float(np.quantile(boot, .95))
        if not sigma:
            continue
        gap = margin - stat["mean"]
        row["p"] = float(t.cdf(-math.sqrt(n)*gap/sigma, n-1))
        row["power"] = _power(projection, margin, gap, sigma)
        if uncertainty["se"] is not None:
            cluster_sd = max(sigma, math.sqrt(uncertainty["n_components"])*uncertainty["se"])
            row["cluster_power"] = _power(cluster, margin, gap, cluster_sd)
    # Retain the full 17-test family even if a degenerate comparison lacks a p-value.
    adjusted = 0.
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p"] if r["p"] is not None else 1.)):
        if row["p"] is not None:
            adjusted = max(adjusted, min(1., (17-rank)*row["p"]))
            row["holm"] = adjusted
    for model, field in ((projection, "power"), (cluster, "cluster_power")):
        for key in ("at_alternative", "at_dev_mean"):
            bound = None
            if all(r[field] for r in rows):
                bound = max(0., 1 - sum(1-r[field][key] for r in rows))
            model["joint_lower_" + key] = bound
    family = dict(all_points=complete and all(r["point_pass"] for r in rows),
                  all_uppers=complete and all(r["upper_pass"] for r in rows))
    return rows, projection, family


def _diagnostics(shards):
    alias = [s["aliasing"] for s in shards]
    diagnostics = {k: float(np.mean([a[k] for a in alias])) for k in alias[0]}
    diagnostics["max_canonical_correlation"] = max(a["max_canonical_correlation"] for a in alias)
    archives = {}
    for key in sorted(shards[0]["archives"], key=lambda s: tuple(map(int, s.split("_")))):
        data = [s["archives"][key] for s in shards]
        counts = {k: sum(d[k] for d in data) for k in ("feasible_rectangles", "estimable_rectangles",
                                                       "reversing_rectangles", "common_to_all",
                                                       "reversing_all")}
        total, est = counts["feasible_rectangles"], counts["estimable_rectangles"]
        archives[key] = dict(**counts, fraction_estimable=est/total if total else None,
                             fraction_reversing=counts["reversing_rectangles"]/est if est else None,
                             fraction_estimable_all=counts["common_to_all"]/total if total else None,
                             fraction_reversing_all=(counts["reversing_all"]/counts["common_to_all"]
                                                     if counts["common_to_all"] else None),
                             mean_source_rank=float(np.mean([d["source_ranks"] for d in data])))
    return diagnostics, archives


def _timing(decisions, shards):
    names = ("TimedPrimary", "TimedRace")
    return dict(decisions=len(decisions), timing_cap_ms=shards[0]["timing_cap_ms"],
                calibration=shards[0]["timing"],
                ran_first={k: sum(d["timed_order"][0] == k for d in decisions) for k in names},
                fallbacks={k: sum(d["policies"][k]["fallback"] for d in decisions) for k in names},
                preprocessing_seconds=float(np.mean([s["preprocessing_seconds"] for s in shards])),
                common_preprocessing_ms=float(np.mean([s["common_preprocessing_ms"] for s in shards])),
                primary_specific_setup_ms=float(np.mean([
                    d["policies"]["TimedPrimary"]["primary_specific_setup_ms"] for d in decisions])),
                mean_seconds={name: float(np.mean([d["policies"][name]["elapsed_seconds"]
                                                   for d in decisions]))
                              for name in names})


def _congestion(decisions, names):
    """Descriptive only. Group by congestion of the chosen action within regime."""
    results = {}
    for regime in sorted({d["regime"] for d in decisions}):
        selected = [d["policies"] for d in decisions if d["regime"] == regime]
        threshold = float(np.median([r["Primary"]["congestion"] for r in selected]))
        table = {}
        for name in names:
            scored = [r[name] for r in selected if "score" in r[name]]
            if scored:
                table[name] = {}
                for high, key in ((False, "low"), (True, "high")):
                    group = [p for p in scored if (p["congestion"] > threshold) == high]
                    table[name][key] = dict(n=len(group), score=(
                        float(np.mean([p["score"] for p in group])) if group else None))
        results[str(regime)] = dict(threshold=threshold, policies=table)
    return results


def _summarize(shards, audit):
    config = {k: shards[0][k] for k in CONFIG if k != "timing"}
    budgets, regimes, _, policies = _design(config["smoke"], config["mode"])
    names = sorted(policies)
    decisions = [d for s in shards for d in s["decisions"]]
    classes = len({s["class_id"] for s in shards})
    components = len({s["dag_component_id"] for s in shards})
    complete = audit["joint_gate_eligible"]
    policies = {name: _aggregate(shards, name) for name in names}
    by_budget = {str(b): {name: _aggregate(shards, name, bs=b) for name in names} for b in budgets}
    shares = {f"{b} − {r}": _aggregate(shards, "Primary", bs=b, rival_bs=r)
              for b in budgets for r in budgets if b < r}
    by_regime = {str(r): {name: _aggregate(shards, name, regime=r) for name in names}
                 for r in regimes}
    best = min((k for k in names if k.startswith("Depth_")),
               key=lambda k: (policies[k]["cvar"], *map(int, k.split("_")[1:])))
    gates, power, family = _gates(policies, by_regime, best, complete)
    passed = complete and family["all_points"] and family["all_uppers"]

    # Use the prespecified .010 planning gap, never the observed development mean.
    def adequate(model):
        bound = model["joint_lower_at_alternative"]
        return complete and _finite(bound) and bound >= JOINT_POWER

    adequate_class = adequate(power)
    adequate_cluster = adequate(power["cluster"])
    horizons = {}
    for h in HORIZONS:
        key = f"Race_H{h}"
        horizons[str(h)] = dict(pooled=policies[key],
                                by_budget={str(b): dict(**by_budget[str(b)][key],
                                                        budget=amortized_budget(b, h))
                                           for b in budgets})
    crossings = {}
    for b, table in [("pooled", policies), *by_budget.items()]:
        crossings[b] = next((str(h) for h in HORIZONS
                             if table[f"Race_H{h}"]["class"]["conservative"]["mean"] <= 0), None)
    aliasing, archives = _diagnostics(shards)
    return dict(**config, **audit, templates=len(shards), classes=classes, components=components,
                joint_gate_passed=passed, power_adequate_78class=adequate_class,
                power_adequate_25comp=adequate_cluster,
                power_adequate=adequate_class and adequate_cluster,
                confirmation_release_ready=complete and passed and adequate_class,
                es_penalty_objective=ES_OBJECTIVE,
                oracle_namespace=shards[0]["oracle_namespace"],
                oracle_selection_panel_size=shards[0]["oracle_selection_panel_size"],
                complete_dev=complete, best_constant=best, gates=gates, power=power, family=family,
                policies=policies, by_budget=by_budget, by_regime=by_regime, share_contrasts=shares,
                horizons=horizons, empirical_dev_grid_crossing=crossings, crossing_definition=GRID_CROSSING,
                delayed_menu=dict(information_constraint=DELAYED_MENU, **horizons["inf"]),
                aliasing=aliasing, archives=archives,
                timing=_timing(decisions, shards), congestion=_congestion(decisions, names))


def summarize(shards, *, read_errors=()):
    """Produce diagnostic estimates for partial runs. Reject unusable input explicitly."""
    audit = validate_full_gate_eligibility(shards)
    reasons = audit["ineligibility_reasons"]
    reasons.extend(read_errors)
    if not read_errors and shards:
        try:
            seen = set()
            for row in shards:
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON record")
                name = guard(row)["filename"]
                if name in seen or any(row[k] != shards[0][k] for k in CONFIG):
                    raise ValueError("duplicate or incompatible shards cannot be pooled")
                seen.add(name)
            result = _summarize(shards, audit)
            # Do not publish nonfinite derived values even for a diagnostic.
            json.dumps(result, allow_nan=False)
            return result
        except DATA_ERRORS as e:
            reasons.append(f"cannot aggregate malformed development data ({e})")
    audit.update(joint_gate_eligible=False, joint_gate_passed=False, complete_dev=False,
                 power_adequate=False, power_adequate_78class=False, power_adequate_25comp=False,
                 confirmation_release_ready=False,
                 family=dict(all_points=False, all_uppers=False), templates=len(shards))
    return audit


def _format(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render(s):
    lines = ["# MMLIB100 development results", ""]
    if not s["joint_gate_eligible"]:
        lines.extend(["**Ineligible for joint clearance. The joint gate did not pass.**", ""])
        lines.extend(f"- {reason}" for reason in s["ineligibility_reasons"])
        lines.append("")
    if "gates" not in s:
        return "\n".join(lines)
    lines.extend([f"Mode `{s['mode']}` with {s['templates']}/150 templates, {s['classes']}/30 classes "
                  f"and {s['components']}/8 DAG components. Seed {s['seed']}.", "",
                  f"Scheduler `{s['scheduler_backend']}` on {s['cpu_identifier']} with "
                  f"{s['compiler_version']}, NumPy {s['numpy_version']} and SciPy {s['scipy_version']}. "
                  f"Commit `{s['git_commit']}`, dirty flag {s['git_dirty']}, "
                  f"producer digest `{s['mmlib_source_digest']}`.", ""])

    def table(headings, rows):
        lines.extend(["| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)])
        for row in rows:
            lines.append("| " + " | ".join(map(_format, row)) + " |")
        lines.append("")

    if s["smoke"]:
        lines.append("**Smoke test only.** The 64-site pool uses target depth 8 for transfer "
                     "and depth 56 for the full-budget controls, with 64 paths per truth panel. "
                     "This reduced design supports no inference.")
    elif s["fast_gate_diagnostic_only"]:
        lines.append("**Fast diagnostic only.** Check 7 omits ten of the 15 constant depth pairs.")
    elif not s["joint_gate_eligible"]:
        lines.append("All available estimates are provisional.")
    else:
        point = "clear" if s["family"]["all_points"] else "fail to clear"
        upper = "clear" if s["family"]["all_uppers"] else "fail to clear"
        lines.append(f"The development point checks {point} the joint gate. "
                     f"The upper limits {upper} the joint gate.")
    readiness = "passed" if s["confirmation_release_ready"] else "did not pass"
    lines.extend(["", f"**The confirmation release check {readiness}.** "
                  "Release requires an eligible, passing joint gate and at least 80% projected "
                  "joint power at the planning alternatives for 78 classes. "
                  "The 25-component calculation is a separate sensitivity check.", ""])
    table(["Power adequate for 78 classes", "Power adequate for 25 DAG components",
           "Power adequate under both models"],
          [(s["power_adequate_78class"], s["power_adequate_25comp"], s["power_adequate"])])
    lines.extend(["", "## Development penalty locks", ""])
    tuning, locked = s["tuning"], s["penalties"]
    lines.extend([f"The lock uses {tuning['templates']} templates across {tuning['classes']} "
                  f"classes and {tuning['calls']:,} independent tuning calls in "
                  f"`{tuning['namespace']}`. Evaluation budgets exclude these calls. "
                  "Equal validation losses favor the larger penalty.", "", s["es_penalty_objective"], ""])
    loss = tuning["losses"]
    table(["Penalty", "Mean MSE", "Quantile pinball", "ES surrogate MSE", "Selected for"],
          [(p, loss["mean"][i], loss["quantile"][i],
            loss["es"][PENALTIES.index(locked["quantile"])][i],
            ", ".join(k for k, v in locked.items() if v == p)) for i, p in enumerate(PENALTIES)])
    lines.extend(["## Seventeen development checks", "",
                  "Differences are primary minus comparator in units of each template's minimum "
                  "nominal duration. Check 14 uses the timed primary. Negative favors transfer. "
                  "Each template averages its applicable regimes and source budgets equally. "
                  "Classes average siblings, and DAG components average their member classes. "
                  "The main analysis weights classes equally. Component estimates weight components equally.",
                  "", f"Check 7 uses {s['best_constant']}, selected by class-average final CVaR "
                  "with smaller source then target depth breaking ties. The fast grid only tests "
                  "target depth four. The full grid tests depths two, four and eight.",
                  "", f"U is the one-sided 95% Student upper limit on conservative differences. "
                  f"Boot U uses {BOOTSTRAPS:,} class bootstrap resamples. Holm adjusts the 17 "
                  "individual one-sided tests. The conjunction requires every class U below its margin. "
                  "Development checks are exploratory. Dashes indicate unavailable quantities.", ""])
    checks = []
    for r in s["gates"]:
        label = r["policy"] + (f" (regime {r['regime']})" if r["regime"] is not None else "")
        row = [r["id"], label, r["margin"]]
        for unit in ("class", "component"):
            if r["available"]:
                c, o = r[unit]["conservative"], r[unit]["ordinary"]
                row.extend((c["mean"], o["mean"], c["sd"], c["upper_95"]))
            else:
                row.extend([None]*4)
        checks.append(row + [r["bootstrap_upper_95"], r["holm"], r["upper_pass"]])
    table(["ID", "Comparator", "Margin", "Class Δ", "Ordinary", "Class SD", "U",
           "DAG Δ", "Ordinary", "DAG SD", "DAG U", "Boot U", "Holm p", "U passes"], checks)

    p = s["power"]
    lines.extend(["## Projected power for 78 held-out classes", "",
                  "A one-sided .05 noncentral t calculation assumes independent Gaussian class "
                  "differences with the development SD. The planning alternative places the true "
                  "difference .010 below each margin, one extra day on a 100-day project. "
                  "This is a sensitivity assumption. The development mean is a separate extrapolation.",
                  "", f"Single and sufficient joint 80% power require standardized distances "
                  f"{p['standardized_80']:.4f} and {p['standardized_joint_80']:.4f} below each "
                  f"margin. The latter targets marginal power {JOINT_TARGET:.5f} by the union bound. "
                  f"At the planning alternative the respective maximum class SDs are "
                  f"{p['max_sd_80']:.5f} and {p['max_sd_joint_80']:.5f}.",
                  "", "The joint power lower bounds are "
                  f"{_format(p['joint_lower_at_alternative'])} at the planning alternatives and "
                  f"{_format(p['joint_lower_at_dev_mean'])} at the development means.", ""])
    table(["ID", "Alternative", "Power there", "Power at dev mean", "Gap for 80%", "Gap for joint 80%"],
          [[r["id"]] + [(r["power"] or {}).get(k) for k in
                       ("alternative", "at_alternative", "at_dev_mean", "distance_80", "distance_joint_80")]
           for r in s["gates"]])

    cluster = p["cluster"]
    lines.extend(["## Class-weighted DAG uncertainty and power", "",
                  f"The cluster bootstrap uses {BOOTSTRAPS:,} paired resamples. "
                  f"{cluster['bootstrap']} The Student upper limit uses the cluster standard "
                  "error of the class mean with one fewer degree of freedom than dev components. "
                  "Only eight DAGs are available in the complete development set.", "",
                  f"The conservative sensitivity uses {cluster['assumption']} "
                  "The corresponding single and sufficient joint 80% standardized distances "
                  f"are {cluster['standardized_80']:.4f} and {cluster['standardized_joint_80']:.4f}. "
                  "Joint power lower bounds are "
                  f"{_format(cluster['joint_lower_at_alternative'])} at the planning alternatives "
                  f"and {_format(cluster['joint_lower_at_dev_mean'])} at the development means.", ""])
    table(["ID", "Cluster SE", "U", "Boot SE", "Boot U", "Planning SD", "Power at alternative",
           "Power at dev mean", "Gap for 80%", "Gap for joint 80%"],
          [[r["id"]] + [(r["cluster_uncertainty"] or {}).get(k)
                        for k in ("se", "upper_95", "bootstrap_se", "bootstrap_upper_95")]
           + [(r["cluster_power"] or {}).get(k) for k in
              ("sigma", "at_alternative", "at_dev_mean", "distance_80", "distance_joint_80")]
           for r in s["gates"]])

    lines.extend(["## Policies and finalist ranking", "",
                  "Calls are per decision. Zero-call schedules leave all 4,096 paths unused. "
                  f"The oracle selects using {s['oracle_selection_panel_size']:,} independent scenarios "
                  f"from `{s['oracle_namespace']}` before evaluation on panels A and B. "
                  "A positive ranking gain means "
                  "fresh paired finalist ranking reduced CVaR relative to the unrefined choice.", ""])
    table(["Policy", "Calls", "CVaR", "Unrefined CVaR", "Gain", "Class Δ", "Ordinary",
           "DAG Δ", "Ordinary", "Fallbacks"],
          [(name, v["calls"], v["cvar"], v.get("unrefined_cvar"), v.get("ranking_gain"),
            v["class"]["conservative"]["mean"], v["class"]["ordinary"]["mean"],
            v["component"]["conservative"]["mean"], v["component"]["ordinary"]["mean"],
            v["fallbacks"]) for name, v in s["policies"].items()])
    timing = s["timing"]
    cal = timing["calibration"]
    lines.extend(["## Wall-time comparison", "",
                  f"Both policies received the same locked {timing['timing_cap_ms']} ms cap "
                  f"for {timing['decisions']} randomized comparisons. The cap rounds up the "
                  f"95th percentile of {cal['samples']} warmed end-to-end primary times in "
                  f"`{cal['namespace']}` with {cal['calls']:,} calibration calls and "
                  f"{cal['warmup_calls']:,} warmup calls. Common pool and menu preprocessing averaged "
                  f"{np.mean(cal['common_preprocessing_ms']):.3f} ms per calibration template "
                  f"and {timing['common_preprocessing_ms']:.3f} ms per evaluation template. "
                  "The primary clock includes regression features, whitening and the cold Gram "
                  f"matrix. This setup averaged {np.mean(cal['primary_specific_setup_ms']):.3f} ms "
                  f"per calibration decision and {timing['primary_specific_setup_ms']:.3f} ms "
                  "per evaluation decision.", ""])
    table(["Policy", "Ran first", "Mean seconds", "Nominal fallbacks"],
          [(k, timing["ran_first"][k], timing["mean_seconds"][k], timing["fallbacks"][k])
           for k in ("TimedPrimary", "TimedRace")])
    lines.extend(["## Advance-menu reuse horizons", "",
                  "The race can spend B_t + floor(12B_s/H) calls. At H = ∞ the archive is sunk.",
                  "", s["crossing_definition"], ""])
    table(["Source budget", "H", "Race budget", "Calls", "Class Δ", "Ordinary", "DAG Δ"],
          [(b, h, v["budget"], v["calls"], v["class"]["conservative"]["mean"],
            v["class"]["ordinary"]["mean"], v["component"]["conservative"]["mean"])
           for h, group in s["horizons"].items() for b, v in group["by_budget"].items()])
    table(["Source budget", "Empirical dev-grid crossing H"],
          list(s["empirical_dev_grid_crossing"].items()))
    lines.extend(["## Delayed-menu comparison", "", s["delayed_menu"]["information_constraint"], ""])
    table(["Source budget", "Online budget", "Calls", "Class Δ", "Ordinary"],
          [(b, v["budget"], v["calls"], v["class"]["conservative"]["mean"],
            v["class"]["ordinary"]["mean"]) for b, v in s["delayed_menu"]["by_budget"].items()])
    lines.extend(["## Aliasing and sign reversals", "",
                  "Design values average templates except for the maximum canonical correlation. "
                  "Smoke uses a subset of active groups for canonical correlations.", ""])
    table(["Design quantity", "Value"], list(s["aliasing"].items()))
    lines.extend(["Rectangle counts pool templates. Two or more source tasks must observe all four "
                  "corners to estimate a contrast. Reversals are conditional on estimability.", ""])
    table(["Budget_depth", "Mean rank", "Feasible", "Estimable", "Reversing",
           "Estimable in all 12", "Reversing among these"],
          [(k, a["mean_source_rank"], a["feasible_rectangles"], a["fraction_estimable"],
            a["fraction_reversing"], a["fraction_estimable_all"], a["fraction_reversing_all"])
           for k, a in s["archives"].items()])
    lines.extend(["## Depth and regime diagnostics", "",
                  "Depth labels give source and target replication counts. Each Δ compares "
                  "the primary to that depth within the indicated source budget.", ""])
    depths = [k for k in s["policies"] if k.startswith("Depth_")]
    table(["Source budget", "Primary CVaR", *depths],
          [[b, group["Primary"]["cvar"]] + [group[k]["class"]["conservative"]["mean"] for k in depths]
           for b, group in s["by_budget"].items()])
    if s["share_contrasts"]:
        lines.extend(["The next contrasts compare primary decisions at two archive budgets "
                      "in the same regime. Negative values favor the smaller archive.", ""])
        table(["Source budgets", "Class Δ", "Ordinary", "DAG Δ", "Ordinary"],
              [(k, v["class"]["conservative"]["mean"], v["class"]["ordinary"]["mean"],
                v["component"]["conservative"]["mean"], v["component"]["ordinary"]["mean"])
               for k, v in s["share_contrasts"].items()])
    lines.extend(["The fitted score is measured at the unrefined first choice. Congestion is the "
                  "selected schedule's nominal duration minus its precedence length, divided by D. "
                  "The descriptive low group includes the regime median of primary congestion.", ""])
    table(["Regime", "(ζ, p)", "Primary CVaR", "Median congestion", "Low score", "High score"],
          [(r, REGIMES[int(r)], s["by_regime"][r]["Primary"]["cvar"], group["threshold"],
            group["policies"]["Primary"]["low"]["score"], group["policies"]["Primary"]["high"]["score"])
           for r, group in s["congestion"].items()])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    out = parser.parse_args().out_dir
    allowed = {r["filename"][:-3] + ".dev.json" for r in dev_templates()}
    shards, errors = [], []
    for path in sorted(out.glob("*.dev.json")):
        # Refuse a reserved filename before opening any record.
        if path.name not in allowed:
            errors.append(f"unexpected dev shard filename {path.name}")
            continue
        try:
            row = read_shard(path)
            if path.name != row["filename"][:-3] + ".dev.json":
                raise ValueError("filename does not match shard identity")
            shards.append(row)
        except (*DATA_ERRORS, OSError) as e:
            errors.append(f"{path.name} invalid shard ({e})")
    if shards:
        try:
            lock = json.loads((out / "locked_dev_config.json").read_text())
            if any(lock[k] != row[k] for row in shards for k in CONFIG):
                errors.append("development shards disagree with locked_dev_config.json")
        except (*DATA_ERRORS, OSError) as e:
            errors.append(f"missing or invalid locked_dev_config.json ({e})")
    summary = summarize(shards, read_errors=errors)
    report = render(summary)
    atomic_write(out / "mmlib_dev_summary.json", json.dumps(summary, indent=2, allow_nan=False))
    atomic_write(out / "mmlib_dev_report.md", report)
    print(f"Wrote development summary for {summary['templates']} templates to {out}")


if __name__ == "__main__":
    main()
