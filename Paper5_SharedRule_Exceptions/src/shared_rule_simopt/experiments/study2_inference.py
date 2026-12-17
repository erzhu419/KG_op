"""Study 2 fixed-catalog economics, paired inference and independent patch audit.

Rows are complete matched optimization roots. Columns are fixed networks in
public order, including structural ties. Evaluation tapes are independent
between columns and shared across all actions, roots and methods within one.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_CEILING, Context
from fractions import Fraction
from hashlib import sha256
from math import expm1, isfinite, log, sqrt, ulp
from numbers import Integral
from statistics import NormalDist
from typing import NamedTuple

import numpy as np

from ..contracts.rule_contract import exact_number
from ..discovery._bounds import log_interval, upper_float
from ..discovery.des_evidence import BATCH_SIZES, empirical_bernstein_interval, paired_values
from ..simulation.des_bounds import PairedBounds

K_STAR = 9625.215625
TAU_STAR_MS = 6.3409725
TAU_SIZE_MS = {"medium_6store": 4.919165, "large_12store": 7.762780, "fast_control": 0.330760}
K_SIZE = {"medium_6store": 7377.09375, "large_12store": 11755.0015625}
BOOTSTRAP_NAMESPACE = "P5-S2-bootstrap-v1"
PRIMARY_COMPARATORS = ("BestDevRule", "FitOnly", "BestDevRule+VA")
ROOT_GRID = (64, 128, 256)
EVALUATION_GRID = (4096, 8192, 16384)


def _positive(value, name):
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _count(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _level(alpha_family, count):
    if not 0 < alpha_family < 1:
        raise ValueError("Require 0 < alpha_family < 1")
    return float(alpha_family) / _count(count, "family size")


class ReferencePrices(NamedTuple):
    c_star: float
    c_j: dict[str, float]


def reference_block_prices() -> ReferencePrices:
    """Normalized cost per complete paired block at the frozen pilot times."""
    star = (3650 / 56) * 0.01 * K_STAR / 1024
    return ReferencePrices(star, {k: star * t / TAU_STAR_MS for k, t in TAU_SIZE_MS.items()})


def inspection_cap(F, c_j, k_size, batch_size) -> int:
    """Round the inspection budget down once to complete batches."""
    b = _count(batch_size, "batch_size")
    if b not in BATCH_SIZES:
        raise ValueError("Batch size must be 1, 4 or 16")
    exposure, price, cost = map(exact_number, (F, c_j, k_size))
    if min(exposure, price, cost) <= 0:
        raise ValueError("Exposure, price and size scale must be positive")
    return min(2048, b * (exposure * cost // (100 * price * b)))


def deduplicate_price_horizon_scenarios(scenarios) -> list:
    """Keep the first (c_j, F) pair or mapping per effective price.

    Allow a few last-place units for the two rounded products and division
    when a common scale is applied to both price and horizon.
    """
    result, ratios = [], []
    for scenario in scenarios:
        if isinstance(scenario, Mapping):
            price, exposure = scenario["c_j"], scenario["F"]
        else:
            price, exposure = scenario
        ratio = _positive(_positive(price, "c_j") / _positive(exposure, "F"), "effective price")
        if not any(abs(ratio - v) <= 4 * max(ulp(ratio), ulp(v)) for v in ratios):
            ratios.append(ratio)
            result.append(scenario)
    return result


def breakeven_exposure_H(delta_paid_cost, delta_window_operating_savings, h=56):
    """Solve paid cost minus (H/h) times window savings for a fixed policy pair.

    Two negative deltas give the reverse tradeoff, with the same positive
    crossover after swapping the policies. Dominance is for strictly positive H.
    """
    h = _positive(h, "h")
    paid, saved = map(float, (delta_paid_cost, delta_window_operating_savings))
    if not isfinite(paid) or not isfinite(saved):
        raise ValueError("Both deltas must be finite")
    if paid == saved == 0:
        return "no_positive_crossover"
    if paid <= 0 <= saved:
        return "dominates_at_all_H"
    if saved <= 0 <= paid:
        return "dominated_at_all_H"
    return h * paid / saved


def _array(values, name):
    arr = np.asarray(values, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError(f"Nonfinite {name}")
    return arr


def _actions(values):
    a = _array(values, "actions")
    if a.ndim != 2 or not a.size or not np.all((a == 0) | (a == 1)):
        raise ValueError("Actions must be a nonempty binary root-by-network table")
    return a


def portfolio_loss(actions, paid_blocks, block_prices, eval_keep_centered_mean,
                   expected_b0, eval_D_mean, F):
    """Compute Section 5 total cost per root, charging every fit and inspection pair."""
    a = _actions(actions)
    blocks = _array(paid_blocks, "paid blocks")
    if blocks.shape != a.shape or np.any((blocks < 0) | (blocks != np.floor(blocks))):
        raise ValueError("One nonnegative integer paid count per root and network is required")
    price, keep, b0, d = (_array(x, "network parameters") for x in
                          (block_prices, eval_keep_centered_mean, expected_b0, eval_D_mean))
    if any(x.shape != (a.shape[1],) for x in (price, keep, b0, d)) or np.any(price < 0):
        raise ValueError("Expected network vectors with nonnegative prices")
    return blocks @ price + _positive(F, "F") * (keep + b0 - a * d).sum(axis=1)


def _tapes(eval_D_by_network):
    # A mapping's insertion order must match the action columns.
    rows = (eval_D_by_network.values() if isinstance(eval_D_by_network, Mapping)
            else eval_D_by_network)
    tapes = tuple(_array(row, "evaluation contrast") for row in rows)
    if not tapes or any(t.ndim != 1 or len(t) < 2 for t in tapes):
        raise ValueError("Supply at least two paired evaluation blocks per network")
    return tapes


def _paired_inputs(actions_A, actions_C, paid_cost_A, paid_cost_C, eval_D_by_network, F):
    a, c = map(_actions, (actions_A, actions_C))
    tapes = _tapes(eval_D_by_network)
    if a.shape != c.shape or len(a) < 2 or a.shape[1] != len(tapes):
        raise ValueError("Require at least two paired roots and aligned action and tape columns")
    pa, pc = (_array(p, "paid costs") for p in (paid_cost_A, paid_cost_C))
    if pa.shape != pc.shape or pa.shape != (len(a),) or np.any(pa < 0) or np.any(pc < 0):
        raise ValueError("Supply nonnegative total paid costs for every root and method")
    return c - a, pa - pc, tapes, _positive(F, "F")


def _plan(q, d, tapes, F):
    means = np.array([t.mean() for t in tapes])
    variances = np.array([t.var(ddof=1) / len(t) for t in tapes])
    q_bar = q.mean(axis=0)
    root_costs = d + F * (q @ means)
    network_effects = F * q_bar * means
    roots = float(root_costs.var(ddof=1) / len(d))
    eval_parts = F**2 * q_bar**2 * variances
    evaluation = float(eval_parts.sum())
    return dict(delta_hat=float(d.mean() + network_effects.sum()), optimization_roots=roots,
                evaluation_blocks=evaluation, V_plan=roots + evaluation,
                q=q, d=d, q_bar=q_bar, D_bar=means, root_contrasts=root_costs,
                evaluation_by_network=eval_parts, evaluation_counts=tuple(map(len, tapes)),
                network_contributions=network_effects, disagreement_counts=np.count_nonzero(q, axis=0),
                root_disagreement_counts=np.count_nonzero(q, axis=1))


def paired_contrast_and_planning_variance(actions_A, actions_C, paid_cost_A, paid_cost_C,
                                          eval_D_by_network, F) -> dict:
    """Signed A minus C cost. Paid inputs are total costs, one per paired root.

    The planning approximation uses independent evaluation tapes by network.
    It includes the prescribed small duplicate interaction in expectation.
    """
    return _plan(*_paired_inputs(actions_A, actions_C, paid_cost_A, paid_cost_C,
                                 eval_D_by_network, F))


def check_precision_target(V_plan, F, k_size_sum, alpha_family=0.05, n_contrasts=3) -> dict:
    """Dev-only normal planning check. Pass the full plan to identify the dominant source."""
    alpha = _level(alpha_family, n_contrasts)
    dominant = None
    if isinstance(V_plan, Mapping):
        dominant = max(("optimization_roots", "evaluation_blocks"), key=V_plan.__getitem__)
        V_plan = V_plan["V_plan"]
    if not isfinite(V_plan) or V_plan < 0:
        raise ValueError("V_plan must be finite and nonnegative")
    z = -NormalDist().inv_cdf(alpha / 2)
    half_width = z * sqrt(V_plan)
    target = 0.001 * _positive(F, "F") * _positive(k_size_sum, "k_size_sum")
    return dict(meets_target=half_width <= target, half_width=half_width, target=target,
                dominant_component=dominant, z=z)


def project_precision_grid(dev_plan, F, k_size_sum):
    """Project one development fold and contrast onto the frozen R and N grids.

    Hold estimated population variances and disagreement coefficients fixed.
    Increase the larger contribution first, choosing roots on an exact tie.
    The final record indicates infeasibility if both grids are exhausted.
    """
    root_variance = dev_plan["optimization_roots"] * len(dev_plan["d"])
    evaluation_variance = float(np.dot(
        dev_plan["evaluation_by_network"], dev_plan["evaluation_counts"],
    ))
    path = []
    i = j = 0
    while True:
        r, n = ROOT_GRID[i], EVALUATION_GRID[j]
        roots, evaluation = root_variance / r, evaluation_variance / n
        plan = dict(optimization_roots=roots, evaluation_blocks=evaluation, V_plan=roots + evaluation)
        check = check_precision_target(plan, F, k_size_sum)
        path.append(dict(R=r, N=n, **plan, **check))
        more_roots = i + 1 < len(ROOT_GRID)
        more_blocks = j + 1 < len(EVALUATION_GRID)
        if check["meets_target"] or not (more_roots or more_blocks):
            return tuple(path)
        if more_roots and (roots >= evaluation or not more_blocks):
            i += 1
        else:
            j += 1


def _bootstrap_rng(seed_namespace, contrast_id):
    digest = sha256()
    for field in (seed_namespace, contrast_id):
        value = field.encode("utf-8")
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    words = np.frombuffer(digest.digest(), dtype="<u4")
    return np.random.default_rng(np.random.SeedSequence(words))


@dataclass(frozen=True)
class BootstrapBank:
    """One common draw for a contrast family. Keep evaluation means in place of raw indices."""

    roots: np.ndarray
    eval_means: np.ndarray
    tape_digest: bytes


def _digest(tapes):
    digest = sha256()
    for row in tapes:
        digest.update(len(row).to_bytes(8, "big"))
        digest.update(row.tobytes())
    return digest.digest()


def _indices(index, reps, n):
    arr = np.asarray(index)
    if (arr.shape != (reps, n) or arr.dtype.kind not in "iu" or
            arr.min() < 0 or arr.max() >= n):
        raise ValueError("Invalid presampled bootstrap indices")
    return arr


def _make_bank(n_roots, tapes, reps, seed_namespace, contrast_id, indices=None):
    rng = _bootstrap_rng(seed_namespace, contrast_id)
    if indices is None:
        roots = rng.integers(n_roots, size=(reps, n_roots), dtype=np.int32)
        eval_indices = None
    else:
        root_indices, eval_indices = indices
        roots = _indices(root_indices, reps, n_roots)
        if len(eval_indices) != len(tapes):
            raise ValueError("Expected one resampling array per network")

    means = np.empty((reps, len(tapes)))
    for j, row in enumerate(tapes):
        n = len(row)
        # Bound temporary memory even for 16,384-block tapes. Each replicate
        # has just one CRN mean in this column, shared by every root.
        chunk = max(1, 1_048_576 // n)
        if eval_indices is not None:
            indices_j = _indices(eval_indices[j], reps, n)
        for start in range(0, reps, chunk):
            out = means[start:start + chunk, j]
            ix = (rng.integers(n, size=(len(out), n), dtype=np.int32) if eval_indices is None
                  else indices_j[start:start + chunk])
            out[:] = row[ix].mean(axis=1)
    # The bank is meant to be shared verbatim across methods. Avoid making
    # an indices array supplied by the caller read-only as a side effect.
    roots = roots.view()
    roots.setflags(write=False)
    means.setflags(write=False)
    return BootstrapBank(roots, means, _digest(tapes))


def draw_bootstrap_bank(n_roots, eval_D_by_network, *, reps=50_000,
                        seed_namespace=BOOTSTRAP_NAMESPACE, contrast_id="primary") -> BootstrapBank:
    """Draw once per family and pass the same bank to all paired contrasts."""
    return _make_bank(_count(n_roots, "n_roots", 2), _tapes(eval_D_by_network),
                      _count(reps, "reps", 2), seed_namespace, contrast_id)


def _draw_contrasts(q, d, F, bank):
    # Compute averages of d and q on the same sampled rows. Indexing all
    # networks for all replicates at once would require a large 3-D tensor.
    draws = np.empty(len(bank.roots))
    chunk = max(1, 1_048_576 // q.size)
    for start in range(0, len(draws), chunk):
        ix = bank.roots[start:start + chunk]
        mean_d = d[ix].mean(axis=1)
        mean_q = q[ix].mean(axis=1)
        means = bank.eval_means[start:start + chunk]
        draws[start:start + chunk] = mean_d + F * np.einsum("ij,ij->i", mean_q, means)
    return draws


def crossed_paired_bootstrap(actions_A, actions_C, paid_cost_A, paid_cost_C, eval_D_by_network, F,
                             *, reps=50_000, seed_namespace=BOOTSTRAP_NAMESPACE,
                             contrast_id="primary", alpha_family=0.05, n_contrasts=3,
                             bootstrap_indices=None, bootstrap_bank=None) -> dict:
    """Approximate crossed percentile intervals over roots and within-network CRN blocks.

    Reuse a BootstrapBank or the same (root indices, sequence of per-network
    evaluation indices) across all comparisons. Without either, use one common
    contrast_id for the whole family to replay exactly the same draws.

    The one-sided binomial limit applies to zero occurrences in R roots only.
    For very few occurrences also report the cost at one additional adverse
    root per R, without treating either scenario as an equivalence test.
    """
    q, d, tapes, F = _paired_inputs(actions_A, actions_C, paid_cost_A, paid_cost_C,
                                     eval_D_by_network, F)
    alpha = _level(alpha_family, n_contrasts)
    reps = _count(reps, "reps", 2)
    if bootstrap_indices is not None and bootstrap_bank is not None:
        raise ValueError("Choose only one source of bootstrap draws")
    bank = bootstrap_bank
    if bank is None:
        bank = _make_bank(len(d), tapes, reps, seed_namespace, contrast_id, bootstrap_indices)
    else:
        _indices(bank.roots, reps, len(d))
        if (bank.eval_means.shape != (reps, len(tapes)) or bank.tape_digest != _digest(tapes)
                or not np.isfinite(bank.eval_means).all()):
            raise ValueError("Bootstrap bank does not match evaluation tapes or replicate count")

    plan = _plan(q, d, tapes, F)
    draws = _draw_contrasts(q, d, F, bank)
    nominal_lo, nominal_hi, adj_lo, adj_hi = np.quantile(
        draws, [0.025, 0.975, alpha / 2, 1 - alpha / 2]
    )
    roots = plan["root_contrasts"]
    loo = (roots.sum() - roots) / (len(roots) - 1)
    # Hypothetical missed event after zero observed disagreements. At that
    # frequency stress a simultaneous adverse action flip in every column,
    # holding paid costs fixed. This is a sensitivity, not an economic CI.
    upper = -expm1(log(0.05) / len(roots))
    adverse_cost = float(F * abs(plan["D_bar"]).sum())
    return dict(**plan, statistical_status="approximate_crossed_paired_bootstrap",
                reps=reps, nominal_ci=(float(nominal_lo), float(nominal_hi)),
                simultaneous_ci=(float(adj_lo), float(adj_hi)), simultaneous_level=1 - alpha,
                bootstrap_variance=float(draws.var(ddof=1)),
                loo_min=float(loo.min()), loo_max=float(loo.max()),
                influential_root=int(np.argmax(abs(loo - plan["delta_hat"]))),
                influential_network=int(np.argmax(abs(plan["network_contributions"]))),
                rare_disagreement_upper_95=upper,
                rare_disagreement_scope="zero_occurrences_in_independent_roots",
                roots_with_disagreement=int(np.count_nonzero(plan["root_disagreement_counts"])),
                cost_scale_stress=upper * adverse_cost,
                one_extra_root_cost_stress=adverse_cost / len(roots))


def primary_family_inference(actions_va, paid_cost_va, comparators, eval_D_by_network, F, *,
                             dev_precision_passed, reps=50_000):
    """Evaluate the three locked primary comparisons using one bootstrap bank.

    Each comparator maps to (actions, paid costs). Supply a pre-confirmation
    precision decision per comparison, covering both development folds. Never
    select counts or override that decision using confirmation estimates.
    """
    if (set(comparators) != set(PRIMARY_COMPARATORS)
            or set(dev_precision_passed) != set(PRIMARY_COMPARATORS)
            or any(not isinstance(x, (bool, np.bool_)) for x in dev_precision_passed.values())):
        raise ValueError("Require all three primary comparisons and frozen precision decisions")
    tapes = _tapes(eval_D_by_network)
    bank = draw_bootstrap_bank(len(actions_va), tapes, reps=reps)
    results = {}
    for name in PRIMARY_COMPARATORS:
        actions_c, paid_c = comparators[name]
        result = crossed_paired_bootstrap(
            actions_va, actions_c, paid_cost_va, paid_c, tapes, F, reps=reps, bootstrap_bank=bank,
        )
        result["claim_supported"] = bool(dev_precision_passed[name] and result["simultaneous_ci"][1] < 0)
        results[name] = result
    return dict(contrasts=results, formal_fwer_guarantee=False,
                combined_claim_supported=all(x["claim_supported"] for x in results.values()))


def _hoeffding_interval(mean, n, lower, upper, alpha):
    """Two-sided fixed-time Hoeffding interval with an outward radius."""
    log_upper = log_interval(2 / alpha)[1]
    squared = (upper - lower)**2 * log_upper / (2 * n)
    ctx = Context(prec=64, rounding=ROUND_CEILING)
    # Decimal sqrt rounds to nearest. Its successor encloses the upper radius.
    radius = Fraction(ctx.next_plus(ctx.sqrt(ctx.divide(squared.numerator, squared.denominator))))
    return max(lower, mean - radius), min(upper, mean + radius)


def _outward(interval):
    lo, hi = interval
    return -upper_float(-lo), upper_float(hi)


def _audit_direction(values, mean_d, sign, bounds, alpha):
    lower, upper = map(exact_number, bounds)
    n = len(values)
    mean_z = sum(values, Fraction()) / n
    if lower == upper:
        hoeffding = eb = (lower, upper)
    else:
        hoeffding = _hoeffding_interval(mean_z, n, lower, upper, alpha / 2)
        eb_lo, eb_hi = empirical_bernstein_interval(values, lower, upper, alpha / 2)
        eb = max(lower, exact_number(eb_lo)), min(upper, exact_number(eb_hi))
    lo, hi = max(hoeffding[0], eb[0]), min(hoeffding[1], eb[1])
    # A confidence failure can produce disjoint intervals. In that case the
    # full proved support is still valid and preserves deterministic decisions.
    empty = lo > hi
    if empty:
        lo, hi = lower, upper
    classification = "SUPPORTED" if lo > 0 else "CONTRADICTED" if hi <= 0 else "UNRESOLVED"

    # Normal critical value on the paired studentized statistic. Only the
    # bounded intersection above is used for formal patch classification.
    se = float(np.std(np.asarray(values, dtype=float), ddof=1)) / sqrt(n)
    radius = -NormalDist().inv_cdf(float(alpha / 2)) * se
    gain = -sign * mean_d
    return dict(statistical_status="finite_sample_simultaneous_bounded",
                classification=classification, interval_alpha=float(alpha),
                alpha_per_method=float(alpha / 2), n_eval=n, mean_D=float(mean_d),
                mean_Z=float(mean_z), oriented_gain=float(gain),
                sign_error=gain < 0, submaterial_gain=gain > 0 and mean_z <= 0,
                bounded_interval=_outward((lo, hi)), empty_intersection=empty,
                hoeffding_interval=_outward(hoeffding), eb_interval=_outward(eb),
                studentized_status="approximate_studentized_paired",
                approximate_studentized_interval=(float(mean_z) - radius, float(mean_z) + radius))


def adjudicate_patches(eval_c_keep, eval_c_change, expected_b0, support_bounds, *,
                       alpha_family=0.05, total_two_sided_intervals=160) -> dict:
    """Audit both orientations at every eligible site using independent paired data.

    Supply vectors and a PairedBounds for one site, or mappings keyed by
    (network, intervention) for a catalog. A common b0 is also accepted.
    The returned keys are signs or (network, intervention, sign) triples.
    The two methods each spend half the per-direction error budget so their
    intersection preserves simultaneous coverage by a union bound. Sign and
    submaterial diagnostics describe the oriented point estimates only.
    """
    count = _count(total_two_sided_intervals, "total_two_sided_intervals", 2)
    # The declared default is exactly 1/20, including its Bonferroni split.
    alpha = Fraction(1, 20) if alpha_family == 0.05 else exact_number(alpha_family)
    if not 0 < alpha < 1:
        raise ValueError("Require 0 < alpha_family < 1")
    catalog = isinstance(eval_c_keep, Mapping)
    if catalog:
        sites = tuple(eval_c_keep)
        if any(not isinstance(site, tuple) or len(site) != 2 for site in sites):
            raise ValueError("Catalog keys must be (network, intervention) pairs")
        aligned = [eval_c_change, support_bounds]
        if isinstance(expected_b0, Mapping):
            aligned.append(expected_b0)
        if any(not isinstance(x, Mapping) or x.keys() != eval_c_keep.keys() for x in aligned):
            raise ValueError("Evaluation data, offsets and supports must cover the same sites")
    else:
        sites = (None,)
    if not sites or 2 * len(sites) > count:
        raise ValueError("The interval family must cover both signs of every eligible site")

    result = {}
    for site in sites:
        keep = eval_c_keep[site] if catalog else eval_c_keep
        change = eval_c_change[site] if catalog else eval_c_change
        b0 = expected_b0[site] if isinstance(expected_b0, Mapping) else expected_b0
        bounds = support_bounds[site] if catalog else support_bounds
        if not isinstance(bounds, PairedBounds):
            raise ValueError("A PairedBounds is required for each site")
        observations = [paired_values(k, c, b0, bounds) for k, c in zip(keep, change, strict=True)]
        if len(observations) < 2:
            raise ValueError("The paired studentized audit requires at least two observations")
        d, plus, minus = zip(*observations)
        mean_d = sum(d, Fraction()) / len(d)
        for sign, values, interval in ((1, plus, bounds.Z_plus), (-1, minus, bounds.Z_minus)):
            key = (*site, sign) if catalog else sign
            result[key] = _audit_direction(values, mean_d, sign, interval, alpha / count)
    return result


def summarize_patch_accounting(adjudications, patches_by_root, *, retained=0, declined=0) -> dict:
    """Count unique oriented sites once and actual patches on every deployment.

    Include empty root lists. Retained and declined are separate totals from
    the inspection ledger, which cannot be recovered from evaluation data.
    """
    by_root, unique, counts = {}, set(), Counter()
    for root, keys in patches_by_root.items():
        labels = Counter()
        for key in keys:
            unique.add(key)
            labels[adjudications[key]["classification"]] += 1
        by_root[root] = labels
        counts.update(labels)
    return dict(unique_site_counts=Counter(adjudications[key]["classification"] for key in unique),
                root_patch_counts=counts, counts_by_root=by_root,
                any_contradicted_by_root={r: c["CONTRADICTED"] > 0 for r, c in by_root.items()},
                unresolved_fraction=counts["UNRESOLVED"] / counts.total() if counts else None,
                retained=_count(retained, "retained", 0), declined=_count(declined, "declined", 0))
