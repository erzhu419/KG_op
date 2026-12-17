"""Deterministic contracts for Study 2 evidence, pricing and fixed-catalog inference."""

from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from math import exp, log, log1p, pi, sqrt
from statistics import NormalDist
from time import perf_counter

import numpy as np
import pytest

from shared_rule_simopt.discovery import des_evidence as evidence
from shared_rule_simopt.experiments import study2_inference as inference
from shared_rule_simopt.simulation.des_bounds import (
    PairedBounds, SupportViolationError, paired_contrast_and_materiality_bounds,
)
from shared_rule_simopt.simulation.des_rule_libraries import project_library
from shared_rule_simopt.simulation.inventory_contexts import development_contexts, intervention


def test_reference_normalization_and_complete_batch_caps():
    assert inference.K_STAR == 9625.215625
    assert inference.TAU_STAR_MS == 6.3409725
    assert inference.TAU_SIZE_MS == {
        "medium_6store": 4.919165, "large_12store": 7.762780, "fast_control": 0.330760,
    }
    assert inference.K_SIZE == {"medium_6store": 7377.09375, "large_12store": 11755.0015625}
    c_star, prices = inference.reference_block_prices()
    assert c_star == pytest.approx(float(Q(3650, 56) * Q("9625.215625") / 102400), rel=1e-14)
    for size, tau in inference.TAU_SIZE_MS.items():
        assert prices[size] == pytest.approx(c_star * tau / 6.3409725, rel=1e-14)
    for size, expected in (
        ("medium_6store", [1011, 1008, 1008]),
        ("large_12store", [1021, 1020, 1008]),
    ):
        price, scale = prices[size], inference.K_SIZE[size]
        assert [inference.inspection_cap(3650 / 56, price, scale, b) for b in (1, 4, 16)] == expected
        assert inference.inspection_cap(36500 / 56, price, scale, 16) == 2048
    assert inference.inspection_cap(1, 1, 399, 4) == 0
    assert inference.inspection_cap(1, 1, 400, 4) == 4
    for args in ((1, 0, 400, 4), (1, 1, 0, 4), (1, 1, 400, 2)):
        with pytest.raises(ValueError):
            inference.inspection_cap(*args)


def test_price_horizon_equivalence_and_break_even_tradeoffs():
    c_star, _ = inference.reference_block_prices()
    scenarios = [(c_star, 365 / 56), (10 * c_star, 3650 / 56), (c_star, 3650 / 56)]
    assert inference.deduplicate_price_horizon_scenarios(scenarios) == [scenarios[0], scenarios[2]]
    crossover = inference.breakeven_exposure_H
    assert crossover(15, 6) == 140
    assert crossover(15, 6, h=8) == 20
    assert crossover(-15, -6) == 140
    for cost, savings in ((-1, 0), (0, 1), (-1, 1)):
        assert crossover(cost, savings) == "dominates_at_all_H"
        assert crossover(-cost, -savings) == "dominated_at_all_H"
    assert crossover(0, 0) == "no_positive_crossover"


def test_portfolio_loss_charges_each_paid_pair_once_and_scores_all_actions():
    actions = [[0, 1], [0, 0], [1, 1], [0, 1]]
    paid = [[4, 8], [8, 8], [16, 0], [0, 0]]
    costs = inference.portfolio_loss(actions, paid, [2, 3], [2, -3], [100, 100], [2, 4], 2)
    np.testing.assert_array_equal(costs, [422, 438, 418, 390])


def _paired_problem():
    # Signed q rows are (1,-1), (1,0), (-1,0), (1,-1). The two banks have
    # means (2,4), sample variances (2,9) and different numbers of blocks.
    a = np.array([[0, 1], [0, 0], [1, 1], [0, 1]], dtype=np.uint8)
    c = np.array([[1, 0], [1, 0], [0, 1], [1, 0]], dtype=np.uint8)
    return a, c, [3, 2, 1, 4], [1, 2, 2, 1], [[1, 3], [1, 4, 7]], 2


def test_signed_cost_estimand_variance_and_precision_target():
    plan = inference.paired_contrast_and_planning_variance(*_paired_problem())
    # The four paired root costs are -2, 4, -5, -1. Their variance is 14.
    assert plan["delta_hat"] == -1
    assert plan["optimization_roots"] == 14 / 4
    assert plan["evaluation_blocks"] == 2 / 2 + 9 / 3
    assert plan["V_plan"] == 7.5
    np.testing.assert_array_equal(plan["q_bar"], [0.5, -0.5])
    np.testing.assert_array_equal(plan["disagreement_counts"], [4, 2])

    check = inference.check_precision_target(plan, 2, 1000)
    assert check["target"] == 2
    assert check["half_width"] == pytest.approx(NormalDist().inv_cdf(1 - .05 / 6) * sqrt(7.5))
    assert not check["meets_target"] and check["dominant_component"] == "evaluation_blocks"
    a, c, pa, pc, _, f = _paired_problem()
    fixed = inference.paired_contrast_and_planning_variance(a, c, pa, pc, [[2, 2], [4, 4]], f)
    check = inference.check_precision_target(fixed, 2, 10000)
    assert check["meets_target"] and check["dominant_component"] == "optimization_roots"


def test_paired_analysis_rejects_invalid_actions_or_misaligned_and_nonfinite_data():
    args = _paired_problem()
    for index, replacement in (
        (0, [[2, 1]] * 4), (1, [[0, 0]] * 3), (2, [1, 2, 3]), (3, [0, 0, np.inf, 1]),
        (4, [[1, 2]]), (4, [[1], [2, 3]]), (4, [[1, 2], [np.nan, 3]]),
    ):
        with pytest.raises(ValueError):
            inference.paired_contrast_and_planning_variance(*args[:index], replacement, *args[index+1:])


def test_shared_bootstrap_indices_preserve_whole_roots_and_one_bank_per_network():
    a, c, pa, pc, bank, f = _paired_problem()
    roots = np.array([[0, 0, 0, 0], [2, 2, 2, 2], [1, 1, 3, 3], [0, 1, 2, 3]])
    draws = [np.array([[0, 0], [1, 1], [0, 1], [0, 1]]),
             np.array([[1, 1, 1], [2, 2, 2], [0, 0, 0], [0, 1, 2]])]
    boot = inference.crossed_paired_bootstrap
    result = boot(a, c, pa, pc, bank, f, reps=4, bootstrap_indices=(roots, draws))
    reverse = boot(c, a, pc, pa, bank, f, reps=4, contrast_id="opposite",
                   bootstrap_indices=(roots, draws))
    # The third replicate has mean paid difference 1.5, mean q (1,-.5),
    # and a common evaluation bank with means (2,1) across the four roots.
    expected = [-4, -7, 4.5, -1]
    assert result["statistical_status"] == "approximate_crossed_paired_bootstrap"
    assert result["simultaneous_level"] == 1 - .05 / 3
    assert result["delta_hat"] == -1
    assert result["bootstrap_variance"] == pytest.approx(np.var(expected, ddof=1))
    for field, tail in (("nominal_ci", .025), ("simultaneous_ci", .05 / 6)):
        assert result[field] == pytest.approx(np.quantile(expected, [tail, 1 - tail]))
        assert reverse[field] == pytest.approx(-np.asarray(result[field])[::-1])
    assert result["loo_min"] == pytest.approx(-8 / 3)
    assert result["loo_max"] == pytest.approx(1 / 3)
    assert result["influential_root"] == result["influential_network"] == 1
    np.testing.assert_array_equal(result["root_disagreement_counts"], [2, 1, 1, 2])
    with pytest.raises(ValueError):
        boot(a, c, pa, pc, bank, f, reps=4, bootstrap_indices=(roots, draws[::-1]))


def test_sha256_bootstrap_replay_and_zero_disagreement_sensitivity():
    a, c, pa, pc, tape, f = _paired_problem()
    reps = 32
    data = b"".join(len(x).to_bytes(8, "big") + x for x in (b"P5-S2-bootstrap-v1", b"primary"))
    entropy = np.frombuffer(sha256(data).digest(), dtype="<u4")
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    bank = inference.draw_bootstrap_bank(4, tape, reps=reps)
    np.testing.assert_array_equal(bank.roots, rng.integers(4, size=(reps, 4), dtype=np.int32))
    for j, row in enumerate(tape):
        indices = rng.integers(len(row), size=(reps, len(row)), dtype=np.int32)
        np.testing.assert_array_equal(bank.eval_means[:, j], np.asarray(row)[indices].mean(axis=1))
    boot = inference.crossed_paired_bootstrap
    original = boot(a, c, pa, pc, tape, f, reps=reps)
    replay = boot(a, c, pa, pc, tape, f, reps=reps, bootstrap_bank=bank, contrast_id="matched")
    np.testing.assert_array_equal(original["nominal_ci"], replay["nominal_ci"])
    same = boot(a, a, pa, pa, tape, f, reps=reps, bootstrap_bank=bank)
    np.testing.assert_array_equal(same["disagreement_counts"], [0, 0])
    limit = 1 - .05**.25
    assert same["rare_disagreement_upper_95"] == pytest.approx(limit)
    assert same["cost_scale_stress"] == pytest.approx(2 * (2 + 4) * limit)
    with pytest.raises(ValueError):
        boot(a, c, pa, pc, [tape[0], [7, 4, 1]], f, reps=reps, bootstrap_bank=bank)


def test_fifty_thousand_crossed_replicates_match_analytical_variance_quickly():
    n = 128
    a = np.zeros((n, 1))
    c = np.arange(n).reshape(-1, 1) % 2
    # d alternates between -1 and 1, q between 0 and 1. D has values +/-2.
    # Conditional bootstrap variance is 2/n + 1/n^2 including interaction.
    start = perf_counter()
    result = inference.crossed_paired_bootstrap(
        a, c, 2 * c[:, 0], np.ones(n), [[-2, 2] * (n // 2)], 1,
    )
    elapsed = perf_counter() - start
    assert elapsed < 2
    assert result["reps"] == 50_000
    assert result["delta_hat"] == 0
    assert result["V_plan"] == pytest.approx(2 / (n - 1))
    assert result["bootstrap_variance"] == pytest.approx(2 / n + 1 / n**2, rel=.025)
    assert result["bootstrap_variance"] == pytest.approx(result["V_plan"], rel=.025)


def _patch_bounds(radius=8):
    # With C'_k=0 and b0=100, the two orientations are -D-1 and D-1.
    arms = (-radius, radius)
    z = (-radius - 1, radius - 1)
    return PairedBounds((0, 0), arms, arms, z, z)


def test_patch_audit_both_orientations_with_simultaneous_error_budget():
    change = {("one", "B"): [-7] * 128, ("two", "P"): [7] * 128}
    results = inference.adjudicate_patches(
        {key: [0] * 128 for key in change}, change,
        {key: 100 for key in change}, {key: _patch_bounds() for key in change},
    )
    assert len(results) == 4
    alpha = .05 / 160
    radius = 16 * sqrt(log(4 / alpha) / (2 * 128))
    for (network, arm), sign in zip(change, (-1, 1)):
        good = results[network, arm, sign]
        bad = results[network, arm, -sign]
        assert good["classification"] == "SUPPORTED"
        assert bad["classification"] == "CONTRADICTED"
        assert good["mean_Z"] == 6 and bad["mean_Z"] == -8
        assert good["mean_D"] == -7 * sign
        assert bad["sign_error"] and not bad["submaterial_gain"]
        assert good["interval_alpha"] == pytest.approx(alpha)
        assert good["alpha_per_method"] == pytest.approx(alpha / 2)
        assert good["hoeffding_interval"] == pytest.approx((6 - radius, 7))
        lower, upper = evidence.empirical_bernstein_interval([6] * 128, -9, 7, alpha / 2)
        assert good["eb_interval"] == pytest.approx((lower, min(7, upper)))
        assert good["bounded_interval"] == pytest.approx((max(6 - radius, lower), min(7, upper)))


def test_patch_zero_boundary_submaterial_gain_and_paired_studentization():
    adjudicate = inference.adjudicate_patches
    small = adjudicate([0] * 4, [-Q(1, 4)] * 4, 100, _patch_bounds(1))[-1]
    assert small["bounded_interval"][1] == 0
    assert small["classification"] == "CONTRADICTED"
    assert small["submaterial_gain"] and not small["sign_error"]
    uncertain = adjudicate([0] * 3, [-2, -1, 0], 100, _patch_bounds())[-1]
    assert uncertain["classification"] == "UNRESOLVED"
    assert uncertain["mean_Z"] == 0
    assert uncertain["studentized_status"] == "approximate_studentized_paired"
    assert uncertain["statistical_status"] == "finite_sample_simultaneous_bounded"
    width = NormalDist().inv_cdf(1 - .05 / 320) / sqrt(3)
    assert uncertain["approximate_studentized_interval"] == pytest.approx((-width, width))


def test_adjudication_checks_every_observation_and_family_size():
    adjudicate = inference.adjudicate_patches
    for bad in (8 + Q(1, 10**24), float("nan")):
        with pytest.raises(SupportViolationError):
            adjudicate([0, 0], [0, bad], 100, _patch_bounds())
    with pytest.raises(ValueError):
        adjudicate([0, 0], [0, 0, 0], 100, _patch_bounds())
    with pytest.raises(ValueError):
        adjudicate([0, 0], [0, 0], 100, _patch_bounds(), total_two_sided_intervals=1)


def test_patch_counts_distinguish_unique_sites_from_repeated_root_decisions():
    a, b, c = ("a", "B", -1), ("b", "B", 1), ("c", "B", 1)
    labels = {a: {"classification": "SUPPORTED"}, b: {"classification": "CONTRADICTED"},
              c: {"classification": "UNRESOLVED"}}
    summary = inference.summarize_patch_accounting(
        labels, {0: [a, b], 1: [a, c], 2: []}, retained=3, declined=2,
    )
    assert summary["unique_site_counts"]["SUPPORTED"] == 1
    assert summary["root_patch_counts"]["SUPPORTED"] == 2
    assert summary["any_contradicted_by_root"] == {0: True, 1: False, 2: False}
    assert summary["unresolved_fraction"] == .25
    assert summary["retained"] == 3 and summary["declined"] == 2


def test_exact_materiality_and_full_support_include_both_orientations():
    # Unit resolution would be lost by forming the raw costs as binary floats.
    b0 = 10**80
    k, c = 100 - b0, 99 - b0 - Q(1, 10**30)
    assert evidence.materiality_value(k, c, b0, -1) == Q(1, 10**30)
    assert evidence.materiality_value(k, c, b0, 1) == -2 - Q(1, 10**30)
    assert evidence.materiality_value(0, -3, 100, -1, bounds=_patch_bounds()) == 2
    assert evidence.paired_values(0, -3, 100, _patch_bounds()) == (3, -4, 2)
    for sign in (0, True, 1.0, 2):
        with pytest.raises(ValueError):
            evidence.materiality_value(0, 0, 0, sign)
    for args in ((np.nan, 0, 0), (0, -np.inf, 0), (0, 0, np.inf)):
        with pytest.raises(SupportViolationError):
            evidence.materiality_value(*args, -1)
    with pytest.raises(SupportViolationError):
        evidence.materiality_value(k, c, b0, -1, bounds=(-1, 0))
    for field in ("change", "D", "Z_plus", "Z_minus"):
        bad = _patch_bounds()._replace(**{field: (0, 0)})
        with pytest.raises(SupportViolationError):
            evidence.materiality_value(0, -3, 100, -1, bounds=bad)


def test_support_power_ceiling_and_exact_half_power_screen():
    ceiling = evidence.support_power_ceiling_float
    assert ceiling(.05, 0, 10, 2048) == .05
    assert ceiling(.05, 2, 3, 0) == .05
    assert ceiling(.05, 2, 3, 4) == pytest.approx(.05 * (5 / 3)**4)
    assert ceiling(.05, 10**600, Q(1, 10**500), 2080) == 1
    assert ceiling(.05, 1, 1, 10**600) == 1
    for args in ((0, 1, 1, 1), (.05, -1, 1, 1), (.05, 1, 0, 1), (.05, 1, 1, -1)):
        with pytest.raises(ValueError):
            ceiling(*args)
    result = evidence.feasibility_screen(Q(1, 8), 3, -1, 1, 2)
    assert result.screen_pass and result.signal_exceeds_upper
    assert result.g_eff == 1 and "EXCEEDS_UPPER" in result.reason
    assert result.power_ceiling == pytest.approx(0.5)
    lower = evidence.feasibility_screen(Q(1, 8) - Q(1, 10**40), 1, -1, 1, 2)
    assert not lower.screen_pass and not lower.signal_exceeds_upper


VALID = (evidence.CertifiedMixtureBetting, evidence.EmpiricalBernsteinCS)


@pytest.mark.parametrize("engine", VALID)
@pytest.mark.parametrize("batch", (1, 4, 16))
def test_support_edges_and_zero_lower_full_batch(engine, batch):
    options = dict(sign=1, expected_b0=0, batch_size=batch, n_cap=2 * batch, m_e=16)
    skipped = engine(lower_l=-1, upper_u=0, **options).run([])
    assert (skipped.status, skipped.patch, skipped.paid_blocks) == ("IMPOSSIBLE_SKIP", False, 0)
    exact = engine(lower_l=1, upper_u=1, **options).run([])
    assert (exact.status, exact.action, exact.paid_blocks) == ("DETERMINISTIC_CERTIFIED", 0, 0)
    test = engine(lower_l=0, upper_u=1, **options)
    observations = iter([(0, 0), (0, Q(1, 10**100))] + [(0, 0)] * (2 * batch))
    result = test.run(observations)
    assert result.status == "PATCHED_ZERO_LOWER" and result.patch
    assert result.first_crossing_visit == 2 and result.paid_blocks == max(batch, 2)
    assert result.batch_overshoot == max(0, batch - 2)
    assert result.unspent == 2 * batch - result.paid_blocks
    assert len(list(observations)) == 2 + result.unspent
    assert result.alpha_j == Q(1, 320)
    assert result.formal_fwer_guarantee and result.protection_scope == "conditional_on_fit"
    assert test.run([(0, 0)] * (2 * batch)).status == "CAP_RETAIN"


@pytest.mark.parametrize("engine", VALID)
def test_certified_screen_and_paired_ungated_diagnostic(engine):
    options = dict(sign=1, expected_b0=0, lower_l=-1, upper_u=100, n_cap=16,
                   batch_size=4, g_star=Q(1, 1000))
    screened = engine(**options).run([])
    assert screened.status == "SCREEN_SKIP" and screened.unspent == 16
    direct = engine(**options, use_feasibility_screen=False).run([(0, 100)] * 16)
    assert direct.screen == screened.screen and not direct.screen.screen_pass
    assert direct.patch and direct.action == 0
    options.update(g_star=101)
    passed = engine(**options).run([(0, 100)] * 16)
    assert passed.screen.screen_pass and passed.screen.signal_exceeds_upper
    assert passed.first_crossing_visit == direct.first_crossing_visit
    empty = engine(**dict(options, n_cap=0)).run([])
    assert empty.status == "BELOW_FIRST_LOOK" and not empty.patch


@pytest.mark.parametrize("engine", VALID)
def test_batch_contract_rejects_short_stream_and_invalid_discarded_tail(engine):
    options = dict(sign=-1, expected_b0=0, lower_l=0, upper_u=10, d_bounds=(0, 2),
                   n_cap=4, batch_size=4)
    test = engine(**options)
    with pytest.raises(ValueError, match="Incomplete"):
        test.run([(0, -1)] * 3)
    for tail in (np.nan, -2 - Q(1, 10**30), 1):
        with pytest.raises(SupportViolationError):
            test.run([(0, -1)] * 3 + [(0, tail)])
    for overrides in (dict(batch_size=2), dict(n_cap=5), dict(n_cap=2084)):
        with pytest.raises(ValueError):
            engine(**dict(options, **overrides))
    with pytest.raises(SupportViolationError):
        engine(**dict(options, lower_l=2, upper_u=1))


def test_betting_five_components_and_verified_near_threshold_equality():
    def run(values, alpha=Q(1, 20)):
        test = evidence.CertifiedMixtureBetting(
            sign=1, expected_b0=0, lower_l=-1, upper_u=100, alpha_j=alpha,
            n_cap=len(values), use_feasibility_screen=False,
        )
        return test.run((0, x) for x in values)

    values = [1, -1, Q(1, 4), 0, Q(-1, 2)]
    wealth = np.ones(5)
    for t, x in enumerate(values, 1):
        wealth *= 1 + float(x) * np.array([.1, .5, .9, .99, 1 / sqrt(t + 1)])
    result = run(values)
    assert result.statistical_status == "finite_sample_anytime_valid"
    assert result.log_wealth == pytest.approx(log(wealth.mean()), abs=1e-14)
    # At visit three all active multipliers are rational, including 1/sqrt(4).
    tie = Q(19 * 500, 299)
    epsilon = Q(1, 10**40)
    assert run([0, 0, tie]).patch
    assert not run([0, 0, tie - epsilon]).patch
    assert run([0, 0, tie + epsilon]).first_crossing_visit == 3
    # Rational neighbors bracket the irrational first-visit boundary.
    root_low = Q("0.70710678118654752440084436210484903928483593768847")
    assert run([95 / (Q(249, 100) + root_low)]).patch
    assert not run([95 / (Q(249, 100) + root_low + Q(1, 10**50))]).patch


@pytest.mark.parametrize("batch", (1, 4, 16))
@pytest.mark.parametrize("engine", VALID)
def test_uncertain_support_crossings_record_first_visit_and_charge_dispatch(engine, batch):
    common = dict(sign=-1, expected_b0=0, lower_l=-1, upper_u=1, n_cap=32,
                  use_feasibility_screen=False)
    tape = [(0, -1)] * 32
    first = engine(batch_size=1, **common).run(tape).paid_blocks
    assert 1 < first < 32
    result = engine(batch_size=batch, **common).run(tape)
    assert result.first_crossing_visit == first
    assert result.paid_blocks == (first + batch - 1) // batch * batch
    assert result.batch_overshoot == result.paid_blocks - first
    assert result.patch and result.action == 1
    if engine is evidence.EmpiricalBernsteinCS:
        assert result.statistical_status == "finite_sample_anytime_valid_support_dependent"
        assert result.interval[0] > 0
        before = evidence.empirical_bernstein_interval([1] * (first - 1), -1, 1, Q(1, 20))
        assert before[0] <= 0


def test_eb_equation_15_predictable_recursion_and_uncapped_transition():
    alpha = .05
    values = [-3, 7] * 127 + [5, 7, 7]
    mean, variance, total, ss = .5, .25, .5, .25
    sx = sl = penalty = 0.
    for t, z in enumerate(values, 1):
        x = (z + 3) / 10
        lam = min(.5, sqrt(2 * log(2 / alpha) / (variance * t * log(t + 1))))
        sx += lam * x
        sl += lam
        penalty += 4 * (x - mean)**2 * ((-log1p(-lam) - lam) / 4)
        total += x
        mean = total / (t + 1)
        ss += (x - mean)**2
        variance = ss / (t + 1)
    assert lam < .5
    expected = tuple(-3 + 10 * (sx + s * (log(2 / alpha) + penalty)) / sl for s in (-1, 1))
    assert evidence.empirical_bernstein_interval(values, -3, 7, alpha) == pytest.approx(
        expected, abs=1e-12,
    )
    assert evidence.empirical_bernstein_interval([0], 0, 0, alpha) == (0, 0)


def test_eb_one_step_supermartingale_extreme_two_point_nulls():
    for lo, hi in ((0, 1), (0, .001), (.999, 1), (.25, .75)):
        for p in (0, 1e-12, .001, .2, .5, .999, 1 - 1e-12, 1):
            mu = p * hi + (1 - p) * lo
            for predictor in (0, 1e-12, .25, .5, .9, 1 - 1e-12, 1):
                for lam in (0, 1e-12, .1, .5, .99, 1 - 1e-12):
                    psi = (-log1p(-lam) - lam) / 4
                    expectation = sum(
                        weight * exp(lam * (x - mu) - 4 * (x - predictor)**2 * psi)
                        for x, weight in ((lo, 1 - p), (hi, p))
                    )
                    assert expectation <= 1 + 5e-16


@pytest.mark.parametrize("batch", (1, 4, 16))
def test_va_batch_end_only_no_guarantee_and_regularized_variance(batch):
    test = evidence.VarianceAdaptiveInspector(
        expected_b0=100, sign=-1, support_bounds=_patch_bounds(20),
        batch_size=batch, n_cap=16, v_0=2, t=3,
    )
    for z, status in ((4, "PATCHED"), (-4, "EARLY_RETAIN")):
        result = test.run([(0, -z - 1)] * 16)
        n = max(8, batch)
        assert result.paid_blocks == result.first_crossing_visit == n
        assert result.status == status and result.patch == (z > 0)
        assert result.statistic == pytest.approx(sqrt(n) * z / sqrt(8 / (n + 3)))
        assert not result.formal_fwer_guarantee and result.batch_overshoot == 0
        assert result.statistical_status == "practical_heuristic_no_fwer_guarantee"
    # The partial prefix of eight would switch if the 16-block batch peeked.
    canceled = test.run([(0, -5)] * 8 + [(0, 3)] * 8)
    if batch == 16:
        assert canceled.status == "CAP_RETAIN" and canceled.statistic == 0
        assert canceled.first_crossing_visit is None
    else:
        assert canceled.patch and canceled.paid_blocks == 8


def test_va_variance_selection_first_look_and_nonconstant_statistics():
    assert evidence.development_variance([0, 1, 5, 2, 3], [7]) == Q(5, 2)
    assert evidence.development_variance([], [0, 3, 5]) == 4
    assert evidence.development_variance([0], [0]) == 1
    options = dict(expected_b0=0, sign=1, lower_l=-2, upper_u=3, batch_size=4, v_0=2, t=4)
    short = evidence.VarianceAdaptiveInspector(n_cap=4, **options).run([])
    assert short.status == "BELOW_FIRST_LOOK" and short.paid_blocks == 0
    assert not short.formal_fwer_guarantee and not short.patch
    values = [3, -2] * 4
    result = evidence.VarianceAdaptiveInspector(n_cap=8, **options).run((0, v) for v in values)
    regularized = (4 * 2 + 7 * np.var(values, ddof=1)) / 11
    assert result.status == "CAP_RETAIN"
    assert result.statistic == pytest.approx(sqrt(8) * .5 / sqrt(regularized))
    for bad in (dict(v_0=0), dict(t=1), dict(t=5)):
        with pytest.raises(ValueError):
            evidence.VarianceAdaptiveInspector(**dict(options, **bad))


def _centered_bounds(radius=1):
    interval = (-radius, radius)
    return PairedBounds((0, 0), interval, interval, interval, interval)


def test_valid_reuse_selected_fit_crossing_and_continuation_without_restarts():
    reuse = evidence.SimultaneousReuseCertified(
        m_e=2, expected_b0=0, support_bounds=_centered_bounds(),
        n_fit=12, n_cap=4, batch_size=4,
    )
    prefix = [(0, 1)] * 12
    result = reuse.run(prefix, [], lambda observed: 1 if len(observed) == 12 else -1)
    assert result.protection_scope == "unconditional_over_fit_and_inspection"
    assert result.patch and result.formal_fwer_guarantee and result.alpha_j == Q(1, 80)
    assert result.paid_blocks == result.fit_blocks == 12
    assert result.first_crossing_visit == result.fit_crossings[0] < 12
    assert result.fit_crossings[1] is None
    opposite = reuse.run(prefix, [(0, -1)] * 4, -1)
    assert not opposite.patch and opposite.fit_crossings == result.fit_crossings
    assert opposite.paid_blocks == 16 and opposite.unspent == 0

    partial = evidence.SimultaneousReuseCertified(
        m_e=2, expected_b0=0, support_bounds=_centered_bounds(),
        n_fit=4, n_cap=8, batch_size=4,
    ).run(prefix[:4], prefix[4:], 1)
    assert partial.first_crossing_visit == result.first_crossing_visit
    assert partial.paid_blocks == 4 * ((result.first_crossing_visit + 3) // 4)


def test_simultaneous_reuse_unconditional_null_bound_by_exact_enumeration():
    # At either sign E[Z]=0. Select adaptively on the fit. Enumerate the
    # complete finite support, including outcomes unused after early stops.
    reuse = evidence.SimultaneousReuseCertified(
        m_e=1, expected_b0=0, support_bounds=_centered_bounds(),
        n_fit=4, n_cap=4, batch_size=4,
    )
    errors = 0
    for path in product((-1, 1), repeat=8):
        pairs = [(0, x) for x in path]
        sign = 1 if sum(path[:4]) >= 0 else -1
        errors += reuse.run(pairs[:4], pairs[4:], sign).patch
    assert 0 < Q(errors, 2**8) <= 2 * reuse.alpha_dir == Q(1, 20)


@pytest.mark.parametrize("engine", (evidence.DirectLocalBetting, evidence.DirectLocalVA))
@pytest.mark.parametrize("fallback", (0, 1))
def test_direct_races_use_both_fallback_orientations_and_different_targets(engine, fallback):
    options = dict(expected_b0=100, support_bounds=_patch_bounds(1), batch_size=4,
                   fallback_action=fallback)
    if engine is evidence.DirectLocalVA:
        options.update(t=2, v_0=1)
    stream = [(0, 2 * fallback - 1)] * 16
    test = engine(**options)
    assert test.n_cap == 2080
    raw = test.run(stream)
    assert raw.patch and raw.action == 1 - fallback and raw.paid_blocks <= 16
    assert raw.formal_fwer_guarantee == (engine is evidence.DirectLocalBetting)
    material = engine(**options, target="Z", n_cap=16).run(stream)
    assert not material.patch and material.action == fallback
    assert material.status == ("IMPOSSIBLE_SKIP" if engine is evidence.DirectLocalBetting
                               else "CAP_RETAIN")
    with pytest.raises(ValueError):
        engine(**options, n_cap=2084)


def _catalog(m=2):
    return dict(expected_b0=[0] * m, support_bounds=[_centered_bounds(20)] * m)


def test_pooled_grid_fit_rounding_alias_tie_and_charged_override():
    grid = list(evidence.PooledPlusLocalOverrideDES.grid())
    assert len(grid) == 40 and {x["f_frac"] for x in grid} == {0, .25, .5, 1}
    assert any(x.get("t_patch") == 4 and x.get("t_retain") == 2 for x in grid)
    options = dict(rules=[[1, 1], [0, 0], [1, 1]], f=4, f_frac=.25,
                   batch_size=4, n_cap=8, **_catalog())
    # Equal total scores. The first original rule wins. Both local scores
    # stop at the end of the fit, using the already paid four observations.
    prefix = [[(0, -2)] * 4, [(0, 2)] * 4]
    result = evidence.PooledPlusLocalOverrideDES(**options).run(prefix, [[], []])
    assert result.rule_id == 0 and result.fitted == (1, 1)
    assert result.actions == (1, 0) and result.statuses == ("EARLY_RETAIN", "PATCHED")
    assert result.paid_blocks == result.fit_blocks == (4, 4)
    assert result.unspent == (4, 4) and not result.formal_fwer_guarantee
    skip = evidence.PooledPlusLocalOverrideDES(**options, skip_override=True).run(prefix, [[], []])
    assert skip.actions == skip.fitted and skip.statuses == ("SKIP_OVERRIDE",) * 2
    assert skip.paid_blocks == result.paid_blocks


def test_pooled_zero_fit_transfer_asymmetric_thresholds_and_fresh_batches():
    options = dict(rules=[[0, 0], [1, 1]], f=16, f_frac=0,
                   batch_size=4, n_cap=8, **_catalog())
    with pytest.raises(ValueError):
        evidence.PooledPlusLocalOverrideDES(**options)
    # Each first look has magnitude 3. Low retain stops, high switch continues.
    fresh = [[(0, -2)] * 3 + [(0, 0)] + [(0, -2)] * 4, [(0, 2)] * 3 + [(0, 0)]]
    result = evidence.PooledPlusLocalOverrideDES(
        **options, dev_rule=0, t_patch=4, t_retain=2,
    ).run([[], []], fresh)
    assert result.fitted == (0, 0) and result.actions == (1, 0)
    assert result.fit_blocks == (0, 0) and result.paid_blocks == (8, 4)
    assert result.statuses == ("PATCHED", "EARLY_RETAIN")
    partial = evidence.PooledPlusLocalOverrideDES(
        **dict(options, f_frac=.25), t_patch=4, t_retain=2,
    ).run([[(0, 0)] * 4] * 2, [[(0, 0)] * 4] * 2)
    assert partial.paid_blocks == (8, 8) and partial.statuses == ("CAP_RETAIN",) * 2


def test_contextual_conjugate_update_and_exact_single_component_batch_value():
    # With one known positive component D has prior N(1,1), unit observation
    # variance. Before observing, the future posterior mean is N(1,4/5).
    sd = sqrt(4 / 5)
    value = sd * exp(-1 / (2 * sd**2)) / sqrt(2 * pi) - NormalDist().cdf(-1 / sd)
    settings = dict(rules=[[1]], eps=0, dev_variance=1, F=2,
                    batch_size=4, n_cap=4, **_catalog(1))
    expensive = evidence.ContextualRSDES(**settings, c_j=value / 2 + 1e-8).run([[]])
    assert expensive.actions == (1,) and expensive.paid_blocks == (0,)
    assert expensive.statuses == ("NONPOSITIVE_GAIN",)
    cheap = evidence.ContextualRSDES(**settings, c_j=value / 2 - 1e-8).run([[(0, 2)] * 4])
    assert cheap.posterior_means == pytest.approx((-7 / 5,))
    assert cheap.statuses == ("CAP",) and cheap.actions == (0,)
    assert cheap.paid_blocks == (4,) and cheap.unspent == (0,)
    assert not cheap.formal_fwer_guarantee


def test_contextual_distinct_vector_prior_network_ties_and_cross_site_value():
    settings = dict(dev_variance=[1, 1], F=1, batch_size=1, n_cap=1, **_catalog())
    rules = [[0, 0], [1, 1], [1, 1]]
    # Prior on each mean is an equal mixture of N(-1,1) and N(1,1).
    # Observing one site also improves decisions at its correlated partner.
    p = NormalDist().cdf(1 / sqrt(2))
    local = p - .5 + exp(-.25) / (4 * sqrt(pi))
    price = local + .5 * (p - .5)
    for library in (rules, rules[:2]):
        shared = evidence.ContextualRSDES(library, eps=0, c_j=price, **settings)
        result = shared.run([[(0, -5)], [(0, 5)]])
        assert result.purchases == (0,) and result.paid_blocks == (1, 0)
        assert result.actions == (1, 1)
        assert result.posterior_means[1] == pytest.approx((exp(5) - 1) / (exp(5) + 1))
    independent = evidence.ContextualRSDES(rules, eps=.5, c_j=price, **settings).run([[], []])
    assert independent.purchases == () and independent.actions == (0, 0)
    assert independent.posterior_means == (0, 0)
    second = evidence.ContextualRSDES(rules, eps=.1, c_j=[10, .01], **settings)
    assert second.run([[], [(0, 2)]]).purchases == (1,)


@pytest.mark.parametrize("name,expected", [
    ("raise_safety_buffer", (4, 5)), ("disruption_expediting", (4, 3)),
    ("priority_allocation", (4, 4)),
])
def test_metadata_only_development_screen_matches_section_five(name, expected):
    contexts = development_contexts()
    library = project_library(contexts, name, "S_dev")
    alpha = Q(1, 20 * sum(library.eligibility_mask))
    prices = inference.reference_block_prices().c_j
    counts = {h: [0, 0] for h in (365, 3650, 36500)}
    for ctx, eligible in zip(contexts, library.eligibility_mask):
        if not eligible:
            continue
        bounds = paired_contrast_and_materiality_bounds(ctx.network, *intervention(ctx, name))
        k_size = inference.K_SIZE[ctx.scale]
        for horizon, passes in counts.items():
            cap = inference.inspection_cap(horizon / 56, prices[ctx.scale], k_size, 4)
            for i, interval in enumerate((bounds.Z_plus, bounds.Z_minus)):
                passes[i] += evidence.feasibility_screen(alpha, .01 * k_size, *interval, cap).screen_pass
    assert counts == {365: [0, 0], 3650: [0, 0], 36500: list(expected)}


def test_public_library_structural_ties_never_draw_or_change():
    contexts = development_contexts()
    library = project_library(contexts, "P", "S_dev")
    streams = [[(0, -1)] * 4 if flag else [] for flag in library.eligibility_mask]
    options = dict(rules=library, **_catalog(len(contexts)), n_cap=4)
    pooled = evidence.PooledPlusLocalOverrideDES(**options, f=4, f_frac=1)
    fit = pooled.run(streams, [[]] * len(contexts))
    assert fit.rule_id == "P1" and fit.fitted == library.vectors["P1"]
    contextual = evidence.ContextualRSDES(**options, eps=.1, dev_variance=1, F=1, c_j=1e6)
    transfer = contextual.run([[]] * len(contexts))
    for j, eligible in enumerate(library.eligibility_mask):
        if not eligible:
            for result in (fit, transfer):
                assert result.actions[j] == result.paid_blocks[j] == result.unspent[j] == 0
                assert result.statuses[j] == "STRUCTURAL_TIE"


@pytest.mark.parametrize("sign", (-1, 1))
def test_va_threshold_with_a_sub_float_difference(sign):
    # At visit eight with v0=11/2 and a constant sample of magnitude 1
    # the studentized score has magnitude exactly 2.
    test = evidence.VarianceAdaptiveInspector(
        expected_b0=0, sign=1, lower_l=-1, upper_u=1,
        batch_size=4, n_cap=8, v_0=Q(11, 2), t=2,
    )
    assert test.run([(0, sign)] * 8).first_crossing_visit == 8
    below = test.run([(0, sign * (1 - Q(1, 10**40)))] * 8)
    assert below.status == "CAP_RETAIN" and below.first_crossing_visit is None


@pytest.mark.parametrize("eps", (.01, .1, .2, .3))
def test_contextual_symmetric_prior_retains_on_an_exact_tie(eps):
    control = evidence.ContextualRSDES(
        [[1], [0], [1]], eps=eps, dev_variance=1, F=1, c_j=100, **_catalog(1),
    )
    result = control.run([[]])
    assert result.actions == (0,) and result.posterior_means == (0.0,)


def test_precision_grid_projects_dev_contributions_and_exhausts_only_declared_counts():
    plan = inference.paired_contrast_and_planning_variance(*_paired_problem())
    path = inference.project_precision_grid(plan, 2, 1)
    assert [(x["R"], x["N"]) for x in path] == [
        (64, 4096), (128, 4096), (256, 4096), (256, 8192), (256, 16384),
    ]
    assert path[0]["optimization_roots"] == pytest.approx(14 / 64)
    assert path[0]["evaluation_blocks"] == pytest.approx(11 / 4096)
    assert not path[-1]["meets_target"]
    assert len(inference.project_precision_grid(plan, 2, 10000)) == 1
    fixed = inference.paired_contrast_and_planning_variance(
        [[0], [0]], [[1], [1]], [0, 0], [0, 0], [[0, 10]], 1,
    )
    path = inference.project_precision_grid(fixed, 1, 200)
    assert path[1]["R"] == 64 and path[1]["N"] == 8192 and path[1]["meets_target"]


def test_primary_family_requires_three_adjusted_wins_and_frozen_dev_precision():
    a, c, pa, pc, tape, f = _paired_problem()
    costs = np.asarray(pc) + 50
    comparators = {name: (c, costs) for name in inference.PRIMARY_COMPARATORS}
    passed = dict.fromkeys(comparators, True)

    def evaluate():
        return inference.primary_family_inference(
            a, pa, comparators, tape, f, dev_precision_passed=passed, reps=64,
        )

    family = evaluate()
    assert family["combined_claim_supported"] and not family["formal_fwer_guarantee"]
    intervals = {v["simultaneous_ci"] for v in family["contrasts"].values()}
    assert len(intervals) == 1
    passed["FitOnly"] = False
    assert not evaluate()["combined_claim_supported"]
    passed["FitOnly"] = True
    comparators["FitOnly"] = a, pa
    assert not evaluate()["combined_claim_supported"]
    del comparators["BestDevRule"]
    with pytest.raises(ValueError):
        evaluate()
