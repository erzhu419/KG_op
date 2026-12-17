"""Deterministic mathematical checks and traces of the actual discovery policy."""

from math import ceil, e, exp, inf, log, log1p
from random import Random

import pytest

from shared_rule_simopt.discovery.two_stage_solver import (
    CovariateGuardLocalizer,
    TwoStageExceptionSolver,
)
from shared_rule_simopt.theory.certificates import (
    binary_kl,
    chord_growth,
    clopper_pearson_upper,
    correctness_kl,
    correlated_cost_example,
    coupled_diagnostic_example,
    grouped_lower_bound,
    sensitivity_table,
    solve_information_lp,
)


def opposite_patterns(M):
    return ((1,) * M, (-1,) * M)


def test_clopper_pearson_edges_and_tail_inversion():
    assert clopper_pearson_upper(0, 128) == pytest.approx(1 - 0.05**(1 / 128))
    assert clopper_pearson_upper(8, 8) == 1
    p = clopper_pearson_upper(1, 8, error=0.1)
    assert (1 - p)**8 + 8 * p * (1 - p)**7 == pytest.approx(0.1)
    for args in ((-1, 4), (5, 4), (0, 0), (0.5, 1), (0, 1, 1), (0, 1, 0)):
        with pytest.raises(ValueError):
            clopper_pearson_upper(*args)


@pytest.mark.parametrize("d", [0.001, 0.1, 0.2, 0.5])
def test_binary_submodel_and_inspection_chord(d):
    p = (1 + d) / 2
    D = p * log(p / (1 - p)) + (1 - p) * log((1 - p) / p)
    assert binary_kl(d) == pytest.approx(D)
    assert 2 <= binary_kl(d) / d**2 <= 2 * log(3)
    assert chord_growth(d) == pytest.approx(p * log1p(d) + (1 - p) * log1p(-d))
    assert chord_growth(d) >= d**2 / 2
    for y in (-1, -0.5, 0, 0.5, 1):
        chord = ((1 + y) * log1p(d) + (1 - y) * log1p(-d)) / 2
        assert chord <= log1p(d * y) <= log1p(d)


@pytest.mark.parametrize("r", [0, 1, 7, 32])
def test_grouped_kl_minimum_and_entropy_charge(r):
    M, d = 32, 0.2
    kappa = binary_kl(d) / d**2
    if r:
        assert r * (M // r) >= M / 2
        assert r * log(M / r) <= M / e
    for x in (0, 0.5, 1, M**2 / (kappa * max(1, r)), M**3):
        y = x * r / M**2
        z = M * log(max(1, kappa * y)) / (4 * kappa)
        minimum = grouped_lower_bound(M, r, x, d)
        assert minimum == pytest.approx(z + x * r / (4 * M) * exp(-4 * kappa * z / M))
        assert minimum >= M * log1p(y) / (4 * kappa)
        for spend in (0, z / 2, z + 1):
            assert spend + x * r / (4 * M) * exp(-4 * kappa * spend / M) >= minimum - 1e-12


def test_sensitivity_and_uniform_certificate():
    rows = sensitivity_table()
    assert [(row.M, row.n0, row.n1, row.cap) for row in rows] == [
        (16, 416, 544, 17.64), (32, 520, 592, 21.8),
        (64, 624, 665, 25.96), (128, 728, 752, 30.12),
    ]
    for row in rows:
        M, d = row.M, 0.2
        x = M**3
        assert row.n0 == ceil(2 * log1p(x) / d**2)
        assert row.n1 == ceil(2 * log1p(x) / ((1 - 2 / M)**2 * d**2))
        assert row.clean == pytest.approx(d**2 * row.n0 + x / (1 + x))
        assert row.clean <= row.cap < row.clean + 0.01
        kappa = log((1 + d) / (1 - d)) / d
        lower = x / M * max(0, 0.5 * exp(-kappa * row.cap / M) - row.cap / x)
        assert row.one_flip_lower == pytest.approx(lower)
        a, b = min(0.05 / M, M / (2 * x)), 1 / (2 * M)
        A, B = (2 * (log(1 / p) + log1p(d)) for p in (a, b))
        bound = (d**2 * row.n1 + M * B + A + M * A / (1 + x)
                 + x / M * (M * a + b) + x / (1 + x))
        assert row.robust == pytest.approx(bound)
        assert row.uniform_lower == pytest.approx(M * 0.9 * log(19) / (d**2 * kappa))
        assert (row.one_flip_lower > row.robust) == (M >= 64)


@pytest.mark.parametrize("x", [0, 0.2, 1])
def test_small_exposure_takes_no_blocks(x):
    solver = TwoStageExceptionSolver(opposite_patterns(8), 0.5, 1, x)
    result = solver.solve(lambda _: pytest.fail("Unfunded draw"), rng=Random(1))
    assert result.blocks == 0 and result.fitted is None
    assert result.actions == solver.prototypes[0]


@pytest.mark.parametrize("K", [2, 3, 4])
def test_general_uniform_fit_and_zero_exceptions(K):
    half = (1,) * 8 + (-1,) * 8
    patterns = (opposite_patterns(16)[0], half, opposite_patterns(16)[1],
                tuple(-s for s in half))[:K]
    solver = TwoStageExceptionSolver(patterns, 0.5, 0, 16**3)
    truth = patterns[-1]
    result = solver.solve(lambda j: 0.5 * truth[j], rng=Random(7))
    expected = ceil(8 * log((K - 1) * (1 + 16**3)) / (0.5**2 * 0.5**2))
    assert solver.eta == 0.5
    assert result.blocks == expected == sum(result.fit_visits)
    assert result.fitted == result.actions == truth
    assert solver.plan.sweep is None and not any(result.sweep_visits)


@pytest.mark.parametrize("alpha", [None, 0.01])
def test_threshold_and_fresh_asymmetric_crossings(alpha):
    M, d = 8, 0.5
    truth = (-1,) + (1,) * (M - 1)
    for x in (63, 64, 65):
        solver = TwoStageExceptionSolver(opposite_patterns(M), d, 1, x, alpha)
        history = []

        def draw(j):
            history.append(j)
            return d * truth[j]

        result = solver.solve(draw, rng=Random(1))
        assert result.blocks == len(history)
        assert result.fitted == (1,) * M
        n = solver.plan.fit_blocks
        assert result.fit_visits == tuple(history[:n].count(j) for j in range(M))
        if x <= M**2:
            assert result.blocks == n and result.actions == result.fitted
            continue
        a = M / (2 * x) if alpha is None else alpha / M
        b = M**2 / (2 * x)
        assert (solver.plan.sweep.a0, solver.plan.sweep.b0) == (a, b)
        flip, keep = (ceil(-log(p) / log1p(d**2)) for p in (a, b))
        assert result.sweep_visits == (flip,) + (keep,) * (M - 1)
        assert result.actions == truth
        for p, t in ((a, flip), (b, keep)):
            assert 0 <= t * log1p(d**2) + log(p) <= log1p(d)


def test_reject_invalid_statistical_experiment():
    patterns = opposite_patterns(8)
    for d, r, x in ((0, 1, 64), (0.51, 1, 64), (0.2, 2, 64), (0.2, 1, -1)):
        with pytest.raises(ValueError):
            TwoStageExceptionSolver(patterns, d, r, x)
    with pytest.raises(ValueError):
        TwoStageExceptionSolver([patterns[0]] * 2, 0.2, 1, 64)
    with pytest.raises(ValueError):
        TwoStageExceptionSolver(patterns, 0.2, 0, 64, eta=1.1)
    with pytest.raises(ValueError):
        TwoStageExceptionSolver(patterns, 0.2, 0, 64).solve(
            lambda _: float("nan"), rng=Random(1)
        )


def test_joint_information_improvement_including_achievable_cost():
    example = coupled_diagnostic_example()
    required = correctness_kl(0.05) / binary_kl(0.2)
    assert example.singles.allocation == pytest.approx((required,) * 32)
    assert example.coupled.allocation == pytest.approx((0,) * 32 + (required,))
    assert example.singles.cost == pytest.approx(32 * required)
    assert example.coupled.cost == pytest.approx(1.5 * required)
    assert sum(example.coupled.dual_weights) * correctness_kl(0.05) == pytest.approx(
        example.coupled.cost
    )
    assert example.joint_blocks == 324
    assert 32 * exp(-example.joint_blocks * 0.2**2 / 2) <= 0.05
    assert example.coupled.cost < example.achievable_cost == 486 < example.singles.cost


def test_correlated_diagnostics_without_identification():
    example = correlated_cost_example()
    assert example.counterfactual_gaps == (-0.5, 0.5)
    assert not example.information.feasible
    assert example.information.allocation is None and example.information.cost == inf
    # A cheap uninformative side observation cannot reduce the cost of a
    # genuine gap measurement even if the side observation is always available.
    augmented = solve_information_lp([0.01, 2], [[0, 1]])
    assert augmented.allocation == pytest.approx((0, correctness_kl(0.05)))
    tiny = solve_information_lp([1], [[1e-12]])
    assert tiny.feasible and tiny.cost == pytest.approx(1e12 * correctness_kl(0.05))
    for matrix in ([[-1]], [[inf]], [[0, 1]]):
        with pytest.raises(ValueError):
            solve_information_lp([1], matrix)


@pytest.mark.parametrize("flips", [(), (0,), (1, 6), (2, 3), (7, 13)])
def test_guard_tree_alignment_localization_and_outside_fallback(flips):
    M, r = 64, 2
    truth = tuple(-1 if j in flips else 1 for j in range(M))
    cells = [(0, 1), (2, 3), (4, 5), (6, 7)]
    localizer = CovariateGuardLocalizer(cells, gamma=0.8)
    solver = TwoStageExceptionSolver(opposite_patterns(M), 0.2, r, M**3, alpha_f=0.05)
    diagnostic_blocks = []

    def probe(indices, fitted):
        diagnostic_blocks.append(indices)
        return 0.8 if any(truth[j] != fitted[j] for j in indices) else -0.8

    result = solver.solve(lambda j: 0.2 * truth[j], rng=Random(91),
                          localizer=localizer, group_probe=probe)
    report = result.guard
    plan = report.plan
    assert plan.max_tests == 2 + r * (2 * 2 + 2)
    assert plan.rho == 1 / (1 + M**3)
    assert plan.blocks_per_test == ceil(2 * log(plan.max_tests / plan.rho) / 0.8**2)
    assert report.tests <= plan.max_tests and report.blocks == len(diagnostic_blocks)
    assert plan.scaled_cost_cap <= M * log1p(solver.plan.y)
    assert result.blocks == solver.plan.fit_blocks + len(diagnostic_blocks) + sum(result.sweep_visits)
    assert result.fitted == (1,) * M and result.actions == truth
    if 13 in flips:
        assert report.status == "OUTSIDE" and report.tests == 1
        assert report.flips is None and all(result.sweep_visits)
    else:
        assert report.status == "LOCALIZED" and report.flips == flips
        assert not any(result.sweep_visits)


def test_guard_invalid_overlap_weak_signal_and_contradictory_paths():
    with pytest.raises(ValueError):
        CovariateGuardLocalizer([(0, 1), (1, 2)], 0.8)
    M = 64
    solver = TwoStageExceptionSolver(opposite_patterns(M), 0.2, 1, M**3, alpha_f=1e-6)
    cells = [(j,) for j in range(16)]

    def run(gamma, probe):
        result = solver.solve(lambda _: 0.2, rng=Random(1),
                              localizer=CovariateGuardLocalizer(cells, gamma),
                              group_probe=probe)
        assert result.actions == (1,) * M and all(result.sweep_visits)
        return result

    weak = run(0.001, lambda *_: pytest.fail("Overpriced diagnostics"))
    assert weak.guard.status == "BYPASSED" and weak.guard.blocks == 0
    # Force possible rare noisy transcripts. The positive root is contradicted
    # by both children in one and two apparent flips exhaust the cap in another.
    contradiction = run(0.8, lambda indices, _: 1 if len(indices) == 16 else -1)
    assert contradiction.guard.status == "INCONSISTENT"
    exhausted = run(0.8, lambda indices, _: 1 if 0 in indices or 8 in indices else -1)
    assert exhausted.guard.status == "TEST_CAP"
    assert exhausted.guard.tests == exhausted.guard.plan.max_tests
    assert exhausted.guard.plan.rho == 0.5e-6
