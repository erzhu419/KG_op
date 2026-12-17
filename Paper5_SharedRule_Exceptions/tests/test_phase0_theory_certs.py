"""Deterministic mathematical checks and traces of the actual discovery policy."""

from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
from math import ceil, comb, e, exp, inf, log, log1p, nextafter
from random import Random

import numpy as np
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


def test_informative_timeout_must_halt_before_the_hidden_block():
    # A timeout on precisely the losing outcome makes a skipped update biased.
    increments = tuple(1 + z for z in (-1, 1))
    visible = tuple(z > 0 for z in (-1, 1))
    skipped = [factor if seen else 1 for factor, seen in zip(increments, visible)]
    assert Fraction(sum(skipped), 2) == Fraction(3, 2)
    assert Fraction(sum(increments), 2) == 1
    # A halt preserves crossing inclusion even on paths such as (+, -, +)
    # where a retry after the timeout would reach the threshold of four.
    reported, latent, retried = set(), set(), set()
    for path in product((-1, 1), repeat=3):
        full = displayed = skip = 1
        failed = False
        for sign in path:
            full *= 1 + sign
            if full >= 4:
                latent.add(path)
            if sign < 0:
                failed = True
                continue
            skip *= 1 + sign
            if skip >= 4:
                retried.add(path)
            if not failed:
                displayed *= 1 + sign
                if displayed >= 4:
                    reported.add(path)
    assert reported <= latent < retried
    assert len(reported) == len(latent) == 2 and len(retried) == 4
    assert (1, -1, 1) in retried - latent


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


def test_fit_and_guard_round_up_just_above_integer_boundaries():
    solver = TwoStageExceptionSolver(opposite_patterns(64), 0.48294748204268256, 1, 64**3)
    guard = CovariateGuardLocalizer([(0, 1)], 0.9777859375734934)
    assert solver.plan.fit_blocks == 115
    assert guard.plan(solver).blocks_per_test == 30


def test_fit_ceiling_refines_on_both_sides_of_an_integer():
    # The opposite-pattern fit with r=0, delta=1/2 needs ceil(8 ln(1+x)).
    with localcontext() as ctx:
        ctx.prec = 140
        threshold = Fraction(Decimal("0.125").exp()) - 1
    epsilon = Fraction(1, 10**100)
    for x, count in ((threshold - epsilon, 1), (threshold + epsilon, 2)):
        solver = TwoStageExceptionSolver(opposite_patterns(8), 0.5, 0, x)
        assert solver.plan.fit_blocks == count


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
        a = Fraction(M, 2 * x) if alpha is None else Fraction(alpha) / M
        b = Fraction(M**2, 2 * x)
        assert (solver.plan.sweep.a0, solver.plan.sweep.b0) == (a, b)
        flip, keep = (ceil(-log(p) / log1p(d**2)) for p in (a, b))
        assert result.sweep_visits == (flip,) + (keep,) * (M - 1)
        assert result.actions == truth
        for p, t in ((a, flip), (b, keep)):
            assert 0 <= t * log1p(d**2) + log(p) <= log1p(d)


def test_inspection_cannot_flip_on_visit_23_below_the_boundary():
    x = 677.6263578034404
    solver = TwoStageExceptionSolver(opposite_patterns(8), 0.5, 1, x, 0.05)
    a = 4 / Fraction(x)
    assert solver.plan.sweep.a0 == a
    scaled = a * Fraction(5, 4)**23
    # The audit used the rounded level 4/x. Exact division is stricter here.
    audited = Fraction(4 / x) * Fraction(5, 4)**23
    assert audited == Fraction(5070602400912916660308837890625,
                               5070602400912917605986812821504)
    assert scaled == Fraction(11920928955078125, 11920928955078128)
    assert scaled < audited < 1 <= scaled * Fraction(5, 4)
    result = solver.solve(lambda j: -0.5 if j == 0 else 0.5, rng=Random(1))
    assert result.sweep_visits[0] == 24
    assert result.actions == (-1,) + (1,) * 7


@pytest.mark.parametrize("sign", [1, 1.0])
def test_inspection_x65_premature_keep_would_reverse_the_decision(sign):
    solver = TwoStageExceptionSolver(((sign,) * 8, (-sign,) * 8), 0.5, 1, 65, 0.05)
    z = nextafter(0.08, 0)
    b = Fraction(32, 65)
    assert solver.plan.sweep.b0 == b
    assert b * Fraction(5, 4)**3 * (1 + Fraction(z) / 2) < 1
    # The old log-space check kept coordinate zero at this point.
    assert 3 * log1p(0.25) + log1p(z / 2) >= -log(float(b))
    path = iter([0.5] * solver.plan.fit_blocks + [0.5] * 3 + [z])

    def draw(j):
        return next(path, -1 if j == 0 else 0.5)

    a = Fraction(0.05) / 8
    scaled = a * Fraction(3, 4)**3 * (1 - Fraction(z) / 2)
    assert scaled * Fraction(3, 2)**14 < 1 <= scaled * Fraction(3, 2)**15
    result = solver.solve(draw, rng=Random(1))
    assert result.sweep_visits == (19,) + (4,) * 7
    assert result.actions == (-1,) + (1,) * 7


@pytest.mark.parametrize("x, visits", [(nextafter(72, 0), 2), (72, 2), (nextafter(72, inf), 3)])
def test_exact_inspection_equality_and_adjacent_levels(x, visits):
    solver = TwoStageExceptionSolver(opposite_patterns(8), 0.5, 1, x, 0.05)
    assert solver.plan.sweep.b0 == 32 / Fraction(x)
    result = solver.solve(lambda _: 1, rng=Random(1))
    assert result.sweep_visits == (visits,) * 8
    assert result.actions == (1,) * 8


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


def test_lp_near_equal_costs_require_exact_dual_repair():
    costs = [1.000000001, 1]
    result = solve_information_lp(costs, [[1, 1]])
    assert result.feasible and result.dual_weights == (Fraction(1),)
    for cost in costs:
        assert 0 <= result.dual_weights[0] <= Fraction(cost)
    assert result.cost == result.certified_lower_bound <= correctness_kl(0.05)
    with localcontext() as ctx:
        ctx.prec = 110
        p = Decimal.from_float(0.05)
        target = (1 - 2 * p) * ((1 - p).ln() - p.ln())
        assert Decimal.from_float(result.certified_lower_bound) < target
    assert result.primal_estimate == sum(c * n for c, n in zip(costs, result.allocation))
    assert result.duality_gap == result.primal_estimate - result.certified_lower_bound


def test_lp_exact_feasibility_uses_original_coefficients_and_all_rows():
    # This perturbation disappears when the solver casts its matrix to float.
    costs = [1, 2, 1]
    matrix = [[Fraction(1) + Fraction(1, 2**60), 1, 0], [0, 1, 1]]
    result = solve_information_lp(costs, matrix)
    weights = result.dual_weights
    assert all(isinstance(y, Fraction) and y >= 0 for y in weights)
    for cost, column in zip(costs, zip(*matrix)):
        assert sum(y * d for y, d in zip(weights, column)) <= cost
    assert result.certified_lower_bound == pytest.approx(2 * correctness_kl(0.05))


def test_lp_display_rounds_down_when_nearest_float_rounds_up():
    result = solve_information_lp([3], [[1]])
    with localcontext() as ctx:
        ctx.prec = 110
        p = Decimal.from_float(0.05)
        target = 3 * (1 - 2 * p) * ((1 - p).ln() - p.ln())
        assert Decimal.from_float(float(target)) > target
        assert result.certified_lower_bound == nextafter(float(target), 0)
        assert Decimal.from_float(result.certified_lower_bound) < target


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
    assert plan.rho == Fraction(1, 1 + M**3)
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


def test_fixed_width_guard_bypasses_the_false_change_counterexample():
    solver = TwoStageExceptionSolver(opposite_patterns(64), 0.25, 1, 64**3, alpha_f=0.05)
    guard = CovariateGuardLocalizer([(0,)], Fraction(np.int8(1), np.int8(23)))
    assert guard.gamma**2 == Fraction(1, 529)
    plan = guard.plan(solver)
    assert (plan.max_tests, plan.blocks_per_test) == (3, 14363)
    assert plan.scaled_cost_cap == Fraction(43089, 16)
    assert not plan.admissible

    # At the wrapped count, a negative outside test followed by a spurious
    # singleton detection alone would exceed the whole false-change budget.
    p = Fraction(sum(comb(462, k) * 11**k * 12**(462-k) for k in range(232, 463)), 23**462)
    assert p * (1 - p) > Fraction(1364, 10000) > solver.alpha_f
    with localcontext() as ctx:
        ctx.prec = 80
        error = 3 * (-Decimal(plan.blocks_per_test) / 1058).exp()
        assert error <= plan.rho <= solver.alpha_f / 2
    result = solver.solve(lambda _: 0.25, rng=Random(1), localizer=guard,
                          group_probe=lambda *_: pytest.fail("Guard must be bypassed"))
    assert result.guard.status == "BYPASSED" and result.guard.blocks == 0
    assert result.actions == result.fitted == (1,) * 64
    assert all(result.sweep_visits) and 64 * solver.plan.sweep.a0 <= solver.alpha_f


def test_fixed_width_solver_parameters_and_fresh_probes():
    d = Fraction(np.int8(1), np.int8(23))
    solver = TwoStageExceptionSolver(
        opposite_patterns(16), d, np.int8(1), np.int16(16**3),
        alpha_f=Fraction(np.int8(1), np.int8(20)), eta=np.float32(1),
    )
    native = TwoStageExceptionSolver(opposite_patterns(16), Fraction(1, 23), 1, 16**3,
                                     alpha_f=Fraction(1, 20))
    assert solver.plan == native.plan and solver.delta**2 == Fraction(1, 529)
    guard = CovariateGuardLocalizer([(0,)], np.float32(0.5))
    result = solver.solve(lambda _: d, rng=Random(1), localizer=guard,
                          group_probe=lambda *_: Fraction(np.int8(-1), np.int8(2)))
    assert result.guard.status == "LOCALIZED" and result.guard.flips == ()
    assert result.actions == (1,) * 16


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


def test_one_occupied_cell_does_not_imply_coordinate_sparsity():
    M = 64
    truth = (-1, -1) + (1,) * (M - 2)
    solver = TwoStageExceptionSolver(opposite_patterns(M), 0.2, 1, M**3, alpha_f=0.05)
    localizer = CovariateGuardLocalizer([(0, 1)], gamma=0.8)

    def probe(indices, fitted):
        return 0.8 if any(truth[j] != fitted[j] for j in indices) else -0.8

    result = solver.solve(lambda j: 0.2 * truth[j], rng=Random(1),
                          localizer=localizer, group_probe=probe)
    assert result.fitted == (1,) * M and result.actions == truth
    assert result.guard.status == "INCONSISTENT" and result.guard.flips is None
    assert result.guard.tests == result.guard.plan.max_tests == 4
    assert result.sweep_visits == (230, 230) + (124,) * 62
    assert sum(result.sweep_visits) == 8148
