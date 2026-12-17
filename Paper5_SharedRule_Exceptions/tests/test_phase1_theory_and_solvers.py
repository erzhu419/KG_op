"""Deterministic Phase 1 certificates, first exits and information boundaries."""

from decimal import Decimal, localcontext
from fractions import Fraction as Q
from math import comb, inf, nextafter
from random import Random

import pytest

from shared_rule_simopt.decision_risk.gates_and_reuse import (
    FlatSignedExactRecomputer,
    SimultaneousConfidenceReuse,
)
from shared_rule_simopt.discovery.two_stage_solver import (
    DirectBinaryMinimax,
    TwoStageExceptionSolver,
    TwoStageGapTilt,
)
from shared_rule_simopt.theory.certificates import (
    clopper_pearson_upper,
    direct_binary_minimax_certificate,
    exact_tilt_wald_risk,
    exact_v1_survivor_risk,
    finite_certificate,
    gap_tilt_certificate,
    sharper_adaptation_lower_bound,
)


GAP, ALPHA = Q(1, 5), Q(1, 20)


def opposites(m):
    return (1,) * m, (-1,) * m


def test_exact_complement_and_all_event_endpoint():
    alpha = 1 - Q(1, 2**60)
    p = clopper_pearson_upper(127, 128, alpha=alpha)
    assert p == 0.7225904034885233
    assert Q(nextafter(p, 0))**128 < 1 - alpha <= Q(p)**128
    assert clopper_pearson_upper(128, 128, alpha) == 1.0
    assert clopper_pearson_upper(7, 8, 1 - Q(1, 2**8)) == 0.5


@pytest.mark.parametrize("k,n,alpha", [
    (0, 8, 1 - Q(1, 2**1200)), (3, 12, 1 - Q(1, 2**1200)),
    (2, 128, Q(1, 2**1100)), (126, 128, 1 - Q(1, 2**60)),
    (4, 9, Q(1, 2)), (4, 10, ALPHA),
])
def test_interior_binomial_endpoints_are_conservative_and_tight(k, n, alpha):
    def cdf(p):
        p = Q(p)
        return sum(comb(n, j) * p**j * (1 - p)**(n - j) for j in range(k + 1))

    p = clopper_pearson_upper(k, n, alpha)
    assert 0 < p <= 1
    assert cdf(p) <= alpha < cdf(nextafter(p, 0))


def test_panel_g_screen_is_exact_at_the_event_cutoff():
    assert clopper_pearson_upper(443, 8192, ALPHA / 4) < 0.06
    assert clopper_pearson_upper(444, 8192, ALPHA / 4) > 0.06


@pytest.mark.parametrize("m,h,n0,n1,cap,local,tilted,sharper,v1", [
    (16, 15, 416, 544, "17.64", "57.113820", "66.631567", "26.377339", "168.389036"),
    (32, 19, 520, 592, "21.80", "136.265094", "119.058940", "255.673527", "350.146195"),
    (64, 22, 624, 665, "25.96", "316.557480", "232.928000", "1797.835310", "754.387988"),
    (128, 26, 728, 752, "30.12", "720.931182", "479.168310", "10166.203517", "1646.480094"),
])
def test_four_certificate_rows_and_outward_directions(m, h, n0, n1, cap, local, tilted, sharper, v1):
    x = m**3
    historical = finite_certificate(m)
    assert (historical.n0, historical.n1, historical.cap) == (n0, n1, float(cap))
    assert f"{historical.robust:.6f}" == v1
    direct = direct_binary_minimax_certificate(m, GAP, x)
    tilt = gap_tilt_certificate(m, GAP, x)
    lower = sharper_adaptation_lower_bound(m, GAP, x, Decimal(cap))
    assert direct.h == h
    odds = Q(3, 2)**h
    assert direct.v_loc_exact == (m * GAP * h * (odds - 1) + x) / (1 + odds)
    assert f"{direct.v_loc:.6f}" == f"{direct.v_loc_decimal:.6f}" == local
    assert f"{tilt.upper_bound:.6f}" == f"{tilt.upper_bound_decimal:.6f}" == tilted
    assert f"{lower:.6f}" == sharper
    assert (tilt.n_fit, tilt.a, tilt.b, tilt.sample) == (n1, Q(1, x), Q(1, 2*m), True)
    policy = TwoStageGapTilt(opposites(m), GAP, 1, x)
    assert policy.plan.staged_bound == tilt.upper_bound
    assert (tilt.staged_bound < direct.v_loc_exact) == (m >= 32)
    assert (tilt.upper_bound_decimal < lower) == (m >= 32)

    # Independent evaluation at higher precision than the certificates.
    with localcontext() as ctx:
        ctx.prec = 160
        ell = Decimal("1.5").ln()
        kappa = 5 * ell
        z = Decimal(cap) / x
        entropy = -z * z.ln() - (1 - z) * (1 - z).ln()
        reference = Decimal(x) / m * (-(kappa * Decimal(cap) / m + entropy) / (1 - z)).exp()
        assert 0 <= reference - lower < Decimal("1e-92")
        A, B = ((Decimal(v).ln() + ell) / kappa for v in (x, 2*m))
        sweep = policy.plan.sweep
        for a_cost, b_cost in ((tilt.A_exp, tilt.B_exp), (sweep.A, sweep.B)):
            assert 0 <= a_cost - Q(A) < Q(1, 10**95)
            assert 0 <= b_cost - Q(B) < Q(1, 10**95)


def test_caps_and_generic_fit():
    assert sharper_adaptation_lower_bound(8, GAP, 32, 0) == 4
    assert sharper_adaptation_lower_bound(8, GAP, 0, 0) == 0
    assert sharper_adaptation_lower_bound(8, GAP, 32, 16) > 0
    with pytest.raises(ValueError):
        sharper_adaptation_lower_bound(8, GAP, 32, 17)
    assert gap_tilt_certificate(64, GAP, 64**3, opposite_two=False).n_fit == 2496
    assert gap_tilt_certificate(64, GAP, 64**2).a is None
    assert not gap_tilt_certificate(64, GAP, 1).sample
    with pytest.raises(ValueError):
        gap_tilt_certificate(8, GAP, 64, r=2)


@pytest.mark.parametrize("flips,blocks,cents", [(0, 8601, 34404), (1, 8707, 34828)])
def test_deterministic_v1_counterexample_and_tilt_paths(flips, blocks, cents):
    m = 64
    x = m**3
    truth = (-1,) * flips + (1,) * (m - flips)
    for policy in (TwoStageExceptionSolver, TwoStageGapTilt):
        solver = policy(opposites(m), GAP, 1, x, ALPHA)
        result = solver.solve(lambda j: GAP * truth[j], rng=Random(1))
        assert result.fitted == (1,) * m
        assert sum(result.fit_visits) == 665 and result.actions == truth
        if policy is TwoStageExceptionSolver:
            assert result.sweep_visits == (230,) * flips + (124,) * (m - flips)
            assert result.blocks == blocks
            assert GAP**2 * blocks == Q(cents, 100) > Q("316.56")
        else:
            assert GAP**2 * result.blocks < solver.plan.staged_bound < 232.93
    assert direct_binary_minimax_certificate(m, GAP, x).v_loc_exact < Q("316.56")


@pytest.mark.parametrize("m", [16, 32, 64, 128])
def test_binary_analytical_risks_and_residuals(m):
    for flips in (0, 1):
        v1 = exact_v1_survivor_risk(m, GAP, m**3, flips=flips)
        tilt = exact_tilt_wald_risk(m, GAP, m**3, flips=flips)
        assert v1.fit_failure == tilt.fit_failure and 0 < v1.fit_failure < Q(1, 1 + m**3)
        assert v1.n_fit == tilt.n_fit == gap_tilt_certificate(m, GAP, m**3).n_fit
        assert 0 < v1.risk_upper - v1.risk_lower == v1.tail_bound < Q(1, 100000)
        assert tilt.tail_bound == 0
        for check in (v1, tilt):
            assert check.risk_lower == check.sampling_cost + check.terminal_loss
            assert check.terminal_loss > 0
        if m == 64:
            assert v1.risk == pytest.approx((654.1874, 662.4477)[flips], abs=0.00005)
            assert tilt.risk == pytest.approx((181.1027, 216.3918)[flips], abs=0.00005)
            assert float(tilt.terminal_loss) == pytest.approx(
                (0.904567863844781, 32.45987244274214)[flips], abs=1e-12
            )
            tighter = exact_v1_survivor_risk(m, GAP, m**3, flips=flips, tol=Q(1, 10**12))
            assert v1.risk_lower <= tighter.risk_lower <= tighter.risk_upper <= v1.risk_upper
            assert tighter.tail_bound < Q(1, 10**12)
            for endpoint in (tighter.risk_lower, tighter.risk_upper):
                assert f"{float(endpoint):.6f}" == ("654.187421", "662.447709")[flips]


@pytest.mark.parametrize("checker", [exact_tilt_wald_risk, exact_v1_survivor_risk])
def test_fit_tie_mass_and_no_sampling_costs(checker):
    decline = checker(64, GAP, 1)
    assert decline.n_fit == 0 and decline.fit_failure is None
    assert decline.sampling_cost == 0 and decline.terminal_loss == Q(1, 2)
    fit = checker(64, GAP, 64**2)
    n = fit.n_fit
    assert n == 444
    # First-row ties lose in exactly one of the two uniform worlds.
    mass = [comb(n, k) * 3**k * 2**(n-k) for k in range(n//2 + 1)]
    assert fit.fit_failure == Q(2 * sum(mass[:-1]) + mass[-1], 2 * 5**n)
    assert fit.terminal_loss == 64**2 * fit.fit_failure
    assert fit.sampling_cost == GAP**2 * n
    with pytest.raises(ValueError):
        checker(64, GAP, 64**2, flips=65)


class PrivateTape:
    """Prescribed private draws also check the exact Bernoulli denominator."""

    def __init__(self, denominator, values):
        self.denominator = denominator
        self.values = iter(values)

    def randrange(self, stop):
        assert stop == self.denominator
        return next(self.values)


@pytest.mark.parametrize("y", [Q(-1, 2), Q(1, 2)])
def test_private_binarization_preserves_conditional_mean(y):
    # Exhaust all equiprobable outcomes of the private coin.
    tape = PrivateTape(4, range(4))
    signs = [DirectBinaryMinimax.binarize(y, rng=tape) for _ in range(4)]
    assert set(signs) == {-1, 1} and Q(sum(signs), 4) == y


def test_minimax_tie_at_zero_and_fair_signs_without_sampling():
    m = 4
    tie = 2 * m * GAP
    solver = DirectBinaryMinimax(m, GAP, tie)
    assert solver.h == 0 and solver.v_loc_exact == tie / 2
    assert DirectBinaryMinimax(m, GAP, tie + Q(1, 10**100)).h == 1
    result = solver.solve(lambda _: pytest.fail("Unfunded draw"), rng=PrivateTape(2, [0, 1, 1, 0]))
    assert result.blocks == 0
    assert result.actions == (-1, 1, 1, -1)
    assert solver.score(result, (1,) * m).risk == tie / 2


@pytest.mark.parametrize("amplitude", [1, Q(1, 2)])
def test_minimax_private_walk_stops_at_first_absolute_exit_and_charges_only_blocks(amplitude):
    solver = DirectBinaryMinimax(2, GAP, 200)
    h = solver.h
    assert h > 1
    paths = [[1, -1] + [1] * h, [-1] * h]
    digits = [0 if sign == 1 else 3 for path in paths for sign in path] if amplitude < 1 else []
    observed = [[], []]

    def draw(j):
        sign = paths[j][len(observed[j])]
        observed[j].append(sign)
        return amplitude * sign

    result = solver.solve(draw, rng=PrivateTape(4, digits))
    assert observed == paths
    assert result.actions == (1, -1) and result.sweep_visits == (h + 2, h)
    assert result.blocks == 2 * h + 2
    loss = solver.score(result, (1, 1))
    assert loss.sampling_cost == GAP**2 * result.blocks
    assert loss.terminal_loss == 100
    assert loss.risk == GAP**2 * result.blocks + 100
    with pytest.raises(ValueError):
        solver.binarize(Q(101, 100), rng=Random(1))


@pytest.mark.parametrize("x,visits", [
    (nextafter(72, 0), 2), (72, 2), (nextafter(72, inf), 3),
    (72 + Q(1, 10**140), 3),
])
def test_exponential_keep_equality_and_nearby_levels(x, visits):
    solver = TwoStageGapTilt(opposites(8), GAP, 1, x)
    assert solver.plan.sweep.b0 == 32 / Q(x)
    result = solver.solve(lambda _: 1, rng=Random(1))
    assert result.sweep_visits == (visits,) * 8
    assert result.actions == (1,) * 8


@pytest.mark.parametrize("epsilon,visits", [(0, 13), (Q(1, 10**140), 14)])
def test_exponential_change_equality_and_nearby_levels(epsilon, visits):
    x = Q(3, 2)**13 + epsilon
    solver = TwoStageGapTilt(opposites(8), GAP, 1, x)
    assert solver.plan.sweep.a0 == 1 / x
    path = iter([1] * solver.plan.fit_blocks)
    result = solver.solve(lambda _: next(path, -1), rng=Random(1))
    assert result.fitted == (1,) * 8 and result.actions == (-1,) * 8
    assert result.sweep_visits == (visits,) * 8


def test_general_bounded_sum_just_below_keep_must_allow_reversal():
    # At x=72 the keep boundary is exactly two. The tiny deficit below
    # requires refinement and is invisible even at 100-digit precision.
    solver = TwoStageGapTilt(opposites(8), GAP, 1, 72)
    path = iter([1] * solver.plan.fit_blocks + [1, 1 - Q(1, 10**140)])
    result = solver.solve(lambda j: next(path, -1 if j == 0 else 1), rng=Random(1))
    assert result.actions == (-1,) + (1,) * 7
    assert result.sweep_visits == (17,) + (2,) * 7


def test_exact_fractional_power_boundary():
    # Base 9/4 raised to 3/2 equals the reciprocal keep level 27/8.
    solver = TwoStageGapTilt(opposites(8), Q(5, 13), 1, 108)
    assert solver.plan.sweep.b0 == Q(8, 27)
    result = solver.solve(lambda _: Q(1, 2), rng=Random(1))
    assert result.sweep_visits == (3,) * 8


@pytest.mark.parametrize("levels", ["tilt", "v1"])
@pytest.mark.parametrize("evidence", ["exponential", "linear"])
def test_factorized_ablation_levels_costs_and_exits(levels, evidence):
    m = 64
    x = m**3
    solver = TwoStageGapTilt(opposites(m), GAP, 1, x,
                             level_scheme=levels, evidence_scheme=evidence)
    sweep = solver.plan.sweep
    assert not solver.auxiliary
    assert sweep.a0 == (Q(1, x) if levels == "tilt" else Q(m, 2*x))
    assert sweep.b0 == Q(1, 2*m)
    truth = (-1,) + (1,) * (m - 1)
    result = solver.solve(truth.__getitem__, rng=Random(10))
    assert result.actions == truth and result.fitted == (1,) * m
    assert sum(result.fit_visits) == 665
    factor = Q(3, 2) if evidence == "exponential" else Q(6, 5)
    for j, visits in enumerate(result.sweep_visits):
        q = sweep.a0 if j == 0 else sweep.b0
        assert q * factor**(visits - 1) < 1 <= q * factor**visits
    if levels == "v1" and evidence == "linear":
        frozen = TwoStageExceptionSolver(opposites(m), GAP, 1, x, ALPHA)
        assert frozen.plan == solver.plan
        assert result == frozen.solve(truth.__getitem__, rng=Random(10))


@pytest.mark.parametrize("y", [Q(1, 4), Q(63, 64), Q(1), Q(65, 64)])
def test_primary_gate_and_matched_auxiliary_branches(y):
    m = 64
    args = (opposites(m), GAP, 1, m**2 * y, ALPHA)
    main = TwoStageGapTilt(*args)
    frozen = TwoStageExceptionSolver(*args)
    assert main.plan.fit_blocks == frozen.plan.fit_blocks
    assert (main.plan.sweep is None) == (y <= 1)
    if y <= 1:
        assert main.plan == frozen.plan
    fit = TwoStageGapTilt(*args, force_mode="fit_only")
    inspect = TwoStageGapTilt(*args, force_mode="inspect")
    assert fit.auxiliary and inspect.auxiliary
    assert inspect.plan.sweep.b0 == min(Q(19, 20), 1 / (2*y))
    assert fit.plan.sweep is None
    prefix = fit.solve(lambda _: 1, rng=Random(7))
    full = inspect.solve(lambda _: 1, rng=Random(7))
    assert prefix.blocks == main.plan.fit_blocks
    assert prefix.fit_visits == full.fit_visits and prefix.actions == full.fitted
    assert all(full.sweep_visits)
    assert main.solve(lambda _: 1, rng=Random(7)) == (prefix if y <= 1 else full)


def test_tilt_declines_expensive_general_fit_and_validates_controls():
    # Separation 5/64 allows r=1, but the fit alone costs more than x.
    rows = ((1,) * 64, (-1,) * 5 + (1,) * 59)
    solver = TwoStageGapTilt(rows, GAP, 1, 4097)
    assert solver.plan.y > 1 and not solver.plan.sample
    result = solver.solve(lambda _: pytest.fail("Unfunded draw"), rng=Random(1))
    assert result.actions == rows[0] and result.blocks == 0 and result.fitted is None
    for options in (dict(level_scheme="bad"), dict(evidence_scheme="bad"), dict(force_mode="bad")):
        with pytest.raises(ValueError):
            TwoStageGapTilt(rows, GAP, 1, 4097, **options)
    with pytest.raises(ValueError):
        TwoStageGapTilt(rows, GAP, 0, 4097, force_mode="inspect")
    with pytest.raises(ValueError):
        TwoStageGapTilt((rows[0], (-1,) + (1,) * 63), GAP, 1, 4097)


@pytest.mark.parametrize("box", [(), ((2, 1),), ((1, 1), (0, -1))])
def test_empty_primitive_region_is_an_integrity_error_even_without_rivals(box):
    for engine in (SimultaneousConfidenceReuse, FlatSignedExactRecomputer):
        with pytest.raises(ValueError, match="primitive confidence region"):
            engine(box)
    engine = SimultaneousConfidenceReuse([(0, 0)])
    assert engine.register_decision("sole", "keep", {"keep": (1,)})
    assert not engine.certify("keep", {})
    # Simulate corrupt restored state. No cached or vacuous certificate survives.
    engine._box = box
    with pytest.raises(ValueError, match="primitive confidence region"):
        engine.certify("keep", {"keep": (1,)})
    with pytest.raises(ValueError, match="primitive confidence region"):
        engine.is_certified("sole")
    with pytest.raises(ValueError, match="primitive confidence region"):
        engine.weight_shift(0)
