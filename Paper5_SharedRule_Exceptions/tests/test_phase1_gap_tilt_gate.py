"""Analytical regressions for the shared tilt gate and the M=16 calibration."""

from fractions import Fraction as Q

from shared_rule_simopt.discovery.two_stage_solver import TwoStageGapTilt, _power_product_is_one
from shared_rule_simopt.theory.certificates import (
    direct_binary_minimax_certificate,
    exact_tilt_wald_risk,
    gap_tilt_certificate,
)


def test_tiny_gap_certificate_and_policy_use_the_same_outward_bound():
    d = Q(9, 10**100)
    cert = gap_tilt_certificate(5, d, 30, r=1)
    plan = TwoStageGapTilt(((1,) * 5, (-1,) * 5), d, 1, 30).plan
    assert plan.sample is cert.sample is True
    assert plan.staged_bound == cert.upper_bound == 27.70809025586521
    assert plan.fit_blocks == cert.n_fit
    sweep = plan.sweep
    assert (sweep.A, sweep.B) == (cert.A_exp, cert.B_exp)
    assert cert.staged_bound == (
        d**2 * plan.fit_blocks + Q(30, 31) + 5 * sweep.B + Q(36, 31) * sweep.A
        + 6 * (5 * sweep.a0 + sweep.b0)
    )


def test_tilt_gate_refines_an_ambiguous_price_before_rounding_for_display():
    # These adjacent rational budgets bracket the equality U_tilt = 30.
    lower = Q("0.004365433164204144204990122757849729201967352582896478095317513731857089526"
              "976170765643715216679250271322306348096026996878686801612444550947478198554")
    for alpha, sample in ((lower, False), (lower + Q(1, 10**150), True)):
        cert = gap_tilt_certificate(5, Q(1, 5), 30, alpha_f=alpha)
        plan = TwoStageGapTilt(((1,) * 5, (-1,) * 5), Q(1, 5), 1, 30, alpha).plan
        assert plan.sample is cert.sample is sample
        assert (cert.staged_bound < 30) is sample
        assert 0 < abs(cert.staged_bound - 30) < Q(1, 10**147)
        assert plan.staged_bound == cert.upper_bound
        if sample:
            assert plan.staged_bound == 30.0


def test_gate_tie_detection_cancels_rational_powers_exactly():
    power = Q(10**200, 7)
    terms = [(Q(9, 4), power), (Q(2, 3), -power), (Q(8, 27), power)]
    assert _power_product_is_one(terms)
    assert not _power_product_is_one(terms + [(Q(3, 2), 1 / power)])


def test_registered_tilt_has_a_negative_calibration_even_given_a_correct_fit():
    local = direct_binary_minimax_certificate(16, Q(1, 5), 16**3)
    tilt = exact_tilt_wald_risk(16, Q(1, 5), 16**3, r=1, flips=1)

    def inspection(upper, lower):
        t = Q(2, 3)
        error = (t**lower - t**(upper + lower)) / (1 - t**(upper + lower))
        visits = 5 * (upper * (1 - error) - lower * error)
        return visits / 25 + 256 * error

    correct = Q(544, 25) + 15 * inspection(9, 21) + inspection(21, 9)
    assert tilt.risk_lower == tilt.risk_upper > correct > local.v_loc_exact
    assert f"{tilt.risk:.10f}" == "60.1965081285"
    assert f"{float(correct):.10f}" == "60.1940727142"
    assert f"{local.v_loc:.10f}" == "57.1138201913"
