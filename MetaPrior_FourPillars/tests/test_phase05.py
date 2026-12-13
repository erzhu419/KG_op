"""Analytic and deterministic numerical checks for the frozen Phase 0.5 ladder."""
from dataclasses import replace
from itertools import combinations, product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize

from metaprior_var.archive import SourceArchive, SourceBlock, fit_source_archive
from metaprior_var.baselines import (
    Bayesian2SlopeGamma, DecodedLogRidge, DiagRE_Gamma, GlobalCalibrated,
    GlobalCalibrated2, ScreenedPerPairGammaRidge, Signed2SlopeGamma,
)
from metaprior_var.kernels import oak_blocks
from metaprior_var.likelihood import (
    _solve_sites, contrast_data, corrected_log_variance, fit_gamma_laplace,
    fit_gamma_laplace_1d, fit_gamma_laplace_1d_skew, fit_joint_normal_gamma_laplace,
    quadrature_gamma_evidence_1d, quadrature_gamma_evidence_2d,
)
from metaprior_var.phase05_summary import _theorem3
from metaprior_var.theory import (
    _invariant_log_scores, decode_pair_invariant, proposition1_bias,
    rank1_multipair_lower_bound, scale_invariant_info,
)
from metaprior_var.transfer import (
    MASKS, MASKS_3_CAL, MASKS_4, PRIOR, PRIOR_4, BlockwiseGammaTransfer, gamma_mgf,
    protected_aggregate,
)

GRID = np.array(list(product((-1., 1.), repeat=4)))
X = GRID[[0, 3, 5, 8, 11, 14]]
TEST = GRID[[1, 4, 9, 15]]
S2 = np.array([2.1, .9, 1.6, .75, .4, 1.])
REPS = np.array([2, 3, 4, 2, 4, 3])


@pytest.fixture(scope="module")
def src():
    def block(indices, coef):
        return SourceBlock(np.array(indices), np.array(coef), np.diag([.04, .09]),
                           np.array([[.03, .01], [.01, .02]]), np.ones(2),
                           np.zeros((4,) * len(indices[0]), int))

    return SourceArchive(4, block([[0], [3]], [.33, -.14]),
                         block([[0, 1], [2, 3]], [.27, .23]), np.zeros(1))


def test_dual_skew_matches_dense_hessian_and_decomposes():
    rng = np.random.default_rng(np.random.SeedSequence(405))
    n, k = len(S2), 7
    A = rng.normal(size=(n + k, 5))
    gram = A @ A.T / 5 + np.eye(n + k)
    K, cross = gram[:n, :n], gram[n:, :n]
    m = rng.normal(size=n + k) / 5
    fit = fit_gamma_laplace(S2, REPS, m[:n], K)
    w = (REPS - 1) * S2 * np.exp(-fit.mode) / 2
    precision = np.linalg.inv(K)
    cov = np.linalg.inv(precision + np.diag(w))
    delta = .5 * cross @ precision @ cov @ (w * cov.diagonal())
    args = m[n:], cross, gram.diagonal()[n:]
    raw, variance = fit.predict(*args)
    for mode, shift in (("full", delta), ("intercept_only", delta.mean()),
                        ("centered_only", delta - delta.mean())):
        pred, var = fit.predict_skew(*args, mode=mode)
        assert_allclose(pred, raw + shift, rtol=0, atol=1e-10)
        assert_array_equal(var, variance)
    with pytest.raises(ValueError):
        fit.predict_skew(*args, mode="unsupported")
    joint = fit_joint_normal_gamma_laplace([[-1., 1.]], 0., [[1.]], f=None)
    with pytest.raises(NotImplementedError, match="fixed-mean Gamma contrast fits"):
        joint.predict_skew(0., [[1.]], 1.)
    empty = fit_gamma_laplace([], 2, [], [])
    mean, var = empty.predict_skew(m, np.empty((len(m), 0)), gram.diagonal())
    assert_array_equal(mean, m)
    assert_array_equal(var, gram.diagonal())
    assert not np.shares_memory(mean, m) and not np.shares_memory(var, gram)


def test_empty_joint_unknown_mean_rejects_skew():
    fit = fit_joint_normal_gamma_laplace([], [], [], f=None)
    assert fit.f_mode == 0.
    with pytest.raises(NotImplementedError, match="fixed-mean Gamma contrast fits"):
        fit.predict_skew(0., np.empty((1, 0)), 1.)


def test_diag_q_four_state_intercept_and_centered_skew_are_site_independent(src):
    model = BlockwiseGammaTransfer(src, MASKS_4, structure_mode="diag_Q", merge_duplicates=True)
    args = X, S2, REPS
    raw = model.predict_eb(*args, TEST)
    full = model.predict_eb(*args, TEST, skew_correct=True)
    # Predict the intercept directly from its constant covariance with every site.
    shifts = []
    for mu, K in model._priors(X, TEST):
        fit = fit_gamma_laplace(S2, REPS, mu[:len(X)], K[:len(X)])
        w = (REPS - 1) * S2 * np.exp(-fit.mode) / 2
        v = w * fit.cov.diagonal()
        shifts.append(.5 * model.intercept_var * np.sum(v - w * (fit.cov @ v)))
    delta_int = raw.weights @ shifts
    for mode, expected in [("intercept_only", raw.mean + delta_int),
                           ("centered_only", full.mean - delta_int)]:
        for panel in (TEST[:1], TEST, np.vstack([TEST, GRID])):
            pred = model.predict_eb(*args, panel, skew_correct=True, skew_mode=mode)
            assert_allclose(pred.mean[:len(TEST)], expected[:len(panel)], atol=1e-12, rtol=0)


@pytest.mark.parametrize("phi", [np.ones(6), np.array([1., 1., 1., 1., 1., -1.])])
def test_singular_factor_skew_improves_exact_posterior_mean(phi):
    args = S2, REPS, phi, .1, 1.2, -.2
    raw, skew = fit_gamma_laplace_1d_skew(*args)
    assert raw == fit_gamma_laplace_1d(*args)
    exact = quadrature_gamma_evidence_1d(*args)
    assert abs(skew - exact.mean) < abs(raw.mode - exact.mean)
    w = (REPS - 1) / 2 * S2 * np.exp(.2 - raw.mode * phi)
    assert abs(skew - raw.mode - .5 * raw.variance**2 * (w @ phi**3)) < 1e-12


@pytest.mark.parametrize("phi", [X[:, 1], 1 + 1e-6 * np.arange(len(X))])
def test_intercept_factor_skew_improves_quadrature_even_near_collinearity(phi):
    design = np.column_stack([np.ones(len(phi)), phi])
    prior = np.diag([4., 1.])
    K = design @ prior @ design.T
    fit = _solve_sites(*contrast_data(S2, REPS), np.zeros(len(S2)), K)
    assert fit.jitter_used == 0
    pred, _ = fit.predict_skew(0., K, K.diagonal())
    ref = quadrature_gamma_evidence_2d(S2, REPS, phi, covariance=prior, nodes=64)
    assert np.linalg.norm(pred - ref.g_mean) < np.linalg.norm(fit.mode - ref.g_mean)


def test_joint_mode_bias_quadrature_and_third_order_expansion():
    bias = proposition1_bias(.5, .5)
    assert abs(bias["exact_uncorrected"] + .17183) < 1e-5
    assert abs(bias["exact_corrected"] - .00213) < 1e-5
    assert set(proposition1_bias(.5, 0.).values()) == {0.}
    for t in (.01, .005):
        small = proposition1_bias(.5, t)
        assert small["asymp_corrected"] == pytest.approx(.25 * t**3)
        assert small["asymp_uncorrected"] == pytest.approx(-t/2 + .75*t**2 - 3.125*t**3)
        for label in ("corrected", "uncorrected"):
            assert abs(small["exact_" + label] - small["asymp_" + label]) < 40 * t**4


def test_mask_mass_conservation_and_zero_target(src):
    assert PRIOR_4.sum() == 1. and PRIOR_4[0] == .5
    parents = [tuple("signed" if s == "calibrated" else s for s in mask)
               for mask in MASKS_4]
    for mask, mass in zip(MASKS, PRIOR):
        assert sum(p for p, parent in zip(PRIOR_4, parents) if parent == mask) == mass
    for masks, prior, width in [(MASKS, PRIOR, 3), (MASKS_3_CAL, PRIOR, 3),
                                (MASKS_4, PRIOR_4, 4)]:
        model = BlockwiseGammaTransfer(src, masks, structure_mode="diag_Q")
        args = X[:0], [], [], TEST
        eb = model.predict_eb(*args, skew_correct=True)
        seq = model.predict_protected_sequential(*args, L=4, skew_correct=True)
        prior_mean = prior @ np.stack([m for m, _ in model._priors(X[:0], TEST)])
        assert_array_equal(eb.weights, prior)
        assert_array_equal(seq.prior, prior)
        assert_array_equal(eb.log_Z, np.zeros(len(masks)))
        assert_allclose(eb.mean, prior_mean, atol=1e-15)
        assert_allclose(seq.mean, prior_mean, atol=1e-15)
        assert eb.q.shape == (2, width)
        assert_allclose(eb.q.sum(axis=1), 1.)
        assert seq.diagnostics([], 2)["max_curvature"] == 0
    with pytest.raises(ValueError):
        BlockwiseGammaTransfer(src, structure_mode="rescale")


@pytest.mark.parametrize("empty", ["main", "pair", "both"])
def test_effective_experts_after_empty_archive_blocks(src, empty):
    cold = fit_source_archive([(X[:1], [1.], 2)])
    source = cold if empty == "both" else replace(src, **{empty: getattr(cold, empty)})
    legacy = BlockwiseGammaTransfer(source, MASKS_4, structure_mode="diag_Q")
    model = BlockwiseGammaTransfer(source, MASKS_4, structure_mode="diag_Q", merge_duplicates=True)
    args = X, S2, REPS, TEST
    eb = model.predict_eb(*args, skew_correct=True)
    seq = model.predict_protected_sequential(*args, L=2., skew_correct=True)
    diag = seq.diagnostics(np.zeros(len(X)), REPS, expanded=True)
    masses = [1.] if empty == "both" else [.625, .1875, .09375, .09375]
    assert legacy.masks == MASKS_4
    assert_array_equal(legacy.prior, PRIOR_4)
    assert len(model.masks) == len(eb.log_Z) == seq.forecasts.shape[1] == len(masses)
    assert_array_equal(seq.prior, masses)
    assert_array_equal(seq.weights[0], masses)
    assert_allclose(eb.mean, legacy.predict_eb(*args, skew_correct=True).mean, atol=1e-13)
    assert_allclose(seq.mean, legacy.predict_protected_sequential(
        *args, L=2., skew_correct=True).mean, atol=1e-13)
    assert_allclose(np.subtract(diag["bounds"], diag["expert_kl"]), -np.log(masses) / seq.eta)
    if empty == "both":
        assert model.masks == (("cold", "cold"),)
        assert_array_equal(eb.q, [[1., 0., 0., 0.]] * 2)
        assert diag["penalty_min"] == 0.
        global_model = GlobalCalibrated(source, skew_correct=True, merge_duplicates=True)
        global_seq = global_model.predict_protected_sequential(*args, L=2.)
        assert_array_equal(global_seq.prior, [1.])
        assert_array_equal(global_seq.mean, seq.mean)
    else:
        i = 0 if empty == "main" else 1
        assert_allclose(eb.q[i], [1., 0., 0., 0.], atol=1e-15)
        assert_array_equal(eb.q[1-i], eb.weights)


def test_narrow_protected_prior_only_clips_observed_paths(src):
    for model in (BlockwiseGammaTransfer(src, MASKS_4, structure_mode="diag_Q", merge_duplicates=True),
                  GlobalCalibrated(src, merge_duplicates=True)):
        args = X[:0], [], 2, TEST
        expected = model.predict_eb(*args, skew_correct=True).mean
        seq = model.predict_protected_sequential(*args, L=.4, skew_correct=True)
        assert_allclose(seq.mean, expected, rtol=0, atol=1e-15)
        assert_array_equal(seq.mean, seq.unclipped_mean)
        first = model.predict_protected_sequential(X[:1], S2[:1], 2, TEST, L=.4, skew_correct=True)
        assert_allclose(first.unclipped_mean, expected, rtol=0, atol=1e-15)
        assert not np.allclose(first.mean, expected)


def test_eb_corrects_each_mask_without_changing_weights(src):
    model = BlockwiseGammaTransfer(src, MASKS_4, structure_mode="diag_Q")
    args = X, S2, REPS, TEST
    raw = model.predict_eb(*args)
    skew = model.predict_eb(*args, skew_correct=True)
    assert_array_equal(raw.weights, skew.weights)
    assert_array_equal(raw.log_Z, skew.log_Z)
    assert_array_equal(raw.q, skew.q)
    assert not np.allclose(raw.mean, skew.mean)
    corrected = []
    for mu, K in model._priors(X, TEST):
        n = len(X)
        fit = fit_gamma_laplace(S2, REPS, mu[:n], K[:n])
        corrected.append(fit.predict_skew(mu[n:], K[n:], 1.)[0])
    assert_allclose(skew.mean, raw.weights @ np.stack(corrected), rtol=0, atol=1e-12)
    gaussian = model.predict_eb(*args, gaussian=True)
    assert_array_equal(gaussian.mean, model.predict_eb(*args, gaussian=True, skew_correct=True).mean)


@pytest.mark.parametrize("mode", ["full_Q", "diag_Q"])
def test_full_and_diagonal_covariance_preserve_block_energy(src, mode):
    masks = [("structure", "cold"), ("cold", "structure")]
    model = BlockwiseGammaTransfer(src, masks, structure_mode=mode)
    cold = oak_blocks(GRID, GRID, np.full(4, .5 / 4), np.full(4, 1 / np.sqrt(12)))
    for i, (mean, K) in enumerate(model._priors(GRID, GRID[:0])):
        block = (src.main, src.pair)[i]
        phi = block.features(GRID)
        Q = block.V + np.outer(block.coef, block.coef)
        assert Q[0, 1] != 0
        if mode == "diag_Q":
            Q = np.mean([np.diag(s) @ Q @ np.diag(s)
                         for s in product((-1., 1.), repeat=len(Q))], axis=0)
            assert_array_equal(Q, np.diag(block.V.diagonal() + block.coef**2))
        recovered = (K - 4 - cold[1-i] - model.eps * cold[i]) / (1 - model.eps)
        assert_array_equal(mean, 0.)
        assert_allclose(recovered, phi @ Q @ phi.T, rtol=0, atol=2e-15)
        assert abs(recovered.diagonal().mean() - block.trace) < 1e-14


def test_calibrated_prior_and_exact_cold_fallback(src):
    masks = [("calibrated", "calibrated"), ("cold", "cold"), ("structure", "structure")]
    for source in (src, fit_source_archive([(X[:1], [1.], 2)])):
        model = BlockwiseGammaTransfer(source, masks, structure_mode="diag_Q")
        (m, K), (_, cold), (_, structure) = model._priors(X, TEST)
        assert_array_equal(m, 0.)
        if source is src:
            u = np.column_stack(src.scores(np.vstack([X, TEST])))
            expected = 4 + u @ u[:len(X)].T + model.eps * (cold - 4)
            assert_allclose(K, expected, rtol=0, atol=2e-15)
        else:
            assert_array_equal(K, cold)
            assert_array_equal(structure, cold)
    main = replace(src.main, coef=np.zeros(2))
    model = BlockwiseGammaTransfer(replace(src, main=main), [("calibrated", "cold"), masks[1]])
    calibrated, cold = model._priors(X, TEST)
    assert_allclose(calibrated[1].diagonal(), 4.525, atol=1e-15, rtol=0)
    assert_allclose(cold[1].diagonal(), 5.0, atol=1e-15, rtol=0)


def test_frozen_feature_controls_match_exact_singular_kernels(src):
    for source in (src, fit_source_archive([(X[:1], [1.], 2)])):
        Z = np.vstack([X, TEST])
        U = np.column_stack(source.scores(Z))
        blocks = source.main, source.pair
        phi = np.column_stack([block.features(Z) for block in blocks])
        q = np.concatenate([block.V.diagonal() + block.coef**2 for block in blocks])
        for cls, K in [(Bayesian2SlopeGamma, 4 + U @ U.T),
                       (ScreenedPerPairGammaRidge, 4 + phi @ phi.T / max(1, phi.shape[1])),
                       (DiagRE_Gamma, 4 + (phi * q) @ phi.T)]:
            n = len(X)
            fit = _solve_sites(*contrast_data(S2, REPS), np.zeros(n), K[:n, :n])
            for skew, predict in [(False, fit.predict), (True, fit.predict_skew)]:
                expected = predict(0., K[n:, :n], K.diagonal()[n:])[0]
                actual = cls(source, skew_correct=skew).predict(X, S2, REPS, TEST)
                assert_allclose(actual, expected, atol=1e-11, rtol=0)


def test_decoded_ridge_prior_scaling():
    phi = np.linspace(-1.3, .8, len(X))
    z, noise = corrected_log_variance(S2, 4)
    expected = (phi @ z) / (phi @ phi + noise[0] / .7)
    assert_allclose(DecodedLogRidge(phi, S2, 4, TEST[:, 1], prior_var=.7),
                    expected * TEST[:, 1], atol=1e-15)


@pytest.mark.parametrize("cls,prior", [(GlobalCalibrated, [.5, .25, .25]),
                                       (GlobalCalibrated2, [.5, .5])])
def test_global_calibration_and_protected_prior(src, cls, prior):
    model = cls(src, skew_correct=True)
    eb = model.predict_eb(X[:0], [], 2, TEST)
    assert_array_equal(eb.weights, prior)
    seq = model.predict_protected_sequential(X, S2, REPS, TEST, L=4, skew_correct=True)
    assert_array_equal(seq.weights[0], prior)
    assert_array_equal(seq.forecasts[0], [0., sum(src.scores(X))[0], 0.]
                       if len(prior) == 3 else [0., 0.])


def test_invariant_allocation_reversal_and_rank_one_floor():
    grid = {r: scale_invariant_info(128 // r, r, .25) for r in (2, 4, 8, 16, 32)}
    assert max(grid, key=lambda r: grid[r]["F_known"]) == 16
    assert max(grid, key=lambda r: grid[r]["F_inv"]) == 8
    assert (grid[16]["F_known"], grid[8]["F_known"]) == (3150., 2940.)
    assert_allclose([grid[8]["F_inv"], grid[16]["F_inv"]], [2437., 2334.38],
                    rtol=0, atol=.005)
    assert grid[8]["weak_info_inv"] == 24 * grid[8]["F_inv"]
    single = scale_invariant_info(1, 8, .25)
    assert single["F_inv"] == single["F_known"] == single["E_c12_sq"] == 0
    v = np.array([.15, -.03, .5])
    signs = np.array(list(product((-1., 1.), repeat=3)))
    theta = .25 * signs
    residual = theta - np.outer(theta @ v, v) / (v @ v)
    assert rank1_multipair_lower_bound(3, .25) == .125
    assert np.mean(np.sum(residual**2, axis=1)) == pytest.approx(.125)


@pytest.mark.parametrize("tau", [-1., 0., .35, 1.])
def test_invariant_map_scores_and_arbitrary_per_task_scale(tau):
    b = .4
    rng = np.random.default_rng(np.random.SeedSequence(509))
    archive = [(rng.choice([-1., 1.], (n, 6)), rng.lognormal(size=n), r)
               for n, r in [(6, 4), (15, 2), (11, 6)]]
    scaled = [(x, scale * s, np.full(len(x), r))
              for (x, s, r), scale in zip(archive, (1e-230, 1e230, .79))]
    pairs = list(combinations(range(6), 2))
    brute = []
    for j, k in pairs:
        score = 0.
        for x, s, r in archive:
            v, a = x[:, j] * x[:, k], (r - 1) / 2
            marginal = 0.
            for sign in (-1, 1):
                h = sign * b * v
                mass = (s / s.sum()) @ np.exp(-h)
                marginal += (1 + tau * sign) / 2 * np.exp(-a * (h.sum() + len(s) * np.log(mass)))
            score += np.log(marginal)
        brute.append(score)
    for tasks in (archive, scaled):
        assert_allclose(_invariant_log_scores(tasks, b, tau), brute, atol=1e-12, rtol=0)
        assert decode_pair_invariant(tasks, b, tau) == pairs[np.argmax(brute)]
    assert decode_pair_invariant([(X[:1], [1.], 2), (X, 0 * S2, 4)], b, tau) == (0, 1)
    with pytest.raises(ValueError, match="equal replication"):
        decode_pair_invariant([(X, S2, REPS)], b, tau)


def test_invariant_map_tie_is_lexicographic_at_every_scale():
    X = np.array([[-1, -1, -1], [1, -1, 1], [1, -1, -1], [1, -1, 1]])
    S2 = np.array([5, 4, 5, 3])
    for c in (1., .1, 1e-7, 1e7):
        assert decode_pair_invariant([(X, c * S2, 4)], .4, 0.) == (0, 1)


def test_invariant_log_scores_keep_tiny_minority_at_large_amplitude():
    X = np.vstack([np.ones(3), 1 - 2 * np.eye(3)])
    S2 = np.array([1., 1e-18, 2e-20, 3e-22])
    b, a = 30., 1.5
    # At b=30 direct summation of the tilted masses is still representable.
    scores = []
    for j, k in combinations(range(3), 2):
        v = X[:, j] * X[:, k]
        by_sign = []
        for sign in (-1, 1):
            mass = np.dot(S2, np.exp(-sign * b * v)) / S2.sum()
            by_sign.append(-a * sign * b * v.sum() - len(X) * a * np.log(mass))
        scores.append(np.logaddexp(*by_sign) - np.log(2))
    archive = [(X, S2, 4)]
    assert_allclose(_invariant_log_scores(archive, b, 0.), scores, atol=1e-12, rtol=0)
    assert decode_pair_invariant(archive, b, 0.) == (1, 2)


def test_skew_prefix_predictability_current_and_fresh(src):
    model = BlockwiseGammaTransfer(src, MASKS_4, structure_mode="diag_Q")

    def predict(y):
        return model.predict_protected_sequential(X, y, REPS, TEST, L=2, skew_correct=True)

    seq = predict(S2)
    for k in range(len(X)):
        y = S2.copy()
        y[k] += 3
        changed = predict(y)
        assert_array_equal(seq.forecasts[:k+1], changed.forecasts[:k+1])
        assert_array_equal(seq.weights[:k+1], changed.weights[:k+1])
    mean = np.zeros(len(TEST))
    for j, (mu, K) in enumerate(model._priors(X, TEST)):
        for i in range(len(X)):
            ids = np.r_[i, len(X):len(X)+len(TEST)]
            fit = fit_gamma_laplace(S2[:i], REPS[:i], mu[:i], K[:i, :i])
            actual = np.clip(fit.predict_skew(mu[ids], K[ids, :i], 1.)[0], -1., 1.)
            assert abs(actual[0] - seq.forecasts[i, j]) < 1e-13
            mean += seq.weights[i, j] * actual[1:] / len(X)
    assert_allclose(seq.mean, mean, atol=1e-13, rtol=0)
    truth = np.linspace(-.6, .6, len(X))
    diag = seq.diagnostics(truth, REPS)
    _, curvature = gamma_mgf(seq.forecasts, seq.mixture[:, None], truth[:, None],
                             (REPS[:, None] - 1) / 2, seq.eta)
    assert diag["max_mgf"] <= 1 + 1e-12
    assert diag["max_curvature"] == curvature.max() < 0.
    assert seq.diagnostics(truth, REPS, legacy_zero_floor=True)["max_curvature"] == 0.


@pytest.mark.parametrize("width,expected", [(.1, 0.), (2., 1.)])
def test_theorem3_distinguishes_vacuous_comparisons(width, expected):
    n, r = 16, 2
    seq = protected_aggregate(np.zeros((n, 2)), np.ones(n), r, [.5, .5], width)
    diag = seq.diagnostics(np.zeros(n), r, expanded=True)
    maximum = n * (r - 1) / 2 * (np.expm1(width) - width)
    assert diag["max_possible_kl"] == pytest.approx(maximum)
    assert (min(diag["bounds"]) < maximum) == bool(expected)
    row = dict(cell=dict(N=n, r=r, L=width), protected={"model": diag})
    summary = _theorem3([row, row], "model")
    assert summary["nonvacuous_fraction"] == expected
    assert summary["empirical_ucb_ok"]


def test_two_slope_newton_matches_independent_profile_lbfgsb(src):
    rng = np.random.default_rng(np.random.SeedSequence(508))
    U = np.column_stack(src.scores(GRID))
    for task in range(10):
        r = 2 + 2 * (task % 2)
        y = rng.lognormal(sigma=.4, size=len(U))
        a = (r - 1) / 2
        model = Signed2SlopeGamma(src, ridge=.5 if task % 3 else 1e-6)
        model.fit(GRID, y, r)

        # Restart on the objective difference relative to the first L-BFGS-B solution.
        # A relative function tolerance alone can stop before the score is small.
        origin = np.zeros(2)
        for _ in range(2):
            mass = y * np.exp(-U @ origin)
            p = mass / mass.sum()

            def objective(step):
                linear = U @ step
                delta = a * (linear.sum() + len(U) * np.log1p(p @ np.expm1(-linear)))
                delta += model.ridge * (step @ (2 * origin + step))
                w = mass * np.exp(-linear)
                grad = a * U.T @ (1 - w / w.mean()) + 2 * model.ridge * (origin + step)
                return delta, grad

            ref = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B",
                           options={"ftol": 1e-12, "gtol": 1e-12, "maxls": 50})
            assert ref.success
            origin += ref.x
        assert_allclose(model.beta, origin, atol=1e-8, rtol=0)
        assert abs(model.alpha - np.log(np.mean(y * np.exp(-U @ origin)))) < 1e-8


def test_reconcile_phase0_solver_block_zero(tmp_path):
    import json
    from pathlib import Path
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts" / "reconcile_phase0_solver.py"
    path = tmp_path / "ledger.json"
    subprocess.run([sys.executable, str(script), "--block-start", "0", "--block-count", "1",
                    "--out-json", str(path)], check=True)
    ledger = json.loads(path.read_text(encoding="utf-8"))
    assert (ledger["pre_patch"], ledger["newton"]) == ("be783e36", "54893e36")
    block, = ledger["blocks"]
    assert block["block"] == 0 and block["historical_producer"] == "be783e36"
    assert block["pre_patch_failures"] == []
    assert set(block["methods"]) == {"Signed2SlopeGamma", "Signed2SlopeGammaReg"}
    for result in block["methods"].values():
        assert result["comparisons"] == 56
        assert result["max_abs_prediction_diff"] < 1e-8
        assert result["max_abs_mse_diff"] < 1e-8
        assert result["menu_decisions"] == 48
        assert result["changed_menu_decisions"] == 0
