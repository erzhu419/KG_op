"""Deterministic comparator checks on the same heterogeneous-replication data."""
from itertools import product

import numpy as np
import pytest
from scipy.special import softmax

from metaprior_var.archive import fit_source_archive
from metaprior_var.baselines import (
    ArchiveOnlyBaseline, BlockOracle, DSP_Het_Gamma, FixedZeroBaseline, GlobalWarmCold,
    Isotropic_Gamma, LogVarGaussian_OAK, PooledConstBaseline, Signed1SlopeGamma,
    Signed1SlopeGammaReg, Signed2SlopeGamma, Signed2SlopeGammaReg, SKIMFA_Gamma,
    TargetOnlyOAK, UnconditionalPool,
)
from metaprior_var.likelihood import corrected_log_variance, gamma_score
from metaprior_var.transfer import BlockwiseGammaTransfer, PRIOR

SITES = np.array(list(product((-1.0, 1.0), repeat=4)))
X = SITES[[0, 2, 6, 7, 8, 11, 14]]
TEST = SITES[[1, 3, 5, 13]]
Y = np.array([0.1, 0.9, 0.6, 3, 1.3, 0.4, 2.8])
R = np.array([2, 3, 4, 5, 4, 2, 4])


@pytest.fixture(scope="module")
def archive():
    g = 0.6 * SITES[:, 0] + 0.5 * SITES[:, 1] * SITES[:, 2]
    return fit_source_archive([(SITES, np.exp(g), 4), (SITES, np.exp(0.7 * g), 4)])


def test_weighted_intercepts(archive, caplog):
    p = PooledConstBaseline()
    expected = np.log(np.average(Y, weights=R - 1))
    np.testing.assert_allclose(p.predict(X, Y, R, TEST), expected, atol=1e-14)
    score = np.add(*archive.scores(X))
    expected = np.log(np.average(Y * np.exp(-score), weights=R - 1))
    pred = ArchiveOnlyBaseline(archive).predict(X, Y, R, TEST)
    np.testing.assert_allclose(pred, expected + np.add(*archive.scores(TEST)), atol=1e-14)
    assert np.all(p.predict(X, 0 * Y, R, TEST) == np.log(1e-12))
    assert "1e-12" in caplog.text


@pytest.mark.parametrize("control", [Signed1SlopeGamma, Signed2SlopeGamma])
def test_signed_profile_joint_first_order_conditions(archive, control):
    model = control(archive, ridge=0.05)
    pred = model.predict(X, Y, R, X)
    score = gamma_score(pred, Y, R)
    assert abs(score.sum()) < 1e-12
    design = np.column_stack(archive.scores(X))
    if control is Signed1SlopeGamma:
        design = design.sum(axis=1, keepdims=True)
    grad = design.T @ score + 2 * model.ridge * model.beta
    np.testing.assert_allclose(grad, 0, atol=1e-8)


def test_single_site_sources_reduce_signed_controls_to_pooling():
    archive = fit_source_archive([(X[:1], Y[:1], R[:1])])
    expected = PooledConstBaseline().predict(X, Y, R, TEST)
    for model in (Signed1SlopeGamma(archive), Signed2SlopeGamma(archive)):
        np.testing.assert_allclose(model.predict(X, Y, R, TEST), expected)
        np.testing.assert_array_equal(model.beta, np.zeros_like(model.beta))


@pytest.mark.parametrize("legacy,regularized", [
    (Signed1SlopeGamma, Signed1SlopeGammaReg), (Signed2SlopeGamma, Signed2SlopeGammaReg),
])
def test_preregistered_standard_normal_slope_prior(archive, legacy, regularized):
    original, model = legacy(archive), regularized(archive)
    assert original.ridge == 1e-6 and model.ridge == 0.5
    expected = legacy(archive, ridge=0.5).predict(X, Y, R, TEST)
    np.testing.assert_array_equal(model.predict(X, Y, R, TEST), expected)
    score = gamma_score(model.predict(X, Y, R, X), Y, R)
    np.testing.assert_allclose(model._design(X).T @ score + model.beta, 0, atol=1e-8)
    assert np.linalg.norm(model.beta) < np.linalg.norm(original.fit(X, Y, R).beta)


def test_fixed_zero_is_independent_of_archive_and_contrasts(archive):
    for src, y in ((archive, Y), (None, Y * 1e5)):
        np.testing.assert_array_equal(FixedZeroBaseline(src).predict(X, y, R, TEST),
                                      np.zeros(len(TEST)))


def test_global_and_oracle_only_use_selected_masks(archive):
    cold = TargetOnlyOAK().predict(X, Y, R, TEST)
    warm = UnconditionalPool(archive).predict(X, Y, R, TEST)
    global_model = GlobalWarmCold(archive)
    eb = global_model.predict_eb(X, Y, R, TEST)
    np.testing.assert_allclose(eb.mean, softmax(eb.log_Z) @ np.stack([cold, warm]))
    protected = global_model.predict_protected_sequential(X, Y, R, TEST, L=2.0)
    np.testing.assert_array_equal(protected.weights[0], [0.5, 0.5])
    assert protected.forecasts.shape == (len(X), 2)
    oracle = BlockOracle(archive, ("signed", "cold"))
    np.testing.assert_allclose(oracle.predict(X[:0], [], 4, TEST), archive.scores(TEST)[0])


def test_gaussian_control_matches_dense_conditioning(archive):
    z, noise = corrected_log_variance(Y, R)
    means, logs = [], []
    for m, K in BlockwiseGammaTransfer(archive)._priors(X, TEST):
        n = len(X)
        A = K[:n] + np.diag(noise)
        delta = z - m[:n]
        alpha = np.linalg.solve(A, delta)
        logs.append(-0.5 * (np.linalg.slogdet(A)[1] + delta @ alpha))
        means.append(m[n:] + K[n:] @ alpha)
    expected = softmax(np.log(PRIOR) + logs) @ np.stack(means)
    pred = LogVarGaussian_OAK(archive).predict(X, Y, R, TEST)
    np.testing.assert_allclose(pred, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("control", [SKIMFA_Gamma, DSP_Het_Gamma, Isotropic_Gamma])
def test_laplace_evidence_hypergradient_and_map(control):
    model = control()
    np.testing.assert_array_equal(model.predict(X[:0], [], 4, TEST), np.zeros(len(TEST)))
    init = model._initial(X.shape[1])
    theta = init + np.linspace(-0.5, 0.3, len(init))
    obj = model._objective
    h = 1e-5
    finite_difference = [
        (obj(theta + d, X, Y, R)[0] - obj(theta - d, X, Y, R)[0]) / (2 * h)
        for d in h * np.eye(len(init))
    ]
    np.testing.assert_allclose(obj(theta, X, Y, R)[1], finite_difference, rtol=0, atol=1e-7)
    pred = model.predict(X, Y, R, TEST)
    assert np.isfinite(pred).all() and pred.shape == (len(TEST),)
    assert obj(model.theta, X, Y, R)[0] < obj(init, X, Y, R)[0]
    assert model.theta.shape == init.shape
    np.testing.assert_allclose(np.diag(model._kernel(X, X)), 1, rtol=0, atol=1e-14)


def test_dsp_length_mode_scales_with_square_root_dimension():
    model = DSP_Het_Gamma()
    ratio = np.exp(model._initial(64)[0] - model._initial(4)[0])
    assert ratio == pytest.approx(4, abs=1e-14)
