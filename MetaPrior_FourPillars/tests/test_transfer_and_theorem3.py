"""Transfer, hidden-polarity and predictable-risk checks on fixed inputs."""
from dataclasses import fields
from hashlib import sha256
from itertools import combinations, product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import softmax

from metaprior_var import benchmarks
from metaprior_var.archive import pair_scores
from metaprior_var.baselines import Signed1SlopeGamma, Signed2SlopeGamma
from metaprior_var.kernels import pair_integral
from metaprior_var.likelihood import fit_gamma_laplace, gamma_kl, gamma_nll
from metaprior_var.transfer import (
    MASKS, PRIOR, BlockwiseGammaTransfer, fit_source_archive, gamma_mgf, protected_aggregate,
)

GRID = np.array(list(product((-1., 1.), repeat=5)))
PHI = GRID[:, 0] * GRID[:, 1]


@pytest.fixture(scope="module")
def signed():
    g = 0.5 * GRID[:, 3] + 0.4 * PHI
    return fit_source_archive([(GRID, np.exp(g + shift), 4) for shift in (0.3, 0., -0.25)])


def test_hidden_world_reuses_archive_bytes_and_fit(monkeypatch):
    original = benchmarks.fit_source_archive
    inputs, fits = [], []

    def record(tasks):
        inputs.append(benchmarks.archive_bytes(tasks))
        return original(tasks)

    def capture(src, target, surface, L, oracle):
        fits.append((src, target, L, oracle))
        return {"mse": {}}, {}

    monkeypatch.setattr(benchmarks, "fit_source_archive", record)
    monkeypatch.setattr(benchmarks, "_evaluate", capture)
    rows = list(benchmarks._reversal(0, True))
    assert len(inputs) == 1 and len(fits) == 2
    assert inputs[0] == benchmarks.archive_bytes(benchmarks.reversal_archive(0, 0.4))
    assert {row["archive_hash"] for row in rows} == {sha256(inputs[0]).hexdigest()}
    (src, A, L, oracle), (same, B, width, mask) = fits
    assert src is same and oracle == mask and L == width
    assert [f.name for f in fields(A)] == ["X", "Y", "test"]
    assert A.X.tobytes() == B.X.tobytes() and A.test.tobytes() == B.test.tobytes()
    assert A.X.shape == (16, 150) and A.test.shape == (256, 150)
    assert np.sum(A.X[:, 0] * A.X[:, 1]) == 0
    assert A.Y.tobytes() != B.Y.tobytes()
    assert not set(map(bytes, A.X)).intersection(map(bytes, A.test))


def test_empty_weights_marginals_and_frozen_intercepts(signed):
    assert abs(signed.p_src.sum() - signed.main.trace) < 1e-14
    assert abs(pair_integral(signed.b_src) - signed.pair.trace) < 1e-14
    model = BlockwiseGammaTransfer(signed)
    eb = model.predict_eb(GRID[:0], [], [], GRID)
    assert_array_equal(eb.weights, PRIOR)
    assert_array_equal(np.exp(eb.log_Z), np.ones(9))
    assert_array_equal(eb.q, [[0.625, 0.1875, 0.1875]] * 2)
    assert_allclose(eb.mean, 3 / 16 * np.add(*signed.scores(GRID)), atol=1e-14)
    assert_allclose(signed.intercepts - signed.intercepts[1], [0.3, 0., -0.25], atol=1e-12)
    seq = model.predict_protected_sequential(GRID[:0], [], [], GRID, 4)
    assert_allclose(seq.mean, eb.mean)
    with pytest.raises(ValueError):
        signed.pair.coef[0] = 0


def test_gamma_eb_and_structure_normalization(signed):
    model = BlockwiseGammaTransfer(signed)
    for mask, (mean, K) in zip(MASKS, model._priors(GRID, GRID[:0])):
        if "signed" not in mask:
            assert_allclose(K.diagonal().mean(), 5., atol=1e-13, rtol=0)
            assert_array_equal(mean, 0.)
        assert np.linalg.eigvalsh(K)[0] > -1e-12
    x, y, test = GRID[::6], np.linspace(0.3, 1.4, 6), GRID[1::6]
    eb = model.predict_eb(x, y, 2, test)
    logs, means = [], []
    for mu, K in model._priors(x, test):
        n = len(x)
        fit = fit_gamma_laplace(y, 2, mu[:n], K[:n])
        logs.append(fit.log_Z)
        means.append(mu[n:] + K[n:] @ np.linalg.solve(K[:n], fit.mode - mu[:n]))
    w = softmax(np.log(PRIOR) + logs)
    assert_allclose(eb.mean, w @ np.stack(means), atol=1e-12, rtol=0)
    assert_allclose(eb.q, [w.reshape(3, 3).sum(axis=i) for i in (1, 0)], atol=1e-14)


def test_walsh_u_statistic_and_random_sign_support():
    X = GRID[:11]
    w = np.linspace(-0.6, 0.35, len(X))
    brute = []
    for j, k in combinations(range(X.shape[1]), 2):
        W = X[:, j] * X[:, k] * w
        brute.append(np.mean([a * b for a, b in combinations(W, 2)]))
    assert_allclose(pair_scores(X, w), brute, rtol=0, atol=1e-15)
    assert_array_equal(pair_scores(X[:1], w[:1]), 0)
    # Balanced latent signs on two orthogonal pure interactions.
    second = GRID[:, 2] * GRID[:, 4]
    tasks = [(GRID, np.exp(a * 0.6 * PHI + b * 0.5 * second), 4)
             for a, b in product([-1, 1], repeat=2)]
    src = fit_source_archive(tasks)
    assert set(map(tuple, src.pair.indices[:2])) == {(0, 1), (2, 4)}
    assert_allclose(src.scores(GRID)[1], 0., atol=1e-12)
    assert (src.pair.C.diagonal()[:2] > 0.02).all()
    assert np.linalg.eigvalsh(src.pair.U).min() > 0
    model = BlockwiseGammaTransfer(src, masks=[("cold", "structure")])
    (m, K), = model._priors(GRID, GRID[:0])
    assert_array_equal(m, 0.)
    captured = sum(v @ K @ v for v in (PHI, second)) / len(GRID)**2
    assert captured > 0.4  # most of the 0.5 pair mass, even with no main signal


@pytest.mark.parametrize("model", [Signed1SlopeGamma, Signed2SlopeGamma])
def test_negative_recalibration(signed, model):
    y = np.exp(0.23 - np.add(*signed.scores(GRID)))
    fitted = model(signed, ridge=1e-12).fit(GRID, y, 4)
    assert_allclose(fitted.beta, -1., atol=1e-8, rtol=0)
    assert abs(fitted.alpha - 0.23) < 1e-10


def test_prefix_predictability_and_exact_average(signed):
    x, test = GRID[::7], GRID[:4]
    y, r = np.linspace(0.45, 1.5, len(x)), np.array([2, 2, 4, 2, 4])
    model = BlockwiseGammaTransfer(signed)
    result = model.predict_protected_sequential(x, y, r, test, 1.)
    changed = model.predict_protected_sequential(x, np.r_[y[:2], 4 * y[2:]], r, test, 1.)
    assert_array_equal(changed.forecasts[:3], result.forecasts[:3])
    assert_array_equal(changed.weights[:3], result.weights[:3])
    assert result.eta == pytest.approx(1 / (3 * np.e), abs=1e-16)
    average = np.zeros(len(test))
    for i in range(len(x)):
        losses = gamma_nll(result.forecasts[:i], y[:i, None], r[:i, None]).sum(axis=0)
        w = softmax(np.log(PRIOR) - result.eta * losses)
        assert_allclose(result.weights[i], w, rtol=0, atol=1e-14)
        for j, mask in enumerate(MASKS):
            fit = BlockwiseGammaTransfer(signed, [mask]).predict_eb(x[:i], y[:i], r[:i], test)
            average += w[j] * np.clip(fit.mean, -0.5, 0.5) / len(x)
    assert_allclose(average, result.mean, rtol=0, atol=1e-13)
    with pytest.raises(ValueError):
        result.diagnostics(np.ones(len(x)), r)


def test_theorem3_exact_mgf_and_50_adversarial_paths():
    rng = np.random.default_rng(65)
    n, L = 64, 1.
    r = rng.choice([2, 4], size=n)
    a = (r - 1) / 2
    gaps = []
    for _ in range(50):
        truth = rng.uniform(-L / 2, L / 2, n)
        experts = rng.normal(-truth[:, None], 0.5, size=(n, 9))
        experts[:, 0] = truth
        y = rng.gamma(a, np.exp(truth) / a)
        seq = protected_aggregate(experts, y, r, PRIOR, L)
        check = seq.diagnostics(truth, r)
        assert check["max_mgf"] <= 1 + 1e-14 and check["max_curvature"] <= 0
        h, m = seq.forecasts, seq.mixture[:, None]
        F, F2 = gamma_mgf(h, m, truth[:, None], a[:, None], seq.eta)
        den = 1 - seq.eta * np.exp(truth[:, None]) * (np.exp(-m) - np.exp(-h))
        expected = np.exp(seq.eta * a[:, None] * (m - h)) / den**a[:, None]
        assert_allclose(F, expected, rtol=0, atol=1e-14)
        assert np.max(F2) < 0
        assert np.max(np.sum(F * seq.weights, axis=1)) <= 1 + 1e-14
        gap = gamma_kl(seq.mixture, truth, r).sum() - (
            gamma_kl(h, truth[:, None], r[:, None]).sum(axis=0) - np.log(PRIOR) / seq.eta)
        assert_allclose(check["gap"], gap.max(), rtol=0, atol=1e-14)
        gaps.append(gap)
    # The expectation precedes minimization over experts in Theorem 3.
    assert np.mean(gaps, axis=0).max() <= 0
