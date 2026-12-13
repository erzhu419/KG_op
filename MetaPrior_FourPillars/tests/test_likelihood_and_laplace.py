"""Numerical identities for the contrast and full-response experiments."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad
from scipy.special import digamma, lambertw
from scipy.stats import gamma

from metaprior_var.likelihood import (
    corrected_log_variance, fit_gamma_laplace, fit_gamma_laplace_1d,
    fit_joint_normal_gamma_1d, fit_joint_normal_gamma_laplace,
    gamma_curvature, gamma_kl, gamma_log_likelihood, gamma_nll, gamma_score,
    quadrature_gamma_evidence_1d, quadrature_gamma_evidence_2d,
    replication_contrasts, sample_variance,
)


def test_contrasts_and_corrected_log_variance(caplog):
    samples = [[-1.0, 1.0], [2.0, 4.0, 6.0, 8.0]]
    mean, Q, r = replication_contrasts(samples)
    assert_array_equal(mean, [0.0, 5.0])
    assert_array_equal(Q, [2.0, 20.0])
    assert_array_equal(r, [2, 4])
    s = sample_variance(samples)
    assert_array_equal(s, [2.0, 20 / 3])
    z, noise = corrected_log_variance(s, r)
    a = (r - 1) / 2
    assert_allclose(z, np.log([2, 20 / 3]) - digamma(a) + np.log(a), rtol=0, atol=1e-13)
    assert_allclose(noise, [np.pi**2 / 2, np.pi**2 / 2 - 4], rtol=0, atol=1e-12)
    assert not caplog.records
    z_zero, _ = corrected_log_variance([0], 3)
    assert_allclose(z_zero, [np.log(1e-12) - digamma(1)])
    assert "clamped 1" in caplog.text
    assert gamma_curvature(1.0, 0.0, 3) == 0.0
    assert gamma_nll(1.0, 0.0, 3) == 1.0
    # A zero variance contributes only a linear loss, even at exp(1500).
    zero = fit_gamma_laplace([0], 4, 0.0, [[1000.0]])
    assert zero.mode[0] == -1500.0 and zero.cov[0, 0] == 1000.0


def test_elementwise_derivatives_density_and_kl():
    h = np.array([[-0.8, 0.3], [0.4, -1.0], [1.3, 0.7]])
    r = np.array([[2], [4], [12]])
    s = np.array([[0.3], [1.6], [2.4]])
    eps = 1e-5
    for func, derivative in [(gamma_nll, gamma_score), (gamma_score, gamma_curvature)]:
        diff = (func(h + eps, s, r) - func(h - eps, s, r)) / (2 * eps)
        assert_allclose(diff, derivative(h, s, r), rtol=0, atol=1e-7)
    a = (r - 1) / 2
    assert_allclose(gamma_log_likelihood(h, s, r), gamma.logpdf(s, a, scale=np.exp(h) / a),
                    atol=1e-13, rtol=0)
    g = np.log(s)
    assert_allclose(gamma_kl(h, g, r), gamma_nll(h, s, r) - gamma_nll(g, s, r),
                    atol=1e-13, rtol=0)
    assert gamma_kl(h[:0], g[:0], r[:0]).shape == (0, 2)


def test_laplace_stationarity_evidence_and_prediction():
    K = np.array([[1.4, 0.5, -0.1], [0.5, 0.9, 0.3], [-0.1, 0.3, 1.2]])
    s, r, m = [0.0, 2.5, 0.02], [2, 4, 8], [0.1, -0.2, 0.3]
    fit = fit_gamma_laplace(s, r, m, K)
    assert fit.jitter_used == 0.0
    alpha = np.linalg.solve(K, fit.mode - m)
    assert np.linalg.norm(alpha + gamma_score(fit.mode, s, r)) < 1e-10
    assert_allclose(fit.alpha, alpha, rtol=0, atol=1e-13)
    W = np.diag(gamma_curvature(fit.mode, s, r))
    system = np.eye(3) + K @ W
    expected_cov = np.linalg.solve(system, K)
    assert_allclose(fit.cov, expected_cov, rtol=0, atol=1e-13)
    nlp = gamma_nll(fit.mode, s, r).sum() + (fit.mode - m) @ alpha / 2
    assert abs(fit.log_Z + nlp + np.linalg.slogdet(system)[1] / 2) < 1e-13
    cross = np.array([[0.1, -0.3, 0.2], [-0.1, 0.4, 0.0]])
    mu, var = fit.predict([0.1, -0.1], cross, [1.0, 0.8])
    assert_allclose(mu, [0.1, -0.1] + cross @ alpha, atol=1e-13, rtol=0)
    shrink = cross @ W @ np.linalg.solve(system, cross.T)
    assert_allclose(var, [1.0, 0.8] - shrink.diagonal(), atol=1e-13, rtol=0)


def test_nearly_rank_deficient_prior_keeps_unperturbed_dual_stationarity():
    phi = np.tile([1, -1], 14)
    s = np.exp(np.linspace(-3.0, 2.0, len(phi)))
    K = 4 + np.outer(phi, phi) + 1e-10 * np.eye(len(phi))
    fit = fit_gamma_laplace(s, 4, 0.0, K)
    assert fit.jitter_used == 0.0
    assert np.linalg.norm(fit.alpha + gamma_score(fit.mode, s, 4)) < 1e-10
    assert_allclose(fit.mode, K @ fit.alpha, atol=1e-13, rtol=0)


@pytest.mark.parametrize(
    "r, log_gap, mean_gap",
    [(2, 0.010054054641969068, 0.11205516615435328),
     (4, 0.000838588350358549, 0.11338042507826859)],
    ids=["r2", "r4"],
)
def test_scalar_laplace_vs_quadrature(r, log_gap, mean_gap):
    # Standard normal latent prior, one observed unbiased variance of 1.3.
    fit = fit_gamma_laplace([1.3], r, [0.0], [[1.0]])
    ref = quadrature_gamma_evidence_1d([1.3], r)
    a = (r - 1) / 2
    exact_mode = lambertw(1.3 * a * np.exp(a)).real - a
    assert abs(fit.mode[0] - exact_mode) < 1e-12

    def integrate(power):
        def integrand(x):
            return x**power * np.exp(-a * (x + 1.3 * np.exp(-x)) - x**2 / 2)
        return quad(integrand, -15, 15, epsabs=1e-14, epsrel=2e-14)[0] / np.sqrt(2 * np.pi)

    Z = integrate(0)
    mean = integrate(1) / Z
    assert_allclose([ref.Z, ref.mean, ref.variance], [Z, mean, integrate(2) / Z - mean**2],
                    atol=2e-14, rtol=0)
    assert abs(abs(fit.log_Z - ref.log_Z) - log_gap) < 1e-12
    assert abs(abs(fit.mode[0] - ref.mean) - mean_gap) < 1e-12
    print(f"r={r} |Δlog Z|={abs(fit.log_Z-ref.log_Z)!r} "
          f"|Δmean|={abs(float(fit.mode[0])-ref.mean)!r} "
          f"|ΔZ|={abs(float(np.exp(fit.log_Z))-ref.Z)!r}")


def test_factor_and_two_dimensional_quadrature():
    s, phi = [0.7, 2.0, 0.5, 0.4], np.array([1.0, -1.0, -1.0, 1.0])
    fit = fit_gamma_laplace_1d(s, 4, phi, mean=0.4, variance=0.7, c=0.2)
    h = 0.2 + fit.mode * phi
    assert abs(phi @ gamma_score(h, s, 4) + (fit.mode - 0.4) / 0.7) < 1e-10
    # c+beta and c-beta are iid standard normal under this bivariate prior.
    joint = quadrature_gamma_evidence_2d(s, 4, phi, covariance=0.5 * np.eye(2), nodes=72)
    plus = quadrature_gamma_evidence_1d([0.7, 0.4], 4)
    minus = quadrature_gamma_evidence_1d([2.0, 0.5], 4)
    assert abs(joint.log_Z - plus.log_Z - minus.log_Z) < 1e-12
    assert_allclose(joint.g_mean, [plus.mean, minus.mean, minus.mean, plus.mean], atol=1e-12, rtol=0)
    transform = np.array([[1, 1], [1, -1]])
    assert_allclose(transform @ joint.cov @ transform.T, np.diag([plus.variance, minus.variance]),
                    atol=1e-12, rtol=0)


def test_raw_data_challengers_count_normal_observations_once():
    Y = np.array([[0.7, -0.1, 1.2], [1.1, 0.5, -0.8]])
    K = np.array([[1.2, 0.4], [0.4, 0.9]])
    known = fit_joint_normal_gamma_laplace(Y, 0.0, K, f=[0.2, 0.1])
    energy = np.sum((Y - np.array([[0.2], [0.1]])) ** 2, axis=1)
    assert np.linalg.norm(known.alpha + (3 - energy * np.exp(-known.mode)) / 2) < 1e-10
    scalar = fit_joint_normal_gamma_1d(Y, [1, -1])
    sign = np.array([1, -1])
    score = (3 - (Y**2).sum(axis=1) * np.exp(-scalar.mode * sign)) / 2
    assert abs(scalar.mode + sign @ score) < 1e-10
    joint = fit_joint_normal_gamma_laplace(Y, 0.0, K, f=None)
    residual = Y - joint.f_mode
    scale = np.exp(-joint.mode)
    cross = scale * residual.sum(axis=1)
    curvature = 0.5 * scale * (residual**2).sum(axis=1)
    assert abs(joint.f_mode / 4 - cross.sum()) < 1e-10
    assert np.linalg.norm(joint.alpha + 1.5 - curvature) < 1e-10
    # Check the joint Hessian system after multiplying the first two rows by K.
    system = np.block([[np.eye(2) + K @ np.diag(curvature), (K @ cross)[:, None]],
                       [cross[None, :], np.array([[0.25 + 3 * scale.sum()]])]])
    expected = np.linalg.solve(system, np.vstack([K, np.zeros(2)]))[:2]
    assert_allclose(joint.cov, expected, rtol=0, atol=1e-12)
    _, var = joint.predict(0.0, K, K.diagonal())
    assert_allclose(var, expected.diagonal(), rtol=0, atol=1e-12)


def test_joint_unknown_mean_selects_lowest_profile_mode():
    # The other local minimum at f ≈ -0.891 has negative log posterior 2.903.
    Y = np.array([[-1.3, -0.7], [1.99, 2.01]])
    fit = fit_joint_normal_gamma_laplace(Y, 0.0, 4 * np.eye(2), f=None)
    residual = Y - fit.f_mode
    nlp = (fit.f_mode**2 + fit.mode @ fit.mode) / 8 + fit.mode.sum()
    nlp += 0.5 * (residual**2).sum(axis=1) @ np.exp(-fit.mode)
    assert nlp <= 2.202
    assert_allclose(fit.f_mode, 1.985755314543299, atol=1e-10, rtol=0)
    assert abs(fit.f_mode / 4 - residual.sum(axis=1) @ np.exp(-fit.mode)) < 1e-10


def test_joint_unknown_mean_coincident_profile_starts():
    fit = fit_joint_normal_gamma_laplace([[-1.0, 1.0], [0.0, 0.0]], 0.0, np.eye(2), f=None)
    assert fit.f_mode == 0.0
    assert np.isfinite(fit.log_Z)


def test_empty_and_invalid_data(caplog):
    fit = fit_gamma_laplace([], [], [], np.empty((0, 0)))
    assert fit.log_Z == 0.0 and fit.cov.shape == (0, 0)
    mu, var = fit.predict([1, 2], np.empty((2, 0)), [0.2, 0.4])
    assert_array_equal(mu, [1, 2])
    assert_array_equal(var, [0.2, 0.4])
    with pytest.raises(ValueError):
        sample_variance([[1, 2], [3]])
    with pytest.raises(ValueError):
        gamma_nll(0.0, 0.1, 1)
    with pytest.raises(ValueError):
        fit_gamma_laplace([1, 2], 2, 0.0, [[1, 2], [2, 1]])
    with pytest.raises(ValueError):
        fit_gamma_laplace([1, 2], 2, 0.0, np.ones((2, 2)), jitter=0)
    fit = fit_gamma_laplace([1, 2], 2, 0.0, np.ones((2, 2)))
    assert fit.jitter_used == 1e-6 and "numerical jitter" in caplog.text
