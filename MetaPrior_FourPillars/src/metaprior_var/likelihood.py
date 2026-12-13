"""Gamma contrast likelihood, latent Gaussian conditioning and factor references.

Evidence throughout omits terms constant in the latent parameters. The raw
response challenger and contrast evidence refer to different experiments.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import logging

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import brentq
from scipy.special import digamma, gammaln, logsumexp, polygamma, roots_hermitenorm

Array = NDArray[np.float64]
_LOG = logging.getLogger(__name__)


def _vector(x: ArrayLike, n: int) -> Array:
    v = np.broadcast_to(np.asarray(x, dtype=float), (n,))
    if not np.isfinite(v).all():
        raise ValueError("expected finite values")
    return v


def replication_contrasts(Y: ArrayLike) -> tuple[Array, Array, Array]:
    """Return site means, residual sums of squares Q and replication counts.

    A vector is one site. A sequence of rows may have unequal row lengths.
    """
    rows = list(Y)
    if rows and np.isscalar(rows[0]):
        rows = [rows]
    means, Q, r = np.empty((3, len(rows)))
    for i, row in enumerate(rows):
        y = np.asarray(row, dtype=float)
        if y.ndim != 1 or y.size < 2 or not np.isfinite(y).all():
            raise ValueError("each site needs at least two finite replications")
        means[i] = y.mean()
        residual = y - means[i]
        Q[i] = residual @ residual
        r[i] = y.size
    return means, Q, r


def sample_variance(Y: ArrayLike) -> Array:
    """The unbiased sample variance S² = Q/(r-1)."""
    _, Q, r = replication_contrasts(Y)
    return Q / (r - 1)


def contrast_data(S2: ArrayLike, r: ArrayLike) -> tuple[Array, Array]:
    """Validate and broadcast S² and return it with Gamma shapes a."""
    s, counts = np.broadcast_arrays(np.asarray(S2, float), np.asarray(r, float))
    if not np.isfinite(s).all() or np.any(s < 0):
        raise ValueError("sample variances must be finite and nonnegative")
    if not np.isfinite(counts).all() or np.any((counts < 2) | (counts != np.floor(counts))):
        raise ValueError("replication counts must be integers >= 2")
    return s, (counts - 1) / 2


def log_variance(S2: ArrayLike) -> Array:
    """Apply the numerical floor only to a logarithm of the observation."""
    s = np.asarray(S2, float)
    if not np.isfinite(s).all() or np.any(s < 0):
        raise ValueError("invalid sample variance")
    count = np.count_nonzero(s < 1e-12)
    if count:
        _LOG.warning("clamped %d sample variance(s) to 1e-12 for log S²", count)
    return np.log(np.maximum(s, 1e-12))


def corrected_log_variance(S2: ArrayLike, r: ArrayLike) -> tuple[Array, Array]:
    s, a = contrast_data(S2, r)
    return log_variance(s) - digamma(a) + np.log(a), polygamma(1, a)


def _ratio(s: Array, h: Array) -> Array:
    # Preserve exact zero under a large negative log variance, avoiding 0*inf.
    return s * np.exp(np.where(s == 0, 0.0, -h))


def gamma_nll(h: ArrayLike, S2: ArrayLike, r: ArrayLike) -> Array:
    s, a = contrast_data(S2, r)
    h = np.asarray(h, float)
    return a * (h + _ratio(s, h))


def gamma_score(h: ArrayLike, S2: ArrayLike, r: ArrayLike) -> Array:
    """Derivative of the negative log likelihood."""
    s, a = contrast_data(S2, r)
    return a * (1 - _ratio(s, np.asarray(h, float)))


def gamma_curvature(h: ArrayLike, S2: ArrayLike, r: ArrayLike) -> Array:
    s, a = contrast_data(S2, r)
    return a * _ratio(s, np.asarray(h, float))


def gamma_log_likelihood(h: ArrayLike, S2: ArrayLike, r: ArrayLike) -> Array:
    """Log density of S² with shape a and rate a exp(-h), including constants."""
    s, a = contrast_data(S2, r)
    return a * np.log(a) - gammaln(a) + (a - 1) * log_variance(s) - gamma_nll(h, s, r)


def gamma_kl(h: ArrayLike, g: ArrayLike, r: ArrayLike) -> Array:
    """Conditional KL from truth g to forecast h."""
    _, a = contrast_data(0.0, r)
    delta = np.asarray(g, float) - np.asarray(h, float)
    return a * (np.expm1(delta) - delta)


@dataclass(frozen=True)
class LaplaceFit:
    mode: Array
    cov: Array
    log_Z: float
    alpha: Array
    _sqrt_w: Array
    _chol_B: Array
    jitter_used: float = 0.0
    f_mode: float | None = None
    _mean_direction: Array | None = None

    def predict(
        self, m_test: ArrayLike, K_cross: ArrayLike, K_diag: ArrayLike
    ) -> tuple[Array, Array]:
        """Predict latent g using test-by-training covariance and test diagonal."""
        cross = np.asarray(K_cross, float)
        if cross.ndim != 2 or cross.shape[1] != self.mode.size:
            raise ValueError("K_cross must have shape (n_test, n_train)")
        m = _vector(m_test, len(cross))
        diag = _vector(K_diag, len(cross))
        if not self.mode.size:
            return m.copy(), diag.copy()
        V = solve_triangular(self._chol_B, self._sqrt_w[:, None] * cross.T, lower=True)
        variance = diag - np.sum(V * V, axis=0)
        if self._mean_direction is not None:
            variance += (cross @ self._mean_direction) ** 2
        return m + cross @ self.alpha, variance

    def predict_skew(
        self, m_test: ArrayLike, K_cross: ArrayLike, K_diag: ArrayLike, *, mode: str = "full",
        intercept_var: float | None = None,
    ) -> tuple[Array, Array]:
        """Leading mean correction, including for singular K.

        For partial corrections, an explicit intercept variance isolates its
        covariance contribution. Otherwise decompose by the test panel mean.
        """
        if self._mean_direction is not None or self.f_mode is not None:
            raise NotImplementedError("skew correction is only defined for fixed-mean Gamma contrast fits")
        if mode not in ("full", "intercept_only", "centered_only"):
            raise ValueError("invalid skew correction mode")
        cross = np.asarray(K_cross, float)
        mean, variance = self.predict(m_test, cross, K_diag)
        if not self.mode.size or not mean.size:
            return mean, variance
        w = self._sqrt_w ** 2
        v = w * np.diag(self.cov)
        direction = v - w * (self.cov @ v)
        delta = 0.5 * (cross @ direction)
        if mode != "full":
            delta_int = (0.5 * intercept_var * float(np.sum(direction))
                         if intercept_var is not None else float(np.mean(delta)))
            delta = delta_int if mode == "intercept_only" else delta - delta_int
        return mean + delta, variance


def _positive_definite(K: ArrayLike, n: int, jitter: float) -> tuple[Array, float]:
    K = np.asarray(K, float)
    if n == 0 and K.shape == (0,):
        K = K.reshape(0, 0)
    if K.shape != (n, n) or not np.isfinite(K).all() or not np.allclose(
        K, K.T, rtol=1e-13, atol=1e-14
    ):
        raise ValueError("expected a finite symmetric prior covariance")
    if not np.isfinite(jitter) or jitter < 0:
        raise ValueError("jitter must be finite and nonnegative")
    try:
        cholesky(K, lower=True)
        return K, 0.0
    except np.linalg.LinAlgError:
        tolerance = 8 * np.finfo(float).eps * np.linalg.norm(K, np.inf) * n
        if jitter == 0 or np.linalg.eigvalsh(K)[0] < -tolerance:
            raise ValueError("prior covariance is not positive definite") from None
        # A numerical fallback for singular priors. Never perturb valid inputs.
        K = K + jitter * np.eye(n)
        cholesky(K, lower=True)
        _LOG.warning("prior Cholesky required numerical jitter %.3g", jitter)
        return K, jitter


def _solve_sites(s: Array, a: Array, m: Array, K: Array, jitter: float = 0.0) -> LaplaceFit:
    """Damped Newton in dual coordinates g = m + K alpha.

    The posterior gradient in site space is alpha + a - W. This avoids
    recovering alpha by an unstable solve with nearly singular K. The same
    equations also work for an exactly low-rank *factor* prior.
    """
    n = s.size
    alpha = np.zeros(n)
    if not n:
        return LaplaceFit(m.copy(), K.copy(), 0.0, alpha, alpha, K.copy())

    for _ in range(100):
        delta = K @ alpha
        g = m + delta
        w = a * _ratio(s, g)
        root = np.sqrt(w)
        L = cholesky(np.eye(n) + root[:, None] * K * root, lower=True)
        grad = alpha + (a - w)
        if np.linalg.norm(grad) < 1e-11:
            V = solve_triangular(L, root[:, None] * K, lower=True)
            cov = K - V.T @ V
            log_Z = -np.sum(a * g + w) - 0.5 * (delta @ alpha) - np.log(L.diagonal()).sum()
            return LaplaceFit(g, cov, float(log_Z), alpha, root, L, jitter)

        # (I + W K)^(-1) = I - sqrt(W) B^(-1) sqrt(W) K
        step = -grad + root * cho_solve((L, True), root * (K @ grad))
        dg = K @ step
        slope = grad @ dg
        prior_curvature = step @ dg
        scale = 1.0
        for _ in range(60):
            # Exact objective difference, with linear terms combined to avoid
            # subtracting two almost equal objectives near convergence.
            d = np.where(w == 0, 0.0, scale * dg)
            with np.errstate(over="ignore", invalid="ignore"):
                diff = scale * slope + 0.5 * scale**2 * prior_curvature + w @ (np.expm1(-d) + d)
            if np.isfinite(diff) and diff <= 1e-4 * scale * slope + 4 * np.finfo(float).eps:
                alpha += scale * step
                break
            scale *= 0.5
        else:
            raise RuntimeError("Gamma Newton line search failed")
    raise RuntimeError("Gamma posterior gradient did not converge")


def fit_gamma_laplace(
    S2: ArrayLike, r: ArrayLike, m_prior: ArrayLike, K_prior: ArrayLike, jitter: float = 1e-6
) -> LaplaceFit:
    """Fit a fixed Gamma GP. No Gaussian observation noise is added."""
    s, a = contrast_data(S2, r)
    K, added = _positive_definite(K_prior, s.size, jitter)
    return _solve_sites(s.ravel(), a.ravel(), _vector(m_prior, s.size), K, added)


def fit_joint_normal_gamma_laplace(
    Y: ArrayLike, m_prior: ArrayLike, K_prior: ArrayLike, f: ArrayLike | None = 0.0,
    *, mean_variance: float = 4.0, jitter: float = 1e-6,
) -> LaplaceFit:
    """Raw Normal likelihood via Q+r*(Ybar-f)^2, with total shape r/2.

    A supplied f is known. With f=None, jointly fit a common intercept with
    prior N(0, mean_variance) by profiling the conditional site modes. The
    scalar Schur complement accounts for mean uncertainty in g and evidence.
    """
    ybar, Q, r = replication_contrasts(Y)
    m = _vector(m_prior, len(r))
    K, added = _positive_definite(K_prior, len(r), jitter)

    def conditional(mu: ArrayLike) -> LaplaceFit:
        return _solve_sites(Q / r + (ybar - mu) ** 2, r / 2, m, K, added)

    if f is not None:
        return conditional(_vector(f, len(r)))
    if not (0 < mean_variance < np.inf):
        raise ValueError("mean_variance must be positive and finite")
    if not r.size:
        return replace(conditional(0.0), f_mode=0.0)

    def derivative(mu: float) -> float:
        mode = conditional(mu).mode
        return float(mu / mean_variance + (r * np.exp(-mode)) @ (mu - ybar))

    # Every stationary mean is a precision-weighted average of zero and
    # the site means. Search this interval from multiple brackets, adding
    # the site means and their local scales to resolve narrow minima.
    lo, hi = min(0.0, ybar.min()), max(0.0, ybar.max())
    spread = np.sqrt(Q / r)
    starts = np.unique(np.r_[np.linspace(lo, hi, 33), 0.0, ybar,
                             np.clip(ybar - spread, lo, hi), np.clip(ybar + spread, lo, hi)])
    slopes = np.array([derivative(x) for x in starts])
    roots = starts[slopes == 0].tolist()
    for i in np.flatnonzero((slopes[:-1] < 0) & (slopes[1:] > 0)):
        roots.append(brentq(derivative, starts[i], starts[i + 1], xtol=1e-14))

    best = None
    best_nlp = np.inf
    for mu in roots:
        fit = conditional(mu)
        precision = r * np.exp(-fit.mode)
        cross = precision * (ybar - mu)
        v = fit.cov @ cross
        schur = 1 / mean_variance + precision.sum() - cross @ v
        # Rank local modes by the joint negative log posterior, excluding
        # the Laplace determinant correction used for evidence.
        nlp = 0.5 * (mu**2 / mean_variance + (fit.mode - m) @ fit.alpha
                     + r @ fit.mode) + fit._sqrt_w @ fit._sqrt_w
        if schur > 0 and nlp < best_nlp:
            best_nlp, best = nlp, (mu, fit, cross, v, schur)
    if best is None:
        raise RuntimeError("no local mode found for the profiled joint posterior")
    mu, fit, cross, v, schur = best
    direction = cross - fit._sqrt_w**2 * v
    return replace(
        fit, f_mode=mu, cov=fit.cov + np.outer(v, v) / schur,
        log_Z=float(fit.log_Z - 0.5 * (mu**2 / mean_variance + np.log(mean_variance * schur))),
        _mean_direction=direction / np.sqrt(schur),
    )


@dataclass(frozen=True)
class FactorFit:
    """Laplace posterior for beta in g = c + beta phi."""
    mode: float
    variance: float
    log_Z: float


def fit_gamma_laplace_1d(
    S2: ArrayLike, r: ArrayLike, phi: ArrayLike = 1.0, mean: float = 0.0,
    variance: float = 1.0, c: ArrayLike = 0.0,
) -> FactorFit:
    s, a = contrast_data(S2, r)
    return _fit_factor(s.ravel(), a.ravel(), phi, mean, variance, c)[0]


def fit_gamma_laplace_1d_skew(
    S2: ArrayLike, r: ArrayLike, phi: ArrayLike = 1.0, mean: float = 0.0,
    variance: float = 1.0, c: ArrayLike = 0.0,
) -> tuple[FactorFit, float]:
    """Return the original fit and corrected coefficient using Cov(beta, g) = variance * phi."""
    s, a = contrast_data(S2, r)
    factor, fit, x = _fit_factor(s.ravel(), a.ravel(), phi, mean, variance, c)
    beta, _ = fit.predict_skew(mean, variance * x[None, :], variance)
    return factor, float(beta[0])


def _fit_factor(
    s: Array, a: Array, phi: ArrayLike, mean: float, variance: float, c: ArrayLike
) -> tuple[FactorFit, LaplaceFit, Array]:
    if not (0 < variance < np.inf):
        raise ValueError("variance must be positive and finite")
    x = _vector(phi, s.size)
    m = _vector(c, s.size) + mean * x
    fit = _solve_sites(s, a, m, variance * np.outer(x, x))
    mode = mean + variance * (x @ fit.alpha)
    var = 1 / (1 / variance + np.sum((fit._sqrt_w * x) ** 2))
    return FactorFit(float(mode), float(var), fit.log_Z), fit, x


def fit_joint_normal_gamma_1d(
    Y: ArrayLike, phi: ArrayLike = 1.0, mean: float = 0.0, variance: float = 1.0,
    c: ArrayLike = 0.0, f: ArrayLike = 0.0,
) -> FactorFit:
    ybar, Q, r = replication_contrasts(Y)
    s = Q / r + (ybar - _vector(f, len(r))) ** 2
    return _fit_factor(s, r / 2, phi, mean, variance, c)[0]


@dataclass(frozen=True)
class FactorEvidence:
    log_Z: float
    mean: float
    variance: float
    g_mean: Array

    @property
    def Z(self) -> float:
        return float(np.exp(self.log_Z))


@dataclass(frozen=True)
class JointEvidence:
    log_Z: float
    mean: Array
    cov: Array
    g_mean: Array

    @property
    def Z(self) -> float:
        return float(np.exp(self.log_Z))


def _quadrature(
    s: Array, a: Array, X: Array, offset: Array, mean: Array, cov: Array, nodes: int,
) -> JointEvidence:
    """Adaptive Gauss-Hermite quadrature with the full density ratio.

    Centering on the mode improves resolution. The proposal cancels out
    algebraically, retaining the exact non-quadratic posterior integrand.
    """
    if nodes < 2:
        raise ValueError("need at least two quadrature nodes")
    dim = mean.size
    if not s.size:
        return JointEvidence(0.0, mean.copy(), cov.copy(), offset.copy())
    prior_factor = cholesky(cov, lower=True)
    design = X @ prior_factor
    m = offset + X @ mean
    fit = _solve_sites(s, a, m, design @ design.T)
    center = design.T @ fit.alpha
    weighted = fit._sqrt_w[:, None] * design
    L = cholesky(np.eye(dim) + weighted.T @ weighted, lower=True)
    x, w = roots_hermitenorm(nodes)
    keep = w > 0
    axis = np.arange(keep.sum())
    indices = np.stack(np.meshgrid(*([axis] * dim), indexing="ij"), axis=-1).reshape(-1, dim)
    t = x[keep][indices]
    log_weights = np.log(w[keep][indices]).sum(axis=1) - dim * np.log(2 * np.pi) / 2
    u = center + solve_triangular(L.T, t.T).T
    g = m + u @ design.T
    log_lik = -(g + _ratio(s, g)) @ a
    log_terms = log_weights + log_lik + 0.5 * np.sum(t**2 - u**2, axis=1)
    normalizer = logsumexp(log_terms)
    log_Z = normalizer - np.log(L.diagonal()).sum()
    p = np.exp(log_terms - normalizer)
    beta = mean + u @ prior_factor.T
    post_mean = p @ beta
    centered = beta - post_mean
    post_cov = centered.T @ (p[:, None] * centered)
    return JointEvidence(float(log_Z), post_mean, post_cov, offset + X @ post_mean)


def quadrature_gamma_evidence_1d(
    S2: ArrayLike, r: ArrayLike, phi: ArrayLike = 1.0, mean: float = 0.0,
    variance: float = 1.0, c: ArrayLike = 0.0, nodes: int = 96,
) -> FactorEvidence:
    """Integrate over beta ~ N(mean, variance), g = c + phi * beta."""
    s, a = contrast_data(S2, r)
    if not (0 < variance < np.inf):
        raise ValueError("variance must be positive and finite")
    ref = _quadrature(
        s.ravel(), a.ravel(), _vector(phi, s.size)[:, None], _vector(c, s.size),
        np.array([mean]), np.array([[variance]]), nodes,
    )
    return FactorEvidence(ref.log_Z, float(ref.mean[0]), float(ref.cov[0, 0]), ref.g_mean)


def quadrature_gamma_evidence_2d(
    S2: ArrayLike, r: ArrayLike, phi: ArrayLike, mean: ArrayLike = (0.0, 0.0),
    covariance: ArrayLike | None = None, nodes: int = 48,
) -> JointEvidence:
    """Integrate over a Gaussian intercept and slope, g = c + phi * beta."""
    s, a = contrast_data(S2, r)
    cov = np.eye(2) if covariance is None else _positive_definite(covariance, 2, 0.0)[0]
    X = np.column_stack((np.ones(s.size), _vector(phi, s.size)))
    return _quadrature(s.ravel(), a.ravel(), X, np.zeros(s.size), _vector(mean, 2), cov, nodes)
