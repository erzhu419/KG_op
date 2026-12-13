"""Phase-0 and Phase-0.5 controls. Every predictor receives the same target contrasts."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, minimize
from scipy.spatial.distance import cdist
from scipy.special import expit, logsumexp, softmax

from .archive import SourceArchive
from .kernels import oak_blocks, pair_integral
from .likelihood import (
    _solve_sites, contrast_data, corrected_log_variance, fit_gamma_laplace, gamma_curvature,
    log_variance,
)
from .transfer import BlockwiseGammaTransfer, EvidenceResult, Mask, SequentialResult

Float = NDArray[np.float64]
COLD = ("cold", "cold")
SIGNED = ("signed", "signed")
CALIBRATED = ("calibrated", "calibrated")


def _intercept(y: Float, a: Float, offset: ArrayLike) -> float:
    """Exact intercept MLE given a fixed offset, using log-sum-exp."""
    if not y.size:
        return 0.0
    if not y.any():  # No finite MLE. Report and floor the pooled zero variance.
        return float(log_variance(0.0))
    return float(logsumexp(-np.broadcast_to(offset, y.shape), b=a * y) - np.log(a.sum()))


@dataclass
class FixedZeroBaseline:
    """Known central forecast for the paired reversal experiment."""

    archive: SourceArchive | None = None

    def predict(self, X: ArrayLike, S2: ArrayLike, r: ArrayLike, X_test: ArrayLike) -> Float:
        return np.zeros(len(X_test))


@dataclass
class PooledConstBaseline:
    archive: SourceArchive | None = None

    def predict(self, X: ArrayLike, S2: ArrayLike, r: ArrayLike, X_test: ArrayLike) -> Float:
        alpha = _intercept(*contrast_data(S2, r), 0.0)
        return np.full(len(X_test), alpha)


@dataclass
class ArchiveOnlyBaseline:
    archive: SourceArchive

    def predict(self, X: ArrayLike, S2: ArrayLike, r: ArrayLike, X_test: ArrayLike) -> Float:
        alpha = _intercept(*contrast_data(S2, r), np.add(*self.archive.scores(X)))
        return alpha + np.add(*self.archive.scores(X_test))


@dataclass
class Signed1SlopeGamma:
    """Unrestricted signed recalibration with penalty ridge * ||beta||²."""

    archive: SourceArchive
    ridge: float = 1e-6

    def _design(self, X: ArrayLike) -> Float:
        return np.add(*self.archive.scores(X))[:, None]

    def fit(self, X: ArrayLike, S2: ArrayLike, r: ArrayLike) -> Signed1SlopeGamma:
        y, a = contrast_data(S2, r)
        U = self._design(X)
        if y.shape != (len(U),) or self.ridge < 0 or not np.isfinite(self.ridge):
            raise ValueError("Expected one variance per row and finite nonnegative ridge")
        beta = np.zeros(U.shape[1])
        if y.any():
            # Centering removes the part of each slope absorbed by the intercept.
            V = U - np.average(U, weights=a, axis=0)
            log_mass = np.log(a * y, where=y > 0, out=np.full_like(y, -np.inf))
            total = a.sum()

            def profile(b: Float) -> tuple[float, Float]:
                linear = V @ b
                z = log_mass - linear
                norm = logsumexp(z)
                value = a @ linear + total * norm + self.ridge * (b @ b)
                grad = V.T @ (a - total * np.exp(z - norm)) + 2 * self.ridge * b
                return float(value), grad

            if len(beta) == 1:
                def score(t: float) -> float:
                    return float(profile(np.array([t]))[1][0])

                bound = 0.0 if score(0.0) == 0 else 1.0
                for _ in range(60):
                    if score(-bound) <= 0 <= score(bound):
                        beta[0] = brentq(score, -bound, bound, xtol=1e-13)
                        break
                    bound *= 2
                else:
                    raise ArithmeticError("No finite signed slope optimum bracketed")
            else:
                eye = np.eye(len(beta))
                for _ in range(120):
                    value, grad = profile(beta)
                    if np.max(np.abs(grad)) <= 1e-11:
                        break
                    p = softmax(log_mass - V @ beta)
                    centered = V - p @ V
                    H = total * ((centered.T * p) @ centered) + 2 * self.ridge * eye
                    jitter = 0.0
                    while True:
                        try:
                            delta = -np.linalg.solve(H + jitter * eye, grad)
                            break
                        except np.linalg.LinAlgError:
                            jitter = 1e-12 if jitter == 0.0 else jitter * 10.0
                    slope = float(grad @ delta)
                    if slope >= 0.0:
                        delta = -grad
                        slope = float(grad @ delta)
                    step = 1.0
                    while True:
                        cand_val, _ = profile(beta + step * delta)
                        if cand_val <= value + 1e-4 * step * slope + 1e-12 * (1.0 + abs(value)):
                            break
                        step *= 0.5
                        if step < 1e-14:
                            break
                    beta = beta + step * delta
                    if step < 1e-14:
                        if np.max(np.abs(profile(beta)[1])) <= 1e-8:
                            break
                        raise ArithmeticError("Signed2SlopeGamma Newton line search stalled")
                else:
                    if np.max(np.abs(profile(beta)[1])) > 1e-8:
                        raise ArithmeticError("Signed2SlopeGamma Newton did not converge")
        self.beta = beta
        self.alpha = _intercept(y, a, U @ beta)
        return self

    def predict(self, X: ArrayLike, S2: ArrayLike, r: ArrayLike, X_test: ArrayLike) -> Float:
        self.fit(X, S2, r)
        return self.alpha + self._design(X_test) @ self.beta


class Signed2SlopeGamma(Signed1SlopeGamma):
    """Profile separate, freely signed slopes for main and pair scores."""

    def _design(self, X: ArrayLike) -> Float:
        return np.column_stack(self.archive.scores(X))


@dataclass
class Signed1SlopeGammaReg(Signed1SlopeGamma):
    """Preregistered standard-normal prior on the common slope."""

    ridge: float = 0.5


@dataclass
class Signed2SlopeGammaReg(Signed2SlopeGamma):
    """Independent standard-normal priors on main and pair slopes."""

    ridge: float = 0.5


def DecodedLogRidge(phi_train: ArrayLike, S2: ArrayLike, r: ArrayLike, phi_test: ArrayLike,
                    prior_var: float = 1.0) -> Float:
    """Posterior mean for the decoded Gaussian log-variance factor with known noise."""
    if not 0 < prior_var < np.inf:
        raise ValueError("prior_var must be positive and finite")
    z, noise = corrected_log_variance(S2, r)
    x = np.asarray(phi_train, float)
    if x.ndim != 1 or x.shape != z.shape:
        raise ValueError("one factor value required per site")
    # Precision weighting also handles unequal replication counts.
    weighted = x / noise
    beta = (weighted @ z) / (weighted @ x + 1 / prior_var)
    return beta * np.asarray(phi_test, float)


def predict_gamma_kernel(K_train: ArrayLike, S2: ArrayLike, r: ArrayLike, K_cross: ArrayLike,
                         *, skew_correct: bool = False) -> Float:
    """Fixed zero-mean Gamma kernel, including singular basis and spectral priors."""
    y, a = contrast_data(S2, r)
    K, cross = np.asarray(K_train, float), np.asarray(K_cross, float)
    if (y.ndim != 1 or K.shape != (len(y), len(y)) or cross.ndim != 2
            or cross.shape[1] != len(y)):
        raise ValueError("kernel dimensions do not match the target contrasts")
    fit = _solve_sites(y, a, np.zeros(len(y)), K)
    if skew_correct:
        return fit.predict_skew(0.0, cross, 1.0)[0]
    return cross @ fit.alpha


def predict_gamma_basis(Phi_train: ArrayLike, S2: ArrayLike, r: ArrayLike, Phi_test: ArrayLike,
                        *, skew_correct: bool = False) -> Float:
    """Standard normal coefficients on pre-scaled features and a N(0, 4) intercept."""
    train, test = np.asarray(Phi_train, float), np.asarray(Phi_test, float)
    return predict_gamma_kernel(4 + train @ train.T, S2, r, 4 + test @ train.T,
                                skew_correct=skew_correct)


@dataclass
class _FrozenBasis(ABC):
    archive: SourceArchive
    skew_correct: bool = True

    @abstractmethod
    def _design(self, x: Float) -> Float: ...

    def predict(self, X: ArrayLike, S2: ArrayLike, r: ArrayLike, X_test: ArrayLike,
                *, skew_correct: bool | None = None) -> Float:
        train, test = (self._design(np.asarray(z, float)) for z in (X, X_test))
        skew = self.skew_correct if skew_correct is None else skew_correct
        return predict_gamma_basis(train, S2, r, test, skew_correct=skew)


class Bayesian2SlopeGamma(_FrozenBasis):
    """Independent standard-normal slopes on frozen scores, with zero residual."""

    def _design(self, x: Float) -> Float:
        return np.column_stack(self.archive.scores(x))


class ScreenedPerPairGammaRidge(_FrozenBasis):
    """Equal prior variance per retained main or pair feature."""

    def _design(self, x: Float) -> Float:
        basis = np.column_stack((self.archive.main.features(x), self.archive.pair.features(x)))
        return basis / np.sqrt(max(1, basis.shape[1]))


class DiagRE_Gamma(_FrozenBasis):
    """Independent effects with variance equal to each source second moment."""

    def _design(self, x: Float) -> Float:
        return np.column_stack([
            block.features(x) * np.sqrt(np.diag(block.V) + block.coef**2)
            for block in (self.archive.main, self.archive.pair)
        ])


class _LatticeControl:
    masks: tuple[Mask, ...] | None = None
    prior: tuple[float, ...] | None = None
    gaussian = False

    def __init__(self, archive: SourceArchive | None = None, *, skew_correct: bool = False,
                 structure_mode: str = "legacy_norm", merge_duplicates: bool = False):
        self.archive = archive
        self.skew_correct = skew_correct
        self.structure_mode = structure_mode
        self.merge_duplicates = merge_duplicates

    def _model(self) -> BlockwiseGammaTransfer:
        return BlockwiseGammaTransfer(self.archive, masks=self.masks, prior=self.prior,
                                      structure_mode=self.structure_mode,
                                      merge_duplicates=self.merge_duplicates)

    def predict_eb(self, X: ArrayLike, S2: ArrayLike, r: ArrayLike,
                   X_test: ArrayLike, *, skew_correct: bool | None = None) -> EvidenceResult:
        skew = self.skew_correct if skew_correct is None else skew_correct
        return self._model().predict_eb(X, S2, r, X_test, gaussian=self.gaussian, skew_correct=skew)

    def predict(self, X: ArrayLike, S2: ArrayLike, r: ArrayLike, X_test: ArrayLike,
                *, skew_correct: bool | None = None) -> Float:
        return self.predict_eb(X, S2, r, X_test, skew_correct=skew_correct).mean


class TargetOnlyOAK(_LatticeControl):
    masks = (COLD,)


class UnconditionalPool(_LatticeControl):
    masks = (SIGNED,)


class GlobalWarmCold(_LatticeControl):
    """Two experts with equal prior mass and separate EB and protected rules."""

    masks = (COLD, SIGNED)

    def predict_protected_sequential(
        self, X: ArrayLike, S2: ArrayLike, r: ArrayLike, X_test: ArrayLike, L: float,
        *, a_max: float | None = None, skew_correct: bool | None = None
    ) -> SequentialResult:
        skew = self.skew_correct if skew_correct is None else skew_correct
        return self._model().predict_protected_sequential(X, S2, r, X_test, L,
                                                         a_max=a_max, skew_correct=skew)


class GlobalCalibrated(GlobalWarmCold):
    """Split global warm mass equally between fixed and calibrated directions."""

    masks = (COLD, SIGNED, CALIBRATED)
    prior = (0.5, 0.25, 0.25)


class GlobalCalibrated2(GlobalWarmCold):
    masks = (COLD, CALIBRATED)
    prior = (0.5, 0.5)


class LogVarGaussian_OAK(_LatticeControl):
    """All nine masks with the exact corrected-log moments."""

    gaussian = True


class BlockOracle(_LatticeControl):
    def __init__(self, archive: SourceArchive, mask: Mask, *, skew_correct: bool = False,
                 structure_mode: str = "legacy_norm", merge_duplicates: bool = False):
        super().__init__(archive, skew_correct=skew_correct, structure_mode=structure_mode,
                         merge_duplicates=merge_duplicates)
        self.masks = (mask,)


def _laplace_gradient(K: Float, y: ArrayLike, r: ArrayLike) -> tuple[float, Float]:
    """Log evidence and its symmetric derivative with respect to K.

    The dependence of W on the mode contributes the last outer product.
    For Sigma = posterior covariance, dg = (I - Sigma W) dK alpha.
    """
    fit = fit_gamma_laplace(y, r, np.zeros(len(K)), K)
    w = gamma_curvature(fit.mode, y, r)
    S, alpha = fit.cov, fit.alpha
    R = np.diag(w) - w[:, None] * S * w
    v = S.diagonal() * w
    G = np.outer(alpha, alpha) - R + np.outer(v - w * (S @ v), alpha)
    return fit.log_Z, (G + G.T) / 4


@dataclass
class _GammaGP(ABC):
    """Target-only empirical Bayes with common N(0, 4) intercept."""

    archive: SourceArchive | None = None
    skew_correct: bool = False

    @abstractmethod
    def _initial(self, d: int) -> Float: ...

    @abstractmethod
    def _objective(self, theta: Float, x: Float, y: ArrayLike, r: ArrayLike
                   ) -> tuple[float, Float]: ...

    @abstractmethod
    def _kernel(self, x: Float, z: Float) -> Float: ...

    def predict(self, X: ArrayLike, S2: ArrayLike, r: ArrayLike, X_test: ArrayLike,
                *, skew_correct: bool | None = None) -> Float:
        x, test = np.asarray(X, float), np.asarray(X_test, float)
        init = self._initial(x.shape[1])
        result = minimize(self._objective, init, args=(x, S2, r), jac=True,
                          method="L-BFGS-B", options={"maxls": 40, "gtol": 1e-7})
        if not result.success:
            raise ArithmeticError(result.message)
        self.theta = result.x
        fit = fit_gamma_laplace(S2, r, np.zeros(len(x)), 4 + self._kernel(x, x))
        cross = 4 + self._kernel(test, x)
        skew = self.skew_correct if skew_correct is None else skew_correct
        return fit.predict_skew(0.0, cross, 5.0)[0] if skew else cross @ fit.alpha


class SKIMFA_Gamma(_GammaGP):
    """Rank-one SKIM-FA on Walsh features with regularized horseshoe ARD.

    Independent half-Cauchy local scales lambda = exp(theta) for each block
    give log-prior -log(cosh(theta)) in theta. With global scale d^(-1/2)
    and unit slab, local variance is lambda² / (d + lambda²). Normalize each
    block to integrated variance 1/2. Only O(d) local parameters are fitted.
    """

    def _initial(self, d: int) -> Float:
        if d < 2:
            raise ValueError("Interactions require at least two coordinates")
        return np.zeros(2 * d)

    @staticmethod
    def _weights(theta: Float) -> tuple[Float, Float, float]:
        m, b = np.split(expit(2 * theta - np.log(len(theta) // 2)), 2)
        return m, b, 0.5 / pair_integral(b)

    def _kernel(self, x: Float, z: Float) -> Float:
        m, b, scale = self._weights(self.theta)
        return np.add(*oak_blocks(x, z, 0.5 * m / m.sum(), b, scale))

    def _objective(self, theta: Float, x: Float, y: ArrayLike, r: ArrayLike
                   ) -> tuple[float, Float]:
        m, b, scale = self._weights(theta)
        main, pair = oak_blocks(x, x, 0.5 * m / m.sum(), b, scale)
        evidence, G = _laplace_gradient(4 + main + pair, y, r)
        # Contract dK/dtheta with G in O(d n²) using q_j = x_j x_j'.
        dm = (x * (G @ x)).sum(axis=0)
        dm = (0.5 / m.sum()) * (dm - 2 * np.sum(G * main))
        weighted = (x * b) @ x.T
        db = (x * ((G * weighted) @ x)).sum(axis=0) - b * (x**2 * (G @ x**2)).sum(axis=0)
        db = scale * (db - 2 * np.sum(G * pair) * (b.sum() - b))
        grad = 2 * np.r_[dm * m * (1 - m), db * b * (1 - b)]
        penalty = np.logaddexp(theta, -theta).sum()
        return penalty - evidence, np.tanh(theta) - grad


class DSP_Het_Gamma(_GammaGP):
    """RBF ARD on the unit cube with dimension-scaled lognormal lengths.

    Hvarfner et al. (2024), https://proceedings.mlr.press/v235/hvarfner24a.html
    MAP in length (optimized in log length) includes the lognormal Jacobian.
    """

    isotropic = False

    def _initial(self, d: int) -> Float:
        return np.full(1 if self.isotropic else d, np.sqrt(2) + np.log(d) / 2 - 3)

    def _kernel(self, x: Float, z: Float) -> Float:
        scale = 0.5 * np.exp(-self.theta)
        return np.exp(-0.5 * cdist(x * scale, z * scale, metric="sqeuclidean"))

    def _objective(self, theta: Float, x: Float, y: ArrayLike, r: ArrayLike
                   ) -> tuple[float, Float]:
        z = x * (0.5 * np.exp(-theta))
        K = np.exp(-0.5 * cdist(z, z, metric="sqeuclidean"))
        evidence, G = _laplace_gradient(4 + K, y, r)
        A = K * G
        grad = 2 * np.sum(z * (A.sum(axis=1)[:, None] * z - A @ z), axis=0)
        if self.isotropic:
            grad = np.array([grad.sum()])
        shift = theta - self._initial(x.shape[1])
        return (shift @ shift) / 6 - evidence, shift / 3 - grad


class Isotropic_Gamma(DSP_Het_Gamma):
    """Radial control with a single shared lengthscale."""

    isotropic = True
