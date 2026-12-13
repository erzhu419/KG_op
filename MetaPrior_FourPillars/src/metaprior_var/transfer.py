"""Nine joint target priors with distinct evidence and prequential outer rules."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax

from .archive import Float, SourceArchive, fit_source_archive
from .kernels import oak_blocks
from .likelihood import corrected_log_variance, fit_gamma_laplace, gamma_kl, gamma_nll

Mask = tuple[str, str]
STATES = ("cold", "structure", "signed")
MASKS = tuple(product(STATES, repeat=2))
PRIOR = np.array([0.5] + [1 / 16] * 8)
PRIOR.setflags(write=False)


@dataclass(frozen=True)
class EvidenceResult:
    mean: Float
    weights: Float
    log_Z: Float
    q: Float  # rows M and I, columns cold, structure, signed


def gamma_mgf(h: ArrayLike, m: ArrayLike, g: ArrayLike, a: ArrayLike,
              eta: float) -> tuple[Float, Float]:
    """Exact conditional MGF F and its second derivative with respect to h."""
    h, m, g, a = map(np.asarray, (h, m, g, a))
    z = np.exp(g - h)
    c = 1 - eta * np.exp(g - m)
    den = c + eta * z
    F = np.exp(a * (eta * (m - h) - np.log(den)))
    curvature = F * a * eta * (a * eta * ((1 - eta) * z - c)**2 - c * z) / den**2
    return F, curvature


@dataclass(frozen=True)
class SequentialResult:
    mean: Float  # online-to-batch average at fresh sites
    forecasts: Float  # site by expert, clipped, strictly prequential
    mixture: Float
    weights: Float
    prior: Float
    eta: float
    L: float

    def diagnostics(self, g: ArrayLike, r: ArrayLike) -> dict:
        """Score after forecasting. The oracle inequality is in expectation."""
        truth = np.asarray(g, float)
        if truth.shape != self.mixture.shape or not np.all(abs(truth) <= self.L / 2):
            raise ValueError("truth lies outside the predeclared interval or shape")
        reps = np.broadcast_to(np.asarray(r, float), truth.shape)
        loss = gamma_kl(self.mixture, truth, reps).sum()
        expert = gamma_kl(self.forecasts, truth[:, None], reps[:, None]).sum(axis=0)
        bounds = expert - np.log(self.prior) / self.eta
        F, curvature = gamma_mgf(self.forecasts, self.mixture[:, None], truth[:, None],
                                 (reps[:, None] - 1) / 2, self.eta)
        return dict(kl=float(loss), expert_kl=expert.tolist(), bounds=bounds.tolist(),
                    gap=float(loss - min(bounds)), eta=self.eta,
                    max_mgf=float((self.weights * F).sum(axis=1).max(initial=0)),
                    max_curvature=float(curvature.max(initial=0)))


def _prior(prior: ArrayLike, count: int) -> Float:
    p = np.asarray(prior, float)
    if (p.shape != (count,) or not np.all(p > 0)
            or abs(p.sum() - 1) > 1e-12):
        raise ValueError("positive, normalized mask probabilities required")
    return p.copy()


def protected_aggregate(forecasts: ArrayLike, S2: ArrayLike, r: ArrayLike,
                        prior: ArrayLike, L: float, *,
                        fresh: Float | None = None, a_max: float | None = None
                        ) -> SequentialResult:
    """Aggregate predictable expert paths. Batch sizes are fixed before sampling."""
    if not np.isfinite(L) or L <= 0:
        raise ValueError("provide a finite positive width")
    h = np.clip(np.asarray(forecasts, float), -L / 2, L / 2)
    n, count = h.shape
    p = _prior(prior, count)
    y = np.asarray(S2, float)
    reps = np.broadcast_to(np.asarray(r, float), (n,))
    if y.shape != (n,) or not np.all(np.isfinite(h)):
        raise ValueError("invalid forecast or response shape")
    largest = float(((reps - 1) / 2).max(initial=0))
    ceiling = largest if a_max is None else a_max
    if not np.isfinite(ceiling) or ceiling < largest:
        raise ValueError("declared shape ceiling too small")
    eta = float(0.5 * np.exp(-L) / max(1, ceiling))
    if not eta > 0:
        raise ValueError("unrepresentable learning rate")
    losses = gamma_nll(h, y[:, None], reps[:, None])
    prefix = np.zeros_like(h)
    prefix[1:] = np.cumsum(losses[:-1], axis=0)
    weights = softmax(np.log(p) - eta * prefix, axis=1)
    if n:
        weights[0] = p
    mixture = (weights * h).sum(axis=1)
    if fresh is None:
        mean = np.array([])
    else:
        clipped = np.clip(fresh, -L / 2, L / 2)
        mean = (np.einsum("nb,nbx->x", weights, clipped) / n if n
                else p @ clipped[0])
    return SequentialResult(mean, h, mixture, weights, p, eta, L)


class BlockwiseGammaTransfer:
    """Joint main/pair masks over the frozen archive's sign-cube coordinates."""

    def __init__(self, archive: SourceArchive | None, masks: Sequence[Mask] | None = None,
                 prior: ArrayLike | None = None, eps_cold: float = 0.05,
                 sigma_alpha: float = 2.0):
        self.archive = archive
        self.masks = MASKS if masks is None else tuple(masks)
        size = len(self.masks)
        if (not size or len(set(self.masks)) != size
                or any(b not in MASKS for b in self.masks)):
            raise ValueError("specify distinct joint masks")
        if archive is None and self.masks != (MASKS[0],):
            raise ValueError("an archive is required for transfer")
        if not 0 < eps_cold <= 1 or not sigma_alpha > 0:
            raise ValueError("invalid floor or intercept prior")
        default = PRIOR if self.masks == MASKS else np.full(size, 1 / size)
        self.prior = _prior(default if prior is None else prior, size)
        self.eps = eps_cold
        self.intercept_var = sigma_alpha**2

    def _priors(self, X: Float, test: Float) -> list[tuple[Float, Float]]:
        """Build only train and cross sections, never a full test Gram matrix."""
        Z = np.vstack((X, test))
        n, d = X.shape
        if (d < 2 or (self.archive is not None and self.archive.d != d)
                or not np.all(abs(Z) == 1)):
            raise ValueError("expected sign cube sites with matching dimension")
        cold = oak_blocks(Z, X, np.full(d, 0.5 / d), np.full(d, 1 / np.sqrt(d * (d - 1))))
        zeros = np.zeros(len(Z))
        blocks = [{"cold": (zeros, K)} for K in cold]
        if self.archive is not None and self.masks != (MASKS[0],):
            for states, K, src in zip(blocks, cold, (self.archive.main, self.archive.pair)):
                if len(src.indices) == 0:
                    states["structure"] = states["signed"] = states["cold"]
                    continue
                features = src.features(Z)
                mean = features @ src.coef
                V = (features @ src.V) @ features[:n].T
                second = V + np.outer(mean, mean[:n])
                structure = (0.5 * second / src.trace if src.trace else K)
                states["structure"] = zeros, (1 - self.eps) * structure + self.eps * K
                states["signed"] = mean, V + self.eps * K
        result = []
        for main, pair in self.masks:
            m1, K1 = blocks[0][main]
            m2, K2 = blocks[1][pair]
            result.append((m1 + m2, K1 + K2 + self.intercept_var))
        return result

    def predict_eb(self, X: ArrayLike, S2: ArrayLike, r: ArrayLike, X_test: ArrayLike,
                   gaussian: bool = False) -> EvidenceResult:
        """Laplace evidence or exact Gaussian evidence, up to common data constants."""
        X, y, test = map(lambda t: np.asarray(t, float), (X, S2, X_test))
        n = len(X)
        if y.shape != (n,):
            raise ValueError("one variance required per site")
        if n and gaussian:
            z, noise = corrected_log_variance(y, r)
        # With no identifiable source basis every mask has exactly the cold fit.
        empty = self.archive is None or not (len(self.archive.main.indices)
                                             or len(self.archive.pair.indices))
        priors = self._priors(X, test)
        if empty:
            priors = priors[:1]
        evidence = np.zeros(len(self.masks))
        means = np.empty((len(priors), len(test)))
        for j, (mu, K) in enumerate(priors):
            if not n:
                means[j] = mu
                continue
            if gaussian:
                factor = cho_factor(K[:n] + np.diag(noise))
                delta = z - mu[:n]
                alpha = cho_solve(factor, delta)
                evidence[j] = -0.5 * delta @ alpha - np.log(factor[0].diagonal()).sum()
            else:
                fit = fit_gamma_laplace(y, r, mu[:n], K[:n])
                alpha, evidence[j] = fit.alpha, fit.log_Z
            means[j] = mu[n:] + K[n:] @ alpha
        if empty:
            evidence.fill(evidence[0])
        w = softmax(np.log(self.prior) + evidence) if n and not empty else self.prior.copy()
        q = np.zeros((2, 3))
        for weight, mask in zip(w, self.masks):
            for j, state in enumerate(mask):
                q[j, STATES.index(state)] += weight
        return EvidenceResult(means[0] if empty else w @ means, w, evidence, q)

    def predict_protected_sequential(self, X: ArrayLike, S2: ArrayLike, r: ArrayLike,
                                     X_test: ArrayLike, L: float, *,
                                     a_max: float | None = None) -> SequentialResult:
        X, y, test = map(lambda t: np.asarray(t, float), (X, S2, X_test))
        n, count = len(X), len(self.masks)
        reps = np.broadcast_to(np.asarray(r), (n,))
        h = np.empty((n, count))
        fresh = np.empty((max(1, n), count, len(test)))
        for b, (mu, K) in enumerate(self._priors(X, test)):
            fresh[0, b] = mu[n:]
            if n:
                h[0, b] = mu[0]
            for i in range(1, n):
                fit = fit_gamma_laplace(y[:i], reps[:i], mu[:i], K[:i, :i])
                h[i, b] = mu[i] + K[i, :i] @ fit.alpha
                fresh[i, b] = mu[n:] + K[n:, :i] @ fit.alpha
        return protected_aggregate(h, y, reps, self.prior, L, fresh=fresh, a_max=a_max)
