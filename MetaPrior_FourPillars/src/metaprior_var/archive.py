"""Source-only screening and regularized Gamma random effects on the sign cube."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp

Float = NDArray[np.float64]
Task = tuple[ArrayLike, ArrayLike, ArrayLike]


def _frozen(x: np.ndarray) -> np.ndarray:
    result = np.array(x, copy=True)
    result.setflags(write=False)
    return result


def _off_diagonal(corr: Float, w: Float) -> Float:
    n = len(w)
    return (corr**2 - w @ w) / (n * (n - 1))


def pair_scores(X: Float, w: Float) -> Float:
    """T(j,k) for all Walsh pairs. Only the offline screen needs d by d space."""
    n, d = X.shape
    if n < 2:
        return np.zeros(d * (d - 1) // 2)
    # On a sign cube every squared Walsh feature is identically one.
    cross = (X.T * w) @ X
    return _off_diagonal(cross[np.triu_indices(d, 1)], w)


@dataclass(frozen=True)
class SourceBlock:
    """Walsh basis, common coefficients, random-effect and estimation covariances."""

    indices: NDArray[np.int64]
    coef: Float
    C: Float
    U: Float
    activity: Float

    def features(self, X: Float) -> Float:
        if self.indices.shape[1] == 1:
            return X[:, self.indices[:, 0]]
        return X[:, self.indices[:, 0]] * X[:, self.indices[:, 1]]

    @property
    def V(self) -> Float:
        return self.C + self.U

    @property
    def trace(self) -> float:
        # Walsh terms are orthonormal under the declared product measure.
        return float(np.trace(self.V) + self.coef @ self.coef)


@dataclass(frozen=True)
class SourceArchive:
    d: int
    main: SourceBlock
    pair: SourceBlock
    intercepts: Float

    @property
    def p_src(self) -> Float:
        """Per-coordinate second moments, zero outside the selected basis."""
        p = np.zeros(self.d)
        p[self.main.indices[:, 0]] = self.main.V.diagonal() + self.main.coef**2
        return p

    @property
    def b_src(self) -> Float:
        """One two-coordinate factor per selected pair for the diagonal energies.

        The target also retains the full small U and mean outer product.
        """
        b = np.zeros((len(self.pair.indices), self.d))
        scale = np.sqrt(self.pair.V.diagonal() + self.pair.coef**2)
        b[np.arange(len(scale))[:, None], self.pair.indices] = scale[:, None]
        return b

    def scores(self, X: ArrayLike) -> tuple[Float, Float]:
        X = np.asarray(X, float)
        return (self.main.features(X) @ self.main.coef,
                self.pair.features(X) @ self.pair.coef)


def _screen(tasks: list[tuple[Float, Float, Float]], pairs: bool, k: int
            ) -> tuple[NDArray[np.int64], Float]:
    """Combine signed cross-task correlation and within-task, off-diagonal energy."""
    d = tasks[0][0].shape[1]
    idx = np.column_stack(np.triu_indices(d, 1)) if pairs else np.arange(d)[:, None]
    energy = np.zeros(len(idx))
    signed = np.zeros_like(energy)
    used = 0
    for X, y, a in tasks:
        n = len(X)
        if n == 1:
            continue  # A free intercept saturates a one-site task.
        # Negative null Gamma gradient, scaled to log-effect units.
        w = a * (y / np.average(y, weights=a) - 1) / a.mean()
        corr = ((X.T * w) @ X)[idx[:, 0], idx[:, 1]] if pairs else X.T @ w
        energy += _off_diagonal(corr, w)
        signed += corr / n
        used += 1
    score = (signed / max(1, used)) ** 2 + np.maximum(0, energy / max(1, used))
    selected = np.argsort(-score, kind="stable")[:k]
    selected = selected[score[selected] > np.finfo(float).eps**2]
    return idx[selected], score[selected]


def _random_effects(tasks: list[tuple[Float, Float, Float]], activity: Float,
                    rounds: int) -> tuple[Float, Float, Float, Float]:
    """Laplace EM with diagonal C, shared mean N(0, 0.25^2 I), profiled intercepts.

    Conditional on the common mean, task Hessians are independent. Eliminate
    the task effects by a Schur complement, also used for mean uncertainty U.
    """
    m, p = len(tasks), len(activity)
    theta, mu = np.zeros((m, p)), np.zeros(p)
    var = np.clip(activity, 0.005, 0.25)
    eye = np.eye(p)
    data = [(X, np.log(a * y, where=y > 0, out=np.full_like(y, -np.inf)),
             a @ X, a.sum()) for X, y, a in tasks]

    def profile(t: Float, u: Float, derivatives: bool):
        value = 8 * (u @ u) + 0.5 * np.sum((t - u)**2 / var)
        grad, hess, intercepts = [], [], []
        for row, (X, log_y, linear, mass) in zip(t, data):
            logits = log_y - X @ row
            alpha = logsumexp(logits) - np.log(mass)
            value += linear @ row + mass * alpha
            intercepts.append(alpha)
            if derivatives:
                w = np.exp(logits - alpha)
                v = w @ X
                grad.append(linear - v)
                hess.append((X.T * w) @ X - np.outer(v, v) / mass)
        if not derivatives:
            return value
        return value, np.array(grad), np.array(hess), np.array(intercepts)

    if p == 0:
        return mu, var, eye, profile(theta, mu, True)[3]
    for iteration in range(rounds + 1):
        D = np.diag(1 / var)
        for _ in range(60):
            value, grad, hess, intercepts = profile(theta, mu, True)
            gt = grad + (theta - mu) / var
            gu = 16 * mu - ((theta - mu) / var).sum(axis=0)
            H = np.linalg.solve(hess + D, np.broadcast_to(eye, hess.shape))
            A = H @ D
            schur = 16 * eye + m * D - D @ A.sum(axis=0)
            U = cho_solve(cho_factor(schur), eye)
            if max(abs(gt).max(), abs(gu).max()) < 1e-10:
                break
            v = np.einsum("sij,sj->si", H, gt)
            du = -U @ (gu + v.sum(axis=0) / var)
            dt = A @ du - v
            slope = np.sum(gt * dt) + gu @ du
            step = 1.0
            while profile(theta + step * dt, mu + step * du, False) > (
                    value + 1e-4 * step * slope + 1e-12 * (1 + abs(value))):
                step *= 0.5
                if step < 1e-12:
                    raise ArithmeticError("source Gamma Newton line search stalled")
            theta += step * dt
            mu += step * du
        else:
            raise ArithmeticError("source Gamma random effects did not converge")
        if iteration < rounds:
            # Var(theta_s - mu | archive), including their posterior covariance.
            uncertainty = H + (A - eye) @ U @ (A - eye).transpose(0, 2, 1)
            second = (theta - mu)**2 + uncertainty.diagonal(axis1=1, axis2=2)
            var = np.clip((second.sum(axis=0) + 0.01) / (m + 1), 1e-5, 1)
    return mu, var, U, intercepts


def fit_source_archive(archive: Iterable[Task], *, top_main: int = 6,
                       top_pair: int = 8, em_rounds: int = 4) -> SourceArchive:
    """Fit once to independent sources. Fixed top-K budgets and shrinkage, no tuning."""
    if min(top_main, top_pair, em_rounds) < 0:
        raise ValueError("screen sizes and EM rounds must be nonnegative")
    tasks = []
    for X, S2, r in archive:
        X, y = np.asarray(X, float), np.asarray(S2, float)
        a = (np.broadcast_to(np.asarray(r, float), y.shape) - 1) / 2
        if (X.ndim != 2 or X.shape[1] < 2 or y.shape != (len(X),)
                or (tasks and X.shape[1] != tasks[0][0].shape[1])
                or not np.all(abs(X) == 1) or not np.all(np.isfinite(y + a))
                or np.any(y < 0) or not np.any(y > 0) or np.any(a < 0.5)
                or np.any(2 * a != np.floor(2 * a))):
            raise ValueError("invalid sign-cube task or no finite intercept MLE")
        tasks.append((X, y, a))
    if not tasks:
        raise ValueError("at least one source task is required")
    main, sm = _screen(tasks, False, top_main)
    pair, si = _screen(tasks, True, top_pair)
    design = [(np.column_stack((X[:, main[:, 0]], X[:, pair[:, 0]] * X[:, pair[:, 1]])),
               y, a) for X, y, a in tasks]
    mu, var, U, intercepts = _random_effects(design, np.r_[sm, si], em_rounds)

    def block(indices, score, section):
        # Declare a block-diagonal EB approximation after the joint fit.
        return SourceBlock(*map(_frozen, (indices, mu[section], np.diag(var[section]),
                                          U[section, section], score)))

    return SourceArchive(tasks[0][0].shape[1], block(main, sm, slice(len(sm))),
                         block(pair, si, slice(len(sm), None)), _frozen(intercepts))
