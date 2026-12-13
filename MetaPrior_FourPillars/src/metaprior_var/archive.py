"""Source-only screening and regularized Gamma random effects on the sign cube."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve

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
    ranks: NDArray[np.int64]  # One-based dictionary ranks, indexed by j or by (j, k), j < k.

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


def _mad_se(v: Float) -> float:
    """Estimate the null scale of a task average across the candidate dictionary."""
    return max(1.4826 * float(np.median(abs(v - np.median(v)))), 1e-12)


@dataclass(frozen=True)
class _Screen:
    indices: NDArray[np.int64]
    activity: Float
    ranks: NDArray[np.int64]
    signed: Float


def _screen(tasks: list[tuple[Float, Float, Float]], pairs: bool, k: int,
            main: _Screen | None = None) -> _Screen:
    """Rank signed and off-diagonal energy signals on separate source-only scales."""
    d = tasks[0][0].shape[1]
    idx = np.column_stack(np.triu_indices(d, 1)) if pairs else np.arange(d)[:, None]
    energy = np.zeros(len(idx))
    signed = np.zeros_like(energy)
    used = 0
    for X, y, a in tasks:
        n = len(X)
        if n == 1:
            continue  # A free intercept saturates a one-site task.
        if main is not None:
            # Remove a first-order estimate of the common main log effects.
            y = y * np.exp(-(X[:, main.indices[:, 0]] @ main.signed))
        residual = y / np.average(y, weights=a) - 1
        if pairs:
            # Bound outlier influence on the quadratic statistic. This symmetric
            # relative residual has unit derivative at the Gamma null.
            residual = 2 * residual / (2 + residual)
            residual -= np.average(residual, weights=a)
        w = a * residual / a.mean()
        corr = ((X.T * w) @ X)[idx[:, 0], idx[:, 1]] if pairs else X.T @ w
        energy += _off_diagonal(corr, w)
        signed += corr / n
        used += 1
    signed /= max(1, used)
    energy /= max(1, used)
    score = np.maximum(abs(signed) / _mad_se(signed), np.maximum(0, energy) / _mad_se(energy))
    order = np.argsort(-score, kind="stable")
    ranks = np.zeros((d, d) if pairs else d, dtype=np.int64)
    ranks[tuple(idx[order].T)] = np.arange(1, len(order) + 1)
    # EM needs a variance in squared-effect units, independent of z calibration.
    activity = signed**2 + np.maximum(0, energy)
    selected = order[:k]
    selected = selected[activity[selected] > (8 * np.finfo(float).eps)**2]
    return _Screen(idx[selected], activity[selected], ranks, signed[selected])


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
            alpha = np.logaddexp.reduce(logits) - np.log(mass)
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
    main = _screen(tasks, False, top_main)
    pair = _screen(tasks, True, top_pair, main)
    j, k = pair.indices.T
    design = [(np.column_stack((X[:, main.indices[:, 0]], X[:, j] * X[:, k])),
               y, a) for X, y, a in tasks]
    mu, var, U, intercepts = _random_effects(design, np.r_[main.activity, pair.activity], em_rounds)

    def block(screen, section):
        # Declare a block-diagonal EB approximation after the joint fit.
        return SourceBlock(*map(_frozen, (screen.indices, mu[section], np.diag(var[section]),
                                          U[section, section], screen.activity, screen.ranks)))

    n_main = len(main.indices)
    return SourceArchive(tasks[0][0].shape[1], block(main, slice(n_main)),
                         block(pair, slice(n_main, None)), _frozen(intercepts))
