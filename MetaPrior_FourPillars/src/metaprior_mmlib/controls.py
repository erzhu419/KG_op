"""Losses, fitted controls and call-matched selection for one project.

All observations and offsets here are in units of the project's D. Rows of
training data are randomized sites, columns are independent replications.
A draw callback takes lexicographic menu indices and a number of paired rounds.
"""
from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

PENALTIES = (0.01, 0.1, 1.0, 10.0)
HORIZONS = (1, 4, 16, 64, np.inf)


def cvar(y):
    """Empirical 95% expected shortfall and lower minimizing quantile, last axis."""
    x = np.asarray(y, float)
    if x.ndim == 0 or x.shape[-1] == 0 or not np.isfinite(x).all():
        raise ValueError("expected finite, nonempty loss samples")
    n = x.shape[-1]
    # ceil(19 n / 20) - 1, including when the minimum is an interval.
    k = n - n // 20 - 1
    part = np.partition(x, k, axis=-1)
    z = part[..., k]
    value = z + (20 / n) * (part[..., k + 1:] - z[..., None]).sum(axis=-1)
    if x.ndim == 1:
        return float(value), float(z)
    return value, z


def paired_difference(A, B, P, R):
    """Panel-swapped upper contrast and ordinary paired contrast for P minus R."""
    if P == R:
        return 0.0, 0.0
    A, B = np.asarray(A), np.asarray(B)
    ca, za = cvar(A[P])
    cb, zb = cvar(B[P])
    rival = (cvar(A[R])[0] + cvar(B[R])[0]) / 2
    ab = za + 20 * np.maximum(B[P] - za, 0).mean()
    ba = zb + 20 * np.maximum(A[P] - zb, 0).mean()
    return float((ab + ba) / 2 - rival), float((ca + cb) / 2 - rival)


def oracle_moment(selection_panel):
    """Fit moments and a pooled tail multiplier on independent selection data."""
    y = np.asarray(selection_panel)
    mu, sd = y.mean(axis=1), y.std(axis=1)
    keep = sd > 0
    if not np.any(keep):
        return mu
    q = cvar(((y[keep] - mu[keep, None]) / sd[keep, None]).ravel())[0]
    return mu + q * sd


def features(instance, pool):
    """Pool-standardized Helmert contrasts, path length and renewable work."""
    from .categorical_transfer import HELMERT

    m = pool.modes
    selector = np.arange(m.shape[1]), m
    d = instance.dur[selector]
    work = [(d * r[selector]).sum(axis=1) / cap
            for r, cap in zip((instance.r1, instance.r2), instance.ren_cap)]
    x = np.column_stack((HELMERT[m].reshape(len(m), -1), pool.cp, *work))
    x = x[:, np.ptp(x, axis=0) > 0]
    return np.ascontiguousarray((x - x.mean(axis=0)) / x.std(axis=0))


def balanced_order(main, n):
    """Greedy log det(I + X'X), ties by pool index, using rank-one updates."""
    x = np.asarray(main, float)
    if not 0 <= n <= len(x):
        raise ValueError("requested more distinct sites than the pool contains")
    leverage = np.einsum("ij,ij->i", x, x)
    inverse = np.eye(x.shape[1])
    order = np.empty(n, dtype=int)
    for k in range(n):
        j = order[k] = leverage.argmax()
        v = inverse @ x[j]
        v /= np.sqrt(1 + x[j] @ v)
        inverse -= np.outer(v, v)
        leverage -= (x @ v) ** 2
        leverage[j] = -np.inf
    return order


def _solve(a, b):
    return cho_solve(cho_factor(a, check_finite=False), b, check_finite=False)


def ridge_predict(X, y, offset, train, test, penalty):
    """Minimize mean squared residual loss + penalty * ||slopes||²."""
    x = X[train]
    ym = y.mean(axis=1) if y.ndim == 2 else y
    r = ym - offset[train]
    xbar, intercept = x.mean(axis=0), r.mean()
    x, r = x - xbar, r - intercept
    n, d = x.shape
    if n < d:
        beta = x.T @ _solve(x @ x.T + n * penalty * np.eye(n), r)
    else:
        beta = _solve(x.T @ x + n * penalty * np.eye(d), x.T @ r)
    return offset[test] + intercept + (X[test] - xbar) @ beta


def _oof(predict, X, y, offset, train, penalty):
    if len(train) < 4:
        raise ValueError("cyclic four-fold calibration requires at least four sites")
    result = np.empty(len(train))
    labels = np.arange(len(train)) % 4
    for fold in range(4):
        val = labels == fold
        result[val] = predict(X, y[~val], offset, train[~val], train[val], penalty)
    return result


def mean_predictions(X, y, offset, train, test, penalty):
    return (_oof(ridge_predict, X, y, offset, train, penalty),
            ridge_predict(X, y, offset, train, test, penalty))


def calibrate(y, mean_oof, mean_final, g_oof, g_final):
    """Calibrate each variance method on all out-of-fold standardized paths."""
    z = (y - mean_oof[:, None]) * np.exp(-0.5 * g_oof[:, None])
    q = cvar(z.ravel())[0]
    return mean_final + q * np.exp(0.5 * g_final)


def _positive_step(a, da, b, db):
    """Largest step up to one keeping both proposed vectors nonnegative."""
    return 1.0 / max(1.0, -(da / a).min(), -(db / b).min())


def _pinball_fit(x, y, penalty):
    """Primal-dual predictor-corrector for mean pinball loss + λ||β||².

    The two nonnegative residual parts have dual slacks .95-u and .05+u.
    The intercept is free, hence sum(u)=0. The Newton equations eliminate
    the path variables and use one design row per site, even for many paths.
    """
    if x.shape[0] < x.shape[1]:
        # An orthogonal row-space projection preserves the ridge penalty.
        q, r = np.linalg.qr(x.T, mode="reduced")
        fit = _pinball_fit(r.T, y, penalty)
        return np.r_[fit[0], q @ fit[1:]]
    x = np.column_stack((np.ones(len(x)), x))
    n = y.size
    ridge = 2 * n * penalty
    beta = np.zeros(x.shape[1])
    slopes = np.arange(1, len(beta))
    beta[0] = np.quantile(y, .95)
    residual = y - beta[0]
    pad = max(1e-4, y.std() * .1)
    pos = np.maximum(residual, 0) + pad
    neg = np.maximum(-residual, 0) + pad
    hi, lo = np.full_like(y, .95), np.full_like(y, .05)

    for _ in range(80):
        # Both starting points are feasible. Preserve feasibility while
        # driving complementary products (and thus the duality gap) to zero.
        mu = (np.sum(pos * hi) + np.sum(neg * lo)) / (2 * n)
        if mu < 1e-10:
            return beta
        rp, rn = pos / hi, neg / lo
        w = 1 / (rp + rn)
        normal = x.T @ (w.sum(axis=1)[:, None] * x)
        normal[slopes, slopes] += ridge
        factor = cho_factor(normal, check_finite=False)

        def direction(p, m):
            rhs = x.T @ (w * (m - p)).sum(axis=1)
            db = cho_solve(factor, rhs, check_finite=False)
            du = w * (m - p - (x @ db)[:, None])
            return db, du, p + rp * du, m - rn * du

        _, du, dp, dn = direction(-pos, -neg)
        ap = _positive_step(pos, dp, neg, dn)
        ad = _positive_step(hi, -du, lo, du)
        affine = (np.sum((pos + ap * dp) * (hi - ad * du)) +
                  np.sum((neg + ap * dn) * (lo + ad * du))) / (2 * n)
        target = mu * (affine / mu)**3
        db, du, dp, dn = direction((target + du * dp) / hi - pos,
                                   (target - du * dn) / lo - neg)
        # A common step maintains X'u = 2 n λ β on penalized slopes.
        step = .995 * min(_positive_step(pos, dp, neg, dn),
                          _positive_step(hi, -du, lo, du))
        beta += step * db
        pos += step * dp
        neg += step * dn
        hi -= step * du
        lo += step * du
    raise RuntimeError("pinball regression did not close the primal-dual gap")


def quantile_predict(X, y, offset, train, test, penalty):
    """Upper .95 quantile with a free intercept and nominal offset."""
    y = np.asarray(y, float).reshape(len(train), -1)
    beta = _pinball_fit(X[train], y - offset[train, None], penalty)
    return offset[test] + beta[0] + X[test] @ beta[1:]


def _es_response(y, z):
    return z[:, None] + 20 * np.maximum(y - z[:, None], 0)


def tail_scores(X, y, offset, train, test, quantile_penalty, es_penalty):
    z = _oof(quantile_predict, X, y, offset, train, quantile_penalty)
    return (quantile_predict(X, y, offset, train, test, quantile_penalty),
            ridge_predict(X, _es_response(y, z), offset, train, test, es_penalty))


def validation_losses(X, y, offset, train):
    """Four-fold path losses for dev tuning, with nested ES cross-fitting.

    DirectESRegression minimizes squared error against the Rockafellar-Uryasev
    pseudo-response z_hat(x) + 20 (T - z_hat(x))_+ at cross-fitted quantiles.
    Its conditional mean is H(x, z_hat), which can exceed population CVaR
    under quantile misspecification. This surrogate then differs from squared
    error against population CVaR.

    ES losses are indexed by [quantile penalty, ES penalty]. This allows one
    global quantile penalty to be locked before choosing the ES penalty. A
    pair of held-out folds shares an inner fit, so the outer validation data
    cannot influence any of the training pseudo-responses.
    """
    n = len(train)
    if n < 4:
        raise ValueError("validation requires at least four sites")
    labels = np.arange(n) % 4
    folds = [labels == k for k in range(4)]
    mean, quantile, es = [], [], []
    for penalty in PENALTIES:
        mu = _oof(ridge_predict, X, y, offset, train, penalty)
        mean.append(float(np.mean((y - mu[:, None])**2)))

        z = _oof(quantile_predict, X, y, offset, train, penalty)
        residual = y - z[:, None]
        quantile.append(float(np.mean(np.maximum(.95 * residual, -.05 * residual))))
        held_es = _es_response(y, z)
        inner_z = np.empty((4, n))
        for j, fold in enumerate(folds):
            for i in range(j):
                hold = fold | folds[i]
                pred = quantile_predict(X, y[~hold], offset, train[~hold], train[hold], penalty)
                inner_z[i, fold] = pred[fold[hold]]
                inner_z[j, folds[i]] = pred[folds[i][hold]]

        errors = np.zeros(len(PENALTIES))
        for j, fold in enumerate(folds):
            pseudo = _es_response(y[~fold], inner_z[j, ~fold])
            for i, lam in enumerate(PENALTIES):
                pred = ridge_predict(X, pseudo, offset, train[~fold], train[fold], lam)
                errors[i] += np.sum((held_es[fold] - pred[:, None])**2)
        es.append((errors / y.size).tolist())
    return dict(mean=mean, quantile=quantile, es=es)


def lock_penalties(losses):
    """Minimize class-average validation loss, preferring larger penalties on ties."""
    if not losses:
        raise ValueError("need at least one dev class")

    def best(values):
        if values.shape != (len(PENALTIES),) or not np.isfinite(values).all():
            raise ValueError("invalid penalty losses")
        return len(values) - 1 - int(np.argmin(values[::-1]))

    avg = {key: np.mean([row[key] for row in losses], axis=0)
           for key in ("mean", "quantile", "es")}
    q = best(avg["quantile"])
    e = avg["es"][q] if avg["es"].ndim == 2 else avg["es"]
    return dict(mean=PENALTIES[best(avg["mean"])], quantile=PENALTIES[q],
                es=PENALTIES[best(e)])


def _top_eight(scores):
    # Sort the finalists by mode tuple again for fresh-stage tie breaking.
    return np.sort(np.argsort(scores, kind="stable")[:8])


def rank_finalists(scores, draw):
    """Fresh finalist sample only. Input scores are in lexicographic mode order."""
    finalists = _top_eight(scores)
    scores, _ = cvar(draw(finalists, 64))
    return int(finalists[np.argmin(scores)])


def direct_saa(draw):
    return adaptive_race(draw, 4096, uniform=True)


def amortized_budget(B_s, H):
    """Allow only target spend when the archive is sunk or the menu is delayed."""
    if H < 1:
        raise ValueError("reuse horizon must be at least one")
    return 4096 - 12 * B_s + int(12 * B_s // H)


def adaptive_race(draw, budget=4096, *, uniform=False, nominal=0):
    """Return (menu index, paid calls, fallback) with complete paired rounds."""
    actions = np.arange(64)
    if budget < 64:
        return int(nominal), 0, True
    if uniform or budget < 4 * len(actions):
        rounds = budget // len(actions)
        scores, _ = cvar(draw(actions, rounds))
        return int(np.argmin(scores)), len(actions) * rounds, False
    rounds = budget // (2 * len(actions))
    finalists = _top_eight(cvar(draw(actions, rounds))[0])
    spent = len(actions) * rounds
    fresh = (budget - spent) // len(finalists)
    scores, _ = cvar(draw(finalists, fresh))
    return int(finalists[np.argmin(scores)]), spent + fresh * len(finalists), False


def timed_race(draw, seconds, nominal, *, start=None, timing=None):
    """Run two timed stages, charging all draws and using only timely results.

    Choose batch sizes from measured throughput in the current stage. The first
    batch is a single complete round. Later batches use at most half the
    estimated remaining capacity, reserving time for ranking as well. Report
    the last valid ranking time separately from exit time. A late batch is
    charged but cannot overwrite the last complete decision.
    """
    # The caller starts the clock before constructing the scenario generator.
    if start is None:
        start = perf_counter()
    calls = 0

    def stage(actions, deadline, keep, stamp):
        nonlocal calls
        panels = []
        completed = 0
        rounds = 1
        selected = None
        before = perf_counter()
        while before < deadline:
            panel = draw(actions, rounds)
            calls += rounds * len(actions)
            panels.append(panel)
            rank_start = perf_counter()
            if rank_start >= deadline:
                break
            scores, _ = cvar(np.concatenate(panels, axis=1))
            order = np.argsort(scores, kind="stable")[:keep]
            choice = np.sort(actions[order])
            now = perf_counter()
            remaining = deadline - now
            if remaining <= 0:
                break
            selected = choice
            completed += rounds
            if timing is not None:
                timing[stamp] = now - start
            # Ranking revisits all prior rounds, even for a one-round batch.
            rank_time = now - rank_start
            unit = (rank_start - before) / rounds + rank_time / completed
            available = remaining - 1.2 * rank_time
            if available < 1.1 * unit:
                break
            rounds = min(512, max(1, int(.5 * available / max(unit, 1e-9))))
            before = perf_counter()
        return selected

    if timing is not None:
        timing.update(finalists_seconds=None, result_seconds=None)
    finalists = stage(np.arange(64), start + seconds / 2, 8, "finalists_seconds")
    if finalists is not None:
        choice = stage(finalists, start + seconds, 1, "result_seconds")
        if choice is not None:
            return int(choice[0]), calls, False
    return int(nominal), calls, True
