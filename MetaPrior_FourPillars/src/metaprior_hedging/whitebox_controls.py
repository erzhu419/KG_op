"""Direct controls. Only the convex moment proxy is free of path charges.

Inputs are decimal returns from one embargoed 1,260-session custodian view.
The historical control is a retrospective in-window search. Its selected
action still needs independent evaluation, just like a simulated challenger.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize


def _window(history):
    rows = np.asarray(history, dtype=float)
    if rows.shape != (1260, 55) or not np.isfinite(rows).all():
        raise ValueError("Expected 1,260 complete joint observations")
    return rows


def basket_returns(rows, baskets):
    if len(baskets) != 12 or sorted(i for b in baskets for i in b) != list(range(49)):
        raise ValueError("Expected a partition of the 49 industries")
    if any(not len(b) for b in baskets):
        raise ValueError("Empty basket")
    return np.column_stack([rows[:, b].mean(axis=1) for b in baskets])


def project_targets(shares, gross=None):
    """Euclidean projection on the capped box with a gross interval or equality."""
    original = np.asarray(shares, dtype=float)
    if original.ndim not in (1, 2) or original.shape[-1] != 12 or not np.isfinite(original).all():
        raise ValueError("Expected finite vectors of 12 target shares")
    x = original.reshape(-1, 12)
    projected = x.clip(0, .10)
    total = projected.sum(axis=1)
    if gross is None:
        target = total.clip(.40, .60)
    else:
        target = np.broadcast_to(gross, total.shape)
        if not np.all((target >= .40) & (target <= .60)):
            raise ValueError("Gross target outside the mandate")
    mask = total != target
    if mask.any():
        # Along the common shift, the sum of clipped coordinates is monotone.
        z = x[mask]
        lo, hi = z.min(axis=1) - .10, z.max(axis=1)
        for _ in range(52):
            mid = (lo + hi) * .5
            over = (z - mid[:, None]).clip(0, .10).sum(axis=1) > target[mask]
            lo, hi = np.where(over, mid, lo), np.where(over, hi, mid)
        projected[mask] = (z - hi[:, None]).clip(0, .10)
    # Move a boundary rounding error a few ulps inside the legal interval.
    for boundary, direction in ((.40, 1), (.60, -1)):
        bad = direction * (projected.sum(axis=1) - boundary) < 0
        col = np.argmin(direction * projected[bad], axis=1)
        projected[bad, col] += direction * 1e-15
    return projected.reshape(original.shape)


@dataclass(frozen=True)
class TrackingProxy:
    """Normal 95% CVaR approximation in bp of initial NAV over 60 sessions."""

    covariance: np.ndarray
    market_beta: np.ndarray
    daily_mean: np.ndarray
    policy: np.ndarray

    def score(self, policies):
        p = np.atleast_2d(policies)
        w, band, reset = np.split(p[:, :36], 3, axis=1)
        exposure = np.column_stack([np.ones(len(p)), -w])
        daily_var = ((exposure @ self.covariance) * exposure).sum(axis=1).clip(min=0.)
        expected_60d_mean_loss_bp = -60 * (exposure @ self.daily_mean) * 10000.
        quadratic = _quadratic_fee(self.covariance, band, reset)
        expected_fee_bp = 10000. * (_FIXED + _LINEAR * w.sum(axis=1)
                                   + (quadratic * w**2).sum(axis=1))
        return expected_60d_mean_loss_bp + 2.0627 * np.sqrt(60 * daily_var) * 10000. + expected_fee_bp


# Smooth round trip at target weights, reserving two tickets per basket,
# plus 60 days of collateral and short financing at the contractual spread.
_FIXED = 24 * .00001 + .15 * 60 * .005 / 252
_LINEAR = .001 + 60 * .005 / 252


def _quadratic_fee(cov, band, reset):
    """Round trip plus diffusion hit rate 60*(w*sigma/band)^2 times order fee."""
    order = band * reset
    return .002 + 60 * np.diag(cov)[1:] / band**2 * (.00001 + .0005 * order + .001 * order**2)


def projected_tracking_proxy(history, baskets):
    """Minimize the same mean + tracking volatility + fee score used for ranking.

    Approximate fixed target exposure with basket returns net of RF in the
    drift and the past-window covariance for risk. Rebalance fees decrease
    with band width and increase with reset fraction. At those optima the
    share objective is linear plus a norm and a convex quadratic. The stop
    does not enter this static approximation, so use its widest setting.
    """
    rows = _window(history)
    book = rows[:, :49].mean(axis=1)
    returns = np.column_stack([book, basket_returns(rows, baskets)])
    market = rows[:, 49] + rows[:, -1]
    cov = np.cov(np.column_stack([returns, market]), rowvar=False)
    if cov[-1, -1] <= 0:
        raise ValueError("Market beta requires positive market variance")
    beta = cov[:-1, -1] / cov[-1, -1]
    cov = cov[:-1, :-1]
    mean = returns.mean(axis=0)
    mean[1:] -= rows[:, -1].mean()
    bands, resets = np.full(12, .02), np.full(12, .25)
    quadratic = _quadratic_fee(cov, bands, resets)
    linear = 60 * mean[1:] + _LINEAR

    def objective(w):
        # NAV units, dropping only terms constant in w.
        exposure = np.r_[1., -w]
        product = cov @ exposure
        sigma = np.sqrt(max(0., exposure @ product))
        scale = 2.0627 * np.sqrt(60.)
        value = (linear + quadratic * w) @ w + scale * sigma
        gradient = linear + 2 * quadratic * w
        if sigma:
            gradient -= scale * product[1:] / sigma
        return value, gradient

    result = minimize(
        objective,
        np.full(12, .5 / 12), jac=True, method="SLSQP",
        bounds=[(0, .10)] * 12,
        constraints={"type": "ineq", "fun": lambda w: [w.sum() - .40, .60 - w.sum()],
                     "jac": lambda w: np.array([np.ones(12), -np.ones(12)])},
        options={"ftol": 1e-14, "maxiter": 300},
    )
    shares = project_targets(result.x)
    residual = shares - project_targets(shares - objective(shares)[1])
    if not result.success or np.max(abs(residual)) > 1e-6:
        raise ArithmeticError(f"Tracking fit failed stationarity check: {result.message}")
    return TrackingProxy(cov, beta, mean, np.r_[shares, bands, resets, .20])


def empirical_cvar(losses, tau=.05):
    """Upper empirical RU minimum along the final axis, including fractional mass."""
    losses = np.asarray(losses, dtype=float)
    if not 0 < tau <= 1 or not losses.ndim or not losses.shape[-1] or not np.isfinite(losses).all():
        raise ValueError("Expected finite losses, a nonempty panel and 0 < tau <= 1")
    mass = tau * losses.shape[-1]
    count = int(np.ceil(mass))
    if count == 1:
        return losses.max(axis=-1)
    tail = np.partition(losses, -count, axis=-1)[..., -count:]
    return (tail[..., 1:].sum(axis=-1) + (mass - count + 1) * tail[..., 0]) / mass


def score_historical(policies, history, baskets, *, stride=60, **sim_options):
    """Charge one path per policy and past window, batched over both axes.

    Start with 21 non-overlapping windows by default. Use zero initial RF for
    the earliest window, since its predecessor lies outside the input view.
    All other windows use the preceding historical observation.
    """
    start = perf_counter()
    from .simulator import simulate_batch

    past = _window(history)
    if not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("Stride must be a positive session count")
    starts = np.arange(0, len(past) - 59, stride)
    losses = np.empty((len(policies), len(starts)))
    completed = 0
    try:
        for offset in range(0, len(starts), 64):
            first = starts[offset:offset + 64]
            paths = past[first[:, None] + np.arange(60)]
            lag = np.zeros(len(first))
            lag[first > 0] = past[first[first > 0] - 1, -1]
            result = simulate_batch(policies, paths, baskets, initial_rf=lag, **sim_options)
            completed += len(first) * len(policies)
            losses[:, offset:offset + len(first)] = result["loss_bp"]
        scores = empirical_cvar(losses)
        return {"loss_bp": losses, "cvar_bp": scores, "winner_idx": int(scores.argmin()),
                "calls_charged": completed, "wall_seconds": perf_counter() - start}
    except Exception as exc:
        exc.completed_calls = completed + getattr(exc, "completed_calls", 0)
        exc.wall_seconds = perf_counter() - start
        raise


def historical_enumeration(policies, history, baskets, *, stride=60, **sim_options):
    """Score the entire 2,048-policy menu on the embargoed historical panel."""
    if len(policies) != 2048:
        raise ValueError("Historical enumeration requires the full policy menu")
    return score_historical(policies, history, baskets, stride=stride, **sim_options)


def benchmark_enumeration(menu, history, baskets, *, stride=60, **sim_options):
    """Time all actions on identical historical windows after common menu setup."""
    result = historical_enumeration(menu.policies, history, baskets, stride=stride, **sim_options)
    k = int(np.ceil(.05 * len(menu.policies)))
    proxy_top = np.argsort(menu.proxy_scores, kind="stable")[:k]
    direct_top = np.argsort(result["cvar_bp"], kind="stable")[:k]
    return {
        "winner_idx": result["winner_idx"],
        "winner_in_sample_cvar_bp": float(result["cvar_bp"].min()),
        "top5_overlap": len(np.intersect1d(proxy_top, direct_top)) / k,
        "calls_charged": result["calls_charged"],
        "wall_seconds": result["wall_seconds"],
        "stride": stride,
    }
