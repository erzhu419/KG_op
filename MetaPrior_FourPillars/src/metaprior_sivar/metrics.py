"""Empirical upper-tail risk and inference on paired whole-replay means."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isclose
from typing import NamedTuple
import numpy as np
from scipy.stats import t

from .types import EvalBatchResult


def flatten_traces(traces):
    """Each nonempty size-biased trace has mass one, independent of dispatch."""
    ys, ws = [], []
    for times, weights in traces:
        times, weights = np.asarray(times, float), np.asarray(weights, float)
        if (times.ndim != 1 or times.shape != weights.shape or
                (len(times) and not np.allclose(weights, 1 / len(times), rtol=1e-12, atol=0))):
            raise ValueError("expected one 1/N weight per patient")
        if len(times):
            ys.append(times)
            ws.append(weights)
    if not ys:
        raise ValueError("empty patient law")
    return np.concatenate(ys), np.concatenate(ws)


def sample(batch: EvalBatchResult, i, rows=None):
    if batch.weighted_ru_data is None:
        y = batch.scalar_losses[i]
        return (y if rows is None else y[rows]), None
    traces = batch.weighted_ru_data[i]
    return flatten_traces(traces if rows is None else (traces[j] for j in rows))


def _law(values, weights, tau):
    y = np.asarray(values, dtype=float)
    if not 0 < tau <= 1 or y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError("invalid RU law")
    if weights is None:
        return y, None
    w = np.asarray(weights, dtype=float)
    if (y.shape != w.shape or not np.isfinite(w).all() or
            np.any(w < 0) or not w.max() > 0):
        raise ValueError("invalid RU law")
    # A common factor cancels exactly. Work in integer units in this case.
    return y, None if np.all(w == w[0]) else w


def _exact_mass(weights):
    """Recover 1/N patient masses before comparing a near-boundary prefix."""
    values, counts = np.unique(weights, return_counts=True)
    total = Fraction()
    for value, count in zip(values.tolist(), counts.tolist()):
        if value == 0:
            continue
        n = round(1/value) if 1e-16 <= value <= 1 else 0
        total += (Fraction(count, n) if n and 1/n == value else count*Fraction(str(value)))
    return total


def _weighted_threshold(y, w, tau):
    """First descending atom whose inclusive mass strictly exceeds tau.

    Bisect using pairwise sums over disjoint blocks and compensate the carried
    prefix. If the comparison is ambiguous, resolve it with exact trace counts.
    """
    order = np.argsort(y)[::-1]
    ordered = w[order]
    if tau == 1:
        return y[order[np.flatnonzero(ordered)[-1]]]
    boundary = float(tau * np.sum(ordered, dtype=np.longdouble))
    exact_boundary = None
    lo, hi = 0, len(ordered)
    prefix = []
    while lo < hi:
        mid = (lo + hi)//2
        part = float(np.sum(ordered[lo:mid+1], dtype=np.longdouble))
        mass = fsum((*prefix, part))
        if isclose(mass, boundary, rel_tol=1e-14):
            if exact_boundary is None:
                exact_boundary = Fraction(str(tau)) * _exact_mass(ordered)
            exceeded = _exact_mass(ordered[:mid+1]) > exact_boundary
        else:
            exceeded = mass > boundary
        if exceeded:
            hi = mid
        else:
            prefix.append(part)
            lo = mid+1
    return y[order[lo]]


def _objective(y, z, w, tau):
    excess = np.maximum(y - z, 0)
    if w is None:
        return float(z + excess.sum() / (tau * len(y)))
    mass = np.sum(w, dtype=np.longdouble)
    return float(z + np.sum(w * excess, dtype=np.longdouble) / (tau * mass))


def ru_objective(values, z, weights=None, tau=.05):
    y, w = _law(values, weights, tau)
    return _objective(y, z, w, tau)


def ru_minimum(values, weights=None, tau=.05):
    """Return (minimum, lower minimizing threshold), including fractional atoms."""
    y, w = _law(values, weights, tau)
    if w is None:
        tail = len(y)//20 if tau == .05 else int(Fraction(str(tau)) * len(y))
        k = max(0, len(y) - 1 - tail)
        z = np.partition(y, k)[k]
    else:
        z = _weighted_threshold(y, w, tau)
    return _objective(y, z, w, tau), float(z)


def cvar(values, weights=None, tau=.05):
    return ru_minimum(values, weights, tau)[0]


def weighted_ru_cvar(traces, tau=.05):
    return cvar(*flatten_traces(traces), tau=tau)


def batch_risk(batch):
    return np.array([cvar(*sample(batch, i)) for i in range(len(batch.scalar_losses))])


@dataclass(frozen=True)
class PanelRisk:
    within: float
    crossed: float
    disagreement: float


def panel_risk(a, b, *, weights_a=None, weights_b=None, tau=.05):
    ca, za = ru_minimum(a, weights_a, tau)
    cb, zb = ru_minimum(b, weights_b, tau)
    crossed = (ru_objective(a, zb, weights_a, tau) + ru_objective(b, za, weights_b, tau)) / 2
    return PanelRisk((ca + cb)/2, max(crossed, (ca + cb)/2), abs(ca - cb))


class Gains(NamedTuple):
    g_minus: float
    g_ord: float


def paired_gains(primary: PanelRisk, comparator: PanelRisk, *, identical=False):
    """The crossed contrast is conservative in expectation under fresh panels."""
    if identical:
        return Gains(0., 0.)
    return Gains(comparator.within - primary.crossed, comparator.within - primary.within)


def dual_panel_gains(primary_a, primary_b, comparator_a, comparator_b, *,
                     identical=False, weighted=False, tau=.05):
    if identical:
        return Gains(0., 0.)

    def summarize(a, b):
        if weighted:
            (a, wa), (b, wb) = flatten_traces(a), flatten_traces(b)
            return panel_risk(a, b, weights_a=wa, weights_b=wb, tau=tau)
        return panel_risk(a, b, tau=tau)
    return paired_gains(summarize(primary_a, primary_b), summarize(comparator_a, comparator_b))


def _replays(x):
    x = np.asarray(x, dtype=float)
    if x.ndim not in (1, 2) or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("expected finite paired replay means")
    return x


def student_limits(x, alpha=.025, *, deterministic=False):
    """One-sided limits. A sample constant alone cannot establish determinism."""
    x = _replays(x)
    mean = x.mean(axis=0)
    half = t.ppf(1-alpha, len(x)-1) * x.std(axis=0, ddof=1) / np.sqrt(len(x))
    unresolved = (np.ptp(x, axis=0) == 0) & ~np.asarray(deterministic, bool)
    half = np.where(unresolved, np.nan, half)
    return mean - half, mean + half


def iut(x, margins, *, upper=False, deterministic=False, alpha=.025):
    sign = np.where(upper, -1, 1)
    lower, _ = student_limits(_replays(x)*sign, alpha, deterministic=deterministic)
    return bool(np.all(lower > sign*np.asarray(margins)))


def holm(p):
    p = np.asarray(p, float)
    if p.ndim != 1 or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("invalid p values")
    order = np.argsort(p, kind="stable")
    adj = np.empty_like(p)
    adj[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    return adj


def paired_bootstrap(x, *, seed=0, n_resamples=10_000):
    """Shared row indices for all columns. Returns draws for percentile limits."""
    x = _replays(x)
    gen = np.random.Generator(np.random.Philox(seed))
    return np.concatenate([x[gen.integers(len(x), size=(min(128, n_resamples-i), len(x)))].mean(1)
                           for i in range(0, n_resamples, 128)])


def joint_power(x, margins, *, upper=False, seed=0, n_resamples=10_000, draws=80,
                deterministic=False, alpha=.025):
    """Projected conjunction probability for continuous contrasts only (§6.3)."""
    sign = np.where(upper, -1, 1)
    diff = sign * (_replays(x) - np.asarray(margins))
    mu = diff.mean(axis=0)
    design = diff - mu + .5*np.maximum(mu, 0.)
    gen = np.random.Generator(np.random.Philox(seed))
    critical = t.ppf(1-alpha, draws-1)/np.sqrt(draws)
    successes = 0
    for i in range(0, n_resamples, 128):
        sample = design[gen.integers(len(x), size=(min(128, n_resamples-i), draws))]
        valid = (np.ptp(sample, axis=1) > 0) | np.asarray(deterministic, bool)
        passed = valid & (sample.mean(axis=1) > critical * sample.std(axis=1, ddof=1))
        successes += np.all(passed.reshape(len(sample), -1), axis=1).sum()
    return float(successes/n_resamples)


def rank_bound(probabilities, h):
    """Rüger–Morgenstern count bound for h marginal inversions (§2.2)."""
    p = np.sort(probabilities)[::-1]
    if h < 1 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("invalid count or probability")
    return min([1.] + [float(p[j:].sum()/(h-j)) for j in range(h)])
