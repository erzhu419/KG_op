"""Costed raw observations and the five fixed direct rules.

The scalar policies are the reference implementation. The shard implementation
updates independent rows in lockstep, including the adaptive and greedy choices.
"""
import math

import numpy as np
from scipy.special import logsumexp

from .protocol import B, D, DIM, K, MENU_CONTROLS, characters

TIE = 1e-14
SIGN_TIE = 1e-15


class BudgetExceededError(RuntimeError):
    """A policy attempted call C + 1."""


def regret(choice, special, sign):
    """One gap for a high-variance recommendation, zero for a low one."""
    return np.not_equal(np.equal(choice, special), np.equal(sign, 1)).astype(np.int8)


class CostedTargetOracle:
    """The fixed policies use public parameters and paid responses only.

    With vector truth a query costs one call on *each* independent deployment.
    Batched policies use response vectors and keep each row's history separate.
    Group streams are indexed by local visit, cube observations by step.
    Isolation is a tested property of these policies. Python closures retain
    simulator state and provide no sandbox against arbitrary policy code.
    """
    __slots__ = ("L", "b", "C", "group_order", "query_group", "query_cube",
                 "K", "d", "menu_matrix", "_used")

    @property
    def calls_used(self):
        return self._used()

    def __init__(self, L, C, group_order, true_group, true_sign, normal, *,
                 b=B, menu_matrix=None):
        self.L, self.C, self.b = L, C, b
        order = np.array(group_order, copy=True)
        order.flags.writeable = False
        self.group_order = order
        batch = order.ndim == 2
        shape = order.shape[:-1]
        if (order.shape[-1] != L or order.ndim not in (1, 2)
                or not np.all(np.sort(order) == np.arange(L))
                or np.shape(true_group) != shape or np.shape(true_sign) != shape
                or not np.all(np.isin(true_sign, [-1, 1]))
                or not np.all((np.asarray(true_group) >= 0) & (np.asarray(true_group) < L))):
            raise ValueError("invalid deployment")
        rows = np.arange(len(order)) if batch else None
        used = 0
        self._used = lambda: used
        scales = np.array([math.exp(-b / 2), math.exp(b / 2)])
        if menu_matrix is None:
            visits = np.zeros(order.shape, dtype=np.int64)

            def query_group(m):
                nonlocal used
                if used >= C:
                    raise BudgetExceededError(C)
                m = np.asarray(m)
                if (m.shape != shape or m.dtype.kind not in "iu"
                        or np.any((m < 0) | (m >= L))):
                    raise ValueError("invalid group")
                key = (rows, m) if batch else int(m)
                t = visits[key]
                visits[key] += 1
                used += 1
                z = normal(m, t) if batch else normal(f"menu_group_{int(m)}", int(t))
                return scales[regret(m, true_group, true_sign)] * z

            self.query_group = query_group
        else:
            if L != D or np.shape(menu_matrix) != (*shape, K, DIM):
                raise ValueError("cube requires a singleton menu")
            self.K, self.d = K, DIM
            self.menu_matrix = np.asarray(menu_matrix).view()
            self.menu_matrix.flags.writeable = False

            def query_cube(x):
                nonlocal used
                if used >= C:
                    raise BudgetExceededError(C)
                x = np.asarray(x)
                if x.shape != (*shape, DIM) or not np.all((x == 1) | (x == -1)):
                    raise ValueError("invalid cube probe")
                key = (rows, true_group) if batch else true_group
                high = true_sign * characters(x)[key] > 0
                z = normal("cube_obs", used)
                used += 1
                return scales[np.asarray(high, dtype=np.int8)] * z

            self.query_cube = query_cube


def likelihoods(y, b=B):
    half_square = 0.5 * y * y
    return b / 2 - half_square * math.exp(b), -b / 2 - half_square * math.exp(-b)


class MenuHistory:
    """Sufficient statistics for one deployment or a batch in lockstep."""

    def __init__(self, shape, b=B):
        self.b = b
        self.sinh_b = math.sinh(b)
        self.counts = np.zeros(shape, dtype=int)
        self.sum_y2 = np.zeros(shape)
        self.total_n = 0
        self.total_y2 = np.zeros(shape[:-1])
        self.rows = np.arange(shape[0]) if len(shape) == 2 else None

    def update(self, m, y):
        key = m if self.rows is None else (self.rows, m)
        y2 = np.square(y)
        self.counts[key] += 1
        self.sum_y2[key] += y2
        self.total_n += 1
        self.total_y2 += y2

    def log_post(self):
        # Relative to all-high, each low observation contributes b - y² sinh(b).
        # Evaluate the same expression for identical histories, regardless of
        # when the groups were visited. The negative row uses the complement.
        delta = self.counts * self.b - self.sum_y2 * self.sinh_b
        baseline = self.total_n * self.b - self.total_y2 * self.sinh_b
        return np.stack((delta, baseline[..., None] - delta), axis=-2)

    def probabilities(self):
        return low_probabilities(posterior(self.log_post()))


def update_cube(log_post, chi, y, b=B):
    low, high = likelihoods(np.asarray(y)[..., None], b)
    log_post[..., 0, :] += np.where(chi == 1, high, low)
    log_post[..., 1, :] += np.where(chi == 1, low, high)


def posterior(log_post):
    # Center before the final subtraction even for a long raw history.
    axes = (-2, -1)
    centered = log_post - log_post.max(axis=axes, keepdims=True)
    return np.exp(centered - logsumexp(centered, axis=axes, keepdims=True))


def low_probabilities(post):
    minus = post[..., 1, :]
    return minus.sum(axis=-1, keepdims=True) + (post[..., 0, :] - minus)


def _best(q, order):
    return next(int(m) for m in order if q.max() - q[m] <= TIE)


def _adaptive(q, counts, order):
    distance = np.abs(q - 0.5)
    tied = order[distance[order] - distance.min() <= TIE]
    return int(tied[counts[tied].argmin()])


def _finalists(q, order):
    remaining = q.copy()
    result = []
    for _ in range(min(8, len(q))):
        winner = _best(remaining, order)
        result.append(winner)
        remaining[winner] = -np.inf
    return result


def _menu_reference(oracle, rule):
    L, C, order = oracle.L, oracle.C, oracle.group_order
    history = MenuHistory((L,), oracle.b)
    for t in range(C):
        if rule == "adaptive_likelihood":
            m = _adaptive(history.probabilities(), history.counts, order)
        elif rule == "two_stage_race" and t >= C // 2:
            if t == C // 2:
                finalists = _finalists(history.probabilities(), order)
            m = finalists[(t - C // 2) % len(finalists)]
        else:
            m = order[t % L]
        history.update(m, oracle.query_group(m))
    return _best(history.probabilities(), order)


def balanced_likelihood(oracle):
    return _menu_reference(oracle, "balanced_likelihood")


def adaptive_likelihood(oracle):
    return _menu_reference(oracle, "adaptive_likelihood")


def two_stage_race(oracle):
    return _menu_reference(oracle, "two_stage_race")


def greedy_signs(d, order, bits):
    """Stable order by magnitude, then independent bits indexed by pair."""
    magnitude = np.abs(d)
    magnitude[magnitude <= SIGN_TIE] = 0
    chi = np.empty(len(d), dtype=np.int8)
    running = 0.0
    for j in sorted(order, key=lambda j: -magnitude[j]):
        diff = abs(running + d[j]) - abs(running - d[j])
        chi[j] = 1 if diff < -SIGN_TIE else -1 if diff > SIGN_TIE else bits[j]
        running += d[j] * chi[j]
    return chi


def realize(chi):
    x = np.ones((*chi.shape[:-1], DIM), dtype=np.int8)
    x[..., 1::2] = chi
    if not np.array_equal(characters(x), chi):
        raise ValueError("unrealizable characters")
    return x


def cube_iid_map(oracle, probes):
    log_post = np.zeros((2, D))
    for t in range(oracle.C):
        x = probes(t)
        update_cube(log_post, characters(x), oracle.query_cube(x), oracle.b)
    return _best(low_probabilities(posterior(log_post)), oracle.group_order)


def cube_greedy_sign_balance(oracle, tiebits):
    log_post = np.zeros((2, D))
    for t in range(oracle.C):
        p = posterior(log_post)
        chi = greedy_signs(p[0] - p[1], oracle.group_order, tiebits(t))
        update_cube(log_post, chi, oracle.query_cube(realize(chi)), oracle.b)
    return _best(low_probabilities(posterior(log_post)), oracle.group_order)


def _batch_best(q, order, rows):
    ranked = q[rows[:, None], order]
    first = (ranked.max(axis=1, keepdims=True) - ranked <= TIE).argmax(axis=1)
    return order[rows, first]


def _batch_menu(oracle, rule):
    C, L, order = oracle.C, oracle.L, oracle.group_order
    history = MenuHistory(order.shape, oracle.b)
    rows = history.rows
    for t in range(C):
        if rule == "adaptive_likelihood":
            distances = np.abs(history.probabilities() - 0.5)
            tied = distances - distances.min(axis=1, keepdims=True) <= TIE
            priority = np.where(tied, history.counts, C + 1)
            first = priority[rows[:, None], order].argmin(axis=1)
            m = order[rows, first]
        elif rule == "two_stage_race" and t >= C // 2:
            if t == C // 2:
                q = history.probabilities()
                finalists = []
                for _ in range(min(8, L)):
                    winner = _batch_best(q, order, rows)
                    finalists.append(winner)
                    q[rows, winner] = -np.inf
            m = finalists[(t - C // 2) % len(finalists)]
        else:
            m = order[:, t % L]
        history.update(m, oracle.query_group(m))
    return _batch_best(history.probabilities(), order, rows)


def _batch_greedy(d, order, bits, rows):
    magnitude = np.abs(d)
    magnitude[magnitude <= SIGN_TIE] = 0
    ranks = np.argsort(-magnitude[rows[:, None], order], axis=1, kind="stable")
    indices = order[rows[:, None], ranks]
    running = np.zeros(len(rows))
    chi = np.empty(d.shape, dtype=np.int8)
    for j in indices.T:
        v = d[rows, j]
        diff = np.abs(running + v) - np.abs(running - v)
        sign = np.where(diff < -SIGN_TIE, 1, np.where(diff > SIGN_TIE, -1, bits[rows, j]))
        chi[rows, j] = sign
        running += v * sign
    return chi


def run_batched(oracle, rule, bits=None):
    """Only the permitted probes or tie coins enter the policy alongside its oracle."""
    if rule in MENU_CONTROLS:
        return _batch_menu(oracle, rule)
    order = oracle.group_order
    rows = np.arange(len(order))
    log_post = np.zeros((len(rows), 2, D))
    for t in range(oracle.C):
        if rule == "cube_iid_map":
            x = bits(t)
        elif rule == "cube_greedy_sign_balance":
            p = posterior(log_post)
            x = realize(_batch_greedy(p[:, 0] - p[:, 1], order, bits(t), rows))
        else:
            raise ValueError(rule)
        update_cube(log_post, characters(x), oracle.query_cube(x), oracle.b)
    return _batch_best(low_probabilities(posterior(log_post)), order, rows)
