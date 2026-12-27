"""Static support, four paired calibration rows and fresh protected RU races."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import NamedTuple

import numpy as np

from .decoder import standardized
from .metrics import batch_risk
from .streams import Stream


class Allocation(NamedTuple):
    sites: int
    support: int
    challenger_rows: int
    duel_rows: int


ALLOCATIONS = {64: Allocation(4, 1, 0, 24), 128: Allocation(8, 2, 0, 48),
               256: Allocation(16, 4, 32, 64)}


@dataclass(frozen=True)
class RaceResult:
    policy_idx: int
    calls_charged: int
    unused_calls: int
    challenger_idx: int | None
    wall_seconds: float
    overhead_seconds: float
    fallback: str | None
    log: dict


class Ledger:
    """The only route to a paid observation during online selection."""
    def __init__(self, context, evaluator, budget, replay_id, study_id, track, timeout):
        self.start = perf_counter()
        self.context, self.evaluator = context, evaluator
        self.budget, self.timeout = budget, timeout
        self.prefix = study_id, track, context.origin_id, replay_id
        self.inc = context.incumbent_idx
        self.challenger = None
        self.last_duel = None
        self.spent = 0
        self.eval_seconds = 0.
        self.log = {"stages": []}

    def check_time(self):
        if self.timeout is not None and perf_counter() - self.start >= self.timeout:
            raise TimeoutError("online deadline")

    def buy(self, indices, rows, role):
        self.check_time()
        ids = list(map(int, indices))
        charge = len(ids)*rows
        if charge <= 0 or self.spent + charge > self.budget:
            raise RuntimeError("invalid call allocation")
        if any(stage["role"] == role for stage in self.log["stages"]):
            raise RuntimeError("reused scenario role")
        keys = Stream(*self.prefix, role).keys(rows)
        start = perf_counter()
        batch = self.evaluator.eval_batch(self.context, ids, keys)
        self.eval_seconds += perf_counter()-start
        if batch.calls_charged != charge or batch.scalar_losses.shape != (len(ids), rows):
            raise RuntimeError("track misreported policy-scenario calls")
        self.spent += charge
        self.log["stages"].append(dict(role=role, indices=ids, rows=rows, calls=charge))
        self.check_time()
        if not np.isfinite(batch.scalar_losses).all():
            raise FloatingPointError("invalid path losses")
        return batch

    def race(self, candidates, challenger_rows, duel_rows):
        ids = list(map(int, candidates))
        if self.inc in ids or len(set(ids)) != len(ids) or len(ids) != (2 if challenger_rows else 1):
            raise ValueError("invalid challenger set")
        if challenger_rows:
            scores = batch_risk(self.buy(ids, challenger_rows, "challenger"))
            self.log["challenger_risk"] = scores.tolist()
            self.challenger = ids[int(np.argmin(scores))]
        else:
            self.challenger = ids[0]
        pair = [self.inc, self.challenger]
        self.last_duel = self.buy(pair, duel_rows, "duel")
        risks = batch_risk(self.last_duel)
        self.log["duel_risk"] = risks.tolist()
        return pair[int(np.argmin(risks))]


class Strategy:
    def run(self, context, evaluator, budget, *, replay_id=0, study_id="p4v2",
            track="ems", timeout=None):
        ledger = Ledger(context, evaluator, budget, replay_id, study_id, track, timeout)
        fallback = None
        try:
            ledger.check_time()
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                chosen = self.select(ledger)
            ledger.check_time()
        except (ValueError, FloatingPointError, TimeoutError, np.linalg.LinAlgError) as exc:
            chosen = ledger.inc
            fallback = f"{type(exc).__name__} {exc}"
        elapsed = perf_counter()-ledger.start
        nominee = int(ledger.challenger) if ledger.challenger is not None else None
        return RaceResult(int(chosen), int(ledger.spent), int(budget-ledger.spent), nominee,
                          elapsed, elapsed-ledger.eval_seconds, fallback, ledger.log)


def greedy_design(design, n, initial):
    """Matrix determinant lemma, then Sherman–Morrison updates of X M^-1."""
    x = np.asarray(design, float)
    if not np.isfinite(x).all() or not 0 < n <= len(x):
        raise ValueError("invalid calibration matrix")
    chosen = []
    projected = x * 1000.
    scores = np.einsum("ij,ij->i", x, projected)
    for i in range(n):
        k = int(initial[i] if i < len(initial) else np.argmax(scores))
        if k in chosen or not 0 <= k < len(x):
            raise ValueError("invalid starting site")
        chosen.append(k)
        denom = 1 + scores[k]
        row = projected[k].copy()
        cross = np.einsum("ij,j->i", x, row)
        projected -= np.outer(cross/denom, row)
        scores -= cross**2/denom
        scores[k] = -np.inf
    return np.array(chosen)


def ridge_predict(x, sites, response, penalty=.1):
    """Average squared error, unpenalized intercept, standardized slopes."""
    a = x[sites]
    center, offset = a.mean(0), np.mean(response, axis=0)
    a = a - center
    b = response - offset
    lam = len(a)*penalty
    if a.shape[1] > len(a):
        gram = a @ a.T + lam*np.eye(len(a))
        if np.linalg.cond(gram) > 1e6:
            raise ValueError("ill-conditioned ridge system")
        beta = a.T @ np.linalg.solve(gram, b)
    else:
        gram = a.T @ a + lam*np.eye(a.shape[1])
        if not a.shape[1]:
            return np.broadcast_to(offset, (len(x),) + np.shape(offset))
        if np.linalg.cond(gram) > 1e6:
            raise ValueError("ill-conditioned ridge system")
        beta = np.linalg.solve(gram, a.T @ b)
    return offset + (x-center) @ beta


def ordered_others(scores, inc):
    if not np.all(np.isfinite(scores)):
        raise ValueError("invalid fitted risk")
    order = np.argsort(scores, kind="stable")
    return order[order != inc]


def site_moments(batch, all_patients=False):
    if not all_patients or batch.weighted_ru_data is None:
        y = batch.scalar_losses
        return y.mean(1), y.var(1, ddof=1)
    # Unbiased total variance via within-trace variance + between-trace variance.
    means, variances = [], []
    for traces in batch.weighted_ru_data:
        m = [np.mean(y) for y, _ in traces]
        means.append(np.mean(m))
        variances.append(np.var(m, ddof=1) + np.mean([np.var(y) for y, _ in traces]))
    return np.array(means), np.array(variances)


class SIVARRace(Strategy):
    full_features = False
    one_shot = False
    single_duel = False

    def __init__(self, support=(), *, q=2., all_patients=False):
        self.support = tuple(support)
        self.q, self.all_patients = q, all_patients

    def select(self, ledger):
        c, inc = ledger.context, ledger.inc
        if self.full_features and ledger.budget >= 64:
            n = min(128, c.menu_size, ledger.budget//16)
            rows = ledger.budget//(4*n)
            pairs = (ledger.budget-n*rows)//2
            challenger = pairs//3 if ledger.budget >= 256 else 0
            duel = pairs-challenger
        else:
            if ledger.budget not in ALLOCATIONS or (
                    (self.one_shot or self.single_duel) and ledger.budget != 256):
                raise ValueError("unregistered budget")
            n, k, challenger, duel = ALLOCATIONS[ledger.budget]
            rows = 16 if self.one_shot else 4
        support = tuple(range(c.features.shape[1])) if self.full_features else self.support[:k]
        if any(not isinstance(j, (int, np.integer)) or isinstance(j, bool)
               or j < 0 or j >= c.features.shape[1] for j in support
               ) or len(set(support)) != len(support):
            raise ValueError("invalid active support")
        ledger.log["support"] = list(map(int, support))
        proxy = standardized(c.proxy_scores)
        v = standardized(c.features[:, support])
        design = np.column_stack((np.ones(c.menu_size), proxy, v))
        sites = greedy_design(design, n, [inc])
        batch = ledger.buy(sites, rows, "calibration")
        mean, variance = site_moments(batch, self.all_patients)
        slope_limit = (n+1)//2 - 1
        if self.full_features:
            mu_design = np.column_stack((proxy, v))
        else:
            anchors = standardized(c.features[:, c.mean_anchor_cols])
            mu_design = np.column_stack((proxy, anchors))[:, :slope_limit]
            v = v[:, :slope_limit]
        mu = ridge_predict(mu_design, sites, mean)
        var = ridge_predict(v, sites, variance)
        score = mu + self.q*np.sqrt(np.maximum(var, 0))
        others = ordered_others(score, inc)
        ledger.log["screen_gap"] = float(score[inc]-score[others[0]])
        if self.one_shot:
            return inc if score[inc] <= score[others[0]] else others[0]
        if self.single_duel:
            challenger, duel = 0, 96
        return ledger.race(others[:2 if challenger else 1], challenger, duel)


SIVAR_Race = SIVARRace
