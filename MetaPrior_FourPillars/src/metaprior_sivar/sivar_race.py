"""Static support, four paired calibration rows and fresh protected RU races."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter, perf_counter_ns
from typing import NamedTuple

import numpy as np
from scipy.optimize import nnls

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
        tick = perf_counter_ns()
        self.start = tick / 1e9
        self.deadline_ns = None if timeout is None else tick + int(timeout * 1e9)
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
        if self.deadline_ns is not None and perf_counter_ns() >= self.deadline_ns:
            raise TimeoutError("online deadline")

    def buy(self, indices, rows, role):
        stage = dict(role=role, calls=0, eval_seconds=0., retry_count=0)
        try:
            self.check_time()
            ids = list(indices)
            if (not ids or any(not isinstance(i, (int, np.integer)) or isinstance(i, bool)
                               or not 0 <= i < self.context.menu_size for i in ids)
                    or not isinstance(rows, (int, np.integer)) or isinstance(rows, bool)
                    or rows <= 0):
                raise ValueError("invalid policy indices or row count")
            ids, rows = list(map(int, ids)), int(rows)
            charge = len(ids)*rows
            stage.update(indices=ids, rows=rows, requested_calls=charge)
            if self.spent + charge > self.budget:
                raise RuntimeError("invalid call allocation")
            if any(s["role"] == role for s in self.log["stages"]):
                raise RuntimeError("reused scenario role")
            keys = Stream(*self.prefix, role).keys(rows)
            options = {} if self.deadline_ns is None else {"deadline_ns": self.deadline_ns}
            start = perf_counter()
            try:
                batch = self.evaluator.eval_batch(self.context, ids, keys, **options)
            except Exception as exc:
                completed = getattr(exc, "completed_calls", 0)
                if not isinstance(completed, (int, np.integer)) or not 0 <= completed <= charge:
                    raise RuntimeError("invalid partial path count") from exc
                stage.update(calls=int(completed), retry_count=int(getattr(exc, "retry_count", 0)))
                raise
            finally:
                stage["eval_seconds"] = perf_counter() - start
                self.eval_seconds += stage["eval_seconds"]
            if batch.calls_charged != charge or batch.scalar_losses.shape != (len(ids), rows):
                raise RuntimeError("track misreported policy-scenario calls")
            stage.update(calls=charge, retry_count=int(batch.aux_metrics.get("retry_count", 0)))
            self.check_time()
            if not np.isfinite(batch.scalar_losses).all():
                raise FloatingPointError("invalid path losses")
            stage["status"] = "completed"
            return batch
        except Exception as exc:
            stage.update(status="failed", error=f"{type(exc).__name__} {exc}")
            raise
        finally:
            self.spent += stage["calls"]
            self.log["stages"].append(stage)

    def race(self, candidates, challenger_rows, duel_rows, *, finalist=None):
        finalist = self.inc if finalist is None else int(finalist)
        ids = list(map(int, candidates))
        if finalist in ids or len(set(ids)) != len(ids) or len(ids) != (2 if challenger_rows else 1):
            raise ValueError("invalid challenger set")
        if challenger_rows:
            scores = batch_risk(self.buy(ids, challenger_rows, "challenger"))
            self.log["challenger_risk"] = scores.tolist()
            self.challenger = ids[int(np.argmin(scores))]
        else:
            self.challenger = ids[0]
        pair = [finalist, self.challenger]
        if self.challenger == self.inc:
            pair.reverse()  # The incumbent still wins ties if admitted on merit.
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
            # Record the same instant used for the final deadline decision.
            finished = perf_counter_ns()
            if ledger.deadline_ns is not None and finished >= ledger.deadline_ns:
                raise TimeoutError("online deadline")
        except Exception as exc:
            # A simulator may report partial completion on a native/runtime
            # failure. Custody errors and broken accounting contracts stay fatal.
            if isinstance(exc, PermissionError) or not (
                    isinstance(exc, (ValueError, FloatingPointError, TimeoutError, np.linalg.LinAlgError))
                    or hasattr(exc, "completed_calls")):
                raise
            chosen = ledger.inc
            fallback = f"{type(exc).__name__} {exc}"
            finished = perf_counter_ns()
        elapsed = finished / 1e9 - ledger.start
        nominee = int(ledger.challenger) if ledger.challenger is not None else None
        return RaceResult(int(chosen), int(ledger.spent), int(budget-ledger.spent), nominee,
                          elapsed, elapsed-ledger.eval_seconds, fallback, ledger.log)


def greedy_design(design, n, initial, *, check_time=None):
    """D-optimal sites without replacement. Ties follow the original row order."""
    x = np.ascontiguousarray(design, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or not 0 < n <= len(x):
        raise ValueError("invalid calibration matrix")
    chosen = np.empty(n, dtype=np.intp)
    inv = 1000. * np.eye(x.shape[1])
    wide = x.shape[1] > 16
    if wide:
        scores = 1000. * np.einsum("ij,ij->i", x, x)
    else:
        projected = np.empty_like(x)
        scores = np.empty(len(x))
    for i in range(n):
        if check_time is not None:
            check_time()
        # log(1 + leverage) is increasing. Compute all leverages in one pass.
        if not wide:
            np.matmul(x, inv, out=projected)
            np.einsum("ij,ij->i", x, projected, out=scores)
        scores[chosen[:i]] = -np.inf
        k = int(initial[i] if i < len(initial) else np.argmax(scores))
        if not 0 <= k < len(x) or not np.isfinite(scores[k]):
            raise ValueError("invalid starting site")
        chosen[i] = k
        if i+1 < n:
            # Sherman–Morrison with u = x[k]. No candidate-level solves.
            row = inv @ x[k] if wide else projected[k]
            denom = 1 + x[k] @ row
            inv -= np.outer(row, row)/denom
            if wide:
                # On full dictionaries update diag(X inv X.T) directly to
                # avoid a tall matrix multiply for every elimination step.
                cross = x @ row
                scores -= cross*cross/denom
    return chosen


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


def signed_ridge_predict(x, sites, response, signs, penalty=.1):
    """Same centered ridge objective with each slope restricted to its source sign."""
    signs = np.asarray(signs, float)
    if signs.shape != (x.shape[1],) or not np.isin(signs, (-1, 0, 1)).all():
        raise ValueError("invalid frozen signs")
    center, offset = x[sites].mean(0), response.mean()
    # Parameterize beta_j = sign_j * a_j for a_j >= 0. Zero signs freeze
    # the corresponding slope at zero. The last p rows implement ridge.
    p = len(signs)
    design = np.vstack(((x[sites]-center)*signs, np.sqrt(len(sites)*penalty)*np.eye(p)))
    beta = signs * nnls(design, np.r_[response-offset, np.zeros(p)])[0]
    return offset + (x-center) @ beta, beta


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
    full_variance = False
    one_shot = False
    single_duel = False

    def __init__(self, support=(), *, q=2., all_patients=False, frozen_sign=None,
                 no_protection=False):
        self.support = tuple(support)
        self.q, self.all_patients = q, all_patients
        self.frozen_sign = None if frozen_sign is None else tuple(frozen_sign)
        self.no_protection = no_protection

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
        all_variance = self.full_features or self.full_variance
        support = tuple(range(c.features.shape[1])) if all_variance else self.support[:k]
        if any(not isinstance(j, (int, np.integer)) or isinstance(j, bool)
               or j < 0 or j >= c.features.shape[1] for j in support
               ) or len(set(support)) != len(support):
            raise ValueError("invalid active support")
        ledger.log["support"] = list(map(int, support))
        proxy = standardized(c.proxy_scores)
        v = standardized(c.features[:, support])
        design = np.column_stack((np.ones(c.menu_size), proxy, v))
        sites = greedy_design(design, n, [inc], check_time=ledger.check_time)
        batch = ledger.buy(sites, rows, "calibration")
        mean, variance = site_moments(batch, self.all_patients)
        slope_limit = (n+1)//2 - 1
        if self.full_features:
            mu_design = np.column_stack((proxy, v))
        else:
            anchors = standardized(c.features[:, c.mean_anchor_cols])
            mu_design = np.column_stack((proxy, anchors))[:, :slope_limit]
        if not all_variance:
            v = v[:, :slope_limit]
        ledger.log.update(mean_slopes=mu_design.shape[1], variance_slopes=v.shape[1])
        mu = ridge_predict(mu_design, sites, mean)
        if self.frozen_sign is None:
            var = ridge_predict(v, sites, variance)
        else:
            signs = self.frozen_sign[:v.shape[1]]
            var, slopes = signed_ridge_predict(v, sites, variance, signs)
            ledger.log.update(frozen_sign=list(map(int, signs)), variance_beta=slopes.tolist())
        score = mu + self.q*np.sqrt(np.maximum(var, 0))
        others = ordered_others(score, inc)
        ledger.log["screen_gap"] = float(score[inc]-score[others[0]])
        if self.one_shot:
            return inc if score[inc] <= score[others[0]] else others[0]
        if self.single_duel:
            challenger, duel = 0, 96
        if self.no_protection:
            # The best fitted policy gets the bye, even if the incumbent
            # ranks below all available slots. All three rounds keep their CRNs.
            order = np.argsort(score, kind="stable")
            return ledger.race(order[1:3 if challenger else 2], challenger, duel,
                               finalist=order[0])
        return ledger.race(others[:2 if challenger else 1], challenger, duel)


SIVAR_Race = SIVARRace
