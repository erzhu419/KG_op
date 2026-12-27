"""Locked direct entrants. Each configuration makes its own deployment decision."""
from __future__ import annotations

from math import inf
import numpy as np

from .decoder import standardized
from .grammar import (BuildMatchedStatic, NoPruning, OneShotGrammarUnion,
                      RandomExpansion, RecursiveR1Grammar)
from .metrics import batch_risk, cvar, ru_minimum, ru_objective, sample
from .sivar_race import (Strategy, SIVARRace, greedy_design, ordered_others,
                         ridge_predict)
from .streams import Stream


HORIZONS = (1, 4, 16, 64, 256, inf)


def direct_budget(budget, horizon):
    if horizon not in HORIZONS:
        raise ValueError("unregistered horizon")
    return budget + int(6144 // horizon)


class ZeroCallNominal(Strategy):
    def select(self, ledger):
        return ledger.inc


class DirectSAA(Strategy):
    """Uniform subset with one shared panel and at least 32 rows per site."""
    def select(self, ledger):
        n = min(ledger.context.menu_size, max(2, ledger.budget//32))
        ids = Stream(*ledger.prefix, "saa-sites").generator().choice(
            ledger.context.menu_size, n, replace=False)
        if ledger.inc in ids:
            ids = np.roll(ids, -np.argmax(ids == ledger.inc))
        score = batch_risk(ledger.buy(ids, ledger.budget//n, "saa"))
        return ids[np.argmin(score)]


def race_rows(budget, remaining):
    pairs = remaining//2
    challenger = pairs//3 if budget >= 256 else 0
    return challenger, pairs-challenger


class TopProxyDirectRace(Strategy):
    """Successive halving on the proxy leaders, reserving the incumbent."""
    def select(self, ledger):
        c = ledger.context
        count = min(2**min(5, max(1, ledger.budget.bit_length()-6)), c.menu_size-1)
        ids = ordered_others(c.proxy_scores, ledger.inc)[:count]
        reserve = ledger.budget//2
        i = 0
        while len(ids) > 1:
            rows = max(1, (ledger.budget-ledger.spent-reserve)//(
                int(np.ceil(np.log2(len(ids))))*len(ids)))
            risk = batch_risk(ledger.buy(ids, rows, f"proxy:{i}"))
            ids = ids[np.argsort(risk, kind="stable")[:len(ids)//2]]
            i += 1
        return ledger.race(ids, 0, (ledger.budget-ledger.spent)//2)


class IncumbentNeighborDuel(Strategy):
    def select(self, ledger):
        c = ledger.context
        idx = c.policy_metadata.get("neighbor_idx")
        if idx is None:
            x = standardized(c.features)
            dist = np.sum((x-x[ledger.inc])**2, axis=1)
            idx = ordered_others(dist, ledger.inc)[0]
        return ledger.race([idx], 0, ledger.budget//2)


class OptDesignLinearRace(Strategy):
    """Two D-optimal linear elimination rounds, then a protected fresh duel.

    Fit empirical RU residuals against the public proxy on the full dictionary.
    Each round spends at most B/4 using a fresh CRN panel. Only survivors
    may receive second-round samples or challenge the incumbent.
    """
    def select(self, ledger):
        c = ledger.context
        x = standardized(c.features)
        psi = np.column_stack((np.ones(c.menu_size), standardized(c.proxy_scores), x))
        active = np.flatnonzero(np.arange(c.menu_size) != ledger.inc)
        if not len(active) or ledger.budget < 64 or ledger.budget % 2:
            raise ValueError("expected a challenger and an even budget of at least 64")
        n = min(128, ledger.budget//16, max(1, len(active)//2))
        rows = ledger.budget//(4*n)
        evidence, sites = [], []
        rounds = ledger.log["elimination"] = []
        for r in range(2):
            picks = greedy_design(psi[active], n, [], check_time=ledger.check_time)
            ids = active[picks]
            sample_risk = batch_risk(ledger.buy(ids, rows, f"design:{r}"))
            sites.extend(ids)
            evidence.extend(sample_risk - c.proxy_scores[ids])
            score = c.proxy_scores + ridge_predict(psi[:, 1:], sites, np.asarray(evidence))
            if not np.isfinite(score).all():
                raise FloatingPointError("invalid elimination scores")
            keep = max(n, int(np.ceil(np.sqrt(len(active))))) if r == 0 else 1
            rounds.append(dict(eligible=len(active), retained=keep))
            best = np.argsort(score[active], kind="stable")[:keep]
            active = np.sort(active[best])
        return ledger.race(active, 0, (ledger.budget-ledger.spent)//2)


def diverse_pool(c, x):
    """Top 64 and maximin completion. Ties follow menu order."""
    local = np.argsort(c.proxy_scores, kind="stable")[:64].tolist()
    sq = np.einsum("ij,ij->i", x, x)
    distance = np.full(len(x), np.inf)
    pool = []
    for i in range(min(128, len(x))):
        idx = local[i] if i < len(local) else int(np.argmax(distance))
        pool.append(idx)
        d = sq + sq[idx] - 2*np.einsum("ij,j->i", x, x[idx])
        np.minimum(distance, d, out=distance)
        distance[idx] = -np.inf
    for idx in c.policy_metadata.get("mandatory_indices", ()):
        if idx not in pool:
            pool.append(idx)
    return np.array(pool)


def crossfit_risk(c, x, sites, batch, model):
    """Split whole CRN rows. Each fold fits nuisances on the other half."""
    r = batch.scalar_losses.shape[1]
    folds = np.array_split(np.arange(r), 2)
    proxy = c.proxy_scores
    scores = []
    for train, test in (folds, folds[::-1]):
        training = [sample(batch, i, train) for i in range(len(sites))]
        held_out = [sample(batch, i, test) for i in range(len(sites))]
        if model == "es":
            z = [ru_minimum(y, w)[1] for y, w in training]
            response = np.array([ru_objective(y, q, w) for (y, w), q in zip(held_out, z)])
            scores.append(proxy + ridge_predict(x, sites, response-proxy[sites]))
        else:
            ybar = np.array([np.average(y, weights=w) for y, w in training])
            mu = proxy + ridge_predict(x, sites, ybar-proxy[sites])
            mse = np.array([np.average((y-m)**2, weights=w)
                            for (y, w), m in zip(held_out, mu[sites])])
            scale = ridge_predict(x, sites, np.sqrt(mse))
            scores.append(mu + 2*np.maximum(scale, 0))
    return np.mean(scores, axis=0)


class NominalSeededResidualRiskRace(Strategy):
    def __init__(self, screening_fraction=.25, model="mean_scale"):
        if screening_fraction not in (0., .25, .5) or model not in ("mean_scale", "es"):
            raise ValueError("unregistered residual-risk configuration")
        self.fraction, self.model = screening_fraction, model

    def select(self, ledger):
        c = ledger.context
        x = standardized(c.features)
        allocation = int(ledger.budget*self.fraction)
        score = c.proxy_scores
        if allocation:
            pool = diverse_pool(c, x)
            n = min(128, len(pool), max(4, allocation//4))
            rows = allocation//n
            if rows < 4:
                raise ValueError("insufficient screening allocation")
            design = np.column_stack((np.ones(len(pool)), x[pool]))
            start = list(range(n//2))
            sites = pool[greedy_design(design, n, start, check_time=ledger.check_time)]
            batch = ledger.buy(sites, rows, "calibration")
            score = crossfit_risk(c, x, sites, batch, self.model)
            ledger.log.update(pool_size=len(pool), model=self.model)
        order = ordered_others(score, ledger.inc)
        a, b = race_rows(ledger.budget, ledger.budget-ledger.spent)
        ids = [order[0]]
        if a:
            # Diverse alternative among the best 64 predicted challengers.
            other = order[1:64]
            distance = np.sum((x[other]-x[ids[0]])**2, axis=1)
            ids.append(other[np.argmax(distance)])
        return ledger.race(ids, a, b)


class ColdFullFeatureScreenDuel(SIVARRace):
    full_features = True


class ColdVarianceOnlyScreenDuel(SIVARRace):
    """Keep the primary mean specification and offer every variance feature."""
    full_variance = True


class StaticOneShotSurrogate(SIVARRace):
    one_shot = True


class SingleDuel96(SIVARRace):
    single_duel = True


class ColdDSPBO_CVaR(Strategy):
    """Dimension-scaled RBF GP adaptation with noisy RU observations and LCB.

    A new location and a promising repeat share each fresh batch. Repeated
    observations are pooled at the patient or scalar level before refitting.
    """
    def select(self, ledger):
        c = ledger.context
        x = standardized(c.features)
        p = max(1, x.shape[1])
        x2 = np.einsum("ij,ij->i", x, x)
        proxy = c.proxy_scores
        order = np.argsort(proxy, kind="stable")
        history = {}
        screen = ledger.budget//2
        block = max(4, screen//64)
        ids = order[:4]
        iteration = 0
        while ledger.spent + 2*block <= screen:
            batch = ledger.buy(ids, block, f"gp:{iteration}")
            for row, k in enumerate(ids):
                y, w = sample(batch, row)
                history.setdefault(k, []).append((y, np.ones_like(y) if w is None else w))
            active = np.array(list(history))
            risks = np.array([cvar(np.concatenate(y), np.concatenate(w))
                              for y, w in (zip(*h) for h in history.values())])
            # RBF length sqrt(p) in menu-standardized coordinates.
            dist = x2[:, None]+x2[active]-2*(x @ x[active].T)
            kernel = np.exp(-np.maximum(dist, 0)/(2*p))
            noise = np.array([.1/len(h) for h in history.values()])
            gram = kernel[active] + np.diag(noise)
            residual = risks - proxy[active]
            mean = proxy + residual.mean() + kernel @ np.linalg.solve(gram, residual-residual.mean())
            sd = np.sqrt(np.maximum(0, 1-np.sum(kernel*np.linalg.solve(gram, kernel.T).T, axis=1)))
            lcb = mean - 2*max(1., residual.std())*sd
            repeat = active[np.argmin(lcb[active])]
            lcb[active] = np.inf
            if len(active) >= len(x):
                break
            ids = [np.argmin(lcb), repeat]
            iteration += 1
        a, b = race_rows(ledger.budget, ledger.budget-ledger.spent)
        return ledger.race(ordered_others(mean, ledger.inc)[:2 if a else 1], a, b)


class PersistentDirect(Strategy):
    """A direct learner. Instantiate afresh at each horizon block boundary.

    Past online calibration responses are retained in the common reference
    dictionary. Neither scoring panels nor source archive outcomes enter this fit.
    """
    def __init__(self):
        self.previous = None
        self.gram = self.target = None

    def select(self, ledger):
        c = ledger.context
        if self.previous is not None and self.previous >= c.origin_id:
            raise ValueError("persistent learner requires chronological origins")
        self.previous = c.origin_id
        x = np.column_stack((np.ones(c.menu_size), c.features))
        if self.gram is None:
            self.gram = np.eye(x.shape[1])
            self.target = np.zeros(x.shape[1])
        prior = c.proxy_scores + x @ np.linalg.solve(self.gram, self.target)
        n = min(128, ledger.budget//16)
        initial = [ledger.inc] + ordered_others(prior, ledger.inc)[:n//2-1].tolist()
        ids = greedy_design(x, n, initial, check_time=ledger.check_time)
        batch = ledger.buy(ids, ledger.budget//(4*n), "calibration")
        response = batch_risk(batch) - c.proxy_scores[ids]
        self.gram += x[ids].T @ x[ids]
        self.target += x[ids].T @ response
        score = c.proxy_scores + x @ np.linalg.solve(self.gram, self.target)
        a, b = race_rows(ledger.budget, ledger.budget-ledger.spent)
        return ledger.race(ordered_others(score, ledger.inc)[:2 if a else 1], a, b)


class TimedBatchedSAA(Strategy):
    """White-box direct race. Buy complete top-proxy batches until time runs out."""
    def select(self, ledger):
        from time import perf_counter
        if ledger.timeout is None:
            raise ValueError("clock allowance required")
        c = ledger.context
        ids = np.argsort(c.proxy_scores, kind="stable")[:8]
        samples = [[] for _ in ids]
        costs = []
        while True:
            start = perf_counter()
            batch = ledger.buy(ids, 4, f"timed-{len(costs)}")
            for i, values in enumerate(samples):
                values.append(sample(batch, i))
            risk = []
            for values in samples:
                y, w = zip(*values)
                risk.append(cvar(np.concatenate(y), None if w[0] is None else np.concatenate(w)))
            costs.append(perf_counter()-start)
            left = ledger.timeout - (perf_counter()-ledger.start)
            if left < 1.5*max(costs[-4:]):
                return ids[np.argmin(risk)]


class TimedDirect(Strategy):
    """Initial direct decision plus uncapped paired risk refinement.

    With time left, give the nominated policy and the incumbent additional
    shared rows. Use a fresh panel for methods without a protected duel.
    """
    def __init__(self, method, pilot):
        self.method, self.pilot = method, pilot

    def select(self, ledger):
        from time import perf_counter
        if ledger.timeout is None:
            raise ValueError("clock allowance required")
        ledger.budget = self.pilot
        action = self.method.select(ledger)
        ledger.budget = float("inf")
        candidate = ledger.challenger if ledger.challenger is not None else action
        if candidate == ledger.inc:
            return action
        ids = [ledger.inc, candidate]
        ledger.challenger = candidate
        # A timed direct method may refine as many times as its clock permits.
        pieces = [[], []]
        if ledger.last_duel is not None:
            for i in range(2):
                pieces[i].append(sample(ledger.last_duel, i))
        seconds_per_row = 2*ledger.eval_seconds/max(1, ledger.spent)
        while True:
            left = ledger.timeout - (perf_counter()-ledger.start)
            n = min(128, int(.5*left/max(seconds_per_row, 1e-9)))
            if n < 2:
                return action
            start = perf_counter()
            batch = ledger.buy(ids, n, f"refine-{len(pieces[0])}")
            risk = []
            for i in range(2):
                pieces[i].append(sample(batch, i))
                y, w = zip(*pieces[i])
                risk.append(cvar(np.concatenate(y), None if w[0] is None else np.concatenate(w)))
            ledger.log["refined_duel_risk"] = risk
            action = ids[int(np.argmin(risk))]
            seconds_per_row = max(seconds_per_row, (perf_counter()-start)/n)

