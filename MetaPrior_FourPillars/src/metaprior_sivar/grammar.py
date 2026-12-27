"""Precommitted R1 secondary experiment. Never invoked by the static runner."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from itertools import islice
from typing import Callable
import numpy as np

from .decoder import archive_draws, decode, standardized
from .metrics import iut, paired_gains, panel_risk, sample
from .sivar_race import SIVARRace, Strategy, ridge_predict
from .streams import Stream


@dataclass(frozen=True)
class Term:
    kind: str
    parents: tuple[int, ...]
    knot: float = 0.
    coefficients: tuple[float, ...] = ()
    scale: float = 1.

    @property
    def name(self):
        return f"{self.kind}({','.join(map(str,self.parents))},{self.knot.hex()})"

    def raw(self, x):
        a = x[:, self.parents]
        if self.kind == "pair":
            return a[:, 0]*a[:, 1]
        if self.kind == "pool":
            return np.sqrt((a*a).mean(axis=1))
        if self.kind == "hinge":
            return np.maximum(self.knot-a.min(axis=1), 0.)
        return np.minimum(a[:, 0], 0.)

    def evaluate(self, x):
        a = x[:, self.parents]
        return (self.raw(x)-self.coefficients[0]-a @ self.coefficients[1:])/self.scale


@dataclass(frozen=True)
class FrozenCandidate:
    base_names: tuple[str, ...]
    terms: tuple[Term, ...]
    support: tuple[int, ...]
    build_calls: int
    fold_gains: tuple[float, ...]
    variant: str
    build_ids: tuple[str, ...]
    replay_id: int
    archive_calls: int
    archive_sha256: str
    scenario_keys_sha256: tuple[str, ...] = ()
    menu_sizes: tuple[int, ...] = ()

    def expand(self, context):
        if context.feature_names != self.base_names:
            raise ValueError("R1 base dictionary mismatch")
        x = context.features
        for term in self.terms:
            x = np.column_stack((x, term.evaluate(x)))
        return replace(context, features=x, feature_names=self.base_names +
                       tuple(t.name for t in self.terms))

    def run(self, context, evaluator, budget, **kwargs):
        return SIVARRace(self.support).run(self.expand(context), evaluator, budget, **kwargs)


def _extend(task, terms):
    c = task.context
    # Terms from the same round never refer to one another.
    x = np.column_stack([c.features] + [term.evaluate(c.features) for term in terms])
    return replace(task, context=replace(c, features=x, feature_names=c.feature_names +
                                         tuple(term.name for term in terms)))


def _residuals(tasks):
    """Out-of-fold attribution against the prefix-selected support."""
    rows, errors = [], []
    # The first training prefix has no earlier expanding fold. Use its
    # in-prefix residuals only to propose terms, never validation responses.
    for end in ([8] if len(tasks) == 8 else range(8, len(tasks), 4)):
        support = decode(tasks[:end]).support()
        for task in (tasks if len(tasks) == 8 else tasks[end:end+4]):
            v = standardized(task.losses.var(1, ddof=1))
            x = task.phi[:, support]
            rows.append(task.context.features[task.indices])
            errors.append(v - ridge_predict(x, np.arange(len(x)), v))
    return np.vstack(rows), np.concatenate(errors)


def _propose(tasks, limit, variant, gen):
    x, error = _residuals(tasks)
    p = x.shape[1]
    relevance = np.abs(standardized(x).T @ error)
    parents = np.argsort(-relevance, kind="stable")[:12].tolist()
    proposals = []
    for i in parents:
        proposals.append(Term("downside", (i,)))
        for j in parents:
            if i < j:
                proposals.append(Term("pair", (i, j)))
                proposals.append(Term("hinge", (i, j), float(
                    np.quantile(np.minimum(x[:, i], x[:, j]), .25))))
    names = tasks[0].context.feature_names
    groups = tasks[0].context.policy_metadata.get("feature_groups")
    if not groups:
        groups = [range(i, min(i+4, p)) for i in range(0, p-1, 4)]
    proposals += [Term("pool", tuple(sorted(g))) for g in groups]
    scored = {}
    for term in proposals:
        if term.name in names:
            continue
        a = np.column_stack((np.ones(len(x)), x[:, term.parents]))
        raw = term.raw(x)
        coef = np.linalg.lstsq(a, raw, rcond=1e-6)[0]
        residual = raw - a @ coef
        rms = np.sqrt(np.mean(residual**2))
        if rms <= 1e-6 * max(1., np.sqrt(np.mean(raw**2))):
            continue
        fitted = replace(term, coefficients=tuple(coef.tolist()), scale=float(rms))
        score = float(abs(residual @ error)/rms)
        if variant == "RandomExpansion":
            score = gen.random()
        scored[term.name] = (score, fitted, residual/rms)
    # Reject linear aliases against the current dictionary and accepted terms.
    u, s, _ = np.linalg.svd(standardized(x), full_matrices=False)
    q = u[:, s > s[0]*1e-6]
    additions = []
    for name in sorted(scored, key=lambda key: (-scored[key][0], key)):
        score, fitted, col = scored[name]
        r = col - q @ (q.T @ col)
        norm = np.linalg.norm(r)
        if variant != "NoPruning" and (score <= 1e-12 or norm <= 1e-6*np.linalg.norm(col)):
            continue
        if norm > 1e-12:
            q = np.column_stack((q, r/norm))
        additions.append(fitted)
        if len(additions) == limit:
            break
    return tuple(additions)


def _compare(context, evaluator, choices, replay_id, study, rows):
    ids = sorted(set(choices))
    panels = []
    for role in ("truth-A", "truth-B"):
        keys = Stream(study, "r1", context.origin_id, replay_id, role).keys(rows)
        batch = evaluator.eval_batch(context, ids, keys)
        if batch.calls_charged != rows*len(ids):
            raise RuntimeError("mispriced R1 panel")
        panels.append(batch)
    risks = {}
    for j, idx in enumerate(ids):
        (a, wa), (b, wb) = (sample(panel, j) for panel in panels)
        risks[idx] = panel_risk(a, b, weights_a=wa, weights_b=wb)
    gains = [paired_gains(risks[choices[0]], risks[k], identical=choices[0] == k).g_minus
             for k in choices[1:]]
    return gains, 2*rows*len(ids)


def _path(tasks, variant, rounds, replay_id):
    """Learn a full search path using only the current training prefix."""
    gen = Stream("p4v2-r1", "r1", "Build", replay_id, "expansion").generator()
    capacity = 120-len(tasks[0].context.feature_names)
    terms, union = (), ()
    if variant == "OneShotGrammarUnion" and capacity:
        union = _propose(tasks, min(36, capacity), variant, gen)
    for iteration in range(rounds):
        limit = min(12, capacity-len(terms))
        if not limit:
            break
        if variant == "OneShotGrammarUnion":
            new = union[12*iteration:12*(iteration+1)]
        else:
            new = _propose(tasks, limit, variant, gen)
        if not new:
            break
        terms += new
        tasks = tuple(_extend(t, new) for t in tasks)
        yield terms, decode(tasks).support()


def _fingerprint(tasks):
    digest = hashlib.sha256()
    for task in tasks:
        digest.update(task.context.origin_id.encode())
        digest.update(task.indices.tobytes())
        digest.update(task.losses.tobytes())
    return digest.hexdigest()


def _build_draws(origin, replay_id, menu_size):
    stream = Stream("p4v2-r1-build", "r1", origin, replay_id, "archive:8")
    return archive_draws(stream, menu_size, 8)


def _verify_archive(tasks, replay_id):
    for task in tasks:
        sites, _, digest = _build_draws(task.context.origin_id, replay_id, task.context.menu_size)
        if ((task.study_id, task.track, task.replay_id, task.depth, task.scenario_keys_sha256)
                != ("p4v2-r1-build", "r1", replay_id, 8, digest)
                or not np.array_equal(task.indices, sites)):
            raise ValueError("invalid R1 Build stream provenance")


class RecursiveR1Grammar:
    """One instance per Build replay. Selection has no Gate argument."""
    rounds = 3

    def __init__(self):
        self._sealed = None
        self._gate_spent = False

    def seal(self, build, evaluator, *, replay_id=0, truth_rows=4096):
        if self._sealed is not None:
            raise RuntimeError("Build already sealed")
        if hasattr(build, "__len__") and len(build) != 16:
            raise ValueError("pass only the 16 Build tasks")
        # A lazy provider may own the remaining eight Gate tasks.
        tasks = tuple(islice(build, 16))
        ids = tuple(t.context.origin_id for t in tasks)
        if len(ids) != 16 or ids != tuple(sorted(set(ids))):
            raise ValueError("exactly 16 chronologically ordered Build tasks required")
        _verify_archive(tasks, replay_id)
        names = tasks[0].context.feature_names
        if len(names) > 120:
            raise ValueError("base dictionary exceeds R1 cap")
        archive_calls = sum(t.losses.size for t in tasks)
        calls = archive_calls
        variant = type(self).__name__
        fingerprint = _fingerprint(tasks)
        candidates = list(_path(tasks, variant, self.rounds, replay_id))
        scores = []
        if candidates:
            # Re-learn proposals, knots, coefficient fits and support for each
            # prefix. Refit the winning round count on all 16 at seal time.
            paths = {end: list(_path(tasks[:end], variant, self.rounds, replay_id))
                     for end in (8, 12)}
            for iteration in range(len(candidates)):
                gains = []
                for end, path in paths.items():
                    static = decode(tasks[:end]).support()
                    terms, support = path[min(iteration, len(path)-1)] if path else ((), static)
                    offer = FrozenCandidate(names, terms, support, 0, (), variant,
                                            ids[:end], replay_id, 0, "")
                    for task in tasks[end:end+4]:
                        context = task.context
                        kwargs = dict(replay_id=replay_id, study_id="p4v2-r1-build", track="r1")
                        pair = (offer.run(context, evaluator, 256, **kwargs),
                                SIVARRace(static).run(context, evaluator, 256, **kwargs))
                        g, cost = _compare(context, evaluator, [r.policy_idx for r in pair],
                                           replay_id, "p4v2-r1-build", truth_rows)
                        gains.extend(g)
                        calls += cost + sum(r.calls_charged for r in pair)
                scores.append(float(np.mean(gains)))
        else:
            candidates.append(((), decode(tasks).support()))
        chosen, support = candidates[int(np.argmax(scores)) if scores else 0]
        self._sealed = FrozenCandidate(names, chosen, support, calls, tuple(scores), variant,
                                       ids, replay_id, archive_calls, fingerprint,
                                       tuple(t.scenario_keys_sha256 for t in tasks),
                                       tuple(t.context.menu_size for t in tasks))
        return self._sealed

    @staticmethod
    def gate(offers, gate_contexts, evaluator, direct_factory: Callable[[], Strategy],
             *, incremental_cost, delta):
        """Consume all 80 paired sealed offers once. Only release the aggregate.

        Each replay is a tuple of sealed grammar instances, recursive first,
        Build-matched static second, then union, random expansion, no pruning.
        """
        offers = tuple(tuple(row) for row in offers)
        kinds = (RecursiveR1Grammar, BuildMatchedStatic, OneShotGrammarUnion,
                 RandomExpansion, NoPruning)
        if len(offers) != 80 or any(tuple(map(type, row)) != kinds for row in offers):
            raise ValueError("incomplete Gate battery")
        if any(obj._gate_spent or obj._sealed is None for row in offers for obj in row):
            raise RuntimeError("Gate already spent or unsealed candidate")
        first = offers[0][0]._sealed
        if any(obj._sealed.build_ids != first.build_ids or obj._sealed.replay_id != r
               for r, row in enumerate(offers) for obj in row):
            raise ValueError("unpaired Build replays")
        seen_keys, archives = set(), set()
        for r, row in enumerate(offers):
            sealed = row[0]._sealed
            expected = tuple(_build_draws(origin, r, size)[2]
                             for origin, size in zip(first.build_ids, first.menu_sizes))
            if (len(set(expected)) != 16 or seen_keys.intersection(expected)
                    or sealed.archive_sha256 in archives):
                raise ValueError("reused or incomplete R1 Build archive")
            for obj in row:
                offer = obj._sealed
                if (offer.menu_sizes != first.menu_sizes or offer.base_names != first.base_names
                        or offer.archive_calls != 4096 or offer.scenario_keys_sha256 != expected
                        or offer.archive_sha256 != sealed.archive_sha256):
                    raise ValueError("unverified R1 Build archive or stream provenance")
            seen_keys.update(expected)
            archives.add(sealed.archive_sha256)
        contexts = tuple(gate_contexts)
        ids = tuple(c.origin_id for c in contexts)
        if (len(ids) != 8 or ids != tuple(sorted(set(ids))) or ids[0] <= first.build_ids[-1]
                or any(c.split != "source" or c.feature_names != first.base_names for c in contexts)):
            raise ValueError("need eight subsequent source contexts")
        if not callable(direct_factory):
            raise ValueError("expected a fresh direct comparator factory")
        for row in offers:
            for obj in row:
                obj._gate_spent = True
        costs = sum(row[0]._sealed.archive_calls for row in offers)
        costs += sum(obj._sealed.build_calls - obj._sealed.archive_calls
                     for row in offers for obj in row)
        contrasts, fallbacks = [], []
        for r, row in enumerate(offers):
            gains = []
            direct = direct_factory()
            for c in contexts:
                methods = [obj._sealed for obj in row] + [direct]
                results = [m.run(c, evaluator, 256, replay_id=r, study_id="p4v2-r1-gate",
                                 track="r1") for m in methods]
                for method, out in zip(methods, results):
                    if out.fallback:
                        fallbacks.append(dict(replay_id=r, origin_id=c.origin_id,
                                              method=getattr(method, "variant", type(method).__name__),
                                              reason=out.fallback, calls_charged=out.calls_charged))
                g, cost = _compare(c, evaluator, [out.policy_idx for out in results], r,
                                   "p4v2-r1-gate", 4096)
                costs += cost + sum(out.calls_charged for out in results)
                gains.append(g)
            contrasts.append(np.mean(gains, axis=0))
        passed = iut(np.array(contrasts)[:, [0, -1]], incremental_cost+np.array([delta/4, delta]))
        return dict(route="recursive" if passed else "direct", calls_charged=costs,
                    mean_gains=np.mean(contrasts, axis=0).tolist(), fallbacks=fallbacks)


class BuildMatchedStatic(RecursiveR1Grammar):
    rounds = 0


class OneShotGrammarUnion(RecursiveR1Grammar):
    pass


class RandomExpansion(RecursiveR1Grammar):
    pass


class NoPruning(RecursiveR1Grammar):
    pass
