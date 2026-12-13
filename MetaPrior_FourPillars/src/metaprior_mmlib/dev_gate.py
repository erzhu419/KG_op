"""Dev-only MMLIB100 design, paired policy experiment and resumable records.

A shard is one template with all of its source budgets and regimes. Validation
runs before decisions, sharing the same indexed full-budget target data. The
truth stream is opened only after choices in a regime have been fixed.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from . import categorical_transfer as transfer
from . import controls
from .feasible_pool import build_pool
from .manifest import MANIFEST_SHA256, MODES, ROOT, guard
from .parser import parse_mm
from .scheduler import draw_shocks, simulate_batch

REGIMES = ((0., .02), (.45, .02), (-.45, .075))
INVARIANT = {64: 8, 128: 8, 256: 16}
KNOWN = {64: 8, 128: 16, 256: 16}
SOURCE_DEPTHS = (2, 4, 8, 16, 32)


def producer_digest():
    base = Path(__file__).parent
    files = [base / name for name in (
        "__init__.py", "manifest.py", "parser.py", "scheduler.py", "scheduler_c.c",
        "feasible_pool.py", "categorical_transfer.py", "controls.py", "dev_gate.py")]
    files += [ROOT / "scripts/run_mmlib_dev_gate.py", ROOT / "src/metaprior_var/likelihood.py"]
    h = sha256(MANIFEST_SHA256.encode())
    for f in sorted(files):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write((text.rstrip() + "\n").encode())
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def encode(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_shard(path, record):
    guard(record)
    atomic_write(path, encode(dict(record, checksum=sha256(encode(record).encode()).hexdigest())))


def read_shard(path):
    record = json.loads(Path(path).read_text())
    guard(record)
    if record.pop("checksum") != sha256(encode(record).encode()).hexdigest():
        raise ValueError(f"checksum mismatch: {path}")
    return record


def _average(losses):
    return {key: np.mean([row[key] for row in losses], axis=0).tolist() for key in losses[0]}


def tuning_lock(records):
    """Equal template weight within class, then equal class weight."""
    grouped = {}
    for r in records:
        guard(r)
        grouped.setdefault(r["class_id"], []).append(r["losses"])
    by_class = [_average(rows) for rows in grouped.values()]
    info = dict(templates=len(records), classes=len(grouped), losses=_average(by_class))
    return controls.lock_penalties(by_class), info


def variance_predictions(design, archive, train, y, menu, methods, cold_fit=None):
    """Hold out whole sites. No estimate in a held-out fold uses its variances."""
    s2 = y.var(axis=1, ddof=1)
    reps = y.shape[1]
    labels = np.arange(len(train)) % 4
    oof = {m: np.empty(len(train)) for m in methods}
    for fold in range(4):
        val = labels == fold
        fitted = transfer.predict(design, archive, train[~val], s2[~val], reps, train[val],
                                  methods=methods, cold_fit=cold_fit)
        for m in methods:
            oof[m][val] = fitted[m]
    final = transfer.predict(design, archive, train, s2, reps, menu,
                             methods=methods, cold_fit=cold_fit)
    return {m: (oof[m], final[m]) for m in methods}


class Study:
    """All policy action numbers index the lexically ordered 64-action menu.

    Position 64, if needed, is reserved for an off-menu precedence diagnostic.
    Smoke exercises one share and regime with 64 sites and deeper replication
    so the 4,096-call comparisons still charge all paths.
    """

    def __init__(self, template, cache_dir, *, mode="fast_gate", smoke=False, seed=0):
        start = perf_counter()
        self.meta = guard(template)
        if mode not in MODES:
            raise ValueError("unknown dev mode")
        self.cache_dir, self.mode, self.smoke, self.seed = cache_dir, mode, smoke, seed
        self.instance = parse_mm(self.meta)
        self.pool = p = build_pool(self.instance, 64 if smoke else 2048, 64, cache_dir=cache_dir)
        self.menu = p.menu[np.lexsort(p.modes[p.menu].T[::-1])]
        self.rest = np.setdiff1d(np.arange(len(p.modes)), self.menu)
        self.nominal = int(np.argmin(p.nominal[self.menu]))
        cp = np.lexsort((*p.modes.T[::-1], p.cp))[0]
        self.truth_rows = self.menu if cp in self.menu else np.append(self.menu, cp)
        self.precedence = int(np.flatnonzero(self.truth_rows == cp)[0])
        self.X = controls.features(self.instance, p)
        self.offset = p.nominal / p.D
        self.regimes = (0,) if smoke else range(3)
        self.budgets = (256,) if smoke else tuple(INVARIANT)
        self.rs = (16,) if smoke else SOURCE_DEPTHS
        self.rt = (8,) if smoke else ((4,) if mode == "fast_gate" else (2, 4, 8))
        self.primary_rt = 8 if smoke else 4
        self.full_rt = 56 if smoke else 4
        self.preprocess = perf_counter() - start

    def rng(self, *keys):
        name = encode([self.pool.template_sha256, self.seed, *keys])
        return np.random.default_rng(np.random.SeedSequence(int(sha256(name.encode()).hexdigest(), 16)))

    def _paths(self, rows, shocks, zeta):
        return simulate_batch(self.instance, self.pool.modes[rows], shocks, zeta=zeta) / self.pool.D

    def _independent(self, stream, task, rows, r, zeta, p):
        # Separate normal and Bernoulli streams per replication. Changing the
        # site count cannot move either draw for a shared (site,rep) prefix.
        panel = np.empty((len(rows), r, 104))
        for j in range(r):
            panel[:, j] = self.rng(stream, task, j, "G").standard_normal((len(rows), 104))
            panel[:, j, 3] = self.rng(stream, task, j, "J").random(len(rows)) < p
        return self._paths(rows, panel, zeta)

    def source_tasks(self, bs, rs):
        for s in range(1, 13):
            sites = self.rng("source-order", s).permutation(len(self.pool.modes))[:bs // rs]
            y = self._independent("source", s, sites, rs, .04 * (s - 6.5), .02)
            if y.size != bs:
                raise ValueError("incomplete source budget")
            yield sites, y.var(axis=1, ddof=1), rs

    def target(self, regime, bs, rt, *, balanced=False):
        budget = 3584 - 12 * bs
        if balanced:
            order = self.balanced
        else:
            rng = self.rng("target-order", regime)
            order = np.r_[rng.permutation(self.menu), rng.permutation(self.rest)]
        sites = order[:budget // rt]
        y = self._independent("balanced" if balanced else "target", regime, sites, rt,
                              *REGIMES[regime])
        if y.size != budget:
            raise ValueError("incomplete target budget")
        return sites, y

    def validate_penalties(self):
        losses = []
        for regime in self.regimes:
            rows, y = self.target(regime, 0, self.full_rt)
            losses.append(controls.validation_losses(self.X, y, self.offset, rows))
        return _average(losses)

    def paired(self, regime, *namespace):
        rng = self.rng("paired", regime, *namespace)
        zeta, p = REGIMES[regime]

        def draw(actions, k):
            return self._paths(self.menu[actions], draw_shocks(rng, (k,), p), zeta)
        return draw

    def _rank(self, regime, score, paid):
        def draw(actions, k):
            nonlocal paid
            y = self.paired(regime, "finalists")(actions, k)
            paid += y.size
            return y
        choice = controls.rank_finalists(score, draw)
        best = int(np.argmin(score))
        return dict(choice=choice, calls=paid, fallback=False, unrefined=best,
                    score=float(score[best]))

    def _mean(self, rows, y):
        return controls.mean_predictions(self.X, y, self.offset, rows, self.menu,
                                         self.penalties["mean"])

    def _fit(self, regime, rows, y, archive, methods, *, mean=None, cold_fit=None):
        if mean is None:
            mean = self._mean(rows, y)
        pred = variance_predictions(self.design, archive, rows, y, self.menu, methods, cold_fit)
        decisions = {}
        for method, estimates in pred.items():
            score = controls.calibrate(y, *mean, *estimates)
            # Cold spends only the incremental target budget on these sites.
            paid = y.size if method == transfer.COLD else y.size + archive.calls
            decisions[method] = self._rank(regime, score, paid)
        return decisions

    def _full_controls(self, regime):
        rows, y = self.target(regime, 0, self.full_rt)
        cold = self._fit(regime, rows, y, None, [transfer.COLD])
        qr, es = controls.tail_scores(self.X, y, self.offset, rows, self.menu,
                                      self.penalties["quantile"], self.penalties["es"])
        return dict(
            NominalSchedule=dict(choice=self.nominal, calls=0, fallback=False),
            PrecedenceCP=dict(choice=self.precedence, calls=0, fallback=False),
            FullBudgetCold=cold[transfer.COLD],
            QuantileRegression=self._rank(regime, qr, y.size),
            DirectESRegression=self._rank(regime, es, y.size),
            DirectSAA=self._race(controls.direct_saa(self.paired(regime, "saa"))),
            DirectAdaptiveRace=self._race(controls.adaptive_race(self.paired(regime, "race"))),
        )

    @staticmethod
    def _race(outcome):
        choice, calls, fallback = outcome
        return dict(choice=choice, calls=calls, fallback=fallback)

    def _timed(self, regime, bs):
        # Dev diagnostic: replay the warmed primary end to end, with no
        # archive or fit cache. Its own elapsed time sets the opponent's cap.
        start = perf_counter()
        archive = transfer.fit_source_archive(self.design, self.source_tasks(bs, INVARIANT[bs]),
                                              diagnostics=False)
        rows, y = self.target(regime, bs, self.primary_rt)
        primary = self._fit(regime, rows, y, archive, [transfer.PRIMARY])[transfer.PRIMARY]
        elapsed = perf_counter() - start
        ms = math.ceil(1000 * elapsed)
        start = perf_counter()
        draw = self.paired(regime, "wall", bs)
        race = self._race(controls.timed_race(draw, ms / 1000, self.nominal))
        return ms, dict(TimedPrimary=dict(primary, elapsed_seconds=elapsed),
                        TimedRace=dict(race, elapsed_seconds=perf_counter() - start))

    def _decision(self, regime, bs, common, archives):
        policies = dict(common)
        for rt in self.rt:
            rows, y = self.target(regime, bs, rt)
            mean, cache = self._mean(rows, y), {}
            for rs in self.rs:
                primary = (rs, rt) == (INVARIANT[bs], self.primary_rt)
                methods = transfer.METHODS if primary else (transfer.PRIMARY,)
                variants = self._fit(regime, rows, y, archives[bs, rs], methods,
                                     mean=mean, cold_fit=cache)
                depth = variants[transfer.PRIMARY]
                policies[f"Depth_{rs}_{rt}"] = depth
                if primary:
                    policies.update(variants)
                    policies["Primary"] = depth
                    policies["IncrementalCold"] = variants[transfer.COLD]
                if (rs, rt) == (KNOWN[bs], self.primary_rt):
                    policies["KnownScale"] = depth

        balanced = self.target(regime, bs, self.primary_rt, balanced=True)
        policies["BalancedDesign"] = self._fit(
            regime, *balanced, archives[bs, INVARIANT[bs]], [transfer.PRIMARY])[transfer.PRIMARY]
        for h in controls.HORIZONS:
            budget = controls.amortized_budget(bs, h)
            if h == 1:
                outcome = policies["DirectAdaptiveRace"]
            else:
                draw = self.paired(regime, "reuse", bs, str(h))
                outcome = self._race(controls.adaptive_race(draw, budget))
            policies[f"Race_H{h}"] = dict(outcome, budget=budget)
        ms, timed = self._timed(regime, bs)
        policies.update(timed)
        return dict(regime=regime, bs=bs, wall_cap_ms=ms, policies=policies)

    def _evaluate(self, regime, decisions):
        # Truth is never passed to a fitting or choice function. A precedence
        # choice outside the menu sees the same shocks as the 64 menu actions.
        zeta, p = REGIMES[regime]
        n = 64 if self.smoke else 4096
        A, B = [self._paths(self.truth_rows, draw_shocks(self.rng("truth", regime, name), n, p),
                            zeta) for name in ("A", "B")]
        oracle = int(np.argmin(controls.oracle_moment(A[:64], B[:64])))
        risk = (controls.cvar(A)[0] + controls.cvar(B)[0]) / 2
        primary = {d["bs"]: d["policies"]["Primary"]["choice"] for d in decisions}
        for decision in decisions:
            locked = decision["policies"]
            # Share contrasts use the two primary choices on the same panel,
            # never the per-template minimum over shares.
            decision["share_contrasts"] = {}
            for bs, rival in primary.items():
                if bs != decision["bs"]:
                    cons, ordinary = controls.paired_difference(A, B, primary[decision["bs"]], rival)
                    decision["share_contrasts"][str(bs)] = dict(conservative=cons, ordinary=ordinary)
            locked["OracleMomentDiagnostic"] = dict(choice=oracle, calls=0, fallback=False)
            evaluated = {}
            for name, policy in locked.items():
                compare = "TimedPrimary" if name == "TimedRace" else "Primary"
                choice = policy["choice"]
                row = self.truth_rows[choice]
                cons, ordinary = controls.paired_difference(A, B, locked[compare]["choice"], choice)
                congestion = (self.pool.nominal[row] - self.pool.cp[row]) / self.pool.D
                entry = dict(policy, cvar=float(risk[choice]), conservative=cons,
                             ordinary=ordinary, congestion=float(congestion))
                if "unrefined" in policy:
                    entry["unrefined_cvar"] = float(risk[policy["unrefined"]])
                evaluated[name] = entry
            decision["policies"] = evaluated

    def run(self, penalties):
        start = perf_counter()
        self.penalties = penalties
        self.design = transfer.build_design(self.pool.modes, cache_dir=self.cache_dir, smoke=self.smoke)
        self.balanced = controls.balanced_order(self.design.main, (3584 - 12*min(self.budgets)) //
                                                self.primary_rt)
        preprocessing = self.preprocess + perf_counter() - start
        archives = {(bs, rs): transfer.fit_source_archive(self.design, self.source_tasks(bs, rs))
                    for bs in self.budgets for rs in self.rs}
        groups = {}
        for regime in self.regimes:
            common = self._full_controls(regime)
            order = self.rng("decision-order", regime).permutation(self.budgets)
            group = [self._decision(regime, int(bs), common, archives) for bs in order]
            group.sort(key=lambda entry: entry["bs"])
            groups[regime] = group
        for regime, group in groups.items():
            self._evaluate(regime, group)
        decisions = [d for group in groups.values() for d in group]
        return dict(D=self.pool.D, menu=self.menu.tolist(), truth_rows=self.truth_rows.tolist(),
                    n_pool=len(self.pool.modes), truth_size=64 if self.smoke else 4096,
                    preprocessing_seconds=preprocessing, aliasing=self.design.diagnostics,
                    archives={f"{bs}_{rs}": arc.diagnostics for (bs, rs), arc in archives.items()},
                    decisions=decisions)
