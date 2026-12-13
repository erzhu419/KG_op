"""Dev-only MMLIB100 design, paired policy experiment and resumable records.

A shard is one template with all of its source budgets and regimes. Penalty
validation and timing calibration have independent random streams. The truth
stream opens only after choices in a regime (including the oracle) are fixed.
"""
from __future__ import annotations

from copy import copy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import scipy

from . import categorical_transfer as transfer
from . import controls
from .feasible_pool import build_pool
from .manifest import MANIFEST_SHA256, MODES, ROOT, guard
from .parser import parse_mm
from .scheduler import backend_info, draw_shocks, simulate_batch

REGIMES = ((0., .02), (.45, .02), (-.45, .075))
INVARIANT = {64: 8, 128: 8, 256: 16}
KNOWN = {64: 8, 128: 16, 256: 16}
SOURCE_DEPTHS = (2, 4, 8, 16, 32)
TUNE_NAMESPACE = "dev_penalty_tune"
TIMING_NAMESPACE = "dev_timing_calibration"
ORACLE_NAMESPACE = "oracle_selection_panel"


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


def _producer_manifest(digest):
    """Allow source-only cluster deployments to carry verified Git identity."""
    path = Path(__file__).resolve().with_name("PRODUCER_MANIFEST.json")
    if not path.exists():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("mmlib_source_digest") != digest:
        raise ValueError("stale metaprior_mmlib PRODUCER_MANIFEST.json")
    if (not isinstance(manifest.get("git_commit"), str)
            or not re.fullmatch(r"[0-9a-f]{4,64}", manifest["git_commit"])
            or type(manifest.get("git_dirty")) is not bool):
        raise ValueError("invalid metaprior_mmlib PRODUCER_MANIFEST.json")
    return manifest


def producer_provenance(*, require_c=False):
    """Identify the executable checkout and the actual runtime, including dirty edits."""
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, timeout=10).strip()

    digest = producer_digest()
    has_git = any((p / ".git").exists() for p in (ROOT, *ROOT.parents))
    if has_git:
        try:
            commit = git("rev-parse", "HEAD").decode("ascii")
            dirty = bool(git("status", "--porcelain", "--", "src", "scripts"))
        except (OSError, subprocess.SubprocessError):
            commit, dirty = "unknown", None
    else:
        manifest = _producer_manifest(digest)
        if manifest is not None:
            commit, dirty = manifest["git_commit"], manifest["git_dirty"]
        else:
            commit, dirty = "unknown", None
    return dict(producer=digest, mmlib_source_digest=digest, git_commit=commit,
                git_dirty=dirty, numpy_version=np.__version__, scipy_version=scipy.__version__,
                **backend_info(require_c=require_c))


def timed_order(template_sha256, seed, regime, bs):
    """A separate seeded coin per decision, reproducible across worker schedules."""
    key = encode([template_sha256, seed, "timed_policy_order", regime, bs])
    names = ["TimedPrimary", "TimedRace"]
    return names[::-1] if sha256(key.encode()).digest()[0] & 1 else names


def contrast_candidate(rival):
    """Only the time-matched race is scored against the timed primary."""
    return "TimedPrimary" if rival == "TimedRace" else "Primary"


def lock_digest(penalties, tuning, timing, timing_cap_ms):
    return sha256(encode([penalties, tuning, timing, timing_cap_ms]).encode()).hexdigest()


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
        if (r["namespace"] != TUNE_NAMESPACE
                or r["calls"] != 3584 * (1 if r["smoke"] else len(REGIMES))):
            raise ValueError("invalid penalty tuning stream or budget")
        grouped.setdefault(r["class_id"], []).append(r["losses"])
    by_class = [_average(rows) for rows in grouped.values()]
    info = dict(templates=len(records), classes=len(grouped), losses=_average(by_class),
                filenames=sorted(r["filename"] for r in records), namespace=TUNE_NAMESPACE,
                calls=sum(r["calls"] for r in records))
    return controls.lock_penalties(by_class), info


def calibrated_cap(times):
    """Use the entire calibration distribution, with one rounding at the end."""
    if not times or not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("invalid primary timing samples")
    return math.ceil(np.percentile(times, 95))


def timing_lock(records):
    """Lock a single pooled, warmed per-decision p95 before comparing policies."""
    times, setup = [], []
    for row in records:
        guard(row)
        n = 1 if row["smoke"] else len(REGIMES) * len(INVARIANT)
        if (row["namespace"] != TIMING_NAMESPACE or len(row["primary_ms"]) != n
                or len(row["primary_specific_setup_ms"]) != n
                or any(not 0 <= s <= t for s, t in
                       zip(row["primary_specific_setup_ms"], row["primary_ms"]))
                or row["common_preprocessing_ms"] != 1000 * row["preprocessing_seconds"]
                or row["calls"] != 4096*n or row["warmup_calls"] != 4096):
            raise ValueError("invalid timing calibration stream or budget")
        times.extend(row["primary_ms"])
        setup.extend(row["primary_specific_setup_ms"])
    info = dict(namespace=TIMING_NAMESPACE, templates=len(records), samples=len(times),
                filenames=sorted(r["filename"] for r in records), primary_ms=times,
                calls=sum(r["calls"] for r in records),
                warmup_calls=sum(r["warmup_calls"] for r in records),
                primary_specific_setup_ms=setup,
                common_preprocessing_ms=[r["common_preprocessing_ms"] for r in records],
                preprocessing_seconds=[r["preprocessing_seconds"] for r in records])
    return calibrated_cap(times), info


class _DeadlineExceeded(Exception):
    def __init__(self, elapsed_seconds):
        self.elapsed_seconds = elapsed_seconds


def variance_predictions(design, archive, train, y, menu, methods, cold_fit=None,
                         checkpoint=None):
    """Hold out whole sites. No estimate in a held-out fold uses its variances."""
    s2 = y.var(axis=1, ddof=1)
    reps = y.shape[1]
    labels = np.arange(len(train)) % 4
    oof = {m: np.empty(len(train)) for m in methods}
    for fold in range(4):
        if checkpoint:
            checkpoint()
        val = labels == fold
        fitted = transfer.predict(design, archive, train[~val], s2[~val], reps, train[val],
                                  methods=methods, cold_fit=cold_fit)
        for m in methods:
            oof[m][val] = fitted[m]
    if checkpoint:
        checkpoint()
    final = transfer.predict(design, archive, train, s2, reps, menu,
                             methods=methods, cold_fit=cold_fit)
    return {m: (oof[m], final[m]) for m in methods}


class Study:
    """All policy action numbers index the lexically ordered 64-action menu.

    Position 64, if needed, is reserved for an off-menu precedence diagnostic.
    Smoke exercises one share and regime with 64 sites and deeper replication
    so the 4,096-call comparisons still charge all paths.
    """

    def __init__(self, template, cache_dir, *, mode="fast_gate", smoke=False, seed=0,
                 require_c_backend=None):
        self.meta = guard(template)
        if mode not in MODES:
            raise ValueError("unknown dev mode")
        backend_info(require_c=not smoke if require_c_backend is None else require_c_backend)
        self.namespace = ()
        self.deadline = None
        self.path_count = 0
        self.cache_dir, self.mode, self.smoke, self.seed = cache_dir, mode, smoke, seed
        start = perf_counter()
        self.instance = parse_mm(self.meta)
        self.pool = p = build_pool(self.instance, 64 if smoke else 2048, 64, cache_dir=cache_dir)
        self.menu = p.menu[np.lexsort(p.modes[p.menu].T[::-1])]
        self.nominal = int(np.argmin(p.nominal[self.menu]))
        self.preprocess = perf_counter() - start
        cp = np.lexsort((*p.modes.T[::-1], p.cp))[0]
        self.truth_rows = self.menu if cp in self.menu else np.append(self.menu, cp)
        self.precedence = int(np.flatnonzero(self.truth_rows == cp)[0])
        self.regimes = (0,) if smoke else range(3)
        self.budgets = (256,) if smoke else tuple(INVARIANT)
        self.rs = (16,) if smoke else SOURCE_DEPTHS
        self.rt = (8,) if smoke else ((4,) if mode == "fast_gate" else (2, 4, 8))
        self.primary_rt = 8 if smoke else 4
        self.full_rt = 56 if smoke else 4

    def _stream(self, *namespace):
        """Prefix every site and scenario seed and reset the paid path count."""
        study = copy(self)
        study.namespace = self.namespace + namespace
        study.path_count = 0
        return study

    def rng(self, *keys):
        name = encode([self.pool.template_sha256, self.seed, *self.namespace, *keys])
        return np.random.default_rng(np.random.SeedSequence(int(sha256(name.encode()).hexdigest(), 16)))

    def _checkpoint(self, now=None):
        if self.deadline is not None:
            start, cap_ms = self.deadline
            elapsed = (perf_counter() if now is None else now) - start
            if 1000 * elapsed >= cap_ms:
                raise _DeadlineExceeded(elapsed)

    def _paths(self, rows, shocks, zeta):
        self._checkpoint()
        result = simulate_batch(self.instance, self.pool.modes[rows], shocks, zeta=zeta) / self.pool.D
        self.path_count += result.size
        self._checkpoint()
        return result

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
            rest = np.setdiff1d(np.arange(len(self.pool.modes)), self.menu)
            order = np.r_[rng.permutation(self.menu), rng.permutation(rest)]
        sites = order[:budget // rt]
        y = self._independent("balanced" if balanced else "target", regime, sites, rt,
                              *REGIMES[regime])
        if y.size != budget:
            raise ValueError("incomplete target budget")
        return sites, y

    def validate_penalties(self):
        tune = self._stream(TUNE_NAMESPACE)
        tune._prepare_regression()
        losses = []
        for regime in self.regimes:
            rows, y = tune.target(regime, 0, self.full_rt)
            losses.append(controls.validation_losses(tune.X, y, tune.offset, rows))
        return dict(losses=_average(losses), namespace=TUNE_NAMESPACE, calls=tune.path_count)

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
            self._checkpoint()
        pred = variance_predictions(self.design, archive, rows, y, self.menu, methods, cold_fit,
                                    self._checkpoint)
        decisions = {}
        for method, estimates in pred.items():
            self._checkpoint()
            score = controls.calibrate(y, *mean, *estimates)
            self._checkpoint()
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

    def _timed_primary(self, regime, bs, cap_ms=None):
        """Replay from fresh feature and kernel setup through finalist ranking.

        Check the clock at simulation and fitting boundaries. A numerical
        kernel can finish late, but a late result can never enter the contrast.
        """
        start = perf_counter()
        trial = self._stream()
        if cap_ms is not None:
            trial.deadline = start, cap_ms
        # A validated disk load is allowed, but the untimed study's in-memory
        # regression matrix, whitening and cold Gram must never be reused.
        trial._prepare_primary()
        setup_end = perf_counter()
        try:
            trial._checkpoint(setup_end)
            tasks = trial.source_tasks(bs, INVARIANT[bs])
            archive = transfer.fit_source_archive(trial.design, tasks, diagnostics=False)
            trial._checkpoint()
            rows, y = trial.target(regime, bs, trial.primary_rt)
            trial._checkpoint()
            primary = trial._fit(regime, rows, y, archive, [transfer.PRIMARY])[transfer.PRIMARY]
            end = perf_counter()
            trial._checkpoint(end)
            elapsed = end - start
            if trial.path_count != primary["calls"] or primary["calls"] != 4096:
                raise ValueError("incomplete primary timing budget")
        except _DeadlineExceeded as exc:
            primary = dict(choice=self.nominal, calls=trial.path_count, fallback=True)
            elapsed = exc.elapsed_seconds
        return dict(primary, paid_calls=trial.path_count, elapsed_seconds=elapsed,
                    elapsed_ms=1000 * elapsed, cap_ms=cap_ms,
                    valid_elapsed_ms=None if primary["fallback"] else 1000 * elapsed,
                    primary_specific_setup_ms=1000 * (setup_end - start))

    def _prepare_regression(self):
        self.X = controls.features(self.instance, self.pool)
        self.offset = self.pool.nominal / self.pool.D

    def _prepare_primary(self):
        self._prepare_regression()
        self.design = transfer.build_design(self.pool.modes, cache_dir=self.cache_dir, smoke=self.smoke)

    def calibrate_timing(self, penalties):
        """Warm up once, then sample every development regime and share separately."""
        self.penalties = penalties
        warmup = self._stream(TIMING_NAMESPACE, "warmup")._timed_primary(0, self.budgets[0])
        trials = [self._stream(TIMING_NAMESPACE, regime, bs)._timed_primary(regime, bs)
                  for regime in self.regimes for bs in self.budgets]
        return dict(namespace=TIMING_NAMESPACE, warmup_calls=warmup["calls"],
                    calls=sum(r["calls"] for r in trials), preprocessing_seconds=self.preprocess,
                    common_preprocessing_ms=1000 * self.preprocess,
                    primary_specific_setup_ms=[r["primary_specific_setup_ms"] for r in trials],
                    primary_ms=[r["elapsed_ms"] for r in trials])

    def _timed(self, regime, bs):
        """Both warmed policies receive the same precommitted wall-clock allowance."""
        order = timed_order(self.pool.template_sha256, self.seed, regime, bs)
        results = {}
        for name in order:
            if name == "TimedPrimary":
                results[name] = self._timed_primary(regime, bs, self.timing_cap_ms)
            else:
                start = perf_counter()
                draw = self.paired(regime, "wall", bs)
                timing = {}
                outcome = controls.timed_race(draw, self.timing_cap_ms / 1000,
                                              self.nominal, start=start, timing=timing)
                elapsed = perf_counter() - start
                valid = timing["result_seconds"]
                results[name] = dict(self._race(outcome), paid_calls=outcome[1],
                                     elapsed_seconds=elapsed, **timing,
                                     cap_ms=self.timing_cap_ms, elapsed_ms=1000 * elapsed,
                                     valid_elapsed_ms=None if valid is None else 1000 * valid)
                if results[name]["fallback"] and timing["finalists_seconds"] is None:
                    results[name]["fallback_reason"] = "no_complete_first_round"
        return order, results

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
        order, timed = self._timed(regime, bs)
        policies.update(timed)
        return dict(regime=regime, bs=bs, wall_cap_ms=self.timing_cap_ms,
                    timed_order=order, policies=policies)

    def _evaluate(self, regime, decisions):
        # Truth is never passed to a fitting or choice function. A precedence
        # choice outside the menu sees the same shocks as the 64 menu actions.
        zeta, p = REGIMES[regime]
        n = 64 if self.smoke else 4096
        panel = self._paths(self.menu, draw_shocks(self.rng(ORACLE_NAMESPACE, regime), n, p), zeta)
        oracle = int(np.argmin(controls.oracle_moment(panel)))
        for decision in decisions:
            decision["policies"]["OracleMomentDiagnostic"] = dict(
                choice=oracle, calls=0, fallback=False)
        A, B = [self._paths(self.truth_rows, draw_shocks(self.rng("truth", regime, name), n, p),
                            zeta) for name in ("A", "B")]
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
            evaluated = {}
            for name, policy in locked.items():
                compare = contrast_candidate(name)
                choice = policy["choice"]
                row = self.truth_rows[choice]
                cons, ordinary = controls.paired_difference(A, B, locked[compare]["choice"], choice)
                congestion = (self.pool.nominal[row] - self.pool.cp[row]) / self.pool.D
                entry = dict(policy, paid_calls=policy["calls"], cvar=float(risk[choice]), conservative=cons,
                             ordinary=ordinary, congestion=float(congestion))
                if "unrefined" in policy:
                    entry["unrefined_cvar"] = float(risk[policy["unrefined"]])
                evaluated[name] = entry
            decision["policies"] = evaluated

    def run(self, penalties, timing_cap_ms):
        if type(timing_cap_ms) is not int or timing_cap_ms <= 0:
            raise ValueError("a locked positive integer timing_cap_ms is required")
        self.timing_cap_ms = timing_cap_ms
        self.penalties = penalties
        self._prepare_primary()
        self.balanced = controls.balanced_order(self.design.main, (3584 - 12*min(self.budgets)) //
                                                self.primary_rt)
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
        panel_size = 64 if self.smoke else 4096
        return dict(D=self.pool.D, menu=self.menu.tolist(), truth_rows=self.truth_rows.tolist(),
                    n_pool=len(self.pool.modes), n_menu=len(self.menu), truth_size=panel_size,
                    truth_panel_size=panel_size, oracle_selection_panel_size=panel_size,
                    oracle_namespace=ORACLE_NAMESPACE, timing_cap_ms=timing_cap_ms,
                    preprocessing_seconds=self.preprocess, common_preprocessing_ms=1000 * self.preprocess,
                    aliasing=self.design.diagnostics,
                    archives={f"{bs}_{rs}": arc.diagnostics for (bs, rs), arc in archives.items()},
                    decisions=decisions)
