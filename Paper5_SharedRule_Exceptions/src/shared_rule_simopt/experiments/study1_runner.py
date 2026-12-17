"""Single-worker Study 1 runner. Use scheduleurm for campaigns.

Use --mode dev to freeze one selector file per public design. Run study1_cluster
verify-dev --write-manifest before evaluation with the same --tuning-dir
and --unlock-eval. Dry runs can exercise the arms with explicitly marked
defaults before development is complete.
One process owns a cell at a time. A larger root limit extends its ledger.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import copy
from dataclasses import asdict, replace
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import fcntl
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
import inspect
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
from time import perf_counter, process_time

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from shared_rule_simopt.baselines import study1_baselines as controls
from shared_rule_simopt.discovery import two_stage_solver as frozen
from shared_rule_simopt.experiments import study1_prereg as prereg
from shared_rule_simopt.experiments.study1_prereg import (
    ALPHA_F, CELL_DIGEST, DELTA, DEV_NAMESPACE, DRY_NAMESPACE, EVAL_NAMESPACE,
    SeedChannel, generate_study1_cells, generate_world, make_library,
)
from shared_rule_simopt.theory.certificates import linear_bet_drift_enclosure

BASE_COMMIT = "2c12781512fbaa117dd7d416bd930e8d6141415d"
NAMESPACES = {"dev": DEV_NAMESPACE, "dry": DRY_NAMESPACE, "eval": EVAL_NAMESPACE}
FREEZE_MANIFEST = "dev_freeze_manifest.json"
V1 = "TwoStageExceptionSolver-v1"
ANALYTICAL_STATUS = "analytically_nonterminating"
ANALYTICAL_FIELDS = ("status", "analytical_expected_risk", "reason", "delta_nominal",
                     "delta_true_min", "delta_crit_lower_bound", "drift_certificate")
TUNABLE = (controls.BestDevFixed, controls.PooledPlusLocalOverride,
           controls.ContextualRS, controls.TunedCUSUM)
VECTOR = (controls.panel_e_independent_llr, controls.panel_e_joint_hoeffding,
          controls.panel_e_joint_llr_freeze, controls.panel_e_menu_choice)


def _json_value(value):
    if isinstance(value, Q):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unsupported record value {type(value)}")


def _encode(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), default=_json_value,
                      allow_nan=False).encode()


def _digest(record):
    return sha256(_encode(record)).hexdigest()


def _save(path, record):
    content = _encode(record) + b"\n"
    if path.exists() and path.read_bytes() == content:
        return
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _v1(cell):
    return frozen.TwoStageExceptionSolver(make_library(cell), DELTA, cell["r"],
                                         Q(cell["x"]), ALPHA_F)


BRANCHES = {"A": ("decline", "fit", "sweep"), "B": ("decline", "fit", "sweep"),
            "F": ("admit", "bypass")}


def design_branch(cell):
    """The public gate is invariant to coordinate relabeling and needs no world."""
    if cell["panel"] not in BRANCHES:
        return None
    solver = _v1(cell)
    if cell["panel"] == "F":
        covered, width = (cell["M"], 4) if cell["cover"] == "full" else (48, 3)
        groups = [range(i, i + width) for i in range(0, covered, width)]
        gamma = Q(cell["gamma"])
        plan = frozen.CovariateGuardLocalizer(groups, gamma).plan(solver)
        if cell["cover"] == "partial":
            assert plan.max_tests == 13 and plan.blocks_per_test == (
                121 if gamma == Q(1, 2) else 753
            )
        return "admit" if plan.admissible else "bypass"
    plan = solver.plan
    return "decline" if not plan.sample else "fit" if plan.sweep is None else "sweep"


def verify_branch_counts():
    counts = {panel: [0] * len(labels) for panel, labels in BRANCHES.items()}
    for cell in generate_study1_cells():
        panel = cell["panel"]
        if panel in counts:
            counts[panel][BRANCHES[panel].index(design_branch(cell))] += 1
    result = {k: tuple(v) for k, v in counts.items()}
    if result != {"A": (8, 24, 16), "B": (2, 22, 12), "F": (11, 7)}:
        raise AssertionError(f"Frozen v1 branch mismatch {result}")
    return result


def tuning_cells(cell):
    """Use the public design and the preregistered transfer rules only."""
    panel = cell["panel"]
    if panel in "EG":
        return ()
    x, m = Q(cell["x"]), cell["M"]
    if panel == "D" and cell["noise"] == "near":
        return tuple(c for c in generate_study1_cells()
                     if c.get("noise") == "near" and c["flips"] == 0)
    if panel == "D" and x in (Q(63, 64) * m**2, Q(65, 64) * m**2):
        x = Q(m**2)
    source = "B" if panel == "B" else "A"
    rows = tuple(c for c in generate_study1_cells()
                 if c["panel"] == source and c["M"] == m and Q(c["x"]) == x
                 and all(c[k] == cell[k] for k in ("K", "geometry", "r")))
    if len(rows) != 2 or [c["flips"] for c in rows] != [0, cell["r"]]:
        raise ValueError("Missing matched development strata")
    return rows


def _dev_sources():
    """Map each development owner to its ordered strata, including transfers."""
    sources = {}
    for cell in generate_study1_cells():
        source = tuning_cells(cell)
        if bool(source) != (cell["panel"] in "ABCDF"):
            raise ValueError(f"Unexpected tuning coverage for {cell['id']}")
        if source:
            owner = source[0]["id"]
            if sources.setdefault(owner, source) != source:
                raise ValueError(f"Conflicting development strata for {owner}")
    if len(sources) != 43:
        raise ValueError(f"Expected 43 development designs, found {len(sources)}")
    return sources


class FreezeError(ValueError):
    """The evaluation inputs do not match a verified development freeze."""


def _freeze_digest(owners, hashes):
    return _digest([sorted(owners.items()), CELL_DIGEST, hashes])


def _read_freeze_manifest(path, hashes):
    try:
        manifest = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise FreezeError(f"Cannot read development freeze manifest {path}: {exc}") from exc
    if (not isinstance(manifest, dict) or manifest.get("matrix_digest") != CELL_DIGEST
            or manifest.get("hashes") != hashes):
        raise FreezeError(f"Development freeze matrix or hashes mismatch in {path}")
    owners = manifest.get("owners")
    if (not isinstance(owners, dict) or type(manifest.get("count")) is not int
            or manifest["count"] != len(owners) or owners.keys() != _dev_sources().keys()
            or manifest.get("owner_ids", owners) != owners
            or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)
                   for v in owners.values())):
        raise FreezeError(f"Invalid development freeze owners in {path}")
    if manifest.get("freeze_digest") != _freeze_digest(owners, hashes):
        raise FreezeError(f"Invalid freeze_digest in {path}")
    return manifest


def _dev_stratum(cell):
    # Stream roots individually, including the large near-collision fit.
    for i in range(64):
        seed = SeedChannel(DEV_NAMESPACE, cell["id"], i)
        yield generate_world(cell, seed), seed


def _tunable_classes(source):
    plan = _v1(source[0]).plan
    cusum = source[0]["panel"] == "A" and plan.sample and plan.sweep is not None
    return tuple(cls for cls in TUNABLE if cls is not controls.TunedCUSUM or cusum)


def _tuning_design(source):
    """Candidate grids depend only on public inputs, before coordinate relabeling."""
    cell = source[0]
    return prereg.PublicDesign(cell["M"], make_library(cell), cell["r"], Q(cell["x"]))


def _tune(source, dry):
    configs, reports = {}, {}
    for cls in _tunable_classes(source):
        if dry and cls is not controls.BestDevFixed:
            configs[cls.__name__] = asdict(cls())
            continue
        report = {}
        wall, cpu = perf_counter(), process_time()
        winner = cls.tune_on_dev((_dev_stratum(c) for c in source), report=report)
        report.update(wall_seconds=perf_counter() - wall, cpu_seconds=process_time() - cpu)
        configs[cls.__name__] = asdict(winner)
        reports[cls.__name__] = report
    return configs, reports


def _tuning_target(source, directory, hashes):
    key = dict(source=[c["id"] for c in source], namespace=DEV_NAMESPACE,
               roots_per_stratum=64, matrix=CELL_DIGEST, hashes=hashes)
    return directory / (source[0]["id"] + ".tuning.json"), key


def _validate_tuning(path, key, saved):
    if (not isinstance(saved, dict) or saved.get("key") != key
            or not isinstance(saved.get("configs"), dict)
            or not isinstance(saved.get("reports"), dict)
            or saved.get("id") != _digest([key, saved["configs"], saved["reports"]])):
        raise ValueError(f"Stale or mismatched tuning file {path}")
    cells = {c["id"]: c for c in generate_study1_cells()}
    source = tuple(cells[k] for k in key["source"])
    classes = _tunable_classes(source)
    expected = {cls.__name__ for cls in classes}
    if saved["configs"].keys() != expected or saved["reports"].keys() != expected:
        raise ValueError(f"Incomplete or unexpected development selectors in {path}")
    design = _tuning_design(source)
    for cls in classes:
        name = cls.__name__
        report = saved["reports"][name]
        grid = cls.grid(design)
        if (not isinstance(report, dict) or report.get("roots") != [64] * len(source)
                or not all(type(n) is int for n in report["roots"])
                or not isinstance(report.get("candidates"), dict)
                or report["candidates"].keys() != {repr(c) for c in grid}):
            raise ValueError(f"Invalid development roots or grid for {name} in {path}")

        def ranking(candidate):
            row = report["candidates"][repr(candidate)]
            try:
                risk, blocks = Q(row["mean_risk"]), Q(row["mean_blocks"])
                if risk < 0 or blocks < 0:
                    raise ValueError("Negative candidate mean")
            except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
                raise ValueError(f"Invalid candidate means for {name} in {path}") from exc
            return risk, blocks, repr(candidate)

        winner = min(grid, key=ranking)
        if (report.get("winner") != repr(winner)
                or _encode(saved["configs"][name]) != _encode(asdict(winner))):
            raise ValueError(f"Inconsistent development winner for {name} in {path}")


def _read_tuning(path, key):
    saved = json.loads(path.read_bytes())
    _validate_tuning(path, key, saved)
    return saved


def _configuration(cell, mode, directory, hashes, *, freeze=None):
    source = tuning_cells(cell)
    if not source:
        return {}, None
    path, key = _tuning_target(source, directory, hashes)
    if path.exists():
        saved = _read_tuning(path, key)
        if freeze is not None and saved["id"] != freeze["owners"][source[0]["id"]]:
            raise FreezeError(f"Development freeze mismatch for {source[0]['id']} in {path}")
        return saved["configs"], saved["id"]
    if mode == "eval":
        raise FreezeError(f"Missing frozen development choices {path}")
    if mode == "dry":
        configs, _ = _tune(source, dry=True)
        return configs, "dry-defaults-" + _digest(configs)
    directory.mkdir(parents=True, exist_ok=True)
    # Parallel workers handling the matched pair must share one freeze.
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return _configuration(cell, mode, directory, hashes)
        configs, reports = _tune(source, dry=False)
        identifier = _digest([key, configs, reports])
        saved = dict(key=key, configs=configs, reports=reports, id=identifier)
        _validate_tuning(path, key, saved)
        _save(path, saved)
        return configs, identifier


def _eval_selections(cells, directory, hashes, freeze_manifest):
    """Check the whole selection before dispatch or access to any evaluation seed."""
    freeze = None
    if any(c["panel"] in "ABCDF" for c in cells):
        freeze = _read_freeze_manifest(freeze_manifest or directory / FREEZE_MANIFEST, hashes)
    locked = {c["id"]: _configuration(c, "eval", directory, hashes, freeze=freeze) for c in cells}
    return locked, freeze["freeze_digest"] if freeze else None


def _optional_solvers():
    module = import_module("shared_rule_simopt.discovery.two_stage_solver")
    return {name: getattr(module, name, None)
            for name in ("DirectBinaryMinimax", "TwoStageGapTilt")}


def _staged(solver, tape, rng, guard=None):
    """Preserve the actual v1 implementation and isolate stages at its callback."""
    plan = solver.plan
    budget = plan.fit_blocks
    guarded = guard is not None and guard.plan(solver).admissible
    stage = "fallback" if guarded else "post_fit"

    def observe(j):
        nonlocal budget
        budget -= 1
        return tape.scalar(j, "scalar" if budget >= 0 else stage)

    kwargs = {} if guard is None else dict(localizer=guard, group_probe=tape.group_probe)
    result = solver.solve(observe, rng=rng, **kwargs)
    sweep = plan.sweep
    info = dict(actions=result.actions, fitted=result.fitted, blocks=result.blocks,
                fit_visits=result.fit_visits, sweep_visits=result.sweep_visits,
                branch="decline" if not plan.sample else "fit" if sweep is None else "sweep",
                first_crossing=result.sweep_visits if any(result.sweep_visits) else None,
                fallback_reason=None, auxiliary=getattr(solver, "auxiliary", False))
    if result.guard:
        report = result.guard
        fallback = report.plan.admissible and report.flips is None
        info.update(guard=asdict(report), fallback_reason=report.status if fallback else None,
                    fallback_blocks=sum(result.sweep_visits) if fallback else 0,
                    cap_breach=report.status == "TEST_CAP", outside=report.status == "OUTSIDE",
                    bypassed=report.status == "BYPASSED")
        if fallback:
            sweep = solver._sweep_plan(plan.y, ALPHA_F / 2)
    info["levels"] = dict(change=sweep.a0, keep=sweep.b0) if sweep else {}
    return info


def _economic_arms(cell, design, seed, configs, extra):
    """Bind public inputs only. Every copy of a v1 fit receives identical routing."""
    d = design
    args = (d.prototypes, DELTA, d.r, d.x, ALPHA_F)
    v1 = frozen.TwoStageExceptionSolver(*args)
    fit_only = copy(v1)
    fit_only.plan = replace(v1.plan, sweep=None)
    clean = frozen.TwoStageExceptionSolver(d.prototypes, DELTA, 0, d.x, ALPHA_F)
    arms = {}

    def register(policy, name=None, routing=None):
        name = name or type(policy).__name__
        arms[name] = lambda tape: policy.solve(d, tape, seed.private(routing or name))

    def stage(name, solver, guard=None):
        arms[name] = lambda tape: _staged(solver, tape, seed.private(V1), guard)

    register(controls.ZeroSampleFirst())
    register(controls.ZeroSampleFair())
    register(controls.DirectAdaptiveRaceCRN())
    register(controls.DirectAdaptiveRaceCRN(True), "DirectAdaptiveRaceCRN-unrounded")
    for cls in TUNABLE:
        if cls is controls.TunedCUSUM:
            if cell["panel"] in "AC" and v1.plan.sample and v1.plan.sweep:
                register(cls(**configs[cls.__name__]), routing=V1)
        else:
            register(cls(**configs[cls.__name__]))
    stage(V1, v1)
    stage("CleanOnly", clean)
    stage("FitOnly", fit_only)
    direct = extra["DirectBinaryMinimax"]
    if direct:
        def minimax(tape):
            solver = direct(d.M, DELTA, d.x)
            result = solver.solve(tape.scalar, rng=seed.private("DirectBinaryMinimax"))
            return dict(actions=result.actions, fitted=None, blocks=result.blocks,
                        levels=dict(h=solver.h), first_crossing=result.sweep_visits)
        arms["DirectBinaryMinimax"] = minimax
    tilt = extra["TwoStageGapTilt"]
    if tilt:
        stage("TwoStageGapTilt", tilt(*args))
        if cell["panel"] == "A" and d.x == d.M**3:
            stage("TiltLevelsLinear", tilt(*args, evidence_scheme="linear"))
            stage("V1LevelsExponential", tilt(*args, level_scheme="v1"))
        if d.M == 64 and ((cell["panel"] == "A" and v1.plan.y == 1) or
                          (cell["panel"] == "D" and v1.plan.y in (Q(63, 64), Q(65, 64)))):
            stage("ForcedFitOnly", tilt(*args, force_mode="fit_only"))
            stage("ForcedInspection", tilt(*args, force_mode="inspect"))

    menu = {}
    if d.cells:
        # Both trees are admissible on the same arbitrary-set presence menu.
        original = frozen.CovariateGuardLocalizer(d.cells, d.gamma)
        random = controls.RandomPartitionLocalizer(d.cells, d.gamma,
                                                  seed.private("RandomPartitionLocalizer"))
        menu = dict(public_tree=original.cells, randomized_tree=random.cells)
        stage("CovariateGuardLocalizer", v1, original)
        stage("RandomPartitionLocalizer", v1, random)
        stage("SingletonPresenceSweep", v1, controls.SingletonPresenceSweep(d.cells, d.gamma))
        stage("SingletonPresenceSweep-always", v1,
              controls.SingletonPresenceSweep(d.cells, d.gamma, always_attempt=True))
    return arms, menu


def _charges(tape):
    scalar, group, joint = tape.visits, tape.group_visits, tape.joint_draws
    observed = sum(map(sum, scalar.values())) + sum(group.values()) + joint
    if tape.blocks != observed:
        raise ArithmeticError("Inconsistent physical observation ledger")
    return dict(blocks=observed, visits=scalar, group_visits=group, joint_draws=joint)


def _score(world, result, tape):
    charges = _charges(tape)
    n = charges["blocks"]
    if result.get("blocks", n) != n:
        raise ArithmeticError("Policy charges disagree with the observation tape")
    result.update(charges)
    actions = result["actions"]
    if any(a not in (-1, 1) for a in actions):
        raise ValueError("The policy must recommend a sign at every coordinate")
    mistakes = sum(a != b for a, b in zip(actions, world.theta, strict=True))
    result["mistakes"] = mistakes
    if world.public.price is not None:
        result["family_error"] = bool(mistakes)
        physical = n + (world.public.M - 1) * tape.joint_draws
        if result["cost"] != n + (world.public.price - 1) * tape.joint_draws:
            raise ArithmeticError("Inconsistent vector menu charges")
    else:
        physical = 2 * n if world.law.startswith("pair") else n
        terminal = world.terminal_loss(actions)
        sampling = n * DELTA**2
        fitted = result.get("fitted")
        result.update(sampling_cost=float(sampling), terminal_loss=float(terminal),
                      risk=float(sampling + terminal), fit_correct=None,
                      false_changes=None, misses=None)
        if fitted is not None:
            result["fit_correct"] = fitted == world.public.prototypes[world.prototype_index]
            result["false_changes"] = sum(f == t and a != f
                                          for a, f, t in zip(actions, fitted, world.theta))
            result["misses"] = mistakes - result["false_changes"]
        if "guard" in result:
            result["accepted_mistake"] = result["guard"]["flips"] is not None and mistakes > 0
    result["physical_observations"] = physical


def _analytical_v1(tuning_id):
    """Study 1 v1.1. Certify the weak binary coordinate before omitting the path."""
    weak = Q(1, 20)
    bounds = linear_bet_drift_enclosure(DELTA, weak)
    if not bounds["both_barriers_negative_drift"]:
        raise ArithmeticError("Cannot certify negative drift at both v1 barriers")
    # Preserve enclosure when shortening exact endpoints for every root ledger.
    contexts = (Context(prec=16, rounding=ROUND_FLOOR), Context(prec=16, rounding=ROUND_CEILING))
    certificate = {"both_barriers_negative_drift": True}
    for key in ("log_drift_plus", "log_drift_minus", "delta_crit"):
        certificate[key] = [str(ctx.divide(q.numerator, q.denominator))
                            for ctx, q in zip(contexts, bounds[key], strict=True)]
    return dict(status=ANALYTICAL_STATUS, policy=V1, tuning_id=tuning_id, auxiliary=False,
                blocks=None, risk=None, sampling_cost=None, terminal_loss=None,
                cpu_seconds=0.0, wall_seconds=0.0, analytical_expected_risk="inf",
                reason="fixed_linear_bet_negative_drift_both_barriers",
                delta_nominal=DELTA, delta_true_min=weak,
                delta_crit_lower_bound=certificate["delta_crit"][0], drift_certificate=certificate)


def _run_root(cell, seed, configs, extra, record):
    panel = cell["panel"]
    if panel == "G":
        test = cell["test"]
        record.update(public={"test": test, "alpha_f": ALPHA_F}, sealed={})
        world = None
        arms = {test: lambda _: controls.run_panel_g(test, seed.private("panel_g"))}
    else:
        world = generate_world(cell, seed)
        design = world.public
        record.update(public=dict(**asdict(design), delta=DELTA, alpha_f=ALPHA_F),
                      sealed=dict(theta=world.theta, prototype_index=world.prototype_index,
                                  mask=world.mask, inverse=world.inverse, gaps=world.gaps,
                                  amplitudes=world.amplitudes, law=world.law,
                                  equal_gap=world.law != "unequal",
                                  within_radius=len(world.mask) <= design.r if panel != "E" else None))
        if panel == "E":
            arms = {fn.__name__: lambda tape, f=fn: f(design, tape, seed.private(f.__name__))
                    for fn in VECTOR}
        else:
            arms, menu = _economic_arms(cell, design, seed, configs, extra)
            if menu:
                record["public"]["presence_menu"] = menu
    names = list(arms)
    offset = seed.root_id % len(names)
    record["method_order"] = names[offset:] + names[:offset]
    for name in record["method_order"]:
        if name == V1 and panel == "D" and cell.get("noise") == "unequal":
            record["methods"][name] = _analytical_v1(record["tuning_id"])
            continue
        tape = world.tape() if world else None
        wall, cpu = perf_counter(), process_time()
        try:
            result = arms[name](tape)
            result.update(wall_seconds=perf_counter() - wall, cpu_seconds=process_time() - cpu)
            if world:
                _score(world, result, tape)
        except Exception as exc:
            record["methods"][name] = dict(status="failed", failure=repr(exc),
                                           wall_seconds=perf_counter() - wall,
                                           cpu_seconds=process_time() - cpu,
                                           **(_charges(tape) if tape else {}))
            raise
        result.setdefault("levels", {})
        result.setdefault("first_crossing", None)
        result.update(status="complete", policy=name, tuning_id=record["tuning_id"])
        record["methods"][name] = result
    record["status"] = "complete"


@lru_cache(maxsize=256)
def _upper(k, n, tail=Q(1, 80)):
    """Conservative one-sided CP limit, including interior rational tails.

    A grid point becomes the upper bracket only if an upward-rounded
    binomial CDF is at most the exact target. All terms are nonnegative.
    """
    if not (0 <= k <= n and n > 0 and 0 < tail < 1):
        raise ValueError("Invalid binomial counts or error probability")
    if k == n:
        return 1.0
    lo, hi = 0, 1 << 53
    with localcontext(Context(prec=64, rounding=ROUND_CEILING)):
        while hi - lo > 1:
            i = (lo + hi) // 2
            p = Decimal.from_float(i / (1 << 53))
            q = 1 - p
            term = total = q ** n
            odds = p / q
            for j in range(k):
                term = term * (n - j) * odds / (j + 1)
                total += term
            if total * tail.denominator <= tail.numerator:
                hi = i
            else:
                lo = i
    return hi / (1 << 53)


class _Totals:
    """Stream even the 8,192-root validation cells without retaining histories."""

    def __init__(self):
        self.roots = self.ties = 0
        self.hosts = Counter()
        self.completed = Counter()
        self.metrics = defaultdict(Counter)
        self.statuses = defaultdict(Counter)
        self.analytical = {}
        self.max_cpu_seconds = Counter()

    def observe(self, record):
        self.roots += 1
        self.hosts[record["host"]] += 1
        values = []
        for name, method in record["methods"].items():
            totals = self.metrics[name]
            if method.get("status") == "complete":
                self.completed[name] += 1
            if "cpu_seconds" in method:
                self.max_cpu_seconds[name] = max(self.max_cpu_seconds[name], method["cpu_seconds"])
            for key in ("blocks", "physical_observations", "cost", "ratio", "sampling_cost",
                        "terminal_loss", "risk", "mistakes", "false_changes", "misses",
                        "accepted_mistake", "outside", "cap_breach", "fallback_blocks",
                        "family_error", "primary_fwer", "denominator", "ties",
                        "cpu_seconds", "wall_seconds"):
                if method.get(key) is not None:
                    totals[key] += method[key]
            if "guard" in method:
                self.statuses[name][method["guard"]["status"]] += 1
            if "primary_fwer" in method:
                for k in ("invalid_uncorrected", "moment_corrected"):
                    if k in method["diagnostics"]:
                        totals[k] += method["diagnostics"][k]
            if method.get("status") == ANALYTICAL_STATUS:
                if name not in self.analytical:
                    info = {key: method[key] for key in ANALYTICAL_FIELDS}
                    self.analytical[name] = dict(info, nonterminating_roots=0)
                self.analytical[name]["nonterminating_roots"] += 1
            elif not method.get("auxiliary") and ("risk" in method or "cost" in method):
                values.append(method.get("risk", method.get("cost")))
        if values and values.count(min(values)) > 1:
            self.ties += 1

    def summarize(self):
        methods = {}
        for name, total in self.metrics.items():
            result = dict(totals=total, guard_statuses=self.statuses[name])
            if name in self.max_cpu_seconds:
                result["max_cpu_seconds"] = self.max_cpu_seconds[name]
            result["means"] = {k: v / self.roots for k, v in total.items()
                               if k not in ("denominator", "invalid_uncorrected", "moment_corrected")}
            if name in self.analytical:
                if self.analytical[name]["nonterminating_roots"] != self.roots:
                    raise ArithmeticError(f"Mixed analytical and sampled results for {name}")
                result.update(self.analytical[name])
            else:
                if self.completed[name] != self.roots:
                    raise ValueError(f"Incomplete sampled results for {name}")
                result.update(status="complete", roots=self.completed[name])
            if "primary_fwer" in total:
                if total["denominator"] != self.roots:
                    raise ArithmeticError("Lifetime FWER denominator must equal independent roots")
                upper = _upper(total["primary_fwer"], self.roots)
                result.update(upper=upper, screen_pass=upper <= 0.06 if self.roots == 8192 else None)
            if "family_error" in total:
                k = total["family_error"]
                result["family_error_ci95"] = (
                    1 - _upper(self.roots - k, self.roots, Q(1, 40)),
                    _upper(k, self.roots, Q(1, 40)),
                )
            methods[name] = result
        return dict(roots=self.roots, hosts=self.hosts, minimum_ties=self.ties, methods=methods)


def _deployed_commit(package):
    try:
        marker = (package / "DEPLOYED_COMMIT.txt").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        marker = ""
    for value in (marker, os.environ.get("PAPER5_COMMIT_SHA", "").strip()):
        if re.fullmatch(r"[0-9a-f]{40}", value):
            return value
    return "unavailable"


def _provenance_sources(extra):
    root = Path(__file__).resolve()
    files = (root, Path(controls.__file__), Path(frozen.__file__), Path(prereg.__file__),
             root.parents[1] / "theory" / "certificates.py",
             root.parents[1] / "discovery" / "_bounds.py",
             root.parents[1] / "discovery" / "e_process.py")
    policies = (*TUNABLE, controls.ZeroSampleFirst, controls.ZeroSampleFair,
                controls.DirectAdaptiveRaceCRN, frozen.TwoStageExceptionSolver,
                frozen.CovariateGuardLocalizer, controls.SingletonPresenceSweep,
                controls.RandomPartitionLocalizer, *VECTOR, controls.run_panel_g, *extra.values())
    return files, tuple(p for p in policies if p is not None)


def _provenance(extra):
    files, policies = _provenance_sources(extra)
    root = Path(__file__).resolve()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root.parent,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = _deployed_commit(root.parents[3])
    hashes = {f.name: sha256(f.read_bytes()).hexdigest() for f in files}
    methods = {p.__name__: sha256(inspect.getsource(p).encode()).hexdigest()
               for p in policies}
    return dict(base_commit=BASE_COMMIT, method_commit=commit, matrix=CELL_DIGEST,
                hashes=hashes, method_hashes=methods, python=platform.python_version(),
                numpy=np.__version__, missing_solvers=[k for k, v in extra.items() if v is None])


def _read_ledger(stream, run_id, totals):
    stream.seek(0)
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            break
        if not line.endswith(b"\n"):
            # Only an unterminated final write is recoverable automatically.
            stream.truncate(offset)
            break
        record = json.loads(line)
        checksum = record.pop("checksum")
        if (record["run_id"] != run_id or record["root_id"] != totals.roots
                or record["status"] != "complete" or checksum != _digest(record)):
            raise ValueError(f"Corrupt or incompatible root ledger at byte {offset}")
        totals.observe(record)


def _append_record(stream, record):
    stream.write(_encode(dict(record, checksum=_digest(record))) + b"\n")
    stream.flush()
    os.fsync(stream.fileno())


def _run_cell(cell, args, provenance, extra, selection):
    key, output = cell["id"], args.output_dir
    target = args.roots_override or ({"dry": 8, "dev": 64}.get(args.mode, cell["roots"]))
    configs, tuning_id = selection
    manifest = dict(cell=cell, namespace=args.namespace, mode=args.mode, tuning_id=tuning_id,
                    configs=configs, **provenance)
    if args.mode == "eval":
        manifest["freeze_digest"] = args.freeze_digest if tuning_id is not None else None
    run_id = _digest(manifest)
    summary_file = output / f"{key}.json"
    failures = output / f"{key}.failures.jsonl"
    totals = _Totals()
    with (output / f"{key}.jsonl").open("a+b") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        if summary_file.exists() and json.loads(summary_file.read_bytes())["run_id"] != run_id:
            raise ValueError(f"Refusing to mix different study runs for {key}")
        _read_ledger(ledger, run_id, totals)
        n_failed = 0
        if failures.exists():
            with failures.open("rb") as attempts:
                for line in attempts:
                    if json.loads(line)["run_id"] != run_id:
                        raise ValueError(f"Incompatible failure ledger for {key}")
                    n_failed += 1
        for i in range(totals.roots, target):
            seed = SeedChannel(args.namespace, key, i, unlock_eval=args.unlock_eval)
            record = dict(cell_id=key, root_id=i, run_id=run_id, host=socket.gethostname(),
                          namespace=args.namespace, tuning_id=tuning_id,
                          base_commit=BASE_COMMIT, method_commit=provenance["method_commit"],
                          methods={}, replay=[args.namespace, key, i])
            try:
                _run_root(cell, seed, configs, extra, record)
            except Exception as exc:
                # Preserve failed work and its charges. Retry this same key on resume.
                record.update(status="failed", failure=repr(exc))
                with failures.open("ab") as attempts:
                    _append_record(attempts, record)
                _save(summary_file, dict(run_id=run_id, **manifest, **totals.summarize(),
                                         failures=n_failed + 1, status="failed"))
                raise
            _append_record(ledger, record)
            totals.observe(record)
        _save(summary_file, dict(run_id=run_id, **manifest, **totals.summarize(),
                                 failures=n_failed, status="complete"))


def _tokens(items):
    return {token for arg in items for token in arg.split(",")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", nargs="+", help="One or more panels A through G")
    parser.add_argument("--cell-ids", nargs="+", help="Space or comma separated P5-NNN IDs")
    parser.add_argument("--roots-override", type=int)
    parser.add_argument("--mode", choices=tuple(NAMESPACES), default="dry")
    parser.add_argument("--namespace")
    parser.add_argument("--unlock-eval", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tuning-dir", type=Path, help="Shared directory of dev selections")
    parser.add_argument("--freeze-manifest", type=Path, help="Verified development freeze for evaluation")
    args = parser.parse_args(argv)
    if args.mode == "eval" and not args.unlock_eval:
        parser.error("The evaluation namespace is locked. Explicit --unlock-eval required")
    if args.namespace is None:
        args.namespace = NAMESPACES[args.mode]
    if args.namespace != NAMESPACES[args.mode]:
        parser.error("The namespace must match the selected mode")
    if args.roots_override is not None and args.roots_override <= 0:
        parser.error("The root count must be positive")
    rows = generate_study1_cells()
    panels = _tokens(args.panel or ["A,B,C,D,E,F,G"])
    ids = _tokens(args.cell_ids or [c["id"] for c in rows])
    if panels - set("ABCDEFG") or ids - {c["id"] for c in rows}:
        parser.error("Unknown panel or cell identifier")
    selected = [c for c in rows if c["id"] in ids and c["panel"] in panels]
    if not selected:
        parser.error("Empty cell selection")
    if args.mode == "eval" and any((args.roots_override or 0) > c["roots"] for c in selected):
        parser.error("The requested count exceeds the locked evaluation allocation")
    extra = _optional_solvers()
    if args.mode == "eval" and not all(extra.values()) and any(
        c["panel"] in "ABCDF" for c in selected
    ):
        parser.error("Economic evaluation requires DirectBinaryMinimax and TwoStageGapTilt")
    verify_branch_counts()
    args.tuning_dir = args.tuning_dir or args.output_dir
    provenance = _provenance(extra)
    locked = {}
    if args.mode == "eval":
        locked, args.freeze_digest = _eval_selections(
            selected, args.tuning_dir, provenance["hashes"], args.freeze_manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for cell in selected:
        selection = locked[cell["id"]] if locked else _configuration(
            cell, args.mode, args.tuning_dir, provenance["hashes"])
        _run_cell(cell, args, provenance, extra, selection)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
