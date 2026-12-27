"""Financial replay contract and independent whole-replay checkpoints.

G1 uses delayed, advance_H4 and advance_H64 plus their timed counterparts.
Only the planned futility look can stop development early. No result here
can release confirmation.
"""
from __future__ import annotations

from importlib import import_module
import json
from numbers import Real

import numpy as np
from scipy.stats import t

from . import data_custodian as data
from .adapter import TrackEvaluator
from .g0_audit import code_hashes, digest
from .checkpoints import checkpoint, write_json
from .inference import G2_MARGINS, SECONDARY, summarize
from .planning import BUDGETS, DIRECT, HORIZONS, H0, source_canary


def require_g0(path):
    if not path.is_file():
        raise RuntimeError("Run --stage g0 before loading any development inputs")
    audit = json.loads(path.read_text())
    if (not audit["eligible_for_dev"] or not audit["passed"]
            or not audit["validation"]["passed"] or not all(audit["checks"].values())):
        raise RuntimeError("Development blocked by the source-only G0 screen")
    manifest = audit["manifest"]
    if (audit["manifest_sha256"] != digest(manifest) or manifest["data"]["synthetic"]
            or manifest["code"] != code_hashes()
            or digest(audit["validation"]) != manifest["validation_sha256"]
            or audit["validation"]["vol_filter"] != data.VOL_FILTER
            or audit["summary"]["trailing_vol_q75"] != manifest["trailing_vol_q75"]):
        raise RuntimeError("G0 snapshot or implementation changed")
    return audit


def resolve_runner(entry):
    module, sep, name = entry.partition(":")
    if not sep or module.split(".")[0] != "metaprior_sivar":
        raise ValueError("Specify a metaprior_sivar module:function")
    try:
        runner = getattr(import_module(module), name)
    except (ImportError, AttributeError) as err:
        raise RuntimeError(f"Shared SIVAR runner unavailable ({entry}). "
                           "Merge the shared package or specify --sivar-runner.") from err
    if not callable(runner):
        raise ValueError("Shared replay entry point is not callable")
    return runner


def _required_cells():
    gates, curve = set(), set()
    for h in HORIZONS:
        methods = ("nominal", *DIRECT) + (("persistent",) if h == H0 else ())
        access = "delayed" if h == np.inf else f"advance_H{h}"
        for budget in BUDGETS:
            curve.update(f"H{h}/{budget}/{m}" for m in methods)
            if h in (H0, 64, np.inf):
                gates.update(f"{access}/{budget}/{m}" for m in methods)
                gates.update(f"timed_{access}/{budget}/{m}" for m in (*methods, "batched"))
    return gates, curve


G1, CURVE = _required_cells()
G2 = set(G2_MARGINS).union(SECONDARY)
G3 = {f"{b}/{s}" for b in BUDGETS for s in ("high_vol", "double_cost", "maint_25", "permuted")}


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x)


def _validated_gains(result):
    """Reject missing or nonfinite comparisons before publishing a checkpoint."""
    for family, keys in (("g1", G1), ("g2", G2), ("horizon", CURVE)):
        minus = result.get(f"{family}_gains_bp", {})
        ordinary = result.get(f"{family}_ordinary_bp", {})
        if set(minus) != keys or set(ordinary) != keys:
            raise ValueError(f"Incomplete {family.upper()} method, budget or timing cells")
        if any(not _finite(minus[k]) or not _finite(ordinary[k])
               or minus[k] > ordinary[k] for k in keys):
            raise ValueError(f"Invalid {family.upper()} paired gains")
    risks = result.get("horizon_risks_bp", {})
    if set(risks) != CURVE or any(
            len(pair) != 2 or not all(map(_finite, pair)) for pair in risks.values()):
        raise ValueError("Incomplete horizon risk pairs")
    timeouts = result.get("timeouts", {})
    if set(timeouts) != {"128", "256"} or any(
            not _finite(v) or not 0 <= v <= 1 for v in timeouts.values()):
        raise ValueError("Invalid timeout rates")
    if set(result.get("g3", {})) != G3:
        raise ValueError("Incomplete G3 battery")
    for key, cell in result["g3"].items():
        n = cell.get("origins")
        if (type(n) is not int or n < 0 or not isinstance(cell.get("catastrophe"), bool)
                or not n and (not key.endswith("/high_vol") or cell["catastrophe"])):
            raise ValueError("Invalid G3 origin count or event")
        for field in ("harm_bp", "net_return_harm_bp", "worst_harm_bp", "worst_ordinary_harm_bp"):
            if field not in cell or (not _finite(cell[field]) if n else cell[field] is not None):
                raise ValueError("Invalid G3 stress summary")
    return result["g1_gains_bp"]


def _contrast_limits(records):
    """The first 16 inform G1 futility only. Never declare early success."""
    n = len(records)
    if n not in (16, 80):
        raise ValueError("Expected 16 or 80 complete replays")
    gains = [_validated_gains(row) for row in records]
    if n == 80:
        return summarize(records)
    quantile = t.ppf(.99, n - 1)
    limits = {}
    for key in sorted(G1):
        x = np.array([row[key] for row in gains], dtype=float)
        margin = 6.25 if "delayed" in key.split("/")[0] else 5.
        bound = x.mean() + quantile * x.std(ddof=1) / np.sqrt(n)
        limits[key] = dict(mean_bp=float(x.mean()), margin_bp=margin,
                           bound_bp=float(bound) if np.ptp(x) else None)
    stop = any(v["bound_bp"] is not None and v["bound_bp"] < v["margin_bp"]
               for v in limits.values())
    return dict(replays=n, upper_99=limits, stop_for_futility=stop)


def run_shard(root, stage, shard_index, num_shards, run_id, replay):
    """Resume by independent replay ID, preserving the first 16 in the 80."""
    if stage not in ("futility16", "dev80") or not 0 <= shard_index < num_shards:
        raise ValueError("Expected a valid development stage and zero-based shard")
    root.mkdir(parents=True, exist_ok=True)

    def filename(i):
        return root / f"replay-{i:02d}.json"

    def read(i):
        row = json.loads(filename(i).read_text())
        if row["run_id"] != run_id or row["replay"] != i:
            raise RuntimeError("Incompatible replay checkpoint")
        result = row["result"]
        # Keep full ledgers on disk. Only portfolio and year summaries enter inference.
        result.pop("origins", None)
        _validated_gains(result)
        return result

    n = 16 if stage == "futility16" else 80
    if n == 80:
        if not all(filename(i).is_file() for i in range(16)):
            raise RuntimeError("Finish futility16 first")
        if _contrast_limits([read(i) for i in range(16)])["stop_for_futility"]:
            raise RuntimeError("Development stopped at the 16-replay futility look")

    def compute(i):
        result = replay(i)
        _validated_gains(result)
        return dict(run_id=run_id, replay=i, result=result)

    for i in range(shard_index, n, num_shards):
        checkpoint(filename(i), lambda i=i: compute(i))
        read(i)
    available = sum(filename(i).is_file() for i in range(n))
    if available < n:
        return dict(completed=available, required=n)
    report = _contrast_limits([read(i) for i in range(n)])
    write_json(root / f"{stage}.json", report)
    return report


def run_development(args, output):
    report = require_g0(output / "g0.json")
    runner = resolve_runner(args.sivar_runner)
    run_id = digest([report["manifest_sha256"], args.sivar_runner])
    panel = data.load_panel(args.data_dir, end_year=2017)
    if panel.metadata["archives"] != report["manifest"]["data"]["archives"]:
        raise RuntimeError("French archive vintage differs from G0")
    builder = TrackEvaluator(panel)
    if builder.reference.digest != report["manifest"]["reference_sha256"]:
        raise RuntimeError("Frozen feature reference differs from G0")
    source, dev = (tuple(builder.context(o) for o in data.origins(panel, split))
                   for split in ("source", "dev"))

    def replay(i):
        return runner(replay=i, source_contexts=source, dev_contexts=dev,
                      evaluator=TrackEvaluator(panel, replay=i), g0_report=report)

    return run_shard(output / run_id, args.stage, args.shard_index, args.num_shards,
                     run_id, replay)


def run_smoke(entry, output):
    """One synthetic replay including all cells. Never write a development checkpoint."""
    runner = resolve_runner(entry)
    run_id = digest(["synthetic-smoke", code_hashes(), entry, np.__version__])
    path = output / "smoke" / run_id / "replay-00.json"
    resumed = True

    def compute():
        nonlocal resumed
        resumed = False
        panel = data.synthetic_panel()
        ev = TrackEvaluator(panel)
        origins = data.origins(panel, "source")
        source = tuple(ev.context(o) for o in origins)
        threshold = float(np.quantile([ev.trailing_vol(c) for c in source], .75))
        # Exercise the nonempty stress battery on the first eligible fixture.
        targets = (ev.context(o) for o in data.origins(panel, "dev"))
        target = next(c for c in targets if ev.trailing_vol(c) >= threshold)
        clock = source_canary(panel, origins[0], ev.baskets, ev.reference)
        report = dict(manifest=dict(data=panel.metadata, clock=clock),
                      summary=dict(trailing_vol_q75=threshold), eligible_for_dev=False)
        result = runner(replay=0, source_contexts=source, dev_contexts=(target,),
                        evaluator=ev, g0_report=report)
        _validated_gains(result)
        return dict(run_id=run_id, replay=0, result=result, fixture=report)

    row = checkpoint(path, compute)
    result = row["result"]
    if row["run_id"] != run_id or row["replay"] != 0 or not result["synthetic"]:
        raise RuntimeError("Incompatible synthetic checkpoint")
    _validated_gains(result)
    return dict(checkpoint=str(path), resumed=resumed, synthetic=True, eligible_for_dev=False,
                archive_calls=result["archive_calls"], truth_calls=result["truth_calls"],
                g1_cells=len(result["g1_gains_bp"]), g2_gains_bp=result["g2_gains_bp"],
                g3=result["g3"], confirmation="sealed")
