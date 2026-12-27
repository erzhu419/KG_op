"""Optional shared-runner integration and whole-replay checkpoints.

A shared runner receives one independent replay, the 24 source and 28 dev
contexts, the evaluator, and the frozen G0 report. Return a JSON mapping with
g1_gains_bp mapping 'delayed/128/method', 'advance/256/method', etc. to paired
origin-average conservative gains. Prefix the access type with 'timed_' for
clock contrasts. The runner owns the methods, archive, truth and G2/G3 logs.
No result from this module can release confirmation.
"""
from __future__ import annotations

import hashlib
from importlib import import_module
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from . import data_custodian as data
from .adapter import TrackEvaluator
from .g0_audit import code_hashes, digest
from .checkpoints import checkpoint, write_json
from .planning import BUDGETS, DIRECT


def require_g0(path):
    if not path.is_file():
        raise RuntimeError("Run --stage g0 before loading any development inputs")
    audit = json.loads(path.read_text())
    if (not audit["eligible_for_dev"] or not audit["passed"]
            or not audit["validation"]["passed"] or not all(audit["checks"].values())):
        raise RuntimeError("Development blocked by the source-only G0 screen")
    manifest = audit["manifest"]
    if (audit["manifest_sha256"] != digest(manifest) or manifest["data"]["synthetic"]
            or manifest["code"] != code_hashes()):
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


def _validated_gains(result):
    gains = result.get("g1_gains_bp", {})
    required = {f"{access}/{budget}/{method}"
                for access in ("delayed", "advance", "timed_delayed", "timed_advance")
                for budget in BUDGETS for method in ("nominal", *DIRECT)}
    if not required.issubset(gains):
        raise ValueError("Incomplete G1 method, budget or timing cells")
    for name, gain in gains.items():
        fields = name.split("/")
        if (len(fields) != 3 or fields[0] not in
                ("delayed", "advance", "timed_delayed", "timed_advance")
                or fields[1] not in ("128", "256") or not fields[2]
                or not np.isscalar(gain) or not np.isfinite(gain)):
            raise ValueError("Expected a named, finite paired gain per full replay")
    return gains


def _contrast_limits(records):
    """One prespecified futility look. Never declare early success."""
    n = len(records)
    if n not in (16, 80):
        raise ValueError("Expected 16 or 80 complete replays")
    gains = [_validated_gains(row) for row in records]
    keys = set(gains[0])
    if not keys or any(set(g) != keys for g in gains):
        raise ValueError("G1 contrast set changed between replays")
    quantile = t.ppf(.99 if n == 16 else .975, n - 1)
    limits = {}
    for key in sorted(keys):
        x = np.array([row[key] for row in gains], dtype=float)
        margin = 6.25 if "delayed" in key.split("/")[0] else 5.
        sd = x.std(ddof=1)
        bound = x.mean() + (1 if n == 16 else -1) * quantile * sd / np.sqrt(n)
        limits[key] = dict(mean_bp=float(x.mean()), margin_bp=margin,
                           bound_bp=float(bound) if sd else None)
    if n == 16:
        stop = any(v["bound_bp"] is not None and v["bound_bp"] < v["margin_bp"]
                   for v in limits.values())
        return dict(replays=n, upper_99=limits, stop_for_futility=stop)
    return dict(replays=n, lower_97_5=limits, confirmation="sealed")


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
        return row["result"]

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
    package = Path(next(iter(import_module("metaprior_sivar").__path__)))
    backend = {str(f.relative_to(package)): hashlib.sha256(f.read_bytes()).hexdigest()
               for f in package.rglob("*.py")}
    run_id = digest([report["manifest_sha256"], args.sivar_runner, backend])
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
