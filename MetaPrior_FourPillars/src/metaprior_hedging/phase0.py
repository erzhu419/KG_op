"""Financial replay contract and independent whole-replay checkpoints.

G1 uses delayed, advance_H4 and advance_H64 plus their timed counterparts.
Only the planned futility look can stop development early. No result here
can release confirmation.
"""
from __future__ import annotations

from importlib import import_module
import json

import numpy as np
from scipy.stats import t

from . import data_custodian as data
from metaprior_sivar.protocol import freeze_permutation, verify_smoke_calls
from .adapter import TrackEvaluator, book_outcomes
from .g0_audit import HELD_FORWARD, REFINEMENT, code_hashes, digest
from .checkpoints import checkpoint, write_json
from .inference import (CURVE, G1, G2, G3, protocol_manifest, summarize,
                        validate_checkpoint, validated_portfolios)
from .planning import DIRECT, source_canary


def require_g0(path):
    if not path.is_file():
        raise RuntimeError("Run --stage g0 before loading any development inputs")
    audit = json.loads(path.read_text())
    if (not audit["eligible_for_dev"] or not audit["passed"]
            or not audit["validation"]["passed"] or not all(audit["checks"].values())):
        raise RuntimeError("Development blocked by the source-only G0 screen")
    manifest = audit["manifest"]
    for period, count in ((REFINEMENT, 4), (HELD_FORWARD, 8)):
        screen = audit["validation"].get(period, {})
        if (not screen.get("passed") or len(screen.get("origins", ())) != count
                or screen["origins"] != manifest["validation"][period]):
            raise RuntimeError("Missing or failed generator screen")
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


def _validated_gains(result, manifest=None):
    return validate_checkpoint(result, manifest)["g1_gains_bp"]


def _contrast_limits(records, manifest=None, *, n=None):
    """The first 16 inform G1 futility only. Never declare early success."""
    if n is None:
        n = len(records)
    if n == 80:
        return summarize(records, manifest=manifest)
    if n != 16:
        raise ValueError("Expected 16 or 80 complete replays")
    gains = [p["g1_gains_bp"] for p in validated_portfolios(records, manifest, n)]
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


def _check_clock(result, clock):
    if clock is not None and result.get("clock_caps") != {
            b: item["cap_seconds"] for b, item in clock.items()}:
        raise ValueError("Replay clock differs from the locked source canary")


def run_shard(root, stage, shard_index, num_shards, run_id, replay, *, manifest, clock=None):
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
        _check_clock(result, clock)
        if result.get("replay_id") != i:
            raise ValueError("Incompatible replay ID")
        return result

    n = 16 if stage == "futility16" else 80
    if n == 80:
        if not all(filename(i).is_file() for i in range(16)):
            raise RuntimeError("Finish futility16 first")
        if _contrast_limits(map(read, range(16)), manifest, n=16)["stop_for_futility"]:
            raise RuntimeError("Development stopped at the 16-replay futility look")

    def compute(i):
        result = replay(i)
        _check_clock(result, clock)
        _validated_gains(result, manifest)
        if result["replay_id"] != i:
            raise ValueError("Incompatible replay ID")
        return dict(run_id=run_id, replay=i, result=result)

    for i in range(shard_index, n, num_shards):
        checkpoint(filename(i), lambda i=i: compute(i))
        _validated_gains(read(i), manifest)
    available = sum(filename(i).is_file() for i in range(n))
    if available < n:
        return dict(completed=available, required=n)
    report = _contrast_limits(map(read, range(n)), manifest, n=n)
    write_json(root / f"{stage}.json", report)
    return report


def run_development(args, output):
    report = require_g0(output / "g0.json")
    runner = resolve_runner(args.sivar_runner)
    panel = data.load_panel(args.data_dir, end_year=2017)
    if panel.metadata["archives"] != report["manifest"]["data"]["archives"]:
        raise RuntimeError("French archive vintage differs from G0")
    builder = TrackEvaluator(panel)
    if builder.reference.digest != report["manifest"]["reference_sha256"]:
        raise RuntimeError("Frozen feature reference differs from G0")
    source, dev = (data.origins(panel, split) for split in ("source", "dev"))
    threshold = report["manifest"]["trailing_vol_q75"]
    high = tuple(o.origin_id for o in dev
                 if book_outcomes(data.history(panel, o)[None, -60:])[0].std(ddof=1) >= threshold)
    manifest = protocol_manifest([o.origin_id for o in dev], high, depths=args.source_depths)
    run_id = digest([report["manifest_sha256"], args.sivar_runner, manifest.sha256])

    def replay(i):
        ev = TrackEvaluator(panel, replay=i)
        result = runner(replay=i, source_contexts=tuple(map(ev.context, source)),
                        dev_contexts=tuple(map(ev.context, dev)), evaluator=ev,
                        g0_report=report, depths=args.source_depths)
        result["protocol_sha256"] = manifest.sha256
        return result

    return run_shard(output / run_id, args.stage, args.shard_index, args.num_shards,
                     run_id, replay, manifest=manifest, clock=report["manifest"]["clock"])


def run_smoke(entry, output, *, depths=()):
    """One synthetic replay including all cells. Never write a development checkpoint."""
    fixture_ids = ("2011-06-20",)
    manifest = protocol_manifest(fixture_ids, fixture_ids, synthetic=True, depths=depths)
    runner = resolve_runner(entry)
    run_id = digest(["synthetic-smoke", code_hashes(), entry, np.__version__, manifest.sha256])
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
        clock = source_canary(panel, origins[0], ev.baskets, ev.reference)
        # Exercise the nonempty stress battery on the first eligible fixture.
        targets = (ev.context(o) for o in data.origins(panel, "dev"))
        target = next(c for c in targets if ev.trailing_vol(c) >= threshold)
        mapping = freeze_permutation("hedging", source[0].feature_names)
        report = dict(manifest=dict(data=panel.metadata, clock=clock, support_permutation=mapping),
                      summary=dict(trailing_vol_q75=threshold), eligible_for_dev=False)
        result = runner(replay=0, source_contexts=source, dev_contexts=(target,),
                        evaluator=ev, g0_report=report, depths=depths)
        result["protocol_sha256"] = manifest.sha256
        _validated_gains(result, manifest)
        return dict(run_id=run_id, replay=0, result=result, fixture=report)

    row = checkpoint(path, compute)
    result = row["result"]
    if row["run_id"] != run_id or row["replay"] != 0 or not result["synthetic"]:
        raise RuntimeError("Incompatible synthetic checkpoint")
    _check_clock(result, row["fixture"]["manifest"]["clock"])
    _validated_gains(result, manifest)
    verify_smoke_calls(result, manifest)
    return dict(checkpoint=str(path), resumed=resumed, synthetic=True, eligible_for_dev=False,
                calls_conserved=True, manifest_validated=True,
                protocol_sha256=manifest.sha256, timeouts=result["timeouts"],
                archive_calls=result["archive_calls"], truth_calls=result["truth_calls"],
                online_calls=result["online_calls"], research_archive_calls=result["research_archive_calls"],
                g1_cells=len(result["g1_gains_bp"]), g2_gains_bp=result["g2_gains_bp"],
                g3=result["g3"], confirmation="sealed")
