"""CPU-only scheduleurm entry point for disjoint Study 2 shards on node001–node006.

Use list-items before worker with the same stage, output directory and root
partition. Ranges are half open. The last completed tuning or decision shard
publishes the common manifest under an exclusive lock. Review the freeze before
passing --unlock-confirm-opt. Review the sealed decisions before passing
--unlock-confirm-eval. Keep all stages on the same shared filesystem.
"""

from __future__ import annotations

import argparse
import fcntl
import multiprocessing
import os
import socket
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

HOSTS = {f"node{i:03d}" for i in range(1, 7)}
STAGES = ("dev-eval-sim", "dev-opt-sim", "dev-tune", "fast-control",
          "confirm-opt-sim", "confirm-opt-run", "confirm-eval-sim", "confirm-analyze")
ENV = dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")

if __name__ == "__main__":
    os.environ.update(ENV)
    sys.dont_write_bytecode = True

from . import study2_runner as runner


def _prepare(args):
    design = runner.Design(args.mini)
    stage = args.stage
    if args.mini and (stage.startswith("confirm") or not args.allow_local_test):
        raise ValueError("Miniature counts require --allow-local-test and a development stage")
    directory = args.output_dir or Path(".")
    if stage.startswith("confirm"):
        stream = "opt" if stage.startswith("confirm-opt") else "eval"
        channel = runner.Study2SeedChannel(
            f"P5-S2-confirm-{stream}-v1", unlock_confirm_opt=args.unlock_confirm_opt,
            unlock_confirm_eval=args.unlock_confirm_eval,
            freeze_manifest=args.freeze_manifest or directory / runner.FREEZE_FILE,
            decision_manifest=args.decision_manifest or directory / runner.DECISION_FILE,
        )
        bank = runner.PrefixBank(directory, channel, n_eval=channel.freeze["N_eval"])
        contexts = runner.confirmation_contexts()
        roots = channel.freeze["R_opt"]
        # Do not serialize the full development grid into each spawned process.
        channel.freeze = {key: value for key, value in channel.freeze.items()
                          if key not in ("ranks", "training", "budgets", "confirmation_catalog")}
    else:
        bank = design.bank(directory, "opt" if stage == "dev-opt-sim" else "eval")
        contexts = sum(design.folds, ())
        roots = design.roots

    codes = ("B",) if design.mini else tuple(runner.CODES)
    if stage in ("confirm-analyze", "fast-control"):
        items = [dict(stage=stage)]
    elif stage == "dev-tune":
        items = [dict(scenario=s.key) for s in design.scenarios]
    elif stage == "confirm-opt-run":
        items = [dict(code=code, root=r) for code in codes for r in range(roots)]
    elif stage.endswith("eval-sim"):
        items = [dict(network=c.instance_id, code=code) for c in contexts for code in codes]
    else:
        if not 1 <= args.root_chunks <= roots:
            raise ValueError("Require one or more nonempty root chunks per site")
        items = [dict(network=c.instance_id, code=code,
                      start=i * roots // args.root_chunks, end=(i + 1) * roots // args.root_chunks)
                 for c in contexts for code in codes if runner.eligible(c, code)
                 for i in range(args.root_chunks)]
    return design, bank, items


def _execute(directory, stage, design, bank, item):
    if stage.endswith("opt-sim"):
        for r in range(item["start"], item["end"]):
            prefix = bank.build(item["network"], item["code"], r)
            # The B owner also records the zero-pair P certificate at symmetric sites.
            if not design.mini and item["code"] == "B" and not runner.eligible(prefix.context, "P"):
                bank.build(item["network"], "P", r)
    elif stage.endswith("eval-sim"):
        bank.build(item["network"], item["code"])
    elif stage == "dev-tune":
        scenario = next(s for s in design.scenarios if s.key == item["scenario"])
        path = runner.tuning_path(directory, scenario)
        if not path.exists():
            if (directory / runner.FREEZE_FILE).exists():
                raise ValueError("Cannot recreate tuning shards after the development freeze")
            runner.save_json(path, runner.tune_cell(directory, scenario, design))
        else:
            saved = runner._read_sealed(path, "cell_digest")
            if (saved["commit_sha"] != runner.commit_sha() or saved["mini"] != design.mini
                    or saved["source_sha256"] != runner.source_digest()):
                raise ValueError("Stale tuning shard")
    elif stage == "fast-control":
        runner.run_fast_control(directory, design)
    elif stage == "confirm-opt-run":
        runner.run_root(directory, bank, bank.channel.freeze, item["code"], item["root"])
    elif stage == "confirm-analyze":
        runner.analyze_confirmation(directory, bank)
    else:
        raise ValueError("Unrecognized stage")


def _initialize(directory, stage, design, bank):
    global _WORK
    _WORK = directory, stage, design, bank


def _run_item(index_item):
    index, item = index_item
    directory, stage, design, bank = _WORK
    with (directory / "shards" / f"{stage}-{index}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _execute(directory, stage, design, bank, item)
    return index


def _publish(directory, stage, design, bank):
    if stage not in ("dev-tune", "confirm-opt-run"):
        return None
    with (directory / "shards" / f"{stage}-publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if stage == "dev-tune":
            path = directory / runner.FREEZE_FILE
            if not path.exists():
                if not all(runner.tuning_path(directory, s).exists() for s in design.scenarios):
                    return None
                runner.freeze_development(directory, design)
            frozen = runner.verify_freeze(path)
            if frozen["mini"] != design.mini:
                raise ValueError("Existing freeze has a different design")
            return frozen["dev_freeze_digest"]
        freeze = bank.channel.freeze
        path = directory / runner.DECISION_FILE
        if not path.exists():
            if not all(p.exists() for p in runner.decision_paths(directory, freeze)):
                return None
            return runner.seal_decisions(directory, bank, freeze)["decision_digest"]
        locked = runner._read_sealed(path, "decision_digest")
        if locked["dev_freeze_digest"] != freeze["dev_freeze_digest"]:
            raise ValueError("Decisions already locked under a different freeze")
        return locked["decision_digest"]


def _worker(args, design, bank, items):
    host = socket.gethostname().split(".")[0]
    if host not in HOSTS:
        if not args.allow_local_test or not args.mini or args.workers != 1:
            raise ValueError("Use node001–node006 or a single --allow-local-test --mini dev worker")
    if not 0 <= args.start < args.end <= len(items) or args.workers < 1:
        raise ValueError(f"Require 0 <= start < end <= {len(items)} and positive workers")
    directory = args.output_dir
    if args.stage.startswith("confirm-opt") and (directory / runner.DECISION_FILE).exists():
        raise ValueError("Confirmation actions are sealed. Optimization is closed.")
    shards = directory / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    selected = list(enumerate(items[args.start:args.end], args.start))
    path = shards / f"shard_{args.stage}_{args.start}_{args.end}.json"
    report = dict(host=host, stage=args.stage, start=args.start, end=args.end, workers=args.workers,
                  items=[item for _, item in selected], completed=[], status="running", vram=0,
                  commit_sha=runner.commit_sha(), source_sha256=runner.source_digest())
    runner.save_json(path, report)
    start = perf_counter()
    try:
        job = directory, args.stage, design, bank
        if args.workers == 1 or len(selected) == 1:
            _initialize(*job)
            report["completed"].extend(map(_run_item, selected))
        else:
            os.environ.update(ENV)
            with ProcessPoolExecutor(max_workers=min(args.workers, len(selected)),
                                     mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_initialize, initargs=job) as pool:
                report["completed"].extend(pool.map(_run_item, selected))
        report["published_digest"] = _publish(directory, args.stage, design, bank)
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["wall_seconds"] = perf_counter() - start
        runner.save_json(path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list-items", allow_abbrev=False)
    worker = commands.add_parser("worker", allow_abbrev=False)
    analyze = commands.add_parser("confirm-analyze", allow_abbrev=False)
    analyze.set_defaults(stage="confirm-analyze", start=0, end=1, workers=1)
    for cmd in (listing, worker, analyze):
        if cmd is not analyze:
            cmd.add_argument("--stage", choices=STAGES, required=True)
        cmd.add_argument("--output-dir", type=Path, required=cmd is not listing)
        cmd.add_argument("--root-chunks", type=int, default=1)
        cmd.add_argument("--freeze-manifest", "--dev-freeze-manifest", type=Path)
        cmd.add_argument("--decision-manifest", type=Path)
        cmd.add_argument("--unlock-confirm-opt", action="store_true")
        cmd.add_argument("--unlock-confirm-eval", action="store_true")
        cmd.add_argument("--allow-local-test", action="store_true")
        cmd.add_argument("--mini", action="store_true", help="Two-site development test only")
    for field in ("start", "end", "workers"):
        worker.add_argument("--" + field, type=int, required=True)
    args = parser.parse_args(argv)
    try:
        design, bank, items = _prepare(args)
        if args.command == "list-items":
            result = dict(stage=args.stage, count=len(items), items=items)
        else:
            result = _worker(args, design, bank, items)
    except (ValueError, TypeError, KeyError, OSError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(runner.encode(result).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
