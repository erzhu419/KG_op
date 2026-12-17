"""List Study 1 work, dispatch a scheduleurm shard, or audit frozen selectors."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from math import isfinite
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import perf_counter

from shared_rule_simopt.experiments import study1_runner as runner
from shared_rule_simopt.experiments.study1_prereg import generate_study1_cells


_HOSTS = {f"node{i:03d}" for i in range(1, 7)}


def _dev_sources():
    # Only dev writes tuning files. Each matched pair and all its transfer
    # cells must refer to the same ordered strata under a single owner.
    sources = {}
    for cell in generate_study1_cells():
        source = runner.tuning_cells(cell)
        if bool(source) != (cell["panel"] in "ABCDF"):
            raise ValueError(f"Unexpected tuning coverage for {cell['id']}")
        if source:
            owner = source[0]["id"]
            if sources.setdefault(owner, source) != source:
                raise ValueError(f"Conflicting development strata for {owner}")
    if len(sources) != 43:
        raise ValueError(f"Expected 43 development designs, found {len(sources)}")
    return sources


def unique_dev_cells() -> tuple[str, ...]:
    """Return one canonical cell per writable tuning target."""
    return tuple(sorted(_dev_sources()))


def ordered_eval_cells(order_file: Path | None = None) -> tuple[str, ...]:
    canonical = tuple(c["id"] for c in generate_study1_cells())
    if order_file is None:
        return canonical
    order = json.loads(order_file.read_bytes())
    ids = order.get("cell_ids") if isinstance(order, dict) else None
    if (not isinstance(ids, list) or len(ids) != len(canonical)
            or not all(isinstance(key, str) for key in ids) or set(ids) != set(canonical)):
        raise ValueError(f"{order_file} must contain a permutation of all 150 cell IDs")
    return tuple(ids)


def _items(stage, order_file):
    if stage != "dev":
        return ordered_eval_cells(order_file)
    owners = unique_dev_cells()
    if order_file is None:
        return owners
    return tuple(key for key in ordered_eval_cells(order_file) if key in owners)


def verify_dev(tuning_dir: Path, *, write_manifest: Path | bool = False) -> dict:
    """Check every frozen selection against the runner's evaluation contract."""
    hashes = runner._provenance(runner._optional_solvers())["hashes"]
    sources = _dev_sources()
    blocks, cpu = 0, 0.0
    winners = defaultdict(Counter)
    owner_ids = {}
    for owner in sorted(sources):
        path, key = runner._tuning_target(sources[owner], tuning_dir, hashes)
        saved = runner._read_tuning(path, key)
        owner_ids[owner] = saved["id"]
        for method, report in saved["reports"].items():
            spent, elapsed = report.get("offline_blocks"), report.get("cpu_seconds")
            if (type(spent) is not int or spent < 0 or type(elapsed) not in (int, float)
                    or not isfinite(elapsed) or elapsed < 0):
                raise ValueError(f"Invalid development expenditure for {method} in {path}")
            blocks += spent
            cpu += elapsed
            winners[method][report["winner"]] += 1
    digest = runner._digest([sorted(owner_ids.items()), runner.CELL_DIGEST, hashes])
    result = dict(count=len(sources), offline_blocks=blocks, cpu_seconds=cpu, winners=winners,
                  freeze_digest=digest, owner_ids=owner_ids, matrix_digest=runner.CELL_DIGEST,
                  hashes=hashes)
    if write_manifest:
        target = tuning_dir / "dev_freeze_manifest.json" if write_manifest is True else write_manifest
        target.parent.mkdir(parents=True, exist_ok=True)
        runner._save(target, result)
    return result


def _worker(args, items):
    host = socket.gethostname().split(".")[0]
    if host not in _HOSTS and not args.allow_local_test:
        raise ValueError(f"Study 1 workers require node001 through node006, got {host}")
    if not 0 <= args.start < args.end <= len(items):
        raise ValueError(f"Require 0 <= start < end <= {len(items)}")
    if args.workers < 1:
        raise ValueError("Require at least one worker")
    if args.roots_override is not None and args.roots_override < 1:
        raise ValueError("The root count must be positive")
    if args.stage == "eval" and not args.unlock_eval:
        raise ValueError("The evaluation namespace requires --unlock-eval")

    ids = items[args.start:args.end]
    directory = args.output_dir / "shards"
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    cmd = [sys.executable, "-u", "-m", runner.__name__, "--mode", args.stage,
           "--output-dir", str(args.output_dir)]
    if args.tuning_dir is not None:
        cmd.extend(("--tuning-dir", str(args.tuning_dir)))
    if args.roots_override is not None:
        cmd.extend(("--roots-override", str(args.roots_override)))
    if args.unlock_eval:
        cmd.append("--unlock-eval")

    def run(key):
        try:
            return subprocess.run([*cmd, "--cell-ids", key], env=env, check=False).returncode
        except OSError as exc:
            print(f"Failed to launch {key} on {host}: {exc}", file=sys.stderr)
            return 1

    start_time = perf_counter()
    with ThreadPoolExecutor(max_workers=min(args.workers, len(ids))) as pool:
        codes = dict(zip(ids, pool.map(run, ids), strict=True))
    completed = [key for key in ids if codes[key] == 0]
    failed = [key for key in ids if codes[key] != 0]
    report = dict(host=host, stage=args.stage, start=args.start, end=args.end,
                  workers=args.workers, cell_ids=ids, completed=completed, failed=failed,
                  exit_codes=codes, wall_seconds=perf_counter() - start_time,
                  status="failed" if failed else "complete")
    runner._save(directory / f"shard_{args.stage}_{args.start}_{args.end}.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list-items")
    worker = commands.add_parser("worker")
    for sub in (listing, worker):
        sub.add_argument("--stage", choices=("dry", "dev", "eval"), required=True)
        sub.add_argument("--order-file", type=Path)
    for option in ("--start", "--end", "--workers"):
        worker.add_argument(option, type=int, required=True)
    worker.add_argument("--output-dir", type=Path, required=True)
    worker.add_argument("--tuning-dir", type=Path)
    worker.add_argument("--roots-override", type=int)
    worker.add_argument("--unlock-eval", action="store_true")
    worker.add_argument("--allow-local-test", action="store_true")
    audit = commands.add_parser("verify-dev")
    audit.add_argument("--tuning-dir", type=Path, required=True)
    audit.add_argument("--write-manifest", type=Path, nargs="?", const=True, default=False,
                       help="Write the verified freeze (default path TUNING_DIR/dev_freeze_manifest.json)")
    args = parser.parse_args(argv)

    try:
        if args.command == "verify-dev":
            result = verify_dev(args.tuning_dir, write_manifest=args.write_manifest)
        else:
            items = _items(args.stage, args.order_file)
            if args.command == "list-items":
                result = dict(stage=args.stage, count=len(items), cell_ids=items)
            else:
                result = _worker(args, items)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(runner._encode(result).decode())
    return int(result.get("status") == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
