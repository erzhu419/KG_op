#!/usr/bin/env python3
"""Single-thread EMS G0 and fixed-replay development worker.

Example offline orchestration (one reduced fixture replay on shard zero)
    python3 scripts/run_ems_phase0.py --synthetic --stage g0 --output-dir /tmp/ems-mini
    python3 scripts/run_ems_phase0.py --synthetic --stage futility16 --output-dir /tmp/ems-mini --num-shards 16 --shard-index 0

For real runs use --data-dir with dated roads.json and monthly manifests.
Run all shards of futility16, then reuse the same shard count at dev80.
"""
import argparse
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from metaprior_sivar.protocol import DEPTHS, pin_worker
from metaprior_ems.data_custodian import load_staged, stage_year, synthetic_mini
from metaprior_ems.g0_audit import run_g0, save
from metaprior_ems.phase0 import run_stage


def main(*, g0_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true", help="offline fixture, reduced workload")
    group.add_argument("--data-dir", type=Path, help="custodian directory containing roads.json")
    parser.add_argument("--download", action="store_true", help="stage missing authorized months")
    if g0_only:
        parser.add_argument("--output", type=Path, help="optional G0 JSON path")
        parser.set_defaults(stage="g0")
    else:
        parser.add_argument("--stage", choices=("g0", "smoke", "futility16", "dev80"), required=True)
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument("--shard-index", type=int, default=0)
        parser.add_argument("--num-shards", type=int, default=1)
        parser.add_argument("--source-depths", type=int, nargs="+", choices=DEPTHS, default=(),
                            help="Additional independently purchased archives for Holm controls")
    args = parser.parse_args()
    if not g0_only and not 0 <= args.shard_index < args.num_shards:
        parser.error("expected 0 <= shard-index < num-shards")
    if args.stage == "smoke" and (not args.synthetic or args.num_shards != 1):
        parser.error("Smoke requires --synthetic and runs one replay without sharding")
    pin_worker(0 if g0_only else args.shard_index)
    if not g0_only and args.stage == "g0" and args.shard_index:
        print(json.dumps(dict(stage="g0", shard=args.shard_index, assigned=0)))
        return
    if args.synthetic:
        if args.download:
            parser.error("--download requires --data-dir")
        data = synthetic_mini()
    else:
        last_year = 2022 if args.stage == "g0" else 2023
        if args.download:
            if not (args.data_dir/"roads.json").is_file():
                parser.error("prepare dated roads.json before staging CAD")
            import fcntl
            with (args.data_dir/"stage.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                for year in range(2021, last_year+1):
                    stage_year(args.data_dir, year)
        data = load_staged(args.data_dir, through_year=last_year)
    if g0_only:
        report = run_g0(data)
        if args.output:
            save(args.output, report)
    else:
        report = run_stage(data, args.stage, args.output_dir,
                           shard_index=args.shard_index, num_shards=args.num_shards,
                           depths=args.source_depths)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
