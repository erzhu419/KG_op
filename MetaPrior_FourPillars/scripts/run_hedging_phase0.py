#!/usr/bin/env python3
"""Run source G0, then independently shard development replays after a pass."""
import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metaprior_sivar.protocol import DEPTHS, pin_worker
from metaprior_hedging import data_custodian as data
from metaprior_hedging.g0_audit import run_g0
from metaprior_hedging.checkpoints import write_json
from metaprior_hedging.phase0 import run_development, run_smoke


def main(argv=None, *, g0_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    if not g0_only:
        parser.add_argument("--stage", choices=("g0", "smoke", "futility16", "dev80"), default="g0")
        parser.add_argument("--sivar-runner", default="metaprior_sivar.phase0:run_replay")
    else:
        parser.set_defaults(stage="g0")
    parser.add_argument("--shard-index", type=int, default=0, help="zero based")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--data-dir", type=Path,
                        default=Path.home() / ".cache" / "metaprior_hedging_data")
    parser.add_argument("--output-dir", type=Path, help="defaults to DATA_DIR/reports")
    parser.add_argument("--synthetic", action="store_true", help="offline G0 or one-replay smoke")
    if not g0_only:
        parser.add_argument("--source-depths", type=int, nargs="+", choices=DEPTHS, default=(),
                            help="Additional independently purchased archives for Holm controls")
    args = parser.parse_args(argv)
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("Invalid shard number")
    pin_worker(0 if g0_only else args.shard_index)
    output = (args.output_dir or args.data_dir / "reports").expanduser()
    if args.stage == "smoke":
        if not args.synthetic or args.num_shards != 1:
            parser.error("Smoke requires --synthetic and runs one replay without sharding")
        print(json.dumps(run_smoke(args.sivar_runner, output, depths=args.source_depths), indent=2))
        return 0
    if args.stage != "g0":
        if args.synthetic:
            parser.error("Synthetic inputs are restricted to G0 and smoke")
        try:
            result = run_development(args, output)
        except (RuntimeError, ValueError, PermissionError) as err:
            parser.error(str(err))
        print(json.dumps(result, indent=2))
        return 0

    panel = (data.synthetic_panel(end_year=2010) if args.synthetic
             else data.load_panel(args.data_dir, end_year=2010))
    report = run_g0(panel, checkpoint_dir=output / "g0-checkpoints",
                    shard_index=args.shard_index, num_shards=args.num_shards)
    if "completed" in report:
        print(json.dumps(report))
        return 0
    filename = output / ("g0_synthetic.json" if args.synthetic else "g0.json")
    write_json(filename, report)
    summary = {key: report[key] for key in (
        "manifest_sha256", "passed", "eligible_for_dev", "checks", "accounting", "summary",
    )}
    summary["calibration_errors"] = report["validation"]["by_block_mean"]["10"]["relative_error"]
    summary["resource_estimates"] = {n: report["resources"][n] for n in ("16", "80")}
    print(json.dumps(dict(report=str(filename), **summary), indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
