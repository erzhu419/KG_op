#!/usr/bin/env python3
"""Run the exploratory hedging B1 source-only screen through 2010."""
import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metaprior_hedging.b1_source_screen import SUMMARY, run_shard


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0, help="zero based")
    parser.add_argument("--replays", type=int, help="default 40, or 4 with --synthetic")
    parser.add_argument("--data-dir", type=Path,
                        default=Path.home() / ".cache" / "metaprior_hedging_data")
    parser.add_argument("--output-dir", type=Path, help="defaults to a B1 folder under DATA_DIR/reports")
    parser.add_argument("--synthetic", action="store_true", help="offline fixture with 16-row truth panels")
    args = parser.parse_args(argv)
    folder = "b1_source_screen_synthetic" if args.synthetic else "b1_source_screen"
    root = (args.output_dir or args.data_dir / "reports" / folder).expanduser()
    try:
        result = run_shard(root, data_dir=args.data_dir.expanduser(), synthetic=args.synthetic,
                           replays=args.replays, num_shards=args.num_shards, shard_index=args.shard_index)
    except (ValueError, RuntimeError, PermissionError) as exc:
        parser.error(str(exc))
    if "decision" in result:
        result = dict(summary=str(root / SUMMARY), synthetic=result["synthetic"],
                      replays=result["replays"], decision=result["decision"],
                      nominee_coverage=result["nominee_coverage"])
    print(json.dumps(result, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
