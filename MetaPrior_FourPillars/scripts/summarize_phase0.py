"""Summarize completed blocks and reject corrupted or overlapping shards."""
import argparse
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metaprior_var.shards import atomic_write, encode, load
from metaprior_var.summary import report, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "phase0_output")
    parser.add_argument("--in-dir", "--input-dir", type=Path, help="defaults to --out-dir")
    parser.add_argument("--harm-fraction", type=float, default=0., help="fraction of reference loss")
    args = parser.parse_args()
    source = args.in_dir or args.out_dir
    paths = sorted(p for p in source.rglob("phase0_*.json") if p.name != "phase0_summary.json")
    summary = summarize((load(p) for p in paths), args.harm_fraction)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out_dir / "phase0_summary.json", encode(summary))
    atomic_write(args.out_dir / "phase0_report.md", report(summary))
    print(f"Summarized {summary['shards']} shard(s) and {len(summary['cells'])} cells")


if __name__ == "__main__":
    main()
