"""Validate Phase-0.5 shards and report paired block inference and materiality."""
import argparse
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metaprior_var.phase05 import load_shards
from metaprior_var.phase05_summary import report, summarize
from metaprior_var.shards import atomic_write, encode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "phase05_output")
    parser.add_argument("--in-dir", "--input-dir", type=Path, help="defaults to --out-dir")
    parser.add_argument("--smoke", action="store_true", help="require smoke input")
    args = parser.parse_args()
    summary = summarize(load_shards(args.in_dir or args.out_dir))
    if args.smoke and not summary["smoke"]:
        parser.error("--smoke requires smoke shards")
    markdown = report(summary)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out_dir / "phase05_summary.json", encode(summary))
    atomic_write(args.out_dir / "phase05_report.md", markdown)
    decision = {None: "no decision", True: "pass", False: "fail"}[summary["materiality"]["passed"]]
    print(f"Summarized {summary['shards']} shards and {len(summary['cells'])} cells. "
          f"Materiality gate · {decision}")


if __name__ == "__main__":
    main()
