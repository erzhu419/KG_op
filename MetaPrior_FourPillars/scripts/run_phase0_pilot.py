"""Write independent, resumable Phase-0 shards, one process per invocation."""
import argparse
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metaprior_var.benchmarks import EXPERIMENTS, run_block
from metaprior_var.shards import atomic_write, completed, encode, filename, load, pack


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=(*EXPERIMENTS, "all"), default="all")
    parser.add_argument("--block-start", type=int, default=0)
    parser.add_argument("--block-count", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "phase0_output")
    parser.add_argument("--smoke", action="store_true", help="one small cell (default paired reversal)")
    args = parser.parse_args()
    if args.block_start < 0 or args.block_count <= 0 or (args.smoke and args.block_count != 1):
        parser.error("use nonnegative start and positive count, with count 1 for smoke")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    experiments = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    for experiment in experiments[:1] if args.smoke else experiments:
        for block in range(args.block_start, args.block_start + args.block_count):
            path = args.out_dir / filename(experiment, block, args.smoke)
            if completed(path):
                print("skip", path.name, flush=True)
                continue
            rows = run_block(experiment, block, args.smoke)
            atomic_write(path, encode(pack(experiment, block, args.smoke, rows)))
            load(path)
            print("wrote", path.name, len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
