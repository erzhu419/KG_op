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
from metaprior_var.shards import atomic_write, claim, completed, encode, filename, load, pack, validate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=(*EXPERIMENTS, "all"), default="all")
    parser.add_argument("--block-start", type=int, default=0)
    parser.add_argument("--block-count", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "phase0_output")
    parser.add_argument("--smoke", action="store_true", help="one small cell (default paired reversal)")
    parser.add_argument("--allow-reserved-blocks", action="store_true",
                        help="override guard protecting Phase-0.5 confirmation blocks 32–63")
    args = parser.parse_args()
    if args.block_start < 0 or args.block_count <= 0 or (args.smoke and args.block_count != 1):
        parser.error("use nonnegative start and positive count, with count 1 for smoke")
    end = args.block_start + args.block_count - 1
    if not args.allow_reserved_blocks and not (end < 32 or args.block_start > 63):
        parser.error("blocks 32–63 share streams reserved for Phase-0.5 confirmation (use --allow-reserved-blocks to override)")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    experiments = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    for experiment in experiments[:1] if args.smoke else experiments:
        for block in range(args.block_start, args.block_start + args.block_count):
            path = args.out_dir / filename(experiment, block, args.smoke)
            with claim(path):
                if completed(path):
                    print("skip", path.name, flush=True)
                    continue
                if path.exists():
                    print("replacing invalid or stale shard", path.name, flush=True)
                rows = run_block(experiment, block, args.smoke)
                shard = pack(experiment, block, args.smoke, rows)
                validate(shard)
                atomic_write(path, encode(shard))
                load(path)
                print("wrote", path.name, len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
