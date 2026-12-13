"""Publish independent, resumable Phase-0.5 shards with one BLAS thread."""
import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metaprior_var import phase05 as study
from metaprior_var.shards import atomic_write, claim, code_provenance, encode, is_clean_producer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=(*study.EXPERIMENTS, "all"), default="all")
    parser.add_argument("--block-start", type=int, help="default 32 for full runs, 0 for smoke")
    parser.add_argument("--block-count", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "phase05_output")
    parser.add_argument("--smoke", action="store_true", help="small representative subset of each design")
    parser.add_argument("--allow-dev-blocks", action="store_true",
                        help="allow full-grid development replays on blocks 0–31")
    args = parser.parse_args()
    start = args.block_start if args.block_start is not None else (0 if args.smoke else 32)
    if start < 0 or args.block_count < 1 or (args.smoke and args.block_count != 1):
        parser.error("use nonnegative start and positive count, with count 1 for smoke")
    end = start + args.block_count - 1
    intersects_confirmation = not (end < 32 or start > 63)
    if args.smoke:
        if intersects_confirmation:
            parser.error("blocks 32–63 are reserved for confirmation and cannot be used for smoke")
    elif args.allow_dev_blocks:
        if end > 31:
            parser.error("--allow-dev-blocks is restricted strictly to development blocks 0–31")
    else:
        if start < 32 or end > 63:
            parser.error("confirmation runs must lie strictly within blocks 32–63 (use --allow-dev-blocks for 0–31)")
    experiments = study.EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    producer = code_provenance()
    if not args.smoke and not args.allow_dev_blocks and not is_clean_producer(producer):
        parser.error("confirmation blocks 32–63 require a clean, committed producer (git_dirty=False and valid commit)")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for experiment in experiments:
        for block in range(start, start + args.block_count):
            path = args.out_dir / study.filename(experiment, block, args.smoke)
            with claim(path):
                if path.exists():
                    if study.load(path)["provenance"] != producer:
                        raise ValueError(f"cannot resume with different producer metadata: {path}")
                    print("skip", path.name, flush=True)
                    continue
                then = perf_counter()
                rows = study.run_block(experiment, block, args.smoke)
                shard = study.pack(experiment, block, args.smoke, rows, producer)
                study.validate(shard)
                atomic_write(path, encode(shard))
                study.load(path)
                print(f"wrote {path.name} {len(rows)} rows in {perf_counter() - then:.6f}s", flush=True)


if __name__ == "__main__":
    main()
