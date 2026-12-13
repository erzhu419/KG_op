"""Run dev-only MMLIB100 shards, one thread per worker.

Use a shared --out-dir and the same --num-shards on every worker. Default auto
mode tunes the selected dev set before running a shard. For a two-job cluster
workflow, run all --stage tune shards, then all --stage run shards. The latter
uses the complete development lock even for individual --class-ids workers.
Auto mode on a subset locks penalties on just that subset for exploratory use.
"""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metaprior_mmlib.manifest import DEFAULT_OUT, MODES, dev_templates, guard


def select(args):
    rows = dev_templates()
    if args.class_ids:
        classes = {int(c) for arg in args.class_ids for c in arg.split(",")}
        unknown = classes - {r["class_id"] for r in rows}
        if unknown:
            raise PermissionError(f"non-dev classes refused: {sorted(unknown)}")
        rows = [r for r in rows if r["class_id"] in classes]
    if args.templates:
        names = {guard(name)["filename"] for name in args.templates}
        rows = [r for r in rows if r["filename"] in names]
        if len(rows) != len(names):
            raise ValueError("template outside selection")
    elif args.smoke:
        rows = rows[:1]
    return rows


@contextmanager
def claim(path):
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="fast_gate")
    parser.add_argument("--stage", choices=("auto", "tune", "run", "pool"), default="auto")
    parser.add_argument("--class-ids", nargs="+", help="space- or comma-separated dev class IDs")
    parser.add_argument("--templates", "--template", nargs="+", help="dev filenames, e.g. J1001_1.mm")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache-dir", type=Path, help="default OUT_DIR/cache")
    parser.add_argument("--smoke", action="store_true",
                        help="one template, one regime, B_s=256, 64 pool sites, 64 paths/panel")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("require 0 <= shard-index < num-shards")
    rows = select(args)
    local = rows[args.shard_index::args.num_shards]
    if not local:
        return
    # Reject non-dev selections before importing numerical or simulation code.
    from metaprior_mmlib import dev_gate as gate
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    config = dict(mode=args.mode, smoke=args.smoke, seed=args.seed)
    producer = gate.producer_digest()
    cache = args.cache_dir or out / "cache"

    def study(row):
        return gate.Study(row, cache, **config)

    def path_for(row, kind):
        return out / (row["filename"][:-3] + f".{kind}.json")

    def metadata(row):
        return dict(config, producer=producer, **{k: row[k] for k in
                    ("filename", "class_id", "sha256", "split", "dag_component_id")})

    def existing(path, expected):
        record = gate.read_shard(path)
        if any(record.get(k) != value for k, value in expected.items()):
            raise ValueError(f"run configuration mismatch at {path}. Use a separate --out-dir")
        return record

    if args.stage == "pool":
        for row in local:
            with claim(path_for(row, "pool")):
                pool = study(row).pool
                print(row["filename"], len(pool.modes), pool.D, flush=True)
        return

    if args.stage in ("tune", "auto"):
        # Process local validations first so parallel auto workers make progress
        # independently. A worker can fill missing validations after its own.
        work = local if args.stage == "tune" else local + [r for r in rows if r not in local]
        for row in work:
            path = path_for(row, "tune")
            with claim(path):
                meta = metadata(row)
                if path.exists():
                    existing(path, meta)
                else:
                    gate.write_shard(path, dict(meta, losses=study(row).validate_penalties()))
                    print("validated", row["filename"], flush=True)
        if args.stage == "tune":
            return

    lock_rows = dev_templates() if args.stage == "run" and not args.smoke else rows
    records = [existing(path_for(row, "tune"), metadata(row)) for row in lock_rows]
    penalties, tuning = gate.tuning_lock(records)
    for row in local:
        path = path_for(row, "dev")
        with claim(path):
            meta = dict(metadata(row), penalties=penalties, tuning=tuning)
            if path.exists():
                existing(path, meta)
                print("resume", path.name, flush=True)
                continue
            result = study(row).run(penalties)
            gate.write_shard(path, dict(meta, **result))
            existing(path, meta)
            print("wrote", path.name, flush=True)


if __name__ == "__main__":
    main()
