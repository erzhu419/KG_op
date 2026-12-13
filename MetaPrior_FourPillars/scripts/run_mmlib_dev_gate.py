"""Run dev-only MMLIB100 shards, one thread per worker.

Use a shared --out-dir and the same --num-shards on every worker. Finish all
--stage tune workers, then all --stage timing_cap workers, then --stage run.
The final calibration worker publishes locked_dev_config.json. Class-sharded
workers use the complete dev lock. Auto or explicit --templates subsets can
also lock a smaller diagnostic study in a separate directory.
"""
import argparse
from contextlib import contextmanager
import fcntl
import json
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
    parser.add_argument("--stage", choices=("auto", "tune", "timing_cap", "run", "pool"),
                        default="auto")
    parser.add_argument("--class-ids", nargs="+", help="space- or comma-separated dev class IDs")
    parser.add_argument("--templates", "--template", nargs="+", help="dev filenames, e.g. J1001_1.mm")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache-dir", type=Path, help="default OUT_DIR/cache")
    parser.add_argument("--smoke", action="store_true",
                        help="one template, one regime, B_s=256, 64 pool sites, 64 paths/panel")
    parser.add_argument("--require-c-backend", action=argparse.BooleanOptionalAction,
                        help="require compiled scheduling (default except smoke). "
                             "--no-require-c-backend allows diagnostic fallback")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("require 0 <= shard-index < num-shards")
    rows = select(args)
    local = rows[args.shard_index::args.num_shards]
    if not local:
        return
    # Reject non-dev selections before importing numerical or simulation code.
    from metaprior_mmlib import dev_gate as gate
    require_c = not args.smoke if args.require_c_backend is None else args.require_c_backend
    provenance = gate.producer_provenance(require_c=require_c)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    config = dict(mode=args.mode, smoke=args.smoke, seed=args.seed)
    identity = dict(config, **provenance)
    cache = args.cache_dir or out / "cache"
    lock_path = out / "locked_dev_config.json"

    def study(row):
        return gate.Study(row, cache, require_c_backend=require_c, **config)

    def path_for(row, kind):
        return out / (row["filename"][:-3] + f".{kind}.json")

    def metadata(row):
        return dict(identity, **{k: row[k] for k in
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

    # Auto workers can fill gaps after their own shards. In staged execution
    # each worker visits only its slice, with a barrier between jobs.
    work = local + [r for r in rows if r not in local] if args.stage == "auto" else local
    if args.stage in ("tune", "auto"):
        for row in work:
            path = path_for(row, "tune")
            with claim(path):
                meta = metadata(row)
                if path.exists():
                    existing(path, meta)
                else:
                    gate.write_shard(path, dict(meta, **study(row).validate_penalties()))
                    print("validated", row["filename"], flush=True)
        if args.stage == "tune":
            return

    if args.stage in ("timing_cap", "auto"):
        lock_rows = (rows if args.stage == "auto" or args.smoke or args.templates
                     else dev_templates())
        records = [existing(path_for(row, "tune"), metadata(row)) for row in lock_rows]
        penalties, tuning = gate.tuning_lock(records)

        def calibration_meta(row):
            return dict(metadata(row), penalties=penalties, tuning=tuning)

        for row in work:
            path = path_for(row, "timing")
            with claim(path):
                meta = calibration_meta(row)
                if path.exists():
                    existing(path, meta)
                else:
                    result = study(row).calibrate_timing(penalties)
                    gate.write_shard(path, dict(meta, **result))
                    print("calibrated", row["filename"], flush=True)
        with claim(lock_path):
            if not all(path_for(r, "timing").exists() for r in lock_rows):
                print("awaiting remaining timing shards", flush=True)
                return
            records = [existing(path_for(r, "timing"), calibration_meta(r)) for r in lock_rows]
            cap, timing = gate.timing_lock(records)
            lock = dict(identity, penalties=penalties, tuning=tuning, timing=timing,
                        timing_cap_ms=cap, lock_digest=gate.lock_digest(penalties, tuning, timing, cap))
            if lock_path.exists():
                if json.loads(lock_path.read_text()) != lock:
                    raise ValueError("timing lock mismatch. Use a separate --out-dir")
            else:
                gate.atomic_write(lock_path, gate.encode(lock))
                print("locked timing_cap_ms", cap, flush=True)
        if args.stage == "timing_cap":
            return

    if not lock_path.exists():
        parser.error("missing locked_dev_config.json. Complete --stage tune and --stage timing_cap")
    lock = json.loads(lock_path.read_text())
    if any(lock.get(key) != value for key, value in identity.items()):
        parser.error("stale or incompatible locked_dev_config.json")
    penalties, tuning, timing = lock["penalties"], lock["tuning"], lock["timing"]
    cap = lock["timing_cap_ms"]
    if (type(cap) is not int or cap <= 0 or cap != gate.calibrated_cap(timing["primary_ms"])
            or lock["lock_digest"] != gate.lock_digest(penalties, tuning, timing, cap)
            or timing["namespace"] != gate.TIMING_NAMESPACE
            or tuning["namespace"] != gate.TUNE_NAMESPACE
            or penalties != gate.controls.lock_penalties([tuning["losses"]])
            or timing["filenames"] != tuning["filenames"]
            or any(r["filename"] not in timing["filenames"] for r in local)):
        parser.error("invalid or incomplete development lock")
    for row in local:
        path = path_for(row, "dev")
        with claim(path):
            meta = dict(lock, **metadata(row))
            if path.exists():
                existing(path, meta)
                print("resume", path.name, flush=True)
                continue
            result = study(row).run(penalties, cap)
            gate.write_shard(path, dict(meta, **result))
            existing(path, meta)
            print("wrote", path.name, flush=True)


if __name__ == "__main__":
    main()
