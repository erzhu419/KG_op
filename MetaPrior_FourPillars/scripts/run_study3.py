#!/usr/bin/env python3
"""Freeze Study 3 before outcomes, run a shard or verify invariant MAP."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metaprior_study3.runner import run_code_check, run_shard, write_freeze_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze-manifest", type=Path, help="create a pre-outcome freeze and exit")
    mode.add_argument("--manifest", type=Path, help="independently approved official freeze")
    mode.add_argument("--smoke", action="store_true", help="32 draws, ineligible for release")
    parser.add_argument("--python-version", help="cluster version to freeze")
    parser.add_argument("--numpy-version", help="cluster version to freeze")
    parser.add_argument("--scipy-version", help="cluster version to freeze")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--run-code-check", action="store_true",
                        help="standalone decoder check, or combine with --smoke")
    args = parser.parse_args()
    versions = dict(python_version=args.python_version, numpy_version=args.numpy_version,
                    scipy_version=args.scipy_version)
    if args.freeze_manifest is not None:
        if (args.num_shards is None or args.run_code_check
                or args.shard_index is not None or args.out_dir is not None):
            parser.error("--freeze-manifest requires --num-shards and accepts only version overrides")
        print(write_freeze_manifest(args.freeze_manifest, args.num_shards, **versions))
        return
    if any(v is not None for v in versions.values()):
        parser.error("version overrides require --freeze-manifest")
    if args.out_dir is None:
        if not args.smoke:
            parser.error("--out-dir is required for cluster work")
        args.out_dir = Path(tempfile.mkdtemp(prefix="study3-smoke-"))
    if (args.shard_index is None) != (args.num_shards is None):
        parser.error("provide both --shard-index and --num-shards")
    options = dict(smoke=args.smoke, manifest_path=args.manifest)
    if args.smoke or args.shard_index is not None:
        print(run_shard(args.out_dir, args.shard_index or 0,
                        1 if args.num_shards is None else args.num_shards, **options))
    elif not args.run_code_check:
        parser.error("choose --smoke, a shard, or --run-code-check")
    if args.run_code_check:
        print(run_code_check(args.out_dir, num_shards=args.num_shards, **options))


if __name__ == "__main__":
    main()
