#!/usr/bin/env python3
"""Run a contiguous range of Phase 1 shard indices concurrently on a CPU cluster node."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ALLOWED_NODES = frozenset(f"node00{i}" for i in range(1, 7))
RUNNER = Path(__file__).resolve().with_name("run_phase1_dev_study.py")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", default="run_phase1_dev_study.py",
                        help="Study script filename under ArchiveSubspaceIS/scripts/")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--ieee-replay-block-size", type=int, default=10)
    parser.add_argument("--kf49-data-dir", type=Path, required=True)
    parser.add_argument("--ieee-case-path", type=Path, required=True)
    parser.add_argument("--domains", default="ieee118,kf49,supply80")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-any-node", action="store_true")
    return parser.parse_args()


def run_one_shard(args, shard_index: int) -> tuple[int, float]:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    runner = Path(__file__).resolve().with_name(args.runner)
    cmd = [
        sys.executable, "-u", str(runner),
        "--stage", "run",
        "--output-dir", str(args.output_dir),
        "--domains", args.domains,
        "--num-shards", str(args.num_shards),
        "--shard-index", str(shard_index),
        "--ieee-replay-block-size", str(args.ieee_replay_block_size),
        "--kf49-data-dir", str(args.kf49_data_dir),
        "--ieee-case-path", str(args.ieee_case_path),
    ]
    if args.smoke:
        cmd.append("--smoke")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=7200)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Shard {shard_index} failed (rc={proc.returncode}, {elapsed:.1f}s)\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return shard_index, elapsed


def main():
    args = parse_args()
    node = socket.gethostname().split(".")[0]
    if not args.allow_any_node and node not in ALLOWED_NODES:
        raise RuntimeError(f"Scientific shards must run on node001-node006, got {node}")
    indices = list(range(args.start, args.end))
    if not indices:
        print("No shard indices assigned; exiting cleanly.", flush=True)
        return
    workers = max(1, min(args.workers, len(indices)))
    t0 = time.perf_counter()
    print(
        f"[{node}] Starting {len(indices)} shards [{args.start}, {args.end}) "
        f"of {args.num_shards} with {workers} workers",
        flush=True,
    )
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_one_shard, args, idx): idx for idx in indices}
        for fut in as_completed(futs):
            idx, elapsed = fut.result()
            done += 1
            print(
                f"SCHEDULEURM_PROGRESS: {done}/{len(indices)} "
                f"(shard={idx}, elapsed={elapsed:.1f}s, wall={time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    print(
        f"[{node}] Completed all {len(indices)} shards in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
