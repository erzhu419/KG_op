#!/usr/bin/env python3
"""Validate and reduce Study 3 records without rerunning any policy."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metaprior_study3.runner import atomic_write, replay_shards
from metaprior_study3.summary import build_summary, render_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, help="shard directory, defaults to --out-dir")
    parser.add_argument("--out-dir", type=Path, help="defaults to the input directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="require smoke records")
    mode.add_argument("--manifest", type=Path, help="independently approved official freeze")
    parser.add_argument("--verify-only", action="store_true",
                        help="recompute and compare both saved reports without writing")
    args = parser.parse_args()
    source = args.in_dir or args.out_dir
    if source is None:
        parser.error("provide a shard directory via --in-dir or --out-dir")
    out = args.out_dir or source
    outputs = (out / "study3_summary.json", out / "study3_report.md")
    if args.manifest and any(path.resolve() == args.manifest.resolve() for path in outputs):
        parser.error("keep the approved --manifest separate from report outputs")
    report = build_summary(replay_shards(source, smoke=args.smoke, manifest_path=args.manifest))
    markdown = render_report(report)
    data = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    for path, content in zip(outputs, (data, markdown)):
        if args.verify_only:
            if path.read_bytes() != (content.rstrip() + "\n").encode():
                parser.error(f"replay disagrees with {path}")
        else:
            atomic_write(path, content)
    print(f"{'SMOKE ONLY' if args.smoke else 'Study 3'}: {report['num_shards']} shard(s), "
          f"{report['n_draws']} draws, {len(report['risks'])} risks, 0 failed draws")


if __name__ == "__main__":
    main()
