"""One scheduleurm shard per invocation. No automatic retry or duplicate allocation."""
import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from postseal_shard import BASE, check, save, claim

from block_contract import LIMITS, reserve, roster, seal
from block_data import reference, target, validate_ref, validate_target
from block_cal import run, finalize
from prospective_cal import _digest

PILOT = BASE / "blocks_01a26a7a"
OUT = PILOT / "out"


def check_release(pin):
    check(Path.cwd().resolve() == PILOT / "code", "wrong deployment")
    raw = Path("release.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == pin, "release changed")
    release = json.loads(raw)
    check(re.fullmatch("[0-9a-f]{40}", release["commit"]), "revision")
    for name, expected in release["files"].items():
        check(hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name)
    return release["commit"]


def read_rows(root, stage):
    return [json.loads((root/f"{stage}-{i:03}/result.json").read_bytes())
            for i in range(LIMITS[stage][0])]


def verify_environment():
    check(all(os.environ.get(k) == "1" for k in
              ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")), "Thread limits")
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")


def barrier(stage, cutoff_pin):
    if stage == "ref":
        check(cutoff_pin is None, "Unexpected precondition")
        return None
    check(stage in ("cal", "target"), "Stage")
    previous = "ref" if stage == "cal" else "cal"
    raw = (OUT/f"{previous}.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == cutoff_pin, "Upstream seal changed")
    obj = json.loads(raw)
    # Every shard recomputes the full barrier. No worker opens a target on a
    # partial roster. Verification reads compact records, never a trajectory.
    rebuilt = seal(read_rows(OUT, "ref"), read_rows(OUT, "cal") if stage == "target" else None)
    check(_digest(rebuilt) == _digest(obj), "Changed or incomplete inputs")
    return obj


def one(stage, j):
    verify_environment()
    check(socket.gethostname().split(".")[0] in [f"node00{i}" for i in range(1, 7)]
          and Path.cwd().resolve() == PILOT/"code", "Off cluster")
    b, i = roster(stage, j)
    path = OUT/f"{stage}-{j:03}"
    incoming = json.load(sys.stdin)
    if stage == "ref":
        check(incoming is None, "Unexpected input")
        row = reference(b, i, BASE)
    elif stage == "cal":
        rows = [json.loads((OUT/f"ref-{z:03}/result.json").read_bytes())
                for z in range(60*b, 60*(b+1))]
        check(incoming == dict(block=b, reference_sha256=_digest(rows)), "Reference mismatch")
        row = run(b, rows)
    else:
        check(incoming["block"] == b, "Wrong sealed calibration")
        row = target(b, i, BASE, incoming)
    save(path/"result.json", row)
    if stage == "ref":
        validate_ref(b, i, row)
    elif stage == "cal":
        finalize(b, rows, row)
    else:
        validate_target(b, i, row, incoming)


def main():
    began = time.monotonic()
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=LIMITS)
    for name in ("start", "end", "workers"):
        p.add_argument("--"+name, type=int, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--cutoff-pin")
    a = p.parse_args()
    node = socket.gethostname().split(".")[0]
    check(node in [f"node00{i}" for i in range(1,7)], "non-pool execution")
    verify_environment()
    cap = reserve(a.stage, a.start, a.end, a.workers)
    meta = dict(stage=a.stage, start=a.start, end=a.end, workers=a.workers, node=node,
                cap=cap, release_sha256=a.pin, cutoff_sha256=a.cutoff_pin, success=False)
    shard = OUT/f"shard-{a.stage}-{a.start:03}-{a.end:03}"
    shard.mkdir()
    save(shard/"admission.json", meta)
    try:
        meta["commit"] = check_release(a.pin)
        claim(OUT, a.stage, a.start, a.end)
        cutoff = barrier(a.stage, a.cutoff_pin)

        def launch(i):
            b, _ = roster(a.stage, i)
            data = None if cutoff is None else cutoff["blocks"][b]
            dest = OUT/f"{a.stage}-{i:03}"
            try:
                with (dest/"worker.log").open("xb") as log:
                    proc = subprocess.run([sys.executable, "-B", "-c",
                        "from block_shard import one;import sys;one(sys.argv[1],int(sys.argv[2]))",
                        a.stage, str(i)], input=json.dumps(data, allow_nan=False).encode(), stdout=log,
                        stderr=subprocess.STDOUT, timeout=max(0.01, min(LIMITS[a.stage][1]-2,
                                                              began+cap-2-time.monotonic())))
                return proc.returncode
            except subprocess.TimeoutExpired:
                return 124
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            meta["codes"] = list(pool.map(launch, range(a.start, a.end)))
        check(not any(meta["codes"]), "item failure")
        meta["success"] = True
    finally:
        meta["wall"] = time.monotonic()-began
        meta["hours"] = a.workers*meta["wall"]/3600
        save(shard/"receipt.json", meta)
        print(json.dumps(meta), flush=True)
        check(meta["wall"] <= cap, "reservation overrun")


if __name__ == "__main__":
    main()
