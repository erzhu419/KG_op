"""One scheduleurm shard per invocation. No automatic retry or duplicate allocation."""
import argparse
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LIMITS = {"grid": (192, 65), "cal": (60, 240), "target": (24, 300)}
BASE = Path("/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster")
PILOT = BASE / "postseal_01a26a7a"
OUT = PILOT / "out"
PRIOR = 44.9260264273898


def check(cond, reason):
    if not cond:
        raise ValueError(reason)


def save(path, obj):
    tmp = path.with_suffix(".partial")
    with tmp.open("x") as f:
        json.dump(obj, f, allow_nan=False, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, path)  # exclusive publication on the shared mount
    tmp.unlink()


def reserve(stage, start, end, workers):
    size, seconds = LIMITS[stage]
    n = end-start
    check(0 <= start < end <= size and 1 <= workers <= n, "range")
    waves = math.ceil(n/workers)
    cap = waves * seconds + 20
    check(cap*workers <= n*(seconds+20)*1.20, "excessive idle wave")
    return cap


def claim(out, stage, start, end):
    # A partial claim is intentionally sticky after failure.
    for i in range(start, end):
        (out/f"{stage}-{i:03}").mkdir()


def check_release(pin):
    check(Path.cwd().resolve() == PILOT / "code", "wrong deployment")
    raw = Path("release.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == pin, "release changed")
    release = json.loads(raw)
    check(re.fullmatch("[0-9a-f]{40}", release["commit"]), "revision")
    for name, expected in release["files"].items():
        check(hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name)
    return release["commit"]


def barrier(stage, cutoff_pin):
    if stage != "target":
        check(not cutoff_pin, "unexpected cutoff")
        return None
    raw = (OUT/"cutoff.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == cutoff_pin, "cutoff changed")
    from postseal_external import finalize
    rows = [json.loads((OUT/f"cal-{i:03}/result.json").read_bytes()) for i in range(60)]
    obj = json.loads(raw)
    check(finalize(rows) == obj, "calibration mismatch")
    return obj


def one(stage, i):
    path = OUT/f"{stage}-{i:03}"
    if stage == "grid":
        from postseal_grid import run
        row = run(i, BASE)
    else:
        from postseal_external import run
        cutoff = json.loads(sys.stdin.read())
        row = run(stage, i, BASE, cutoff)
    check(row["i"] == i, "foreign item")
    save(path/"result.json", row)
    check(row.get("ok", True), "failed item")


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
    cap = reserve(a.stage, a.start, a.end, a.workers)
    check(PRIOR+1.2*sum(n*(s+20) for n,s in LIMITS.values())/3600 < 60, "budget")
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
            dest = OUT/f"{a.stage}-{i:03}"
            try:
                with (dest/"worker.log").open("xb") as log:
                    proc = subprocess.run([sys.executable, "-B", "-c",
                        "from postseal_shard import one;import sys;one(sys.argv[1],int(sys.argv[2]))",
                        a.stage, str(i)], input=json.dumps(cutoff).encode(), stdout=log,
                        stderr=subprocess.STDOUT, timeout=max(0.01, min(LIMITS[a.stage][1],
                                                              began+cap-5-time.monotonic())))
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
