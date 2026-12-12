"""One scheduleurm shard per invocation. No automatic retry or duplicate allocation."""
import argparse
import hashlib
import json
import re
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from postseal_shard import BASE, check, save, claim

PILOT = BASE / "prospective_01a26a7a"
OUT = PILOT / "out"
PRIOR = 50.94642698235081
# Seconds per allocated worker in a single wave, including shard startup.
LIMITS = {"ref": (60, 170), "paired": (60, 98), "partial": (1, 2470), "target": (48, 265)}
RESERVED = sum(n*s for n, s in LIMITS.values())


def reserve(stage, start, end, workers):
    size, seconds = LIMITS[stage]
    check(0 <= start < end <= size and 1 <= workers <= end-start, "roster")
    check((end-start) % workers == 0, "idle wave would exceed approved allocation")
    check(RESERVED <= 31320 and PRIOR+RESERVED/3600 <= 60, "budget")
    return (end-start)//workers * seconds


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


def seal(root, stage):
    from prospective_cal import _validate_row, _digest, finalize
    rows = read_rows(root, "ref")
    for i, r in enumerate(rows):
        _validate_row(i, r)
    if stage == "ref":
        return {"reference_sha256": _digest(rows)}
    check(stage == "cal", "seal type")
    return finalize(rows, read_rows(root, "paired"), read_rows(root, "partial")[0])


def barrier(stage, cutoff_pin):
    if stage == "ref":
        check(not cutoff_pin, "references have no upstream stage")
        return None
    previous = "cal" if stage == "target" else "ref"
    raw = (OUT/f"{previous}.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == cutoff_pin, "upstream seal changed")
    obj = json.loads(raw)
    check(seal(OUT, previous) == obj, "changed or incomplete inputs")
    return obj


def one(stage, i):
    from prospective_data import target, reference
    from prospective_cal import partial, paired, _digest
    path = OUT/f"{stage}-{i:03}"
    incoming = json.loads(sys.stdin.read())
    if stage == "target":
        row = target(i, BASE, incoming)
    elif stage == "ref":
        row = reference(i, BASE)
    else:
        rows = read_rows(OUT, "ref")
        check(_digest(rows) == incoming["reference_sha256"], "reference seal")
        if stage == "paired":
            row = paired(i, rows[i])
        else:
            check(stage == "partial" and i == 0, "adaptive singleton")
            row = dict(i=0, **partial(rows))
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
                        "from prospective_shard import one;import sys;one(sys.argv[1],int(sys.argv[2]))",
                        a.stage, str(i)], input=json.dumps(cutoff).encode(), stdout=log,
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
