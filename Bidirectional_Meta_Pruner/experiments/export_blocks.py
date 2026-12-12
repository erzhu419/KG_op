"""Export compact scientific summaries only, after exact replay of the final cutoffs."""
from pathlib import Path
import argparse
import gzip
from hashlib import sha256
import json
import re

from block_shard import read_rows, seal
from block_contract import summarize, LIMITS, reserve


def check(x, reason):
    if not x:
        raise ValueError(reason)


def build(root, release):
    refs, cal, targets = (read_rows(root, stage) for stage in LIMITS)
    cuts = seal(refs, cal)
    previous = {}
    for name, packet in (("ref", seal(refs)), ("cal", cuts)):
        raw = (root / (name+".json")).read_bytes()
        check(raw == json.dumps(packet, sort_keys=True, allow_nan=False).encode(), name+" changed")
        previous[name] = sha256(raw).hexdigest()
    summarize(refs, cal, targets, cuts)
    shards = []
    for stage, (count, _) in LIMITS.items():
        indices = []
        for path in sorted(root.glob("shard-"+stage+"-*/receipt.json")):
            tmp = json.loads(path.read_bytes())
            up = dict(ref=None, cal=previous["ref"], target=previous["cal"])
            check(tmp["stage"] == stage and tmp["release_sha256"] == release and
                  tmp["cutoff_sha256"] == up[stage], "Shard binding")
            i, j = tmp["start"], tmp["end"]
            check(path.parent.name == f"shard-{stage}-{i:03}-{j:03}" and tmp["success"] is True and
                  tmp["codes"] == [0]*(j-i) and 0 < tmp["wall"] <= tmp["cap"] and
                  tmp["cap"] == reserve(stage, i, j, tmp["workers"]), "Invalid receipt")
            indices.extend(range(i, j))
            shards.append({k: tmp[k] for k in
                           ("stage", "start", "end", "workers", "wall", "cap", "success", "codes")})
        check(indices == list(range(count)), "Missing or overlapping ranges")
    data = dict(refs=refs, cal=cal, targets=targets, seals=cuts, shards=shards)
    raw = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    check(not re.search(rb'[/@\\]|node00|\.git|\buser(name)?\b|\bhost(name)?\b|\berror\b', raw, re.I),
          "Check for diagnostics, paths or operational information")
    return gzip.compress(raw, mtime=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("release")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    blob = build(args.root, args.release)
    with args.output.open("xb") as f:
        f.write(blob)
    print(sha256(blob).hexdigest())
