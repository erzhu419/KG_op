"""Convert a verified compact result mirror into the anonymous pilot packet.

The operator checks exit tokens separately, outside the anonymous release.
The mirror should contain cutoff.json, item result.json and shard admission
and receipt files. All solver traces and models remain on the cluster.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from postseal_external import finalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"replication_package"))
from verify_diagnostics import check, compute, LIMITS


def export(out):
    packet = {"cutoff": json.loads((out/"cutoff.json").read_bytes()), "shards": []}
    for stage, (n, _) in LIMITS.items():
        packet[stage] = [json.loads((out/f"{stage}-{i:03}/result.json").read_bytes()) for i in range(n)]
        check(len(list(out.glob(f"{stage}-*"))) == n, "Unexpected roster")
        for d in sorted(out.glob(f"shard-{stage}-*")):
            a = json.loads((d/"admission.json").read_bytes())
            r = json.loads((d/"receipt.json").read_bytes())
            check(r["stage"] == stage and d.name == f"shard-{stage}-{r['start']:03}-{r['end']:03}",
                  "Inconsistent shard identity")
            check(set(r) == {*a, "commit", "codes", "hours", "wall"} and not a["success"] and
                  all(r[k] == v for k,v in a.items() if k!="success"), "Admission or receipt mismatch")
            check(r["commit"] == "4293192ccfd41014fc2be45dd9a1fe0fba44878b", "Wrong frozen revision")
            packet["shards"].append({k:r[k] for k in (
                "stage","start","end","workers","wall","hours","cap","success",
                "codes","release_sha256","cutoff_sha256")})
    check(finalize(packet["cal"]) == packet["cutoff"], "Cutoff mismatch")
    compute(packet["shards"],packet["cutoff"])
    return json.dumps(packet, sort_keys=True, allow_nan=False, separators=(",",":")).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("destination",type=Path)
    args = cli.parse_args()
    raw = export(args.out)
    with args.destination.open("xb") as fh:
        fh.write(raw)
