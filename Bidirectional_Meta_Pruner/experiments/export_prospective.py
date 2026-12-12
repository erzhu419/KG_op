"""Export only compact, anonymous numerical records. Require all provenance checks first."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from prospective_shard import LIMITS, reserve, seal, read_rows, check


def load(path):
    return json.loads(path.read_bytes())


def export(root):
    commit = "653a24d9206d1199d709d1df31dc8d13c5cc7b25"
    release = "80720735b49678835eefe4eeedc5d4efdb744918c06b88debc1eae272afb5491"
    out = root/"out"
    manifest = root/"code/release.json"
    check(sha256(manifest.read_bytes()).hexdigest() == release and
          load(manifest)["commit"] == commit, "release pin")
    tasks, exits = load(root/"taskmeta"), load(root/"exits")
    check(len(tasks) == len(exits) == len(set(t["id"] for t in tasks)), "execution ledger")
    phases = {s: [] for s in LIMITS}
    pins = {}
    for st in ("ref", "cal"):
        raw = (root/(st+".json")).read_bytes()
        check(json.loads(raw) == seal(out, st), "sealed data changed")
        pins[st] = sha256(raw).hexdigest()
    shards = []
    for t in sorted(tasks, key=lambda r: r["signature"]):
        m = re.fullmatch(r"KG_op/BMP/01a26a7a/pilot/(\w+)/(\d+)-(\d+)", t["signature"])
        check(m is not None and t["status"] == "done" and t["retry_count"] == 0, "queue")
        s, a, b = m.groups()
        i, j = int(a), int(b)
        phases[s].extend(range(i, j))
        path = out/f"shard-{s}-{i:03}-{j:03}"
        r, adm = load(path/"receipt.json"), load(path/"admission.json")
        ex = exits[t["id"]]
        check(ex["exit"] == 0 and ex["token_matched"] is True and
              ex["signature"] == t["signature"] and
              sha256((path/"receipt.json").read_bytes()).hexdigest() == ex["receipt"], "exit")
        check(r["node"] == t["node"] and r["node"] in [f"node00{k}" for k in range(1,7)]
              and r["workers"] == t["cpu_cores"] and t["est_vram_mb"] == 0 and
              r["codes"] == [0]*(j-i) and r["success"] and r["commit"] == commit and
              r["release_sha256"] == release and (s,i,j) == (r["stage"],r["start"],r["end"]) and
              all(k == "success" or r[k] == v for k,v in adm.items()), "resource identity")
        check(0 < r["wall"] <= r["cap"] == reserve(s,i,j,r["workers"])
              and r["hours"] == r["workers"]*r["wall"]/3600, "charge")
        expected = None if s == "ref" else pins["cal" if s == "target" else "ref"]
        check(r["cutoff_sha256"] == expected, "upstream identity")
        shards.append({k:r[k] for k in
                       ("stage","workers","start","end","cap","success","codes","wall","hours")})
    packet = {"shards":shards, "cutoff":load(root/"cal.json")}
    for st, (n, _) in LIMITS.items():
        check(sorted(phases[st]) == list(range(n)), "missing or duplicate allocation")
        packet[st] = read_rows(out,st)
        check(all(r["i"] == i and r.get("ok",True) for i,r in enumerate(packet[st])), "item")
    raw = json.dumps(packet,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    check(not re.search(rb"/home/|/mnt/|/tmp/|node00[0-9]|\.pkl|@|traceback",raw,re.I), "anonymity")
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("receipts",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    payload = export(args.receipts)
    args.output.write_bytes(payload)
    print(len(payload),sha256(payload).hexdigest())
