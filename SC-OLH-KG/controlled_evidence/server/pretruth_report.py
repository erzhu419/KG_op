"""Descriptive verification-only projection. No truth access or release authority.

One scheduleurm CPU coordinator in SC-OLH-KG. Use the controller's interpreter
with -I -B -X pycache_prefix=/dev/null/paper1 and independently retained hashes.
Inputs end at the verification seal. All dispatch receipts must already exist.
Do not invoke this from a stage that performs any experiment or audit.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import pickletools
import re
import socket
import sys
from types import SimpleNamespace

RELEASE = "e6bdf33701b97d43c9604bd2f6dcca7ed0d3f36ee9558836efd1cabe87760c41"
GRID = "OPSD_EuroGrid"
FAC = "FACSIZE-Ext"
SIZE = {"Inventory_CrossHorizon": 24, "Queueing_CrossHorizon": 24,
        "Traffic_Ingolstadt": 24, GRID: 14, FAC: 24}
NEW = ("Unary36", "NoWhitening", "NoPruning", "NoLowpass")
REF = ("ColdInit-MetaPrior-SURE-ECKG", "ColdInit-SourceBasisWeak-ECKG", "ColdPsi-TargetGP-ECKG")
BRANCH = {"warm": ("SingleSlotKG-Trace", "SingleSharedFallback-Trace", "CascadeKG-Trace"),
          "cold": ("SingleSlotKG-ColdTarget", "SingleSharedFallback-ColdTarget", "CascadeKG-ColdTarget")}
FAC_NEW = tuple(t[1] for t in BRANCH.values())
FAC_ARMS = tuple(x for t in BRANCH.values() for x in t)
STAGES = ("source_fit", "search", "terminal", "verification", "truth")
COSTS = ("search", "verification", "operating", "law")

TELEMETRY = ("small_score", "fallback", "changed_query", "changed_policy", "changed_model_key")
HEX = re.compile(r"[0-9a-f]{64}")


def need(ok, label):
    if not ok:
        raise ValueError(label)


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, digest):
    need(path.resolve(strict=True) == path, "Indirect input")
    raw = path.read_bytes()
    need(sha(raw) == digest, "Input digest mismatch")
    return raw


def bootstrap(release):
    need(sys.flags.isolated and sys.dont_write_bytecode and sys.pycache_prefix == "/dev/null/paper1",
         "Use isolated no-bytecode interpreter and approved pycache prefix")
    env = os.environ
    need(socket.gethostname().split(".")[0] in {f"node00{i}" for i in range(1, 7)}
         and env.get("SCHEDULEURM_TASK_ID") and env.get("CUDA_VISIBLE_DEVICES") == ""
         and all(env.get(k + "_NUM_THREADS") == "1" for k in ("MKL", "OMP", "OPENBLAS", "NUMEXPR")),
         "Requires approved single-threaded scheduleurm CPU job")
    bounds = ("SHARD_START", "SHARD_END", "TOTAL_ITEMS", "WORKERS", "SHARD_INDEX", "NUM_SHARDS")
    need(tuple(int(env["SCHEDULEURM_CPU_" + k]) for k in bounds) == (0, 1, 1, 1, 0, 1),
         "Must be a single coordinator")
    root = Path.cwd()
    manifest = pinned(root / "controlled_extensions/RELEASE.sha256", release)
    sources = {}
    for line in manifest.decode().splitlines():
        expected, name = line.split("  ", 1)
        file = (root.parent / name[3:] if name.startswith("../scripts/") else root / name)
        need(file.is_relative_to(root.parent) and name.endswith(".py"), "Wrong source")
        mod = name.removeprefix("../scripts/")[:-3].removesuffix("/__init__").replace("/", ".")
        need(mod not in sources and mod not in sys.modules, "Ambiguous source")
        sources[mod] = str(file), pinned(file, expected)
    need(len(sources) == 57, "Unexpected release inventory")

    class Loader(importlib.machinery.SourceFileLoader):
        def get_code(self, fullname):
            filename, data = sources[fullname]
            return compile(data, filename, "exec", dont_inherit=True)

    class Reader(importlib.machinery.PathFinder):
        @classmethod
        def find_spec(cls, fullname, path=None, target=None):
            if fullname in sources:
                filename = sources[fullname][0]
                return importlib.util.spec_from_file_location(
                    fullname, filename, loader=Loader(fullname, filename))
            if fullname.split(".")[0] in {"data", "v2_or", "controlled_extensions"}:
                raise ImportError("Unreviewed source")
            paths = [x for x in (sys.path if path is None else path)
                     if x and not Path(x).is_relative_to(root.parent)]
            return importlib.machinery.PathFinder.find_spec(fullname, paths, target)

    sys.meta_path[sys.meta_path.index(importlib.machinery.PathFinder)] = Reader
    from controlled_extensions import execution as e, contract as c
    e._scheduled()
    need(c.ROOT == root and e.ORDER == STAGES, "Wrong release root or stage order")
    return e, c


def identities(rosters, c):
    """Only release ordinal labels, plus a fixed digest of each private stream."""
    grouped = defaultdict(list)
    for cohort in (c.META, c.FAC):
        for cell in rosters[cohort]:
            need(cell.seed == cell.rep_seed+10007*cell.index, "Stream seed mismatch")
            grouped[(cell.family, cell.index)].append(cell)
    labels = {}
    task_order = sorted(grouped, key=lambda k: sha(encode(["task-v1", k, grouped[k][0].task_id])))
    for j, key in enumerate(task_order, 1):
        pair = sorted(grouped[key], key=lambda t: sha(encode(["stream-v1", vars(t)])))
        need(len(pair) == 2 and pair[0].rep_seed != pair[1].rep_seed
             and len({(r.task_id, r.fingerprint, r.audit_seed) for r in pair}) == 1, "Task pairing")
        for s, cell in enumerate(pair, 1):
            labels[cell] = (j, s, sha(encode(["pair-v1", vars(cell)])))
    need(len(labels) == 220, "Wrong roster size")
    return labels


def tabulate(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def save(directory, filename, raw):
    path = directory / filename
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    pinned(path, sha(raw))
    return sha(raw)



def ledger_projection(raw, fac):
    """Hash complete legacy bytes elsewhere. Decode only named fields here.

    Both pinned CSV exports use plain fields through the last projected column.
    Skip all unselected bytes, including all audit results and costs of deployment.
    The quoted JSON suffix of the META export is beyond the scanned columns.
    """
    names = ["target_task_idx", "task_id", "rep_seed", "audit_seed", "method_name",
             "certified", "selected_slot", "search_calls_used", "verification_calls_used",
             "total_target_calls"]
    names += (["cell_seed", "task_fingerprint", "small_score_le_1e14_steps",
               "actual_tiebreak_fallback_steps"] if fac else ["family", "seed", "search_seed", "verif_seed"])
    lines = io.BytesIO(raw)
    header = lines.readline().strip().decode("ascii").split(",")
    columns = {header.index(k): k for k in names}
    need(len(columns) == len(names), "Duplicate field")
    for line in lines:
        row, start = {}, 0
        for index in range(max(columns)+1):
            end = line.find(b",", start)
            need(end >= start and line.find(b'"', start, end) == -1, "Changed ledger layout")
            if index in columns:
                row[columns[index]] = line[start:end].decode("utf-8")
            start = end + 1
        yield row


def historical(c, labels):
    rows = []
    for cohort in (c.META, c.FAC):
        fac = cohort == c.FAC
        data = pinned(c.ROOT/"paper_artifacts"/cohort/"per_run_ledger.csv", c.LEDGER[cohort])
        accepted = set(FAC_ARMS)-set(FAC_NEW) if fac else set(REF)
        for row in ledger_projection(data, fac):
            arm = row["method_name"]
            if arm not in accepted:
                continue
            cell = c.Cell(row.get("family", FAC), int(row["target_task_idx"]), row["task_id"],
                          int(row["rep_seed"]), int(row["cell_seed" if fac else "seed"]),
                          int(row["audit_seed"]), row.get("task_fingerprint", ""))
            need(cell in labels and (fac or (int(row["search_seed"]) == cell.seed+100003 and
                 int(row["verif_seed"]) == cell.seed+200007)), "Historical pair mismatch")
            slot = int(row["selected_slot"]) if row["selected_slot"] else None
            calls = int(row["verification_calls_used"])
            need(row["certified"] == str(slot is not None) and int(row["search_calls_used"]) == 136
                 and int(row["total_target_calls"]) == 136+calls, "Historical counters")
            counts = None
            if fac:
                small = int(row["small_score_le_1e14_steps"])
                triggered = int(row["actual_tiebreak_fallback_steps"])
                need(0 <= small <= 60 and triggered == (small if arm.startswith("CascadeKG-") else 0),
                     "Historical FACSIZE thresholds")
                counts = (small, triggered, None, None, None)
            rows.append(project(cell, labels[cell], arm, False, slot, calls, counts))
    need(len(rows) == 708, "Missing historical rows")
    return rows


def step_prefix(handle):
    """Parse only the scalar pickle-v5 prefix, ending at the first APPENDS.

    No unpickling, no Python objects instantiated from the stream. The Cell
    object is represented by a plain dict. Never request the bytes following
    the 60-element steps list. Require the exact worker._packet key order.
    """
    stack, memo = [], []
    mark, typ, cell = object(), object(), object()
    order = ["cell", "arm", "stage", "counts", "fees", "steps"]
    for op, arg, pos in pickletools.genops(handle):
        name = op.name
        need(pos < 65536 and len(stack) <= 160 and len(memo) < 1200, "Unexpected prefix size")
        if name == "PROTO":
            need(arg == 5 and pos == 0, "Unexpected packet encoding")
        elif name == "FRAME":
            continue
        elif name in ("SHORT_BINUNICODE", "BINUNICODE", "BININT", "BININT1", "BININT2", "LONG1", "BINFLOAT"):
            stack.append(arg)
        elif name in ("NEWTRUE", "NEWFALSE", "NONE"):
            stack.append({"NEWTRUE": True, "NEWFALSE": False, "NONE": None}[name])
        elif name == "MEMOIZE":
            memo.append(stack[-1])
        elif name in ("BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
        elif name == "STACK_GLOBAL":
            need(stack[-2:] == ["controlled_extensions.contract", "Cell"], "Unexpected prefix type")
            stack[-2:] = [typ]
        elif name == "NEWOBJ":
            need(stack[-2:] == [typ, ()], "Unsupported object")
            stack[-2:] = [cell]
        elif name == "BUILD":
            need(stack[-2] is cell and type(stack[-1]) is dict, "Invalid Cell")
            del stack[-2]
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            size = int(name[-1])
            stack[-size:] = [tuple(stack[-size:])]
        elif name in ("EMPTY_DICT", "EMPTY_TUPLE", "EMPTY_LIST", "MARK"):
            if name == "EMPTY_LIST":
                need(len(stack) == 13 and stack[2::2] == order, "Missing steps prefix")
            stack.append({"EMPTY_DICT": {}, "EMPTY_TUPLE": (), "EMPTY_LIST": [], "MARK": mark}[name])
        elif name == "SETITEM":
            stack[-3][stack[-2]] = stack[-1]
            del stack[-2:]
        elif name in ("SETITEMS", "APPENDS"):
            idx = len(stack)-1-stack[::-1].index(mark)
            values = stack[idx+1:]
            del stack[idx:]
            if name == "SETITEMS":
                need(idx != 1 and type(stack[-1]) is dict, "Unexpected end of prefix")
                stack[-1].update(zip(values[::2], values[1::2], strict=True))
            else:
                need(len(stack) == 14 and stack[2::2] == order and stack[-1] == [] and len(values) == 60,
                     "Invalid steps list")
                stack[-1] = values
                return dict(zip(stack[2::2], stack[3::2], strict=True))
        else:
            raise ValueError("Unsupported packet prefix opcode")
    raise ValueError("Missing steps")


def read_trace(path, stage, cell, arm, meta):
    stream = path / "payload.pkl"
    need(stream.resolve(strict=True) == stream, "Indirect packet")
    with stream.open("rb", buffering=0) as handle:
        prefix = step_prefix(handle)
    need(prefix["cell"] == vars(cell) and prefix["stage"] == stage and prefix["arm"] == arm
         and encode(prefix["counts"]) == encode(meta["counts"]) and prefix["fees"] == meta["fees"],
         "Packet prefix mismatch")
    return prefix["steps"]


def step_counts(steps):
    values = [0]*5
    hashes = ("raw_policy_sha", "chosen_policy_sha", "raw_model_sha", "chosen_model_sha")
    for x in steps:
        need(set(x) == {"raw_max", "raw_query", "chosen_query", "fallback", *hashes}
             and all(HEX.fullmatch(x[k]) for k in hashes)
             and all(type(x[k]) is int and 0 <= x[k] < 160 for k in ("raw_query", "chosen_query"))
             and math.isfinite(x["raw_max"]), "Malformed trace")
        flags = [x["raw_max"] <= 1e-14, x["fallback"]] + [
            x["raw_"+k] != x["chosen_"+k] for k in ("query", "policy_sha", "model_sha")]
        need(flags[0] is flags[1] and all(not q or p for p, q in zip(flags, flags[1:])), "Fallback indicators")
        values = [n+int(v) for n, v in zip(values, flags, strict=True)]
    return values


def checked_json(path):
    need(path.resolve(strict=True) == path, "Indirect metadata")
    return json.loads(path.read_bytes())


def registration(e, c, run_sha):
    root = e.CAMPAIGN/"run"
    manifest = json.loads(pinned(root/"manifest.json", run_sha))
    need(manifest["schema"] == 1 and manifest["runtime"] == e._runtime() and manifest["root"] == str(root)
         and checked_json(e.CAMPAIGN/"controlled-ab.registration") == dict(root=str(root), sha=run_sha),
         "Run identity mismatch")
    rosters = {k: tuple(c.Cell(**cell) for cell in manifest["rosters"][k]) for k in (c.META, c.FAC)}
    for name, roster in rosters.items():
        c.check_roster(name, roster)
    return rosters


def verify_stage(e, name, parent, run_sha, expected, previous):
    root = e.CAMPAIGN/"run"/name
    rows = checked_json(root/"seal.json")
    seal = e._digest(rows)
    record = checked_json(e.CAMPAIGN/"dispatch"/("verify-"+name)/"done.json")
    need(record["mode"] == "verify" and record["stage"] == name and record["release"] == RELEASE
         and record["run"] == run_sha and record["receipt"] == record["seal"] == seal
         and record["parent"] == parent and record["records"] == len(rows) == len(expected),
         "Wrong seal or verification receipt")
    need({p.name for p in root.iterdir() if p.is_dir()} == {f"{i:04d}" for i in range(len(rows))},
         "Unmatched claims")
    paid = dict.fromkeys(COSTS, 0)
    traces = {}
    reused = 0
    for i, ((arm, target), r) in enumerate(zip(expected, rows, strict=True)):
        source = name == "source_fit"
        directory = root/f"{i:04d}"
        identity = {"arm": arm, "stage": name, "index": i, "family": target if source else target.family}
        if not source:
            identity["cell"] = vars(target)
        need(r["status"] == "complete" and r["stage"] == name and r["parent"] == parent
             and r["arm"] == arm and (r["family"] == target if source else r["cell"] == vars(target))
             and not (directory/"failed.json").exists(), "Changed stage identity")
        meta = json.loads(pinned(directory/"complete.json", r["output"]))
        claim = json.loads(pinned(directory/"claimed.json", meta["claim"]))
        pinned(directory.with_suffix(".started"), meta["claim"])
        need(claim["job"] == identity and claim["run"] == run_sha and claim["parent"] == parent
             and not meta["audits"] and HEX.fullmatch(meta["payload"]), "Wrong claim or early request")
        meter = e.Meter.read(directory)
        need(meta["fees"] == meter.settled() == {k: r.get(k, 0) for k in COSTS}
             and sha(encode(meter.events)) == meta["events"], "Prefix fee mismatch")
        for k in COSTS:
            paid[k] += meta["fees"][k]
        if source:
            reuse = target != GRID and arm != "Unary36"
            need(meta["reused_model"] is reuse and not meta["counts"], "Wrong fit origin")
            reused += int(reuse)
            continue
        rec = e._receipt(r)
        e.s._counts(rec, None if previous is None else e._receipt(previous[i]))
        need(meta["reused_model"] is False and all(r[k] == val for k, val in meta["counts"].items()),
             "Wrong slot receipt")
        if target.family == FAC:
            traces[i] = read_trace(directory, name, target, arm, meta)
    need(record["physical"] == record["logical"] == paid and not paid["law"] and not paid["operating"]
         and record["reused_models"] == reused == (9 if name == "source_fit" else 0),
         "Stage totals mismatch")
    return rows, traces, dict(parent=parent, seal=seal, records=len(rows), paid=paid, reused_models=reused)


def new_records(e, c, run_sha, seal, rosters, labels):
    sources = [(arm, domain) for domain in c.ARCHIVES for arm in NEW]
    pairs = [(arm, cell) for name, arms in ((c.META, NEW), (c.FAC, FAC_NEW))
             for cell in rosters[name] for arm in arms]
    need(len(pairs) == 784 and len(sources) == 16, "Wrong new roster size")
    parent, prev, reference = run_sha, None, None
    stages = {}
    for name in STAGES[:4]:
        fitting = name == "source_fit"
        records, traces, stages[name] = verify_stage(e, name, parent, run_sha, sources if fitting else pairs, prev)
        parent = stages[name]["seal"]
        if not fitting:
            need(len(traces) == 96 and (reference is None or traces == reference),
                 "FACSIZE steps differ across stages")
            reference, prev = traces, records
    need(parent == seal, "Verification seal mismatch")
    rows = []
    for i, ((arm, cell), r) in enumerate(zip(pairs, prev, strict=True)):
        flags = step_counts(reference[i]) if cell.family == FAC else None
        rows.append(project(cell, labels[cell], arm, True, r["selected"], r["verification"], flags))
    return rows, stages


def project(cell, label, arm, fresh, slot, fee, flags):
    need(fee in {None: (112,240,380), 0: (112,240), 1: (240,), 2: (380,)}.get(slot, ()),
         "Impossible selected slot or fee")
    need((flags is not None) == (cell.family == FAC), "Wrong trace coverage")
    task, stream, pair_sha = label
    item = dict(domain=cell.family, task=task, stream=stream, pair_sha=pair_sha, arm=arm,
                new=fresh, certified=slot is not None, abstained=slot is None, slot=slot,
                search=136, verification=fee, online=136+fee)
    item.update(dict(zip(TELEMETRY, flags or [None]*5, strict=True)))
    return item


def check_panel(rows):
    roster, labels = defaultdict(set), {}
    for r in rows:
        domain, task, stream, arm = (r[k] for k in ("domain", "task", "stream", "arm"))
        key = (domain, task)
        need(domain in SIZE and stream in (1,2) and arm in (FAC_ARMS if domain == FAC else NEW+REF)
             and r["new"] == (arm in NEW+FAC_NEW)
             and labels.setdefault((key, stream), r["pair_sha"]) == r["pair_sha"]
             and (stream, arm) not in roster[key], "Duplicate or mispaired row")
        roster[key].add((stream, arm))
    need(Counter(k[0] for k in roster) == SIZE and len(rows) == 1492 and sum(r["new"] for r in rows) == 784
         and len(labels) == len(set(labels.values())) == 220, "Incomplete paired experiment")
    for (f, _), entries in roster.items():
        need(entries == {(s, a) for s in (1, 2) for a in (FAC_ARMS if f == FAC else NEW+REF)},
             "Missing arm or stream")


def summary(rows):
    n = len(rows)
    certified = sum(r["certified"] for r in rows)
    result = dict(streams=n, certified=certified, abstained=n-certified, certification_rate=certified/n,
                  abstention_rate=(n-certified)/n,
                  selected_slot={str(i): sum(r["slot"] == i for r in rows) for i in range(3)},
                  verification_histogram={str(i): sum(r["verification"] == i for r in rows)
                                          for i in (112, 240, 380)},
                  **{k: sum(r[k] for r in rows) for k in ("search", "verification", "online")})
    if all(r["domain"] == FAC for r in rows):
        result["steps"] = dict(total=60*n)
        for k in TELEMETRY:
            values = [r[k] for r in rows]
            result["steps"][k] = None if None in values else sum(values)
    return result


def describe(rows, stages):
    check_panel(rows)
    by_arm, by_domain = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_arm[r["arm"]].append(r)
        by_domain[r["domain"]][r["arm"]].append(r)
    totals = {key: summary([r for r in rows if r["new"] is flag])
              for key, flag in (("new", True), ("historical", False))}
    need(totals["new"]["search"] == stages["search"]["paid"]["search"] == 106624
         and totals["new"]["verification"] == stages["verification"]["paid"]["verification"] <= 297920
         and totals["new"]["online"] <= 404544, "Wrong new online fee")
    return dict(totals=totals, arms={k: summary(v) for k,v in by_arm.items()},
                domains={f: {k: summary(v) for k, v in arms.items()} for f, arms in by_domain.items()},
                groups={name: {key: summary([r for r in rows if r["new"] is flag and (r["domain"]==FAC) == fac])
                               for key, flag in (("new", True), ("historical", False))}
                        for name, fac in (("structure", False), ("facsize", True))},
                facsize_steps={branch: {arm: summary(by_arm[arm])["steps"] for arm in arms}
                               for branch, arms in BRANCH.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("--release", "--run-sha", "--seal"):
        parser.add_argument(arg, required=True)
    parser.add_argument("--output", default="pretruth_report_v1", help="New leaf directory in campaign")
    args = parser.parse_args()
    need(args.release == RELEASE and HEX.fullmatch(args.run_sha) and HEX.fullmatch(args.seal),
         "Require independent release, run and verification digests")
    need(re.fullmatch(r"pretruth_report_[a-z0-9_-]{1,60}", args.output), "Invalid output leaf")
    e, c = bootstrap(args.release)
    out = e.CAMPAIGN/args.output
    need(out.parent.resolve(strict=True) == out.parent and not os.path.lexists(out), "Output exists or redirected")
    rosters = registration(e, c, args.run_sha)
    labels = identities(rosters, c)
    fresh, stages = new_records(e, c, args.run_sha, args.seal, rosters, labels)
    rows = sorted(fresh+historical(c, labels), key=lambda x: (x["task"], x["stream"], x["arm"]))
    report = describe(rows, stages)
    report.update(status="descriptive_only", primary_comparisons="unresolved",
                  release=RELEASE, run_sha=args.run_sha, verification_seal=args.seal,
                  ledger_sha=c.LEDGER, stages=stages, new_source_calls=0, new_fits=7,
                  notes=[
                      "Coverage ends at verification. No deployment costs, audit outcomes or formal tests.",
                      "Certification or abstention is not an operating safety or cost comparison.",
                      "Each task has two streams. Arm counts are descriptive and streams are paired.",
                      "Slot numbering starts at zero. A blank slot denotes abstention.",
                      "Search and verification count calls. Historical costs are separate from new expenses.",
                      "Small scores are at most 1e-14. Fallback counts use each arm's own trigger.",
                      "Five step fields apply only to FACSIZE. Missing historical change counts are unknown.",
                      "A changed query index need not change the exact policy or the rounded model key.",
                      "Only whitelisted historical ledger fields were decoded after checking opaque file hashes.",
                      "FACSIZE steps were matched across three packet prefixes. No payload was unpickled.",
                      "Whole packet hashes rely on prior verification receipts. Only prefixes were examined here.",
                      "The external controller must authenticate task identities and scheduler exits separately."])
    out.mkdir(mode=0o700)
    hashes = {"pairs.csv": save(out, "pairs.csv", tabulate(rows)),
              "summary.json": save(out, "summary.json", encode(report)+b"\n")}
    done = dict(status="descriptive_only", files=hashes, observations=len(rows), release=RELEASE,
                run_sha=args.run_sha, verification_seal=args.seal)
    digest = save(out, "done.json", encode(done)+b"\n")
    for name in (*hashes, "done.json"):
        (out/name).chmod(0o400)
    out.chmod(0o500)
    print(encode(dict(done, done_sha256=digest)).decode())


if __name__ == "__main__":
    main()

