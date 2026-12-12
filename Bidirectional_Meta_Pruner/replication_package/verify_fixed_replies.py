"""Deterministic query counts and evidence loss on existing EB replies only."""
import json
from math import isfinite, fsum

from verify_calibration import DIGEST, GRID, require, resolve_rank
from verify_diagnostics import PACKET_SHA as EXTERNAL, pinned
from verify_erasure import certificate
from verify_interleave import compare
from verify_prospective import PACKET_SHA as PILOT
from verify_rank_ratio import probe_path, priced_rank, certificate_cost

K, TOP = 58, len(GRID)-1
TIMING = "1cd26292e5c180c542e33226d4a63dbcafd5433decaba859dfb2d7f11d5d47f6"


def panels():
    ids = json.loads(pinned("calibration_indices.json", DIGEST))
    timings = json.loads(pinned("probe_timing.json", TIMING))
    require(len(ids) == len(timings) == 360, "Missing EB inputs")
    for j in range(0, 360, 60):
        name, archive = ids[j][:2]
        group = []
        for i in range(60):
            uid, ref, (u, v, probes), *_ = timings[j+i]
            row = ids[j+i]
            require([name, archive, i, uid, u, v] == row[:6] and
                    [[r[0], r[2]] for r in probes] == row[7], "Probe linkage")
            group.append((ref, u, v, probes))
        yield f"{name}_{archive}", group

    def extract(records):
        return [(p["grid_idx"], p["wall_sec"], p["probe_status"], p["u_best"], p["l_best"])
                for p in records]

    topology = json.loads(pinned("diagnostics.json", EXTERNAL))
    yield "sioux_falls", [(r["l_ref"], r["idx_wit"], r["best_idx"], extract(r["probes"]))
                          for r in topology["cal"]]
    # Never fill the missing branches in Partial from a separately timed run.
    pilot = json.loads(pinned("prospective.json", PILOT))
    yield "pilot_full", [(r["l_ref"], r["idx_wit"], p["full"]["idx"], extract(p["full"]["probes"]))
                         for r, p in zip(pilot["ref"], pilot["paired"])]


def evidence_path(ref, initial, probes):
    """Charge every step. Use only ordered, on-time numerical evidence."""
    left, right = 0, initial
    path = [(0, left, right)]
    for j, (mid, dt, reply, upper, lower) in enumerate(probes, 1):
        ordered = upper is None or lower is None or lower <= upper
        if dt <= 10 and ordered:
            if reply == "found":
                require(upper is not None and 0 < upper <= 1.01*ref, "Invalid witness")
                right = min(right, mid)
            elif reply == "proven_excluded":
                require(lower is not None and isfinite(lower) and lower > 1.01*ref,
                        "Invalid exclusion")
                left = max(left, mid+1)
            else:
                require(reply == "unresolved", "Unknown reply")
        require(left <= right, "Inconsistent inner evidence")
        path.append((j, left, right))
    return path


def minima(paths, clocks):
    timed = [[(s, lo, hi) for s, (_, lo, hi) in zip(row, path)] for row, path in zip(clocks, paths)]
    out = {}
    for label, loss, keep in (("ordinary", 0, False), ("erase", 1, False), ("retain", 1, True)):
        a, b = [certificate(p, K, loss, TOP, keep_initial=keep) for p in (paths, timed)]
        require((a["lo"], a["hi"]) == (b["lo"], b["hi"]), "Price-dependent identification")
        out[label] = dict(lo=a["lo"], hi=a["hi"], calls=a["cost"], seconds=b["cost"])
    return out


def audit(group):
    require(len(group) == 60, "Incomplete fold")
    u, v = [[r[i] for r in group] for i in (1, 2)]
    paths, inner, clocks = [], [], []
    for ref, initial, last, probes in group:
        paths.append(probe_path(initial, last, [(m, reply) for m, _, reply, *_ in probes]))
        inner.append(evidence_path(ref, initial, probes))
        row = [0.]
        for p in probes:
            require(0 < p[1] and isfinite(p[1]), "Bad probe clock")
            row.append(row[-1]+p[1])
        clocks.append(row)
    result = compare(paths, K)
    q, used = resolve_rank(u, K, v.__getitem__)
    value, partial = priced_rank(u, K, lambda i, t: t, lambda i, t: paths[i][t][1:])
    whole = [len(p)-1 if i in used else 0 for i, p in enumerate(paths)]
    require(result["q"] == q == value and result["partial"] == sum(partial)
            and result["whole"] == sum(whole), "Frozen control mismatch")
    depths = dict(whole=whole, partial=partial, merged=result.pop("depths"))
    seconds = {key: fsum(row[t] for row, t in zip(clocks, d)) for key, d in depths.items()}
    procedure = minima(paths, clocks)
    require(procedure["ordinary"]["calls"] == certificate_cost(u, v, K, paths)
            <= min(result[key] for key in depths), "Inconsistent hindsight optimum")
    return dict(orders=result, selected_probe_seconds=seconds,
                recorded=procedure, inner=minima(inner, clocks))


def initial_backup():
    """Count the 60 possible single losses, preserving the position of each record."""
    p = json.loads(pinned("prospective.json", PILOT))
    init = [r["idx_wit"] for r in p["ref"]]
    q, read = resolve_rank(init, K, lambda i: p["paired"][i]["full"]["idx"])
    full = [pair["full"]["probes"] for pair in p["paired"]]
    partial = [[] for _ in init]
    for x in p["partial"][0]["trace"]:
        partial[x["i"]].append(x)
    whole = [row if i in read else [] for i, row in enumerate(full)]
    out = {}
    for name, logs in (("full", full), ("whole", whole), ("partial", partial)):
        lo, hi = [], []
        for ref, probes in zip(p["ref"], logs):
            info = [(x["grid_idx"], x["wall_sec"], x["probe_status"], x["u_best"], x["l_best"])
                    for x in probes]
            _, a, b = evidence_path(ref["l_ref"], ref["idx_wit"], info)[-1]
            lo.append(a)
            hi.append(b)
        require(sorted(lo)[K-1] == sorted(hi)[K-1] == q, "Missing original evidence")
        count = {}
        for label, restored in (("erase", [TOP]*len(init)), ("retain", init)):
            count[label] = sum(sorted(lo[:i]+[0]+lo[i+1:])[K-1] ==
                               sorted(hi[:i]+[x]+hi[i+1:])[K-1] == q
                               for i, x in enumerate(restored))
        count["touched"] = sum(bool(v) for v in logs)
        count["retain_touched"] = count["retain"]-(len(init)-count["touched"])
        out[name] = count
    require(out == {
        "full": {"erase": 60, "retain": 60, "touched": 60, "retain_touched": 60},
        "whole": {"erase": 57, "retain": 57, "touched": 7, "retain_touched": 4},
        "partial": {"erase": 0, "retain": 53, "touched": 11, "retain_touched": 4},
    }, "Loss counts under backed-up inputs")
    return out


def pilot_contrasts(panel):
    """The same probe prices on both orders, separate from independently timed calls."""
    data = json.loads(pinned("prospective.json", PILOT))
    seq, = data["partial"]
    full = [pair["full"]["probes"] for pair in data["paired"]]
    depth = [0]*len(full)
    for x in seq["trace"]:
        i = x["i"]
        y = full[i][depth[i]]
        require(all(x[key] == y[key] for key in ("grid_idx", "probe_status")),
                "Inconsistent probe prefix")
        depth[i] += 1
    init = [row["idx_wit"] for row in data["ref"]]
    paths = [probe_path(u, pair["full"]["idx"],
                        [(x["grid_idx"], x["probe_status"]) for x in row])
             for u, pair, row in zip(init, data["paired"], full)]
    cutoff, replay = priced_rank(init, K, lambda i, t: t, lambda i, t: paths[i][t][1:])
    require(replay == depth and cutoff == seq["idx"], "Different sequential prefixes")
    times = panel["selected_probe_seconds"]
    probe_cost = fsum(x["wall_sec"] for row, t in zip(full, depth) for x in row[:t])
    require(abs(times["partial"]-probe_cost) < 1e-10, "Different probe charges")
    q = panel["orders"]["q"]
    upper = {i for i, hi in enumerate(seq["hi"]) if hi <= q}
    lower = {i for i, lo in enumerate(seq["lo"]) if lo >= q}
    support = [len(upper), len(lower), len(upper & lower), len(upper | lower)]
    require(support == [58, 3, 1, 60], "Single-loss support")
    jobs = data["target"]
    require(len(jobs) == 48, "Missing pilot targets")
    same = (times["whole"]-times["partial"])/len(jobs)
    change = fsum(t["arms"]["full"]["score_s"]-t["arms"]["partial"]["score_s"]
                  for t in jobs)/len(jobs)
    independent = fsum(x["wall_sec"] for x in seq["trace"])
    require((round(same, 4), round(same+change, 5), round(independent, 2),
             round(seq["wall_sec"], 2)) == (.0533, .00086, 27.05, 27.08),
            "Changed pilot price contrast")
    return dict(upper_lower_intersection_union=support, full_log_common_service_s=same,
                full_log_separate_service_s=same+change, independent_probes_s=independent,
                independent_including_overhead_s=seq["wall_sec"])


def verify():
    rows = {name: audit(group) for name, group in panels()}
    expected = {
        # q, whole, partial, merged, no lead, ordinary minimum, protected minimum
        "mmcn_p1_0": (9, 42, 23, 37, 37, 15, None),
        "mmcn_p1_1": (13, 12, 10, 12, 12, 10, None),
        "mmcn_p1_2": (10, 37, 32, 48, 48, 17, 23),
        "mcnf_b_0": (7, 14, 7, 12, 12, 6, None),
        "mcnf_b_1": (9, 16, 12, 19, 19, 8, None),
        "mcnf_b_2": (8, 24, 18, 28, 28, 9, None),
        "sioux_falls": (15, 12, 180, 12, 20, 12, 16),
        "pilot_full": (9, 26, 21, 34, 34, 12, 17),
    }
    require(list(rows) == list(expected), "Fixed reply roster")
    prices = [(33.53, None), (44.07, None), (15.02, 27.97), (48.68, None),
              (80.07, None), (75.05, None), (30.52, 40.72), (9.68, 24.85)]
    shared = [9, 8, 16, 2, 5, 8, 3, 8]
    for i, (name, row) in enumerate(rows.items()):
        methods, recorded, inner = row["orders"], row["recorded"], row["inner"]
        counts = tuple(methods[key] for key in ("q", "whole", "partial", "merged", "cold_merged"))
        optimum = tuple(recorded[k]["calls"] for k in ("ordinary", "erase"))
        require(counts+optimum == expected[name], "Prefix comparison changed")
        require(recorded["retain"]["calls"] == optimum[1] and
                recorded["retain"]["seconds"] == recorded["erase"]["seconds"],
                "Changed minimum after backup")
        require(methods["shared_fee"] == shared[i] and
                methods["warmup"] == (12 if name == "sioux_falls" else 0), "Overlap or lead")
        for key, price in zip(("ordinary", "erase"), prices[i]):
            amount = recorded[key]["seconds"]
            require((None if amount is None else round(amount, 2)) == price, "Historical minimum")
        for label in ("ordinary", "erase", "retain"):
            require(inner[label]["lo"] <= recorded[label]["lo"] <=
                    recorded[label]["hi"] <= inner[label]["hi"], "Inner interval too narrow")
        require((inner["erase"]["calls"] is not None) == (name in ("mmcn_p1_2", "pilot_full")),
                "Change in protected inner certificates")
    require(round(rows["pilot_full"]["selected_probe_seconds"]["partial"], 2) == 30.39,
            "Pilot full-log replay")
    require([rows["sioux_falls"]["inner"]["ordinary"][k] for k in ("lo", "hi")] == [14, 15],
            "Transfer envelope")
    pilot = rows["pilot_full"]
    require([round(pilot["inner"][k]["seconds"], 2) for k in ("ordinary", "erase")] ==
            [9.68, 24.85], "Pilot evidence prices")
    require(round(fsum(v["selected_probe_seconds"]["merged"] for v in list(rows.values())[:6]),
                  2) == 628.15, "Merged probe timing")
    return dict(panels=rows, pilot_single_losses=initial_backup(),
                pilot_contrasts=pilot_contrasts(pilot))


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
