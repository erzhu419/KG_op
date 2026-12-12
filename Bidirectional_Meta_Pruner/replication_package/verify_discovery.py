"""Reproduce discovery vectors and B0 trigger summaries from pinned event times.

No solver callbacks are replayed. Null is a nondiscovery, capped at 30 s only
for aggregating the historical endpoint. A trigger flag is not a delivery.
"""
import json
from bisect import bisect_right
from math import fsum, isclose
from statistics import mean

if __package__:
    from . import verify_first_receipts as first
else:
    import verify_first_receipts as first

SHA = "59b2e3d722d061976ec654bea90fd78c01f34a125b36aa316e84aaf2314aa6e0"
FIELDS = ["t_disc_lref", "t_disc_uref"]
B0 = first.EB + "+B0"
require = first.require


def floor_audit(capped, archived):
    """Original 10 ms trapezoids and exact step integral on the same pooled records."""
    t = sorted(capped)
    n = len(t)
    require(n == 96, "Expected all ID blocks before archive averaging")
    def integrand(x):
        return max((n - bisect_right(t, x)) / n - .05, 0.)
    approx = .01 * (integrand(0.) / 2 + fsum(integrand(i * .01) for i in range(1, 3000))
                    + integrand(30.) / 2)
    exact = fsum((end - start) * max((n - i) / n - .05, 0.)
                 for i, (start, end) in enumerate(zip([0.] + t, t)))
    require(isclose(approx, archived, abs_tol=1e-12, rel_tol=0), "Discovery integral mismatch")
    require(abs(exact - approx) <= .005 and round(exact, 2) == round(approx, 2),
            "Discovery integral rounding changed")
    return dict(trapezoid_s=approx, exact_s=exact)


def check_packet(packet, source, data):
    first.check_packet(source, data)
    blocks = source["blocks"]
    order = sorted(blocks[0]["arms"])
    require(packet["arm_order"] == order and packet["fields"] == FIELDS and
            packet["trigger_arm"] == B0 and packet["first_receipts_sha256"] == first.PROJECTION_SHA
            and len(packet["blocks"]) == len(blocks), "Invalid discovery projection identity")
    groups, qa, triggers = {}, [], []
    for b, r in zip(blocks, packet["blocks"]):
        family, idx = b["network"], b["block"]
        require(r["sha256"] == b["sha256"] and len(r["times"]) == len(order)
                and type(r["ood_triggered"]) is bool, "Discovery block mismatch")
        times = dict(zip(order, r["times"]))
        for a, (l, u) in times.items():
            wall, _, _, quality, score, *_ = b["arms"][a]
            require(all(t is None or (type(t) in (float, int) and 0 <= t <= min(30., wall))
                        for t in (l, u)), "Discovery outside service clock")
            require(l is None or (u is not None and u <= l), "Discovery bounds reversed")
            require(quality != "GOOD" or (l is not None and l <= score),
                    "Good receipt without prior conservative discovery")
        groups.setdefault((family, b["split"]), []).append((b, r["ood_triggered"], times))
        if r["ood_triggered"]:
            triggers.append([family, idx])
        if family == "mmcn_p1" and idx in (55, 56, 64):
            qa.append(dict(block=idx, target=b["target"], ood_triggered=r["ood_triggered"],
                           eb_quality=b["arms"][first.EB][3], b0_quality=b["arms"][B0][3],
                           eb_times=times[first.EB], b0_times=times[B0]))
    require(triggers == [["mmcn_p1", 55], ["mmcn_p1", 56]], "Unexpected trigger set")
    require([x["block"] for x in qa] == [55, 56, 64], "Missing QA blocks")
    for x, expected in zip(qa, (2.898135170340538, None, 4.020434959791601)):
        require(x["eb_quality"] == "BAD" and x["eb_times"] == [None, None] and
                x["b0_quality"] == ("GOOD" if x["block"] == 64 else "UNCERTIFIED") and
                x["b0_times"] == [expected, expected], "MMCN B0 QA mismatch")

    networks, vectors, means = {}, 0, 0
    floors = {}
    for family, tag in first.FAMILIES.items():
        doc = json.loads((data / f"optionc_study2{tag}_confirmation_summary.json").read_bytes())
        networks[family] = {}
        floors[family] = {}
        for split, summary in doc["by_split"].items():
            rows = groups[family, split]
            n = len(rows) // 2
            require(len(rows) == 2*n == summary["n_blocks"] and
                    all((rows[j][0]["archive"], rows[j+n][0]["archive"]) == (0, 1) and
                        rows[j][0]["target"] == rows[j+n][0]["target"] for j in range(n)),
                    "Unpaired discovery cohort")
            hits = sum(flag for _, flag, _ in rows)
            require(hits / len(rows) == summary["arms"][B0]["ood_triggered_rate"],
                    "B0 trigger rate mismatch")
            for a in order:
                for k, field in enumerate(FIELDS):
                    values = [30. if times[a][k] is None else times[a][k] for _, _, times in rows]
                    target = [(x + y) / 2 for x, y in zip(values[:n], values[n:])]
                    require(isclose(mean(target), summary["arms"][a][field + "_mean_s"],
                                    rel_tol=0, abs_tol=1e-12), "Discovery mean mismatch")
                    means += 1
                    if split == "test_id":
                        require(target == doc["target_id_vectors"][a][field], "Discovery vector mismatch")
                        vectors += 1
                        if field == "t_disc_uref":
                            floors[family][a] = floor_audit(
                                values, summary["arms"][a]["thm4_capped_floor_uref_s"])
            networks[family][split] = dict(blocks=len(rows), triggers=hits, trigger_rate=hits/len(rows))
    require((vectors, means) == (40, 120), "Incomplete discovery summaries")
    require(sum(map(len, floors.values())) == 20, "Missing floor integrals")
    return dict(floors=floors, n_blocks=len(blocks), n_times=len(blocks)*len(order)*2, id_vectors=vectors,
                split_means=means, networks=networks, mmcn_qa=qa)


def verify(data=first.DATA):
    packet = json.loads(first.pinned(data / "discovery.json", SHA))
    source = json.loads(first.pinned(data / "first_receipts.json", first.PROJECTION_SHA))
    return check_packet(packet, source, data)


if __name__ == "__main__":
    print(json.dumps(verify(), separators=(",", ":"), allow_nan=False))
