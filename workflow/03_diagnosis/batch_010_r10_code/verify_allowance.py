"""Reconcile saved receipts. The hypothetical rows do not launch or authorize jobs."""
from pathlib import Path
import json
from math import fsum, floor, isclose

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2]/"Bidirectional_Meta_Pruner"/"replication_package"/"data"


def read(path):
    return json.loads(path.read_bytes())


def check(ok, label):
    if not ok:
        raise ValueError(label)


def equal(x, y):
    return isclose(x, y, rel_tol=0, abs_tol=1e-10)


def cost():
    receipts = read(DATA/"study2_receipts_229.json")["receipts"]
    check(len(receipts) == len({r["admission_id"] for r in receipts}) == 229, "Original admissions")
    first = fsum(r["eff_workers"]*r["wall_sec"] for r in receipts)/3600
    check(equal(first, read(DATA/"study2_receipt_summary.json")["total_eff_h"]), "Historical total")
    old, pilot = (read(HERE.parent/f"batch_{i:03}_r{i:02}_code"/"jobs.json")["jobs"] for i in [3, 8])
    check(len(old) == 16 and set(pilot) == {f"t{i}" for i in range(231082, 231095)}, "Rosters")
    rows = [*old.values(), *pilot.values()]
    check(all(len({r[k] for r in rows}) == len(rows) for k in ("receipt","signature")), "Duplicate")
    for r in rows:
        check(r["token_matched"] and r["queue"] == "done" and r["exit"] == 0 and
              equal(r["allocated_workers"]*r["worker_s"]/3600, r["hours"]), "Allocated clock")
    evidence = read(DATA/"prospective.json")["shards"]
    shards = {(s["stage"], s["start"], s["end"]): s for s in evidence}
    limits = {"ref": 170, "paired": 98, "partial": 2470, "target": 265}
    counts = dict.fromkeys(limits, 0)
    for r in pilot.values():
        part, span = r["signature"].split("/")[-2:]
        a, b = map(int, span.split("-"))
        s = shards.pop((part, a, b))
        w = r["allocated_workers"]
        check(w == s["workers"] and (b-a) % w == 0 and s["wall"] == r["worker_s"] and
              s["wall"] <= s["cap"] and w*s["cap"] == (b-a)*limits[part] and
              r["retry_count"] == r["vram_mb"] == 0, "Unexpected shard")
        counts[part] += b-a
    check(not shards and counts == dict(ref=60, paired=60, partial=1, target=48), "Cohort size")
    reserved = sum(limits[k]*counts[k] for k in limits)
    stages = [first, fsum(r["hours"] for r in old.values()), fsum(r["hours"] for r in pilot.values())]
    paid = fsum(stages)
    remaining = (60-paid)*3600
    check(reserved == 31270 and equal(paid, 55.49325053838336), "Actual spend")
    # Illustrative replacement of the full+direct pair by a second adaptive
    # stream and a zero-probe policy. Keep the original three-arm target cap.
    refs = 60*limits["ref"]
    cal = refs+2*limits["partial"]
    one = cal+48*limits["target"]
    check((cal, one) == (15140, 27860), "Envelope arithmetic")
    return dict(authorized_new_draws_remaining=0, hours_by_stage=stages, paid_hours=paid,
                remaining_hours=remaining/3600, remaining_whole_core_seconds=floor(remaining),
                original_pilot_reserved_s=reserved, hypothetical=dict(
                    calibration_only_s=cal, max_whole_targets_at_current_cap=floor(
                        (remaining-cal)/limits["target"]),
                    complete_block_s=one,
                    scenarios=[dict(blocks=n, calibration_cases=60*n, targets=48*n,
                                    reservation_hours=n*one/3600,
                                    additional_cap_hours=max(0, n*one-remaining)/3600)
                               for n in (1, 5, 8)]))


if __name__ == "__main__":
    print(json.dumps(cost(), allow_nan=False, indent=2))
