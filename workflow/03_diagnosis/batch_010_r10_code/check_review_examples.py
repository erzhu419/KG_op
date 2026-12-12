"""Cold checks of review examples using the exact anonymous package."""
from copy import deepcopy
from pathlib import Path
import json
import sys
import hashlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "Bidirectional_Meta_Pruner"
sys.path.insert(0, str(ROOT / "replication_package"))
from verify_prospective import DATA, PACKET_SHA, replay
from verify_interleave import compare
from verify_erasure import certificate


def require(test, reason):
    if not test:
        raise ValueError(reason)


def check_order():
    require(hashlib.sha256(DATA.read_bytes()).hexdigest() == PACKET_SHA, "Cohort changed")
    packet = json.loads(DATA.read_bytes())
    rows, arm = packet["ref"], packet["partial"][0]
    replay(rows, arm, partial=True)
    steps = arm["trace"]
    rejected = 0
    for j in range(len(steps)-1):
        test = deepcopy(arm)
        s = test["trace"]
        s[j], s[j+1] = s[j+1], s[j]
        try:
            replay(rows, test, partial=True)
        except ValueError as exc:
            require(str(exc) == "Probe selection or mask", str(exc))
            rejected += 1
    require(rejected == len(steps)-1 == 20, "Undetected change in visit order")
    return dict(original_steps=len(steps), adjacent_swaps_rejected=rejected)


def check_math():
    rows = [[(0, 0, 3), (1, 0, 1), (2, 1, 1)]] * 2
    q = compare(rows, 2)
    require([q[k] for k in ("whole", "partial", "merged", "shared_fee")] == [4, 3, 3, 3],
            "Equal-time cache overlap")
    prices = [[(0, 0, 1), (1, 1, 1)]] * 2 + [[(0, 0, 2), (1, 1, 2), (2, 1, 1)]]
    pair = [certificate(prices, 2, 1, 2, keep_initial=keep)["cost"] for keep in (False, True)]
    require(pair == [4, 3], "Incorrect cost with backups")
    # The unrounded total is obtained directly from the returned merge depths.
    extreme = [[(0, 0, 1), (fee, 0, 0)] for fee in (2**53, 1)]
    result = compare(extreme, 2, unit=False)
    exact = sum(row[depth][0] for row, depth in zip(extreme, result["depths"]))
    reported = result["fees"]["merged"]
    require(exact == 2**53+1 and reported == float(exact), "Heterogeneous fee example")
    panels = json.loads((HERE.parent/"batch_009_r09_code"/"fixed_replies.json").read_bytes())["panels"]
    for panel in panels.values():
        r = panel["orders"]
        require(all(r["fees"][mode] == r[mode] < 2**53 for mode in ("merged", "whole", "partial")),
                "Rounding on study counts")
    return dict(protected_price_no_backup_then_backup=pair,
                extreme_total=exact, reported_float=reported, exact_unit_price_panels=len(panels))


if __name__ == "__main__":
    print(json.dumps(dict(order=check_order(), examples=check_math()), indent=2))
