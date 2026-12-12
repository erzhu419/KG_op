"""Replay the Study 2 first-issuance endpoints and descriptive paired comparisons.

The pinned projection preserves first receipts and their source block digests.
Matching digests against the manifest verifies provenance links, not omitted
solver callbacks. No solver, external paths or non-standard packages are used.
"""
from collections import Counter
from hashlib import sha256
import json
from math import isfinite, ulp
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data"
PROJECTION_SHA = "b4511358c8510dce282bd8b683097d9c874d97f30da01485bab80bdf4355ec3f"
MANIFEST_SHA = "51042150103b46ade40d85f88f7fe2c41d825ef191ef1607aeaf263f8b7f4bb8"
FAMILIES = {"mmcn_p1": "b_mmcn", "mcnf_b": "a_mcnf"}
ARM_FIELDS = ["wall_sec", "stop_reason", "primary_receipt", "primary_quality_label", "y_primary",
              "n_fixed_binaries", "witness_retained"]
FIXING = {"LP-Thresh-1e-4", "OptSet-LPThresh", "Witness-Coord-EB", "OptSet-Coord-Equiv", "OptSet-Coord-EB"}
RECEIPT_FIELDS = ["decision_time_sec", "incumbent_u", "bound_l", "bound_scope", "cert_type", "pred_gap"]
EB = "OptSet-Coord-EB"
CS = {"CS-Cold": "cs_cold_kappa", "CS-WarmLocPred": "cs_warm_kappa"}
REASONS = {None: "time_limit", "deterministic_global": "deterministic_gap",
           "conformal_early_stop": "conformal_early_stop"}
LABELS = ("GOOD", "BAD", "AMBIGUOUS", "UNCERTIFIED")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_name(network, i):
    return f"study2_confirm_v2p1_{network}/stage3/block_{i:04d}.json"


def pinned(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, f"Digest mismatch for {path.name}")
    return raw


def outcome(arm, row, lo, hi, calibration, n_arcs):
    """Recompute quality without rounding or outward slack, compare to recorded values."""
    wall, stop, first, label, y, fixed, retained = row
    if arm in FIXING:
        require(type(fixed) is int and 0 <= fixed <= n_arcs and type(retained) is bool, "Malformed fixing record")
    else:
        require(fixed is None and retained is None, "Unexpected fixing record")
    require(isfinite(wall) and wall > 0, "Invalid runtime")
    quality, score, kind = "UNCERTIFIED", 30.0, None
    if first is not None:
        t, u, bound, scope, kind, pred = first
        require(0 <= t <= min(wall, 30.0) and 0 < u < float("inf") and
                0 < bound <= u, "Invalid first receipt")
        if arm in FIXING and arm != "LP-Thresh-1e-4":
            require((kind == "deterministic_global") == (fixed == 0), "Invalid fixing proof scope")
        if kind == "deterministic_global":
            require(arm != "LP-Thresh-1e-4" and scope == "full_domain" and (u - bound) / bound <= .02 + 1e-9,
                    "Invalid global proof")
        elif kind == "conformal_early_stop":
            require(arm in CS and scope == "full_domain" and
                    0 <= pred < calibration[CS[arm]] and (u - bound) / bound > .02,
                    "Invalid statistical stop")
        else:
            expected = "uncalibrated_lp_claim" if arm == "LP-Thresh-1e-4" else "restricted_conformal"
            require(arm.startswith(("OptSet-", "Witness-", "LP-Thresh-")) and
                    kind == expected and scope == "restricted_domain" and
                    (u - bound) / u <= 1 / 102 + 1e-9, "Invalid restricted claim")
        quality = "GOOD" if u <= 1.02 * lo else "BAD" if u > 1.02 * hi else "AMBIGUOUS"
        if quality == "GOOD":
            score = t
    expected_stop = REASONS.get(kind) if arm in CS else None
    require(stop == expected_stop and (arm not in CS or kind in REASONS),
            "Inconsistent stop reason")
    require((quality, score) == (label, y), "First-receipt label or score mismatch")
    return quality, score, wall, stop, kind


def counts(values, keys):
    c = Counter(values)
    return {name: c[name] for name in keys}


def compare(eb, control):
    savings = [b - a for a, b in zip(eb["targets"], control["targets"])]
    # Conditional diagnostic only. Success changes the subset being compared.
    both = [b[1] - a[1] for a, b in zip(eb["runs"], control["runs"]) if a[0] == b[0] == "GOOD"]
    return {"wins": sum(x > 0 for x in savings), "ties": savings.count(0),
            "losses": sum(x < 0 for x in savings), "mean_s": mean(savings),
            "median_s": median(savings), "both_good_blocks": len(both),
            "both_good_mean_s": mean(both) if both else None}


def summarize(blocks, split, summary, arms):
    """Match on target, averaging both archives before tallying wins."""
    expected = summary["by_split"][split]
    checked, stats = {}, {}
    for arm in arms:
        rows = [b[arm] for b in blocks]
        n = len(rows) // 2
        targets = [(a[1] + b[1]) / 2 for a, b in zip(rows[:n], rows[n:])]
        published = expected["arms"][arm]
        require(n == published["n_targets"] and 2 * n == published["n_blocks"] and
                abs(mean(targets) - published["y_primary_mean_s"]) < 1e-10,
                f"Mean or target count mismatch in {split} {arm}")
        if split == "test_id":
            require(targets == summary["target_id_vectors"][arm]["y_primary"],
                    f"Target vector mismatch in {arm}")
        for a in (0, 1):
            part = rows[n*a:n*(a+1)]
            check = published["per_archive_safety_B30"][a]
            labels = Counter(x[0] for x in part)
            require((a, n, labels["GOOD"], labels["BAD"], labels["AMBIGUOUS"]) ==
                    tuple(check[k] for k in ("archive_id", "n", "n_good", "n_bad", "n_ambig")),
                    f"Archive safety mismatch in {split} {arm}")
        checked[arm] = {"targets": targets, "runs": rows}
        stats[arm] = {"score_s": mean(targets), "wall_s": mean(x[2] for x in rows),
                      "quality": counts((x[0] for x in rows), LABELS)}
        if arm in CS:
            stats[arm]["stops"] = counts((x[3] for x in rows), REASONS.values())
            stats[arm]["cert_types"] = counts(
                (x[4] or "none" for x in rows), ("none", "deterministic_global", "conformal_early_stop"))
            stats[arm]["by_archive_stops"] = [
                counts((x[3] for x in rows[n*a:n*(a+1)]), REASONS.values()) for a in (0, 1)]
            stats[arm]["early_quality"] = counts(
                (x[0] for x in rows if x[3] == "conformal_early_stop"), LABELS)
    return {"arms": stats, "eb_vs": {k: compare(checked[EB], v) for k, v in checked.items() if k != EB}}


def check_packet(packet, data):
    require(packet["arm_fields"] == ARM_FIELDS and packet["receipt_fields"] == RECEIPT_FIELDS,
            "Unexpected field order")
    manifest = pinned(data / "study2_execution_SHA256SUMS.txt", MANIFEST_SHA)
    hashes = {name: h for h, name in (s.split() for s in manifest.decode().splitlines())}
    gate = json.loads((data / "optionc_study2_confirmation_gate.json").read_bytes())
    arms = gate["arms"]
    blocks = packet["blocks"]
    require(len(set(arms)) == len(arms) == 10 and len(blocks) == 288, "Incomplete cohort")
    networks, runs, inverted = {}, [], []
    for family, tag in FAMILIES.items():
        doc = json.loads((data / f"optionc_study2{tag}_confirmation_summary.json").read_bytes())
        cfg = doc["spec"]
        require(doc["gate_id"] == gate["gate_id"] and doc["family"] == family and
                set(doc["target_id_vectors"]) == set(arms) and
                doc["target_id_order"] == list(range(360, 408)) and
                doc["target_seed_order"] == list(range(cfg["tgt_seed_base"], cfg["tgt_seed_base"]+48)),
                "Unexpected family or target identity")
        splits = ["test_id", "test_ood_" + cfg["ood_a"], "test_ood_" + cfg["ood_b"]]
        cal = [json.loads((data / "stage2_diag" / f"{family}_archive_{a}_diag.json").read_bytes())
               for a in (0, 1)]
        groups = {s: [] for s in splits}
        n_arcs = 110 if family == "mmcn_p1" else 60
        selected = [b for b in blocks if b["network"] == family]
        require(len(selected) == 144, "Missing network blocks")
        for i, b in enumerate(selected):
            a, t = divmod(i, 72)
            s, offset = (0, t) if t < 48 else (1, t-48+100) if t < 60 else (2, t-60+200)
            require((b["block"], b["sha256"], b["archive"], b["target"], b["split"], b["seed"]) ==
                    (i, hashes[source_name(family, i)], a, 360+t, splits[s], cfg["tgt_seed_base"]+offset)
                    and set(b["arms"]) == set(arms), f"Unexpected block identity or arms in {family} {i}")
            lo, hi = b["l_ref"], b["u_ref"]
            require(0 < lo < float("inf") and 0 < hi < float("inf") and lo-hi <= ulp(hi) and (lo, hi) ==
                    (selected[t]["l_ref"], selected[t]["u_ref"]), "Reference mismatch")
            replay = {arm: outcome(arm, b["arms"][arm], lo, hi, cal[a], n_arcs) for arm in arms}
            # Retain the historical bounds. Report any 1-ULP inversion and
            # require unchanged classification under a widened interval.
            if lo > hi:
                inverted.append([family, i])
                for arm in arms:
                    outcome(arm, b["arms"][arm], hi, lo, cal[a], n_arcs)
            groups[splits[s]].append(replay)
            runs.append(replay)
        networks[family] = {s: summarize(groups[s], s, doc, arms) for s in splits}
    return {"one_ulp_inversions": inverted, "n_blocks": len(runs), "n_runs": len(runs) * len(arms),
            "quality": counts((row[0] for b in runs for row in b.values()), LABELS),
            "cs_stops": {arm: counts((b[arm][3] for b in runs), REASONS.values()) for arm in CS},
            "cs_cert_types": {arm: counts((b[arm][4] or "none" for b in runs),
                                          ("none", "deterministic_global", "conformal_early_stop"))
                              for arm in CS},
            "networks": networks}


def verify(data=DATA):
    return check_packet(json.loads(pinned(data / "first_receipts.json", PROJECTION_SHA)), data)


if __name__ == "__main__":
    print(json.dumps(verify(), separators=(",", ":"), allow_nan=False))
