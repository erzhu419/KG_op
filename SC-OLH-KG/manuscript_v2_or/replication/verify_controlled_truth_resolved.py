"""Check the two sealed supplemental readouts without running any experiments.

The compact release contains contrast means and maximum task errors. The
additivity check uses those summaries, since individual task paths are absent.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

from scipy.stats import beta, t


HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE / "SC-OLH-KG/paper_artifacts/v2_or_controlled_ab_v1/truth_resolved"

DIAGNOSTICS_SHA = "10b945904f6b5ce0860b0e46750ff513dc71bf9ebe68e900145626920472a7cb"
RECONCILIATION_SHA = "0212b44111f75490de80b14372cea07f854e0d01eed842e028333f45290de1a0"
TRUTH_SEAL = "a859d43fe5b13c70a99e64c98388650f0d767e420a376d8c57570a5cf1e9acfe"
VERIFICATION_SEAL = "cf2f1e6664ee707f1977b11d8601db6c639b1fe93cb183a6998623067f73b2ce"
DOMAIN_TASKS = {"Inventory_CrossHorizon": 24, "Queueing_CrossHorizon": 24,
                "OPSD_EuroGrid": 14, "Traffic_Ingolstadt": 24}
ABLATIONS = {"Unary36", "NoWhitening", "NoPruning", "NoLowpass"}
BASELINE = "ColdInit-MetaPrior-SURE-ECKG"
STRUCTURAL_ARMS = ABLATIONS | {BASELINE, "ColdInit-SourceBasisWeak-ECKG", "ColdPsi-TargetGP-ECKG"}
FALLBACKS = {"CascadeKG-ColdTarget": 523, "CascadeKG-Trace": 523,
             "SingleSharedFallback-ColdTarget": 953, "SingleSharedFallback-Trace": 611,
             "SingleSlotKG-ColdTarget": 0, "SingleSlotKG-Trace": 0}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_json(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"SHA-256 mismatch for {path.name}")
    return json.loads(data)


def check_paired_interval(row, tasks, label):
    require(type(row["tasks"]) is int and row["tasks"] == tasks, f"Wrong tasks for {label}")
    wlt = row["right_wins_losses_ties"]
    require(len(wlt) == 3 and all(type(n) is int and n >= 0 for n in wlt) and sum(wlt) == tasks,
            f"Invalid W/L/T for {label}")
    mean, se = row["mean"], row["se"]
    require(math.isfinite(mean) and math.isfinite(se) and se > 0
            and row["constant"] is False and row["inference_withheld"] is None, f"Invalid estimate for {label}")
    half_width = t.ppf(0.975, tasks - 1) * se
    lo, hi = row["ci95"]
    require(lo <= mean <= hi and abs(lo - (mean - half_width)) <= 1e-12
            and abs(hi - (mean + half_width)) <= 1e-12, f"Paired CI for {label}")


def check_domains(data, row):
    domains = row["descriptive_native"]
    require(domains.keys() == DOMAIN_TASKS.keys() == data["structure"]["anchor_sd"].keys(),
            "Structural domains")
    for name, tasks in DOMAIN_TASKS.items():
        part = domains[name]
        check_paired_interval(part, tasks, name)
        arms = data["domains"][name]
        native = arms[row["left"]]["mean_native_cost"] - arms[row["right"]]["mean_native_cost"]
        sd = data["structure"]["anchor_sd"][name]
        require(abs(native - part["mean"]) <= 1e-12 and sd > 0 and
                abs(part["pooled_contribution"] - native * tasks / (sd * row["tasks"])) <= 1e-12,
                f"Domain contribution for {name}")
    require(abs(sum(d["pooled_contribution"] for d in domains.values()) - row["mean"]) <= 1e-12,
            "Pooled contributions")
    totals = [sum(col) for col in zip(*(d["right_wins_losses_ties"] for d in domains.values()))]
    require(totals == row["right_wins_losses_ties"], "Pooled W/L/T")


def check_holm(data):
    facsize = data["facsize"]
    families = {"structure": data["structure"]["contrasts"], "facsize": facsize["contrasts"],
                "csv_sensitivity": facsize["csv_sensitivity"]}
    structure_pairs = {(name, BASELINE) for name in ABLATIONS}
    native_pairs = {(r["left"], r["right"]) for r in facsize["contrasts"]}
    adjusted, errors = {}, []
    for name, rows in families.items():
        pairs = {(row["left"], row["right"]) for row in rows}
        require(len(rows) == len(pairs) == 4, f"Holm family size for {name}")
        require(pairs == (structure_pairs if name == "structure" else native_pairs),
                f"Holm contrasts for {name}")
        running = 0.0
        adjusted[name] = []
        for rank, row in enumerate(sorted(rows, key=lambda r: r["p_two_sided"])):
            label = f"{name} {row['left']} vs {row['right']}"
            tasks = 86 if name == "structure" else 24
            check_paired_interval(row, tasks, label)
            if name == "structure":
                check_domains(data, row)
            raw = row["p_two_sided"]
            p = 2 * t.sf(abs(row["mean"] / row["se"]), tasks - 1)
            require(0.0 <= raw <= 1.0 and abs(p - raw) <= 1e-12, f"Paired p-value for {label}")
            running = max(running, min(1.0, (4 - rank) * raw))
            error = abs(running - row["p_holm_4"])
            require(error == 0.0, f"Holm mismatch for {label}")
            favored = None
            if running < 0.05 and row["mean"] != 0:
                favored = row["right"] if row["mean"] > 0 else row["left"]
            require(row["favored"] == favored, f"Wrong favored arm for {label}")
            errors.append(error)
            adjusted[name].append(running)
    return dict(count=len(errors), max_abs_error=max(errors), in_raw_p_order=adjusted)


def check_decomposition(facsize, arms):
    means = {(r["left"], r["right"]): r["mean"] for r in facsize["contrasts"]}
    report = {}
    for mode, suffix in (("warm", "Trace"), ("cold", "ColdTarget")):
        s0, s1, c = (f"{arm}-{suffix}" for arm in ("SingleSlotKG", "SingleSharedFallback", "CascadeKG"))
        block = facsize["decomposition"][mode]
        require((s0, s1) in means and (s1, c) in means, f"Missing {mode} decomposition contrasts")
        first, second = means[s0, s1], means[s1, c]
        error = abs(block["s0_minus_c"] - (first + second))
        # Differencing arm averages can round differently from averaging paired differences.
        base, shared, cascade = (arms[k]["mean_native_cost"] for k in (s0, s1, c))
        arm_error = max(abs(base - shared - first), abs(shared - cascade - second),
                        abs(base - cascade - block["s0_minus_c"]))
        require(block["s0_minus_s1"] == first and block["s1_minus_c"] == second
                and error <= 1e-15 and arm_error <= 1e-15 and block["max_task_error"] == 0.0,
                f"FACSIZE decomposition mismatch for {mode}")
        report[mode] = dict(abs_error=error, max_arm_mean_error=arm_error, max_task_error=block["max_task_error"])
    return report


def check_intervals(intervals):
    require(len(intervals) == 194, "Missing per-policy intervals")
    for key, entry in intervals.items():
        k, n = entry["violations"], entry["n"]
        require(type(k) is int and type(n) is int and 0 <= k <= n and n in (2000, 8000)
                and key == f"{k}/{n}" and abs(entry["probability"] - k / n) <= 1e-12,
                f"Invalid binomial counts for {key}")
        lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
        hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
        expected = ("confidently_safe" if hi <= 0.05 else
                    "confidently_unsafe" if lo > 0.05 else "boundary_ambiguous")
        a, b = entry["ci95"]
        require(abs(a - lo) <= 1e-12 and abs(b - hi) <= 1e-12 and entry["classification"] == expected,
                f"Binomial interval or classification for {key}")
    return len(intervals)


def check_safety(block, streams, intervals, label):
    classes = Counter()
    above = 0
    histogram = block["streams_by_interval"]
    for key, count in histogram.items():
        require(key in intervals and type(count) is int and count > 0, f"Invalid safety histogram for {label}")
        entry = intervals[key]
        classes[entry["classification"]] += count
        if entry["violations"] * 20 > entry["n"]:
            above += count
    require(block["streams"] == streams == sum(histogram.values())
            and block["point_above_05"] == above and block["ci95_classes"] == dict(classes),
            f"Invalid safety counts for {label}")


def check_arm(name, arm, streams, law_streams, intervals):
    certified = arm["certified"]
    require(arm["online"]["streams"] == streams and type(certified) is int and 0 <= certified <= streams
            and abs(arm["certification_rate"] - certified / streams) <= 1e-12
            and abs(arm["abstention_rate"] - (streams - certified) / streams) <= 1e-12,
            f"Invalid streams or certification for {name}")
    if name in FALLBACKS:
        steps = arm["steps"]
        fallback, small, total = (steps[k] for k in ("fallback", "small_score", "total"))
        require(all(type(n) is int for n in (fallback, small, total))
                and 0 <= fallback <= small <= total == 2880 and fallback == FALLBACKS[name],
                f"Invalid fallback steps for {name}")
    for group, count in (("operating", streams), ("deployed", certified),
                         ("abstention_anchors", streams - certified), ("verification_law", law_streams)):
        check_safety(arm[group], count, intervals, f"{name} {group}")


def check_arms(data):
    arms, domains = data["arms"], data["domains"]
    intervals = data["per_policy_audit_intervals"]
    require(arms.keys() == STRUCTURAL_ARMS | FALLBACKS.keys()
            and domains.keys() == DOMAIN_TASKS.keys() | {"FACSIZE-Ext"}, "Invalid arms or domains")
    for domain, rows in domains.items():
        expected = FALLBACKS.keys() if domain == "FACSIZE-Ext" else STRUCTURAL_ARMS
        require(rows.keys() == expected, f"Invalid arms for {domain}")
        for name, row in rows.items():
            law = row["certified"] if domain == "OPSD_EuroGrid" else 0
            check_arm(name, row, 2 * DOMAIN_TASKS.get(domain, 24), law, intervals)

    for name, arm in arms.items():
        facility = name in FALLBACKS
        law = 0 if facility else domains["OPSD_EuroGrid"][name]["certified"]
        check_arm(name, arm, 48 if facility else 172, law, intervals)
        parts = [rows[name] for rows in domains.values() if name in rows]
        require(arm["certified"] == sum(p["certified"] for p in parts), f"Pooled certification for {name}")
        if facility:
            require(arm["steps"] == parts[0]["steps"], f"Inconsistent fallback steps for {name}")
        for group in ("operating", "deployed", "abstention_anchors", "verification_law"):
            pooled = Counter()
            for part in parts:
                pooled.update(part[group]["streams_by_interval"])
            require(dict(pooled) == arm[group]["streams_by_interval"], f"Pooled safety for {name} {group}")

    # Only the four ablations and two shared-fallback arms are new.
    new = ABLATIONS | {"SingleSharedFallback-Trace", "SingleSharedFallback-ColdTarget"}
    streams = sum(arm["online"]["streams"] for arm in arms.values())
    added = sum(arms[name]["online"]["streams"] for name in new)
    certified = sum(arms[name]["certified"] for name in new)
    require(streams == 1492 and added == data["online"]["new"]["streams"] == 784
            and streams - added == data["online"]["historical"]["streams"] == 708
            and certified == 727 and added - certified == 57, "Certification totals")

    # Grid operating-law results for certified streams exclude abstention anchors.
    for domain, group, expected in (
        ("FACSIZE-Ext", "operating", (288, 0, 0)),
        ("OPSD_EuroGrid", "verification_law", (175, 0, 0)),
        ("OPSD_EuroGrid", "deployed", (175, 13, 9)),
        ("Traffic_Ingolstadt", "deployed", (258, 0, 0)),
        ("Traffic_Ingolstadt", "abstention_anchors", (78, 78, 78)),
    ):
        blocks = [arm[group] for arm in domains[domain].values()]
        totals = (sum(b["streams"] for b in blocks), sum(b["point_above_05"] for b in blocks),
                  sum(b["ci95_classes"].get("confidently_unsafe", 0) for b in blocks))
        require(totals == expected, f"Safety totals for {domain} {group}")
    return dict(count=len(arms), streams=streams, new_certified=certified, new_abstained=added - certified)


def check_reconciliation(audit):
    rows = audit["records"]
    require(len(rows) == len({r["key"] for r in rows}) == 8, "Duplicate or missing reconciliation rows")
    require(audit["truth_source"] == "fresh", "Reconciliation truth source")
    require(all(len(r["indices"]) == 1 and type(r["indices"][0]) is int
                and 0 <= r["indices"][0] < 784 for r in rows), "Invalid stream indices")
    indices = {r["indices"][0] for r in rows}
    require(len(indices) == 7, "Expected seven distinct stream indices")
    fields = ["mc_objective_mean", "mc_violation_prob", "mc_violation_count", "safety_audit_class"]
    comparable = exact = missing = 0
    for row in rows:
        fresh, historical = row["fresh"], row["historical"]
        message = f"Invalid reconciliation row {row['key']}"
        grid_law = row["family"] == "OPSD_EuroGrid" and row["split"] == "verification"
        skipped = fields[:1] if grid_law else []
        kept = fields[1:] if grid_law else fields
        require(row["historical_objective_missing"] is grid_law
                and (historical["mc_objective_mean"] is None) == grid_law
                and row["not_comparable_fields"] == skipped and row["comparable_fields"] == kept,
                message)
        require(fresh.keys() == historical.keys() == set(fields) and None not in fresh.values(), message)
        matches = dict.fromkeys(skipped)
        for k in kept:
            a, b = fresh[k], historical[k]
            if k in ("mc_objective_mean", "mc_violation_prob"):
                matches[k] = (type(a) is type(b) is float and math.isfinite(a)
                              and struct.pack("!d", float(a)) == struct.pack("!d", float(b)))
            else:
                matches[k] = type(a) is type(b) and a == b
        require(all(matches[k] for k in kept) and row["matches"] == row["within_tolerance"] == matches
                and row["comparable_exact_match"] is True and row["comparable_within_tolerance"] is True
                and row["material_discrepancy"] is False and row["count_diff"] == row["prob_diff"] == 0
                and row["obj_diff"] == (None if grid_law else 0.0), message)
        comparable += len(kept)
        exact += sum(matches[k] for k in kept)
        missing += len(skipped)
    require(comparable == exact == 31 and missing == audit["not_comparable_objective_count"] == 1
            and audit["quarantined_evaluated"] == audit["comparable_exact_matches"]
            == audit["comparable_within_tolerance"] == len(rows)
            and audit["material_discrepancies"] == 0 and audit["gate_passed"] is True,
            "Invalid reconciliation totals or gate")
    return dict(rows=len(rows), distinct_streams=len(indices), comparable_fields=comparable, exact_fields=exact,
                **{k: audit[k] for k in ("not_comparable_objective_count", "material_discrepancies", "gate_passed")})


def check_charges(data, rows):
    charges, online = data["new_charges"], data["online"]["new"]
    groups, stages, origins = charges["groups"], charges["stages"], charges["audit_origins"]
    require(stages["truth"]["seal"] == TRUTH_SEAL, "Truth stage seal")
    fit = stages["source_fit"]
    require(fit["new_source_calls"] == 0 and fit["reused_models"] == 9 and fit["new_fits"] == 7
            and fit["attempts"] == fit["reused_models"] + fit["new_fits"], "Source-fit accounting")
    require(groups["structure"]["streams"] == 688 and groups["facsize"]["streams"] == 96
            and sum(online["calls_histogram"].values()) == online["streams"]
            and all(stages[key]["attempts"] == online["streams"]
                    for key in ("search", "terminal", "verification", "truth")), "New stream accounting")
    histogram_total = sum(int(calls) * n for calls, n in online["calls_histogram"].items())
    require(online["total"] == histogram_total == online["search"] + online["verification"] == 300_928
            and online["search"] == 106_624 and online["verification"] == 194_304, "Online charges")

    fresh = "quarantined_fresh_eval"
    require(set(origins) == {"new", fresh, "anchor", "historical", "within_batch"}
            and all(set(row) == {"operating", "law"} and all(type(v) is int and v >= 0 for v in row.values())
                    for row in origins.values()), "Invalid audit origins")
    require(origins[fresh] == {k: sum(r["n_eval"] for r in rows if r["split"] == split)
                               for k, split in (("operating", "audit"), ("law", "verification"))},
            "Quarantined origin mismatch")
    require(sum(origins["new"].values()) == 3_602_000 and sum(origins[fresh].values()) == 28_000,
            "Physical origin totals")
    for kind, sources in (("physical", ("new", fresh)), ("logical", origins)):
        ledger = charges[kind]
        for key in ("search", "verification", "operating", "law"):
            require(ledger[key] == sum(g[kind][key] for g in groups.values())
                    == sum(s[kind][key] for s in stages.values()), f"{kind} group or stage totals for {key}")
            if key in ("search", "verification"):
                require(ledger[key] == online[key], f"{kind} online totals for {key}")
            else:
                require(ledger[key] == sum(origins[s][key] for s in sources), f"{kind} origins for {key}")
    physical, logical = charges["physical"], charges["logical"]
    physical_total = physical["operating"] + physical["law"]
    require(physical_total == 3_630_000 and physical["operating"] == 2_870_000 and physical["law"] == 760_000,
            "Physical charges")
    caps = {"structure": 4_992_000, "facsize": 384_000}
    totals = {name: g["logical"]["operating"] + g["logical"]["law"] for name, g in groups.items()}
    require(totals.keys() == caps.keys() and all(0 <= totals[k] <= cap for k, cap in caps.items()),
            "Group logical caps")
    require(logical["operating"] + logical["law"] == sum(totals.values()) == 3_894_000 <= sum(caps.values()),
            "Logical charges")
    return dict(online=online["total"], search=online["search"], verification=online["verification"],
                new_source_calls=fit["new_source_calls"], reused_models=fit["reused_models"], new_fits=fit["new_fits"],
                physical=physical_total, physical_operating=physical["operating"], physical_law=physical["law"],
                logical=sum(totals.values()), logical_by_group=totals, logical_cap=sum(caps.values()),
                audit_origins={name: sum(amounts.values()) for name, amounts in origins.items()})


def verify_data(diagnostics, reconciliation):
    require(diagnostics["status"] == "complete", "Incomplete diagnostics")
    require(diagnostics["truth_seal"] == reconciliation["truth_seal"] == TRUTH_SEAL, "Truth seal")
    require(diagnostics["verification_seal"] == reconciliation["verification_seal"]
            == diagnostics["new_charges"]["stages"]["verification"]["seal"] == VERIFICATION_SEAL,
            "Verification seal")
    # Dict equality alone would also accept a sign change at zero in the embedded copy.
    require(diagnostics["reconciliation_sha256"] == RECONCILIATION_SHA
            and json.dumps(diagnostics["quarantined_reconciliation"], sort_keys=True, allow_nan=False)
            == json.dumps(reconciliation, sort_keys=True, allow_nan=False), "Embedded reconciliation mismatch")
    return dict(status="PASS", truth_seal=TRUTH_SEAL, holm=check_holm(diagnostics),
                facsize=check_decomposition(diagnostics["facsize"], diagnostics["domains"]["FACSIZE-Ext"]),
                reconciliation=check_reconciliation(reconciliation),
                new_charges=check_charges(diagnostics, reconciliation["records"]),
                arms=check_arms(diagnostics), intervals=check_intervals(diagnostics["per_policy_audit_intervals"]))


def verify(directory=DEFAULT_DIR):
    diagnostics = checked_json(directory / "diagnostics_resolved.json", DIAGNOSTICS_SHA)
    reconciliation = checked_json(directory / "quarantined_reconciliation.json", RECONCILIATION_SHA)
    return verify_data(diagnostics, reconciliation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="Directory containing both sealed JSON files")
    parser.add_argument("--output", type=Path, help="Also write the report to a new JSON file")
    args = parser.parse_args()
    report = json.dumps(verify(args.dir), indent=2, allow_nan=False)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            print(report, file=stream)
    print(report)
