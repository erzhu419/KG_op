"""Check the two sealed supplemental readouts without running any experiments.

The compact release contains contrast means and maximum task errors. The
additivity check uses those summaries, since individual task paths are absent.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE / "SC-OLH-KG/paper_artifacts/v2_or_controlled_ab_v1/truth_resolved"
if HERE.parts[-3:] == ("SC-OLH-KG", "manuscript_v2_or", "replication"):
    DEFAULT_DIR = HERE.parents[1] / "review_revision/controlled_truth_resolved"

DIAGNOSTICS_SHA = "10b945904f6b5ce0860b0e46750ff513dc71bf9ebe68e900145626920472a7cb"
RECONCILIATION_SHA = "0212b44111f75490de80b14372cea07f854e0d01eed842e028333f45290de1a0"
TRUTH_SEAL = "a859d43fe5b13c70a99e64c98388650f0d767e420a376d8c57570a5cf1e9acfe"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_json(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"SHA-256 mismatch for {path.name}")
    return json.loads(data)


def check_holm(data):
    facsize = data["facsize"]
    families = {"structure": data["structure"]["contrasts"], "facsize": facsize["contrasts"],
                "csv_sensitivity": facsize["csv_sensitivity"]}
    structure_pairs = {(name, "ColdInit-MetaPrior-SURE-ECKG")
                       for name in ("Unary36", "NoWhitening", "NoPruning", "NoLowpass")}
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
            raw = row["p_two_sided"]
            require(0.0 <= raw <= 1.0, f"Holm input for {name}")
            running = max(running, min(1.0, (4 - rank) * raw))
            error = abs(running - row["p_holm_4"])
            require(error == 0.0, f"Holm mismatch for {name} {row['left']} vs {row['right']}")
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


def check_reconciliation(audit):
    rows = audit["records"]
    require(len(rows) == len({r["key"] for r in rows}) == 8, "Duplicate or missing reconciliation rows")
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
        matches = {k: None if k in skipped else fresh[k] == historical[k] for k in fields}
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
    return dict(rows=len(rows), comparable_fields=comparable, exact_fields=exact,
                **{k: audit[k] for k in ("not_comparable_objective_count", "material_discrepancies", "gate_passed")})


def check_charges(data, rows):
    charges, online = data["new_charges"], data["online"]["new"]
    groups, stages, origins = charges["groups"], charges["stages"], charges["audit_origins"]
    require(stages["truth"]["seal"] == TRUTH_SEAL, "Truth stage seal")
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
                physical=physical_total, physical_operating=physical["operating"], physical_law=physical["law"],
                logical=sum(totals.values()), logical_by_group=totals, logical_cap=sum(caps.values()),
                audit_origins={name: sum(amounts.values()) for name, amounts in origins.items()})


def verify_data(diagnostics, reconciliation):
    require(diagnostics["status"] == "complete", "Incomplete diagnostics")
    require(diagnostics["truth_seal"] == reconciliation["truth_seal"] == TRUTH_SEAL, "Truth seal")
    require(diagnostics["reconciliation_sha256"] == RECONCILIATION_SHA
            and diagnostics["quarantined_reconciliation"] == reconciliation, "Embedded reconciliation mismatch")
    return dict(status="PASS", truth_seal=TRUTH_SEAL, holm=check_holm(diagnostics),
                facsize=check_decomposition(diagnostics["facsize"], diagnostics["domains"]["FACSIZE-Ext"]),
                reconciliation=check_reconciliation(reconciliation),
                new_charges=check_charges(diagnostics, reconciliation["records"]))


def verify(directory=DEFAULT_DIR):
    diagnostics = checked_json(directory / "diagnostics_resolved.json", DIAGNOSTICS_SHA)
    reconciliation = checked_json(directory / "quarantined_reconciliation.json", RECONCILIATION_SHA)
    return verify_data(diagnostics, reconciliation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Also write the report to a new JSON file")
    args = parser.parse_args()
    report = json.dumps(verify(), indent=2, allow_nan=False)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            print(report, file=stream)
    print(report)
