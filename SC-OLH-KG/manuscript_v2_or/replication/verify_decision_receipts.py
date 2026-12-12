"""Check decision identities in compact, frozen receipts without a simulator."""
import csv
import json
from pathlib import Path

ART = Path(__file__).resolve().parent / "SC-OLH-KG/paper_artifacts"


def require(value, label):
    if not value:
        raise ValueError(label)


def rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        yield from csv.DictReader(source)


def key(row):
    return row["family"], int(row["target_task_idx"]), int(row["rep_seed"])


def unique(records, identity):
    result = {}
    for r in records:
        k = identity(r)
        require(k not in result, ("duplicate", k))
        result[k] = r
    return result


def selected(row):
    slot = row["selected_slot"]
    slot = None if slot in ("", None) else int(slot)
    require(slot in (None, 0, 1, 2) and
            str(row["certified"]) == str(slot is not None), "Invalid slot or certification")
    return slot


def curtailment():
    ledgers = ("v2_or_eckg_sure_confirm_v1", "v2_or_metaprior_opsd_confirm_v1")
    original = unique((r for i, name in enumerate(ledgers)
                       for r in rows(ART / name / "per_run_ledger.csv")
                       if r["method_name"] == "GP-FTA-ECKG" and
                       (r["family"] == "OPSD_EuroGrid") == bool(i)), key)
    p = ART / "v2_or_rev7_or_panel_v1/rev7_closedloop_compact_inputs.json"
    v = unique(json.loads(p.read_bytes())["gate_sensitivity"], key)
    p = ART / "v2_or_rev8_definitive_v1/rev8_definitive_compact_inputs.json"
    s = unique(json.loads(p.read_bytes())["cell_audits"], key)
    require(original.keys() == v.keys() == s.keys() and len(s) == 172, "Stream roster")
    totals = [0] * 4
    different = reversals = 0
    for k, r in original.items():
        block = v[k]["gate_audits"]["Gate-k1-Default"]
        serial = s[k]["streaming_curtailment_k1"]
        charge = int(r["search_calls_used"])
        require(selected(block) == selected(r) and charge == 136 and
                int(r["verification_calls_used"]) == block["fixed_verification_calls"] and
                int(r["total_target_calls"]) == charge + block["fixed_verification_calls"], k)
        require(serial["exact_decision_match"] is True, ("serial mismatch", k))
        counts = [block["fixed_verification_calls"], block["curtailed_verification_calls"],
                  serial["fixed_loop_calls"], serial["streaming_curtailed_calls"]]
        for j in (0, 2):
            require(counts[j] in (112, 240, 380) and 0 < counts[j+1] <= counts[j], k)
        for j, count in enumerate(counts):
            totals[j] += charge + count
        different += selected(serial) != selected(r)
        reversals += serial["certified"] != block["certified"]
    means = [round(n / len(s), 5) for n in totals]
    require(means == [389.11628, 341.97674, 389.93023, 341.46512], means)
    require((different, reversals) == (44, 8), (different, reversals))
    return dict(vector_gate_matches_ledger=len(v), serial_exact_match_flags=len(s),
                vector_full_prefix_means=means[:2], serial_full_early_means=means[2:],
                cross_implementation_slot_changes=different, certification_changes=reversals)


def guard():
    methods = {"GP-FTA-KG", "GP-FTA-TS"}
    total = both = second = 0
    wins = []
    for suite in ("confirm", "messy_archive", "live_sumo"):
        root = ART / f"v2_or_u3_{suite}_v1"
        runs = unique((r for r in rows(root / "per_run_ledger.csv")
                       if r["method_name"] in methods), lambda r: r["job_id"])
        certs = unique((r for r in rows(root / "per_slot_certificates.csv")
                        if r["method_name"] in methods),
                       lambda r: (r["job_id"], int(r["slot_index"])))
        require({j for j, _ in certs} == set(runs), suite)
        prior = second
        for j, run in runs.items():
            total += 1
            a, b = certs[j, 0], certs.get((j, 1))
            if a["certified"] == "True" and b and b["certified"] == "True":
                both += 1
                winner = int(float(b["sample_mean_obj"]) < float(a["sample_mean_obj"]))
                require(winner == selected(run), ("dual pass", j))
                second += winner
        wins.append(second - prior)
    require((total, both, second, wins) == (1632, 649, 248, [176, 71, 1]),
            (total, both, second, wins))
    return dict(named_runs=total, dual_pass=both, slot1_wins=second, by_suite=wins)


if __name__ == "__main__":
    print(json.dumps(dict(curtailment=curtailment(), historical_guard=guard(), status="PASS"),
                     indent=2))
