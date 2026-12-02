#!/usr/bin/env python3
"""Zero-simulation independent verifier for Plan B fair single-slot and FACSIZE-Ext readouts."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
ART = ROOT / "SC-OLH-KG" / "paper_artifacts"
FAMS = (
    "Inventory_CrossHorizon",
    "Queueing_CrossHorizon",
    "OPSD_EuroGrid",
    "Traffic_Ingolstadt",
)


def _paired_t(diffs: list[float]) -> tuple[float, float, float, float]:
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    scale = float(np.max(np.abs(arr))) if n > 0 else 0.0
    if n <= 1 or scale == 0.0 or float(np.ptp(arr)) <= 1e-12 * scale:
        return mean, mean, mean, (1.0 if scale == 0.0 else 0.0)
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    half = float(student_t.ppf(0.975, n - 1)) * se
    p_val = float(2.0 * student_t.sf(abs(mean) / se, n - 1))
    return mean, mean - half, mean + half, p_val


def _verify_paired_t_scale_invariance() -> None:
    """Regression test: 21 zeros + three 1e-14 values must stay nondegenerate and scale-invariant."""
    small = [0.0] * 21 + [1e-14, 1e-14, 1e-14]
    m1, lo1, hi1, p1 = _paired_t(small)
    assert abs(p1 - 0.0829598794) < 1e-7, f"Unexpected small-vector p-value: {p1}"
    m2, lo2, hi2, p2 = _paired_t([x * 1e6 for x in small])
    assert abs(p1 - p2) < 1e-12
    assert abs(m2 - m1 * 1e6) < 1e-12 and abs(lo2 - lo1 * 1e6) < 1e-12 and abs(hi2 - hi1 * 1e6) < 1e-12
    # Exact zero and nonzero constant vectors
    assert _paired_t([0.0] * 10)[3] == 1.0
    assert _paired_t([1e-18] * 10)[3] == 0.0


def verify_b1() -> dict:
    b1_dir = ART / "v2_or_plan_b_fair_single_slot_v1"
    summary = json.loads((b1_dir / "summary.json").read_text(encoding="utf-8"))
    anchor_sd = summary["b1a_fair_frozen_replay"]["anchor_sd_by_family"]
    checked = 0
    for sec, csv_name in (
        ("b1a_fair_frozen_replay", "b1a_paired_rows.csv"),
        ("b1b_fair_codesigned_closed_loop", "b1b_paired_rows.csv"),
    ):
        with (b1_dir / csv_name).open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        by_arm = defaultdict(list)
        for r in rows:
            by_arm[r["arm"]].append(r)
        for arm, arm_rows in by_arm.items():
            assert len(arm_rows) == 172, f"Expected 172 rows for {arm}, got {len(arm_rows)}"
            tasks = defaultdict(list)
            for r in arm_rows:
                tasks[(r["family"], int(r["target_task_idx"]), r["task_id"])].append(r)
            assert len(tasks) == 86, f"Expected 86 tasks for {arm}, got {len(tasks)}"
            # Task-weighted standardized contrasts vs Cascade KG and unguarded U
            diffs_c, diffs_u = [], []
            by_fam_c = defaultdict(list)
            for (fam, _idx, _tid), grp in sorted(tasks.items()):
                assert len(grp) == 2
                sd = float(anchor_sd[fam])
                dc = float(np.mean([float(r["status_quo_loss"]) - float(r["cascade_sq_loss"]) for r in grp])) / sd
                du = float(np.mean([float(r["status_quo_loss"]) - float(r["unguarded_sq_loss"]) for r in grp])) / sd
                diffs_c.append(dc)
                diffs_u.append(du)
                by_fam_c[fam].append(dc)
            ref = summary[sec]["arms"][arm]["pooled"]
            mc, loc, hic, pc = _paired_t(diffs_c)
            assert abs(mc - ref["mean_single_minus_cascade_sd"]) <= 1e-10
            assert abs(loc - ref["paired_task_t_interval_95"][0]) <= 1e-10
            assert abs(hic - ref["paired_task_t_interval_95"][1]) <= 1e-10
            assert abs(pc - ref["two_sided_p"]) <= 1e-10
            ref_u = ref["contrasts"]["vs_unguarded_cascade_U"]
            mu, lou, hiu, pu = _paired_t(diffs_u)
            assert abs(mu - ref_u["mean_arm_minus_comparator_sd"]) <= 1e-10
            assert abs(lou - ref_u["paired_task_t_interval_95"][0]) <= 1e-10
            assert abs(hiu - ref_u["paired_task_t_interval_95"][1]) <= 1e-10
            assert abs(pu - ref_u["two_sided_p"]) <= 1e-10
            cert_n = sum(1 for r in arm_rows if r["certified"] == "True")
            assert cert_n == ref["single_certified"]
            checked += 2
            for fam in FAMS:
                fref = summary[sec]["arms"][arm]["families"][fam]
                fm, flo, fhi, fp = _paired_t(by_fam_c[fam])
                assert abs(fm - fref["mean_single_minus_cascade_sd"]) <= 1e-10
                assert abs(flo - fref["ci95_sd"][0]) <= 1e-10
                assert abs(fhi - fref["ci95_sd"][1]) <= 1e-10
                assert abs(fp - fref["two_sided_p"]) <= 1e-10
                checked += 1
    return {"b1_contrasts_verified": checked}


def verify_b2() -> dict:
    b2_dir = ART / "v2_or_plan_b_facsize_diagnostics_v1"
    rev10_dir = ART / "v2_or_rev10_or_complete_v1"
    summary = json.loads((b2_dir / "summary.json").read_text(encoding="utf-8"))
    with (b2_dir / "per_run_ledger.csv").open("r", encoding="utf-8") as fh:
        b2_rows = list(csv.DictReader(fh))
    assert len(b2_rows) == 240, f"Expected 240 B2 ledger rows, got {len(b2_rows)}"
    by_arm_task: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_arm_cert: dict[str, int] = defaultdict(int)
    for r in b2_rows:
        by_arm_task[r["method_name"]][int(r["target_task_idx"])].append(float(r["status_quo_loss"]))
        if r["certified"] == "True":
            by_arm_cert[r["method_name"]] += 1

    with (rev10_dir / "per_run_ledger.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["family"] == "SimOpt_FacilitySize":
                by_arm_task[r["method_name"]][int(r["target_task_idx"])].append(float(r["status_quo_loss"]))
                if r["certified"] == "True":
                    by_arm_cert[r["method_name"]] += 1

    # Verify arm means and certification counts
    for arm in (
        "Tightened-MarginalKG-p50",
        "SingleSlotKG-Trace",
        "CascadeKG-Trace",
        "SingleSlotKG-ColdTarget",
        "CascadeKG-ColdTarget",
        "GP-FTA-FeasibleKG",
        "PublicPsi-TargetGP-TS",
    ):
        task_means = [float(np.mean(by_arm_task[arm][t])) for t in range(24)]
        assert abs(float(np.mean(task_means)) - summary["arms"][arm]["mean_sq_loss"]) <= 1e-6
        assert by_arm_cert[arm] == summary["arms"][arm]["cert_count"]

    # Verify all 9 key paired contrasts (including rev10 archived CA-TS and Marginal KG)
    pairs = [
        ("Tightened-MarginalKG-p50", "CascadeKG-Trace", summary["contrasts_vs_cascade_kg"]["Tightened-MarginalKG-p50"]["native"]),
        ("GP-FTA-FeasibleKG", "Tightened-MarginalKG-p50", summary["factorial_and_mechanism_contrasts"]["marginal_minus_tightened_p50"]["native"]),
        ("SingleSlotKG-Trace", "CascadeKG-Trace", summary["factorial_and_mechanism_contrasts"]["warm_singleslot_minus_warm_cascade"]["native"]),
        ("SingleSlotKG-ColdTarget", "CascadeKG-ColdTarget", summary["factorial_and_mechanism_contrasts"]["cold_singleslot_minus_cold_cascade"]["native"]),
        ("SingleSlotKG-Trace", "SingleSlotKG-ColdTarget", summary["factorial_and_mechanism_contrasts"]["warm_minus_cold_singleslot"]["native"]),
        ("CascadeKG-Trace", "CascadeKG-ColdTarget", summary["factorial_and_mechanism_contrasts"]["warm_minus_cold_cascade"]["native"]),
        ("SingleSlotKG-ColdTarget", "PublicPsi-TargetGP-TS", summary["factorial_and_mechanism_contrasts"]["cold_singleslot_minus_ca_ts"]["native"]),
        ("CascadeKG-ColdTarget", "PublicPsi-TargetGP-TS", summary["factorial_and_mechanism_contrasts"]["cold_cascade_minus_ca_ts"]["native"]),
    ]
    for a, b, ref in pairs:
        diffs = [float(np.mean(by_arm_task[a][t]) - np.mean(by_arm_task[b][t])) for t in range(24)]
        m, lo, hi, pv = _paired_t(diffs)
        assert abs(m - ref["mean_diff"]) <= 1e-6, (a, b, m, ref["mean_diff"])
        assert abs(lo - ref["ci95_lo"]) <= 1e-6
        assert abs(hi - ref["ci95_hi"]) <= 1e-6
        assert abs(pv - ref["p_two_sided"]) <= 1e-6

    # Verify warm vs cold multi-slot interaction
    inter_diffs = [
        (float(np.mean(by_arm_task["SingleSlotKG-Trace"][t]) - np.mean(by_arm_task["CascadeKG-Trace"][t])))
        - (float(np.mean(by_arm_task["SingleSlotKG-ColdTarget"][t]) - np.mean(by_arm_task["CascadeKG-ColdTarget"][t])))
        for t in range(24)
    ]
    im, ilo, ihi, ipv = _paired_t(inter_diffs)
    iref = summary["factorial_and_mechanism_contrasts"]["warm_minus_cold_multislot_interaction"]["native"]
    assert abs(im - iref["mean_diff"]) <= 1e-6
    assert abs(ilo - iref["ci95_lo"]) <= 1e-6
    assert abs(ihi - iref["ci95_hi"]) <= 1e-6
    assert abs(ipv - iref["p_two_sided"]) <= 1e-6

    # Verify compact inputs telemetry row count & step-telemetry CSV
    with (b2_dir / "step_telemetry_by_arm.csv").open("r", encoding="utf-8") as fh:
        tel_rows = list(csv.DictReader(fh))
    assert len(tel_rows) == 300, f"Expected 300 step telemetry rows, got {len(tel_rows)}"
    return {"b2_arms_verified": 7, "b2_contrasts_verified": 9, "b2_telemetry_rows": len(tel_rows)}


def main() -> None:
    _verify_paired_t_scale_invariance()
    res = {**verify_b1(), **verify_b2(), "scale_invariance_regression": "PASS", "status": "PASS"}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
