"""Deterministic unit tests for Round 5 Wave 1B (P1-D) Zero-Resolve Derived Cleanup.

Verifies:
1. Strict RFC-8259 JSON compliance (`parse_constant` rejecting NaN/Infinity) across all 3
   derived `v1p1` JSON artifacts and helper functions.
2. Bit-identical preservation of all 3 Commit 4A source summary JSONs and exact stamping of
   `execution_snapshot_commit = "c40398b8898ec7f3bced4cca0a3270512ed93402"`.
3. Track A YA 96-row per-arm certificate table invariants (`14/96` > 30s matching GPT-6 Pro's
   per-arm breakdown, `7/14` without LPComp, `96/96` `T_K_2pct < 30s`, `dual_bound` vs
   `restricted_dual_bound` scope separation, `T_cert_2pct` recorded vs `null` +
   `final_wall_upper_bound`).
4. Track B exact Student-t (`df=7`, `t_crit=2.3646242510102993`) 95% CIs across all 340 paired
   blocks (`+0.030924 -> [-0.08893, +0.15078]`), headline override to
   `"INCONCLUSIVE_STOPPED_DEV_PROTOTYPE"`, exact §5.1 honest relabelings, and scheduler
   wall-clock audit with `"missing_not_zero"` markers (never `0.0`).
5. Track C accurate renaming (`"Unconditional-Gen" -> "SCBO + unconditional Q"`), exact paired
   verification figures (`~0.000976` Dynamic vs Static improvement, `8/8` wins for
   `SCBO + unconditional Q` over Dynamic), and exact §5.3 scoped conclusion without causal
   isolation overclaims.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import pytest
from scipy.stats import t as student_t

from experiments.export_round5_derived_cleanup import (
    BMP_ROOT,
    DEFAULT_OUT_PATHS,
    EXECUTION_SNAPSHOT_COMMIT,
    EXPECTED_IMMUTABLE_SOURCE_SHA256,
    EXPECTED_YA_OVERRUNS_BY_ARM,
    TRACKB_HEADLINE_DEPRECATED_RAW,
    TRACKB_HEADLINE_DERIVED,
    TRACKB_HONEST_ARM_IDENTITY,
    TRACKB_LIKELIHOOD_IDENTITY,
    TRACKB_SCIENTIFIC_SCOPE,
    TRACKC_NEW_UNCOND_NAME,
    TRACKC_OLD_UNCOND_NAME,
    build_ya_cert_table_from_raw_units,
    compute_student_t_ci95,
    file_sha256,
    strict_loads_rfc8259,
    transform_trackb_derived,
    transform_trackc_derived,
    verify_immutable_source_hashes,
)


def test_strict_rfc8259_rejects_nan_and_infinity() -> None:
    for bad in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', "[1.0, NaN]"):
        with pytest.raises(ValueError, match="Non-RFC8259"):
            strict_loads_rfc8259(bad)

    ok = strict_loads_rfc8259('{"a": 1.25, "b": null, "c": [true, false, "missing_not_zero"]}')
    assert ok["b"] is None
    assert ok["c"][2] == "missing_not_zero"


def test_commit_4a_immutable_sources_untouched_and_all_derived_rfc8259() -> None:
    src_hashes = verify_immutable_source_hashes(BMP_ROOT)
    assert src_hashes == {
        "tracka_ya": "e4e7922ca54d4da921663972345d1ae59d4d43c5963abf2aef19f3b6446ca191",
        "trackb": "f1c1fadc2028dc73aef5d15d5f19d32fefea8f7b192f7297bbcc1ca8de1a5dba",
        "trackc": "e8e3ac4c381e8e390dc65ba9870835926771bfbf5ba643ec204a144360b8dd77",
    }

    for key, rel_out in DEFAULT_OUT_PATHS.items():
        out_path = BMP_ROOT / rel_out
        assert out_path.is_file(), f"Missing derived artifact: {out_path}"
        raw_bytes = out_path.read_bytes()
        assert 0 < len(raw_bytes) < 1024 * 1024, f"{rel_out} size out of compact bounds: {len(raw_bytes)}"
        doc = strict_loads_rfc8259(raw_bytes.decode("utf-8"))
        prov = doc["derived_provenance"]
        assert prov["zero_re_solves"] is True
        assert prov["execution_snapshot_commit"] == EXECUTION_SNAPSHOT_COMMIT
        assert prov["original_runtime_git_base_commit"] == "361dbbdb09de2b923761d11a15f66711d86214be"
        assert prov["source_summary_file"] == EXPECTED_IMMUTABLE_SOURCE_SHA256[key][0]
        assert prov["source_summary_sha256"] == EXPECTED_IMMUTABLE_SOURCE_SHA256[key][1]


def test_tracka_ya_per_arm_cert_table_invariants() -> None:
    ya_path = BMP_ROOT / DEFAULT_OUT_PATHS["tracka_ya"]
    doc = strict_loads_rfc8259(ya_path.read_text(encoding="utf-8"))

    counts = doc["summary_counts"]
    rows = doc["per_arm_certificate_table"]
    assert len(rows) == 96
    assert counts["n_targets"] == 16
    assert counts["n_arms"] == 6
    assert counts["total_arm_runs"] == 96

    # Exact GPT-6 Pro §2.2 P1-C 14/96 >30s breakdown & 96/96 T_K_2pct < 30s
    assert counts["overran_30s_total"] == 14
    assert counts["overran_30s_by_arm"] == EXPECTED_YA_OVERRUNS_BY_ARM
    assert counts["overran_30s_by_short_arm"] == {
        "Online-Cold": 2,
        "J": 3,
        "Y": 0,
        "YA": 2,
        "FullDom-Qy": 4,
        "YA-Qy": 3,
    }
    assert counts["overran_30s_without_lpcomp_count"] == 7
    assert counts["overran_30s_with_lpcomp_count"] == 7
    assert counts["T_K_2pct_lt_30s_count"] == 96
    assert counts["T_K_2pct_lt_30s_rate"] == 1.0

    required_cols = {
        "family",
        "target_id",
        "arm_name",
        "status",
        "primal_value",
        "solver_primal_value",
        "dual_bound",
        "restricted_dual_bound",
        "actual_gap",
        "T_K_2pct",
        "T_cert_2pct",
        "final_wall_upper_bound",
        "observed_wall_sec",
        "overran_30s",
    }

    recounted_overruns = {k: 0 for k in EXPECTED_YA_OVERRUNS_BY_ARM}
    for r in rows:
        assert required_cols.issubset(r.keys())
        assert r["family"] in ("F_primary", "F_mixed")
        assert r["status"] in ("optimal", "time_limit")
        assert 0.0 < float(r["T_K_2pct"]) < 30.0
        assert bool(r["overran_30s"]) is (float(r["observed_wall_sec"]) > 30.0)
        if r["overran_30s"]:
            recounted_overruns[r["arm_name"]] += 1

        u = float(r["primal_value"])
        if r["is_restricted_domain"]:
            assert r["dual_bound"] is None
            assert r["restricted_dual_bound"] is not None
            assert r["gap_scope"] == "restricted"
            assert r["T_cert_2pct"] is None
            l_r = float(r["restricted_dual_bound"])
            assert math.isclose(float(r["actual_gap"]), max(0.0, (u - l_r) / u), abs_tol=1e-9)
            if u <= 1.02 * l_r + 1e-9:
                assert r["final_wall_upper_bound"] == r["observed_wall_sec"]
        else:
            assert r["dual_bound"] is not None
            assert r["restricted_dual_bound"] is None
            assert r["gap_scope"] == "global"
            assert r["T_cert_2pct"] is not None and float(r["T_cert_2pct"]) < 30.0
            l_g = float(r["dual_bound"])
            assert math.isclose(float(r["actual_gap"]), max(0.0, (u - l_g) / u), abs_tol=1e-9)

    assert recounted_overruns == EXPECTED_YA_OVERRUNS_BY_ARM


def test_ya_cert_table_censored_final_wall_when_2pct_not_achieved() -> None:
    """Verify final_wall_upper_bound is None when neither T_cert_2pct nor final 2% gap holds."""
    ya_sum = strict_loads_rfc8259(
        (BMP_ROOT / EXPECTED_IMMUTABLE_SOURCE_SHA256["tracka_ya"][0]).read_text(encoding="utf-8")
    )
    gov = ya_sum["governance_audit"]
    mock_units = []
    for idx in range(16):
        fam = "F_primary" if idx < 8 else "F_mixed"
        arms = {}
        for pos, aname in enumerate(EXPECTED_YA_OVERRUNS_BY_ARM.keys()):
            is_rest = aname not in ("Online-Cold", "FullDom-Qy-LPComp")
            over = pos < EXPECTED_YA_OVERRUNS_BY_ARM[aname] and idx < EXPECTED_YA_OVERRUNS_BY_ARM[aname]
            # Match exact overrun counts per arm across the 16 mock units
            over = idx < EXPECTED_YA_OVERRUNS_BY_ARM[aname]
            wall = 30.05 if over else 15.0
            # Make unit 0 YA-Cut-Only fail the 2% final gap (U=200, L_R=100 -> 50% gap)
            bad_gap = idx == 0 and aname == "YA-Cut-Only"
            u_val = 200.0 if bad_gap else 100.0
            l_val = 100.0
            arms[aname] = {
                "status": "time_limit" if over else "optimal",
                "is_restricted_domain": is_rest,
                "primal_value": u_val,
                "solver_primal_value": u_val,
                "dual_bound": None if is_rest else l_val,
                "restricted_dual_bound": l_val if is_rest else None,
                "restricted_gap": ((u_val - l_val) / u_val) if is_rest else None,
                "returned_in_R": True,
                "returned_source": "restricted_solver_incumbent" if is_rest else "online_cold_solver_incumbent",
                "rel_gap_to_L_ref": 0.001,
                "T_K_2pct": 2.0,
                "T_cert_2pct": "+inf" if is_rest else 2.5,
                "total_wall_sec": wall,
                "mip_node_count": 10,
                "execution_position": pos,
            }
        mock_units.append(
            {
                "unit": {"unit_index": idx, "family_id": fam, "instance_id": f"mock_{idx:03d}"},
                "run_governance": copy.deepcopy(gov),
                "arm_execution_order": list(EXPECTED_YA_OVERRUNS_BY_ARM.keys()),
                "arms": arms,
            }
        )

    res = build_ya_cert_table_from_raw_units(mock_units, ya_sum)
    bad_row = [
        r
        for r in res["per_arm_certificate_table"]
        if r["target_id"] == "mock_000" and r["arm_name"] == "YA-Cut-Only"
    ][0]
    assert bad_row["T_cert_2pct"] is None
    assert bad_row["final_wall_upper_bound"] is None
    assert math.isclose(bad_row["actual_gap"], 0.5, abs_tol=1e-12)


def test_trackb_exact_student_t7_cis_honest_relabeling_and_wall_audit() -> None:
    expected_t7 = float(student_t.ppf(0.975, df=7))
    assert math.isclose(expected_t7, 2.3646242510102993, rel_tol=0.0, abs_tol=1e-9)

    tb_path = BMP_ROOT / DEFAULT_OUT_PATHS["trackb"]
    doc = strict_loads_rfc8259(tb_path.read_text(encoding="utf-8"))

    # 1. Headline override & honest relabeling (§5.1–§5.2)
    hv = doc["honest_verdict"]
    assert hv["headline"] == TRACKB_HEADLINE_DERIVED
    assert hv["headline"] == "INCONCLUSIVE_STOPPED_DEV_PROTOTYPE"
    assert hv["deprecated_raw_headline"] == TRACKB_HEADLINE_DEPRECATED_RAW
    assert hv["confirmed_amortizable_residual_gain"] is False

    relabel = doc["method_and_scope_relabeling"]
    assert relabel["arm_relabeling"]["Full-Warm-Cascade-KG"] == (
        "Warm single-slot gate-power KG (gate_power_vkg; NOT multi-slot Cascade KG)"
    )
    assert relabel["arm_relabeling"]["Cold-Cascade-KG"] == (
        "Cold single-slot gate-power KG (gate_power_vkg)"
    )
    assert relabel["arm_relabeling"]["Full-CA-TS"] == (
        "Archive-assisted TS (warm prior + adaptive release; NOT archive-free CA-TS)"
    )
    assert relabel["likelihood_identity"] == TRACKB_LIKELIHOOD_IDENTITY
    assert relabel["scientific_scope"] == TRACKB_SCIENTIFIC_SCOPE

    # 2. Exact benchmark CI check: +0.030924 -> [-0.08893, +0.15078]
    eqtot_kg = hv["M120_ID_equal_total_delta_vs_Warm_SingleSlot_GatePower_KG"]
    assert round(eqtot_kg["mean_saving_delta_task_level"], 6) == 0.030924
    assert round(eqtot_kg["task_level_ci95_lo"], 5) == -0.08893
    assert round(eqtot_kg["task_level_ci95_hi"], 5) == 0.15078

    # 3. Exhaustively verify ALL 336 + 4 = 340 paired blocks use exact t_7 (never 1.96)
    checked_paired = 0
    for hk in (
        "M120_ID_equal_total_delta_vs_Warm_SingleSlot_GatePower_KG",
        "M120_ID_equal_total_delta_vs_Archive_Assisted_TS",
        "M120_ID_equal_train_delta_vs_Warm_SingleSlot_GatePower_KG",
        "M120_OOD_equal_total_delta_vs_Warm_SingleSlot_GatePower_KG",
    ):
        blk = hv[hk]
        lo, hi, df, tc = compute_student_t_ci95(
            blk["mean_saving_delta_task_level"], blk["task_level_se"], blk["n_independent_tasks"]
        )
        assert df == 7 and math.isclose(tc, expected_t7, abs_tol=1e-15)
        assert math.isclose(blk["task_level_ci95_lo"], lo, abs_tol=1e-14)
        assert math.isclose(blk["task_level_ci95_hi"], hi, abs_tol=1e-14)
        checked_paired += 1

    for by_slice in doc["residual_tables"].values():
        for by_fview in by_slice.values():
            for by_gen_map in by_fview.values():
                for seven_rows in by_gen_map.values():
                    assert "1_Cold-Cascade-KG" not in seven_rows
                    assert "2_Full-CA-TS" not in seven_rows
                    assert "3_Full-Warm-Cascade-KG" not in seven_rows
                    for row in seven_rows.values():
                        assert row["honest_arm_identity"] in TRACKB_HONEST_ARM_IDENTITY.values()
                        assert row["likelihood_identity"] == TRACKB_LIKELIHOOD_IDENTITY
                        assert "paired_vs_full_warm_cascade_kg" not in row
                        assert "paired_vs_full_ca_ts" not in row
                        for pk in ("paired_vs_warm_single_slot_kg", "paired_vs_archive_assisted_ts"):
                            blk = row[pk]
                            lo, hi, df, tc = compute_student_t_ci95(
                                blk["mean_saving_delta_task_level"],
                                blk["task_level_se"],
                                blk["n_independent_tasks"],
                            )
                            assert df == 7 and math.isclose(tc, expected_t7, abs_tol=1e-15)
                            assert math.isclose(blk["task_level_ci95_lo"], lo, abs_tol=1e-14)
                            assert math.isclose(blk["task_level_ci95_hi"], hi, abs_tol=1e-14)
                            if blk["task_level_se"] > 0.0:
                                old_lo, old_hi = blk["deprecated_normal_1p96_ci95"]
                                assert (hi - lo) > (old_hi - old_lo)
                            checked_paired += 1

    assert checked_paired == 340

    # 4. Scheduler wall-clock audit & strict 'missing_not_zero' markers (NEVER 0.0!)
    wall_audit = doc["scheduler_wall_clock_audit"]
    assert wall_audit["metered_in_raw_summary"]["is_closed_total_cost"] is False
    rec_v2 = wall_audit["recovered_scheduler_totals_v2"]
    assert rec_v2["n_completed_shards"] == 14
    assert (
        rec_v2["sum_cpu_cores_x_wrapper_elapsed_core_hours"]
        > wall_audit["metered_in_raw_summary"]["metered_subtotal_core_hours"]
    )
    assert wall_audit["grand_upper_bound_including_failed_v1"]["within_10_core_hour_cap"] is True

    unrec = wall_audit["unrecoverable_individual_sections"]
    for missing_key in (
        "stage1_parent_task_pool_and_exclusion_audit_sec",
        "stage1_per_item_pre_timer_task_pool_construction_sec",
        "stage1_per_item_post_verification_witness_truth_audit_sec",
        "stage2_pre_timer_pool_and_stage1_io_sec",
        "stage3_worker_spawn_and_json_write_overhead_sec",
        "stage4_sync_run_on_aggregate_wall_sec",
        "exact_decomposed_single_thread_cpu_total_sec",
    ):
        assert unrec[missing_key] == "missing_not_zero"
        assert unrec[missing_key] not in (0, 0.0, "0", "0.0", None)


def test_trackb_and_trackc_pure_transforms_reproducible_offline() -> None:
    tb_raw = strict_loads_rfc8259(
        (BMP_ROOT / EXPECTED_IMMUTABLE_SOURCE_SHA256["trackb"][0]).read_text(encoding="utf-8")
    )
    tb_saved = strict_loads_rfc8259(
        (BMP_ROOT / DEFAULT_OUT_PATHS["trackb"]).read_text(encoding="utf-8")
    )
    tb_recomputed = transform_trackb_derived(
        tb_raw,
        tb_saved["scheduler_wall_clock_audit"],
        derived_utc=tb_saved["derived_provenance"]["derived_utc"],
    )
    assert tb_recomputed == tb_saved

    tc_raw = strict_loads_rfc8259(
        (BMP_ROOT / EXPECTED_IMMUTABLE_SOURCE_SHA256["trackc"][0]).read_text(encoding="utf-8")
    )
    tc_saved = strict_loads_rfc8259(
        (BMP_ROOT / DEFAULT_OUT_PATHS["trackc"]).read_text(encoding="utf-8")
    )
    tc_recomputed = transform_trackc_derived(
        tc_raw,
        derived_utc=tc_saved["derived_provenance"]["derived_utc"],
    )
    assert tc_recomputed == tc_saved


def test_trackc_renaming_paired_figures_and_scoped_conclusion() -> None:
    tc_path = BMP_ROOT / DEFAULT_OUT_PATHS["trackc"]
    doc = strict_loads_rfc8259(tc_path.read_text(encoding="utf-8"))

    # 1. Accurate renaming: 'Unconditional-Gen' -> 'SCBO + unconditional Q'
    seven_arms = doc["seven_arm_micro_gate_table"]
    assert TRACKC_OLD_UNCOND_NAME not in seven_arms
    assert TRACKC_NEW_UNCOND_NAME in seven_arms
    assert len(seven_arms) == 7

    for tgt in doc["per_target_digest"]:
        arms_200 = tgt["arms_at_200"]
        assert TRACKC_OLD_UNCOND_NAME not in arms_200
        assert TRACKC_NEW_UNCOND_NAME in arms_200

    for h2h in doc["paired_head_to_head"].values():
        assert TRACKC_OLD_UNCOND_NAME not in h2h["comparison"]

    # 2. Exact paired verification figures (§5.3)
    pvf = doc["paired_verification_figures"]
    dyn_stat = pvf["dynamic_vs_static_contextual_RQ_at_200"]
    assert math.isclose(
        dyn_stat["static_minus_dynamic_capped_obj_improvement_mean"],
        0.0009764225,
        abs_tol=1e-8,
    )
    assert dyn_stat["feasible_rate_200_diff"] == 0.0
    assert dyn_stat["dynamic_wins_ties_losses_at_200"] == [1, 5, 2]

    unc_dyn = pvf["scbo_unconditional_Q_vs_dynamic_contextual_RQ_at_200"]
    assert unc_dyn["scbo_unconditional_Q_beats_dynamic_targets"] == 8
    assert unc_dyn["scbo_unconditional_Q_beats_dynamic_fraction"] == 1.0
    assert unc_dyn["scbo_unconditional_Q_wins_ties_losses_at_200"] == [8, 0, 0]
    assert unc_dyn["dynamic_wins_ties_losses_vs_scbo_unconditional_Q_at_200"] == [0, 0, 8]

    # 3. Scoped scientific conclusion (§5.3)
    sc = doc["scoped_scientific_conclusion"]
    assert sc["expansion_decision"] == "STOP_8_CORE_HOUR_EXPANSION"
    assert sc["causal_isolation_claimed"] is False
    stmt = sc["statement"]
    assert "56D rover" in stmt
    assert "M_trn=20" in stmt
    assert "200-query budget" in stmt
    assert "without claiming causal isolation" in stmt
    assert "0.97097526" in stmt

    # 4. Commit 4A source files still untouched after test suite
    assert (
        file_sha256(BMP_ROOT / EXPECTED_IMMUTABLE_SOURCE_SHA256["trackc"][0])
        == EXPECTED_IMMUTABLE_SOURCE_SHA256["trackc"][1]
    )
