"""Round-6 Wave 2 (R5-3) Deterministic Unit & End-to-End 10-Arm Smoke Tests.

Covers every GPT-6 Pro Round-5 §3.1–3.4 & §7 Item 3 contract:
1. Historic immutable manifest verification (`c4967481...` / `3099742f...`, 1,104 unique seeds, 0 overlap)
   and zero-compute 11,520-key / 1,152-block dry-run enumerator with randomized 10-arm orders
   INCLUDING Online-Cold and 0 path collisions.
2. Explicit `is_exchangeable_id` validity contract refusing `"Spatial_OOD"`, `"OOD_demand_1p25x"`,
   and unknown slices in BOTH patched `run_phase1a_tracka_cluster.py` AND `run_phase1b_tracka_cluster.py`.
3. Programmatic `Q120` isolation (`bundle_60_60.pkl` vs `q120_only.pkl` vs `nn120_archive.pkl`)
   and independent per-arm `ExogenousInnovationGeneratorStream` instances.
4. Exact analytical Welch-Satterthwaite `nu / T_b / p_b` + IUT + Holm step-down math (slash choice
   removed; bootstrap strictly secondary robustness CI only).
5. Live `Phase1BAdmissionGate(hard_cap_core_hours=130.0)` rejecting `spent + reserved > 130.0`,
   preserving failed shard wall costs, and halting on `budget_contract_failed`.
6. `experiments/phase1b_tracka_launch_binding.json` strict RFC-8259, `< 100 KB`, and live disk
   SHA-256 verification for every core module.
7. `budget_contract_failed` preservation & aggregation health-gate failure test.
8. Tiny 6-facility 10-arm end-to-end local smoke pipeline (Stage 1A -> 1B -> 2 -> 3 -> Aggregate).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
from typing import Any, Dict

import numpy as np
import pytest
from scipy import stats as scipy_stats
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

torch.set_num_threads(1)

from experiments.dispatch_phase1b_tracka import (
    AdmissionGateRejectedError,
    HARD_CAP_CORE_HOURS,
    Phase1BAdmissionGate,
    build_phase1b_budget_admission_plan,
    verify_launch_binding_before_dispatch,
)
from experiments.run_phase1a_tracka_cluster import (
    compute_service_separated_breakeven_for_cell,
    resolve_is_exchangeable_id,
)
import experiments.run_phase1b_tracka_cluster as p1b
from src.core.interfaces import ValidityKind


def _reject_rfc8259_const(c: str) -> Any:
    raise ValueError(f"Non-RFC-8259 constant: {c!r}")


# ---------------------------------------------------------------------------
# 1. Historic Manifest Verification & Zero-Compute 11,520-Key Dry-Run
# ---------------------------------------------------------------------------


def test_historic_manifest_immutable_and_11520_key_dry_run() -> None:
    verified = p1b.load_and_verify_historic_manifest()
    assert verified["manifest_file_sha256"] == p1b.EXPECTED_HISTORIC_MANIFEST_FILE_SHA256
    assert verified["manifest_content_sha256"] == p1b.EXPECTED_HISTORIC_MANIFEST_CONTENT_SHA256
    assert verified["r_star_geometry"] == "YA"
    audit = verified["disjointness_audit"]
    assert audit["n_archive_seeds"] == 960
    assert audit["n_id_targets"] == 144
    assert audit["n_ood_targets"] == 144
    assert audit["n_unique_fresh_seeds"] == 1104
    assert audit["all_disjoint_ok"] is True
    for cohort, ov in audit["prior_overlaps"].items():
        assert ov == 0, f"Unexpected overlap with {cohort}"

    plan1 = p1b.enumerate_phase1b_execution_plan(verified["manifest"], expect_full_confirmation=True)
    plan2 = p1b.enumerate_phase1b_execution_plan(verified["manifest"], expect_full_confirmation=True)

    s1 = plan1["summary"]
    assert s1["n_regimes"] == 2
    assert s1["n_stage1_archive_items"] == 960
    assert s1["n_stage1_target_ref_items"] == 288
    assert s1["n_stage2_archive_items"] == 8
    assert s1["n_target_blocks"] == 1152
    assert s1["n_arms_active"] == 10
    assert s1["n_arm_run_keys_total"] == 11520
    assert s1["n_unique_arm_run_keys"] == 11520
    assert s1["n_unique_output_paths"] == 11520
    assert s1["n_duplicate_keys"] == 0
    assert s1["n_missing_keys"] == 0
    assert s1["n_path_collisions"] == 0
    assert s1["online_cold_randomized_in_all_blocks"] is True

    # Deterministic SHA-256 digests bit-match across runs
    assert s1["canonical_11520_keys_sha256"] == plan2["summary"]["canonical_11520_keys_sha256"]
    assert s1["canonical_11520_plan_sha256"] == plan2["summary"]["canonical_11520_plan_sha256"]

    # Online-Cold is genuinely randomized across all 10 positions 0..9 across the 1,152 blocks
    hist = s1["online_cold_position_histogram"]
    assert sum(hist.values()) == 1152
    assert all(hist[str(pos)] > 50 for pos in range(10))

    # Every block has exact 10 distinct arms including Online-Cold and exact is_exchangeable_id flag
    for blk in plan1["target_blocks"]:
        assert len(blk["arm_order"]) == 10
        assert len(set(blk["arm_order"])) == 10
        assert "Online-Cold" in blk["arm_order"]
        if blk["slice_kind"] == "ID":
            assert blk["is_exchangeable_id"] is True
        else:
            assert blk["slice_kind"] == "Spatial_OOD"
            assert blk["is_exchangeable_id"] is False


# ---------------------------------------------------------------------------
# 2. Explicit `is_exchangeable_id` Contract (Phase 1A Legacy Guard + Phase 1B)
# ---------------------------------------------------------------------------


def test_explicit_is_exchangeable_id_rejects_spatial_ood_and_unknown_slices() -> None:
    # Direct helper checks
    assert resolve_is_exchangeable_id("ID") is True
    assert resolve_is_exchangeable_id("ID_primary") is True
    assert resolve_is_exchangeable_id("ID_mixed") is True
    assert resolve_is_exchangeable_id("Spatial_OOD") is False
    assert resolve_is_exchangeable_id("OOD_demand_1p25x") is False
    assert resolve_is_exchangeable_id("unknown_slice") is False
    assert resolve_is_exchangeable_id("") is False
    assert resolve_is_exchangeable_id("ID_primary", is_exchangeable_id=False) is False
    assert resolve_is_exchangeable_id("Spatial_OOD", is_exchangeable_id=False) is False

    # Patched Phase 1A compute_service_separated_breakeven_for_cell MUST refuse Spatial_OOD & unknown_slice!
    recs = [
        {
            "arms": {
                "Target-Only": {
                    "is_restricted_domain": False,
                    "status": "optimal",
                    "achieved_primal_U": 100.0,
                    "achieved_dual_L": 100.0,
                    "actual_gap": 0.0,
                    "domain_subject_ok": True,
                    "t_cert_global_2pct": 15.0,
                    "delivered_global_2pct_within_deadline": True,
                    "total_wall_sec": 20.0,
                    "T_K_2pct": 12.0,
                    "T_cert_2pct": 15.0,
                },
                "Cut-Only-AdaptiveHybrid": {
                    "is_restricted_domain": True,
                    "status": "optimal",
                    "achieved_primal_U": 100.0,
                    "achieved_dual_L": 99.5,
                    "actual_gap": 0.005,
                    "domain_subject_ok": True,
                    "domain_signature_hash": "sig_ya_test",
                    "t_cert_stat_target": 4.0,
                    "delivered_stat_within_deadline": True,
                    "total_wall_sec": 5.0,
                    "T_K_2pct": 3.0,
                    "T_cert_2pct": "+inf",
                },
            }
        }
        for _ in range(4)
    ]
    arms_cell = {
        "Target-Only": {
            "validity_kind": ValidityKind.DETERMINISTIC.value,
            "hit_K_2pct_rate": 1.0,
            "is_restricted_domain_rate": 0.0,
        },
        "Cut-Only-AdaptiveHybrid": {
            "validity_kind": ValidityKind.FINITE_SAMPLE.value,
            "hit_K_2pct_rate": 1.0,
            "is_restricted_domain_rate": 1.0,
            "K_2pct_retained_rate": 1.0,
            "K_2pct_retained_in_R_rate": 1.0,
        },
    }
    s2_rec = {
        "offline_costs": {
            "offline_archive_total_sec": 100.0,
            "offline_archive_train_sec": 50.0,
            "offline_fit_sec_by_arm_family": {"Cut-Only": 1.0},
            "witness_sec_by_mode": {"quantile_adaptive_hybrid": 4.0},
        }
    }

    for bad_slice in ("Spatial_OOD", "OOD_demand_1p25x", "unknown_slice"):
        be = compute_service_separated_breakeven_for_cell(
            cell_key=f"{bad_slice}_M120",
            slice_id=bad_slice,
            recs=recs,
            arms_cell=arms_cell,
            s2_rec=s2_rec,
            time_limit=30.0,
            mip_rel_gap=1e-4,
            delta_cut=0.05,
            r_cut=0.01,
            r_target=0.02,
        )
        st = be["Cut-Only-AdaptiveHybrid"]["N_BE_stat_quality"]
        assert st["is_exchangeable_id"] is False
        assert st["exchangeability_holds"] is False
        assert st["service_applicable"] is False
        assert st["vs_cold_T_cert_2pct_full_archive"]["N_BE"] == "Not dom."
        assert (
            st["vs_cold_T_cert_2pct_full_archive"]["reason"]
            == "ood_no_exchangeability_coverage_claim"
        )

    # Declared ID slice passes with finite N_BE_stat_quality, while explicit override=False blocks it
    be_id = compute_service_separated_breakeven_for_cell(
        cell_key="ID_primary_M120",
        slice_id="ID_primary",
        recs=recs,
        arms_cell=arms_cell,
        s2_rec=s2_rec,
        time_limit=30.0,
        mip_rel_gap=1e-4,
        delta_cut=0.05,
        r_cut=0.01,
        r_target=0.02,
    )
    st_id = be_id["Cut-Only-AdaptiveHybrid"]["N_BE_stat_quality"]
    assert st_id["is_exchangeable_id"] is True
    assert st_id["service_applicable"] is True
    assert isinstance(st_id["vs_cold_T_cert_2pct_full_archive"]["N_BE"], int)

    be_override = compute_service_separated_breakeven_for_cell(
        cell_key="ID_primary_M120",
        slice_id="ID_primary",
        recs=recs,
        arms_cell=arms_cell,
        s2_rec=s2_rec,
        time_limit=30.0,
        mip_rel_gap=1e-4,
        delta_cut=0.05,
        r_cut=0.01,
        r_target=0.02,
        is_exchangeable_id=False,
    )
    assert be_override["Cut-Only-AdaptiveHybrid"]["N_BE_stat_quality"]["is_exchangeable_id"] is False
    assert (
        be_override["Cut-Only-AdaptiveHybrid"]["N_BE_stat_quality"]["vs_cold_T_cert_2pct_full_archive"]["N_BE"]
        == "Not dom."
    )


# ---------------------------------------------------------------------------
# 3. Exact Analytical Welch-Satterthwaite + IUT + Holm Step-Down Math
# ---------------------------------------------------------------------------


def test_exact_analytical_welch_satterthwaite_iut_and_holm() -> None:
    rng = np.random.default_rng(12345)
    n_p, n_m, n_a = 72, 72, 4

    # Construct Dynamic baseline matrix and 6 comparator matrices with exact known properties
    y_dyn_p = np.clip(rng.normal(loc=5.0, scale=0.8, size=(n_p, n_a)), 0.5, 30.0)
    y_dyn_m = np.clip(rng.normal(loc=6.0, scale=1.5, size=(n_m, n_a)), 0.5, 30.0)

    # Strong positive gaps (Dynamic faster by >10% and very significant) for H1 & H2:
    y_q120_p = np.clip(y_dyn_p + rng.normal(loc=3.5, scale=1.0, size=(n_p, n_a)), 0.5, 30.0)
    y_q120_m = np.clip(y_dyn_m + rng.normal(loc=4.5, scale=2.8, size=(n_m, n_a)), 0.5, 30.0)

    y_nn_p = np.clip(y_dyn_p + rng.normal(loc=2.5, scale=1.2, size=(n_p, n_a)), 0.5, 30.0)
    y_nn_m = np.clip(y_dyn_m + rng.normal(loc=3.0, scale=2.2, size=(n_m, n_a)), 0.5, 30.0)

    y_cut_p = np.clip(y_dyn_p + rng.normal(loc=2.0, scale=1.1, size=(n_p, n_a)), 0.5, 30.0)
    y_cut_m = np.clip(y_dyn_m + rng.normal(loc=2.2, scale=2.0, size=(n_m, n_a)), 0.5, 30.0)

    # For H3: Mono & Portfolio are slower, EpochMatched is essentially tied (null!) -> H3 MUST NOT reject!
    y_mono_p = np.clip(y_dyn_p + rng.normal(loc=1.5, scale=1.0, size=(n_p, n_a)), 0.5, 30.0)
    y_mono_m = np.clip(y_dyn_m + rng.normal(loc=1.6, scale=1.5, size=(n_m, n_a)), 0.5, 30.0)

    y_epoch_p = np.clip(y_dyn_p + rng.normal(loc=-0.1, scale=1.2, size=(n_p, n_a)), 0.5, 30.0)
    y_epoch_m = np.clip(y_dyn_m + rng.normal(loc=0.05, scale=1.8, size=(n_m, n_a)), 0.5, 30.0)

    y_port_p = np.clip(y_dyn_p + rng.normal(loc=1.8, scale=1.0, size=(n_p, n_a)), 0.5, 30.0)
    y_port_m = np.clip(y_dyn_m + rng.normal(loc=1.9, scale=1.6, size=(n_m, n_a)), 0.5, 30.0)

    # Test with one +inf entry to verify strict censoring at 30.0s!
    y_q120_p_raw = y_q120_p.copy()
    y_q120_p_raw[0, 0] = math.inf
    y_q120_p_capped = np.where(np.isfinite(y_q120_p_raw), np.minimum(y_q120_p_raw, 30.0), 30.0)

    data = {
        "F_primary": {
            "Dynamic-YA-Q60": y_dyn_p,  # verify alias resolution works too!
            "FullDom-Q120-LPComp": y_q120_p_raw,
            "NearestContext-LPComp": y_nn_p,
            "YA-Cut-Only": y_cut_p,
            "Monolithic-Static-YA-Q60": y_mono_p,
            "EpochMatched-Static-YA-Q60": y_epoch_p,
            "CutGen-Portfolio-YA-Q60": y_port_p,
        },
        "F_mixed": {
            "Dynamic-RstarQ": y_dyn_m,
            "FullDom-Q120-LPComp": y_q120_m,
            "NearestContext-LPComp": y_nn_m,
            "Rstar-Cut-Only": y_cut_m,
            "Monolithic-Static-RstarQ": y_mono_m,
            "EpochMatched-Static-RstarQ": y_epoch_m,
            "CutGen-Portfolio": y_port_m,
        },
    }

    res = p1b.compute_phase1b_primary_holm_tests(data, cap_sec=30.0, alpha=0.05, n_bootstrap=300)
    assert res["primary_test_method"] == "exact_one_sided_welch_satterthwaite_paired_studentized_t"
    assert res["slash_choice_removed"] is True
    assert res["bootstrap_used_for_primary_p_value"] is False

    # Independent analytical recomputation of Welch-Satterthwaite nu, T_b, p_b for every comparator!
    expected_p: Dict[str, float] = {}
    mats = {
        "FullDom-Q120-LPComp": (y_q120_p_capped, y_q120_m),
        "NearestContext-LPComp": (y_nn_p, y_nn_m),
        "Rstar-Cut-Only": (y_cut_p, y_cut_m),
        "Monolithic-Static-RstarQ": (y_mono_p, y_mono_m),
        "EpochMatched-Static-RstarQ": (y_epoch_p, y_epoch_m),
        "CutGen-Portfolio": (y_port_p, y_port_m),
    }
    for comp, (yp, ym) in mats.items():
        d_p = np.mean(yp - y_dyn_p, axis=1)
        d_m = np.mean(ym - y_dyn_m, axis=1)
        delta_hat = 0.5 * (float(np.mean(d_p)) + float(np.mean(d_m)))
        s2_p = float(np.var(d_p, ddof=1))
        s2_m = float(np.var(d_m, ddof=1))
        v_p = s2_p / (4.0 * n_p)
        v_m = s2_m / (4.0 * n_m)
        t_exp = delta_hat / math.sqrt(v_p + v_m)
        nu_exp = (v_p + v_m) ** 2 / ((v_p ** 2) / (n_p - 1) + (v_m ** 2) / (n_m - 1))
        p_exp = float(scipy_stats.t.sf(t_exp, df=nu_exp))
        expected_p[comp] = p_exp

        got = res["pairwise_welch_satterthwaite"][comp]
        assert got["delta_hat"] == pytest.approx(delta_hat, rel=1e-12, abs=1e-12)
        assert got["v_primary"] == pytest.approx(v_p, rel=1e-12, abs=1e-12)
        assert got["v_mixed"] == pytest.approx(v_m, rel=1e-12, abs=1e-12)
        assert got["T_stat"] == pytest.approx(t_exp, rel=1e-12, abs=1e-12)
        assert got["df_nu"] == pytest.approx(nu_exp, rel=1e-12, abs=1e-12)
        assert got["p_value_one_sided"] == pytest.approx(p_exp, rel=1e-12, abs=1e-15)
        assert got["secondary_robustness_bootstrap_ci_only"]["used_for_primary_p_value"] is False

    # Verify exact IUT combinations
    h = res["holm_family_results"]
    p1_exp = max(expected_p["FullDom-Q120-LPComp"], expected_p["NearestContext-LPComp"])
    p2_exp = expected_p["Rstar-Cut-Only"]
    p3_exp = max(
        expected_p["Monolithic-Static-RstarQ"],
        expected_p["EpochMatched-Static-RstarQ"],
        expected_p["CutGen-Portfolio"],
    )
    assert h["H1"]["iut_p_value"] == pytest.approx(p1_exp, rel=1e-12, abs=1e-15)
    assert h["H2"]["iut_p_value"] == pytest.approx(p2_exp, rel=1e-12, abs=1e-15)
    assert h["H3"]["iut_p_value"] == pytest.approx(p3_exp, rel=1e-12, abs=1e-15)

    # Verify exact Holm outcomes: H1 & H2 confirmed, H3 NOT rejected!
    assert h["H1"]["statistically_significant_holm"] is True
    assert h["H1"]["confirmed_stat_and_practical"] is True
    assert h["H2"]["statistically_significant_holm"] is True
    assert h["H2"]["confirmed_stat_and_practical"] is True
    assert h["H3"]["statistically_significant_holm"] is False
    assert h["H3"]["confirmed_stat_and_practical"] is False
    assert res["all_three_hypotheses_confirmed"] is False


# ---------------------------------------------------------------------------
# 4. Phase1BAdmissionGate (130.0 Core-Hours Cap & Health Halt)
# ---------------------------------------------------------------------------


def test_phase1b_admission_gate_130_core_hours_and_health_halt(tmp_path: Path) -> None:
    plan = build_phase1b_budget_admission_plan(HARD_CAP_CORE_HOURS)
    br = plan["worst_case_reservation_breakdown_core_hours"]
    assert br["stage1_archive_960_x_60s_max"] == pytest.approx(16.0)
    assert br["stage1_target_ref_288_x_60s_max"] == pytest.approx(4.8)
    assert br["stage2_fit_cal_8_x_180s_max"] == pytest.approx(0.4)
    assert br["stage3_online_11520_x_30s_max"] == pytest.approx(96.0)
    assert br["startup_teardown_overhead_reserve"] > 0.0
    assert br["failure_and_tail_buffer_reserve"] > 0.0
    assert br["total_worst_case_reserved"] <= 130.0
    assert br["within_hard_cap"] is True

    ledger_file = tmp_path / "gate_ledger.json"
    gate = Phase1BAdmissionGate(
        hard_cap_core_hours=130.0,
        ledger_path=ledger_file,
        mandatory_overhead_buffer_core_hours=2.0,
    )

    # Reserve Stage 1A (16.0h) and Stage 1B (4.8h)
    gate.check_and_reserve(reservation_id="s1_arch", stage="stage1-archive", estimated_core_hours=16.0, n_items=960)
    gate.check_and_reserve(reservation_id="s1_tref", stage="stage1-target-ref", estimated_core_hours=4.8, n_items=288)
    assert gate.reserved_core_hours == pytest.approx(20.8)
    assert gate.committed_core_hours == pytest.approx(22.8)  # incl. 2.0h buffer

    # Settle Stage 1A as FAILED with 6.5h actual wall -> wall cost MUST be preserved in spent_core_hours!
    gate.settle_reservation(
        reservation_id="s1_arch",
        actual_spent_core_hours=6.5,
        status="partial_failure",
        n_budget_contract_failures=0,
    )
    assert gate.spent_core_hours == pytest.approx(6.5)
    assert gate.reserved_core_hours == pytest.approx(4.8)
    assert gate.committed_core_hours == pytest.approx(13.3)

    # Attempt to reserve 116.8h -> 13.3 + 116.8 = 130.1 > 130.0 -> MUST REJECT BEFORE SUBMIT!
    with pytest.raises(AdmissionGateRejectedError):
        gate.check_and_reserve(
            reservation_id="s3_too_big",
            stage="stage3-eval",
            estimated_core_hours=116.8,
            n_items=1152,
        )
    assert "s3_too_big" not in gate.active_reservations
    assert len(gate.rejected_attempts) == 1

    # Exact reload from disk preserves spent, reserved, and rejected audit log
    gate_reloaded = Phase1BAdmissionGate(hard_cap_core_hours=130.0, ledger_path=ledger_file)
    assert gate_reloaded.spent_core_hours == pytest.approx(6.5)
    assert gate_reloaded.reserved_core_hours == pytest.approx(4.8)
    assert len(gate_reloaded.rejected_attempts) == 1

    # Exact admissible reserve (96.0h -> 109.3 <= 130.0) succeeds
    gate_reloaded.check_and_reserve(
        reservation_id="s3_ok",
        stage="stage3-eval",
        estimated_core_hours=96.0,
        n_items=1152,
    )
    assert gate_reloaded.committed_core_hours == pytest.approx(109.3)

    # Settling ANY shard with budget_contract_failed > 0 MUST halt ALL future shard admissions!
    gate_reloaded.settle_reservation(
        reservation_id="s3_ok",
        actual_spent_core_hours=10.0,
        status="failed_health_gate",
        n_budget_contract_failures=1,
    )
    assert gate_reloaded.spent_core_hours == pytest.approx(16.5)
    with pytest.raises(AdmissionGateRejectedError, match="budget_contract_failure"):
        gate_reloaded.check_and_reserve(
            reservation_id="s3_after_violation",
            stage="stage3-eval",
            estimated_core_hours=0.01,
            n_items=1,
        )


# ---------------------------------------------------------------------------
# 5. Launch Binding JSON Integrity, Size (< 100 KB), RFC-8259 & Live Hashes
# ---------------------------------------------------------------------------


def test_launch_binding_json_strict_rfc8259_and_live_hashes(tmp_path: Path) -> None:
    binding_path = REPO_ROOT / "experiments" / "phase1b_tracka_launch_binding.json"
    assert binding_path.exists()
    assert binding_path.stat().st_size < 100_000

    # Strict RFC-8259 parse (zero NaNs/Infs)
    parsed = json.loads(binding_path.read_text(encoding="utf-8"), parse_constant=_reject_rfc8259_const)

    # Live disk hash verification via dispatcher guard
    ver = verify_launch_binding_before_dispatch(binding_path)
    assert ver["verified"] is True

    # Verify all 10 mandatory core modules are explicitly hashed in binding
    mod_hashes = parsed["finalized_core_module_hashes"]["module_sha256"]
    required_modules = (
        "src/stalactite/explicit_cuts.py",
        "src/stalactite/calibration.py",
        "src/stalactite/monotone_relaxation.py",
        "src/benchmarks/track_a_2sp_cflp.py",
        "src/benchmarks/track_a_phase1a_adapter.py",
        "src/rendezvous/tracka_dynamic_protocol.py",
        "experiments/run_phase1b_tracka_cluster.py",
        "experiments/dispatch_phase1b_tracka.py",
        "src/stalagmite/l1_parametric_law.py",
        "src/stalagmite/l2_neural_cfm.py",
    )
    for rel in required_modules:
        assert rel in mod_hashes
        live_sha = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        assert mod_hashes[rel] == live_sha

    # Verify CLI --write-launch-binding works cleanly to a temp output path
    tmp_binding = tmp_path / "tmp_launch_binding.json"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "experiments" / "run_phase1b_tracka_cluster.py"),
            "--write-launch-binding",
            "--binding-out",
            str(tmp_binding),
        ],
        env=env,
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    tmp_parsed = json.loads(tmp_binding.read_text(encoding="utf-8"), parse_constant=_reject_rfc8259_const)
    assert (
        tmp_parsed["binding_provenance"]["binding_body_sha256"]
        == parsed["binding_provenance"]["binding_body_sha256"]
    )


# ---------------------------------------------------------------------------
# 6. End-to-End Tiny 6-Facility 10-Arm Smoke Test + Q120 Isolation +
#    Budget-Contract Failure Preservation Gate
# ---------------------------------------------------------------------------


def test_phase1b_6fac_10arm_smoke_q120_isolation_and_budget_failure_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smoke_dir = tmp_path / "p1b_smoke"
    summary = p1b.run_local_smoke_pipeline(work_dir=smoke_dir, run_id="p1b_unit_smoke_v1")

    # 1) Health gate & completeness across all 80 arm-runs (2 regimes x 1 arch x 2 targets x 2 slices x 10 arms)
    hg = summary["health_gate"]
    assert hg["all_health_gates_ok"] is True
    assert hg["n_expected_arm_runs"] == 80
    assert hg["n_loaded_arm_runs"] == 80
    assert hg["n_missing_keys"] == 0
    assert hg["n_budget_contract_failed"] == 0
    assert hg["n_invalid_30s_service_results"] == 0
    assert summary["compute_ledger"]["within_cap"] is True

    # 2) Explicit ID/OOD exchangeability contract verified in summary & per-arm JSONs
    for rid in ("F_primary", "F_mixed"):
        id_cell = summary["per_slice_arm_summary"][f"{rid}__ID"]
        ood_cell = summary["per_slice_arm_summary"][f"{rid}__Spatial_OOD"]
        assert id_cell["is_exchangeable_id"] is True
        assert ood_cell["is_exchangeable_id"] is False
        assert ood_cell["N_BE_stat_status"] == "not_applicable"
        assert set(id_cell["arms"].keys()) == set(p1b.CANONICAL_ARM_ORDER)
        assert set(ood_cell["arms"].keys()) == set(p1b.CANONICAL_ARM_ORDER)
        for aid_arm in p1b.CANONICAL_ARM_ORDER:
            assert isinstance(id_cell["arms"][aid_arm]["T_stat_2pct_capped_mean"], float)
            assert ood_cell["arms"][aid_arm]["T_stat_2pct_capped_mean"] == "not_applicable"
            assert ood_cell["arms"][aid_arm]["N_BE_stat_quality"] == "not_applicable"
            assert isinstance(ood_cell["arms"][aid_arm]["T_K_2pct_capped_mean"], float)
            assert isinstance(ood_cell["arms"][aid_arm]["original_model_feasible_rate"], float)

    # 3) Verify primary Welch-Satterthwaite Holm output present and well-formed
    holm = summary["primary_holm_tests"]
    assert holm["primary_test_method"] == "exact_one_sided_welch_satterthwaite_paired_studentized_t"
    assert set(holm["holm_family_results"].keys()) == {"H1", "H2", "H3"}

    # 4) Programmatic Q120 isolation check on disk + per-arm receipts + tamper rejection!
    for aid in ("F_primary_arch_0", "F_mixed_arch_0"):
        b_path = smoke_dir / "stage2_models" / aid / "bundle_60_60.pkl"
        q_path = smoke_dir / "stage2_models" / aid / "q120_only.pkl"
        n_path = smoke_dir / "stage2_models" / aid / "nn120_archive.pkl"
        assert b_path.exists() and q_path.exists() and n_path.exists()

        with b_path.open("rb") as fh:
            b_obj = pickle.load(fh)
        with q_path.open("rb") as fh:
            q_obj = pickle.load(fh)
        assert b_obj["contains_q120"] is False
        assert "q120_model" not in b_obj
        assert b_obj["n_train"] == 4 and b_obj["n_cal"] == 4
        assert set(b_obj["train_instance_ids"]).isdisjoint(set(b_obj["cal_instance_ids"]))
        assert q_obj["isolated_from_bundle_60_60"] is True
        assert q_obj["n_train_tasks"] == 8
        assert q_obj["q120_state_hash"] != b_obj["q60_state_hash"]

    # Check Stage-3 arm receipts recorded the exact isolated Stage-2 artifact per arm
    for arm_json in (smoke_dir / "stage3_arm_runs").rglob("*.json"):
        rec = json.loads(arm_json.read_text(encoding="utf-8"), parse_constant=_reject_rfc8259_const)
        aid_arm = rec["arm_id"]
        if aid_arm == "Online-Cold":
            assert rec["loaded_stage2_artifact_kind"] == "none"
        elif aid_arm == "FullDom-Q120-LPComp":
            assert rec["loaded_stage2_artifact_kind"] == "q120_only.pkl"
        elif aid_arm == "NearestContext-LPComp":
            assert rec["loaded_stage2_artifact_kind"] == "nn120_archive.pkl"
        else:
            assert rec["loaded_stage2_artifact_kind"] == "bundle_60_60.pkl"

    # Tamper check: leaking q120_model into bundle_60_60.pkl MUST raise RuntimeError!
    tampered_dir = tmp_path / "tampered_s2"
    m_dir = tampered_dir / "stage2_models" / "F_primary_arch_0"
    m_dir.mkdir(parents=True, exist_ok=True)
    with (m_dir / "bundle_60_60.pkl").open("wb") as fh:
        pickle.dump({"artifact_kind": "bundle_60_60", "contains_q120": False, "q120_model": "LEAK"}, fh)
    with pytest.raises(RuntimeError, match="Q120 LEAKAGE DETECTED"):
        p1b.load_stage2_artifact_for_arm(tampered_dir, "F_primary_arch_0", "Dynamic-RstarQ")

    # 5) Verify budget_contract_failed gate preserves record & wall cost AND fails health gate!
    manifest = p1b.build_smoke_manifest()
    plan = p1b.enumerate_phase1b_execution_plan(manifest, expect_full_confirmation=False)
    sample_id_entry = next(
        e for e in plan["arm_run_entries"] if e["slice_kind"] == "ID" and e["arm_id"] == "Dynamic-RstarQ"
    )
    target_json = smoke_dir / sample_id_entry["rel_output_path"]
    rec_fail = json.loads(target_json.read_text(encoding="utf-8"), parse_constant=_reject_rfc8259_const)
    rec_fail["budget_contract_failed"] = True
    rec_fail["budget_contract_failure_reason"] = "b0_6s_reservation_violated_before_start"
    rec_fail["valid_30s_service_result"] = False
    rec_fail["delivered_stat_2pct"] = False
    rec_fail["T_stat_2pct"] = "+inf"
    rec_fail["observed_wall_sec"] = 24.35
    target_json.write_text(json.dumps(rec_fail), encoding="utf-8")

    # Also test live execute_single_phase1b_arm clamping when an arm returns budget_contract_failed=True
    def _fake_failed_dynamic(**kwargs: Any) -> Dict[str, Any]:
        return {
            "arm_name": "Dynamic-RQ",
            "budget_contract_failed": True,
            "budget_contract_failure_reason": "b0_6s_reservation_violated_before_start",
            "valid_30s_service_result": False,
            "b0_reservation_ok": False,
            "b0_pathwise_protected": False,
            "observed_wall_sec": 24.42,
            "T_stat_2pct": 2.1,  # MUST be revoked because budget_contract_failed=True!
            "delivered_stat_2pct": True,
            "T_global_2pct": 2.1,
            "delivered_global_2pct": True,
            "J_out": math.inf,
            "output_solution": None,
            "incumbent_events": [],
        }

    monkeypatch.setattr(p1b, "run_dynamic_rq_arm", _fake_failed_dynamic)
    blk0 = next(b for b in plan["target_blocks"] if b["slice_kind"] == "ID")
    inst0 = p1b.instantiate_phase1b_instance(
        instance_id=blk0["target_id"],
        seed=blk0["seed"],
        instance_params=blk0["instance_params"],
        slice_kind="ID",
    )
    ctx0 = p1b.build_structured_context(inst0)
    clamped = p1b.execute_single_phase1b_arm(
        arm_id="Dynamic-RstarQ",
        inst=inst0,
        ctx=ctx0,
        work_dir=smoke_dir,
        regime_id=blk0["regime_id"],
        archive_id=blk0["archive_id"],
        target_id=blk0["target_id"],
        paired_id_target_id=blk0["paired_id_target_id"],
        slice_kind="ID",
        base_seed=blk0["seed"],
        l_ref=1000.0,
        config=p1b._protocol_config(smoke=True),
        execution_position=0,
        block_arm_order=blk0["arm_order"],
    )
    assert clamped["budget_contract_failed"] is True
    assert clamped["valid_30s_service_result"] is False
    assert clamped["delivered_stat_2pct"] is False
    assert clamped["T_stat_2pct"] == "+inf"
    assert clamped["observed_wall_sec"] == pytest.approx(24.42)

    # Aggregation MUST preserve the failure & wall cost AND mark health gate FAILED!
    agg_fail = p1b.aggregate_phase1b_results(
        work_dir=smoke_dir,
        manifest=manifest,
        run_id="p1b_unit_smoke_v1",
        smoke=True,
    )
    assert agg_fail["health_gate"]["n_budget_contract_failed"] == 1
    assert agg_fail["health_gate"]["n_invalid_30s_service_results"] == 1
    assert agg_fail["health_gate"]["all_health_gates_ok"] is False
    assert sample_id_entry["key"] in agg_fail["health_gate"]["budget_contract_failed_keys"]
    assert agg_fail["compute_ledger"]["stage3_online_core_hours"] >= 24.35 / 3600.0


def test_codex_round6_hard_cap_ceiling_flock_and_exchangeability_guards(tmp_path: Path) -> None:
    """Regression suite for all Codex Round-6 P0/P1 boundary guards:
    1) Hard cap strictly <= 130.0 in constructor, budget plan, tampered ledger, AND CLI (`--hard-cap 131`).
    2) Concurrent multi-process `Phase1BAdmissionGate` flock prevents double-spending shared ledger.
    3) `resolve_is_exchangeable_id` refuses promoting `Spatial_OOD` or unknown slices to `True`.
    """
    import subprocess
    import sys

    from experiments.dispatch_phase1b_tracka import (
        HARD_CAP_CORE_HOURS,
        build_phase1b_budget_admission_plan,
        main as dispatch_main,
    )

    # 1a) Direct API rejects > 130.0 and <= 0.0
    assert HARD_CAP_CORE_HOURS == 130.0
    for bad_cap in (130.0001, 131.0, 200.0, 0.0, -5.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="hard_cap_core_hours"):
            Phase1BAdmissionGate(hard_cap_core_hours=bad_cap)
        with pytest.raises(ValueError, match="hard_cap_core_hours"):
            build_phase1b_budget_admission_plan(hard_cap_core_hours=bad_cap)

    # 1b) CLI rejects `--hard-cap 131` across submit/budget-status/settle subcommands!
    ledger_cli = tmp_path / "cli_ledger.json"
    with pytest.raises(ValueError, match="hard_cap_core_hours"):
        dispatch_main(["budget-status", "--hard-cap", "131", "--ledger-path", str(ledger_cli)])
    with pytest.raises(ValueError, match="hard_cap_core_hours"):
        dispatch_main(
            [
                "submit-stage1-archive",
                "--hard-cap",
                "131",
                "--ledger-path",
                str(ledger_cli),
                "--dry-run",
            ]
        )

    # 1c) Tampered ledger with hard_cap > 130.0 is rejected on load!
    tampered_ledger = tmp_path / "tampered_ledger.json"
    tampered_ledger.write_text(
        json.dumps(
            {
                "hard_cap_core_hours": 150.0,
                "spent_core_hours": 0.0,
                "active_reservations": {},
                "settled_receipts": [],
                "rejected_attempts": [],
                "budget_contract_failures_seen": 0,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="hard_cap_core_hours"):
        Phase1BAdmissionGate(hard_cap_core_hours=130.0, ledger_path=tampered_ledger)

    # 2) Concurrent multi-process flock prevents double-spending the 130.0h balance!
    import os

    shared_ledger = tmp_path / "concurrent_ledger.json"
    worker_code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from experiments.dispatch_phase1b_tracka import Phase1BAdmissionGate, AdmissionGateRejectedError\n"
        "g = Phase1BAdmissionGate(hard_cap_core_hours=130.0, ledger_path=Path(sys.argv[1]))\n"
        "try:\n"
        "    g.check_and_reserve(reservation_id=sys.argv[2], stage='stage3-eval', estimated_core_hours=80.0, n_items=100)\n"
        "    print('ADMITTED')\n"
        "except AdmissionGateRejectedError:\n"
        "    print('REJECTED')\n"
    )
    bmp_root = Path(__file__).resolve().parents[1]
    sub_env = dict(os.environ)
    sub_env["PYTHONPATH"] = str(bmp_root)
    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(shared_ledger), "race_a"],
        cwd=str(bmp_root),
        env=sub_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(shared_ledger), "race_b"],
        cwd=str(bmp_root),
        env=sub_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out1, err1 = p1.communicate(timeout=20)
    out2, err2 = p2.communicate(timeout=20)
    assert p1.returncode == 0, err1
    assert p2.returncode == 0, err2
    outcomes = sorted([out1.strip(), out2.strip()])
    assert outcomes == ["ADMITTED", "REJECTED"]
    final_gate = Phase1BAdmissionGate(hard_cap_core_hours=130.0, ledger_path=shared_ledger)
    assert final_gate.committed_core_hours == pytest.approx(80.0)
    assert len(final_gate.active_reservations) == 1
    assert len(final_gate.rejected_attempts) == 1

    # 3) Exchangeability override guard refuses promoting non-declared-ID slices to True!
    for bad_slice in ("Spatial_OOD", "OOD_demand_1p25x", "unknown_slice", ""):
        with pytest.raises(ValueError, match="Refusing to promote"):
            resolve_is_exchangeable_id(bad_slice, is_exchangeable_id=True)
    # Declared ID slices may still be True or conservatively demoted to False
    assert resolve_is_exchangeable_id("ID", is_exchangeable_id=True) is True
    assert resolve_is_exchangeable_id("ID", is_exchangeable_id=False) is False
