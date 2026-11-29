"""Round-7 Regression & Acceptance Tests Closing GPT-6 Pro Round-6 P1s (`R6-P1-1`, `R6-P1-2`, `R6-P1-3`).

Deterministic, zero-cluster-compute tests covering every exact counterexample and
acceptance requirement from GPT-6 Pro Round-6 Review §§3–4:
1. `R6-P1-1`: Certificate evidence (`U, L, actual_gap, bound_scope, stat_cert_epoch,
   stat_cert_bound_scope, domain_signature_hash, bound_ledger_audit, epoch_summaries,
   output_t_available_rel_sec, incumbent_events`) survives the real `execute_single_phase1b_arm`
   -> `_run_one_stage3_target_block` -> disk JSON round-trip.
2. `R6-P1-2`: Real-format worker failure receipt & run-scoped persistent failure latch reject
   subsequent `cmd_submit_stage` / `_submit_batch_with_admission_gate` BEFORE `scheduler.py` is
   invoked (without manually passing `n_budget_contract_failures=1`); settling with
   `status="failed_health_gate"` without a failure count also halts subsequent admission;
   missing receipts refuse settlement and keep the reservation active.
3. `R6-P1-3`: Worker exceptions after 12.0s simulated elapsed time across Stage 1A, Stage 1B,
   and Stage 3 (incl. mid-block crashes after a prior budget failure) preserve full `>= 12/3600`
   billable core-hours and failure records, settle into `Phase1BAdmissionGate` updating the
   admissible balance, and reconcile cleanly in `aggregate_phase1b_results`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pickle
import sys
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import dispatch_phase1b_tracka as d1b
from experiments import run_phase1b_tracka_cluster as p1b
from experiments.dispatch_phase1b_tracka import (
    AdmissionGateRejectedError,
    Phase1BAdmissionGate,
)
from src.benchmarks.track_a_2sp_cflp import build_structured_context
from src.benchmarks.track_a_phase1a_adapter import exact_vector_hash


def _reject_rfc8259_const(c: str) -> Any:
    raise ValueError(f"Non-RFC-8259 constant: {c!r}")


def _load_strict(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_rfc8259_const)


def _seed_minimal_stage3_prereqs(work_dir: Path, block: Dict[str, Any]) -> None:
    """Create minimal Stage-1 target ref + Stage-2 dummy split pickles for deterministic block tests."""
    tref_path = work_dir / str(block["target_ref_rel_path"])
    p1b.write_json_atomic(
        tref_path,
        {
            "achieved_primal_U": 100.0,
            "achieved_dual_L": 99.5,
            "observed_wall_sec": 0.5,
        },
    )
    arch_id = str(block["archive_id"])
    m_dir = work_dir / "stage2_models" / arch_id
    m_dir.mkdir(parents=True, exist_ok=True)
    with (m_dir / "bundle_60_60.pkl").open("wb") as fh:
        pickle.dump(
            {
                "artifact_kind": "bundle_60_60",
                "contains_q120": False,
                "l1_model": "MOCK_L1",
                "scales": {"s_ind": 1.0, "s_pair": 1.0, "s_total": 1.0},
                "calibration": {
                    "geometries": {
                        "YA": {"split_conformal": {"q_hat": 1.40}},
                        "Y": {"split_conformal": {"q_hat": 1.20}},
                    }
                },
                "q60_model": "MOCK_Q60",
            },
            fh,
        )
    with (m_dir / "q120_only.pkl").open("wb") as fh:
        pickle.dump(
            {
                "artifact_kind": "q120_only",
                "isolated_from_bundle_60_60": True,
                "q120_model": "MOCK_Q120",
            },
            fh,
        )
    with (m_dir / "nn120_archive.pkl").open("wb") as fh:
        pickle.dump(
            {
                "artifact_kind": "nn120_archive",
                "archive_contexts": [],
                "archive_solutions": [],
            },
            fh,
        )


# ---------------------------------------------------------------------------
# 1. R6-P1-1: Real Wrapper -> Real Block Writer -> Disk JSON Certificate Audit
# ---------------------------------------------------------------------------


def test_r6_p1_1_certificate_audit_persisted_through_wrapper_and_block_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GPT-6 Pro Round-6 R6-P1-1 acceptance test: inject epoch=1, R_E1, U=100, L=99.5, t_cert=12
    into the real wrapper + real block writer, read JSON back from disk, verify all evidence persists."""
    manifest = p1b.build_smoke_manifest()
    plan = p1b.enumerate_phase1b_execution_plan(manifest, expect_full_confirmation=False)
    blk = next(b for b in plan["target_blocks"] if b["slice_kind"] == "ID")
    work_dir = tmp_path / "p1b_audit_roundtrip"
    _seed_minimal_stage3_prereqs(work_dir, blk)

    inst = p1b.instantiate_phase1b_instance(
        instance_id=blk["target_id"],
        seed=int(blk["seed"]),
        instance_params=blk["instance_params"],
        slice_kind="ID",
    )
    sol_vec = np.zeros(2 * inst.n_fac, dtype=np.float64)
    sol_vec[: inst.n_fac] = 1.0
    sol_vec[inst.n_fac :] = inst.max_expansion * 0.5
    sol_hash = exact_vector_hash(sol_vec)

    injected_ledger_audit = {
        "current_epoch": 1,
        "invalidated_restricted_epochs": {
            "0": {"invalidated_by_epoch": 1, "reason": "monotone_expansion"}
        },
        "expansion_events": [{"from_epoch": 0, "to_epoch": 1, "new_q_hat": 1.65}],
        "recorded_bounds": [
            {
                "region_epoch": 0,
                "bound_scope": "restricted_epoch",
                "dual_bound": 92.0,
                "domain_signature_hash": "R_E0",
                "source": "milp_ep0",
                "is_active": False,
                "invalidated_by_epoch": 1,
                "invalidation_reason": "monotone_expansion",
            },
            {
                "region_epoch": 1,
                "bound_scope": "restricted_epoch",
                "dual_bound": 99.5,
                "domain_signature_hash": "R_E1",
                "source": "milp_ep1",
                "is_active": True,
                "invalidated_by_epoch": None,
                "invalidation_reason": None,
            },
        ],
        "historical_stat_certificates": [
            {
                "region_epoch": 1,
                "bound_scope": "restricted_epoch",
                "domain_signature_hash": "R_E1",
                "achieved_primal_U": 100.0,
                "achieved_dual_L": 99.5,
                "t_cert_rel_sec": 12.0,
                "r_cut": 0.01,
                "r_target": 0.02,
            }
        ],
        "global_certificates": [],
    }
    injected_epochs = [
        {
            "epoch": 0,
            "region_epoch": 0,
            "domain_signature_hash": "R_E0",
            "q_hat": 1.40,
            "is_full_domain": False,
            "generator_state_hash": "state_ep0",
        },
        {
            "epoch": 1,
            "region_epoch": 1,
            "domain_signature_hash": "R_E1",
            "q_hat": 1.65,
            "is_full_domain": False,
            "generator_state_hash": "state_ep1",
        },
    ]

    def _fake_dynamic(**kwargs: Any) -> Dict[str, Any]:
        return {
            "arm_name": "Dynamic-RQ",
            "observed_wall_sec": 14.5,
            "learning_wall_sec": 12.5,
            "budget_contract_failed": False,
            "valid_30s_service_result": True,
            "b0_reservation_ok": True,
            "b0_pathwise_protected": True,
            "J_out": 100.0,
            "J_b0_actual": 103.0,
            "output_solution": sol_vec.copy(),
            "output_solution_hash": sol_hash,
            "output_source": "epoch1_milp_incumbent",
            "output_t_available_rel_sec": 11.8,
            "T_stat_2pct": 12.0,
            "delivered_stat_2pct": True,
            "stat_cert_epoch": 1,
            "stat_cert_bound_scope": "restricted_epoch",
            "T_global_2pct": math.inf,
            "delivered_global_2pct": False,
            "bound_ledger_audit": injected_ledger_audit,
            "bound_ledger": object(),  # non-JSON Python object MUST NOT break serialization!
            "region_tracker": object(),
            "epoch_summaries": injected_epochs,
            "incumbent_events": [[2.0, 105.0], [11.8, 100.0]],
        }

    def _fake_cold(**kwargs: Any) -> Dict[str, Any]:
        return {
            "arm_name": "Online-Cold",
            "domain_signature_hash": "FULL_DOMAIN_SIG",
            "observed_wall_sec": 9.2,
            "budget_contract_failed": False,
            "valid_30s_service_result": True,
            "J_out": 100.5,
            "output_solution": sol_vec.copy(),
            "output_solution_hash": sol_hash,
            "output_t_available_rel_sec": 8.9,
            "achieved_primal_U": 100.5,
            "achieved_dual_L": 99.6,
            "actual_gap": (100.5 - 99.6) / 100.5,
            "bound_scope": "global",
            "stat_cert_epoch": 0,
            "stat_cert_bound_scope": "global",
            "T_stat_2pct": 9.0,
            "delivered_stat_2pct": True,
            "T_global_2pct": 9.0,
            "delivered_global_2pct": True,
            "incumbent_events": [[3.0, 104.0], [8.9, 100.5]],
        }

    def _fake_cut_only(**kwargs: Any) -> Dict[str, Any]:
        return {
            "arm_name": kwargs.get("arm_id", "Rstar-Cut-Only"),
            "domain_signature_hash": "CUT_YA_SIG",
            "observed_wall_sec": 4.1,
            "budget_contract_failed": False,
            "valid_30s_service_result": True,
            "J_out": 100.2,
            "output_solution": sol_vec.copy(),
            "output_solution_hash": sol_hash,
            "output_t_available_rel_sec": 3.8,
            "achieved_primal_U": 100.2,
            "achieved_dual_L": 99.7,
            "actual_gap": (100.2 - 99.7) / 100.2,
            "bound_scope": "restricted_epoch",
            "stat_cert_epoch": 0,
            "stat_cert_bound_scope": "restricted_epoch",
            "T_stat_2pct": 4.0,
            "delivered_stat_2pct": True,
            "T_global_2pct": math.inf,
            "delivered_global_2pct": False,
            "incumbent_events": [[3.8, 100.2]],
        }

    monkeypatch.setattr(p1b.FrozenScorerSpec, "from_l1_and_geometry", classmethod(lambda cls, **kw: "MOCK_SCORER"))
    monkeypatch.setattr(p1b, "run_dynamic_rq_arm", _fake_dynamic)
    monkeypatch.setattr(p1b, "run_epoch_matched_static_rq_arm", _fake_dynamic)
    monkeypatch.setattr(p1b, "run_monolithic_static_rq_arm", _fake_dynamic)
    monkeypatch.setattr(p1b, "run_cut_gen_portfolio_arm", _fake_dynamic)
    monkeypatch.setattr(p1b, "_run_arm_online_cold", _fake_cold)
    monkeypatch.setattr(p1b, "_run_arm_fulldom_lpcomp", _fake_cold)
    monkeypatch.setattr(p1b, "run_nearest_context_lpcomp_arm", _fake_cold)
    monkeypatch.setattr(p1b, "_run_arm_cut_only", _fake_cut_only)

    # Execute REAL block writer (calls real execute_single_phase1b_arm + write_json_atomic)
    br = p1b._run_one_stage3_target_block(
        block=blk,
        work_dir=work_dir,
        config=p1b._protocol_config(smoke=True),
        run_id="r7_audit_test",
        manifest_content_sha256=plan["manifest_content_sha256"],
    )
    assert br["status"] == "complete"
    assert br["n_arms_completed"] == 10

    # Read Dynamic-RstarQ JSON back from disk and verify ALL certificate evidence persisted!
    dyn_path = work_dir / p1b.arm_run_rel_output_path(
        blk["regime_id"], blk["archive_id"], blk["target_id"], "ID", "Dynamic-RstarQ"
    )
    dyn_disk = _load_strict(dyn_path)
    assert dyn_disk["T_stat_2pct"] == pytest.approx(12.0)
    assert dyn_disk["delivered_stat_2pct"] is True
    ea = dyn_disk["execution_audit"]
    assert ea["achieved_primal_U"] == pytest.approx(100.0)
    assert ea["achieved_dual_L"] == pytest.approx(99.5)
    assert ea["actual_gap"] == pytest.approx(0.005)
    assert ea["domain_signature_hash"] == "R_E1"
    assert ea["bound_scope"] == "restricted_epoch"
    assert ea["stat_cert_epoch"] == 1
    assert ea["stat_cert_bound_scope"] == "restricted_epoch"
    assert ea["stat_cert_t_rel_sec"] == pytest.approx(12.0)
    assert ea["output_t_available_rel_sec"] == pytest.approx(11.8)
    assert ea["incumbent_events"] == [[2.0, 105.0], [11.8, 100.0]]
    assert ea["bound_ledger_audit"]["historical_stat_certificates"][0]["achieved_dual_L"] == pytest.approx(99.5)
    assert ea["bound_ledger_audit"]["historical_stat_certificates"][0]["domain_signature_hash"] == "R_E1"
    assert ea["bound_ledger_audit"]["invalidated_restricted_epochs"]["0"]["invalidated_by_epoch"] == 1
    assert len(ea["epoch_summaries"]) == 2
    assert ea["epoch_summaries"][1]["domain_signature_hash"] == "R_E1"

    # Also verify Cold & Cut-Only retain U, L, actual_gap, bound_scope, domain_signature_hash
    cold_disk = _load_strict(
        work_dir
        / p1b.arm_run_rel_output_path(
            blk["regime_id"], blk["archive_id"], blk["target_id"], "ID", "Online-Cold"
        )
    )
    assert cold_disk["execution_audit"]["achieved_primal_U"] == pytest.approx(100.5)
    assert cold_disk["execution_audit"]["achieved_dual_L"] == pytest.approx(99.6)
    assert cold_disk["execution_audit"]["bound_scope"] == "global"
    assert cold_disk["execution_audit"]["domain_signature_hash"] == "FULL_DOMAIN_SIG"

    cut_disk = _load_strict(
        work_dir
        / p1b.arm_run_rel_output_path(
            blk["regime_id"], blk["archive_id"], blk["target_id"], "ID", "Rstar-Cut-Only"
        )
    )
    assert cut_disk["execution_audit"]["achieved_primal_U"] == pytest.approx(100.2)
    assert cut_disk["execution_audit"]["achieved_dual_L"] == pytest.approx(99.7)
    assert cut_disk["execution_audit"]["bound_scope"] == "restricted_epoch"
    assert cut_disk["execution_audit"]["domain_signature_hash"] == "CUT_YA_SIG"


# ---------------------------------------------------------------------------
# 2. R6-P1-2: Worker Failure Receipt & Latch -> Gate Rejects BEFORE Scheduler
# ---------------------------------------------------------------------------


def test_r6_p1_2_worker_failure_receipt_and_latch_reject_submit_before_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GPT-6 Pro Round-6 R6-P1-2 acceptance test:
    1) Real worker shard produces a failure receipt + persistent latch (`n_budget_contract_failed=1`).
    2) Real `cmd_submit_stage` / `_submit_batch_with_admission_gate` rejects new admission BEFORE
       `scheduler.py` is ever invoked — WITHOUT manually injecting failure count into the gate.
    3) Settling a reservation with `status="failed_health_gate"` without manually passing
       `n_budget_contract_failures=1` STILL halts all subsequent admission.
    4) Missing worker receipts refuse receipt-based settlement and keep the reservation ACTIVE.
    """
    manifest = p1b.build_smoke_manifest()
    plan = p1b.enumerate_phase1b_execution_plan(manifest, expect_full_confirmation=False)
    blk = plan["target_blocks"][0]
    work_dir = tmp_path / "p1b_worker_fail_wd"
    _seed_minimal_stage3_prereqs(work_dir, blk)

    def _fake_ok_arm(**kwargs: Any) -> Dict[str, Any]:
        return {
            "arm_name": "ok",
            "observed_wall_sec": 1.0,
            "budget_contract_failed": False,
            "valid_30s_service_result": True,
            "J_out": 100.0,
            "output_solution": None,
            "incumbent_events": [],
        }

    def _fake_budget_fail_dynamic(**kwargs: Any) -> Dict[str, Any]:
        return {
            "arm_name": "Dynamic-RQ",
            "observed_wall_sec": 24.3,
            "budget_contract_failed": True,
            "budget_contract_failure_reason": "b0_6s_reservation_violated_before_start",
            "valid_30s_service_result": False,
            "b0_reservation_ok": False,
            "b0_pathwise_protected": False,
            "J_out": math.inf,
            "output_solution": None,
            "incumbent_events": [],
        }

    monkeypatch.setattr(p1b.FrozenScorerSpec, "from_l1_and_geometry", classmethod(lambda cls, **kw: "MOCK_SCORER"))
    monkeypatch.setattr(p1b, "run_dynamic_rq_arm", _fake_budget_fail_dynamic)
    monkeypatch.setattr(p1b, "run_epoch_matched_static_rq_arm", _fake_ok_arm)
    monkeypatch.setattr(p1b, "run_monolithic_static_rq_arm", _fake_ok_arm)
    monkeypatch.setattr(p1b, "run_cut_gen_portfolio_arm", _fake_ok_arm)
    monkeypatch.setattr(p1b, "_run_arm_online_cold", _fake_ok_arm)
    monkeypatch.setattr(p1b, "_run_arm_fulldom_lpcomp", _fake_ok_arm)
    monkeypatch.setattr(p1b, "run_nearest_context_lpcomp_arm", _fake_ok_arm)
    monkeypatch.setattr(p1b, "_run_arm_cut_only", _fake_ok_arm)

    # Step 1: Run REAL cmd_stage3_eval_shard -> emits real shard receipt + run-scoped latch
    rc = p1b.cmd_stage3_eval_shard(
        argparse.Namespace(
            run_id="r7_fail_latch_run",
            work_dir=str(work_dir),
            start=0,
            end=1,
            workers=1,
            smoke=True,
            allow_non_cluster_smoke=True,
        )
    )
    assert rc == 1
    shard_rec = _load_strict(work_dir / "shard_receipts" / "stage3_eval_0000_0001.json")
    assert shard_rec["status"] == "failed_health_gate"
    assert shard_rec["n_budget_contract_failed"] == 1
    latch_rec = _load_strict(p1b.failure_latch_path(work_dir))
    assert latch_rec["latch_tripped"] is True
    assert latch_rec["total_budget_contract_failures"] >= 1

    # Step 2: Call REAL dispatcher `cmd_submit_stage` WITHOUT manually telling the gate about any failure!
    # Patch `subprocess.run` to fail hard if `scheduler.py` is ever touched.
    ledger_path = tmp_path / "gate_ledger.json"
    with (
        patch.object(
            d1b,
            "verify_launch_binding_before_dispatch",
            return_value={"verified": True},
        ),
        patch.object(
            d1b.subprocess,
            "run",
            side_effect=AssertionError("scheduler.py MUST NOT be invoked after worker budget failure!"),
        ),
    ):
        with pytest.raises(AdmissionGateRejectedError, match="halted_due_to_prior_budget_contract_failure"):
            d1b.main(
                [
                    "submit-stage3",
                    "--run-id",
                    "r7_fail_latch_run",
                    "--work-dir",
                    str(work_dir),
                    "--ledger-path",
                    str(ledger_path),
                    "--items",
                    "1",
                ]
            )

    # Verify gate ledger persisted the ingested worker failure automatically!
    gate_after = Phase1BAdmissionGate(hard_cap_core_hours=130.0, ledger_path=ledger_path)
    assert gate_after.budget_contract_failures_seen >= 1
    assert gate_after.health_gate_halted is True
    assert len(gate_after.ingested_failure_sources) >= 1
    assert len(gate_after.active_reservations) == 0

    # Step 3: GPT-6 Pro's exact step-4 counterexample: settling with status="failed_health_gate"
    # WITHOUT manually passing n_budget_contract_failures MUST STILL halt next admission!
    ledger_manual = tmp_path / "manual_status_ledger.json"
    g_man = Phase1BAdmissionGate(hard_cap_core_hours=130.0, ledger_path=ledger_manual)
    g_man.check_and_reserve(
        reservation_id="stage3_a",
        stage="stage3-eval",
        estimated_core_hours=1.0,
        n_items=10,
    )
    g_man.settle_reservation(
        reservation_id="stage3_a",
        actual_spent_core_hours=0.5,
        status="failed_health_gate",
    )
    assert g_man.budget_contract_failures_seen >= 1
    assert g_man.health_gate_halted is True
    with pytest.raises(AdmissionGateRejectedError, match="halted_due_to_prior_budget_contract_failure"):
        g_man.check_and_reserve(
            reservation_id="stage3_b",
            stage="stage3-eval",
            estimated_core_hours=0.1,
            n_items=1,
        )

    # Step 4: Missing worker receipts MUST refuse settlement and KEEP reservation active!
    ledger_miss = tmp_path / "missing_receipt_ledger.json"
    empty_wd = tmp_path / "empty_wd"
    empty_wd.mkdir(parents=True, exist_ok=True)
    g_miss = Phase1BAdmissionGate(hard_cap_core_hours=130.0, ledger_path=ledger_miss)
    g_miss.check_and_reserve(
        reservation_id="stage3_unverified",
        stage="stage3-eval",
        estimated_core_hours=10.0,
        n_items=100,
    )
    with pytest.raises(FileNotFoundError, match="reservation kept ACTIVE"):
        g_miss.settle_reservation_from_receipts(
            reservation_id="stage3_unverified",
            work_dir=empty_wd,
        )
    assert "stage3_unverified" in g_miss.active_reservations
    assert g_miss.reserved_core_hours == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# 3. R6-P1-3: 12s Worker Exception Preserves Cost, Settles Ledger & Reconciles
# ---------------------------------------------------------------------------


def test_r6_p1_3_worker_exception_after_12s_preserves_cost_and_reconciles_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GPT-6 Pro Round-6 R6-P1-3 acceptance test:
    1) Single worker consumes 12.0s then throws exception across Stage 3 AND Stage 1A/1B:
       billable core-hours >= 12/3600 (NEVER 0.0), failure record preserved, settled ledger updates,
       and subsequent admission uses the updated remaining balance.
    2) Mid-block Stage-3 exception after arm 0 had `budget_contract_failed=True` preserves BOTH
       `n_budget_contract_failed=1` AND `>= 12.0s` failed worker cost!
    3) `aggregate_phase1b_results` separates `completed_items_subtotal_core_hours` from
       `shard_receipts_billable_core_hours` and reconciles `within_130_core_hour_cap` against
       the authoritative settled ledger.
    """
    # Part 1: Exact 12.0s simulated Stage-3 worker crash (reproducing GPT-6 Pro's counterexample)
    vclock = {"t": 1000.0}
    monkeypatch.setattr(p1b.time, "perf_counter", lambda: vclock["t"])
    monkeypatch.setattr(p1b.time, "monotonic", lambda: vclock["t"])

    def _crash_after_12s(**kwargs: Any) -> Dict[str, Any]:
        vclock["t"] += 12.0
        raise RuntimeError("simulated_worker_crash_after_12s")

    wd_crash = tmp_path / "s3_crash_12s"
    wd_crash.mkdir(parents=True, exist_ok=True)
    with patch.object(p1b, "_run_one_stage3_target_block", side_effect=_crash_after_12s):
        rc3 = p1b.cmd_stage3_eval_shard(
            argparse.Namespace(
                run_id="r7_12s_crash",
                work_dir=str(wd_crash),
                start=0,
                end=1,
                workers=1,
                smoke=True,
                allow_non_cluster_smoke=True,
            )
        )
    assert rc3 == 1
    rec3 = _load_strict(wd_crash / "shard_receipts" / "stage3_eval_0000_0001.json")
    assert rec3["status"] == "failed"
    assert rec3["n_failures"] == 1
    assert rec3["n_budget_contract_failed"] == 0
    assert rec3["failures"][0]["elapsed_wall_sec"] == pytest.approx(12.0)
    assert rec3["failed_worker_wall_sec"] == pytest.approx(12.0)
    assert rec3["sum_arm_observed_wall_sec"] == pytest.approx(12.0)
    assert rec3["sum_arm_core_hours"] == pytest.approx(12.0 / 3600.0, abs=1e-7)
    assert rec3["billable_core_hours"] == pytest.approx(12.0 / 3600.0, abs=1e-7)

    # Settle reservation directly from that 12s failed worker receipt -> subsequent admission uses updated balance!
    ledger_12s = tmp_path / "ledger_12s.json"
    gate = Phase1BAdmissionGate(hard_cap_core_hours=130.0, ledger_path=ledger_12s, work_dir=wd_crash)
    gate.check_and_reserve(
        reservation_id="s3_shard_0",
        stage="stage3-eval",
        estimated_core_hours=1.0,
        n_items=1,
    )
    settled = gate.settle_reservation_from_receipts(
        reservation_id="s3_shard_0",
        work_dir=wd_crash,
    )
    assert settled["status"] == "failed"
    assert settled["actual_spent_core_hours"] == pytest.approx(12.0 / 3600.0, abs=1e-7)
    assert gate.spent_core_hours == pytest.approx(12.0 / 3600.0, abs=1e-7)
    assert gate.remaining_admissible_core_hours == pytest.approx(130.0 - 12.0 / 3600.0, abs=1e-7)

    # Requesting 129.999h exceeds remaining (129.996667h) -> MUST REJECT based on updated 12s cost!
    with pytest.raises(AdmissionGateRejectedError, match="spent_plus_reserved_exceeds_hard_cap"):
        gate.check_and_reserve(
            reservation_id="s3_exceeds_after_12s",
            stage="stage3-eval",
            estimated_core_hours=129.999,
            n_items=100,
        )
    # Requesting 129.99h fits updated balance (129.99 + 0.003333 <= 130.0) -> ADMITTED!
    gate.check_and_reserve(
        reservation_id="s3_fits_after_12s",
        stage="stage3-eval",
        estimated_core_hours=129.99,
        n_items=100,
    )

    # Part 2: Stage-1A & Stage-1B 12.0s worker exceptions ALSO preserve >= 12/3600 core-hours!
    def _s1_crash_12s(**kwargs: Any) -> Dict[str, Any]:
        vclock["t"] += 12.0
        raise RuntimeError("stage1_crash_12s")

    wd_s1 = tmp_path / "s1_crash_12s"
    with patch.object(p1b, "_run_stage1_item", side_effect=_s1_crash_12s):
        rc1a = p1b.cmd_stage1_archive_shard(
            argparse.Namespace(
                run_id="r7_s1a_crash",
                work_dir=str(wd_s1),
                start=0,
                end=1,
                workers=1,
                time_limit=5.0,
                smoke=True,
                allow_non_cluster_smoke=True,
            )
        )
        rc1b = p1b.cmd_stage1_target_ref_shard(
            argparse.Namespace(
                run_id="r7_s1b_crash",
                work_dir=str(wd_s1),
                start=0,
                end=1,
                workers=1,
                time_limit=5.0,
                smoke=True,
                allow_non_cluster_smoke=True,
            )
        )
    assert rc1a == 1 and rc1b == 1
    r1a = _load_strict(wd_s1 / "shard_receipts" / "stage1_archive_0000_0001.json")
    r1b = _load_strict(wd_s1 / "shard_receipts" / "stage1_target_ref_0000_0001.json")
    assert r1a["failed_item_wall_sec"] == pytest.approx(12.0)
    assert r1a["billable_core_hours"] == pytest.approx(12.0 / 3600.0, abs=1e-7)
    assert r1b["failed_item_wall_sec"] == pytest.approx(12.0)
    assert r1b["billable_core_hours"] == pytest.approx(12.0 / 3600.0, abs=1e-7)

    # Part 3: Mid-block Stage-3 crash AFTER arm #0 had budget_contract_failed=True preserves BOTH!
    manifest = p1b.build_smoke_manifest()
    plan = p1b.enumerate_phase1b_execution_plan(manifest, expect_full_confirmation=False)
    blk0 = plan["target_blocks"][0]
    wd_mid = tmp_path / "s3_mid_block_crash"
    _seed_minimal_stage3_prereqs(wd_mid, blk0)
    call_n = {"k": 0}

    def _arm_0_bf_then_arm_1_crash(**kwargs: Any) -> Dict[str, Any]:
        call_n["k"] += 1
        if call_n["k"] == 1:
            vclock["t"] += 2.0
            return {
                "arm_run_key": p1b.arm_run_key(
                    kwargs["regime_id"],
                    kwargs["archive_id"],
                    kwargs["target_id"],
                    kwargs["slice_kind"],
                    kwargs["arm_id"],
                ),
                "budget_contract_failed": True,
                "valid_30s_service_result": False,
                "observed_wall_sec": 2.0,
            }
        vclock["t"] += 10.0
        raise RuntimeError("mid_block_arm2_boom")

    with patch.object(p1b, "execute_single_phase1b_arm", side_effect=_arm_0_bf_then_arm_1_crash):
        rc_mid = p1b.cmd_stage3_eval_shard(
            argparse.Namespace(
                run_id="r7_mid_crash",
                work_dir=str(wd_mid),
                start=0,
                end=1,
                workers=1,
                smoke=True,
                allow_non_cluster_smoke=True,
            )
        )
    assert rc_mid == 1
    rmid = _load_strict(wd_mid / "shard_receipts" / "stage3_eval_0000_0001.json")
    assert rmid["status"] == "failed_health_gate"
    assert rmid["n_failures"] == 1
    assert rmid["n_budget_contract_failed"] == 1
    assert rmid["failed_worker_wall_sec"] == pytest.approx(12.0)
    assert rmid["billable_core_hours"] == pytest.approx(12.0 / 3600.0, abs=1e-7)
    assert p1b.failure_latch_path(wd_mid).exists()

    # Part 4: `aggregate_phase1b_results` reconciles complete shard receipts + admission ledger!
    monkeypatch.undo()
    wd_agg = tmp_path / "agg_reconcile"
    p1b.run_local_smoke_pipeline(work_dir=wd_agg, run_id="r7_agg_smoke")
    # Inject a prior failed shard receipt that burned 12.0s (12/3600 core-hours)
    p1b.write_json_atomic(
        wd_agg / "shard_receipts" / "stage3_eval_failed_retry_0000_0001.json",
        {
            "stage": "stage3-eval-shard",
            "status": "failed",
            "n_failures": 1,
            "n_budget_contract_failed": 0,
            "failed_worker_wall_sec": 12.0,
            "shard_wall_sec": 12.0,
            "billable_core_hours": 12.0 / 3600.0,
        },
    )
    # Reconciled ledger covering > shard billable cost (0.5h <= 130.0h) -> PASS & authoritative >= 0.5h
    ok_ledger = tmp_path / "agg_ok_ledger.json"
    g_ok = Phase1BAdmissionGate(hard_cap_core_hours=130.0, ledger_path=ok_ledger)
    g_ok.check_and_reserve(reservation_id="all", stage="stage3-eval", estimated_core_hours=1.0, n_items=10)
    g_ok.settle_reservation(reservation_id="all", actual_spent_core_hours=0.5, status="complete")
    agg_ok = p1b.aggregate_phase1b_results(
        work_dir=wd_agg,
        manifest=p1b.build_smoke_manifest(),
        run_id="r7_agg_smoke",
        smoke=True,
        admission_ledger_path=ok_ledger,
    )
    cl = agg_ok["compute_ledger"]
    assert cl["shard_receipts_failed_worker_core_hours"] == pytest.approx(12.0 / 3600.0, abs=1e-7)
    assert cl["shard_receipts_billable_core_hours"] == pytest.approx(12.0 / 3600.0, abs=1e-7)
    assert cl["admission_ledger_committed_core_hours"] == pytest.approx(0.5)
    assert cl["authoritative_total_core_hours"] == pytest.approx(0.5)
    assert cl["completed_items_subtotal_core_hours"] < cl["authoritative_total_core_hours"]
    assert cl["admission_ledger_reconciled_ok"] is True
    assert agg_ok["health_gate"]["within_130_core_hour_cap"] is True
    assert agg_ok["health_gate"]["all_health_gates_ok"] is True

    # Under-reported ledger (spent 0.0 < shard billable 12/3600) MUST fail reconciliation!
    bad_ledger = tmp_path / "agg_bad_ledger.json"
    g_bad = Phase1BAdmissionGate(hard_cap_core_hours=130.0, ledger_path=bad_ledger)
    g_bad._save_ledger()
    agg_bad = p1b.aggregate_phase1b_results(
        work_dir=wd_agg,
        manifest=p1b.build_smoke_manifest(),
        run_id="r7_agg_smoke",
        smoke=True,
        admission_ledger_path=bad_ledger,
    )
    assert agg_bad["compute_ledger"]["admission_ledger_reconciled_ok"] is False
    assert agg_bad["health_gate"]["all_health_gates_ok"] is False


# ---------------------------------------------------------------------------
# 4. Codex Round-7 Adversarial Catches (All 5 Hardening Guards)
# ---------------------------------------------------------------------------


def test_codex_round7_five_hardening_guards(tmp_path: Path) -> None:
    """Covers ALL 5 adversarial catches from Tier-1 Codex Round-7 audit:
    1) `epoch_summaries` preserves real `milp_primal_U/L/gap/bound_scope` & separates global-only vs stat certs.
    2) Canonical `stage3_blocks/` block receipt halts admission even without latch/shard receipt.
    3) `_sync_remote_receipts_for_gate` fails closed on rsync rc=23/24 when remote dir EXISTS.
    4) Receipt settlement enforces stage match, full item coverage, anti-reuse, and rejects CLI zero-cost manual settle.
    5) `aggregate_phase1b_results` rejects unsettled active reservations AND missing ledger/shard coverage on `smoke=False`.
    """
    import types

    # 1) Real `tracka_dynamic_protocol` epoch_summaries fields + zero global->stat conflation
    manifest = p1b.build_smoke_manifest()
    plan = p1b.enumerate_phase1b_execution_plan(manifest, expect_full_confirmation=False)
    blk = next(b for b in plan["target_blocks"] if b["slice_kind"] == "ID")
    inst = p1b.instantiate_phase1b_instance(
        instance_id=blk["target_id"],
        seed=int(blk["seed"]),
        instance_params=blk["instance_params"],
        slice_kind="ID",
    )
    ctx = build_structured_context(inst)
    raw_global_only = {
        "delivered_stat_2pct": False,
        "T_stat_2pct": math.inf,
        "delivered_global_2pct": True,
        "T_global_2pct": 27.5,
        "J_out": 100.0,
        "bound_ledger_audit": {
            "current_epoch": 1,
            "historical_stat_certificates": [],
            "global_certificates": [
                {
                    "region_epoch": 3,
                    "bound_scope": "global",
                    "domain_signature_hash": "FULL_B0",
                    "achieved_primal_U": 100.0,
                    "achieved_dual_L": 99.0,
                    "t_cert_rel_sec": 27.5,
                    "r_target": 0.02,
                }
            ],
            "recorded_bounds": [],
        },
        "epoch_summaries": [
            {
                "epoch": 0,
                "region_epoch": 0,
                "domain_signature": "DOM_EP0",
                "q_hat": 1.35,
                "is_full_domain": False,
                "milp_status": "time_limit",
                "milp_bound_scope": "restricted_epoch",
                "milp_primal_U": 104.0,
                "milp_dual_L": 96.0,
                "milp_actual_gap": 8.0 / 104.0,
                "epoch_wall_sec": 3.9,
            }
        ],
    }
    ea = p1b._build_compact_execution_audit(
        raw_global_only, canon_arm="Dynamic-RstarQ", ctx=ctx, budget_failed=False
    )
    # Epoch summary preserved ALL real `milp_*` fields!
    ep0 = ea["epoch_summaries"][0]
    assert ep0["milp_primal_U"] == pytest.approx(104.0)
    assert ep0["milp_dual_L"] == pytest.approx(96.0)
    assert ep0["milp_actual_gap"] == pytest.approx(8.0 / 104.0)
    assert ep0["milp_bound_scope"] == "restricted_epoch"
    assert ep0["domain_signature_hash"] == "DOM_EP0"
    # Global-only certificate MUST NOT bleed into statistical cert provenance!
    assert ea["stat_cert_epoch"] is None
    assert ea["stat_cert_bound_scope"] is None
    assert ea["stat_cert_t_rel_sec"] == "+inf"
    assert ea["global_cert_epoch"] == 3
    assert ea["global_cert_bound_scope"] == "global"
    assert ea["global_cert_t_rel_sec"] == pytest.approx(27.5)

    # 2) Canonical `stage3_blocks/` failure receipt (with NO latch and NO shard receipt) halts gate!
    wd_blk = tmp_path / "canonical_blocks_wd"
    blk_path = wd_blk / p1b.target_block_rel_receipt_path(
        "F_primary", "F_primary_arch_0", "p1b_prim_id_000", "ID"
    )
    p1b.write_json_atomic(
        blk_path,
        {
            "status": "failed_health_gate",
            "n_budget_contract_failed": 1,
            "block_index": 0,
        },
    )
    g_blk = Phase1BAdmissionGate(
        hard_cap_core_hours=130.0,
        ledger_path=tmp_path / "blk_ledger.json",
        work_dir=wd_blk,
    )
    with pytest.raises(AdmissionGateRejectedError, match="halted_due_to_prior_budget_contract_failure"):
        g_blk.check_and_reserve(
            reservation_id="after_block_fail",
            stage="stage3-eval",
            estimated_core_hours=1.0,
            n_items=1,
        )

    # 3) `_sync_remote_receipts_for_gate` fails closed on rsync exit 23 when remote dir EXISTS!
    calls: List[List[str]] = []

    def _fake_subproc_rc23(cmd: List[str], **kwargs: Any) -> Any:
        calls.append(list(cmd))
        if cmd[0] == "ssh":
            return types.SimpleNamespace(returncode=0, stdout="EXISTS\n", stderr="")
        return types.SimpleNamespace(returncode=23, stdout="", stderr="partial transfer error")

    with patch.object(d1b.subprocess, "run", side_effect=_fake_subproc_rc23):
        with pytest.raises(RuntimeError, match="Fail-closed: rsync"):
            d1b._sync_remote_receipts_for_gate("/remote/run", tmp_path / "mirror_rc23")

    # Cleanly skips ONLY when SSH probe confirms MISSING!
    def _fake_subproc_missing(cmd: List[str], **kwargs: Any) -> Any:
        if cmd[0] == "ssh":
            return types.SimpleNamespace(returncode=0, stdout="MISSING\n", stderr="")
        raise AssertionError("rsync should not run when remote dir is verified MISSING!")

    with patch.object(d1b.subprocess, "run", side_effect=_fake_subproc_missing):
        m_out = d1b._sync_remote_receipts_for_gate("/remote/run", tmp_path / "mirror_miss")
        assert m_out.exists()

    # 4) Receipt completeness, stage match, anti-reuse, and CLI zero-cost manual rejection!
    wd_settle = tmp_path / "settle_checks"
    r_part1 = wd_settle / "shard_receipts" / "stage3_eval_0000_0005.json"
    r_part2 = wd_settle / "shard_receipts" / "stage3_eval_0005_0010.json"
    r_wrong_stage = wd_settle / "shard_receipts" / "stage1_archive_0000_0010.json"
    p1b.write_json_atomic(
        r_part1,
        {
            "stage": "stage3-eval-shard",
            "status": "complete",
            "start": 0,
            "end": 5,
            "n_blocks": 5,
            "n_failures": 0,
            "n_budget_contract_failed": 0,
            "billable_core_hours": 0.25,
        },
    )
    p1b.write_json_atomic(
        r_part2,
        {
            "stage": "stage3-eval-shard",
            "status": "complete",
            "start": 5,
            "end": 10,
            "n_blocks": 5,
            "n_failures": 0,
            "n_budget_contract_failed": 0,
            "billable_core_hours": 0.25,
        },
    )
    p1b.write_json_atomic(
        r_wrong_stage,
        {
            "stage": "stage1-archive-shard",
            "status": "complete",
            "start": 0,
            "end": 10,
            "n_items": 10,
            "n_failures": 0,
            "n_budget_contract_failed": 0,
            "billable_core_hours": 0.10,
        },
    )
    g_own = Phase1BAdmissionGate(hard_cap_core_hours=130.0, ledger_path=tmp_path / "own_ledger.json")
    g_own.check_and_reserve(reservation_id="res_10", stage="stage3-eval", estimated_core_hours=1.0, n_items=10)
    # 4a) Wrong-stage receipt rejected & reservation stays active
    with pytest.raises(ValueError, match="expected 'stage3-eval-shard'"):
        g_own.settle_reservation_from_receipts(reservation_id="res_10", receipt_paths=[r_wrong_stage])
    assert "res_10" in g_own.active_reservations
    # 4b) Partial coverage (5 of 10 items) rejected & reservation stays active!
    with pytest.raises(ValueError, match="cover only 5 of 10 reserved items"):
        g_own.settle_reservation_from_receipts(reservation_id="res_10", receipt_paths=[r_part1])
    assert "res_10" in g_own.active_reservations
    # 4b-ii) Rangeless receipt (missing start/end) MUST be rejected!
    r_rangeless = wd_settle / "shard_receipts" / "stage3_eval_rangeless.json"
    p1b.write_json_atomic(
        r_rangeless,
        {
            "stage": "stage3-eval-shard",
            "status": "complete",
            "n_blocks": 10,
            "n_failures": 0,
            "n_budget_contract_failed": 0,
            "billable_core_hours": 0.5,
        },
    )
    with pytest.raises(ValueError, match="missing mandatory integer 'start'/'end'"):
        g_own.settle_reservation_from_receipts(reservation_id="res_10", receipt_paths=[r_rangeless])
    assert "res_10" in g_own.active_reservations
    # 4c) Complete disjoint coverage (0..5 + 5..10 = 10 items) settles cleanly!
    s_ok = g_own.settle_reservation_from_receipts(
        reservation_id="res_10", receipt_paths=[r_part1, r_part2]
    )
    assert s_ok["actual_spent_core_hours"] == pytest.approx(0.50)
    assert s_ok["n_items_covered_by_receipts"] == 10
    # 4d) Reusing already-consumed receipts on a second reservation MUST raise ValueError!
    g_own.check_and_reserve(reservation_id="res_dup", stage="stage3-eval", estimated_core_hours=1.0, n_items=10)
    with pytest.raises(ValueError, match="already consumed by 'res_10'"):
        g_own.settle_reservation_from_receipts(
            reservation_id="res_dup", receipt_paths=[r_part1, r_part2]
        )
    # 4e) CLI manual zero-cost settlement without receipts MUST raise ValueError!
    with pytest.raises(ValueError, match="receipt-driven settlement"):
        d1b.main(
            [
                "settle-stage",
                "--ledger-path",
                str(tmp_path / "own_ledger.json"),
                "--reservation-id",
                "res_dup",
                "--actual-core-hours",
                "0.0",
            ]
        )

    # 5) Unsettled active reservation in ledger MUST fail aggregation reconciliation!
    wd_unsettled = tmp_path / "agg_unsettled"
    p1b.run_local_smoke_pipeline(work_dir=wd_unsettled, run_id="r7_unsettled_smoke")
    unsettled_ledger = tmp_path / "unsettled_ledger.json"
    g_un = Phase1BAdmissionGate(hard_cap_core_hours=130.0, ledger_path=unsettled_ledger)
    g_un.check_and_reserve(reservation_id="still_open", stage="stage3-eval", estimated_core_hours=1.0, n_items=10)
    agg_un = p1b.aggregate_phase1b_results(
        work_dir=wd_unsettled,
        manifest=p1b.build_smoke_manifest(),
        run_id="r7_unsettled_smoke",
        smoke=True,
        admission_ledger_path=unsettled_ledger,
    )
    assert agg_un["compute_ledger"]["admission_ledger_active_reservations_count"] == 1
    assert agg_un["compute_ledger"]["admission_ledger_reconciled_ok"] is False
    assert agg_un["health_gate"]["all_health_gates_ok"] is False

    # 5b) Out-of-range shard receipt indices MUST NOT falsely satisfy stage coverage!
    p1b.write_json_atomic(
        wd_unsettled / "shard_receipts" / "stage3_eval_out_of_range.json",
        {
            "stage": "stage3-eval-shard",
            "status": "complete",
            "start": 9000,
            "end": 9500,
            "n_blocks": 500,
            "n_failures": 0,
            "n_budget_contract_failed": 0,
            "billable_core_hours": 0.01,
        },
    )
    agg_oor = p1b.aggregate_phase1b_results(
        work_dir=wd_unsettled,
        manifest=p1b.build_smoke_manifest(),
        run_id="r7_unsettled_smoke",
        smoke=True,
    )
    assert agg_oor["health_gate"]["shard_stage_coverage_ok"]["stage3-eval-shard"] is False
    assert agg_oor["health_gate"]["shard_receipts_complete_all_stages"] is False

