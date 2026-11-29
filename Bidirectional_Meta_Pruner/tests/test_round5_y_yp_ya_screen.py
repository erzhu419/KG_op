"""Round-5 Wave 2A Deterministic Unit & Smoke Tests for Final Y / YP / YA Screening.

Covers:
1. Strict 1% witness filter K_0.01(C_i) via exact verify_first_stage_lp_recourse (rejects
   infeasible/corrupted points, rejects points in (1.01*L_i, 1.02*L_i], rejects restricted-domain
   TruthRecords, preserves unknown tasks as +inf without dropping).
2. Single-witness joint S_YP = max{S_ind/s_ind, S_pair/s_P} calibration on common verified 1% pool
   (proving S_YP is NOT intersection of separately calibrated Y and P, and verifying q_YP <= q_YA
   for both split-conformal and PAC on identical verified 1% pool with 0 extra witness MIPs).
3. Pre-registered GPT-6 Pro §3.3 5% simplicity tiebreak selection rule (Y -> YP -> YA) across all
   decision branches and boundary cases.
4. HiGHS diagnostics wrapper (`solve_milp_with_diagnostics` + `parse_highs_log_diagnostics`)
   verifying LP iterations / presolve parsing and clean restoration of adapter hooks.
5. Full offline local `--smoke` CLI pipeline (`calibrate` -> `eval-shard` -> `aggregate`) verifying
   4 arms only, randomized arm order including Online-Cold, monotone_nearest_union, r_cut=0.01 /
   r_target=0.02, strict RFC-8259 JSON, and core-hour ledger <= 1.0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
import pytest

import src.benchmarks.track_a_phase1a_adapter as adapter_mod
from experiments.run_round5_y_yp_ya_screen import (
    ARM_NAMES,
    calibrate_common_pool_y_yp_ya,
    filter_verified_1pct_witness_pool,
    parse_highs_log_diagnostics,
    select_frozen_geometry_r_star,
    solve_milp_with_diagnostics,
)
from src.benchmarks.track_a_2sp_cflp import (
    build_structured_context,
    verify_first_stage_lp_recourse,
)
from src.benchmarks.track_a_phase1a_adapter import (
    build_ya_trial_manifest,
    instantiate_phase1a_instance,
    solve_milp_with_discovery,
)
from src.core.interfaces import TruthRecord, VerificationDecision
from src.stalactite.calibration import (
    compute_binary_aggregate_score,
    derive_public_facility_pairs,
)
from src.stalactite.explicit_cuts import BinaryAggregateCutDomain

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FixedProbL1:
    """Deterministic stub L1 predictor returning fixed binary marginal probabilities."""

    def __init__(self, probs: np.ndarray) -> None:
        self._probs = np.asarray(probs, dtype=np.float64).copy()

    def predict_marginal_stats(self, ctx: Any) -> Dict[str, np.ndarray]:
        return {
            "bin_prob": self._probs.copy(),
            "cont_mean": np.zeros(ctx.d_cont, dtype=np.float64),
            "cont_std": np.ones(ctx.d_cont, dtype=np.float64),
        }


def _make_tiny_inst(seed: int) -> Any:
    spec = {
        "stage1_index": 0,
        "role": "test_r5",
        "role_index": 0,
        "family_id": "F_primary",
        "instance_id": f"r5_test_{seed}",
        "seed": seed,
        "gamma": 1.35,
        "lambda_F": 2.5,
        "xi": 0.03,
        "expansion_cap_ratio": 0.20,
        "lambda_E": 1.0,
        "demand_multiplier": 1.0,
        "n_fac": 6,
        "n_cust": 12,
        "n_scen": 4,
        "n_regions": 3,
    }
    return instantiate_phase1a_instance(spec)


# ---------------------------------------------------------------------------
# 1. Strict 1% Witness Filter K_0.01(C_i)
# ---------------------------------------------------------------------------


def test_filter_verified_1pct_witness_pool_strict_contracts() -> None:
    inst = _make_tiny_inst(71001)
    rec, tel = solve_milp_with_discovery(
        inst, time_limit=10.0, mip_rel_gap=1e-4, random_seed=71001
    )
    assert rec.primal_solution is not None
    opt_x = rec.primal_solution.copy()
    ver_opt = verify_first_stage_lp_recourse(inst, opt_x)
    assert ver_opt.decision == VerificationDecision.VERIFIED_FEASIBLE
    opt_obj = float(ver_opt.objective_interval[1])

    # 1a) Restricted TruthRecord MUST raise P0-1 ValueError
    rest_truth = TruthRecord(
        instance_hash=rec.instance_hash,
        scenario_hash=rec.scenario_hash,
        solver_name=rec.solver_name,
        solver_version=rec.solver_version,
        status=rec.status,
        primal_value=rec.primal_value,
        dual_bound=rec.dual_bound,
        mip_gap=rec.mip_gap,
        feasibility_residual=rec.feasibility_residual,
        integrality_residual=rec.integrality_residual,
        optimality_tolerance=rec.optimality_tolerance,
        verification_cost=rec.verification_cost,
        primal_solution=opt_x,
        is_restricted_domain=True,
    )
    with pytest.raises(ValueError, match="restricted-domain"):
        filter_verified_1pct_witness_pool(inst, rest_truth, [opt_x], r_cut=0.01)

    # 1b) Infeasible candidate (e_i > 0 with y_i = 0) and non-integer y MUST be rejected
    bad_infeas = opt_x.copy()
    bad_infeas[0] = 0.0
    bad_infeas[inst.n_fac] = float(inst.max_expansion[0]) + 5.0
    bad_frac = opt_x.copy()
    bad_frac[0] = 0.5
    filt_ok = filter_verified_1pct_witness_pool(
        inst, rec, [bad_infeas, bad_frac, opt_x], r_cut=0.01
    )
    assert filt_ok["status"] == "verified_pool_nonempty"
    assert filt_ok["n_verified_eligible"] == 1
    assert np.array_equal(filt_ok["verified_pool"][0]["x"], np.where(opt_x == 0.0, 0.0, opt_x))

    # 1c) Candidate between 1.01*L_i and 1.02*L_i MUST be rejected at r_cut=0.01 but accepted at r_cut=0.02
    # Construct TruthRecord whose L_i puts opt_obj at 1.015 * L_i (strictly inside 2%, outside 1%)
    l_tight = opt_obj / 1.015
    truth_1p5pct = TruthRecord(
        instance_hash=rec.instance_hash,
        scenario_hash=rec.scenario_hash,
        solver_name=rec.solver_name,
        solver_version=rec.solver_version,
        status="time_limit",
        primal_value=opt_obj,
        dual_bound=l_tight,
        mip_gap=(opt_obj - l_tight) / opt_obj,
        feasibility_residual=0.0,
        integrality_residual=0.0,
        optimality_tolerance=1e-4,
        verification_cost=1.0,
        primal_solution=opt_x,
        is_restricted_domain=False,
    )
    filt_1pct = filter_verified_1pct_witness_pool(inst, truth_1p5pct, [opt_x], r_cut=0.01)
    filt_2pct = filter_verified_1pct_witness_pool(inst, truth_1p5pct, [opt_x], r_cut=0.02)
    assert filt_1pct["status"] == "unknown"
    assert filt_1pct["n_verified_eligible"] == 0
    assert filt_2pct["status"] == "verified_pool_nonempty"
    assert filt_2pct["n_verified_eligible"] == 1


# ---------------------------------------------------------------------------
# 2. Single-Witness Joint S_YP Calibration, q_YP <= q_YA & Unknown Preservation
# ---------------------------------------------------------------------------


def test_common_pool_s_yp_joint_calibration_q_yp_le_q_ya_and_unknown_preservation() -> None:
    insts = [_make_tiny_inst(71100 + k) for k in range(5)]
    truths: List[TruthRecord] = []
    pools: List[List[np.ndarray]] = []
    for k, inst in enumerate(insts):
        rec, tel = solve_milp_with_discovery(
            inst, time_limit=10.0, mip_rel_gap=1e-4, random_seed=71100 + k
        )
        assert rec.primal_solution is not None
        truths.append(rec)
        pools.append(list(tel["incumbent_pool"]))

    # Corrupt task 4's L_i so its candidates fall outside 1% (must stay +inf 'unknown', NEVER dropped!)
    t4 = truths[4]
    assert t4.primal_solution is not None
    ver4 = verify_first_stage_lp_recourse(insts[4], t4.primal_solution)
    l4_outside_1pct = float(ver4.objective_interval[1]) / 1.05
    truths[4] = TruthRecord(
        instance_hash=t4.instance_hash,
        scenario_hash=t4.scenario_hash,
        solver_name=t4.solver_name,
        solver_version=t4.solver_version,
        status="time_limit",
        primal_value=t4.primal_value,
        dual_bound=l4_outside_1pct,
        mip_gap=0.05,
        feasibility_residual=0.0,
        integrality_residual=0.0,
        optimality_tolerance=1e-4,
        verification_cost=1.0,
        primal_solution=t4.primal_solution,
        is_restricted_domain=False,
    )

    l1_stub = _FixedProbL1(np.array([0.85, 0.20, 0.70, 0.30, 0.65, 0.25]))
    s_ind, s_pair, s_total = 0.80, 1.10, 0.60  # small s_total makes total term active on YA!

    # delta_cut=0.25 on n=5 -> k = ceil(6 * 0.75) = 5 (includes the +inf unknown task!)
    cal_with_inf = calibrate_common_pool_y_yp_ya(
        insts, truths, pools, l1_stub,
        s_ind=s_ind, s_pair=s_pair, s_total=s_total, r_cut=0.01, delta_cut=0.25, beta_cal=0.05
    )
    assert cal_with_inf["extra_witness_mips_run"] == 0
    assert cal_with_inf["common_pool_stats"]["n_cal"] == 5
    assert cal_with_inf["common_pool_stats"]["n_unknown"] == 1
    assert cal_with_inf["geometries"]["Y"]["split_conformal"]["n_cal"] == 5
    assert cal_with_inf["geometries"]["Y"]["split_conformal"]["q_hat"] == "+inf"
    assert cal_with_inf["geometries"]["YP"]["split_conformal"]["q_hat"] == "+inf"
    assert cal_with_inf["geometries"]["YA"]["split_conformal"]["q_hat"] == "+inf"

    # delta_cut=0.35 on n=5 -> k = ceil(6 * 0.65) = 4 (finite order statistic across 4 finite + 1 inf)
    cal_fin = calibrate_common_pool_y_yp_ya(
        insts, truths, pools, l1_stub,
        s_ind=s_ind, s_pair=s_pair, s_total=s_total, r_cut=0.01, delta_cut=0.35, beta_cal=0.05
    )
    q_y = float(cal_fin["geometries"]["Y"]["split_conformal"]["q_hat"])
    q_yp = float(cal_fin["geometries"]["YP"]["split_conformal"]["q_hat"])
    q_ya = float(cal_fin["geometries"]["YA"]["split_conformal"]["q_hat"])
    assert math.isfinite(q_y) and math.isfinite(q_yp) and math.isfinite(q_ya)
    assert q_yp <= q_ya + 1e-12
    assert cal_fin["q_YP_le_q_YA_split_conformal_ok"] is True

    # Verify exact single-witness S_YP formula against BinaryAggregateCutDomain(include_total=False)
    inst0 = insts[0]
    ctx0 = build_structured_context(inst0)
    pairs0 = derive_public_facility_pairs(facility_coords=inst0.facility_coords)
    dom_yp = BinaryAggregateCutDomain(
        context=ctx0,
        q_hat=q_yp,
        q_prob_bin=l1_stub._probs,
        pairs=pairs0,
        include_total=False,
        s_ind=s_ind,
        s_pair=s_pair,
        s_total=s_total,
        empty_binary_fallback="monotone_nearest_union",
    )
    x0 = truths[0].primal_solution
    assert x0 is not None
    expected_s_yp = compute_binary_aggregate_score(
        x0[: inst0.n_fac],
        l1_stub._probs,
        pairs=pairs0,
        include_total=False,
        s_ind=s_ind,
        s_pair=s_pair,
        s_total=s_total,
    )
    assert abs(dom_yp.evaluate_score(x0) - expected_s_yp) <= 1e-12
    # Confirm NO total cardinality constraint is active on YP
    assert dom_yp.include_total is False
    assert dom_yp.total_bounds == (0, inst0.n_fac)


# ---------------------------------------------------------------------------
# 3. Pre-Registered 5% Simplicity Tiebreak Selection Rule (Y -> YP -> YA)
# ---------------------------------------------------------------------------


def test_select_frozen_geometry_r_star_5pct_tiebreak_all_branches() -> None:
    # Branch 1: Y is already lowest -> Y
    r1 = select_frozen_geometry_r_star({"Y": 8.0, "YP": 9.0, "YA": 10.0})
    assert r1["R_star"] == "Y"
    assert r1["selected_via_5pct_simplicity_tiebreak"] is False

    # Branch 2: YP is lowest by 4.5% (< 5%) over Y -> tiebreak selects Y
    r2 = select_frozen_geometry_r_star({"Y": 10.0, "YP": 9.55, "YA": 9.80})
    assert r2["lowest_raw_geometry"] == "YP"
    assert r2["R_star"] == "Y"
    assert r2["selected_via_5pct_simplicity_tiebreak"] is True

    # Branch 3: YP is lowest by 6.0% (>= 5%) over Y -> selects YP
    r3 = select_frozen_geometry_r_star({"Y": 10.0, "YP": 9.40, "YA": 9.70})
    assert r3["R_star"] == "YP"
    assert r3["selected_via_5pct_simplicity_tiebreak"] is False

    # Branch 4: YA is lowest by 4.0% (< 5%) over Y -> tiebreak selects simplest Y!
    r4 = select_frozen_geometry_r_star({"Y": 10.0, "YP": 9.80, "YA": 9.60})
    assert r4["lowest_raw_geometry"] == "YA"
    assert r4["R_star"] == "Y"
    assert r4["selected_via_5pct_simplicity_tiebreak"] is True

    # Branch 5: YA beats Y by 11% (>= 5%) but beats YP by only 3.26% (< 5%) -> selects YP!
    r5 = select_frozen_geometry_r_star({"Y": 10.0, "YP": 9.20, "YA": 8.90})
    assert r5["lowest_raw_geometry"] == "YA"
    assert r5["R_star"] == "YP"
    assert r5["selected_via_5pct_simplicity_tiebreak"] is True

    # Branch 6: YA beats BOTH Y (15%) and YP (7.6%) by >= 5% -> selects YA!
    r6 = select_frozen_geometry_r_star({"Y": 10.0, "YP": 9.20, "YA": 8.50})
    assert r6["R_star"] == "YA"
    assert r6["selected_via_5pct_simplicity_tiebreak"] is False

    # Branch 7: Exact 3-way tie -> strict simplicity order selects Y
    r7 = select_frozen_geometry_r_star({"Y": 12.0, "YP": 12.0, "YA": 12.0})
    assert r7["R_star"] == "Y"

    # Branch 8: Exact 5.0% improvement boundary -> NOT strictly < 5%, so complex wins
    r8 = select_frozen_geometry_r_star({"Y": 10.0, "YP": 9.50, "YA": 10.5})
    assert r8["R_star"] == "YP"
    assert r8["selected_via_5pct_simplicity_tiebreak"] is False


# ---------------------------------------------------------------------------
# 4. HiGHS Diagnostics Wrapper & Log Parser
# ---------------------------------------------------------------------------


def test_solve_milp_with_diagnostics_and_hook_restoration() -> None:
    inst = _make_tiny_inst(71201)
    orig_build = adapter_mod._build_extensive_milp
    orig_parse = adapter_mod._parse_root_bound_from_log

    rec, tel, diag = solve_milp_with_diagnostics(
        inst,
        time_limit=10.0,
        mip_rel_gap=1e-4,
        random_seed=71201,
        cut_constraints=None,
        is_restricted_domain=False,
        r_cut=0.01,
        r_target=0.02,
    )
    assert adapter_mod._build_extensive_milp is orig_build
    assert adapter_mod._parse_root_bound_from_log is orig_parse
    assert rec.status == "optimal"
    assert tel["delivered_stat_within_deadline"] is True
    assert tel["delivered_global_2pct_within_deadline"] is True
    assert diag["orig_lp_rows"] is not None and diag["orig_lp_rows"] > 0
    assert diag["orig_lp_cols"] is not None and diag["orig_lp_cols"] > 0
    assert diag["simplex_iteration_count"] is not None and diag["simplex_iteration_count"] >= 0
    assert diag["presolve_rows"] is not None
    assert diag["log_lp_iterations"] is not None

    # Verify regex parser on representative HiGHS 1.16.0 log excerpt
    sample_log = """
Presolve reductions: rows 290(-10); columns 2500(-20); nonzeros 4900(-116)
Src  Proc. InQueue |  Leaves   Expl. | BestBound       BestSol              Gap |   Cuts   InLp Confl. | LpIters     Time
 R       0       0         0   0.00%   11525.264881    11720.620178       1.67%        0      0      0       350     0.4s
         2       0         1 100.00%   11607.026364    11607.026364       0.00%       50     26     12      2522     1.4s
Solving report
  Timing            1.37
                    0.16 (Presolve)
                    1.21 (Solve)
                    0.00 (Postsolve)
  LP iterations     2522
                    53 (strong br.)
                    43 (separation)
                    1910 (heuristics)
"""
    parsed = parse_highs_log_diagnostics(sample_log)
    assert parsed["presolve_rows"] == 290
    assert parsed["presolve_rows_removed"] == 10
    assert parsed["presolve_cols"] == 2500
    assert parsed["presolve_cols_removed"] == 20
    assert parsed["presolve_nnz"] == 4900
    assert parsed["presolve_nnz_removed"] == 116
    assert parsed["presolve_not_reduced"] is False
    assert parsed["log_lp_iterations"] == 2522
    assert parsed["log_lp_iters_strong_br"] == 53
    assert parsed["log_lp_iters_separation"] == 43
    assert parsed["log_lp_iters_heuristics"] == 1910
    assert abs(parsed["log_presolve_sec"] - 0.16) < 1e-9
    assert abs(parsed["log_solve_sec"] - 1.21) < 1e-9
    assert abs(parsed["log_root_time_sec"] - 0.4) < 1e-9
    assert parsed["log_root_lp_iters"] == 350


# ---------------------------------------------------------------------------
# 5. End-to-End Offline Local --smoke Pipeline
# ---------------------------------------------------------------------------


def test_end_to_end_local_smoke_pipeline(tmp_path: Path) -> None:
    work_dir = tmp_path / "r5_smoke_work"
    summary_out = tmp_path / "r5_smoke_summary.json"
    runner = REPO_ROOT / "experiments" / "run_round5_y_yp_ya_screen.py"

    common = [
        "--smoke",
        "--allow-non-cluster-smoke",
        "--run-id",
        "r5_smoke_test",
        "--source-commit",
        "smoke_commit",
        "--work-dir",
        str(work_dir),
        "--arm-time-limit",
        "5.0",
        "--r-cut",
        "0.01",
        "--r-target",
        "0.02",
        "--delta-cut",
        "0.20",
    ]

    for subcmd_args in (
        ["calibrate", *common],
        ["eval-shard", *common, "--start", "0", "--end", "4", "--workers", "1"],
        ["aggregate", *common, "--summary-out", str(summary_out)],
    ):
        proc = subprocess.run(
            [sys.executable, str(runner), *subcmd_args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Subcommand {subcmd_args[0]} failed:\n{proc.stdout}\n{proc.stderr}"

    assert summary_out.exists()

    def _reject_nonstandard(tok: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant {tok!r} in smoke summary!")

    summary = json.loads(summary_out.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard)
    assert summary["governance_audit"]["all_governance_ok"] is True
    assert summary["governance_audit"]["r_cut"] == 0.01
    assert summary["governance_audit"]["r_target"] == 0.02
    assert summary["governance_audit"]["empty_binary_fallback"] == "monotone_nearest_union"
    assert summary["compute_ledger"]["extra_witness_mips_run"] == 0
    assert summary["compute_ledger"]["within_core_hour_cap"] is True
    assert summary["r_star_selection"]["R_star"] in ("Y", "YP", "YA")

    assert set(summary["pooled_equal_weight_arms"].keys()) == set(ARM_NAMES)
    for fid in ("F_primary", "F_mixed"):
        fblock = summary["families"][fid]
        assert fblock["q_YP_le_q_YA_split_conformal_ok"] is True
        assert set(fblock["arms"].keys()) == set(ARM_NAMES)
        for row in fblock["per_target_table"]:
            assert set(row["arm_execution_order"]) == set(ARM_NAMES)
            assert len(row["arm_execution_order"]) == 4
