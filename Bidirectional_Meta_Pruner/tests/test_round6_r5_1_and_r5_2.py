"""Round 6 Deterministic Regression Suite: R5-1 (Atomic In-Budget Solver State Snapshot) &
R5-2 (Simultaneous Protected 6s B_0 & Strict 30s Arm Delivery Contract).

Covers every deterministic counterexample and runtime boundary required by
GPT-6 Pro Round-5 Review §3 (R5-1 & R5-2):
- R5-1 Counterexample A: Equal-objective different late subject B != A after deadline MUST NOT
  leak into TruthRecord.primal_solution or incumbent_pool; B quarantined in late_post_deadline_audit.
- R5-1 Counterexample B: Late terminal (U=90, L=90, optimal) after in-budget (U=100, L=80) MUST
  restore atomic (U=100, L=80, mip_gap=0.2, actual_gap=0.2, status="time_limit"); late state
  quarantined in late_post_deadline_audit and blocked from bound_ledger / Epoch-1 optimal skip / feedback.
- R5-1 In-Budget Proven Optimal: Gap <= mip_rel_gap proven strictly <= D remains status="optimal"
  even if teardown pushes wall-clock past D.
- R5-2 Test 1: t_B0 = 24.2s with D_arm = 30.0s MUST fail reservation before B_0 starts
  (budget_contract_failed=True, valid_30s_service_result=False, b0_reservation_ok=False) across
  _run_protected_b0_branch AND all 4 protocol arms (Dynamic, EpochStatic, Monolithic, Portfolio).
- R5-2 Test 2: t_B0 = 23.9s with D_arm = 30.0s -> D_B0 = 29.9s <= 30.0s allows full 6.0s B_0
  with b0_reservation_ok=True and valid_30s_service_result=True.
- R5-2 Test 3: Candidate available at 30.1s (strictly > 30.0s) is strictly excluded from J_out,
  final_primal_value, final_primal_solution, and dynamic feedback even when strictly better objective.
- R5-2 Test 4: learning_work_cutoff monotonicity across Dynamic, EpochStatic, Monolithic, and
  Portfolio: NEVER relaxes back to 24.0s at 23.70s or 23.95s; skips new learning work and hands
  off cleanly to protected 6.0s B_0 within 30.0s.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import patch

import highspy
import numpy as np
import pytest

from src.benchmarks.track_a_2sp_cflp import (
    TrackACFLPInstance,
    build_structured_context,
    check_first_stage_residuals,
)
from src.benchmarks.track_a_phase1a_adapter import (
    exact_vector_hash,
    pilot_to_cflp_instance,
    solve_milp_with_discovery,
)
from src.benchmarks.track_a_pilot_generator import generate_track_a_pilot_instance
from src.core.interfaces import (
    CostBreakdown,
    SampleResult,
    SamplingSemantics,
    StructuredContext,
    TruthRecord,
)
from src.rendezvous.tracka_dynamic_protocol import (
    DynamicProtocolConfig,
    FrozenScorerSpec,
    RegionBoundLedger,
    _run_protected_b0_branch,
    _select_pathwise_protected_output,
    compute_learning_work_cutoff,
    run_cut_gen_portfolio_arm,
    run_dynamic_rq_arm,
    run_epoch_matched_static_rq_arm,
    run_monolithic_static_rq_arm,
)


def _make_small_cflp(seed: int = 60101) -> TrackACFLPInstance:
    pilot = generate_track_a_pilot_instance(
        instance_id=f"r6_ut_{seed}",
        gamma=1.35,
        lambda_F=2.5,
        xi=0.03,
        seed=seed,
        n_fac=6,
        n_cust=12,
        n_scen=4,
        n_regions=3,
        expansion_cap_ratio=0.20,
        lambda_E=1.0,
    )
    return pilot_to_cflp_instance(pilot)


def _make_two_distinct_feasible_subjects(
    inst: TrackACFLPInstance,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct two genuinely distinct, first-stage-feasible vectors A != B for `inst`."""
    y_a = np.ones(inst.n_fac, dtype=np.float64)
    e_a = np.zeros(inst.n_fac, dtype=np.float64)
    vec_a = np.concatenate([y_a, e_a], axis=0)

    y_b = np.ones(inst.n_fac, dtype=np.float64)
    y_b[0] = 0.0
    e_b = np.zeros(inst.n_fac, dtype=np.float64)
    e_b[1] = 0.25 * float(inst.max_expansion[1])
    vec_b = np.concatenate([y_b, e_b], axis=0)

    fa, ia = check_first_stage_residuals(inst, vec_a)
    fb, ib = check_first_stage_residuals(inst, vec_b)
    assert fa <= 1e-9 and ia <= 1e-9
    assert fb <= 1e-9 and ib <= 1e-9
    assert not np.array_equal(vec_a, vec_b)
    assert exact_vector_hash(vec_a) != exact_vector_hash(vec_b)
    return vec_a, vec_b


class _FakeCallbackSlot:
    def __init__(self) -> None:
        self.callbacks: List[Callable[[Any], None]] = []

    def subscribe(self, fn: Callable[[Any], None]) -> None:
        self.callbacks.append(fn)

    def emit(self, event: Any) -> None:
        for fn in self.callbacks:
            fn(event)


class _SimulatedHighs:
    """Deterministic fake HiGHS driving real `solve_milp_with_discovery` callbacks and clock."""

    def __init__(
        self,
        *,
        clock: Dict[str, float],
        base_t: float,
        schedule: List[Tuple[str, float, Dict[str, Any]]],
        terminal_t_rel: float,
        terminal_status: Any,
        terminal_col_value: np.ndarray,
        terminal_obj: float,
        terminal_dual: float,
        terminal_gap: float,
        terminal_nodes: int = 12,
    ) -> None:
        self._clock = clock
        self._base_t = float(base_t)
        self._schedule = list(schedule)
        self._terminal_t_rel = float(terminal_t_rel)
        self._terminal_status = terminal_status
        self._terminal_col_value = np.asarray(terminal_col_value, dtype=np.float64).ravel().copy()
        self._terminal_obj = float(terminal_obj)
        self._terminal_dual = float(terminal_dual)
        self._terminal_gap = float(terminal_gap)
        self._terminal_nodes = int(terminal_nodes)
        self.options: Dict[str, Any] = {}
        self.cbMipImprovingSolution = _FakeCallbackSlot()
        self.cbMipLogging = _FakeCallbackSlot()

    def setOptionValue(self, key: str, value: Any) -> Any:
        self.options[str(key)] = value
        return highspy.HighsStatus.kOk

    def setSolution(self, sol: Any) -> Any:
        _ = sol
        return highspy.HighsStatus.kOk

    def run(self) -> Any:
        for kind, t_rel, payload in self._schedule:
            self._clock["t"] = self._base_t + float(t_rel)
            ev = SimpleNamespace(data_out=SimpleNamespace(**payload))
            if kind == "improving":
                self.cbMipImprovingSolution.emit(ev)
            elif kind == "logging":
                self.cbMipLogging.emit(ev)
            else:
                raise ValueError(f"Unknown callback kind: {kind}")
        self._clock["t"] = self._base_t + self._terminal_t_rel
        return highspy.HighsStatus.kOk

    def getModelStatus(self) -> Any:
        return self._terminal_status

    def getInfo(self) -> Any:
        return SimpleNamespace(
            objective_function_value=self._terminal_obj,
            mip_dual_bound=self._terminal_dual,
            mip_gap=self._terminal_gap,
            max_primal_infeasibility=0.0,
            max_integrality_violation=0.0,
            mip_node_count=self._terminal_nodes,
        )

    def getSolution(self) -> Any:
        return SimpleNamespace(
            value_valid=True,
            col_value=self._terminal_col_value.tolist(),
        )


class _DeterministicTinyGenerator:
    """Fast deterministic generator supporting `update_online` and recording all feedback received."""

    name = "r6_det_gen"

    def __init__(self, x_proto: np.ndarray) -> None:
        self.x_proto = np.asarray(x_proto, dtype=np.float64).ravel().copy()
        self._online_adapters: Dict[str, Any] = {}
        self.feedback_history: List[Tuple[List[np.ndarray], List[float]]] = []
        self.update_call_count: int = 0
        self.sample_call_count: int = 0

    def reset_online(self, instance_id: str) -> None:
        self._online_adapters.pop(instance_id, None)

    def update_online(
        self,
        context: StructuredContext,
        solutions: List[np.ndarray],
        objectives: List[float],
    ) -> Dict[str, float]:
        self.update_call_count += 1
        self.feedback_history.append(([s.copy() for s in solutions], [float(o) for o in objectives]))
        self._online_adapters[context.instance_id] = SimpleNamespace(
            effective_n=float(len(solutions)),
            center=np.mean(np.stack(solutions, axis=0), axis=0),
        )
        return {"n_samples": float(len(solutions))}

    def sample(
        self,
        context: StructuredContext,
        n: int,
        rng: np.random.Generator,
        cut_domain: Any = None,
        mode: str = "base",
    ) -> SampleResult:
        _ = (cut_domain, mode)
        self.sample_call_count += int(n)
        rows = np.tile(self.x_proto[None, :], (int(n), 1))
        rows[:, context.cont_indices] = np.clip(
            rows[:, context.cont_indices] + rng.uniform(0.0, 1e-4, size=(int(n), context.d_cont)),
            context.bounds[0][context.cont_indices],
            context.bounds[1][context.cont_indices],
        )
        return SampleResult(
            samples=rows,
            sampling_semantics=SamplingSemantics.BASE_GENERATOR,
            wall_sec=0.0005,
        )


# ---------------------------------------------------------------------------
# R5-1 Tests: Atomic In-Budget Solver State Snapshot S_{<=D}
# ---------------------------------------------------------------------------


def test_r5_1_counterexample_a_equal_objective_different_late_subject_blocked() -> None:
    """R5-1 Counterexample A: 0.2s subject A (U=100, L=99.5), deadline=1.0s, late 1.1s subject B!=A (U=100).

    MUST return A, incumbent_pool == [A], B strictly quarantined in late_post_deadline_audit!
    """
    inst = _make_small_cflp(60101)
    subj_a, subj_b = _make_two_distinct_feasible_subjects(inst)
    hash_a = exact_vector_hash(subj_a)
    hash_b = exact_vector_hash(subj_b)

    base_t = 1000.0
    deadline = base_t + 1.0
    clock = {"t": base_t}

    fake_h = _SimulatedHighs(
        clock=clock,
        base_t=base_t,
        schedule=[
            (
                "improving",
                0.20,
                {
                    "mip_solution": subj_a.tolist(),
                    "mip_primal_bound": 100.0,
                    "mip_dual_bound": 99.5,
                },
            ),
        ],
        terminal_t_rel=1.10,
        terminal_status=highspy.HighsModelStatus.kTimeLimit,
        terminal_col_value=subj_b,
        terminal_obj=100.0,  # Equal objective, DIFFERENT subject B != A!
        terminal_dual=99.8,  # Late tighter dual MUST also be blocked!
        terminal_gap=0.002,
    )

    with (
        patch(
            "src.benchmarks.track_a_phase1a_adapter._build_extensive_milp",
            return_value=(fake_h, 0, 0),
        ),
        patch(
            "src.benchmarks.track_a_phase1a_adapter.time.perf_counter",
            side_effect=lambda: clock["t"],
        ),
    ):
        rec, tel = solve_milp_with_discovery(
            inst,
            time_limit=1.0,
            mip_rel_gap=1e-4,
            random_seed=7,
            is_restricted_domain=False,
            deadline_monotonic=deadline,
        )

    assert tel["terminated_within_deadline"] is False
    assert rec.primal_solution is not None
    assert np.array_equal(rec.primal_solution, subj_a)
    assert not np.array_equal(rec.primal_solution, subj_b)
    assert exact_vector_hash(rec.primal_solution) == hash_a
    assert tel["in_budget_subject_hash"] == hash_a

    # Atomic in-budget U, L, gap, status (NEVER late dual 99.8 or late subject B!)
    assert rec.primal_value == pytest.approx(100.0)
    assert rec.dual_bound == pytest.approx(99.5)
    assert rec.mip_gap == pytest.approx(0.005)
    assert tel["actual_gap"] == pytest.approx(0.005)
    assert rec.status == "time_limit"
    assert tel["in_budget_proven_optimal"] is False
    assert tel["primal_within_deadline"] is True

    # incumbent_pool MUST contain ONLY A (NEVER B!)
    assert len(tel["incumbent_pool"]) == 1
    assert np.array_equal(tel["incumbent_pool"][0], subj_a)
    assert not any(np.array_equal(x, subj_b) for x in tel["incumbent_pool"])

    # Late subject B quarantined strictly inside late_post_deadline_audit (no top-level duplicate)
    assert "late_post_deadline_primal_value" not in tel
    audit = tel["late_post_deadline_audit"]
    assert audit is not None
    assert audit["subject_hash"] == hash_b
    assert audit["primal_val"] == pytest.approx(100.0)
    assert audit["dual_bd"] == pytest.approx(99.8)
    assert audit["t_run_end_abs"] == pytest.approx(base_t + 1.10)
    assert tel["post_deadline_events_censored_count"] >= 1

    # Explicit monotonic availability timestamps strictly <= deadline
    assert tel["primal_t_available_monotonic"] == pytest.approx(base_t + 0.20)
    assert tel["dual_t_available_monotonic"] == pytest.approx(base_t + 0.20)
    assert tel["primal_t_available_monotonic"] <= deadline
    assert tel["dual_t_available_monotonic"] <= deadline

    # In-budget 0.2s global 2% certificate (100 <= 1.02 * 99.5) IS validly preserved!
    assert tel["delivered_global_2pct_within_deadline"] is True
    assert tel["t_cert_global_2pct_monotonic"] == pytest.approx(base_t + 0.20)


def test_r5_1_counterexample_b_late_dual_gap_optimal_restored_atomically() -> None:
    """R5-1 Counterexample B: 0.2s (U=100, L=80), deadline=1.0s, late 1.1s (U=90, L=90, optimal).

    MUST return U=100, L=80, mip_gap=0.2, actual_gap=0.2, status="time_limit", and preserve
    (90, 90, optimal) ONLY in late_post_deadline_audit!
    """
    inst = _make_small_cflp(60102)
    subj_a, subj_b = _make_two_distinct_feasible_subjects(inst)
    hash_a = exact_vector_hash(subj_a)
    hash_b = exact_vector_hash(subj_b)

    base_t = 2000.0
    deadline = base_t + 1.0
    clock = {"t": base_t}

    fake_h = _SimulatedHighs(
        clock=clock,
        base_t=base_t,
        schedule=[
            (
                "improving",
                0.20,
                {
                    "mip_solution": subj_a.tolist(),
                    "mip_primal_bound": 100.0,
                    "mip_dual_bound": 80.0,
                },
            ),
        ],
        terminal_t_rel=1.10,
        terminal_status=highspy.HighsModelStatus.kOptimal,
        terminal_col_value=subj_b,
        terminal_obj=90.0,
        terminal_dual=90.0,
        terminal_gap=0.0,
    )

    with (
        patch(
            "src.benchmarks.track_a_phase1a_adapter._build_extensive_milp",
            return_value=(fake_h, 0, 0),
        ),
        patch(
            "src.benchmarks.track_a_phase1a_adapter.time.perf_counter",
            side_effect=lambda: clock["t"],
        ),
    ):
        rec, tel = solve_milp_with_discovery(
            inst,
            time_limit=1.0,
            mip_rel_gap=1e-4,
            random_seed=9,
            is_restricted_domain=True,
            r_cut=0.01,
            r_target=0.02,
            region_epoch=0,
            deadline_monotonic=deadline,
        )

    assert tel["terminated_within_deadline"] is False
    assert rec.primal_solution is not None
    assert np.array_equal(rec.primal_solution, subj_a)
    assert rec.primal_value == pytest.approx(100.0)
    assert rec.dual_bound == pytest.approx(80.0)
    assert rec.mip_gap == pytest.approx(0.2)
    assert tel["actual_gap"] == pytest.approx(0.2)
    assert tel["achieved_primal_U"] == pytest.approx(100.0)
    assert tel["achieved_dual_L"] == pytest.approx(80.0)
    assert rec.status == "time_limit"
    assert tel["in_budget_proven_optimal"] is False
    assert tel["in_budget_subject_hash"] == hash_a
    assert tel["delivered_stat_within_deadline"] is False
    assert tel["delivered_global_2pct_within_deadline"] is False
    assert len(tel["incumbent_pool"]) == 1
    assert np.array_equal(tel["incumbent_pool"][0], subj_a)

    # Explicit availability timestamps strictly <= deadline
    assert tel["primal_t_available_monotonic"] == pytest.approx(base_t + 0.20)
    assert tel["dual_t_available_monotonic"] == pytest.approx(base_t + 0.20)
    assert tel["primal_t_available_monotonic"] <= deadline
    assert tel["dual_t_available_monotonic"] <= deadline

    # Snapshot mirrors exact restored state
    snap = tel["in_budget_state_snapshot"]
    assert snap["primal_value"] == pytest.approx(100.0)
    assert snap["dual_bound"] == pytest.approx(80.0)
    assert snap["mip_gap"] == pytest.approx(0.2)
    assert snap["proof_status"] == "time_limit"
    assert snap["subject_hash"] == hash_a
    assert snap["region_epoch"] == 0

    # Raw late terminal state preserved strictly in late_post_deadline_audit (no top-level duplicate)
    assert "late_post_deadline_primal_value" not in tel
    audit = tel["late_post_deadline_audit"]
    assert audit is not None
    assert audit["status"] == "optimal"
    assert audit["primal_val"] == pytest.approx(90.0)
    assert audit["dual_bd"] == pytest.approx(90.0)
    assert audit["subject_hash"] == hash_b
    assert audit["t_run_end_abs"] == pytest.approx(base_t + 1.10)


def test_r5_1_in_budget_proven_optimal_survives_slow_teardown_and_downstream_not_poisoned() -> None:
    """Verify: (1) true in-budget gap<=mip_rel_gap preserves optimal across slow teardown,
    and (2) late Counterexample-B return in Epoch 0 does NOT poison Dynamic-RQ bound_ledger,
    feedback pool, or Epoch-1 MILP skip logic!
    """
    inst = _make_small_cflp(60103)
    ctx = build_structured_context(inst)
    subj_a, subj_b = _make_two_distinct_feasible_subjects(inst)

    # Part 1: Optimality genuinely proven at 0.30s <= 1.0s, then slow teardown ends at 1.15s
    base_t = 3000.0
    deadline = base_t + 1.0
    clock = {"t": base_t}
    fake_h_opt = _SimulatedHighs(
        clock=clock,
        base_t=base_t,
        schedule=[
            (
                "improving",
                0.20,
                {
                    "mip_solution": subj_a.tolist(),
                    "mip_primal_bound": 100.0,
                    "mip_dual_bound": 95.0,
                },
            ),
            (
                "logging",
                0.30,
                {
                    "mip_node_count": 4,
                    "mip_primal_bound": 100.0,
                    "mip_dual_bound": 99.995,  # gap = 5e-5 <= 1e-4 established at 0.30s <= 1.0s!
                },
            ),
        ],
        terminal_t_rel=1.15,
        terminal_status=highspy.HighsModelStatus.kOptimal,
        terminal_col_value=subj_b,  # Even here, late B != A MUST NOT overwrite A!
        terminal_obj=100.0,
        terminal_dual=100.0,
        terminal_gap=0.0,
    )
    with (
        patch(
            "src.benchmarks.track_a_phase1a_adapter._build_extensive_milp",
            return_value=(fake_h_opt, 0, 0),
        ),
        patch(
            "src.benchmarks.track_a_phase1a_adapter.time.perf_counter",
            side_effect=lambda: clock["t"],
        ),
    ):
        rec_opt, tel_opt = solve_milp_with_discovery(
            inst,
            time_limit=1.0,
            mip_rel_gap=1e-4,
            random_seed=1,
            deadline_monotonic=deadline,
        )
    assert rec_opt.status == "optimal"
    assert tel_opt["in_budget_proven_optimal"] is True
    assert np.array_equal(rec_opt.primal_solution, subj_a)
    assert rec_opt.dual_bound == pytest.approx(99.995)
    assert tel_opt["dual_t_available_monotonic"] == pytest.approx(base_t + 0.30)

    # Part 2: Downstream Dynamic-RQ Epoch 0 gets Counterexample-B restored result (status="time_limit", L=80)
    # -> Epoch 1 MILP MUST STILL RUN (NOT skipped as already optimal!), and bound_ledger gets 80 NOT 90!
    scorer = FrozenScorerSpec(
        geometry_tag="YA",
        q_prob_bin=np.full(inst.n_fac, 0.5, dtype=np.float64),
        pairs=(),
        include_total=True,
        q_0=100.0,  # Wide finite q_0 so subj_a is inside R_0
    )
    gen = _DeterministicTinyGenerator(subj_a)
    cfg = DynamicProtocolConfig(
        total_horizon_sec=30.0,
        learning_cap_sec=24.0,
        b0_budget_sec=6.0,
        epoch_windows=((0.0, 4.0), (4.0, 12.0), (12.0, 24.0)),
        epoch_lp_quotas=(2, 2, 2),
        epoch_unfiltered_probes=(1, 1, 1),
        teardown_buffer_sec=0.50,
    )

    milp_epochs_called: List[int] = []

    def _fake_lp(_inst: Any, y_fixed: Any, **kwargs: Any) -> Dict[str, Any]:
        _ = y_fixed
        t_avail = float(kwargs.get("deadline_monotonic", 0.0)) - 1.0
        return {
            "status_ok": True,
            "status": "optimal",
            "solution": subj_a.copy(),
            "objective": 120.0,
            "wall_sec": 0.001,
            "observed_wall_sec": 0.001,
            "t_available_monotonic": t_avail,
            "cost_ledger": CostBreakdown(oracle_calls=1, wall_sec=0.001, subsolve_sec=0.001),
        }

    def _fake_milp(_inst: Any, **kwargs: Any) -> Tuple[TruthRecord, Dict[str, Any]]:
        ep = int(kwargs.get("region_epoch", 0))
        milp_epochs_called.append(ep)
        dl = float(kwargs["deadline_monotonic"])
        # Epoch 0 mimics Counterexample B post-R5-1 atomic rollback: U=100, L=80, status="time_limit"
        rec_m = TruthRecord(
            instance_hash=inst.instance_hash,
            scenario_hash=inst.scenario_hash,
            solver_name="HiGHS",
            solver_version="test",
            status="time_limit",
            primal_value=100.0,
            dual_bound=80.0,
            mip_gap=0.2,
            feasibility_residual=0.0,
            integrality_residual=0.0,
            optimality_tolerance=1e-4,
            verification_cost=0.01,
            primal_solution=subj_a.copy(),
            is_restricted_domain=bool(kwargs.get("is_restricted_domain", False)),
        )
        tel_m = {
            "observed_wall_sec": 0.01,
            "solver_run_sec": 0.01,
            "build_sec": 0.0,
            "warmstart_prep_sec": 0.0,
            "mip_node_count": 5,
            "achieved_primal_U": 100.0,
            "achieved_dual_L": 80.0,
            "actual_gap": 0.2,
            "bound_scope": "restricted_epoch" if kwargs.get("is_restricted_domain") else "global",
            "warmstart_accepted": True,
            "incumbent_events": [[0.005, 100.0]],
            "domain_subject_ok": True,
            "primal_within_deadline": True,
            "primal_t_available_monotonic": dl - 0.5,
            "dual_t_available_monotonic": dl - 0.5,
            "terminated_within_deadline": False,
            "in_budget_proven_optimal": False,
            "t_cert_stat_target_monotonic": None,
            "t_cert_global_2pct_monotonic": None,
            "delivered_stat_within_deadline": False,
            "delivered_global_2pct_within_deadline": False,
            "late_post_deadline_audit": {
                "status": "optimal",
                "primal_val": 90.0,
                "dual_bd": 90.0,
                "subject_hash": exact_vector_hash(subj_b),
                "t_run_end_abs": dl + 0.1,
            },
        }
        return rec_m, tel_m

    with (
        patch("src.rendezvous.tracka_dynamic_protocol.solve_fixed_y_lp_completion", side_effect=_fake_lp),
        patch("src.rendezvous.tracka_dynamic_protocol.solve_milp_with_discovery", side_effect=_fake_milp),
    ):
        res_dyn = run_dynamic_rq_arm(
            inst=inst,
            ctx=ctx,
            scorer=scorer,
            base_generator=gen,
            target_id="r6_ce_b_tgt",
            archive_id="arch_0",
            base_seed=11,
            config=cfg,
        )

    # Epoch 1 MUST NOT be skipped! (Epochs 0, 1, 2 + B_0 epoch 3 all ran!)
    assert 0 in milp_epochs_called and 1 in milp_epochs_called and 2 in milp_epochs_called
    assert res_dyn["epoch_summaries"][0]["milp_status"] == "time_limit"
    assert res_dyn["epoch_summaries"][1]["milp_status"] == "time_limit"
    # Bound ledger MUST hold 80.0, NEVER 90.0!
    recorded_duals = [b["dual_bound"] for b in res_dyn["bound_ledger_audit"]["recorded_bounds"]]
    assert all(d <= 80.0 + 1e-9 for d in recorded_duals)


# ---------------------------------------------------------------------------
# R5-2 Tests: Simultaneous Protected 6s B_0 & Strict 30s Arm Delivery Contract
# ---------------------------------------------------------------------------


def test_r5_2_test1_b0_reservation_violated_at_24p2s_fails_contract_across_all_4_arms() -> None:
    """R5-2 Test 1: t_B0 = 24.2s, D_arm = 30.0s -> MUST mark budget_contract_failed=True,
    valid_30s_service_result=False, b0_reservation_ok=False, and NEVER launch post-30s B_0!
    """
    inst = _make_small_cflp(60201)
    ctx = build_structured_context(inst)
    subj_a, _ = _make_two_distinct_feasible_subjects(inst)

    # 1) Direct test of _run_protected_b0_branch at exact t_B0 = 24.2, D_arm = 30.0
    t_arm0 = 5000.0
    arm_deadline = t_arm0 + 30.0
    ledger = RegionBoundLedger()
    with (
        patch(
            "src.rendezvous.tracka_dynamic_protocol.time.perf_counter",
            return_value=t_arm0 + 24.2,
        ),
        patch(
            "src.rendezvous.tracka_dynamic_protocol.solve_milp_with_discovery",
            side_effect=AssertionError("B_0 solver MUST NOT run when 6s reservation is violated!"),
        ),
    ):
        b0_res = _run_protected_b0_branch(
            inst=inst,
            ctx=ctx,
            b0_seed=101,
            b0_budget_sec=6.0,
            arm_deadline=arm_deadline,
            t_arm0=t_arm0,
            horizon_sec=30.0,
            mip_rel_gap=1e-4,
            r_target=0.02,
            bound_ledger=ledger,
            b0_epoch_tag=3,
        )

    assert b0_res["b0_reservation_ok"] is False
    assert b0_res["budget_contract_failed"] is True
    assert b0_res["budget_contract_failure_reason"] == "b0_6s_reservation_violated_before_start"
    assert b0_res["valid_30s_service_result"] is False
    assert b0_res["b0_start_rel_sec"] == pytest.approx(24.2)
    assert b0_res["b0_deadline_rel_sec"] == pytest.approx(30.2)
    assert b0_res["b0_primal_solution"] is None
    assert math.isinf(b0_res["b0_primal_obj"])
    assert b0_res["b0_t_available_monotonic"] is None
    assert b0_res["b0_status"] == "budget_contract_failed"

    # 2) End-to-end propagation across ALL 4 protocol arms when learning teardown lands at 24.2s
    scorer = FrozenScorerSpec(
        geometry_tag="YA",
        q_prob_bin=np.full(inst.n_fac, 0.5, dtype=np.float64),
        pairs=(),
        include_total=True,
        q_0=100.0,
    )
    gen = _DeterministicTinyGenerator(subj_a)
    cfg = DynamicProtocolConfig()  # Exact 30.0s / 24.0s / 6.0s / 0.50s buffer

    for arm_name, runner in (
        ("Dynamic-RQ", run_dynamic_rq_arm),
        ("Epoch-Matched Static-RQ", run_epoch_matched_static_rq_arm),
        ("Monolithic Static-RQ", run_monolithic_static_rq_arm),
        ("Cut/Gen Portfolio", run_cut_gen_portfolio_arm),
    ):
        # First call captures t_arm0 = 6000.0; subsequent calls jump to 6024.2 (past 24.0s!)
        call_idx = {"n": 0}

        def _late_clock() -> float:
            call_idx["n"] += 1
            return 6000.0 if call_idx["n"] == 1 else 6024.2

        with (
            patch(
                "src.rendezvous.tracka_dynamic_protocol.time.perf_counter",
                side_effect=_late_clock,
            ),
            patch(
                "src.rendezvous.tracka_dynamic_protocol.solve_milp_with_discovery",
                side_effect=AssertionError(f"{arm_name} MUST NOT run MILP or B_0 past 24.2s!"),
            ),
            patch(
                "src.rendezvous.tracka_dynamic_protocol.solve_fixed_y_lp_completion",
                side_effect=AssertionError(f"{arm_name} MUST NOT run LPComp past 24.2s!"),
            ),
        ):
            out = runner(
                inst=inst,
                ctx=ctx,
                scorer=scorer,
                base_generator=gen,
                target_id="r6_late_b0",
                archive_id="arch_0",
                base_seed=5,
                config=cfg,
            )

        assert out["budget_contract_failed"] is True, arm_name
        assert out["budget_contract_failure_reason"] == "b0_6s_reservation_violated_before_start", arm_name
        assert out["valid_30s_service_result"] is False, arm_name
        assert out["b0_reservation_ok"] is False, arm_name
        assert out["b0_pathwise_protected"] is False, arm_name
        assert out["b0_start_rel_sec"] == pytest.approx(24.2), arm_name
        assert out["b0_deadline_rel_sec"] == pytest.approx(30.2), arm_name


def test_r5_2_test2_b0_starts_at_23p9s_gets_full_6s_deadline_29p9s() -> None:
    """R5-2 Test 2: t_B0 = 23.9s, D_arm = 30.0s -> D_B0 = 29.9s <= 30.0s allows full 6.0s branch."""
    inst = _make_small_cflp(60202)
    ctx = build_structured_context(inst)
    subj_a, _ = _make_two_distinct_feasible_subjects(inst)

    t_arm0 = 7000.0
    arm_deadline = t_arm0 + 30.0
    ledger = RegionBoundLedger()
    captured_kwargs: Dict[str, Any] = {}

    def _fake_b0_milp(_inst: Any, **kwargs: Any) -> Tuple[TruthRecord, Dict[str, Any]]:
        captured_kwargs.update(kwargs)
        dl = float(kwargs["deadline_monotonic"])
        rec = TruthRecord(
            instance_hash=inst.instance_hash,
            scenario_hash=inst.scenario_hash,
            solver_name="HiGHS",
            solver_version="test",
            status="time_limit",
            primal_value=110.0,
            dual_bound=105.0,
            mip_gap=5.0 / 110.0,
            feasibility_residual=0.0,
            integrality_residual=0.0,
            optimality_tolerance=1e-4,
            verification_cost=5.8,
            primal_solution=subj_a.copy(),
            warmstart_attempted=False,
            is_restricted_domain=False,
        )
        tel = {
            "observed_wall_sec": 5.8,
            "solver_run_sec": 5.7,
            "build_sec": 0.05,
            "warmstart_prep_sec": 0.0,
            "mip_node_count": 20,
            "achieved_primal_U": 110.0,
            "achieved_dual_L": 105.0,
            "actual_gap": 5.0 / 110.0,
            "bound_scope": "global",
            "incumbent_events": [[1.2, 110.0]],
            "domain_subject_ok": True,
            "primal_within_deadline": True,
            "primal_t_available_monotonic": dl - 1.0,  # 28.9s <= 29.9s <= 30.0s!
            "dual_t_available_monotonic": dl - 0.5,    # 29.4s <= 29.9s <= 30.0s!
            "t_cert_global_2pct_monotonic": None,
            "delivered_global_2pct_within_deadline": False,
        }
        return rec, tel

    with (
        patch(
            "src.rendezvous.tracka_dynamic_protocol.time.perf_counter",
            return_value=t_arm0 + 23.9,
        ),
        patch(
            "src.rendezvous.tracka_dynamic_protocol.solve_milp_with_discovery",
            side_effect=_fake_b0_milp,
        ),
    ):
        b0_res = _run_protected_b0_branch(
            inst=inst,
            ctx=ctx,
            b0_seed=202,
            b0_budget_sec=6.0,
            arm_deadline=arm_deadline,
            t_arm0=t_arm0,
            horizon_sec=30.0,
            mip_rel_gap=1e-4,
            r_target=0.02,
            bound_ledger=ledger,
            b0_epoch_tag=3,
        )

    assert b0_res["b0_reservation_ok"] is True
    assert b0_res["budget_contract_failed"] is False
    assert b0_res["budget_contract_failure_reason"] is None
    assert b0_res["valid_30s_service_result"] is True
    assert b0_res["b0_start_rel_sec"] == pytest.approx(23.9)
    assert b0_res["b0_deadline_rel_sec"] == pytest.approx(29.9)
    assert captured_kwargs["time_limit"] == pytest.approx(6.0)
    assert captured_kwargs["deadline_monotonic"] == pytest.approx(t_arm0 + 29.9)
    assert captured_kwargs["deadline_monotonic"] <= arm_deadline
    assert captured_kwargs["warmstart_x"] is None
    assert b0_res["b0_primal_obj"] == pytest.approx(110.0)
    assert b0_res["b0_t_available_monotonic"] == pytest.approx(t_arm0 + 28.9)
    assert b0_res["b0_t_available_monotonic"] <= arm_deadline


def test_r5_2_test3_post_30s_candidate_strictly_excluded_from_j_out_and_feedback() -> None:
    """R5-2 Test 3: Candidate available at 30.1s (D_arm=30.0s) MUST NEVER enter J_out,
    final_primal_value, final_primal_solution, or dynamic feedback even if strictly better objective!
    """
    inst = _make_small_cflp(60203)
    ctx = build_structured_context(inst)
    subj_a, subj_b = _make_two_distinct_feasible_subjects(inst)

    t_arm0 = 8000.0
    arm_deadline = t_arm0 + 30.0

    # Case A: B_0 candidate is strictly better (100.0 < 150.0) BUT available at 30.1s > 30.0s!
    pw_late_b0 = _select_pathwise_protected_output(
        inst=inst,
        learn_sol=subj_a,
        learn_obj=150.0,
        learn_source="epoch0_milp_incumbent",
        b0_sol=subj_b,
        b0_obj=100.0,
        learn_t_available_monotonic=t_arm0 + 18.0,
        b0_t_available_monotonic=t_arm0 + 30.1,
        arm_deadline=arm_deadline,
        b0_reservation_ok=True,
    )
    assert pw_late_b0["J_out"] == pytest.approx(150.0)
    assert pw_late_b0["final_primal_value"] == pytest.approx(150.0)
    assert np.array_equal(pw_late_b0["output_solution"], subj_a)
    assert np.array_equal(pw_late_b0["final_primal_solution"], subj_a)
    assert pw_late_b0["output_source"] == "epoch0_milp_incumbent"
    assert pw_late_b0["b0_rejected_post_deadline"] is True
    assert math.isinf(pw_late_b0["J_b0_actual"])

    # Case B: Learning candidate is strictly better (90.0 < 120.0) BUT available at 30.1s > 30.0s!
    pw_late_learn = _select_pathwise_protected_output(
        inst=inst,
        learn_sol=subj_b,
        learn_obj=90.0,
        learn_source="epoch2_milp_incumbent",
        b0_sol=subj_a,
        b0_obj=120.0,
        learn_t_available_monotonic=t_arm0 + 30.1,
        b0_t_available_monotonic=t_arm0 + 29.5,
        arm_deadline=arm_deadline,
        b0_reservation_ok=True,
    )
    assert pw_late_learn["J_out"] == pytest.approx(120.0)
    assert pw_late_learn["final_primal_value"] == pytest.approx(120.0)
    assert np.array_equal(pw_late_learn["output_solution"], subj_a)
    assert pw_late_learn["output_source"] == "protected_b0_branch"
    assert pw_late_learn["learn_rejected_post_deadline"] is True
    assert math.isinf(pw_late_learn["J_learn"])

    # Case C: Only candidate available is at 30.1s -> MUST return inf / None!
    pw_only_late = _select_pathwise_protected_output(
        inst=inst,
        learn_sol=None,
        learn_obj=math.inf,
        learn_source="none",
        b0_sol=subj_b,
        b0_obj=100.0,
        learn_t_available_monotonic=None,
        b0_t_available_monotonic=t_arm0 + 30.1,
        arm_deadline=arm_deadline,
        b0_reservation_ok=True,
    )
    assert math.isinf(pw_only_late["J_out"])
    assert pw_only_late["output_solution"] is None
    assert pw_only_late["final_primal_solution"] is None
    assert pw_only_late["b0_rejected_post_deadline"] is True

    # Case D: Missing timestamp (None) when arm_deadline is enforced -> MUST be rejected!
    pw_missing_ts = _select_pathwise_protected_output(
        inst=inst,
        learn_sol=subj_b,
        learn_obj=80.0,
        learn_source="missing_ts",
        b0_sol=None,
        b0_obj=math.inf,
        learn_t_available_monotonic=None,
        b0_t_available_monotonic=None,
        arm_deadline=arm_deadline,
        b0_reservation_ok=True,
    )
    assert math.isinf(pw_missing_ts["J_out"])
    assert pw_missing_ts["output_solution"] is None
    assert pw_missing_ts["learn_rejected_post_deadline"] is True

    # Case E: Dynamic-RQ end-to-end rejects a 30.1s LPComp/MILP candidate from BOTH J_out AND online feedback!
    scorer = FrozenScorerSpec(
        geometry_tag="YA",
        q_prob_bin=np.full(inst.n_fac, 0.5, dtype=np.float64),
        pairs=(),
        include_total=True,
        q_0=100.0,
    )
    gen = _DeterministicTinyGenerator(subj_a)
    cfg = DynamicProtocolConfig(
        total_horizon_sec=30.0,
        learning_cap_sec=24.0,
        b0_budget_sec=6.0,
        epoch_windows=((0.0, 4.0), (4.0, 12.0), (12.0, 24.0)),
        epoch_lp_quotas=(2, 2, 2),
        epoch_unfiltered_probes=(1, 1, 1),
    )

    clock_e = {"t": t_arm0}

    def _fake_lp_late(_inst: Any, y_fixed: Any, **kwargs: Any) -> Dict[str, Any]:
        _ = (y_fixed, kwargs)
        # Emit a temptingly low objective (50.0) stamped at 30.1s (> 30.0s)!
        return {
            "status_ok": True,
            "status": "optimal",
            "solution": subj_b.copy(),
            "objective": 50.0,
            "wall_sec": 0.001,
            "observed_wall_sec": 0.001,
            "t_available_monotonic": arm_deadline + 0.1,
            "cost_ledger": CostBreakdown(oracle_calls=1, wall_sec=0.001, subsolve_sec=0.001),
        }

    def _fake_milp_ok(_inst: Any, **kwargs: Any) -> Tuple[TruthRecord, Dict[str, Any]]:
        is_b0 = int(kwargs.get("region_epoch", 0)) == 3
        val = 140.0 if is_b0 else 160.0
        sol = subj_a.copy()
        t_avail = (t_arm0 + 25.0) if is_b0 else (t_arm0 + 1.0)
        rec = TruthRecord(
            instance_hash=inst.instance_hash,
            scenario_hash=inst.scenario_hash,
            solver_name="HiGHS",
            solver_version="test",
            status="time_limit",
            primal_value=val,
            dual_bound=100.0,
            mip_gap=(val - 100.0) / val,
            feasibility_residual=0.0,
            integrality_residual=0.0,
            optimality_tolerance=1e-4,
            verification_cost=0.01,
            primal_solution=sol,
            warmstart_attempted=bool(kwargs.get("warmstart_x") is not None),
            is_restricted_domain=bool(kwargs.get("is_restricted_domain", False)),
        )
        tel = {
            "observed_wall_sec": 0.01,
            "solver_run_sec": 0.01,
            "build_sec": 0.0,
            "warmstart_prep_sec": 0.0,
            "mip_node_count": 1,
            "achieved_primal_U": val,
            "achieved_dual_L": 100.0,
            "actual_gap": (val - 100.0) / val,
            "bound_scope": "restricted_epoch" if kwargs.get("is_restricted_domain") else "global",
            "incumbent_events": [[0.005, val]],
            "domain_subject_ok": True,
            "primal_within_deadline": True,
            "primal_t_available_monotonic": t_avail,
            "dual_t_available_monotonic": t_avail,
            "terminated_within_deadline": True,
            "in_budget_proven_optimal": False,
            "t_cert_stat_target_monotonic": None,
            "t_cert_global_2pct_monotonic": None,
            "delivered_stat_within_deadline": False,
            "delivered_global_2pct_within_deadline": False,
        }
        return rec, tel

    with (
        patch("src.rendezvous.tracka_dynamic_protocol.time.perf_counter", side_effect=lambda: clock_e["t"]),
        patch("src.rendezvous.tracka_dynamic_protocol.solve_fixed_y_lp_completion", side_effect=_fake_lp_late),
        patch("src.rendezvous.tracka_dynamic_protocol.solve_milp_with_discovery", side_effect=_fake_milp_ok),
    ):
        res_e = run_dynamic_rq_arm(
            inst=inst,
            ctx=ctx,
            scorer=scorer,
            base_generator=gen,
            target_id="r6_30p1_fb",
            archive_id="arch_0",
            base_seed=3,
            config=cfg,
        )

    # 30.1s objective 50.0 MUST NEVER enter J_out (must select in-budget 140.0 from B_0)!
    assert res_e["J_out"] == pytest.approx(140.0)
    assert res_e["final_primal_value"] == pytest.approx(140.0)
    assert np.array_equal(res_e["final_primal_solution"], subj_a)
    # 30.1s candidate (50.0, subj_b) MUST NEVER enter online update feedback!
    for ue in res_e["update_events"]:
        assert ue["n_verified_feedback"] == 1  # Only in-budget subj_a from Epoch 0 MILP!


@pytest.mark.parametrize("late_learning_rel_sec", [23.70, 23.95])
def test_r5_2_test4_learning_work_cutoff_monotone_across_all_4_arms(
    late_learning_rel_sec: float,
) -> None:
    """R5-2 Test 4: At 23.70s and 23.95s (inside the 0.50s buffer before 24.0s), ALL 4 arms
    (Dynamic, EpochStatic, Monolithic, Portfolio) MUST NEVER relax cutoff back to 24.0s:
    - ZERO learning LPComp calls, ZERO learning MILP calls, ZERO online updates launch >= 23.50s.
    - Control hands off immediately to protected 6.0s B_0 within 30.0s (D_B0 = t_B0 + 6.0 <= 30.0).
    """
    t_arm0 = 9000.0
    cfg = DynamicProtocolConfig(
        total_horizon_sec=30.0,
        learning_cap_sec=24.0,
        b0_budget_sec=6.0,
        teardown_buffer_sec=0.50,
    )
    cutoff = compute_learning_work_cutoff(
        t_arm0=t_arm0,
        learning_cap_sec=cfg.learning_cap_sec,
        teardown_buffer_sec=cfg.teardown_buffer_sec,
    )
    assert cutoff == pytest.approx(t_arm0 + 23.50)

    inst = _make_small_cflp(60204)
    ctx = build_structured_context(inst)
    subj_a, _ = _make_two_distinct_feasible_subjects(inst)
    scorer = FrozenScorerSpec(
        geometry_tag="YA",
        q_prob_bin=np.full(inst.n_fac, 0.5, dtype=np.float64),
        pairs=(),
        include_total=True,
        q_0=100.0,
    )

    for arm_name, runner in (
        ("Dynamic-RQ", run_dynamic_rq_arm),
        ("Epoch-Matched Static-RQ", run_epoch_matched_static_rq_arm),
        ("Monolithic Static-RQ", run_monolithic_static_rq_arm),
        ("Cut/Gen Portfolio", run_cut_gen_portfolio_arm),
    ):
        gen = _DeterministicTinyGenerator(subj_a)
        call_count = {"n": 0}
        milp_calls: List[Dict[str, Any]] = []

        def _clock_after_cutoff() -> float:
            call_count["n"] += 1
            # First call captures t_arm0 = 9000.0; all subsequent calls sit at 23.70s or 23.95s!
            return t_arm0 if call_count["n"] == 1 else (t_arm0 + late_learning_rel_sec)

        def _spy_milp(_inst: Any, **kwargs: Any) -> Tuple[TruthRecord, Dict[str, Any]]:
            milp_calls.append(dict(kwargs))
            dl = float(kwargs["deadline_monotonic"])
            # ONLY protected B_0 (is_restricted_domain=False, warmstart_x=None) may run here!
            rec = TruthRecord(
                instance_hash=inst.instance_hash,
                scenario_hash=inst.scenario_hash,
                solver_name="HiGHS",
                solver_version="test",
                status="time_limit",
                primal_value=130.0,
                dual_bound=120.0,
                mip_gap=10.0 / 130.0,
                feasibility_residual=0.0,
                integrality_residual=0.0,
                optimality_tolerance=1e-4,
                verification_cost=0.01,
                primal_solution=subj_a.copy(),
                warmstart_attempted=False,
                is_restricted_domain=False,
            )
            tel = {
                "observed_wall_sec": 0.01,
                "solver_run_sec": 0.01,
                "build_sec": 0.0,
                "warmstart_prep_sec": 0.0,
                "mip_node_count": 3,
                "achieved_primal_U": 130.0,
                "achieved_dual_L": 120.0,
                "actual_gap": 10.0 / 130.0,
                "bound_scope": "global",
                "incumbent_events": [[0.005, 130.0]],
                "domain_subject_ok": True,
                "primal_within_deadline": True,
                "primal_t_available_monotonic": dl - 0.5,
                "dual_t_available_monotonic": dl - 0.5,
                "terminated_within_deadline": True,
                "in_budget_proven_optimal": False,
                "t_cert_global_2pct_monotonic": None,
                "delivered_global_2pct_within_deadline": False,
            }
            return rec, tel

        with (
            patch(
                "src.rendezvous.tracka_dynamic_protocol.time.perf_counter",
                side_effect=_clock_after_cutoff,
            ),
            patch(
                "src.rendezvous.tracka_dynamic_protocol.solve_fixed_y_lp_completion",
                side_effect=AssertionError(
                    f"{arm_name} launched learning LPComp at {late_learning_rel_sec}s > 23.50s!"
                ),
            ),
            patch(
                "src.rendezvous.tracka_dynamic_protocol.solve_milp_with_discovery",
                side_effect=_spy_milp,
            ),
        ):
            out = runner(
                inst=inst,
                ctx=ctx,
                scorer=scorer,
                base_generator=gen,
                target_id=f"r6_cutoff_{late_learning_rel_sec}",
                archive_id="arch_0",
                base_seed=19,
                config=cfg,
            )

        # ZERO learning MILP calls! ONLY the single protected B_0 call ran!
        assert len(milp_calls) == 1, f"{arm_name} launched unexpected learning MILP calls: {milp_calls}"
        assert milp_calls[0]["warmstart_x"] is None, arm_name
        assert milp_calls[0]["is_restricted_domain"] is False, arm_name
        assert milp_calls[0]["time_limit"] == pytest.approx(6.0), arm_name
        expected_b0_dl = t_arm0 + late_learning_rel_sec + 6.0
        assert milp_calls[0]["deadline_monotonic"] == pytest.approx(expected_b0_dl), arm_name
        assert milp_calls[0]["deadline_monotonic"] <= t_arm0 + 30.0, arm_name

        # ZERO learning LP completions and ZERO online updates past cutoff!
        assert out["total_lp_completed"] == 0, arm_name
        if "update_events" in out:
            assert out["update_events"] == [], arm_name

        # Cutoff recorded cleanly at 23.50s (NEVER relaxed to 24.0s!), B_0 succeeded inside 30.0s!
        assert out["learning_work_cutoff_rel_sec"] == pytest.approx(23.50), arm_name
        assert out["b0_reservation_ok"] is True, arm_name
        assert out["budget_contract_failed"] is False, arm_name
        assert out["valid_30s_service_result"] is True, arm_name
        assert out["b0_start_rel_sec"] == pytest.approx(late_learning_rel_sec), arm_name
        assert out["b0_deadline_rel_sec"] == pytest.approx(late_learning_rel_sec + 6.0), arm_name
        assert out["J_out"] == pytest.approx(130.0), arm_name


def test_r5_2_exact_zero_tolerance_deadline_comparisons() -> None:
    """Codex Round-6 P1 fix: exact `<=` deadline checks with ZERO +1e-12 / +1e-9 slack."""
    from src.rendezvous.tracka_dynamic_protocol import (
        RegionBoundLedger,
        _censor_rel_time,
        _is_available_within_deadline,
        _mono_to_arm_rel,
        _run_protected_b0_branch,
    )

    arm_dl = 1030.0
    t_arm0 = 1000.0
    just_after_dl = math.nextafter(arm_dl, math.inf)
    assert _is_available_within_deadline(arm_dl, arm_dl) is True
    assert _is_available_within_deadline(just_after_dl, arm_dl) is False
    assert _mono_to_arm_rel(arm_dl, t_arm0, arm_dl, 30.0) == pytest.approx(30.0)
    assert _mono_to_arm_rel(just_after_dl, t_arm0, arm_dl, 30.0) == math.inf
    assert _censor_rel_time(30.0, 30.0) == pytest.approx(30.0)
    assert _censor_rel_time(math.nextafter(30.0, math.inf), 30.0) == math.inf

    # Protected B_0 reservation MUST fail even at 1 ULP past (arm_dl - 6.0)!
    inst = _make_small_cflp(60199)
    ctx = build_structured_context(inst)
    t_b0_1ulp_late = math.nextafter(arm_dl - 6.0, math.inf)
    with (
        patch(
            "src.rendezvous.tracka_dynamic_protocol.time.perf_counter",
            return_value=t_b0_1ulp_late,
        ),
        patch(
            "src.rendezvous.tracka_dynamic_protocol.solve_milp_with_discovery",
            side_effect=AssertionError("B_0 solver MUST NOT start when 1 ULP past reservation!"),
        ),
    ):
        b0 = _run_protected_b0_branch(
            inst=inst,
            ctx=ctx,
            b0_seed=5,
            b0_budget_sec=6.0,
            arm_deadline=arm_dl,
            t_arm0=t_arm0,
            horizon_sec=30.0,
            mip_rel_gap=1e-4,
            r_target=0.02,
            bound_ledger=RegionBoundLedger(),
            b0_epoch_tag=100,
        )
    assert b0["b0_reservation_ok"] is False
    assert b0["budget_contract_failed"] is True
    assert b0["valid_30s_service_result"] is False
    assert b0["b0_primal_solution"] is None
    assert b0["b0_primal_obj"] == math.inf


@pytest.mark.parametrize("late_learning_rel_sec", [22.20, 23.95])
def test_round7a_default_2p0s_teardown_buffer_symmetric_across_all_4_arms(
    late_learning_rel_sec: float,
) -> None:
    """Round-7A engineering amendment: default LEARNING_TEARDOWN_BUFFER_SEC = 2.00s (cutoff 22.00s)
    is symmetrically enforced across all 4 B_0-protected arms while preserving full 6.0s B_0."""
    from src.rendezvous.tracka_dynamic_protocol import LEARNING_TEARDOWN_BUFFER_SEC

    assert LEARNING_TEARDOWN_BUFFER_SEC == pytest.approx(2.00)
    cfg = DynamicProtocolConfig()
    assert cfg.total_horizon_sec == pytest.approx(30.0)
    assert cfg.learning_cap_sec == pytest.approx(24.0)
    assert cfg.b0_budget_sec == pytest.approx(6.0)
    assert cfg.teardown_buffer_sec == pytest.approx(2.00)

    t_arm0 = 9500.0
    cutoff = compute_learning_work_cutoff(
        t_arm0=t_arm0,
        learning_cap_sec=cfg.learning_cap_sec,
        teardown_buffer_sec=cfg.teardown_buffer_sec,
    )
    assert cutoff == pytest.approx(t_arm0 + 22.00)

    inst = _make_small_cflp(60209)
    ctx = build_structured_context(inst)
    subj_a, _ = _make_two_distinct_feasible_subjects(inst)
    scorer = FrozenScorerSpec(
        geometry_tag="YA",
        q_prob_bin=np.full(inst.n_fac, 0.5, dtype=np.float64),
        pairs=(),
        include_total=True,
        q_0=100.0,
    )

    for arm_name, runner in (
        ("Dynamic-RQ", run_dynamic_rq_arm),
        ("Epoch-Matched Static-RQ", run_epoch_matched_static_rq_arm),
        ("Monolithic Static-RQ", run_monolithic_static_rq_arm),
        ("Cut/Gen Portfolio", run_cut_gen_portfolio_arm),
    ):
        gen = _DeterministicTinyGenerator(subj_a)
        call_count = {"n": 0}
        milp_calls: List[Dict[str, Any]] = []

        def _clock_after_cutoff() -> float:
            call_count["n"] += 1
            return t_arm0 if call_count["n"] == 1 else (t_arm0 + late_learning_rel_sec)

        def _spy_milp(_inst: Any, **kwargs: Any) -> Tuple[TruthRecord, Dict[str, Any]]:
            milp_calls.append(dict(kwargs))
            dl = float(kwargs["deadline_monotonic"])
            rec = TruthRecord(
                instance_hash=inst.instance_hash,
                scenario_hash=inst.scenario_hash,
                solver_name="HiGHS",
                solver_version="test",
                status="time_limit",
                primal_value=130.0,
                dual_bound=120.0,
                mip_gap=10.0 / 130.0,
                feasibility_residual=0.0,
                integrality_residual=0.0,
                optimality_tolerance=1e-4,
                verification_cost=0.01,
                primal_solution=subj_a.copy(),
                warmstart_attempted=False,
                is_restricted_domain=False,
            )
            tel = {
                "observed_wall_sec": 0.01,
                "solver_run_sec": 0.01,
                "build_sec": 0.0,
                "warmstart_prep_sec": 0.0,
                "mip_node_count": 3,
                "achieved_primal_U": 130.0,
                "achieved_dual_L": 120.0,
                "actual_gap": 10.0 / 130.0,
                "bound_scope": "global",
                "incumbent_events": [[0.005, 130.0]],
                "domain_subject_ok": True,
                "primal_within_deadline": True,
                "primal_t_available_monotonic": dl - 0.5,
                "dual_t_available_monotonic": dl - 0.5,
                "terminated_within_deadline": True,
                "in_budget_proven_optimal": False,
                "t_cert_global_2pct_monotonic": None,
                "delivered_global_2pct_within_deadline": False,
            }
            return rec, tel

        with (
            patch(
                "src.rendezvous.tracka_dynamic_protocol.time.perf_counter",
                side_effect=_clock_after_cutoff,
            ),
            patch(
                "src.rendezvous.tracka_dynamic_protocol.solve_fixed_y_lp_completion",
                side_effect=AssertionError(
                    f"{arm_name} launched learning LPComp at {late_learning_rel_sec}s > 22.00s!"
                ),
            ),
            patch(
                "src.rendezvous.tracka_dynamic_protocol.solve_milp_with_discovery",
                side_effect=_spy_milp,
            ),
        ):
            out = runner(
                inst=inst,
                ctx=ctx,
                scorer=scorer,
                base_generator=gen,
                target_id=f"r7a_cutoff_{late_learning_rel_sec}",
                archive_id="arch_0",
                base_seed=23,
                config=cfg,
            )

        assert len(milp_calls) == 1, arm_name
        assert milp_calls[0]["is_restricted_domain"] is False, arm_name
        assert milp_calls[0]["time_limit"] == pytest.approx(6.0), arm_name
        assert out["learning_work_cutoff_rel_sec"] == pytest.approx(22.00), arm_name
        assert out["b0_reservation_ok"] is True, arm_name
        assert out["budget_contract_failed"] is False, arm_name
        assert out["valid_30s_service_result"] is True, arm_name
