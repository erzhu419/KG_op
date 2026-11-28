"""Minimal Phase 0 Bidirectional Meta-Pruner orchestrator (v1.2.1).

Unites:
- CutDomain & MonotoneRegionTracker (frozen R_meta^(0) + zero-cost monotone widening
  + 4-state hard exclusion guard),
- Optional StalagmiteModel or proposal callable (recording exact SamplingSemantics),
- BudgetGuard (isolated B_0 Target-Only branch + shared delta_verify FWER ledger +
  true global exploration kernel Q_k >= e_k * nu),
- Default soft-ranking certification backoff (never hard-deleting boundary optima
  unless certification_mode='hard_inner_shrinkage' is explicitly requested),
- Complete CostBreakdown accounting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.core.config import spawn_rngs
from src.core.interfaces import (
    BudgetLedger,
    CostBreakdown,
    CutDomain,
    DeploymentResult,
    RepairResult,
    RiskAccounts,
    SamplingSemantics,
    StalagmiteModel,
    StructuredContext,
    VerificationDecision,
    VerificationResult,
    VerificationScope,
)
from src.stalactite.explicit_cuts import FullDomainCut
from src.stalactite.monotone_relaxation import MonotoneRegionTracker
from .budget_guard import BudgetGuard, EvaluatedCandidate


@dataclass
class BidirectionalRunResult:
    """Complete audit bundle returned by BidirectionalLoop.run()."""

    deployment: DeploymentResult
    ledger: BudgetLedger
    region_tracker: MonotoneRegionTracker
    best_learning_solution: Optional[np.ndarray]
    best_learning_objective: float
    best_baseline_solution: Optional[np.ndarray]
    best_baseline_objective: float
    b0_protection_audit: Dict[str, Any]
    reachability_audit: Dict[str, Any]
    sampling_semantics_trace: List[SamplingSemantics] = field(default_factory=list)
    learning_history: List[EvaluatedCandidate] = field(default_factory=list)
    baseline_history: List[EvaluatedCandidate] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class BidirectionalLoop:
    """Phase 0 orchestrator enforcing v1.2.1 contracts across branches and cut domains."""

    VALID_CERTIFICATION_MODES = ("soft_ranking", "hard_inner_shrinkage")

    def __init__(
        self,
        context: StructuredContext,
        initial_cut_domain: CutDomain,
        risk_accounts: RiskAccounts,
        total_budget: int,
        evaluate_and_verify_fn: Callable[
            [StructuredContext, np.ndarray, str, float], Tuple[float, VerificationResult]
        ],
        *,
        initial_q_hat: float = float(np.inf),
        stalagmite: Optional[StalagmiteModel] = None,
        stalagmite_mode: str = "base",
        local_proposal_fn: Optional[
            Callable[[CutDomain, np.random.Generator], Tuple[np.ndarray, SamplingSemantics, float]]
        ] = None,
        global_kernel_fn: Optional[
            Callable[[StructuredContext, np.random.Generator], np.ndarray]
        ] = None,
        global_sampling_semantics: Optional[SamplingSemantics] = None,
        repair_fn: Optional[Callable[[StructuredContext, np.ndarray], RepairResult]] = None,
        has_zero_measure_equality_manifold: bool = False,
        objective_is_deterministic: bool = True,
        certification_mode: str = "soft_ranking",
        soft_cert_margin_fn: Optional[Callable[[np.ndarray], float]] = None,
        soft_cert_weight: float = 0.10,
        hard_inner_admissible_fn: Optional[Callable[[np.ndarray], bool]] = None,
        exploration_floor: float = 0.15,
        exploration_scale: float = 0.50,
        exploration_power: float = 0.50,
        mismatch_widen_patience: Optional[int] = None,
        widen_factor: float = 1.5,
    ) -> None:
        if certification_mode not in self.VALID_CERTIFICATION_MODES:
            raise ValueError(
                f"certification_mode must be in {self.VALID_CERTIFICATION_MODES}, "
                f"got {certification_mode!r}"
            )
        if certification_mode == "hard_inner_shrinkage" and hard_inner_admissible_fn is None:
            raise ValueError(
                "hard_inner_admissible_fn must be provided when certification_mode='hard_inner_shrinkage'"
            )

        self.context = context
        self.risk_accounts = risk_accounts
        self.total_budget = int(total_budget)
        self.evaluate_and_verify_fn = evaluate_and_verify_fn
        self.stalagmite = stalagmite
        self.stalagmite_mode = stalagmite_mode
        self.local_proposal_fn = local_proposal_fn
        self.global_kernel_fn = global_kernel_fn
        self.global_sampling_semantics = (
            global_sampling_semantics
            if global_sampling_semantics is not None
            else (
                SamplingSemantics.BASE_GENERATOR
                if global_kernel_fn is not None
                else SamplingSemantics.BOX_UNIFORM
            )
        )
        self.repair_fn = repair_fn
        self.has_zero_measure_equality_manifold = bool(has_zero_measure_equality_manifold)
        self.objective_is_deterministic = bool(objective_is_deterministic)
        self.certification_mode = certification_mode
        self.soft_cert_margin_fn = soft_cert_margin_fn
        self.soft_cert_weight = float(soft_cert_weight)
        self.hard_inner_admissible_fn = hard_inner_admissible_fn
        self.mismatch_widen_patience = mismatch_widen_patience
        self.widen_factor = float(widen_factor)

        self.full_domain = FullDomainCut(
            context,
            protected_reference_rule=initial_cut_domain.protected_reference_rule,
        )
        self.region_tracker = MonotoneRegionTracker(
            initial_domain=initial_cut_domain,
            initial_q_hat=initial_q_hat,
        )
        self.budget_guard = BudgetGuard(
            total_budget=self.total_budget,
            risk_accounts=self.risk_accounts,
            objective_is_deterministic=self.objective_is_deterministic,
            exploration_floor=exploration_floor,
            exploration_scale=exploration_scale,
            exploration_power=exploration_power,
        )

    def _draw_local_from_domain(
        self, domain: CutDomain, rng: np.random.Generator
    ) -> Tuple[np.ndarray, SamplingSemantics, CostBreakdown, Dict[str, Any]]:
        cost = CostBreakdown()
        if self.local_proposal_fn is not None:
            x, sem, gen_sec = self.local_proposal_fn(domain, rng)
            cost.generation_sec += float(gen_sec)
            return np.asarray(x, dtype=float), sem, cost, {"source": "local_proposal_fn"}

        failed_meta: Optional[Dict[str, Any]] = None
        if self.stalagmite is not None:
            sr = self.stalagmite.sample(
                context=self.context,
                n=1,
                rng=rng,
                cut_domain=domain,
                mode=self.stalagmite_mode,
            )
            cost.generation_sec += sr.wall_sec
            if sr.samples.shape[0] > 0:
                return sr.samples[0].copy(), sr.sampling_semantics, cost, dict(sr.metadata)
            cost.failed_retries += 1
            failed_meta = dict(sr.metadata)

        sr_dom = domain.sample(1, rng)
        cost.generation_sec += sr_dom.wall_sec
        merged_meta = dict(sr_dom.metadata)
        if failed_meta is not None:
            merged_meta["stalagmite_empty_fallback"] = True
            merged_meta["stalagmite_failed_metadata"] = failed_meta
            if "n_failed_projections" in failed_meta:
                merged_meta["n_failed_projections"] = int(
                    merged_meta.get("n_failed_projections", 0)
                ) + int(failed_meta["n_failed_projections"])
            if "projection_receipts" in failed_meta:
                merged_meta["projection_receipts"] = list(
                    failed_meta["projection_receipts"]
                ) + list(merged_meta.get("projection_receipts", []))
            if failed_meta.get("all_in_domain") is False:
                merged_meta["all_in_domain"] = False
            if failed_meta.get("rejection_exhausted") is True:
                merged_meta["rejection_exhausted"] = True
        return sr_dom.samples[0].copy(), sr_dom.sampling_semantics, cost, merged_meta

    def _draw_global(self, rng: np.random.Generator) -> np.ndarray:
        if self.global_kernel_fn is not None:
            return np.asarray(self.global_kernel_fn(self.context, rng), dtype=float)
        return self.full_domain.sample(1, rng).samples[0].copy()

    def run(
        self,
        seed: int = 0,
        *,
        known_safe_solution: Optional[np.ndarray] = None,
        known_safe_objective: float = math.inf,
        allow_uncertified_override: bool = False,
        override_solution: Optional[np.ndarray] = None,
        override_objective: float = math.inf,
    ) -> BidirectionalRunResult:
        """Execute independent B_0 baseline branch + coupled learning branch."""
        t_run_start = time.perf_counter()
        rng_baseline, rng_learning = spawn_rngs(seed, 2)

        reachability = self.budget_guard.check_global_reachability(
            has_zero_measure_equality_manifold=self.has_zero_measure_equality_manifold,
            has_feasible_kernel=(self.global_kernel_fn is not None),
            has_feasible_repair=(self.repair_fn is not None),
        )

        # Shared verification FWER budget divided equally across at most total_budget slots
        per_eval_delta_slot = (
            self.risk_accounts.delta_verify / float(max(1, self.total_budget))
            if self.risk_accounts.delta_verify > 0.0
            else 0.0
        )

        semantics_trace: List[SamplingSemantics] = []
        sampling_metadata_trace: List[Dict[str, Any]] = []
        hard_shrink_filtered_count = 0
        global_draws_filtered_by_hard_shrinkage = 0

        # ------------------------------------------------------------------
        # 1. Independent untouched Target-Only baseline branch (budget B_0)
        # ------------------------------------------------------------------
        b0_cap = self.budget_guard.ledger.baseline_budget_cap
        for _ in range(b0_cap):
            step_cost = CostBreakdown()
            sr = self.full_domain.sample(1, rng_baseline)
            step_cost.generation_sec += sr.wall_sec
            cand_x = sr.samples[0].copy()
            if self.repair_fn is not None:
                rep = self.repair_fn(self.context, cand_x)
                step_cost.repair_sec += rep.wall_sec
                if rep.status == "feasible":
                    cand_x = rep.solution.copy()
                else:
                    step_cost.failed_retries += 1

            if (
                self.certification_mode == "hard_inner_shrinkage"
                and self.hard_inner_admissible_fn is not None
                and not self.hard_inner_admissible_fn(cand_x)
            ):
                hard_shrink_filtered_count += 1
                pr = self.full_domain.project_continuous(cand_x)
                step_cost.projection_sec += pr.wall_sec

            obj_val, ver_res = self.evaluate_and_verify_fn(
                self.context, cand_x, "baseline_b0", per_eval_delta_slot
            )
            self.budget_guard.record_evaluation(
                branch="baseline_b0",
                x=cand_x,
                objective=obj_val,
                verification=ver_res,
                is_global_draw=False,
                extra_cost=step_cost,
            )

        # ------------------------------------------------------------------
        # 2. Learning branch (budget B - B_0) with global kernel & tracker
        # ------------------------------------------------------------------
        learn_cap = self.budget_guard.ledger.learning_budget_cap
        stagnation_steps = 0
        best_learn_so_far = math.inf
        verified_learn_x: List[np.ndarray] = []
        verified_learn_obj: List[float] = []

        for step_idx in range(1, learn_cap + 1):
            active_domain = self.region_tracker.current_domain
            holder_sem: List[SamplingSemantics] = []
            holder_meta: List[Dict[str, Any]] = []
            holder_gen_cost = CostBreakdown()

            def _loc_fn(r: np.random.Generator) -> np.ndarray:
                x_loc, sem_loc, c_loc, m_loc = self._draw_local_from_domain(active_domain, r)
                holder_sem.append(sem_loc)
                holder_meta.append(m_loc)
                holder_gen_cost.add(c_loc)
                return x_loc

            cand_x, is_global, rep_res, draw_cost = self.budget_guard.draw_learning_candidate(
                step_k=step_idx,
                local_draw_fn=_loc_fn,
                global_draw_fn=self._draw_global,
                rng=rng_learning,
                repair_fn=(
                    (lambda z: self.repair_fn(self.context, z))
                    if self.repair_fn is not None
                    else None
                ),
            )
            holder_gen_cost.generation_sec = 0.0
            draw_cost.add(holder_gen_cost)
            step_meta = {"step": step_idx, "is_global": is_global}
            if not is_global and holder_meta:
                step_meta.update(holder_meta[-1])
            sampling_metadata_trace.append(step_meta)
            raw_sem = (
                self.global_sampling_semantics
                if is_global
                else (holder_sem[-1] if holder_sem else active_domain.sampling_semantics)
            )
            sem_used = (
                SamplingSemantics.REPAIRED_PUSHFORWARD
                if (rep_res is not None and rep_res.status == "feasible")
                else raw_sem
            )

            # In explicit hard_inner_shrinkage mode ONLY, reject/back off boundary candidates
            if (
                self.certification_mode == "hard_inner_shrinkage"
                and self.hard_inner_admissible_fn is not None
                and not self.hard_inner_admissible_fn(cand_x)
            ):
                hard_shrink_filtered_count += 1
                was_global = is_global
                # Redraw up to 16 times inside inner-shrunk admissible set
                for _ in range(16):
                    alt = active_domain.sample(1, rng_learning)
                    draw_cost.generation_sec += alt.wall_sec
                    alt_x = alt.samples[0].copy()
                    alt_repaired = False
                    if self.repair_fn is not None:
                        alt_rep = self.repair_fn(self.context, alt_x)
                        draw_cost.repair_sec += alt_rep.wall_sec
                        if alt_rep.status == "feasible":
                            alt_x = alt_rep.solution.copy()
                            alt_repaired = True
                    if self.hard_inner_admissible_fn(alt_x):
                        cand_x = alt_x
                        if was_global:
                            # Never overstate global exploration when replaced by restricted-domain redraw
                            is_global = False
                            global_draws_filtered_by_hard_shrinkage += 1
                        if alt_repaired:
                            sem_used = SamplingSemantics.REPAIRED_PUSHFORWARD
                        elif alt.sampling_semantics in (
                            SamplingSemantics.BOX_UNIFORM,
                            SamplingSemantics.BASE_GENERATOR,
                        ):
                            sem_used = SamplingSemantics.EXACT_CONDITIONAL_REJECTION
                        else:
                            sem_used = alt.sampling_semantics
                        break
                    draw_cost.failed_retries += 1

            # Record semantics of the FINAL evaluated candidate (after repair and any redraw)
            semantics_trace.append(sem_used)

            obj_val, ver_res = self.evaluate_and_verify_fn(
                self.context, cand_x, "learning", per_eval_delta_slot
            )

            # Soft-ranking score keeps boundary candidates alive while ranking pass margin softly
            acq_score = -float(obj_val)
            if (
                self.certification_mode == "soft_ranking"
                and self.soft_cert_margin_fn is not None
            ):
                acq_score += self.soft_cert_weight * float(
                    self.soft_cert_margin_fn(cand_x)
                )

            self.budget_guard.record_evaluation(
                branch="learning",
                x=cand_x,
                objective=obj_val,
                verification=ver_res,
                is_global_draw=is_global,
                acquisition_score=acq_score,
                extra_cost=draw_cost,
            )

            # Hard exclusion guard: NOT_CERTIFIED is automatically rejected here!
            if ver_res.decision in (
                VerificationDecision.PROVEN_INFEASIBLE,
                VerificationDecision.NOT_CERTIFIED,
                VerificationDecision.NUMERICAL_FAILURE,
            ):
                self.region_tracker.try_add_hard_exclusion(
                    ver_res,
                    target_scope=VerificationScope.FULL_POINT,
                    excluded_point_or_pattern=cand_x,
                )

            if ver_res.decision == VerificationDecision.VERIFIED_FEASIBLE:
                verified_learn_x.append(cand_x.copy())
                verified_learn_obj.append(float(obj_val))
                if obj_val < best_learn_so_far - 1e-12:
                    best_learn_so_far = float(obj_val)
                    stagnation_steps = 0
                else:
                    stagnation_steps += 1
            else:
                stagnation_steps += 1

            # Optional monotone mismatch widening (zero extra delta_cut!)
            if (
                self.mismatch_widen_patience is not None
                and stagnation_steps >= self.mismatch_widen_patience
                and math.isfinite(self.region_tracker.current_q_hat)
            ):
                self.region_tracker.widen_threshold(
                    self.region_tracker.current_q_hat * self.widen_factor,
                    reason="stagnation_monotone_widen",
                )
                stagnation_steps = 0

        if self.stalagmite is not None and len(verified_learn_x) > 0:
            self.stalagmite.update_online(
                self.context, verified_learn_x, verified_learn_obj
            )

        deployment = self.budget_guard.select_deployment_outcome(
            known_safe_solution=known_safe_solution,
            known_safe_objective=known_safe_objective,
            allow_uncertified_override=allow_uncertified_override,
            override_solution=override_solution,
            override_objective=override_objective,
        )
        b0_audit = self.budget_guard.verify_b0_pathwise_protection(deployment)

        best_learn_rec = self.budget_guard.best_certified_in_branch("learning")
        best_base_rec = self.budget_guard.best_certified_in_branch("baseline_b0")
        self.budget_guard.ledger.costs.wall_sec = time.perf_counter() - t_run_start

        if global_draws_filtered_by_hard_shrinkage > 0:
            reachability = dict(reachability)
            reachability["reachability_valid"] = False
            reachability["global_draws_filtered_by_hard_shrinkage"] = (
                global_draws_filtered_by_hard_shrinkage
            )
            reachability["reason"] = "global_draws_replaced_by_hard_inner_shrinkage"

        n_failed_projections_total = int(
            sum(int(m.get("n_failed_projections", 0)) for m in sampling_metadata_trace)
        )
        all_in_domain_flags = [
            bool(m["all_in_domain"]) for m in sampling_metadata_trace if "all_in_domain" in m
        ]
        all_in_domain_every_step: Optional[bool] = (
            all(all_in_domain_flags) if all_in_domain_flags else None
        )
        rejection_exhausted_steps = int(
            sum(1 for m in sampling_metadata_trace if m.get("rejection_exhausted") is True)
        )
        projection_receipts_all: List[Dict[str, Any]] = []
        for m in sampling_metadata_trace:
            for rec in m.get("projection_receipts", []):
                projection_receipts_all.append({"step": m.get("step"), **rec})

        return BidirectionalRunResult(
            deployment=deployment,
            ledger=self.budget_guard.ledger,
            region_tracker=self.region_tracker,
            best_learning_solution=(
                best_learn_rec.x.copy() if best_learn_rec is not None else None
            ),
            best_learning_objective=(
                best_learn_rec.objective if best_learn_rec is not None else math.inf
            ),
            best_baseline_solution=(
                best_base_rec.x.copy() if best_base_rec is not None else None
            ),
            best_baseline_objective=(
                best_base_rec.objective if best_base_rec is not None else math.inf
            ),
            b0_protection_audit=b0_audit,
            reachability_audit=reachability,
            sampling_semantics_trace=semantics_trace,
            learning_history=list(self.budget_guard.learning_candidates),
            baseline_history=list(self.budget_guard.baseline_candidates),
            metadata={
                "certification_mode": self.certification_mode,
                "hard_shrink_filtered_count": hard_shrink_filtered_count,
                "global_draws_filtered_by_hard_shrinkage": global_draws_filtered_by_hard_shrinkage,
                "monotone_expansion_count": self.region_tracker.expansion_count,
                "extra_delta_cut_spent": self.region_tracker.extra_delta_cut_spent,
                "n_failed_projections_total": n_failed_projections_total,
                "all_in_domain_every_step": all_in_domain_every_step,
                "rejection_exhausted_steps": rejection_exhausted_steps,
                "projection_receipts": projection_receipts_all,
                "sampling_metadata_trace": sampling_metadata_trace,
            },
        )
