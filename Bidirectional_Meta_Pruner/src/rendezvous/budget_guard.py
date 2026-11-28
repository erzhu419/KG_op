"""Budget protection, shared FWER ledger, global exploration, and cost-ratio contracts.

Implements v1.2.1 Theorem 2' §3.2, Theorem 3' §4.3, and Theorem 4' §5.1–5.2:
- Untouched independent Target-Only branch with reserved budget B_0 = floor(eta_B * B)
  and learning branch budget B - B_0.
- Shared verification FWER error budget sum_{b,j} delta_{b,j} <= delta_verify across BOTH branches.
- True global exploration kernel Q_k(A | F_{k-1}) >= e_k nu(A) with sum_k e_k = inf where
  global draws actually enter evaluation (incrementing ledger.global_eval_count) + explicit
  zero-measure manifold / assumption_not_applicable audit (P0-7).
- 4-state DeploymentOutcome selection and deterministic-scoped B_0 pathwise guarantee (P0-5/P0-6).
- Exact expected online cost ratio, rejection-sampling dual condition (P0-3), and
  p_R in {0, 1} hit-count boundary handling (P0-7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.core.interfaces import (
    BudgetLedger,
    CostBreakdown,
    DeploymentOutcome,
    DeploymentResult,
    RepairResult,
    RiskAccounts,
    ValidityKind,
    VerificationDecision,
    VerificationResult,
)


@dataclass(frozen=True)
class EvaluatedCandidate:
    """Immutable record of an evaluated candidate in either learning or baseline_b0 branch."""

    x: np.ndarray
    objective: float
    branch: str  # "learning" | "baseline_b0"
    verification: VerificationResult
    is_global_draw: bool = False
    acquisition_score: Optional[float] = None


def compute_hit_count(p_r: float, beta: float = 0.05) -> float:
    """Compute independent trial count N_hit(p_R, beta) for failure probability <= beta (P0-7).

    Explicit boundary handling for valid probabilities p_R in [0, 1]:
    - p_R == 1.0 -> 1
    - p_R == 0.0 -> math.inf
    - 0 < p_R < 1 -> ceil(log(beta) / log(1 - p_R))
    Rejects invalid probabilities outside [0, 1].
    """
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must be in (0, 1), got {beta}")
    val = float(p_r)
    if math.isnan(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"p_r must be in [0, 1], got {p_r}")
    if val == 1.0:
        return 1
    if val == 0.0:
        return math.inf
    raw = math.ceil(math.log(float(beta)) / math.log1p(-val))
    return int(max(1, raw))


def check_rejection_speedup(
    rho: float, kappa: float, c_g: float, c_v: float
) -> Dict[str, Any]:
    """Check P0-3 necessary and sufficient conditions for ideal rejection-sampling speedup.

    Under c_R = c_G / rho and c_{V|R} = c_V:
    E[T_cond] / E[T_gen] = (c_G + rho * c_V) / (kappa * (c_G + c_V)) < 1
    iff kappa > rho AND c_V / c_G > (1 - kappa) / (kappa - rho).
    """
    r_val = float(rho)
    k_val = float(kappa)
    cg_val = float(c_g)
    cv_val = float(c_v)
    if not (0.0 <= r_val <= 1.0) or not (0.0 <= k_val <= 1.0):
        raise ValueError(f"rho and kappa must be in [0, 1], got rho={rho}, kappa={kappa}")
    if cg_val < 0.0 or cv_val < 0.0:
        raise ValueError(f"Costs must be non-negative, got c_g={c_g}, c_v={c_v}")

    concentration_ok = k_val > r_val
    threshold = ((1.0 - k_val) / (k_val - r_val)) if concentration_ok else math.inf

    if cg_val == 0.0:
        cv_over_cg = math.inf if cv_val > 0.0 else 0.0
    else:
        cv_over_cg = cv_val / cg_val

    strict_speedup = bool(concentration_ok and (cv_over_cg > threshold))
    if k_val <= 0.0 or (cg_val + cv_val) <= 0.0:
        ideal_ratio = math.inf
    else:
        ideal_ratio = (cg_val + r_val * cv_val) / (k_val * (cg_val + cv_val))

    return {
        "concentration_gain": concentration_ok,
        "required_cv_cg_threshold": threshold,
        "actual_cv_cg_ratio": cv_over_cg,
        "strict_speedup": strict_speedup,
        "ideal_rejection_cost_ratio": ideal_ratio,
    }


def compute_cost_ratio_metrics(
    p: float,
    rho: float,
    kappa: float,
    c_g: float,
    c_r: Optional[float] = None,
    c_v_bar: float = 1.0,
    c_v_bar_r: Optional[float] = None,
    beta: float = 0.05,
) -> Dict[str, Any]:
    """Compute Proposition 2' expected online cost ratio, rejection conditions, and hit counts.

    Parameters
    ----------
    p:
        Base good-set probability Q(A_epsilon).
    rho:
        Region probability mass Q(R).
    kappa:
        Good-mass retention Q(A_epsilon cap R) / Q(A_epsilon) in [0, 1].
    c_g:
        Per-draw generation cost under Q(.|C).
    c_r:
        Per-accepted-draw cost under Q(.|C, x in R); defaults to ideal rejection c_g / rho.
    c_v_bar:
        Mean verification cost under base generator Q(.|C).
    c_v_bar_r:
        Mean verification cost conditional on R; defaults to c_v_bar.
    beta:
        Target miss probability for N_hit(p_R, beta).
    """
    p_val = float(p)
    r_val = float(rho)
    k_val = float(kappa)
    cg_val = float(c_g)
    cv_val = float(c_v_bar)
    if not (0.0 <= p_val <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {p}")
    if not (0.0 <= r_val <= 1.0):
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    if not (0.0 <= k_val <= 1.0):
        raise ValueError(f"kappa must be in [0, 1], got {kappa}")
    if cg_val < 0.0 or cv_val < 0.0:
        raise ValueError("Generation and verification costs must be >= 0")

    eff_cv_r = cv_val if c_v_bar_r is None else float(c_v_bar_r)
    if eff_cv_r < 0.0:
        raise ValueError(f"c_v_bar_r must be >= 0, got {c_v_bar_r}")

    if c_r is None:
        eff_cr = (cg_val / r_val) if r_val > 0.0 else math.inf
    else:
        eff_cr = float(c_r)
        if eff_cr < 0.0:
            raise ValueError(f"c_r must be >= 0, got {c_r}")

    if (k_val * p_val) > r_val:
        raise ValueError(
            f"Incoherent probabilities: kappa * p = {k_val * p_val:.12g} > rho = {r_val:.12g} "
            f"(Q(A_eps cap R) cannot exceed Q(R))."
        )

    hit_base = compute_hit_count(p_val, beta=beta)
    exp_trials_base = math.inf if p_val <= 0.0 else (1.0 / p_val)

    # Zero-measure region Q(R) == 0: conditional distribution Q(.|R) is undefined!
    if r_val <= 0.0:
        return {
            "p_base": p_val,
            "rho": r_val,
            "kappa": k_val,
            "conditioning_defined": False,
            "probability_coherent": True,
            "p_r": None,
            "p_r_raw": None,
            "expected_trials_base": exp_trials_base,
            "expected_trials_conditional": math.inf,
            "hit_count_base": hit_base,
            "hit_count_conditional": math.inf,
            "expected_cost_ratio": math.inf,
            "rejection_concentration_ok": False,
            "rejection_cv_cg_threshold": math.inf,
            "rejection_strict_speedup": False,
            "ideal_rejection_cost_ratio": math.inf,
        }

    p_r_raw = 0.0 if (k_val == 0.0 or p_val == 0.0) else min(1.0, (k_val * p_val) / r_val)
    hit_cond = compute_hit_count(p_r_raw, beta=beta)
    exp_trials_cond = (
        math.inf
        if (k_val <= 0.0 or p_val <= 0.0)
        else (r_val / (k_val * p_val))
    )

    denom = k_val * (cg_val + cv_val)
    if k_val <= 0.0 or denom <= 0.0:
        expected_cost_ratio = math.inf
    elif math.isinf(eff_cr):
        expected_cost_ratio = math.inf
    else:
        expected_cost_ratio = (r_val * (eff_cr + eff_cv_r)) / denom

    rej = check_rejection_speedup(rho=r_val, kappa=k_val, c_g=cg_val, c_v=cv_val)

    return {
        "p_base": p_val,
        "rho": r_val,
        "kappa": k_val,
        "conditioning_defined": True,
        "probability_coherent": True,
        "p_r": p_r_raw,
        "p_r_raw": p_r_raw,
        "expected_trials_base": exp_trials_base,
        "expected_trials_conditional": exp_trials_cond,
        "hit_count_base": hit_base,
        "hit_count_conditional": hit_cond,
        "expected_cost_ratio": expected_cost_ratio,
        "rejection_concentration_ok": rej["concentration_gain"],
        "rejection_cv_cg_threshold": rej["required_cv_cg_threshold"],
        "rejection_strict_speedup": rej["strict_speedup"],
        "ideal_rejection_cost_ratio": rej["ideal_rejection_cost_ratio"],
    }


@dataclass
class BudgetGuard:
    """Enforces B_0 baseline isolation, shared delta_verify FWER, and global exploration."""

    total_budget: int
    risk_accounts: RiskAccounts
    objective_is_deterministic: bool = True
    exploration_floor: float = 0.10
    exploration_scale: float = 0.50
    exploration_power: float = 0.50

    def __post_init__(self) -> None:
        if self.total_budget < 0:
            raise ValueError(f"total_budget must be >= 0, got {self.total_budget}")
        if not (0.0 <= self.exploration_floor <= 1.0):
            raise ValueError(
                f"exploration_floor must be in [0, 1], got {self.exploration_floor}"
            )
        if self.exploration_scale < 0.0 or self.exploration_power < 0.0:
            raise ValueError("exploration_scale and exploration_power must be >= 0")
        if self.exploration_floor == 0.0 and (
            self.exploration_scale == 0.0 or self.exploration_power > 1.0
        ):
            raise ValueError(
                "Global exploration schedule must satisfy sum_{k>=1} e_k = +inf "
                "(either exploration_floor > 0 or exploration_scale > 0 with power <= 1.0)"
            )

        self.ledger = BudgetLedger(
            total_budget=int(self.total_budget),
            baseline_budget_share=float(self.risk_accounts.baseline_budget_share),
            delta_verify_total=float(self.risk_accounts.delta_verify),
        )
        self.learning_candidates: List[EvaluatedCandidate] = []
        self.baseline_candidates: List[EvaluatedCandidate] = []
        self.spent_verify_by_branch: Dict[str, float] = {
            "learning": 0.0,
            "baseline_b0": 0.0,
        }
        self._preallocated_risk_balance: Dict[str, float] = {
            "learning": 0.0,
            "baseline_b0": 0.0,
        }

    @property
    def remaining_learning_budget(self) -> int:
        return self.ledger.learning_budget_cap - self.ledger.used_learning_budget

    @property
    def remaining_baseline_budget(self) -> int:
        return self.ledger.baseline_budget_cap - self.ledger.used_baseline_budget

    @property
    def remaining_verify_risk(self) -> float:
        return max(0.0, self.ledger.delta_verify_total - self.ledger.spent_verify_risk)

    def exploration_probability(self, step_k: int) -> float:
        """Compute global exploration weight e_k in (0, 1] satisfying sum_k e_k = +inf."""
        if step_k < 1:
            raise ValueError(f"step_k must be >= 1, got {step_k}")
        decay_term = (
            self.exploration_scale / (float(step_k) ** self.exploration_power)
            if self.exploration_scale > 0.0
            else 0.0
        )
        return float(min(1.0, max(self.exploration_floor, decay_term)))

    @staticmethod
    def check_global_reachability(
        *,
        has_zero_measure_equality_manifold: bool = False,
        has_feasible_kernel: bool = False,
        has_feasible_repair: bool = False,
        good_set_support_verified: bool = False,
    ) -> Dict[str, Any]:
        """Audit Theorem 4' §5.1 global reachability precondition nu(A_epsilon) > 0 (P0-7)."""
        zero_measure_unmitigated = bool(
            has_zero_measure_equality_manifold
            and not (has_feasible_kernel or has_feasible_repair)
        )
        if zero_measure_unmitigated:
            positive: Optional[bool] = False
            reason = "zero_measure_manifold_without_feasible_kernel_or_repair"
        elif good_set_support_verified:
            positive = True
            reason = "positive_good_set_support_verified"
        else:
            positive = None
            reason = (
                "feasible_support_supplied_good_set_mass_unverified"
                if (has_feasible_kernel or has_feasible_repair)
                else "good_set_support_unverified"
            )
        return {
            "reachability_valid": positive,
            "assumption_not_applicable": zero_measure_unmitigated,
            "nu_positive": positive,
            "nu_good_set_positive": positive,
            "feasible_kernel_supplied": bool(has_feasible_kernel),
            "feasible_repair_supplied": bool(has_feasible_repair),
            "reason": reason,
        }

    def allocate_verify_risk(self, branch: str, delta_slot: float) -> float:
        """Spend delta_slot from the SINGLE shared delta_verify FWER ledger across branches."""
        if branch not in ("learning", "baseline_b0"):
            raise ValueError(f"Unknown branch={branch!r}")
        slot = float(delta_slot)
        if not math.isfinite(slot) or slot <= 0.0:
            raise ValueError(f"delta_slot must be finite and > 0, got {delta_slot}")
        self.ledger.spend_verify_risk(slot)
        self.spent_verify_by_branch[branch] += slot
        self._preallocated_risk_balance[branch] += slot
        return slot

    def draw_learning_candidate(
        self,
        step_k: int,
        local_draw_fn: Callable[[np.random.Generator], np.ndarray],
        global_draw_fn: Callable[[np.random.Generator], np.ndarray],
        rng: np.random.Generator,
        repair_fn: Optional[Callable[[np.ndarray], RepairResult]] = None,
    ) -> Tuple[np.ndarray, bool, Optional[RepairResult], CostBreakdown]:
        """Sample from mixture Q_k >= e_k * nu (ensuring global draws reach evaluation)."""
        cost = CostBreakdown()
        e_k = self.exploration_probability(step_k)
        is_global = bool(float(rng.uniform(0.0, 1.0)) < e_k)

        t0 = time.perf_counter()
        raw_x = (
            np.asarray(global_draw_fn(rng), dtype=float).copy()
            if is_global
            else np.asarray(local_draw_fn(rng), dtype=float).copy()
        )
        cost.generation_sec += time.perf_counter() - t0

        rep_res: Optional[RepairResult] = None
        final_x = raw_x
        if repair_fn is not None:
            rep_res = repair_fn(raw_x)
            cost.repair_sec += rep_res.wall_sec
            if rep_res.status == "feasible":
                final_x = np.asarray(rep_res.solution, dtype=float).copy()
            else:
                cost.failed_retries += 1

        return final_x, is_global, rep_res, cost

    def record_evaluation(
        self,
        branch: str,
        x: np.ndarray,
        objective: float,
        verification: VerificationResult,
        *,
        is_global_draw: bool = False,
        acquisition_score: Optional[float] = None,
        extra_cost: Optional[CostBreakdown] = None,
        preallocated_risk_slot: Optional[float] = None,
    ) -> EvaluatedCandidate:
        """Record an actual candidate evaluation, enforcing branch caps and non-bypassable shared FWER.

        Every non-deterministic VerificationResult MUST carry a finite strictly positive
        `risk_level > 0` accounted against the shared `delta_verify` FWER ledger (either
        spent here or consumed from a verified prior `allocate_verify_risk` balance).
        """
        # Validate branch, budget cap, AND verification risk atomically BEFORE mutating any ledger state!
        if branch == "learning":
            if self.ledger.used_learning_budget >= self.ledger.learning_budget_cap:
                raise RuntimeError(
                    f"Learning branch budget cap {self.ledger.learning_budget_cap} exceeded"
                )
        elif branch == "baseline_b0":
            if self.ledger.used_baseline_budget >= self.ledger.baseline_budget_cap:
                raise RuntimeError(
                    f"Baseline B_0 branch budget cap {self.ledger.baseline_budget_cap} exceeded"
                )
        else:
            raise ValueError(f"Unknown branch={branch!r}")

        risk_val = 0.0
        use_preallocated = False
        pre_slot = 0.0
        if verification.validity_kind != ValidityKind.DETERMINISTIC:
            risk_val = float(verification.risk_level)
            if not math.isfinite(risk_val) or risk_val <= 0.0:
                raise ValueError(
                    "P0-5 violation: non-deterministic verification requires finite strictly positive "
                    f"risk_level > 0, got {verification.risk_level!r}"
                )
            if preallocated_risk_slot is not None:
                pre_slot = float(preallocated_risk_slot)
                if not math.isfinite(pre_slot) or pre_slot <= 0.0 or pre_slot < risk_val:
                    raise ValueError(
                        f"preallocated_risk_slot ({pre_slot}) must be > 0 and >= verification risk_level ({risk_val})"
                    )
                if self._preallocated_risk_balance[branch] < pre_slot:
                    raise ValueError(
                        f"Branch {branch!r} has insufficient preallocated risk balance "
                        f"({self._preallocated_risk_balance[branch]:.12g} < {pre_slot:.12g})"
                    )
                use_preallocated = True
            else:
                if self.ledger.spent_verify_risk + risk_val > self.ledger.delta_verify_total + 1e-12:
                    raise ValueError(
                        f"Verification FWER budget exceeded: "
                        f"{self.ledger.spent_verify_risk + risk_val:.12g} > {self.ledger.delta_verify_total:.12g}"
                    )

        # Commit validated state updates atomically
        if branch == "learning":
            self.ledger.used_learning_budget += 1
        else:
            self.ledger.used_baseline_budget += 1

        if verification.validity_kind != ValidityKind.DETERMINISTIC:
            if use_preallocated:
                self._preallocated_risk_balance[branch] = max(
                    0.0, self._preallocated_risk_balance[branch] - pre_slot
                )
            else:
                self.allocate_verify_risk(branch, risk_val)
                self._preallocated_risk_balance[branch] = max(
                    0.0, self._preallocated_risk_balance[branch] - risk_val
                )

        if is_global_draw:
            self.ledger.global_eval_count += 1

        if verification.cost_ledger.oracle_calls <= 0:
            self.ledger.costs.oracle_calls += 1
        self.ledger.costs.add(verification.cost_ledger)
        if extra_cost is not None:
            self.ledger.costs.add(extra_cost)

        rec = EvaluatedCandidate(
            x=np.asarray(x, dtype=float).copy(),
            objective=float(objective),
            branch=branch,
            verification=verification,
            is_global_draw=bool(is_global_draw),
            acquisition_score=acquisition_score,
        )
        if branch == "learning":
            self.learning_candidates.append(rec)
        else:
            self.baseline_candidates.append(rec)
        return rec

    def best_certified_in_branch(self, branch: str) -> Optional[EvaluatedCandidate]:
        """Return lowest-objective VERIFIED_FEASIBLE candidate in the specified branch."""
        pool = (
            self.learning_candidates
            if branch == "learning"
            else self.baseline_candidates
        )
        certified = [
            c
            for c in pool
            if c.verification.decision == VerificationDecision.VERIFIED_FEASIBLE
            and math.isfinite(c.objective)
        ]
        if not certified:
            return None
        return min(certified, key=lambda c: c.objective)

    def select_deployment_outcome(
        self,
        *,
        known_safe_solution: Optional[np.ndarray] = None,
        known_safe_objective: float = math.inf,
        known_safe_certificate_id: str = "known_safe_status_quo",
        allow_uncertified_override: bool = False,
        override_solution: Optional[np.ndarray] = None,
        override_objective: float = math.inf,
        override_branch_source: str = "fallback_sq",
    ) -> DeploymentResult:
        """Select terminal deployment outcome across all 4 DeploymentOutcome states (P0-5).

        1. DEPLOY_CERTIFIED: best VERIFIED_FEASIBLE candidate across learning & baseline_b0
           (tie-breaking deterministically in favor of baseline_b0).
        2. DEPLOY_KNOWN_SAFE: no candidate certified, known-safe status quo anchor available.
        3. DEPLOY_UNCERTIFIED_OVERRIDE: no certified or known-safe candidate, operational
           override explicitly requested (certificate_id=None, separated from E_FC).
        4. ABSTAIN: no certified or known-safe candidate and override disallowed.
        """
        best_base = self.best_certified_in_branch("baseline_b0")
        best_learn = self.best_certified_in_branch("learning")

        chosen: Optional[EvaluatedCandidate] = None
        if best_base is not None and best_learn is not None:
            # Deterministic tie-break in favor of baseline_b0 preserves J(x_out) <= J(x_base)
            chosen = (
                best_learn
                if best_learn.objective < best_base.objective - 1e-15
                else best_base
            )
        elif best_base is not None:
            chosen = best_base
        elif best_learn is not None:
            chosen = best_learn

        if chosen is not None:
            return DeploymentResult(
                outcome=DeploymentOutcome.DEPLOY_CERTIFIED,
                solution=chosen.x.copy(),
                objective_estimate=chosen.objective,
                verified_certificate_id=chosen.verification.certificate_id,
                branch_source=chosen.branch,
            )

        if known_safe_solution is not None:
            return DeploymentResult(
                outcome=DeploymentOutcome.DEPLOY_KNOWN_SAFE,
                solution=np.asarray(known_safe_solution, dtype=float).copy(),
                objective_estimate=float(known_safe_objective),
                verified_certificate_id=known_safe_certificate_id,
                branch_source="fallback_sq",
            )

        if allow_uncertified_override:
            sol_copy = (
                np.asarray(override_solution, dtype=float).copy()
                if override_solution is not None
                else None
            )
            return DeploymentResult(
                outcome=DeploymentOutcome.DEPLOY_UNCERTIFIED_OVERRIDE,
                solution=sol_copy,
                objective_estimate=float(override_objective),
                verified_certificate_id=None,
                branch_source=override_branch_source,
            )

        return DeploymentResult(
            outcome=DeploymentOutcome.ABSTAIN,
            solution=None,
            objective_estimate=math.inf,
            verified_certificate_id=None,
            branch_source="fallback_sq",
        )

    def verify_b0_pathwise_protection(
        self, deployment: DeploymentResult, tol: float = 1e-12
    ) -> Dict[str, Any]:
        """Audit Theorem 4' §5.2 deterministic pathwise guarantee J(x_out(B)) <= J(x_base(B_0)).

        Explicitly scoped to deterministic accurate objectives (P0-6): when objectives are
        noisy sample means, refuses to claim a pathwise true-J inequality.
        """
        if not self.objective_is_deterministic:
            return {
                "guarantee_applicable": False,
                "holds": None,
                "reason": "noisy_objective_mean_selection_does_not_guarantee_pathwise_true_J",
            }

        best_base = self.best_certified_in_branch("baseline_b0")
        if best_base is None:
            return {
                "guarantee_applicable": True,
                "holds": True,
                "baseline_certified_found": False,
                "output_objective": deployment.objective_estimate,
                "baseline_b0_objective": math.inf,
                "reason": "baseline_b0_had_no_certified_solution_trivial_upper_bound",
            }

        holds = (
            deployment.outcome == DeploymentOutcome.DEPLOY_CERTIFIED
            and deployment.objective_estimate <= best_base.objective + tol
        )
        return {
            "guarantee_applicable": True,
            "holds": bool(holds),
            "baseline_certified_found": True,
            "output_objective": deployment.objective_estimate,
            "baseline_b0_objective": best_base.objective,
            "improvement_over_b0": best_base.objective - deployment.objective_estimate,
        }
