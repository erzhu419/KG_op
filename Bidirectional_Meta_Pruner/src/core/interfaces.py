"""Frozen v1.2.1 mathematical & engineering interfaces for Bidirectional Meta-Pruner.

Enforces GPT-6 Pro Round-1 & Round-2 (v1.2.1) non-negotiable contracts:
- Non-colliding symbols: epsilon_opt, good_mass_retention, baseline_budget_share.
- Four separated risk accounts: delta_cut, beta_cal, delta_verify, delta_online/delta_ref.
- Explicit SamplingSemantics (never disguising projected/repaired/base samples as exact conditional).
- 4-state VerificationDecision + VerificationScope (NOT_CERTIFIED never authorizes hard cuts).
- 4-state DeploymentOutcome (separating false certification E_FC from uncertified override).
- Full TruthRecord with solver version, bounds, mip_gap, and feasibility/integrality residuals.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


class CutGeometry(str, Enum):
    BOX = "box"
    CONTINUOUS_POLYTOPE = "continuous_polytope"
    MIXED_INTEGER = "mixed_integer"
    UNION_OF_BOXES = "union_of_boxes"
    FULL_DOMAIN = "full_domain"


class ProtectedReferenceRule(str, Enum):
    POINT_EXACT = "point_exact"
    SET_EPSILON_NEAR_OPT = "set_epsilon_near_opt"
    POINT_ARCHIVE_REF = "point_archive_ref"


class SamplingSemantics(str, Enum):
    BASE_GENERATOR = "base_generator"
    EXACT_CONDITIONAL_REJECTION = "exact_conditional_rejection"
    PROJECTED_PUSHFORWARD = "projected_pushforward"
    REPAIRED_PUSHFORWARD = "repaired_pushforward"
    APPROXIMATE_CONDITIONAL_MCMC = "approximate_conditional_mcmc"
    BOX_UNIFORM = "box_uniform"
    APPROXIMATE_HIT_AND_RUN = "approximate_hit_and_run"


class VerificationDecision(str, Enum):
    VERIFIED_FEASIBLE = "VERIFIED_FEASIBLE"
    PROVEN_INFEASIBLE = "PROVEN_INFEASIBLE"
    NOT_CERTIFIED = "NOT_CERTIFIED"
    NUMERICAL_FAILURE = "NUMERICAL_FAILURE"


class ValidityKind(str, Enum):
    DETERMINISTIC = "deterministic"
    FINITE_SAMPLE = "finite_sample"
    MODEL_BASED = "model_based"


class VerificationScope(str, Enum):
    FULL_POINT = "full_point"
    BINARY_CONFIGURATION = "binary_configuration"
    REGION = "region"


class DeploymentOutcome(str, Enum):
    DEPLOY_CERTIFIED = "DEPLOY_CERTIFIED"
    DEPLOY_KNOWN_SAFE = "DEPLOY_KNOWN_SAFE"
    ABSTAIN = "ABSTAIN"
    DEPLOY_UNCERTIFIED_OVERRIDE = "DEPLOY_UNCERTIFIED_OVERRIDE"


class MetricAvailability(str, Enum):
    TRUE_OPTIMAL_SET = "true_optimal_set"
    CERTIFIED_EPSILON_OPTIMAL_SET = "certified_epsilon_optimal_set"
    REFERENCE_QUALITY_SET = "reference_quality_set"
    NOT_AVAILABLE = "not_available"


@dataclass(frozen=True)
class RiskAccounts:
    """Strictly separated risk budgets (v1.2.1 P0-2 / P0-5)."""

    delta_cut: float = 0.05
    beta_cal: Optional[float] = None  # Non-None only when PAC/RCPS tolerance interval is active
    delta_verify: float = 0.05
    delta_online: float = 0.0
    delta_ref: float = 0.0
    epsilon_opt: float = 0.0  # Near-optimality tolerance for set-level retention X_{epsilon_opt}
    baseline_budget_share: float = 0.25  # eta_B reserved for untouched Target-Only branch

    def __post_init__(self) -> None:
        if not (0.0 < self.delta_cut < 1.0):
            raise ValueError(f"delta_cut must be in (0,1), got {self.delta_cut}")
        if self.beta_cal is not None and not (0.0 < self.beta_cal < 1.0):
            raise ValueError(f"beta_cal must be in (0,1), got {self.beta_cal}")
        if not (0.0 <= self.delta_verify < 1.0):
            raise ValueError(f"delta_verify must be in [0,1), got {self.delta_verify}")
        if not (0.0 <= self.baseline_budget_share <= 1.0):
            raise ValueError(
                f"baseline_budget_share must be in [0,1], got {self.baseline_budget_share}"
            )
        if self.epsilon_opt < 0.0:
            raise ValueError(f"epsilon_opt must be >= 0, got {self.epsilon_opt}")


@dataclass
class CostBreakdown:
    """Full end-to-end cost accounting ledger (never omit repair/projection/retries)."""

    oracle_calls: int = 0
    verification_samples: int = 0
    wall_sec: float = 0.0
    generation_sec: float = 0.0
    projection_sec: float = 0.0
    repair_sec: float = 0.0
    subsolve_sec: float = 0.0
    verification_sec: float = 0.0
    offline_archive_sec: float = 0.0
    offline_fit_sec: float = 0.0
    offline_witness_sec: float = 0.0
    failed_retries: int = 0

    def add(self, other: "CostBreakdown") -> None:
        self.oracle_calls += other.oracle_calls
        self.verification_samples += other.verification_samples
        self.wall_sec += other.wall_sec
        self.generation_sec += other.generation_sec
        self.projection_sec += other.projection_sec
        self.repair_sec += other.repair_sec
        self.subsolve_sec += other.subsolve_sec
        self.verification_sec += other.verification_sec
        self.offline_archive_sec += other.offline_archive_sec
        self.offline_fit_sec += other.offline_fit_sec
        self.offline_witness_sec += other.offline_witness_sec
        self.failed_retries += other.failed_retries


@dataclass
class BudgetLedger:
    """Tracks total budget, branch allocations, and shared verification error budget."""

    total_budget: int
    baseline_budget_share: float
    delta_verify_total: float
    used_learning_budget: int = 0
    used_baseline_budget: int = 0
    spent_verify_risk: float = 0.0
    global_eval_count: int = 0
    costs: CostBreakdown = field(default_factory=CostBreakdown)

    @property
    def baseline_budget_cap(self) -> int:
        return int(np.floor(self.baseline_budget_share * self.total_budget))

    @property
    def learning_budget_cap(self) -> int:
        return self.total_budget - self.baseline_budget_cap

    def spend_verify_risk(self, delta_slot: float) -> None:
        if delta_slot < 0.0:
            raise ValueError("delta_slot must be non-negative")
        if self.spent_verify_risk + delta_slot > self.delta_verify_total + 1e-12:
            raise ValueError(
                f"Verification FWER budget exceeded: {self.spent_verify_risk + delta_slot:.6f} > {self.delta_verify_total:.6f}"
            )
        self.spent_verify_risk += delta_slot


@dataclass(frozen=True)
class StructuredContext:
    """Explicit variable-dimension & graph-capable context container (v1.2.1 §6.1)."""

    instance_id: str
    global_features: np.ndarray
    item_features: np.ndarray
    variable_types: np.ndarray  # array of 'bin' | 'cont', len = d_b + d_c
    bounds: Tuple[np.ndarray, np.ndarray]  # (lb, ub) each shape (d,)
    masks: Dict[str, np.ndarray] = field(default_factory=dict)
    edge_features_or_incidence: Optional[Any] = None
    semantic_coordinate_map: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(self.variable_types.shape[0])

    @property
    def bin_indices(self) -> np.ndarray:
        return np.flatnonzero(self.variable_types == "bin")

    @property
    def cont_indices(self) -> np.ndarray:
        return np.flatnonzero(self.variable_types == "cont")

    @property
    def d_bin(self) -> int:
        return int(self.bin_indices.size)

    @property
    def d_cont(self) -> int:
        return int(self.cont_indices.size)

    @property
    def instance_hash(self) -> str:
        val = self.metadata.get("instance_hash")
        if val is not None and str(val):
            return str(val)
        return f"ctx:{self.instance_id}"


@dataclass(frozen=True)
class ProjectionResult:
    x_proj: np.ndarray
    residual: float
    iterations: int
    status: str  # "exact" | "converged" | "max_iter" | "failed"
    wall_sec: float


@dataclass(frozen=True)
class RepairResult:
    solution: np.ndarray
    status: str  # "feasible" | "infeasible" | "failed"
    distance_moved: float
    objective_delta_bound: Optional[float]  # Explicitly distinct unit from distance_moved (P0-7)
    wall_sec: float


@dataclass(frozen=True)
class SampleResult:
    samples: np.ndarray  # shape (n, d)
    sampling_semantics: SamplingSemantics
    wall_sec: float
    accepted_ratio: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerificationResult:
    """4-state verification contract (v1.2.1 P0-5): NOT_CERTIFIED never authorizes hard cuts."""

    decision: VerificationDecision
    validity_kind: ValidityKind
    scope: VerificationScope
    objective_interval: Tuple[float, float]
    risk_level: float
    sample_count: int
    certificate_id: str
    cost_ledger: CostBreakdown = field(default_factory=CostBreakdown)
    metadata: Dict[str, Any] = field(default_factory=dict)

    instance_hash: Optional[str] = None
    subject_payload: Optional[np.ndarray] = None
    subject_region: Optional[Any] = None

    def authorizes_hard_exclusion(
        self,
        target_scope: VerificationScope,
        *,
        target_instance_hash: Optional[str] = None,
        target_subject: Optional[np.ndarray] = None,
        region_contains_fn: Optional[Callable[..., bool]] = None,
        bin_indices: Optional[np.ndarray] = None,
    ) -> bool:
        if (
            self.decision != VerificationDecision.PROVEN_INFEASIBLE
            or self.validity_kind != ValidityKind.DETERMINISTIC
        ):
            return False
        if (
            not self.instance_hash
            or not target_instance_hash
            or self.instance_hash != target_instance_hash
        ):
            return False
        if self.scope == VerificationScope.REGION:
            return bool(
                region_contains_fn is not None
                and self.subject_region is not None
                and target_subject is not None
                and region_contains_fn(self.subject_region, target_scope, target_subject)
            )
        if self.scope == VerificationScope.FULL_POINT and target_scope != VerificationScope.FULL_POINT:
            return False
        if self.scope == VerificationScope.BINARY_CONFIGURATION and target_scope not in (
            VerificationScope.BINARY_CONFIGURATION,
            VerificationScope.FULL_POINT,
        ):
            return False
        if self.subject_payload is None or target_subject is None:
            return False
        source = np.asarray(self.subject_payload, dtype=float).ravel()
        target = np.asarray(target_subject, dtype=float).ravel()
        if (
            self.scope == VerificationScope.BINARY_CONFIGURATION
            and target_scope == VerificationScope.FULL_POINT
        ):
            if bin_indices is not None:
                b_idx = np.asarray(bin_indices, dtype=int).ravel()
                if b_idx.size != source.size or int(np.max(b_idx, initial=-1)) >= target.size:
                    return False
                target = target[b_idx]
            else:
                if target.size < source.size:
                    return False
                target = target[: source.size]
        return (
            source.shape == target.shape
            and bool(np.all(np.isfinite(source)))
            and bool(np.all(np.isfinite(target)))
            and bool(np.array_equal(source, target))
        )


@dataclass(frozen=True)
class DeploymentResult:
    outcome: DeploymentOutcome
    solution: Optional[np.ndarray]
    objective_estimate: float
    verified_certificate_id: Optional[str]
    branch_source: str  # "learning" | "baseline_b0" | "fallback_sq"


@dataclass(frozen=True)
class TruthRecord:
    """Full solver audit record for Track A / S ground truth (never drop tolerances or status)."""

    instance_hash: str
    scenario_hash: str
    solver_name: str
    solver_version: str
    status: str  # "optimal" | "time_limit" | "infeasible" | "unknown"
    primal_value: float
    dual_bound: float
    mip_gap: float
    feasibility_residual: float
    integrality_residual: float
    optimality_tolerance: float
    verification_cost: float
    primal_solution: Optional[np.ndarray] = None
    warmstart_attempted: bool = False
    warmstart_accepted: Optional[bool] = None
    warmstart_improved: Optional[bool] = None
    is_restricted_domain: bool = False  # True => dual_bound is ONLY for restricted subproblem!


class CutDomain(ABC):
    """Explicit geometric cut domain reporting exact sampling semantics and costs."""

    geometry: CutGeometry
    protected_reference_rule: ProtectedReferenceRule
    sampling_semantics: SamplingSemantics

    @abstractmethod
    def contains(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        """Return True iff x lies within the explicit domain up to tol."""

    @abstractmethod
    def project_continuous(self, x: np.ndarray) -> ProjectionResult:
        """Project continuous coordinates onto the domain, reporting residual, iterations, and time."""

    @abstractmethod
    def sample(self, n: int, rng: np.random.Generator) -> SampleResult:
        """Draw n samples with honest SamplingSemantics (never mislabel pushforward as uniform)."""

    @abstractmethod
    def repair_discrete(
        self, x: np.ndarray, budget: float = 1.0
    ) -> RepairResult:
        """Repair binary/discrete components to respect allowed sets B_j(C)."""

    @abstractmethod
    def export_solver_constraints(self) -> Dict[str, Any]:
        """Export explicit bounds, binary allowed sets, and linear inequalities for MILP/LP solvers."""

    @abstractmethod
    def log_volume_and_fixing(self) -> Dict[str, float]:
        """Return diagnostic log-volume ratio (continuous) and binary fixing fraction."""


class StalagmiteModel(ABC):
    """Unified interface for L1, L2-Analytic (direct Conditional GMM), and L2-Neural (CPU CFM)."""

    name: str

    @abstractmethod
    def fit(
        self,
        contexts: List[StructuredContext],
        solutions: List[np.ndarray],
        encode_fn: Optional[Callable[[StructuredContext, np.ndarray], np.ndarray]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> CostBreakdown:
        """Fit conditional solution generator on training archive only (never touch calibration set)."""

    @abstractmethod
    def sample(
        self,
        context: StructuredContext,
        n: int,
        rng: np.random.Generator,
        cut_domain: Optional[CutDomain] = None,
        mode: str = "base",
        decode_fn: Optional[Callable[[StructuredContext, np.ndarray, np.random.Generator], np.ndarray]] = None,
        repair_fn: Optional[Callable[[StructuredContext, np.ndarray, float], RepairResult]] = None,
    ) -> SampleResult:
        """Generate candidates with explicit SamplingSemantics."""

    @abstractmethod
    def update_online(
        self,
        context: StructuredContext,
        verified_solutions: List[np.ndarray],
        objectives: List[float],
    ) -> Dict[str, float]:
        """Online update from verified target feedback; returns diagnostics (effective_n, collapse)."""
