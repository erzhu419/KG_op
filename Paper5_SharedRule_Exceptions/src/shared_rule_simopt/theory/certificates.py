"""Small, reproducible checks of the Phase 0 proofs and their information rights."""

from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_FLOOR, localcontext
from fractions import Fraction
from math import atanh, ceil, exp, inf, isfinite, log, log1p, nextafter
from random import Random
from statistics import fmean
from typing import Sequence

import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta

from shared_rule_simopt.contracts.rule_contract import Number, exact_number
from shared_rule_simopt.discovery.two_stage_solver import TwoStageExceptionSolver


def clopper_pearson_upper(k: int, n: int, error: float = 0.05) -> float:
    """One-sided (1 - error) upper limit for k events in n independent roots."""
    if type(k) is not int or type(n) is not int or n < 1 or not 0 <= k <= n:
        raise ValueError("Require integer counts 0 <= k <= n with n positive")
    if not 0 < error < 1:
        raise ValueError("The tail probability must lie in (0, 1)")
    return 1.0 if k == n else float(beta.isf(error, k + 1, n - k))


def binary_kl(delta: float) -> float:
    """Information in one flipped binary observation of mean magnitude delta."""
    if not 0 < delta <= 0.5:
        raise ValueError("Require 0 < delta <= 1/2")
    return 2 * delta * atanh(delta)


def chord_growth(delta: float) -> float:
    """Worst conditional log growth in the favorable inspection direction."""
    return (binary_kl(delta) + log1p(-delta**2)) / 2


def grouped_lower_bound(M: int, r: int, x: float, delta: float) -> float:
    """Minimize the grouped Bayes lower bound over scaled sampling spend."""
    if type(M) is not int or M < 1 or type(r) is not int or not 0 <= r <= M:
        raise ValueError("Require integer 0 <= r <= M and M positive")
    if not isfinite(x) or x < 0:
        raise ValueError("Require finite nonnegative exposure ratio")
    kappa = binary_kl(delta) / delta**2
    t = kappa * x * r / M**2
    return x * r / (4 * M) if t <= 1 else M * (1 + log(t)) / (4 * kappa)


def correctness_kl(error: float) -> float:
    if not 0 < error < 0.5:
        raise ValueError("Uniform decision error must be in (0, 1/2)")
    return (1 - 2 * error) * (log1p(-error) - log(error))


@dataclass(frozen=True)
class FiniteCertificate:
    M: int
    n0: int
    n1: int
    clean: float
    cap: float
    one_flip_lower: float
    robust: float
    uniform_lower: float


def _opposites(M: int, r: int) -> TwoStageExceptionSolver:
    return TwoStageExceptionSolver(
        ((1,) * M, (-1,) * M), delta=0.20, r=r, x=M**3, alpha_f=0.05
    )


def finite_certificate(M: int = 64) -> FiniteCertificate:
    """Section 4.1 at x=M^3. Round the clean budget upward to cents."""
    clean, robust = _opposites(M, 0), _opposites(M, 1)
    x, d = clean.x, clean.delta
    D = binary_kl(d)
    cap = ceil(100 * clean.plan.staged_bound) / 100
    lower = x / M * max(0, 0.5 * exp(-(D / d**2) * cap / M) - cap / x)
    return FiniteCertificate(
        M, clean.plan.fit_blocks, robust.plan.fit_blocks, clean.plan.staged_bound,
        cap, lower, robust.plan.staged_bound, M * correctness_kl(0.05) / D,
    )


def sensitivity_table() -> tuple[FiniteCertificate, ...]:
    return tuple(finite_certificate(M) for M in (16, 32, 64, 128))


@dataclass(frozen=True)
class SanityPanel:
    amplitude: float
    paths_per_case: int
    clean_risk: float
    one_flip_risk: float
    clean_blocks: tuple[int, ...]
    one_flip_blocks: tuple[int, ...]
    clean_errors: tuple[int, ...]
    one_flip_errors: tuple[int, ...]


def stochastic_sanity(amplitude: float = 0.5) -> SanityPanel:
    """Four paired, seeded unit traces per case, without error-rate inference.

    Y equals +/- amplitude with mean delta * theta[j]. Both worlds run the
    same exception-aware policy. Use independent routing and observation RNGs.
    """
    solver = _opposites(64, 1)
    if not solver.delta <= amplitude <= 1:
        raise ValueError("The two-point law must have delta <= amplitude <= 1")
    paths = 4

    def trace(theta: tuple[int, ...], i: int) -> tuple[int, int]:
        responses = Random(20261217 + 100 + i)

        def observe(j: int) -> float:
            p = (1 + solver.delta * theta[j] / amplitude) / 2
            return amplitude if responses.random() < p else -amplitude

        result = solver.solve(observe, rng=Random(20261217 + i))
        return result.blocks, sum(a != t for a, t in zip(result.actions, theta))

    def case(first: int) -> tuple[float, tuple[int, ...], tuple[int, ...]]:
        theta = (first,) + (1,) * (solver.M - 1)
        blocks, errors = zip(*(trace(theta, i) for i in range(paths)))
        risk = solver.delta**2 * fmean(blocks) + solver.x / solver.M * fmean(errors)
        return risk, blocks, errors

    clean, n0, e0 = case(1)
    flip, n1, e1 = case(-1)
    return SanityPanel(amplitude, paths, clean, flip, n0, n1, e0, e1)


@dataclass(frozen=True)
class InformationBound:
    feasible: bool
    certified_lower_bound: float
    allocation: tuple[float, ...] | None
    dual_weights: tuple[Fraction, ...] | None
    primal_estimate: float

    @property
    def cost(self) -> float:
        """The public information bound for existing callers."""
        return self.certified_lower_bound

    @property
    def duality_gap(self) -> float | None:
        """Absolute numerical discrepancy. The primal estimate is approximate."""
        if not self.feasible:
            return None
        return abs(self.primal_estimate - self.certified_lower_bound)


def _exact(value: Number | np.generic) -> Fraction:
    return exact_number(value.item() if isinstance(value, np.generic) else value)


def _kl_lower(error: float) -> Fraction:
    """Enclose kl(1-error, error) from below for the supplied error."""
    p = _exact(error)
    odds = (1 - p) / p
    with localcontext(Context(prec=80, rounding=ROUND_FLOOR)):
        odds_lo = Decimal(odds.numerator) / Decimal(odds.denominator)
        if odds_lo <= 1:
            return Fraction(0)
        # Decimal.ln uses correctly rounded half-even even in a floor context.
        # Its predecessor bounds the true logarithm of the rounded-down odds.
        log_lo = odds_lo.ln().next_minus()
    return (1 - 2 * p) * Fraction(log_lo)


def _certify_dual(
    costs: Sequence[float],
    matrix: Sequence[Sequence[float]],
    dual: Sequence[float],
    error: float,
) -> tuple[tuple[Fraction, ...], float]:
    """Rescale against the original inputs before rounding the bound down."""
    clean = tuple(max(Fraction(0), _exact(y)) for y in dual)
    ratios = [
        sum(y * _exact(row[u]) for y, row in zip(clean, matrix)) / _exact(c)
        for u, c in enumerate(costs)
    ]
    scale = max(1, max(ratios))
    weights = tuple(y / scale for y in clean)
    bound = _kl_lower(error) * sum(weights)
    display = float(bound)
    if display > bound:
        display = nextafter(display, 0.0)
    return weights, display


def solve_information_lp(
    costs: Sequence[float],
    kl_by_alternative: Sequence[Sequence[float]],
    error: float = 0.05,
) -> InformationBound:
    """Minimize expected experiment cost given joint, directed KL per block.

    Each row represents one decision-changing alternative and each column one
    experiment. This finite LP assumes strictly positive costs and finite KL.
    Only the exactly feasible dual supplies the certified lower bound. The
    primal allocation and its objective are numerical diagnostics.
    """
    target = correctness_kl(error)
    c = np.asarray(costs, dtype=float)
    D = np.asarray(kl_by_alternative, dtype=float)
    if c.ndim != 1 or not c.size or not np.isfinite(c).all() or np.any(c <= 0):
        raise ValueError("Require a vector of positive finite costs")
    if D.ndim != 2 or not D.shape[0] or D.shape[1] != c.size:
        raise ValueError("Require one KL column per cost and at least one alternative")
    if not np.isfinite(D).all() or np.any(D < 0):
        raise ValueError("Require finite nonnegative joint KL entries")
    # Nonnegative entries and unbounded counts imply infeasibility exactly
    # when a whole row is zero. Normalize so small KL does not look like zero
    # to the solver. One scaled unit purchases target / scale experiments.
    peak = D.max(axis=1)
    if np.any(peak == 0):
        if any(all(_exact(v) == 0 for v in row) for row in kl_by_alternative):
            return InformationBound(False, inf, None, None, inf)
        raise ArithmeticError("A positive KL row underflowed in the LP solver")
    scale = peak.min()
    result = linprog(c, A_ub=-D / peak[:, None], b_ub=-scale / peak,
                     bounds=(0, None), method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    counts = result.x * (target / scale)
    dual = -result.ineqlin.marginals / peak
    primal = float(c @ counts)
    if (not isfinite(primal) or np.any(counts < 0) or not np.isfinite(dual).all()
            or np.any(D @ counts < target * (1 - 1e-8))):
        raise ArithmeticError("LP solution failed the numerical primal or finiteness check")
    weights, lower = _certify_dual(costs, kl_by_alternative, dual, error)
    return InformationBound(True, lower, tuple(map(float, counts)), weights, primal)


@dataclass(frozen=True)
class CoupledExample:
    singles: InformationBound
    coupled: InformationBound
    joint_blocks: int
    achievable_cost: float


def coupled_diagnostic_example() -> CoupledExample:
    """One public joint experiment supplies all 32 independent binary signs."""
    M, d, error, price = 32, 0.2, 0.05, 1.5
    # Rows for one-coordinate flips imply all multiple-flip constraints by
    # additivity of directed KL under this explicitly independent product law.
    singles = binary_kl(d) * np.eye(M)
    joint = np.column_stack((singles, singles.sum(axis=1)))
    n = ceil(2 * log(M / error) / d**2)
    return CoupledExample(
        solve_information_lp([1] * M, singles, error),
        solve_information_lp([1] * M + [price], joint, error),
        n, price * n,
    )


@dataclass(frozen=True)
class CorrelatedExample:
    counterfactual_gaps: tuple[float, float]
    information: InformationBound


def correlated_cost_example() -> CorrelatedExample:
    """Only the factual components (U, 2U) are observable, U a fair bit."""
    support = ((0, 0), (1, 2))
    p = q = (0.5, 0.5)
    factual_cost = sum(mass * sum(pair) for mass, pair in zip(p, support))
    # Unobserved policy costs are deterministic 1 and 2 in the two worlds.
    gaps = (1 - factual_cost, 2 - factual_cost)
    kl = sum(a * log(a / b) for a, b in zip(p, q))
    return CorrelatedExample(gaps, solve_information_lp([1], [[kl]]))


if __name__ == "__main__":
    for row in sensitivity_table():
        if row.M == 64 and not (
            (row.n0, row.n1) == (624, 665) and row.clean <= row.cap == 25.96
            and row.one_flip_lower > 899.49 and row.robust < 754.39
            and round(row.uniform_lower, 2) == 2091.42
        ):
            raise ArithmeticError("Section 4.1 finite separation check failed")
        print(row)
    for scale in (0.5, 1.0):
        print(stochastic_sanity(scale))
    example = coupled_diagnostic_example()
    print("Single LP, coupled LP, achievable cost",
          example.singles.cost, example.coupled.cost, example.achievable_cost)
    print(correlated_cost_example())
