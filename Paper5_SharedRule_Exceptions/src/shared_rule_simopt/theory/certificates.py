"""Reproducible analytical checks of the proofs and their information rights."""

from dataclasses import dataclass
from decimal import MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction
from math import atanh, ceil, exp, inf, isfinite, log, log1p, nextafter
from numbers import Integral
from operator import index
from random import Random
from statistics import fmean
from struct import pack, unpack
from typing import Sequence

import numpy as np

from shared_rule_simopt.contracts.rule_contract import Number, exact_number
from shared_rule_simopt.discovery._bounds import ceil_scaled_log, log_interval, upper_float
from shared_rule_simopt.discovery.two_stage_solver import (
    DirectBinaryMinimax,
    TwoStageExceptionSolver,
    TwoStageGapTilt,
    gap_tilt_economic_plan,
)
from shared_rule_simopt.theory._binary_risks import (
    BinaryRisk, _binary_risk, _integer_exit, _pooled_risk, _short_fit_m16,
)


def _binomial_tail_reached(p: float, k: int, n: int, alpha: Fraction) -> bool:
    """Check P_p(X <= k) <= alpha exactly, summing the shorter tail."""
    m, d = p.as_integer_ratio()
    v = d - m
    reflect = n - k - 1 < k
    if reflect:
        m, v, k, alpha = v, m, n - k - 1, 1 - alpha
    # Horner evaluation of sum_{j<=k} binom(n,j) m^j v^(n-j).
    coefficient = total = 1
    for j in range(1, k + 1):
        coefficient = coefficient * (n - j + 1) * m // j
        total = total * v + coefficient
    lhs = total * v**(n - k) * alpha.denominator
    rhs = alpha.numerator * d**n
    return lhs >= rhs if reflect else lhs <= rhs


def clopper_pearson_upper(
    k: int, n: int, error: Number = 0.05, *, alpha: Number | None = None
) -> float:
    """Least binary64 upper endpoint for k events in n independent roots.

    The historical third argument is the one-sided tail probability. The
    inverse beta function supplies a guess only. Integer arithmetic certifies
    both the endpoint and the failure of its predecessor.
    """
    from scipy.special import betainccinv, betaincinv

    if type(k) is not int or type(n) is not int or n < 1 or not 0 <= k <= n:
        raise ValueError("Require integer counts 0 <= k <= n with n positive")
    if alpha is not None and error != 0.05:
        raise ValueError("Supply only one tail probability")
    alpha = exact_number(error if alpha is None else alpha)
    if not 0 < alpha < 1:
        raise ValueError("The tail probability must lie in (0, 1)")
    if k == n:
        return 1.0
    complement = 1 - alpha
    if k == n - 1:
        ctx = Context(prec=100, rounding=ROUND_CEILING, Emin=MIN_EMIN, Emax=MAX_EMAX)
        q = ctx.divide(complement.numerator, complement.denominator)
        # Decimal ln and exp round to nearest regardless of rounding mode.
        exponent = ctx.divide(ctx.next_plus(ctx.ln(q)), n)
        guess = float(ctx.next_plus(ctx.exp(exponent)))
    elif float(min(alpha, complement)) == 0:
        # An underflowed beta tail can still have a large interior quantile.
        guess = 0.0
    elif alpha > complement:
        guess = float(betaincinv(k + 1, n - k, float(complement)))
    else:
        guess = float(betainccinv(k + 1, n - k, float(alpha)))

    # Positive binary64 bit patterns are ordered even through subnormals.
    # Bracket a numerical guess in exponentially increasing ULP steps.
    # On underflow bisect the whole interval. Zero fails and one passes.
    def bits(p: float) -> int:
        return unpack(">Q", pack(">d", p))[0]

    def value(i: int) -> float:
        return unpack(">d", pack(">Q", i))[0]

    lo, hi = 0, bits(1.0)
    if 0 < guess < 1:
        probe, step = bits(guess), 1
        while lo < probe < hi:
            if _binomial_tail_reached(value(probe), k, n, alpha):
                hi = probe
                probe -= step
            else:
                lo = probe
                probe += step
            step *= 2
    elif guess == 1 and not _binomial_tail_reached(value(hi - 1), k, n, alpha):
        return 1.0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _binomial_tail_reached(value(mid), k, n, alpha):
            hi = mid
        else:
            lo = mid
    return value(hi)


def binary_kl(delta: Number) -> float:
    """Information in one flipped binary observation of mean magnitude delta."""
    delta = exact_number(delta)
    if not 0 < delta <= 0.5:
        raise ValueError("Require 0 < delta <= 1/2")
    return 2 * delta * atanh(delta)


def chord_growth(delta: Number) -> float:
    """Worst conditional log growth in the favorable inspection direction."""
    delta = exact_number(delta)
    return (binary_kl(delta) + log1p(-delta**2)) / 2


def linear_bet_drift_enclosure(delta: Number, mu: Number, precision: int = 100) -> dict:
    """Enclose both log drifts and the critical absolute mean for binary signs."""
    d, mu = exact_number(delta), exact_number(mu)
    if not 0 < d < 1 or not -1 <= mu <= 1:
        raise ValueError("Require 0 < delta < 1 and -1 <= mu <= 1")
    if type(precision) is not int or precision < 1:
        raise ValueError("Require positive integer precision")
    ratio = (1 + d) / (1 - d)
    ell_lo, ell_hi = log_interval(ratio, precision)
    while ell_lo <= 0:
        # At low precision the lower endpoint of the ratio can round to one.
        precision *= 2
        ell_lo, ell_hi = log_interval(ratio, precision)
    base_lo, base_hi = log_interval(1 - d**2, precision)
    # Twice each drift is log(1-d^2) +/- mu * log((1+d)/(1-d)).
    lo, hi = sorted((mu * ell_lo, mu * ell_hi))
    plus = ((base_lo + lo) / 2, (base_hi + hi) / 2)
    minus = ((base_lo - hi) / 2, (base_hi - lo) / 2)
    return dict(log_drift_plus=plus, log_drift_minus=minus,
                delta_crit=(-base_hi / ell_hi, -base_lo / ell_lo),
                both_barriers_negative_drift=plus[1] < 0 and minus[1] < 0)


def grouped_lower_bound(M: int, r: int, x: Number, delta: Number) -> float:
    """Minimize the grouped Bayes lower bound over scaled sampling spend."""
    if type(M) is not int or M < 1 or type(r) is not int or not 0 <= r <= M:
        raise ValueError("Require integer 0 <= r <= M and M positive")
    x, delta = exact_number(x), exact_number(delta)
    if x < 0:
        raise ValueError("Require finite nonnegative exposure ratio")
    kappa = binary_kl(delta) / delta**2
    t = kappa * x * r / M**2
    return float(x * r / (4 * M)) if t <= 1 else M * (1 + log(t)) / (4 * kappa)


def correctness_kl(error: Number) -> float:
    error = exact_number(error)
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
    M = index(M)
    return TwoStageExceptionSolver(
        ((1,) * M, (-1,) * M), delta=0.20, r=r, x=M**3, alpha_f=0.05
    )


def finite_certificate(M: int = 64) -> FiniteCertificate:
    """Section 4.1 at x=M^3. Round the clean budget upward to cents."""
    clean, robust = _opposites(M, 0), _opposites(M, 1)
    M, x, d = clean.M, clean.x, clean.delta
    D = binary_kl(d)
    cap = ceil(100 * (d**2 * clean.plan.fit_blocks + x / (1 + x))) / 100
    lower = x / M * max(0.0, 0.5 * exp(-(D / d**2) * cap / M) - cap / x)
    return FiniteCertificate(
        M, clean.plan.fit_blocks, robust.plan.fit_blocks, clean.plan.staged_bound,
        cap, lower, robust.plan.staged_bound, M * correctness_kl(0.05) / D,
    )


def sensitivity_table() -> tuple[FiniteCertificate, ...]:
    return tuple(finite_certificate(M) for M in (16, 32, 64, 128))


@dataclass(frozen=True)
class DirectBinaryCertificate:
    h: int
    v_loc_exact: Fraction

    @property
    def v_loc_decimal(self) -> Decimal:
        value = self.v_loc_exact
        return Context(prec=100).divide(value.numerator, value.denominator)

    @property
    def v_loc(self) -> float:
        return float(self.v_loc_exact)


def direct_binary_minimax_certificate(M: int, delta: Number, x: Number) -> DirectBinaryCertificate:
    """Exact enumeration, including the independent fair-sign option at h=0."""
    policy = DirectBinaryMinimax(M, delta, x)
    return DirectBinaryCertificate(policy.h, policy.v_loc_exact)


def _economic_inputs(M: int, delta: Number, x: Number) -> tuple[int, Fraction, Fraction]:
    if not isinstance(M, Integral) or isinstance(M, bool) or M < 1:
        raise ValueError("Require a positive integer context count")
    d, x = exact_number(delta), exact_number(x)
    if not 0 < d <= Fraction(1, 2) or x < 0:
        raise ValueError("Require 0 < delta <= 1/2 and finite x >= 0")
    return index(M), d, x


def sharper_adaptation_lower_bound(
    M: int, delta: Number, x: Number, clean_cap: Number
) -> Decimal:
    """Round Corollary 2.1 downward, with entropy in nats and z <= 1/2."""
    M, d, x = _economic_inputs(M, delta, x)
    cap = exact_number(clean_cap)
    if not 0 <= cap <= x / 2:
        raise ValueError("Require a clean risk cap between zero and x/2")
    ctx = Context(prec=100, rounding=ROUND_FLOOR, Emin=MIN_EMIN, Emax=MAX_EMAX)
    scale = ctx.divide(x.numerator, M * x.denominator)
    if cap == 0:
        return scale
    z = cap / x
    kappa_hi = log_interval((1 + d) / (1 - d), 120)[1] / d
    entropy_hi = sum(p * log_interval(1 / p, 120)[1] for p in (z, 1 - z))
    exponent = -(kappa_hi * cap / M + entropy_hi) / (1 - z)
    lo = ctx.divide(exponent.numerator, exponent.denominator)
    # exp rounds to nearest in every Decimal context. Take its predecessor
    # before the final directed multiplication, clipping underflow at zero.
    factor = max(Decimal(0), ctx.next_minus(ctx.exp(lo)))
    return ctx.multiply(scale, factor)


@dataclass(frozen=True)
class GapTiltCertificate:
    """Exact levels and outward bounds on the staged cost before the gate."""

    n_fit: int
    a: Fraction | None
    b: Fraction | None
    A_exp: Fraction | None
    B_exp: Fraction | None
    staged_bound: Fraction
    sample: bool

    @property
    def upper_bound_decimal(self) -> Decimal:
        ctx = Context(prec=100, rounding=ROUND_CEILING, Emin=MIN_EMIN, Emax=MAX_EMAX)
        return ctx.divide(self.staged_bound.numerator, self.staged_bound.denominator)

    @property
    def upper_bound(self) -> float:
        return upper_float(self.staged_bound)


def gap_tilt_certificate(
    M: int, delta: Number, x: Number, r: int = 1,
    alpha_f: Number = Fraction(1, 20), opposite_two: bool = True,
) -> GapTiltCertificate:
    """Theorem 1B for two opposite rows, optionally using the generic K=2, eta=1 fit."""
    M, d, x = _economic_inputs(M, delta, x)
    alpha_f = exact_number(alpha_f)
    if not isinstance(r, Integral) or isinstance(r, bool) or not 0 <= 4 * index(r) < M:
        raise ValueError("Require integer 0 <= r < M/4")
    if not 0 < alpha_f < 1 or type(opposite_two) is not bool:
        raise ValueError("Require a valid false-change budget and boolean fit choice")
    plan, bound = gap_tilt_economic_plan(M, d, index(r), x, alpha_f, opposite_two=opposite_two)
    sweep = plan.sweep
    if sweep is None:
        return GapTiltCertificate(plan.fit_blocks, None, None, None, None, bound, plan.sample)
    return GapTiltCertificate(plan.fit_blocks, sweep.a0, sweep.b0, sweep.A, sweep.B,
                              bound, plan.sample)


def exact_v1_survivor_risk(
    M: int, delta: Number, x: Number, r: int = 1, flips: int = 0,
    alpha_f: Number = Fraction(1, 20), tol: Number = 1e-5, *, tail_tol: Number | None = None,
) -> BinaryRisk:
    """Uniform opposite prototypes and exact v1 first exits through truncation."""
    if tail_tol is not None and tol != 1e-5:
        raise ValueError("Supply only one tail tolerance")
    tol = exact_number(tol if tail_tol is None else tail_tol)
    if tol <= 0:
        raise ValueError("Require a positive scaled risk tolerance")
    M, delta, x = _economic_inputs(M, delta, x)
    solver = TwoStageExceptionSolver(((1,) * M, (-1,) * M), delta, r, x, alpha_f)
    return _binary_risk(solver, flips, tol)


def exact_tilt_wald_risk(
    M: int, delta: Number, x: Number, r: int = 1, flips: int = 0,
    alpha_f: Number = Fraction(1, 20),
) -> BinaryRisk:
    """Uniform opposite prototypes and exact two-sided tilted absorption."""
    M, delta, x = _economic_inputs(M, delta, x)
    solver = TwoStageGapTilt(((1,) * M, (-1,) * M), delta, r, x, alpha_f)
    return _binary_risk(solver, flips, None)


def exact_pooled_override_binary_risk(
    M: int, delta: Number = Fraction(1, 5), r: int = 1, x: Number | None = None,
    flips: int = 0, fit_frac: Number = 1, upper_mult: Number = 2,
    lower_mult: Number = Fraction(1, 2),
) -> BinaryRisk:
    """Exact active pooled-grid risk, averaging over the two opposite prototypes."""
    M, d, exposure = _economic_inputs(M, delta, 0 if x is None else x)
    if x is None:
        exposure = Fraction(M**3)
    if not isinstance(flips, Integral) or isinstance(flips, bool) or not 0 <= flips <= M:
        raise ValueError("Require an integer number of actual flips between zero and M")
    fit, upper, lower = map(exact_number, (fit_frac, upper_mult, lower_mult))
    mults = (Fraction(1, 2), 1, 2)
    if fit not in (0, Fraction(1, 8), Fraction(1, 2), 1) or upper not in mults or lower not in mults:
        raise ValueError("Unknown fit fraction or override multiplier")
    solver = TwoStageExceptionSolver(((1,) * M, (-1,) * M), d, r, exposure, Fraction(1, 20))
    return _pooled_risk(solver, index(flips), fit, upper, lower)


def exact_tilt_short_fit_m16(n_fit: int = 272) -> tuple[BinaryRisk, BinaryRisk]:
    """Clean and one-flip risks with all prototype ties charged as fit failures."""
    if not isinstance(n_fit, Integral) or isinstance(n_fit, bool) or n_fit < 0:
        raise ValueError("Require a nonnegative integer fit count")
    return _short_fit_m16(index(n_fit), 0), _short_fit_m16(index(n_fit), 1)


def exact_unequal_weak_site_false_change(
    delta_nom: Number = Fraction(1, 5), mu: Number = Fraction(1, 20),
    u: int = 12, l: int = 31, n_weak: int = 32,
) -> tuple[Fraction, Fraction]:
    """Single-site and family wrong-change probabilities conditional on a correct fit.

    The nominal gap determines the supplied barriers. Once they are fixed, only
    the actual mean enters the binary absorption probability.
    """
    nominal, mean = exact_number(delta_nom), exact_number(mu)
    if not 0 < mean <= nominal <= Fraction(1, 2):
        raise ValueError("Require 0 < mu <= delta_nom <= 1/2")
    if any(not isinstance(i, Integral) or isinstance(i, bool) or i < 1 for i in (u, l, n_weak)):
        raise ValueError("Require positive integer barriers and number of weak sites")
    single = _integer_exit(mean, index(u), index(l)).error
    return single, 1 - (1 - single)**index(n_weak)


def support_power_ceiling(alpha: Number, g: Number, B: Number, n: int) -> Fraction:
    """Lemma 3B for a fresh local tape with lower endpoint -B and signal g."""
    level, signal, magnitude = map(exact_number, (alpha, g, B))
    if not 0 <= level <= 1 or signal < 0 or magnitude <= 0:
        raise ValueError("Require 0 <= alpha <= 1, g >= 0 and B > 0")
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 0:
        raise ValueError("Require a nonnegative integer inspection budget")
    return min(Fraction(1), level * (1 + signal / magnitude)**index(n))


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


def stochastic_sanity(amplitude: Number = 0.5) -> SanityPanel:
    """Four paired, seeded unit traces per case, without error-rate inference.

    Y equals +/- amplitude with mean delta * theta[j]. Both worlds run the
    same exception-aware policy. Use independent routing and observation RNGs.
    """
    solver = _opposites(64, 1)
    amplitude = exact_number(amplitude)
    if not solver.delta <= amplitude <= 1:
        raise ValueError("The two-point law must have delta <= amplitude <= 1")
    probabilities = {s: (1 + solver.delta * s / amplitude) / 2 for s in (-1, 1)}
    paths = 4

    def trace(theta: tuple[int, ...], i: int) -> tuple[int, int]:
        responses = Random(20261217 + 100 + i)

        def observe(j: int) -> Fraction:
            return amplitude if responses.random() < probabilities[theta[j]] else -amplitude

        result = solver.solve(observe, rng=Random(20261217 + i))
        return result.blocks, sum(a != t for a, t in zip(result.actions, theta))

    def case(first: int) -> tuple[float, tuple[int, ...], tuple[int, ...]]:
        theta = (first,) + (1,) * (solver.M - 1)
        blocks, errors = zip(*(trace(theta, i) for i in range(paths)))
        risk = solver.delta**2 * fmean(blocks) + solver.x / solver.M * fmean(errors)
        return risk, blocks, errors

    clean, n0, e0 = case(1)
    flip, n1, e1 = case(-1)
    return SanityPanel(float(amplitude), paths, clean, flip, n0, n1, e0, e1)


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
        gap = exact_number(self.primal_estimate) - exact_number(self.certified_lower_bound)
        return float(abs(gap))


_exact = exact_number


def _kl_lower(error: Number) -> Fraction:
    """Enclose kl(1-error, error) from below for the supplied error."""
    p = _exact(error)
    log_lo, _ = log_interval((1 - p) / p, precision=80)
    return (1 - 2 * p) * log_lo


def _certify_dual(
    costs: Sequence[Number],
    matrix: Sequence[Sequence[Number]],
    dual: Sequence[float],
    error: Number,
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
    costs: Sequence[Number],
    kl_by_alternative: Sequence[Sequence[Number]],
    error: Number = 0.05,
) -> InformationBound:
    """Minimize expected experiment cost given joint, directed KL per block.

    Each row represents one decision-changing alternative and each column one
    experiment. This finite LP assumes strictly positive costs and finite KL.
    Only the exactly feasible dual supplies the certified lower bound. The
    primal allocation and its objective are numerical diagnostics.
    """
    from scipy.optimize import linprog

    error = exact_number(error)
    target = correctness_kl(error)
    try:
        costs = tuple(map(exact_number, costs))
        kl_by_alternative = tuple(tuple(map(exact_number, row)) for row in kl_by_alternative)
    except TypeError as exc:
        raise ValueError("Require a cost vector and a matrix of KL coefficients") from exc
    if any(cost <= 0 for cost in costs) or any(v < 0 for row in kl_by_alternative for v in row):
        raise ValueError("Require positive costs and nonnegative joint KL entries")
    c = np.asarray(costs, dtype=float)
    D = np.asarray(kl_by_alternative, dtype=float)
    if c.ndim != 1 or not c.size or not np.isfinite(c).all() or np.any(c <= 0):
        raise ValueError("Require a vector of positive finite costs")
    if D.ndim != 2 or not D.shape[0] or D.shape[1] != c.size:
        raise ValueError("Require one KL column per cost and at least one alternative")
    if not np.isfinite(D).all():
        raise ValueError("Require finite nonnegative joint KL entries")
    # Nonnegative entries and unbounded counts imply infeasibility exactly
    # when a whole row is zero. Normalize so small KL does not look like zero
    # to the solver. One scaled unit purchases target / scale experiments.
    peak = D.max(axis=1)
    if np.any(peak == 0):
        if any(not any(row) for row in kl_by_alternative):
            return InformationBound(False, inf, None, None, inf)
        raise ArithmeticError("A positive KL row underflowed in the LP solver")
    scale = float(peak.min())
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
    n = ceil_scaled_log(M / exact_number(error), 2 / exact_number(d)**2)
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
