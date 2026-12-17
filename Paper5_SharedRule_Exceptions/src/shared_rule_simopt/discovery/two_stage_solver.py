"""Finite-exposure economic recommendations using fresh paid observations."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from numbers import Integral
from operator import index
from random import Random
from typing import Callable, Sequence

from shared_rule_simopt.contracts.rule_contract import Number, exact_number
from shared_rule_simopt.discovery._bounds import ceil_scaled_log, log_interval, upper_float


Pattern = tuple[int, ...]
GroupProbe = Callable[[tuple[int, ...], Pattern], Number]


def _bounded(value: Number) -> Fraction:
    value = exact_number(value)
    if not -1 <= value <= 1:
        raise ValueError("A fresh block must return a finite contrast in [-1, 1]")
    return value


@dataclass(frozen=True)
class SweepPlan:
    """Conditional error budgets and scaled per-sign cost bounds."""

    a0: Fraction
    b0: Fraction
    A: Fraction
    B: Fraction


@dataclass(frozen=True)
class EconomicPlan:
    fit_blocks: int
    y: Fraction
    sweep: SweepPlan | None
    staged_bound: float
    sample: bool


@dataclass(frozen=True)
class GuardPlan:
    max_tests: int
    blocks_per_test: int
    rho: Fraction
    scaled_cost_cap: Fraction
    admissible: bool


@dataclass(frozen=True)
class GuardReport:
    plan: GuardPlan
    tests: int
    status: str
    flips: tuple[int, ...] | None

    @property
    def blocks(self) -> int:
        return index(self.tests) * index(self.plan.blocks_per_test)


class _Fallback(Exception):
    """Stop the diagnostic tree and start a fresh ordinary sweep."""


class CovariateGuardLocalizer:
    """Search disjoint public cells with a paid presence contrast.

    probe(indices, fitted) returns a fresh bounded draw. Its conditional mean
    must be >= gamma if any fitted sign in indices is wrong and <= -gamma
    otherwise, including for the complement and under a bad fit. This oracle
    is an additional information right beyond scalar context sampling.
    """

    def __init__(self, cells: Sequence[Sequence[int]], gamma: Number):
        gamma = exact_number(gamma)
        self.cells = tuple(tuple(cell) for cell in cells)
        self.covered = frozenset(j for cell in self.cells for j in cell)
        if not self.cells or not all(self.cells) or not 0 < gamma <= 1:
            raise ValueError("Require nonempty cells and 0 < gamma <= 1")
        if any(type(j) is not int or j < 0 for j in self.covered):
            raise ValueError("Context indices must be nonnegative integers")
        if len(self.covered) != sum(map(len, self.cells)):
            raise ValueError("The public covariate cells must be disjoint")
        self.gamma = gamma

    def plan(self, solver: "TwoStageExceptionSolver") -> GuardPlan:
        if max(self.covered) >= solver.M:
            raise ValueError("Unknown context in guard")
        depth = (len(self.cells) - 1).bit_length()
        tests = 2 + solver.r * (2 * depth + max(map(len, self.cells)))
        rho = 1 / (1 + solver.x)
        if solver.alpha_f is not None:
            rho = min(rho, solver.alpha_f / 2)
        blocks = ceil_scaled_log(tests / rho, 2 / self.gamma**2)
        cap = solver.delta**2 * tests * blocks
        enabled = (solver.plan.sample and solver.plan.y > 1
                   and cap <= solver.M * log_interval(1 + solver.plan.y)[0])
        return GuardPlan(tests, blocks, rho, cap, enabled)

    def search(
        self, solver: "TwoStageExceptionSolver", fitted: Pattern, probe: GroupProbe
    ) -> GuardReport:
        plan = self.plan(solver)
        if not plan.admissible:
            return GuardReport(plan, 0, "BYPASSED", None)
        tests = 0

        def positive(indices: tuple[int, ...]) -> bool:
            nonlocal tests
            if tests == plan.max_tests:
                raise _Fallback("TEST_CAP")
            tests += 1
            return sum(_bounded(probe(indices, fitted))
                       for _ in range(plan.blocks_per_test)) > 0

        def visit(cells: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
            members = tuple(j for cell in cells for j in cell)
            if not positive(members):
                return ()
            if len(cells) == 1:
                flips = members if len(members) == 1 else tuple(
                    j for j in members if positive((j,))
                )
            else:
                mid = len(cells) // 2
                flips = visit(cells[:mid]) + visit(cells[mid:])
            if not flips or len(flips) > solver.r:
                raise _Fallback("INCONSISTENT")
            return flips

        outside = tuple(j for j in range(solver.M) if j not in self.covered)
        try:
            if outside and positive(outside):
                raise _Fallback("OUTSIDE")
            flips = visit(self.cells)
        except _Fallback as reason:
            return GuardReport(plan, tests, str(reason), None)
        return GuardReport(plan, tests, "LOCALIZED", flips)


@dataclass(frozen=True)
class SolveResult:
    fitted: Pattern | None
    actions: Pattern
    fit_visits: tuple[int, ...]
    sweep_visits: tuple[int, ...]
    guard: GuardReport | None

    @property
    def blocks(self) -> int:
        return (sum(map(index, self.fit_visits)) + sum(map(index, self.sweep_visits))
                + (self.guard.blocks if self.guard else 0))


class TwoStageExceptionSolver:
    """Fit a public sign pattern and inspect only when exposure warrants it.

    Context indices are zero based. The caller supplies a private routing RNG
    independent of the simulator and a fresh draw per call to observe(j).
    No fit observation enters a post-fit process.
    """

    def __init__(
        self,
        prototypes: Sequence[Sequence[int]],
        delta: Number,
        r: int,
        x: Number,
        alpha_f: Number | None = None,
        eta: Number | None = None,
    ):
        self.prototypes = tuple(tuple(map(exact_number, row)) for row in prototypes)
        if len(self.prototypes) < 2 or not self.prototypes[0]:
            raise ValueError("Require at least two nonempty sign patterns")
        self.M = len(self.prototypes[0])
        if any(len(row) != self.M or any(s not in (-1, 1) for s in row)
               for row in self.prototypes):
            raise ValueError("Require equal-length patterns of signs")
        # A sign supplied as 1.0 would otherwise coerce rational bets to float.
        self.prototypes = tuple(tuple(map(int, row)) for row in self.prototypes)
        distance = min(sum(a != b for a, b in zip(s, t))
                       for s, t in combinations(self.prototypes, 2))
        separation = Fraction(distance, self.M)
        self.eta = separation if eta is None else exact_number(eta)
        if not 0 < self.eta <= separation:
            raise ValueError("The public separation must be positive and attainable")
        if not isinstance(r, Integral):
            raise ValueError("Require an integer exception count")
        r = int(exact_number(r))
        if not 0 <= r < self.eta * self.M / 4:
            raise ValueError("Require integer 0 <= r < eta M / 4")
        delta, x = exact_number(delta), exact_number(x)
        if not 0 < delta <= Fraction(1, 2) or x < 0:
            raise ValueError("Require 0 < delta <= 1/2 and finite x >= 0")
        if alpha_f is not None:
            alpha_f = exact_number(alpha_f)
            if not 0 < alpha_f < 1:
                raise ValueError("A supplied false-patch budget must lie in (0, 1)")
        self.delta, self.r, self.x, self.alpha_f = delta, r, x, alpha_f
        self.plan = self._economic_plan(distance)

    def _sweep_plan(self, y: Fraction, alpha: Fraction | None) -> SweepPlan:
        a = self.M / (2 * self.x)
        b = 1 / (2 * y)
        if alpha is not None:
            a = min(a, alpha / self.M)
        A, B = (2 * log_interval((1 + self.delta) / p)[1] for p in (a, b))
        return SweepPlan(a, b, A, B)

    def _economic_plan(self, distance: int) -> EconomicPlan:
        M, r, x, d = self.M, self.r, self.x, self.delta
        K = len(self.prototypes)
        if K == 2 and distance == M:
            signal = (1 - Fraction(2 * r, M)) * d
            n = ceil_scaled_log(1 + x, 2 / signal**2)
        else:
            n = ceil_scaled_log((K - 1) * (1 + x), 8 / (self.eta * d)**2)
        y = x * r / M**2
        bound = d**2 * n + x / (1 + x)
        sweep = None
        if y <= 1:
            bound += x * r / M
        else:
            sweep = self._sweep_plan(y, self.alpha_f)
            bound += M * sweep.B + r * sweep.A + M * sweep.A / (1 + x)
            bound += x / M * (M * sweep.a0 + r * sweep.b0)
        return EconomicPlan(n, y, sweep, upper_float(bound), bound < x)

    def solve(
        self,
        observe: Callable[[int], Number],
        *,
        rng: Random,
        localizer: CovariateGuardLocalizer | None = None,
        group_probe: GroupProbe | None = None,
    ) -> SolveResult:
        if (localizer is None) != (group_probe is None):
            raise ValueError("Guard search needs both public cells and a diagnostic")
        empty = (0,) * self.M
        if not self.plan.sample:
            return SolveResult(None, self.prototypes[0], empty, empty, None)

        totals = [Fraction(0)] * self.M
        visits = [0] * self.M
        for _ in range(self.plan.fit_blocks):
            j = rng.randrange(self.M)
            totals[j] += _bounded(observe(j))
            visits[j] += 1
        fitted = max(self.prototypes, key=lambda s: sum(a * b for a, b in zip(s, totals)))
        sweep = self.plan.sweep
        if sweep is None:
            return SolveResult(fitted, fitted, tuple(visits), empty, None)

        actions = list(fitted)
        report = None
        if localizer is not None:
            report = localizer.search(self, fitted, group_probe)
            if report.flips is not None:
                for j in report.flips:
                    actions[j] *= -1
                return SolveResult(fitted, tuple(actions), tuple(visits), empty, report)
            if report.plan.admissible and self.alpha_f is not None:
                sweep = self._sweep_plan(self.plan.y, self.alpha_f / 2)

        inspections = [0] * self.M
        for j, sign in enumerate(fitted):
            # Store a0 * E^- and b0 * E^+ exactly, including equality at one.
            minus, plus = sweep.a0, sweep.b0
            while minus < 1 and plus < 1:
                # The same fresh block updates both directions, costing one visit.
                bet = self.delta * sign * _bounded(observe(j))
                inspections[j] += 1
                minus *= 1 - bet
                plus *= 1 + bet
            if minus >= 1:
                actions[j] *= -1
        return SolveResult(fitted, tuple(actions), tuple(visits), tuple(inspections), report)


@dataclass(frozen=True)
class EconomicLoss:
    """Exact path costs in the equal-gap experiment, evaluated after solving."""

    sampling_cost: Fraction
    terminal_loss: Fraction

    @property
    def risk(self) -> Fraction:
        return self.sampling_cost + self.terminal_loss


class DirectBinaryMinimax:
    """Optimal local rule on the full cube under bounded equal-gap observations."""

    def __init__(self, M: int, delta: Number, x: Number):
        if not isinstance(M, Integral) or isinstance(M, bool) or M < 1:
            raise ValueError("Require a positive integer context count")
        self.M = index(M)
        self.delta, self.x = exact_number(delta), exact_number(x)
        if not 0 < self.delta <= Fraction(1, 2) or self.x < 0:
            raise ValueError("Require 0 < delta <= 1/2 and finite x >= 0")
        self.h, self.v_loc_exact = self._minimum()

    def _minimum(self) -> tuple[int, Fraction]:
        # t is exp(-ell*h). The sampling term increases to infinity,
        # and strict improvement retains the smallest minimizing integer.
        ratio = (1 - self.delta) / (1 + self.delta)
        best_h, best = 0, self.x / 2
        h, t = 1, ratio
        while True:
            cost = self.M * self.delta * h * (1 - t) / (1 + t)
            if cost >= best:
                return best_h, best
            value = cost + self.x * t / (1 + t)
            if value < best:
                best_h, best = h, value
            h += 1
            t *= ratio

    @staticmethod
    def binarize(y: Number, *, rng: Random) -> int:
        """Use an exact private Bernoulli draw, consuming no randomness at +/-1."""
        y = _bounded(y)
        if abs(y) == 1:
            return int(y)
        p = (1 + y) / 2
        return 1 if rng.randrange(p.denominator) < p.numerator else -1

    def solve(self, observe: Callable[[int], Number], *, rng: Random) -> SolveResult:
        visits = [0] * self.M
        actions = []
        for j in range(self.M):
            if self.h == 0:
                actions.append(2 * rng.randrange(2) - 1)
                continue
            total = 0
            while abs(total) < self.h:
                total += self.binarize(observe(j), rng=rng)
                visits[j] += 1
            actions.append(1 if total > 0 else -1)
        return SolveResult(None, tuple(actions), (0,) * self.M, tuple(visits), None)

    def score(self, result: SolveResult, theta: Sequence[int]) -> EconomicLoss:
        """Score a sealed result. The solver never observes the true vector."""
        if len(theta) != self.M or any(exact_number(s) not in (-1, 1) for s in theta):
            raise ValueError("Require one true sign per context")
        errors = sum(a != t for a, t in zip(result.actions, theta, strict=True))
        return EconomicLoss(self.delta**2 * result.blocks, self.x / self.M * errors)


@dataclass(frozen=True)
class _PowerBoundary:
    """Compare base**sum to a rational target without rounding a crossing."""

    base: Fraction
    target: Fraction
    lower: Fraction
    upper: Fraction

    @classmethod
    def enclose(cls, base: Fraction, target: Fraction, precision: int = 100) -> "_PowerBoundary":
        lo, hi = log_interval(base, precision)
        while lo <= 0:
            precision *= 2
            lo, hi = log_interval(base, precision)
        left, right = log_interval(target, precision)
        return cls(base, target, left / hi, right / lo)

    def crossed(self, total: Fraction) -> bool:
        if total < self.lower:
            return False
        if total >= self.upper:
            return True
        m, n = total.as_integer_ratio()
        # Clear the denominator for small powers and every possible tie.
        # For coprime m,n equality requires base's numerator to be an
        # n-th power and target's numerator to be an m-th power.
        if (max(m, n) <= 128 or (n < self.base.numerator.bit_length()
                                 and m < self.target.numerator.bit_length())):
            return self.base**m >= self.target**n
        # A binary float can give an enormous denominator. Equality has
        # been excluded, so refining outward log bounds must terminate.
        precision = 200
        while True:
            refined = self.enclose(self.base, self.target, precision)
            if total < refined.lower or total >= refined.upper:
                return total >= refined.upper
            precision *= 2


@dataclass(frozen=True)
class _ExponentialSweep(SweepPlan):
    change: _PowerBoundary
    keep: _PowerBoundary

    @classmethod
    def enclose(cls, d: Fraction, a: Fraction, b: Fraction, precision: int = 120):
        base = (1 + d) / (1 - d)
        # Preserve significant digits in log(base) even when base is near one.
        precision += max(0, d.denominator.bit_length() - d.numerator.bit_length()) // 3
        change, keep = (_PowerBoundary.enclose(base, 1 / q, precision) for q in (a, b))
        A, B = (d * (1 + boundary.upper) for boundary in (change, keep))
        return cls(a, b, A, B, change, keep)


def _power_product_is_one(terms: Sequence[tuple[Fraction, Fraction]]) -> bool:
    """Test a rational-power identity without forming enormous integer powers."""
    from math import gcd

    factors = []
    for base, exponent in terms:
        factors.extend(((base.numerator, exponent), (base.denominator, -exponent)))
    while factors:
        value, exponent = factors.pop()
        if value == 1 or not exponent:
            continue
        for i, (other, power) in enumerate(factors):
            common = gcd(value, other)
            if common > 1 and exponent * power < 0:
                # Splitting out a common factor strictly reduces the product
                # of the integer bases, irrespective of their exponents.
                factors[i] = (other // common, power)
                factors.extend(((value // common, exponent), (common, exponent + power)))
                break
        else:
            return False
    return True


def gap_tilt_economic_plan(
    M: int, d: Fraction, r: int, x: Fraction, alpha_f: Fraction | None, *,
    opposite_two: bool, K: int = 2, eta: Fraction = Fraction(1),
) -> tuple[EconomicPlan, Fraction]:
    """Compute the Theorem 1B plan and its rational upper bound from validated inputs."""
    if opposite_two:
        signal = (1 - Fraction(2 * r, M)) * d
        n = ceil_scaled_log(1 + x, 2 / signal**2)
    else:
        n = ceil_scaled_log((K - 1) * (1 + x), 8 / (eta * d)**2)
    y = x * r / M**2
    fixed = d**2 * n + x / (1 + x)
    if y <= 1:
        bound = fixed + x * r / M
        return EconomicPlan(n, y, None, upper_float(bound), bound < x), bound

    a = r / x if alpha_f is None else min(r / x, alpha_f / M)
    b = 1 / (2 * y)
    fixed += x / M * (M * a + r * b)
    weight = r + M / (1 + x)
    precision = 120
    while True:
        sweep = _ExponentialSweep.enclose(d, a, b, precision)
        upper = fixed + weight * sweep.A + M * sweep.B
        lower = fixed + d * (weight * (1 + sweep.change.lower) + M * (1 + sweep.keep.lower))
        if upper < x or lower >= x:
            break
        # In the ambiguous case multiply U - x by log(base) and exponentiate.
        # Exclude an exact tie once so that refinement is guaranteed to finish.
        if precision == 120 and _power_product_is_one((
            (sweep.change.base, fixed + d * (weight + M) - x),
            (1 / a, d * weight), (1 / b, d * M),
        )):
            break
        precision *= 2
    return EconomicPlan(n, y, sweep, upper_float(upper), upper < x), upper


class TwoStageGapTilt(TwoStageExceptionSolver):
    """Known-gap inspection with separate level and evidence controls.

    The default uses the frozen fitting and cost gate with new inspection
    terms. Forced branches are auxiliary comparisons and bypass the gate.
    Only scalar observations are available to this procedure.
    """

    def __init__(
        self,
        prototypes: Sequence[Sequence[int]],
        delta: Number,
        r: int,
        x: Number,
        alpha_f: Number | None = Fraction(1, 20),
        eta: Number | None = None,
        *,
        level_scheme: str = "tilt",
        evidence_scheme: str = "exponential",
        force_mode: str | None = None,
    ):
        if level_scheme not in ("tilt", "v1"):
            raise ValueError("Unknown inspection level scheme")
        if evidence_scheme not in ("exponential", "linear"):
            raise ValueError("Unknown inspection evidence scheme")
        if force_mode not in (None, "fit_only", "inspect"):
            raise ValueError("Unknown forced comparison")
        self.level_scheme, self.evidence_scheme = level_scheme, evidence_scheme
        self.force_mode = force_mode
        self.auxiliary = force_mode is not None
        super().__init__(prototypes, delta, r, x, alpha_f, eta)

    def _sweep_plan(self, y: Fraction, alpha: Fraction | None) -> SweepPlan:
        if y <= 0:
            raise ValueError("Forced inspection requires positive exposure and radius")
        a = self.r / self.x if self.level_scheme == "tilt" else self.M / (2 * self.x)
        if alpha is not None:
            a = min(a, alpha / self.M)
        b = min(Fraction(19, 20), 1 / (2 * y))
        if a >= 1:
            raise ValueError("Inspection requires a change level below one")
        if self.evidence_scheme == "linear":
            A, B = (2 * log_interval((1 + self.delta) / p)[1] for p in (a, b))
            return SweepPlan(a, b, A, B)

        return _ExponentialSweep.enclose(self.delta, a, b)

    def _economic_plan(self, distance: int) -> EconomicPlan:
        if self.level_scheme == "tilt" and self.evidence_scheme == "exponential":
            K = len(self.prototypes)
            plan, _ = gap_tilt_economic_plan(
                self.M, self.delta, self.r, self.x, self.alpha_f,
                opposite_two=K == 2 and distance == self.M, K=K, eta=self.eta,
            )
        else:
            # The ablations use v1's gate with their own levels and evidence.
            plan = super()._economic_plan(distance)
        if not self.auxiliary:
            return plan
        n, y, x = plan.fit_blocks, plan.y, self.x
        bound = self.delta**2 * n + x / (1 + x)
        sweep = None
        if self.force_mode == "fit_only":
            bound += x * self.r / self.M
        else:
            sweep = plan.sweep or self._sweep_plan(y, self.alpha_f)
            bound += self.M * sweep.B + self.r * sweep.A
            bound += self.M * max(sweep.A, sweep.B) / (1 + x)
            bound += x / self.M * (self.M * sweep.a0 + self.r * sweep.b0)
        return EconomicPlan(n, y, sweep, upper_float(bound), True)

    def solve(self, observe: Callable[[int], Number], *, rng: Random) -> SolveResult:
        sweep = self.plan.sweep
        if not self.plan.sample or not isinstance(sweep, _ExponentialSweep):
            return super().solve(observe, rng=rng)

        totals = [Fraction(0)] * self.M
        visits = [0] * self.M
        for _ in range(self.plan.fit_blocks):
            j = rng.randrange(self.M)
            totals[j] += _bounded(observe(j))
            visits[j] += 1
        fitted = max(self.prototypes, key=lambda s: sum(a * b for a, b in zip(s, totals)))

        actions = list(fitted)
        inspections = [0] * self.M
        for j, sign in enumerate(fitted):
            total = Fraction(0)
            while True:
                total += sign * _bounded(observe(j))
                inspections[j] += 1
                if sweep.change.crossed(-total):
                    actions[j] *= -1
                    break
                if sweep.keep.crossed(total):
                    break
        return SolveResult(fitted, tuple(actions), tuple(visits), tuple(inspections), None)
