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
