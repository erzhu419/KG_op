"""Analytical risks for opposite prototypes with fresh binary observations."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import count
from numbers import Integral
from operator import add, index

from shared_rule_simopt.discovery._bounds import log_interval
from shared_rule_simopt.discovery.two_stage_solver import TwoStageExceptionSolver


@dataclass(frozen=True)
class BinaryRisk:
    """Scaled costs through truncation and a joint upper bound on the remainder."""

    n_fit: int
    fit_failure: Fraction | None
    sampling_cost: Fraction
    terminal_loss: Fraction
    tail_bound: Fraction

    @property
    def risk_lower(self) -> Fraction:
        return self.sampling_cost + self.terminal_loss

    @property
    def risk_upper(self) -> Fraction:
        return self.risk_lower + self.tail_bound

    @property
    def risk(self) -> float:
        """Display value. Use the rational endpoints for comparisons."""
        return float(self.risk_lower)

    def __repr__(self) -> str:
        # Exact numerators can exceed Python's integer-to-string limit.
        failure = None if self.fit_failure is None else float(self.fit_failure)
        return (f"BinaryRisk(n_fit={self.n_fit}, fit_failure={failure}, "
                f"sampling_cost={float(self.sampling_cost)}, terminal_loss={float(self.terminal_loss)}, "
                f"tail_bound={float(self.tail_bound)})")


def _fit_failure(n: int, p: Fraction) -> Fraction:
    """Binomial lower tail, with half the tie mass under uniform prototypes."""
    up, down = p.numerator, p.denominator - p.numerator
    weight = down**n
    total = 0
    for k in range((n + 1) // 2):
        total += 2 * weight
        weight = weight * (n - k) * up // ((k + 1) * down)
    if n % 2 == 0:
        total += weight
    return Fraction(total, 2 * p.denominator**n)


@dataclass(frozen=True)
class _Inspection:
    visits: Fraction
    error: Fraction
    scaled_tail: Fraction = Fraction(0)


@lru_cache(maxsize=16)
def _linear_exit(
    d: Fraction, good: Fraction, bad: Fraction, per_error: Fraction, tol: Fraction,
) -> _Inspection:
    """One site, with the positive direction oriented toward the true sign."""
    p = (1 + d) / 2
    up, down, base = p.numerator, p.denominator - p.numerator, p.denominator
    # Each surviving path needs at most this much more scaled spend in
    # expectation, plus t times the cost of the worst log decrement. The
    # drift floor d^2/2 cancels d^2 in the price. Charge a full error too.
    fixed = 2 * log_interval((1 + d) / good)[1] + per_error
    slope = 2 * log_interval(1 / (1 - d))[1]

    # Count surviving paths by increasing number of favorable observations.
    # All mass numerators share base**t. For each extreme state we track
    # the weight of ONE path, also under sign reversal at the low end.
    paths = [1]
    high = low = reversed_low = 1
    survivor = denominator = 1
    errors = visits = 0
    for t in count(1):
        visits = (visits + survivor) * base
        survivor *= base
        errors *= base
        denominator *= base

        # Wealth equals 2**t times path probability in its own direction.
        # Only the two new extremes can exit. Every interior state can be
        # reached by a decrement of the corresponding surviving product.
        hit_high = (high * up * good.numerator << t) >= denominator * good.denominator
        hit_low = (reversed_low * up * bad.numerator << t) >= denominator * bad.denominator
        if hit_high:
            survivor -= paths[-1] * high * up
        if hit_low:
            wrong = paths[0] * low * down
            errors += wrong
            survivor -= wrong
        high *= down if hit_high else up
        low *= up if hit_low else down
        reversed_low *= down if hit_low else up
        # Interior path counts follow Pascal's recurrence. Exclude both
        # absorbed edges before the next transition.
        interior = list(map(add, paths, paths[1:]))
        paths = ([] if hit_low else paths[:1]) + interior + ([] if hit_high else paths[-1:])

        if not survivor or t % 128 == 0:
            remaining = fixed + t * slope
            if survivor * remaining < denominator * tol:
                return _Inspection(Fraction(visits, denominator), Fraction(errors, denominator),
                                   remaining * Fraction(survivor, denominator))


def _wald_exit(d: Fraction, good: Fraction, bad: Fraction) -> _Inspection:
    """Exact gambler's ruin and Wald identities for the tilted binary walk."""
    ratio = (1 + d) / (1 - d)

    def barrier(level: Fraction) -> int:
        h = 0
        while level < 1:
            level *= ratio
            h += 1
        return h

    upper, lower = barrier(good), barrier(bad)
    span = ratio ** -(upper + lower)
    error = (ratio ** -lower - span) / (1 - span)
    return _Inspection((upper * (1 - error) - lower * error) / d, error)


def _binary_risk(solver: TwoStageExceptionSolver, flips: int, tol: Fraction | None) -> BinaryRisk:
    M, d, x, plan = solver.M, solver.delta, solver.x, solver.plan
    if not isinstance(flips, Integral) or isinstance(flips, bool) or not 0 <= flips <= M:
        raise ValueError("Require an integer number of actual flips between zero and M")
    flips = index(flips)
    if not plan.sample:
        # First-row default, averaged over the two equally likely prototypes.
        return BinaryRisk(0, None, Fraction(0), x / 2, Fraction(0))

    p = (1 + d * (1 - Fraction(2 * flips, M))) / 2
    n = plan.fit_blocks
    failure = _fit_failure(n, p)
    mismatches = flips + failure * (M - 2 * flips)
    if plan.sweep is None:
        return BinaryRisk(n, failure, d**2 * n, x / M * mismatches, Fraction(0))

    def inspection(good: Fraction, bad: Fraction) -> _Inspection:
        if tol is None:
            return _wald_exit(d, good, bad)
        return _linear_exit(d, good, bad, x / M, tol / M)

    a, b = plan.sweep.a0, plan.sweep.b0
    keep, change = inspection(b, a), inspection(a, b)
    matches = M - mismatches
    return BinaryRisk(
        n, failure,
        d**2 * (n + matches * keep.visits + mismatches * change.visits),
        x / M * (matches * keep.error + mismatches * change.error),
        matches * keep.scaled_tail + mismatches * change.scaled_tail,
    )
