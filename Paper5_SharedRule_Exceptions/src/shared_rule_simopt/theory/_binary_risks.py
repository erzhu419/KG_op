"""Analytical risks for opposite prototypes with binary observations."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate, count
from math import ceil, comb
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


def _fit_failure(n: int, p: Fraction, *, worst_tie: bool = False) -> Fraction:
    """Lower tail, charging half a tie under uniform prototypes or all under the worst one."""
    up, down = p.numerator, p.denominator - p.numerator
    weight = down**n
    total = 0
    for k in range((n + 1) // 2):
        total += 2 * weight
        weight = weight * (n - k) * up // ((k + 1) * down)
    if n % 2 == 0:
        total += (2 if worst_tie else 1) * weight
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


def _integer_exit(d: Fraction, upper: int, lower: int, start: int = 0) -> _Inspection:
    """Truth-oriented walk. A crossing at the end of fit costs no further visits."""
    s = min(upper, max(-lower, start))
    ratio = (1 - d) / (1 + d)
    span = ratio ** (upper + lower)
    error = (ratio ** (s + lower) - span) / (1 - span)
    return _Inspection((upper - (upper + lower) * error - s) / d, error)


def _wald_exit(d: Fraction, good: Fraction, bad: Fraction) -> _Inspection:
    """Exact gambler's ruin and Wald identities for the tilted binary walk."""
    ratio = (1 + d) / (1 - d)

    def barrier(level: Fraction) -> int:
        h = 0
        while level < 1:
            level *= ratio
            h += 1
        return h

    return _integer_exit(d, barrier(good), barrier(bad))


def _short_fit_m16(n: int, flips: int) -> BinaryRisk:
    """The post-evaluation example keeps fresh inspection and fixed integer barriers."""
    d = Fraction(1, 5)
    failure = _fit_failure(n, Fraction(3, 5) - d * flips / 16, worst_tie=True)
    wrong = flips + (16 - 2 * flips) * failure
    keep, change = _integer_exit(d, 9, 21), _integer_exit(d, 21, 9)
    visits = (16 - wrong) * keep.visits + wrong * change.visits
    errors = (16 - wrong) * keep.error + wrong * change.error
    return BinaryRisk(n, failure, d**2 * (n + visits), 256 * errors, Fraction(0))


def _override_barrier(d: Fraction, exposure: Fraction, multiplier: Fraction) -> int:
    """First integer score crossing max(1/4, multiplier * log(1 + exposure))."""
    odds = (1 + d) / (1 - d)
    target = (1 + exposure) ** int(2 * multiplier)
    precision = 48
    while True:
        lo, hi = log_interval(odds, precision)
        # The log of rational odds > 1 cannot tie a rational floor.
        if lo > 0 and ceil(1 / (4 * lo)) == ceil(1 / (4 * hi)):
            h = ceil(1 / (4 * lo))
            break
        precision *= 2
    while odds ** (2 * h) < target:
        h += 1
    return h


def _score_rows(n: int, up: int, down: int, h: int):
    """Binomial weights by score -h,...,h. Clip only the output, never the recursion."""
    row = [1]
    for t in range(n + 1):
        scores = [0] * (2 * h + 1)
        for a, weight in enumerate(row):
            scores[max(0, min(2 * h, h + 2 * a - t))] += weight
        yield scores
        row = [down * x + up * y for x, y in zip(row + [0], [0] + row)]


def _pooled_risk(
    solver: TwoStageExceptionSolver, flips: int, fit_frac: Fraction,
    upper_mult: Fraction, lower_mult: Fraction,
) -> BinaryRisk:
    """Joint finite sum over tagged visits V, true votes A and remaining votes B."""
    M, d, x = solver.M, solver.delta, solver.x
    n = ceil(fit_frac * solver.plan.fit_blocks)
    retain = _override_barrier(d, x / M, lower_mult)
    override = _override_barrier(d, x / M, upper_mult)
    h = max(retain, override)
    p = (1 + d) / 2
    up, down = p.numerator, p.denominator - p.numerator
    tagged = list(_score_rows(n, up, down, h))
    # All fit sequences have common denominator (M * p.denominator)**n.
    # Double the mass to split first-row ties over uniform prototype orientations.
    denominator = 2 * (M * p.denominator)**n
    matched = [0] * (2 * h + 1)
    mismatched = [0] * (2 * h + 1)
    for z, sites in enumerate((M - flips, flips)):
        if not sites:
            continue
        # Orient the other n-V votes towards the tagged truth too. For an
        # exceptional tag the other score is -(2B - (n-V)).
        aligned = (M - 1) * up - (flips - z) * (up - down)
        opposed = (M - 1) * p.denominator - aligned
        if z:
            aligned, opposed = opposed, aligned
        others = _score_rows(n, aligned, opposed, h)
        for v, row in zip(range(n, -1, -1), others):
            cumulative = list(accumulate(row))
            multiplicity = sites * comb(n, v)
            for i, weight in enumerate(tagged[v]):
                if not weight:
                    continue
                # Tagged S=i-h. A mismatch requires other score below -S,
                # plus half of equality. At |S| >= h both orientations give
                # the same immediate action, so clipped tails suffice.
                j = 2 * h - i
                wrong = 2 * cumulative[j] - row[j]
                mass = multiplicity * weight
                matched[i] += mass * (2 * cumulative[-1] - wrong)
                mismatched[i] += mass * wrong

    visits = errors = Fraction(0)
    for weights, u, l in ((matched, retain, override), (mismatched, override, retain)):
        for i, mass in enumerate(weights):
            outcome = _integer_exit(d, u, l, i - h)
            visits += mass * outcome.visits
            errors += mass * outcome.error
    failure = _fit_failure(n, p - d * flips / M)
    return BinaryRisk(n, failure, d**2 * (n + visits / denominator),
                      x / M * errors / denominator, Fraction(0))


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
