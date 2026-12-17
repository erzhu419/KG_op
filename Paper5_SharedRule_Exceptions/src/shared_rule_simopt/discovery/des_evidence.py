"""Paid Study 2 decisions on streams of centered (keep, change) CRN pairs.

Sites are in public catalog order. Actions are 0 (keep) or 1 (change), while
signs are -1 or +1 respectively. A run consumes only complete paid prefixes.
Use a fresh tape for each deployment, never restart a failed test on that tape.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from functools import lru_cache
from itertools import islice, product
from operator import index
from statistics import median

import numpy as np

from ..contracts.rule_contract import exact_number
from ..simulation.des_bounds import PairedBounds, SupportViolationError, assert_within_support
from ..simulation.des_rule_libraries import RuleProjection
from ._bounds import upper_float

BATCH_SIZES = (1, 4, 16)
TOTAL_CAP = 2080
HEURISTIC = "practical_heuristic_no_fwer_guarantee"


def _number(x):
    try:
        return exact_number(x)
    except ValueError as exc:
        raise SupportViolationError("Expected a finite observation or support endpoint") from exc


def _interval(bounds):
    lo, hi = map(_number, bounds)
    if lo > hi:
        raise SupportViolationError("Reversed support interval")
    return lo, hi


def _sign(s):
    if type(s) is not int or s not in (-1, 1):
        raise ValueError("Expected sign -1 or +1")
    return int(s)


def materiality_value(c_keep_centered, c_change_centered, expected_b0, sign, *, bounds=None):
    """Evaluate Z exactly. Optional support is a Z interval or full PairedBounds."""
    s = _sign(sign)
    if isinstance(bounds, PairedBounds):
        _, plus, minus = paired_values(c_keep_centered, c_change_centered, expected_b0, bounds)
        return plus if s == 1 else minus
    k, c, b0 = map(_number, (c_keep_centered, c_change_centered, expected_b0))
    z = s * (c - k) - (k + b0) / 100
    if bounds is not None:
        assert_within_support(z, bounds, "Z")
    return z


def paired_values(keep, change, expected_b0, bounds: PairedBounds):
    """Check both arms and every derived contrast, including the unused sign."""
    k, c, b0 = map(_number, (keep, change, expected_b0))
    d, offset = k - c, (k + b0) / 100
    values = (d, -d - offset, d - offset)
    for name, x, interval in zip(bounds._fields, (k, c, *values), bounds, strict=True):
        assert_within_support(x, interval, name)
    return values


def _count(n):
    if isinstance(n, bool) or index(n) < 0:
        raise ValueError("Expected a nonnegative integer count")
    return index(n)


def _budget(batch_size, n_cap):
    b, cap = _count(batch_size), _count(n_cap)
    if b not in BATCH_SIZES or cap > TOTAL_CAP or cap % b:
        raise ValueError("Use whole 1, 4 or 16 block batches within the 2080 block cap")
    return b, cap


def _level(alpha):
    a = exact_number(alpha)
    if not 0 < a < 1:
        raise ValueError("Require 0 < alpha < 1")
    return a


def _local_level(m_e, directions=1):
    if not _count(m_e):
        raise ValueError("Count all eligible sites before allocating levels")
    return Fraction(1, 20 * directions * index(m_e))


def _log_rational(q):
    if q > 10**300 or q < Fraction(1, 10**300):
        return math.log(q.numerator) - math.log(q.denominator)
    return math.log(float(q))


def support_power_ceiling_float(alpha, g, B, n):
    """Lemma 3B in log space, even for extreme rational inputs."""
    a, signal, scale, n = _level(alpha), exact_number(g), exact_number(B), _count(n)
    if signal < 0 or scale <= 0:
        raise ValueError("Require nonnegative signal and positive B")
    if not n or not signal:
        return float(a)
    ratio = signal / scale
    growth = math.log1p(float(ratio)) if ratio <= 1 else _log_rational(1 + ratio)
    target = -_log_rational(a)
    if growth and n >= target / growth:
        return 1.0
    if not growth or n.bit_length() > 1023:
        increment = n * ratio
        return 1.0 if increment >= target else math.exp(float(increment) - target)
    return math.exp(min(0.0, n * growth - target))


@dataclass(frozen=True)
class FeasibilityScreen:
    screen_pass: bool
    reason: str
    g_eff: Fraction
    signal_exceeds_upper: bool
    power_ceiling: float


def feasibility_screen(alpha_j, g_star, lower_l, upper_u, n_cap):
    """Apply the half-power screen only to an uncertain two-sided support."""
    lo, hi = _interval((lower_l, upper_u))
    a, g, n = _level(alpha_j), exact_number(g_star), _count(n_cap)
    if not lo < 0 < hi or g <= 0:
        raise ValueError("The screen requires l < 0 < u and a positive planning signal")
    effective = min(g, hi)
    ceiling = support_power_ceiling_float(a, effective, -lo, n)
    passed = ceiling >= 0.5
    if abs(ceiling - 0.5) <= 1e-9:
        passed = 2 * a * (1 + effective / -lo) ** n >= 1
    reason = "PASS" if passed else "BELOW_HALF_POWER"
    if g > hi:
        reason += "_SIGNAL_EXCEEDS_UPPER"
    return FeasibilityScreen(passed, reason, effective, g > hi, ceiling)


_FRACTIONS = (Fraction(1, 10), Fraction(1, 2), Fraction(9, 10), Fraction(99, 100))


def _decimal(ctx, q):
    return ctx.divide(q.numerator, q.denominator)


def _verified_crossing(xs, alpha):
    """Enclose wealth from below. Resolve fully rational ties exactly."""
    if all(not x or math.isqrt(t) ** 2 == t for t, x in enumerate(xs, 2)):
        products = [Fraction(1)] * 5
        for t, x in enumerate(xs, 2):
            if x:
                for k, lam in enumerate((*_FRACTIONS, Fraction(1, math.isqrt(t)))):
                    products[k] *= 1 + lam * x
        return alpha * sum(products) >= 5

    for precision in (48, 96, 192):
        down = Context(prec=precision, rounding=ROUND_FLOOR)
        up = Context(prec=precision, rounding=ROUND_CEILING)
        lower, upper = [Decimal(1)] * 5, [Decimal(1)] * 5
        for t, x in enumerate(xs, 2):
            if not x:
                continue
            for k, lam in enumerate(_FRACTIONS):
                factor = 1 + lam * x
                lower[k] = down.multiply(lower[k], _decimal(down, factor))
                upper[k] = up.multiply(upper[k], _decimal(up, factor))
            # sqrt rounds to nearest. Enclose it on both sides, reversing
            # the divisor bounds for negative observations.
            root = down.sqrt(Decimal(t))
            left, right = down.next_minus(root), up.next_plus(root)
            if x < 0:
                left, right = right, left
            low = down.add(1, down.divide(_decimal(down, x), right))
            high = up.add(1, up.divide(_decimal(up, x), left))
            lower[4] = down.multiply(lower[4], low)
            upper[4] = up.multiply(upper[4], high)
        if alpha * sum(map(Fraction, lower)) >= 5:
            return True
        if alpha * sum(map(Fraction, upper)) < 5:
            return False
    return False  # No provable crossing.


class _Betting:
    def __init__(self, lo, alpha):
        self.B, self.alpha = -lo, alpha
        self.threshold = -_log_rational(alpha)
        self.logs = [0.0] * 5
        self.xs = []
        self.log_wealth = 0.0

    def update(self, z):
        x = z / self.B
        self.xs.append(x)
        fractions = (0.1, 0.5, 0.9, 0.99, 1 / math.sqrt(len(self.xs) + 1))
        for k, lam in enumerate(fractions):
            if x > 10**300:
                step = math.log(lam) + _log_rational(x)
            else:
                step = math.log1p(lam * float(x))
            self.logs[k] += step
        peak = max(self.logs)
        self.log_wealth = peak + math.log(math.fsum(math.exp(y - peak) for y in self.logs) / 5)
        # Verify every proposed crossing and near ties on either side.
        return (self.log_wealth >= self.threshold - 1e-9
                and _verified_crossing(self.xs, self.alpha))


@lru_cache(maxsize=4096)
def _log_time(t):
    return Context(prec=40).ln(Decimal(1 + t))


class _EB:
    """Waudby-Smith & Ramdas, Theorem 2, equations (13) through (15).

    To see validity let y = X - m, with m predictable in [0, 1], and r = λy.
    Then r - log(1+r) = r² integral_0^1 t/(1+tr) dt. Since r >= -λ,
    this is at most y²[-log(1-λ)-λ]. Exponentiating and taking expectations
    bounds the one-step factor by exp(-a)(1+a) <= 1, a = λ(E[X]-m).
    Apply also to 1-X and split the two tails. The factors of four cancel.

    Round the predictable plug-ins to 40 decimal digits. Conditional validity
    holds for those predictors too. Enclose weighted observations and the
    penalty outwards, accumulating the numerator directly in cost units.
    """

    def __init__(self, lo, hi, alpha):
        self.lo, self.width = lo, hi - lo
        self.down = Context(prec=40, rounding=ROUND_FLOOR)
        self.up = Context(prec=40, rounding=ROUND_CEILING)
        self.log_term = self.up.ln(_decimal(self.up, 2 / alpha))
        self.penalty = self.up.next_plus(self.log_term)
        self.t = 0
        self.total = self.mu = Decimal("0.5")
        self.ss = Decimal("0.25")
        self.weight_lo = self.weight_hi = Decimal(0)
        self.sum_lo = self.sum_hi = Decimal(0)

    def update(self, z):
        down, up = self.down, self.up
        self.t += 1
        x = (z - self.lo) / self.width
        with localcontext(Context(prec=40)) as ctx:
            # ss is t times the previous regularized variance.
            lam = min(Decimal("0.5"), (2 * self.log_term / (self.ss * _log_time(self.t))).sqrt())
            residual = max(up.subtract(self.mu, _decimal(down, x)),
                           up.subtract(_decimal(up, x), self.mu))
            log_lo = down.next_minus(down.ln(down.subtract(1, lam)))
            psi = up.subtract(-log_lo, lam)
            self.penalty = up.add(self.penalty, up.multiply(up.multiply(residual, residual), psi))
            self.weight_lo = down.add(self.weight_lo, lam)
            self.weight_hi = up.add(self.weight_hi, lam)
            self.sum_lo = down.add(self.sum_lo, down.multiply(lam, _decimal(down, z)))
            self.sum_hi = up.add(self.sum_hi, up.multiply(lam, _decimal(up, z)))
            observation = _decimal(ctx, x)
            self.total += observation
            self.mu = self.total / (self.t + 1)
            self.ss += (observation - self.mu) ** 2

    def interval(self):
        if not self.t:
            raise ValueError("An empirical Bernstein interval needs observations")
        penalty = self.up.multiply(_decimal(self.up, self.width), self.penalty)
        left = self.down.subtract(self.sum_lo, penalty)
        right = self.up.add(self.sum_hi, penalty)
        lower = self.down.divide(left, self.weight_hi if left >= 0 else self.weight_lo)
        upper = self.up.divide(right, self.weight_lo if right >= 0 else self.weight_hi)
        return -upper_float(-Fraction(lower)), upper_float(Fraction(upper))


def empirical_bernstein_interval(values, lower_l, upper_u, alpha_j):
    """Two-sided time-uniform EB interval at the final visit in original units."""
    lo, hi = _interval((lower_l, upper_u))
    state = _EB(lo, hi, _level(alpha_j))
    count = 0
    for count, z in enumerate(values, 1):
        z = _number(z)
        assert_within_support(z, (lo, hi), "Z")
        if hi > lo:
            state.update(z)
    if not count:
        raise ValueError("Empty evaluation prefix")
    if lo == hi:
        return -upper_float(-lo), upper_float(hi)
    return state.interval()


@dataclass(frozen=True)
class InspectionResult:
    status: str
    patch: bool
    fallback_action: int
    paid_blocks: int
    unspent: int
    first_crossing_visit: int | None
    batch_overshoot: int
    statistical_status: str
    formal_fwer_guarantee: bool
    protection_scope: str
    target: str
    alpha_j: Fraction | None = None
    screen: FeasibilityScreen | None = None
    use_feasibility_screen: bool = False
    log_wealth: float | None = None
    interval: tuple[float, float] | None = None
    statistic: float | None = None
    fit_blocks: int = 0
    fit_crossings: tuple[int | None, int | None] | None = None

    @property
    def action(self):
        return self.fallback_action ^ int(self.patch)


def _batch(stream, size):
    observations = tuple(islice(stream, size))
    if len(observations) != size:
        raise ValueError("Incomplete dispatched batch")
    return observations


class _Site:
    """One selected sign's observation contract, independent of the stop rule."""

    def __init__(self, *, expected_b0, sign, lower_l=None, upper_u=None, support_bounds=None,
                 d_bounds=None, batch_size=1, n_cap=2048, target="Z"):
        self.expected_b0, self.sign = _number(expected_b0), _sign(sign)
        self.batch_size, self.n_cap = _budget(batch_size, n_cap)
        self.support_bounds = support_bounds
        if target not in ("Z", "D"):
            raise ValueError("The test target must be Z or D")
        self.target = target
        self.d_bounds = None if d_bounds is None else _interval(d_bounds)
        if support_bounds is not None:
            if not isinstance(support_bounds, PairedBounds):
                raise ValueError("Expected PairedBounds")
            for interval in support_bounds:
                _interval(interval)
            d_lo, d_hi = _interval(support_bounds.D)
            if self.d_bounds is not None:
                d_lo, d_hi = max(d_lo, self.d_bounds[0]), min(d_hi, self.d_bounds[1])
            self.d_bounds = _interval((d_lo, d_hi))
            if self.target == "Z":
                interval = support_bounds.Z_plus if self.sign == 1 else support_bounds.Z_minus
            else:
                interval = self.d_bounds
            if lower_l is not None or upper_u is not None:
                raise ValueError("Supply either PairedBounds or individual endpoints")
            lower_l, upper_u = interval
        elif target == "D" and lower_l is None and upper_u is None and self.d_bounds:
            lower_l, upper_u = self.d_bounds
        self.lo, self.hi = _interval((lower_l, upper_u))
        # For a change fallback the raw switching gain is -D.
        if target == "D" and self.sign == 1:
            self.lo, self.hi = -self.hi, -self.lo

    def _value(self, pair):
        keep, change = pair
        if self.support_bounds is not None:
            d, plus, minus = paired_values(keep, change, self.expected_b0, self.support_bounds)
            z = plus if self.sign == 1 else minus
        else:
            keep, change = _number(keep), _number(change)
            d = keep - change
            z = -self.sign * d - (keep + self.expected_b0) / 100
        if self.d_bounds is not None:
            assert_within_support(d, self.d_bounds, "D")
        value = z if self.target == "Z" else -self.sign * d
        assert_within_support(value, (self.lo, self.hi), self.target)
        return value

    def _result(self, status, paid=0, crossing=None, patch=False, **details):
        return InspectionResult(
            status, patch, int(self.sign == 1), paid, self.n_cap - paid, crossing,
            paid - crossing if crossing is not None else 0, self.statistical_status,
            self.formal_fwer_guarantee, self.protection_scope, self.target, **details,
        )


class _CertifiedInspector(_Site):
    """One fresh, conditional test. Supply g_star for the screened reference.

    The ungated diagnostic can still record the screen by supplying g_star
    with use_feasibility_screen=False. Allocate m_e before observing the fit.
    Explicit alpha_j overrides the default 0.05/m_e allocation.
    """

    formal_fwer_guarantee = True
    protection_scope = "conditional_on_fit"

    def __init__(self, *, m_e=1, alpha_j=None, g_star=None, use_feasibility_screen=True, **site):
        super().__init__(**site)
        self.alpha_j = _local_level(m_e) if alpha_j is None else _level(alpha_j)
        self.screen = None
        self.use_feasibility_screen = use_feasibility_screen
        if self.lo < 0 < self.hi:
            if g_star is not None:
                self.screen = feasibility_screen(self.alpha_j, g_star, self.lo, self.hi, self.n_cap)
            elif use_feasibility_screen and self.n_cap:
                raise ValueError("Screened tests require a prespecified g_star")

    def _start(self):
        if self.hi <= 0:
            return "IMPOSSIBLE_SKIP"
        if self.lo > 0:
            return "DETERMINISTIC_CERTIFIED"
        if not self.n_cap:
            return "BELOW_FIRST_LOOK"
        if self.use_feasibility_screen and self.screen and not self.screen.screen_pass:
            return "SCREEN_SKIP"
        return None

    def run(self, observations):
        status = self._start()
        details = dict(alpha_j=self.alpha_j, screen=self.screen,
                       use_feasibility_screen=self.use_feasibility_screen)
        if status:
            return self._result(status, patch=status == "DETERMINISTIC_CERTIFIED", **details)
        process = self._process() if self.lo < 0 else None
        return self._continue(process, observations, 0, details)

    def _step(self, process, value, details):
        if process is None:  # Zero lower endpoint under the null implies Z = 0 a.s.
            return value > 0
        return self._update(process, value, details)

    def _continue(self, process, observations, paid, details):
        stream = iter(observations)
        while paid < self.n_cap:
            # Validate even the discarded tail before releasing a decision.
            values = [self._value(pair) for pair in _batch(stream, self.batch_size)]
            for i, value in enumerate(values, 1):
                if self._step(process, value, details):
                    status = "PATCHED_ZERO_LOWER" if self.lo == 0 else "PATCHED"
                    return self._result(status, paid + self.batch_size, paid + i, True, **details)
            paid += self.batch_size
        return self._result("CAP_RETAIN", paid, **details)


class CertifiedMixtureBetting(_CertifiedInspector):
    """Equal mixture of four fixed fractions and one decreasing fraction.

    Set m_e before fitting. Supply g_star for screening or set
    use_feasibility_screen=False for the paired capped diagnostic.
    """

    statistical_status = "finite_sample_anytime_valid"

    def _process(self):
        return _Betting(self.lo, self.alpha_j)

    def _update(self, process, value, details):
        hit = process.update(value)
        details["log_wealth"] = process.log_wealth
        return hit


class EmpiricalBernsteinCS(_CertifiedInspector):
    """Two-sided anytime CS at alpha_j with the Equation (15) cap of 1/2."""

    statistical_status = "finite_sample_anytime_valid_support_dependent"

    def _process(self):
        return _EB(self.lo, self.hi, self.alpha_j)

    def _update(self, process, value, details):
        process.update(value)
        details["interval"] = process.interval()
        return details["interval"][0] > 0


def development_variance(same_intervention_and_size, pooled=()):
    """Freeze v0 using only positive development variances, then one cost unit squared."""
    for source in (same_intervention_and_size, pooled):
        values = [exact_number(v) for v in source]
        positive = [v for v in values if v > 0]
        if positive:
            return median(positive)
    return Fraction(1)


class _Moments:
    """Exact sufficient statistics for raw and regularized paired racing."""

    def __init__(self):
        self.n = 0
        self.total = self.squares = Fraction()

    def add(self, x):
        self.n += 1
        self.total += x
        self.squares += x * x

    def look(self, switch, retain, *, orientation=1, v0=None):
        """Compare the squared statistic exactly, rounding only for reporting."""
        residual = self.squares - self.total**2 / self.n
        if v0 is not None:
            variance = (4 * v0 + residual) / (self.n + 3)
        else:
            variance = residual / (self.n - 1)
        if not self.total:
            return False, 0.0
        direction = 1 if self.total * orientation > 0 else -1
        if not variance:
            return True, direction * math.inf
        squared = self.total**2 / (self.n * variance)
        threshold = switch if direction > 0 else retain
        return squared >= threshold**2, direction * math.sqrt(squared)


class VarianceAdaptiveInspector(_Site):
    """Heuristic studentized racing with no looks inside a batch."""

    statistical_status = HEURISTIC
    formal_fwer_guarantee = False
    protection_scope = "none"

    def __init__(self, *, v_0, t, **site):
        super().__init__(**site)
        self.v_0, self.t = exact_number(v_0), exact_number(t)
        if self.v_0 <= 0 or t not in (2, 3, 4):
            raise ValueError("Require positive v_0 and a development threshold in {2, 3, 4}")

    def run(self, observations):
        if self.n_cap < 8:
            return self._result("BELOW_FIRST_LOOK")
        stream, moments = iter(observations), _Moments()
        while moments.n < self.n_cap:
            for pair in _batch(stream, self.batch_size):
                moments.add(self._value(pair))
            if moments.n >= 8:
                stop, score = moments.look(self.t, self.t, v0=self.v_0)
                if stop:
                    status = "PATCHED" if score > 0 else "EARLY_RETAIN"
                    return self._result(status, moments.n, moments.n, score > 0, statistic=score)
        return self._result("CAP_RETAIN", moments.n, statistic=score)


class SimultaneousReuseCertified:
    """Open both directional processes before fitting and continue only the selected one.

    n_fit counts mandatory complete fit blocks, n_cap is the additional fresh
    inspection allowance. The caller selects s_hat using only fit information.
    A callable receives the local fit prefix after both tests have observed it.

    Any selected false patch implies some true directional null crossed.
    A union bound over the 2*m_e prespecified processes costs at most 0.05
    unconditionally. Conditioning on the fit could invalidate that argument.
    """

    protection_scope = "unconditional_over_fit_and_inspection"
    statistical_status = CertifiedMixtureBetting.statistical_status
    formal_fwer_guarantee = True

    def __init__(self, *, m_e, expected_b0, support_bounds, n_fit, n_cap, batch_size=1):
        self.alpha_dir = _local_level(m_e, directions=2)
        self.batch_size, self.n_fit = _budget(batch_size, n_fit)
        self.batch_size, total = _budget(batch_size, self.n_fit + _count(n_cap))
        self.tests = {
            s: CertifiedMixtureBetting(
                sign=s, expected_b0=expected_b0, support_bounds=support_bounds,
                alpha_j=self.alpha_dir, batch_size=batch_size, n_cap=total,
                use_feasibility_screen=False,
            ) for s in (1, -1)
        }

    def run(self, fit_observations, post_fit_observations, s_hat):
        status = {s: test._start() for s, test in self.tests.items()}
        processes = {s: test._process() if not status[s] and test.lo < 0 else None
                     for s, test in self.tests.items()}
        details = {s: dict(alpha_j=self.alpha_dir, fit_blocks=self.n_fit) for s in self.tests}
        crossings = {1: None, -1: None}
        prefix, stream = [], iter(fit_observations)
        while len(prefix) < self.n_fit:
            for pair in _batch(stream, self.batch_size):
                prefix.append(pair)
                for s, test in self.tests.items():
                    value = test._value(pair)
                    if not status[s] and test._step(processes[s], value, details[s]):
                        crossings[s] = len(prefix)
                        status[s] = "PATCHED_ZERO_LOWER" if test.lo == 0 else "PATCHED"
        selected = _sign(s_hat(tuple(prefix)) if callable(s_hat) else s_hat)
        test, reason = self.tests[selected], status[selected]
        if reason:
            result = test._result(reason, self.n_fit, crossings[selected],
                                  reason == "DETERMINISTIC_CERTIFIED" or crossings[selected] is not None,
                                  **details[selected])
        else:
            result = test._continue(processes[selected], post_fit_observations, self.n_fit,
                                    details[selected])
        return replace(result, protection_scope=self.protection_scope,
                       fit_crossings=(crossings[1], crossings[-1]))


def _fallback_sign(action):
    if action not in (0, 1):
        raise ValueError("Expected an incumbent or frozen binary dev-rule action")
    return 2 * int(action) - 1


class DirectLocalBetting(CertifiedMixtureBetting):
    """No fit. Test the raw switching gain by default or materiality with target='Z'."""

    protection_scope = "fixed_fallback"

    def __init__(self, *, fallback_action=0, target="D", n_cap=TOTAL_CAP,
                 use_feasibility_screen=False, **site):
        super().__init__(sign=_fallback_sign(fallback_action), target=target, n_cap=n_cap,
                         use_feasibility_screen=use_feasibility_screen, **site)


class DirectLocalVA(VarianceAdaptiveInspector):
    """Local batch-end racing spending up to the common total allowance."""

    def __init__(self, *, fallback_action=0, target="D", n_cap=TOTAL_CAP, **site):
        super().__init__(sign=_fallback_sign(fallback_action), target=target, n_cap=n_cap, **site)


@dataclass(frozen=True)
class PortfolioResult:
    actions: tuple[int, ...]
    paid_blocks: tuple[int, ...]
    unspent: tuple[int, ...]
    statuses: tuple[str, ...]
    fit_blocks: tuple[int, ...]
    fitted: tuple[int, ...] | None = None
    rule_id: str | int | None = None
    purchases: tuple[int, ...] = ()
    posterior_means: tuple[float, ...] | None = None
    statistical_status: str = HEURISTIC
    formal_fwer_guarantee: bool = False


class _Portfolio:
    """Accept a frozen RuleProjection or binary rows in original index order."""

    statistical_status = HEURISTIC
    formal_fwer_guarantee = False

    def __init__(self, rules, *, expected_b0, support_bounds, batch_size, n_cap):
        self.b, self.cap = _budget(batch_size, n_cap)
        self.bounds = tuple(support_bounds)
        self.b0 = tuple(map(_number, expected_b0))
        self.m = len(self.bounds)
        if not self.m or len(self.b0) != self.m:
            raise ValueError("Supply offsets and support for each site")
        for bounds in self.bounds:
            if not isinstance(bounds, PairedBounds):
                raise ValueError("Expected a PairedBounds per network")
            for interval in bounds:
                _interval(interval)
        if isinstance(rules, RuleProjection):
            self.eligible = rules.eligibility_mask
            self.rows = {name: rules.vectors[name] for name in rules.rule_ids}
        else:
            self.eligible = (True,) * self.m
            self.rows = {i: tuple(row) for i, row in enumerate(rules)}
        if (len(self.eligible) != self.m or not self.rows or
                any(len(row) != self.m or any(a not in (0, 1) for a in row)
                    for row in self.rows.values())):
            raise ValueError("The public library must have one binary column per network")

    def _streams(self, observations):
        streams = tuple(map(iter, observations))
        if len(streams) != self.m:
            raise ValueError("One stream per network is required")
        return streams

    def _draw(self, streams, j):
        return tuple(paired_values(k, c, self.b0[j], self.bounds[j])[0]
                     for k, c in _batch(streams[j], self.b))

    def _unspent(self, paid):
        return tuple(self.cap - n if eligible else 0 for n, eligible in zip(paid, self.eligible))


class PooledPlusLocalOverrideDES(_Portfolio):
    """Fit once and reuse raw D without any post-selection FWER claim.

    First look at the end of the balanced fit if n >= 2, then only at
    complete batch ends. A constant nonzero sample has infinite raw score
    in its own direction. A constant zero sample is neutral.
    """

    @staticmethod
    def grid():
        """All symmetric and asymmetric thresholds and a no-override arm per prefix."""
        for frac in (0, 0.25, 0.5, 1):
            yield dict(f_frac=frac, skip_override=True)
            for switch, retain in product((2, 3, 4), repeat=2):
                yield dict(f_frac=frac, t_patch=switch, t_retain=retain)

    def __init__(self, rules, *, f, f_frac, dev_rule=None, t_patch=3, t_retain=3,
                 skip_override=False, batch_size=4, n_cap=TOTAL_CAP, **catalog):
        super().__init__(rules, batch_size=batch_size, n_cap=n_cap, **catalog)
        if f not in (4, 16, 32) or f_frac not in (0, 0.25, 0.5, 1):
            raise ValueError("Invalid fit size or prefix fraction")
        self.n_fit = self.b * math.ceil(exact_number(f_frac) * f / self.b)
        if self.n_fit > self.cap or (not self.n_fit and dev_rule not in self.rows):
            raise ValueError("Require a funded fit or a frozen zero-fit development rule ID")
        self.t_patch, self.t_retain = map(exact_number, (t_patch, t_retain))
        if min(self.t_patch, self.t_retain) <= 0:
            raise ValueError("Thresholds must be positive")
        self.dev_rule, self.skip_override = dev_rule, skip_override

    def run(self, fit_streams, inspection_streams):
        fit, fresh = self._streams(fit_streams), self._streams(inspection_streams)
        moments = [_Moments() for _ in self.bounds]
        for j, eligible in enumerate(self.eligible):
            if eligible:
                while moments[j].n < self.n_fit:
                    for d in self._draw(fit, j):
                        moments[j].add(d)
        fit_counts = tuple(m.n for m in moments)
        # Balanced fit counts give a common denominator across the eligible sites.
        rule_id = self.dev_rule
        if self.n_fit:
            rule_id = max(self.rows, key=lambda r: sum(
                a * m.total for a, m in zip(self.rows[r], moments)
            ))
        fitted = self.rows[rule_id]
        actions, statuses = list(fitted), []
        for j, m in enumerate(moments):
            if not self.eligible[j]:
                actions[j] = 0
                statuses.append("STRUCTURAL_TIE")
                continue
            if self.skip_override or self.cap < 2:
                statuses.append("SKIP_OVERRIDE" if self.skip_override else "BELOW_FIRST_LOOK")
                continue
            while True:
                if m.n >= 2:
                    stop, score = m.look(self.t_patch, self.t_retain, orientation=1 - 2 * fitted[j])
                    if stop:
                        actions[j] ^= int(score > 0)
                        statuses.append("PATCHED" if score > 0 else "EARLY_RETAIN")
                        break
                if m.n == self.cap:
                    statuses.append("CAP_RETAIN")
                    break
                for d in self._draw(fresh, j):
                    m.add(d)
        paid = tuple(m.n for m in moments)
        return PortfolioResult(tuple(actions), paid, self._unspent(paid), tuple(statuses),
                               fit_counts, fitted, rule_id)


def _cdf(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def _local_value(low, high, p, sd, gain):
    """Integrate the positive posterior mean after one Gaussian batch.

    Conditional on either component with current mean m, the updated mean
    is m + gain*(y-m). The mixture mean increases in the batch mean y.
    Bisect its unique zero and use truncated normal first moments above it.
    """
    left, right = -(1 - gain) * high / gain, -(1 - gain) * low / gain
    if p == 0 or p == 1:
        cutoff = left if p else right
    else:
        odds = math.log(p) - math.log1p(-p)
        slope = (high - low) / sd**2
        for _ in range(60):
            y = (left + right) / 2
            if y == left or y == right:
                break
            logit = odds + slope * (y - (high + low) / 2)
            e = math.exp(-abs(logit))
            post = (1 if logit >= 0 else e) / (1 + e)
            if gain * y + (1 - gain) * (low + (high - low) * post) > 0:
                right = y
            else:
                left = y
        cutoff = (left + right) / 2

    def moment(mean):
        z = (mean - cutoff) / sd
        return mean * _cdf(z) + gain * sd * math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)

    return p * moment(high) + (1 - p) * moment(low)


class ContextualRSDES(_Portfolio):
    """Normal-conjugate mixture with independent flips around a public rule.

    Pick one distinct action vector uniformly. Flip its signs independently
    with probability eps. For resulting latent sign T_j, put a normal prior
    on the true D mean with mean T_j * prior_scale * sigma_j and variance
    sigma_j². Conditional observations have variance sigma_j² as well.
    Supply dev_variance = sigma_j² (scalar or vector) frozen on development.

    Decisions maximize posterior expected savings, retaining on zero. Buy
    the first catalog maximizer of strictly positive one-batch net value.
    This is a model-based comparator without a frequentist guarantee.
    """

    def __init__(self, rules, *, eps, dev_variance, F, c_j, prior_scale=1, batch_size=4,
                 n_cap=TOTAL_CAP, **catalog):
        super().__init__(rules, batch_size=batch_size, n_cap=n_cap, **catalog)
        self.F = float(exact_number(F))
        self.variance = np.broadcast_to(np.asarray(dev_variance, dtype=float), (self.m,)).copy()
        self.prices = np.broadcast_to(np.asarray(c_j, dtype=float), (self.m,)).copy()
        if (not 0 <= eps <= 0.5 or self.F <= 0 or exact_number(prior_scale) <= 0
                or not np.isfinite(self.variance).all() or np.any(self.variance <= 0)
                or not np.isfinite(self.prices).all() or np.any(self.prices < 0)):
            raise ValueError("Require a flip probability in [0, 1/2], positive scales and valid prices")
        self.magnitude = float(prior_scale) * np.sqrt(self.variance)
        distinct = tuple(dict.fromkeys(self.rows.values()))
        # Swap the same two weights so complementary prototypes retain exact
        # symmetry, including when the flip probability is zero.
        flip = math.log(eps) if eps else -math.inf
        match = math.log1p(-float(eps))
        self.log_plus = np.where(distinct, match, flip)
        self.log_minus = np.where(distinct, flip, match)

    def _posterior(self, n, sums):
        # Marginal log likelihood ratio of the positive to negative component.
        log_bf = 2 * self.magnitude * sums / (self.variance * (1 + n))
        joint = self.log_plus + log_bf
        evidence = np.logaddexp(joint, self.log_minus)
        log_weights = evidence.sum(axis=1)
        weights = np.exp(log_weights - log_weights.max())
        weights /= weights.sum()
        plus = np.exp(joint - evidence)
        minus = np.exp(self.log_minus - evidence)
        high = (sums + self.magnitude) / (1 + n)
        low = (sums - self.magnitude) / (1 + n)
        conditional = plus * high + minus * low
        conditional[:, np.logical_not(self.eligible)] = 0
        means = weights @ conditional
        # Entry jk is E[1{T_j=+} * D_k | data], for k distinct from j.
        joint_high = plus.T @ (weights[:, None] * conditional)
        joint_low = minus.T @ (weights[:, None] * conditional)
        mass = weights @ plus
        return means, low, high, mass / (mass + weights @ minus), joint_low, joint_high

    def _value(self, j, count, posterior):
        means, low, high, prob, joint_low, joint_high = posterior
        a, b = float(low[j]), float(high[j])
        var = self.variance[j] / (1 + count)
        sd = math.sqrt(var + self.variance[j] / self.b)
        local = _local_value(a, b, float(prob[j]), sd, var / sd**2)
        improvement = local - max(0.0, means[j])
        # At k != j a switch is possible only for opposite conditional
        # means. Cancel the predictive density in expected positive utility.
        # Equal-variance component densities cross at a single threshold.
        for k in range(self.m):
            u, v = float(joint_low[j, k]), float(joint_high[j, k])
            if k == j or not (u < 0 < v or v < 0 < u):
                continue
            cutoff = (a + b) / 2 + sd**2 * (math.log(abs(u)) - math.log(abs(v))) / (b - a)
            direction = 1 if v > 0 else -1
            after = u * _cdf(direction * (a - cutoff) / sd) + v * _cdf(direction * (b - cutoff) / sd)
            improvement += after - max(0.0, means[k])
        return self.F * max(0.0, improvement) - self.b * self.prices[j]

    def run(self, observations):
        streams = self._streams(observations)
        n, sums = np.zeros(self.m, dtype=int), np.zeros(self.m)
        purchases = []
        while True:
            posterior = self._posterior(n, sums)
            candidates = [j for j in range(self.m) if self.eligible[j] and n[j] < self.cap]
            if not candidates:
                break
            gains = {j: self._value(j, n[j], posterior) for j in candidates}
            chosen = max(gains, key=gains.get)
            if gains[chosen] <= 0:
                break
            sums[chosen] += float(sum(self._draw(streams, chosen)))
            n[chosen] += self.b
            purchases.append(chosen)
        paid = tuple(map(int, n))
        statuses = tuple("STRUCTURAL_TIE" if not eligible else
                         "CAP" if count == self.cap else "NONPOSITIVE_GAIN"
                         for count, eligible in zip(paid, self.eligible))
        means = tuple(map(float, posterior[0]))
        return PortfolioResult(tuple(int(x > 0) for x in means), paid, self._unspent(paid),
                               statuses, (0,) * self.m, purchases=tuple(purchases),
                               posterior_means=means)
