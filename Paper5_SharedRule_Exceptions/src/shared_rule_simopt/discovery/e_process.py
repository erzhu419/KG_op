"""Structural falsification, predictable spending, and proposal staging.

The standalone processes verify analytical traces only. Funded tests use the
ledger's pre-reveal registrations and persistent, receipt-driven state.
A structural crossing grants no decision certification.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction
from math import exp
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

from shared_rule_simopt.contracts.rule_contract import Number, exact_number, normalize_token
from shared_rule_simopt.discovery._bounds import log_interval, upper_float

if TYPE_CHECKING:
    from shared_rule_simopt.decision_risk.gates_and_reuse import LifecycleResourceController


def _probability(alpha: Number) -> Fraction:
    level = exact_number(alpha)
    if not 0 < level < 1:
        raise ValueError("The allocated level must be strictly between zero and one")
    return level


class _Process:
    """One pending prediction per reveal and a sticky rejection indicator."""

    def __init__(self, L: Number, alpha: Number):
        self._L = exact_number(L)
        if self._L <= 0:
            raise ValueError("Require a positive contrast bound")
        self._level = _probability(alpha)
        self._pending = None
        self._invalid = False
        self._rejected = False

    @property
    def rejected(self) -> bool:
        return self._rejected

    def _plan(self, prediction) -> None:
        if self._invalid:
            raise ValueError("Cannot resume after an envelope violation")
        if self._pending is not None:
            raise ValueError("Cannot replace a pending prediction")
        self._pending = prediction

    def _consume(self, z: Number):
        if self._pending is None:
            raise ValueError("Register a prediction before the reveal")
        prediction, self._pending = self._pending, None
        try:
            value = exact_number(z)
            if abs(value) > self._L:
                raise ValueError("The contrast violates its registered envelope")
        except ValueError:
            self._invalid = True
            raise
        return prediction, value


class BoundedBetting(_Process):
    """Exact linear betting against a nonpositive conditional mean."""

    def __init__(self, L: Number, alpha: Number):
        super().__init__(L, alpha)
        self._wealth = Fraction(1)

    @staticmethod
    def increment(L: Fraction, bet: Fraction, z: Fraction) -> Fraction:
        """Factor for one bounded contrast and a previously committed bet."""
        L, bet, z = map(exact_number, (L, bet, z))
        if L <= 0 or abs(z) > L:
            raise ValueError("The contrast violates its registered envelope")
        if not 0 <= bet <= 1:
            raise ValueError("The bet must be in [0, 1]")
        return 1 + bet * z / L

    @property
    def value(self) -> Fraction:
        return self._wealth

    def plan(self, bet: Number) -> None:
        fraction = exact_number(bet)
        if not 0 <= fraction <= 1:
            raise ValueError("The bet must be in [0, 1]")
        self._plan(fraction)

    def update(self, z: Number) -> Fraction:
        bet, contrast = self._consume(z)
        factor = self.increment(self._L, bet, contrast)
        self._wealth *= factor
        self._rejected |= self._level * self._wealth >= 1
        return factor


def _directed(ctx: Context, value: Fraction) -> Decimal:
    return ctx.divide(value.numerator, value.denominator)


class WitnessMixture(_Process):
    """Mix exact rational log increments with outward enclosures of exp."""

    def __init__(
        self, L: Number, alpha: Number, weights: Mapping[str, Number], gaps: Mapping[str, Number]
    ):
        super().__init__(L, alpha)
        raw = {w: exact_number(weight) for w, weight in weights.items()}
        total = sum(raw.values(), Fraction())
        if raw.keys() != gaps.keys() or abs(total - 1) > Fraction(1, 10**14):
            raise ValueError("Require the same witnesses and normalized mixture weights")
        self._ratio = {w: exact_number(gaps[w]) / self._L for w in raw}
        for w in raw:
            normalize_token(w)
            if not 0 < raw[w] <= 1 or not 0 < self._ratio[w] <= 1:
                raise ValueError("Invalid weight or drift")
        self.weights = MappingProxyType({w: p / total for w, p in raw.items()})
        self._exponents = {w: Fraction() for w in raw}
        self._lower = Decimal(1)

    @property
    def value(self) -> float:
        """Display only. Crossing decisions use the directed Decimal interval."""
        return float(self._lower)

    def plan(self, witness: str) -> None:
        normalize_token(witness)
        if witness not in self._ratio:
            raise ValueError("Unregistered witness")
        self._plan(witness)

    def _endpoint(self, precision: int, rounding: str) -> tuple[Decimal, Decimal]:
        """Enclose both wealth and its product with the exact allocated level."""
        ctx = Context(prec=precision, rounding=rounding, Emin=MIN_EMIN, Emax=MAX_EMAX)
        total = Decimal(0)
        for w, exponent in self._exponents.items():
            component = Decimal(1)
            if exponent:
                # Decimal.exp rounds to nearest even in a directed context.
                # Monotonicity and one neighboring representable number enclose it.
                nearest = ctx.exp(_directed(ctx, exponent))
                component = (max(Decimal(0), ctx.next_minus(nearest))
                             if rounding == ROUND_FLOOR else ctx.next_plus(nearest))
            term = ctx.multiply(_directed(ctx, self.weights[w]), component)
            total = ctx.add(total, term)
        return total, ctx.multiply(_directed(ctx, self._level), total)

    def update(self, z: Number) -> float:
        """Advance one component and return its approximate factor for display."""
        witness, contrast = self._consume(z)
        ratio = self._ratio[witness]
        increment = ratio * (contrast / self._L) - ratio**2 / 2
        self._exponents[witness] += increment
        # A still ambiguous result at the precision limit cannot certify rejection.
        for precision in (50, 100, 200, 400, 800, 1600, 3200):
            self._lower, lower = self._endpoint(precision, ROUND_FLOOR)
            if lower >= 1:
                self._rejected = True
                break
            _, upper = self._endpoint(precision, ROUND_CEILING)
            if upper < 1:
                break
        return exp(float(increment))

    def visit_bound(self, witness: str, q: Number = 1) -> float:
        """Round expected visits (or rounds at routing floor q) outward."""
        q = exact_number(q)
        if not 0 < q <= 1 or witness not in self.weights:
            raise ValueError("Invalid routing floor or witness")
        ratio = self._ratio[witness]
        scale = 2 / (ratio**2 * q)
        mass = self._level * self.weights[witness]
        precision = 64
        while True:
            # Negating the logarithm reverses its enclosure. Include the
            # overshoot and routing factor before the single float conversion.
            lo, hi = log_interval(mass, precision)
            bound = upper_float(scale * (ratio - lo))
            if upper_float(scale * (ratio - hi)) == bound:
                return bound
            precision *= 2


class LifetimeAlphaAllocator:
    """One path's births. LifecycleResourceController persists the path across restarts."""

    def __init__(self, alpha_F: Number, method: str = "summable_harmonic"):
        self._alpha = _probability(alpha_F)
        if method not in {"summable_harmonic", "prefix_code"}:
            raise ValueError("Unknown allocation method")
        self._method = method
        self._levels: dict[str, Fraction] = {}
        self._spent = Fraction()
        self._codes: set[str] = set()

    @property
    def spent(self) -> Fraction:
        return self._spent

    def allocate(self, node_id: str, code: str | None = None) -> Fraction:
        normalize_token(node_id)
        if node_id in self._levels:
            raise ValueError("Each birth requires a new identifier")
        if self._method == "summable_harmonic":
            if code is not None:
                raise ValueError("Codes require prefix_code spending")
            i = len(self._levels) + 1
            level = self._alpha / (i * (i + 1))
        else:
            if not isinstance(code, str) or not code or set(code) - {"0", "1"}:
                raise ValueError("Provide a nonempty binary code for every node")
            if any(s.startswith(code) or code.startswith(s) for s in self._codes):
                raise ValueError("All lifetime codes must be prefix-free")
            level = self._alpha / (1 << len(code))
        if not 0 < level <= self._alpha - self._spent:
            raise ValueError("Allocation exceeds the remaining lifetime level")
        self._spent += level
        self._levels[node_id] = level
        if code is not None:
            self._codes.add(code)
        return level


def _covers_bias(limit: Fraction, power: Fraction, moment: Fraction, bias: Fraction) -> bool:
    """Certify bias >= moment / limit**power for an exact positive power."""
    if moment == 0 or limit == 1:
        return bias >= moment
    if bias <= 0:
        return False
    m, n = power.as_integer_ratio()
    if n == 1 and m <= 1024:
        return bias >= moment / limit**m

    # Bound the correction relative to the allowance on the log scale. This
    # avoids both nonintegral float powers and enormous integer exponents.
    ratio = moment / bias
    precision = 64
    while True:
        lo, hi = log_interval(limit, precision)
        ratio_lo, ratio_hi = log_interval(ratio, precision)
        if ratio_hi <= power * lo:
            return True
        if ratio_lo > power * hi:
            return False
        # Resolve exact roots (e.g. sqrt(4) = 2). With coprime m,n, equality
        # requires ratio and limit to be m-th and n-th powers of one rational.
        # Their bit lengths rule this out for large binary-float exponents.
        if (m <= max(ratio.numerator, ratio.denominator).bit_length()
                and n <= max(limit.numerator, limit.denominator).bit_length()):
            return ratio**n <= limit**m
        precision *= 2


@dataclass(frozen=True)
class ClippingGuard:
    """Freeze a clipped estimand or pay a one-sided bias allowance.

    For the original mean require conditional E|Z|^p <= V. The increase
    from clipping is at most |Z|^p / limit^(p-1), hence subtract the
    registered allowance from every increment before using bounded betting.
    """

    limit: Number
    estimand: str = "mean"
    moment_order: Number | None = None
    moment_bound: Number | None = None
    bias_allowance: Number | None = None

    def __post_init__(self):
        for name in ("limit", "moment_order", "moment_bound", "bias_allowance"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, exact_number(value))
        if self.limit is None or self.limit <= 0:
            raise ValueError("Expected a positive finite limit")
        p, V, bias = self.moment_order, self.moment_bound, self.bias_allowance
        if self.estimand == "clipped_mean":
            if (p, V, bias) != (None, None, None):
                raise ValueError("No original-mean correction for a clipped estimand")
            return
        if self.estimand != "mean" or p is None or V is None or bias is None:
            raise ValueError("Clipping the original mean requires a moment bound and bias allowance")
        if p <= 1 or V < 0:
            raise ValueError("Require a finite conditional moment envelope of order p > 1")
        if not _covers_bias(self.limit, p - 1, V, bias):
            raise ValueError("Insufficient clipping bias allowance")

    @property
    def L(self) -> Fraction:
        return self.limit + (self.bias_allowance or 0)

    def contrast(self, z: Number) -> Fraction:
        value = exact_number(z)
        return min(self.limit, max(-self.limit, value)) - (self.bias_allowance or 0)


@dataclass(frozen=True)
class ExposureGate:
    decision: str
    schedule_kind: str


def exposure_gate(remaining_affected_exposure: Number, schedule_kind: str) -> ExposureGate:
    if schedule_kind not in {"known_schedule", "forecast"}:
        raise ValueError("Unknown exposure source")
    remaining_affected_exposure = exact_number(remaining_affected_exposure)
    if remaining_affected_exposure < 0:
        raise ValueError("Invalid remaining exposure")
    decision = "ADMIT" if remaining_affected_exposure else "DECLINE_BEFORE_DISPATCH"
    return ExposureGate(decision, schedule_kind)


class ProposalTransaction:
    """Stage structure alone. All paid actions go directly to the durable controller.

    Within a context manager commit requests publication on normal exit only.
    """

    def __init__(self, controller: LifecycleResourceController):
        self._controller = controller
        self._patches: dict[str, str] = {}
        self._managed = self._approved = self._closed = False

    def _check_open(self):
        if self._closed or self._approved:
            raise ValueError("Transaction already finalized")

    def __enter__(self):
        self._check_open()
        if self._managed:
            raise ValueError("Cannot nest the same transaction")
        self._managed = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None and self._approved:
            self._publish()
        elif not self._closed:
            self.rollback()

    def stage(self, node_id: str, patch: str) -> None:
        self._check_open()
        normalize_token(node_id)
        if not isinstance(patch, str) or not patch.strip():
            raise ValueError("Require a nonempty patch")
        self._patches[node_id] = patch

    def _publish(self) -> None:
        try:
            self._controller.commit_structure(self._patches)
        finally:
            self.rollback()

    def commit(self) -> None:
        self._check_open()
        self._approved = True
        if not self._managed:
            self._publish()

    def rollback(self) -> None:
        self._patches.clear()
        self._closed = True
        self._approved = False
