"""Structural falsification, predictable spending, and proposal staging.

Call plan before the corresponding sealed block is revealed. The caller supplies
the registered oriented contrast and must respect the ledger's release order.
An e-process crossing concerns the structural null only.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import MAX_EMAX, MIN_EMIN, ROUND_FLOOR, Context, Decimal
from math import exp, fsum, inf, isclose, isfinite, ldexp, log
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from shared_rule_simopt.decision_risk.gates_and_reuse import LifecycleResourceController


def _probability(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("The allocated level must be strictly between zero and one")


def _positive(value: float) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError("Expected a positive finite value")


class _Process:
    """One pending prediction per reveal and a sticky rejection indicator."""

    def __init__(self, L: float, alpha: float):
        _positive(L)
        _probability(alpha)
        self._L = L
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

    def _consume(self, z: float):
        if self._pending is None:
            raise ValueError("Register a prediction before the reveal")
        prediction, self._pending = self._pending, None
        if not abs(z) <= self._L:
            self._invalid = True
            raise ValueError("The contrast violates its registered envelope")
        return prediction


class BoundedBetting(_Process):
    """A predictable linear bet against a nonpositive conditional mean.

    Round wealth downward at finite precision. Compare alpha times wealth
    directly to one so log rounding cannot create a spurious crossing.
    """

    def __init__(self, L: float, alpha: float):
        super().__init__(L, alpha)
        self._arithmetic = Context(prec=50, rounding=ROUND_FLOOR, Emin=MIN_EMIN, Emax=MAX_EMAX)
        self._level = Decimal.from_float(float(alpha))
        self._scale = Decimal.from_float(float(L))
        self._wealth = Decimal(1)

    @property
    def value(self) -> float:
        return float(self._wealth)

    def plan(self, bet: float) -> None:
        if not 0 <= bet <= 1:
            raise ValueError("The bet must be in [0, 1]")
        self._plan(bet)

    def update(self, z: float) -> float:
        bet = Decimal.from_float(float(self._consume(z)))
        ctx = self._arithmetic
        ratio = ctx.divide(Decimal.from_float(float(z)), self._scale)
        factor = ctx.add(1, ctx.multiply(bet, ratio))
        self._wealth = ctx.multiply(self._wealth, factor)
        self._rejected |= ctx.multiply(self._level, self._wealth) >= 1
        return float(factor)


class WitnessMixture(_Process):
    """Mix wealth, preserving the wealth of every unvisited witness."""

    def __init__(
        self, L: float, alpha: float, weights: Mapping[str, float], gaps: Mapping[str, float]
    ):
        super().__init__(L, alpha)
        total = fsum(weights.values())
        if weights.keys() != gaps.keys() or not isclose(total, 1, abs_tol=1e-14, rel_tol=0):
            raise ValueError("Require the same witnesses and normalized mixture weights")
        if any(not w or not 0 < weights[w] <= 1 or not 0 < gaps[w] <= L for w in weights):
            raise ValueError("Invalid witness, weight or drift")
        self.weights = MappingProxyType({w: weights[w] / total for w in weights})
        self._threshold = -log(alpha)
        self._log_value = 0.0
        self._ratio = {w: gaps[w] / L for w in weights}
        self._log_components = {w: log(p) for w, p in self.weights.items()}

    @property
    def value(self) -> float:
        try:
            return exp(self._log_value)
        except OverflowError:
            return inf

    def plan(self, witness: str) -> None:
        if witness not in self._ratio:
            raise ValueError("Unregistered witness")
        self._plan(witness)

    def update(self, z: float) -> float:
        """Advance one component and return that component's factor."""
        witness = self._consume(z)
        ratio = self._ratio[witness]
        increment = ratio * (z / self._L) - ratio**2 / 2
        self._log_components[witness] += increment
        peak = max(self._log_components.values())
        total = fsum(exp(v - peak) for v in self._log_components.values())
        self._log_value = peak + log(total)
        self._rejected |= self._log_value >= self._threshold
        return exp(increment)

    def visit_bound(self, witness: str, q: float = 1) -> float:
        """Expected visits, or expected rounds with a conditional routing floor q."""
        if not 0 < q <= 1 or witness not in self.weights:
            raise ValueError("Invalid routing floor or witness")
        ratio = self._ratio[witness]
        if ratio**2 == 0:
            return inf
        return 2 * (self._threshold - log(self.weights[witness]) + ratio) / ratio**2 / q


class LifetimeAlphaAllocator:
    """One path's births. LifecycleResourceController persists the path across restarts."""

    def __init__(self, alpha_F: float, method: str = "summable_harmonic"):
        _probability(alpha_F)
        if method not in {"summable_harmonic", "prefix_code"}:
            raise ValueError("Unknown allocation method")
        self._alpha = alpha_F
        self._method = method
        self._levels: dict[str, float] = {}
        self._codes: set[str] = set()

    @property
    def spent(self) -> float:
        return fsum(self._levels.values())

    def allocate(self, node_id: str, code: str | None = None) -> float:
        if not node_id or node_id in self._levels:
            raise ValueError("Each birth requires a new identifier")
        if self._method == "summable_harmonic":
            if code is not None:
                raise ValueError("Codes require prefix_code spending")
            i = len(self._levels) + 1
            level = self._alpha / (i * (i + 1))
        else:
            if not code or not isinstance(code, str) or set(code) - {"0", "1"}:
                raise ValueError("Provide a nonempty binary code for every node")
            if any(s.startswith(code) or code.startswith(s) for s in self._codes):
                raise ValueError("All lifetime codes must be prefix-free")
            level = ldexp(self._alpha, -len(code))
        _probability(level)
        self._levels[node_id] = level
        if code is not None:
            self._codes.add(code)
        return level


@dataclass(frozen=True)
class ClippingGuard:
    """Freeze a clipped estimand or pay a one-sided bias allowance.

    For the original mean require conditional E|Z|^p <= V. The increase
    from clipping is at most |Z|^p / limit^(p-1), hence subtract the
    registered allowance from every increment before using bounded betting.
    """

    limit: float
    estimand: str = "mean"
    moment_order: float | None = None
    moment_bound: float | None = None
    bias_allowance: float | None = None

    def __post_init__(self):
        _positive(self.limit)
        p, V, bias = self.moment_order, self.moment_bound, self.bias_allowance
        if self.estimand == "clipped_mean":
            if (p, V, bias) != (None, None, None):
                raise ValueError("No original-mean correction for a clipped estimand")
            return
        if self.estimand != "mean" or p is None or V is None or bias is None:
            raise ValueError("Clipping the original mean requires a moment bound and bias allowance")
        if not isfinite(p) or p <= 1 or not isfinite(V) or V < 0:
            raise ValueError("Require a finite conditional moment envelope of order p > 1")
        try:
            required = V / self.limit ** (p - 1)
        except (OverflowError, ZeroDivisionError) as exc:
            raise ValueError("Rescale the registered moment bound") from exc
        if not isfinite(self.L) or bias < required or (V > 0 and bias == 0):
            raise ValueError("Insufficient clipping bias allowance or invalid adjusted bound")

    @property
    def L(self) -> float:
        return self.limit + (self.bias_allowance or 0.0)

    def contrast(self, z: float) -> float:
        if not isfinite(z):
            raise ValueError("Missing or nonfinite contrasts require a missingness protocol")
        return min(self.limit, max(-self.limit, z)) - (self.bias_allowance or 0.0)


@dataclass(frozen=True)
class ExposureGate:
    decision: str
    schedule_kind: str


def exposure_gate(remaining_affected_exposure: float, schedule_kind: str) -> ExposureGate:
    if schedule_kind not in {"known_schedule", "forecast"}:
        raise ValueError("Unknown exposure source")
    if not isfinite(remaining_affected_exposure) or remaining_affected_exposure < 0:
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
