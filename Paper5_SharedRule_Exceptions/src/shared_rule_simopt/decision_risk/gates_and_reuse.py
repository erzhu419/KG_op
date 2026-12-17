"""Operational coverage, independent validation, lifetime spending, and evidence reuse."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import fsum, inf, isclose, isfinite, log, sqrt
from types import MappingProxyType
from typing import Callable, Hashable, Iterable, Mapping, Sequence

from shared_rule_simopt.contracts.rule_contract import GlobalRuleRegistry, StructuralRuleContract
from shared_rule_simopt.discovery.e_process import ExposureGate, LifetimeAlphaAllocator, exposure_gate


def _nonnegative(*values: float) -> None:
    if any(not isfinite(x) or x < 0 for x in values):
        raise ValueError("Expected finite nonnegative quantities")


def _counts(*values: int) -> None:
    if any(type(x) is not int or x < 0 for x in values):
        raise ValueError("Expected nonnegative integer counts")


def _freeze_measure(weights: Mapping) -> Mapping:
    frozen = dict(weights)
    _nonnegative(*frozen.values())
    if not isclose(fsum(frozen.values()), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("A reference measure must sum to one")
    return MappingProxyType(frozen)


@dataclass(frozen=True)
class RootCoverage:
    """The same root measures apply to every revision, including recursive splits."""

    mu0: Mapping[Hashable, float]
    nu0: Mapping[tuple, float]
    omega0: Mapping[Hashable, float]
    protected: frozenset = frozenset()

    def __post_init__(self):
        for name in ("mu0", "nu0", "omega0"):
            object.__setattr__(self, name, _freeze_measure(getattr(self, name)))
        object.__setattr__(self, "protected", frozenset(self.protected))
        if self.mu0.keys() != self.omega0.keys() or not self.protected <= self.mu0.keys():
            raise ValueError("Inconsistent context supports")
        for w in self.nu0:
            if not isinstance(w, tuple) or not w or not set(w) <= self.mu0.keys():
                raise ValueError("Every witness must be a nonempty tuple of root contexts")


@dataclass(frozen=True)
class Coverage:
    passed: bool
    point_mass: float
    tuple_mass: float
    exposure_mass: float
    missing_protected: frozenset


def check_nonvacuous_coverage(
    root: RootCoverage, kept: Iterable, *, eta_X: float, eta_W: float, eta_H: float,
    kept_witnesses: Iterable[tuple] | None = None,
) -> Coverage:
    """G1. A surviving tuple requires both retained endpoints and retained eligibility."""
    if any(not 0 <= eta <= 1 for eta in (eta_X, eta_W, eta_H)):
        raise ValueError("Coverage thresholds must lie in [0, 1]")
    contexts = frozenset(kept)
    witnesses = root.nu0.keys() if kept_witnesses is None else frozenset(kept_witnesses)
    if not contexts <= root.mu0.keys() or not witnesses <= root.nu0.keys():
        raise ValueError("Unknown context or witness")
    x = fsum(root.mu0[j] for j in contexts)
    w = fsum(root.nu0[t] for t in witnesses if contexts.issuperset(t))
    h = fsum(root.omega0[j] for j in contexts)
    missing = root.protected - contexts
    passed = x >= eta_X and w >= eta_W and w > 0 and h >= eta_H and not missing
    return Coverage(passed, x, w, h, missing)


@dataclass(frozen=True)
class Validation:
    decision: str
    mean: float | None
    lower: float
    upper: float
    strata: Mapping[Hashable, tuple[float, float]]


def validate_decision_noninferiority(
    reference: Mapping[Hashable, float],
    paired_differences: Mapping[Hashable, Sequence[float]],
    *, registered_counts: Mapping[Hashable, int], bound: float, alpha: float,
    margin: float = 0, independent: bool = False, protected: Iterable = (),
) -> Validation:
    """G2. Fixed-design paired policy differences, including every fallback stratum.

    The caller attests independence of all validation blocks and freshness relative
    to the frozen policy, original law, and sample counts. Spend a fresh level per
    attempt. A CRN pair contributes one observation in [-bound, bound].
    """
    weights, protected = _freeze_measure(reference), frozenset(protected)
    if not independent:
        raise ValueError("Require fresh independent validation of a frozen policy")
    if weights.keys() != paired_differences.keys() or not protected <= weights.keys():
        raise ValueError("Require the entire original reference support")
    if not 0 < alpha < 1 or not isfinite(bound) or bound <= 0 or not isfinite(margin):
        raise ValueError("Invalid validation level, range or margin")
    if any(not abs(z) <= bound for zs in paired_differences.values() for z in zs):
        raise ValueError("A paired loss violates its registered envelope")
    _counts(*registered_counts.values())
    n = {j: len(zs) for j, zs in paired_differences.items()}
    if n != registered_counts:
        raise ValueError("Validation counts differ from the frozen design")
    if not all(n.values()):
        return Validation("INCONCLUSIVE", None, -inf, inf, {})
    means = {j: fsum(zs) / n[j] for j, zs in paired_differences.items()}
    mean = fsum(weights[j] * means[j] for j in weights)
    # Weighted Hoeffding, union bound over both tails of every protected claim.
    scale = bound * sqrt(2 * (log(2 * (len(protected) + 1)) - log(alpha)))
    radius = scale * sqrt(fsum(weights[j] ** 2 / n[j] for j in weights))
    strata = {j: (means[j] - scale / sqrt(n[j]), means[j] + scale / sqrt(n[j]))
              for j in protected}
    low, high = mean - radius, mean + radius
    intervals = [(low, high), *strata.values()]
    decision = "INCONCLUSIVE"
    if all(upper <= margin for _, upper in intervals):
        decision = "CERTIFIED"
    elif any(lower > margin for lower, _ in intervals):
        decision = "INFERIOR"
    return Validation(decision, mean, low, high, strata)


@dataclass(frozen=True)
class ResourceSnapshot:
    levels: Mapping[str, float]
    seeds: tuple[int, ...]
    charge: float
    rejections: frozenset[str]
    revocations: frozenset[str]
    remaining_nodes: int
    remaining_dispatches: int
    remaining_compute: float
    structure: Mapping[str, str]
    residual_capacity: int
    residual_charge: float
    fallback_charge: float


class LifecycleResourceController:
    """G3. One locked SQLite transaction per paid operation, across restarts.

    Width counts every birth at a depth. A parent edge denotes dependence.
    Falsifying a node removes its structure and revokes prior dependent claims.
    Capacity and compute are charged at birth for a fitted residual. Fallback
    spending shares the compute cap and is also itemized separately.
    """

    def __init__(
        self, registry: GlobalRuleRegistry, *, alpha_F: float, node_cap: int,
        width_cap: int, dispatch_cap: int, compute_cap: float, residual_cap: int = 0,
        method: str = "summable_harmonic",
    ):
        LifetimeAlphaAllocator(alpha_F, method)
        _counts(node_cap, width_cap, dispatch_cap, residual_cap)
        _nonnegative(compute_cap)
        self._registry = registry
        self._alpha, self._method = alpha_F, method
        self._nodes, self._width, self._dispatches = node_cap, width_cap, dispatch_cap
        self._compute, self._capacity = compute_cap, residual_cap
        limits = (alpha_F, method, node_cap, width_cap, dispatch_cap, compute_cap, residual_cap)
        with registry.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS g3_limits "
                       "(alpha, method, nodes, width, dispatches, compute, capacity, spent TEXT)")
            previous = db.execute("SELECT alpha, method, nodes, width, dispatches, compute, "
                                  "capacity FROM g3_limits").fetchone()
            if previous is None:
                if db.execute("SELECT 1 FROM rules").fetchone():
                    raise ValueError("Cannot omit prior unaccounted registrations")
                db.execute("INSERT INTO g3_limits VALUES (?,?,?,?,?,?,?,'0')", limits)
            elif previous != limits:
                raise ValueError("Lifetime limits cannot change on restart")
            db.execute("CREATE TABLE IF NOT EXISTS g3_births "
                       "(id TEXT PRIMARY KEY, parent, depth, code, level, capacity, "
                       "cost, rejected DEFAULT 0, revoked DEFAULT 0, patch)")
            db.execute("CREATE TABLE IF NOT EXISTS g3_dispatches "
                       "(seed TEXT PRIMARY KEY, id, cost, exposure, kind)")
            db.execute("CREATE TABLE IF NOT EXISTS g3_fallback (cost)")

    @staticmethod
    def _live_depth(db, node_id: str) -> int:
        row = db.execute("SELECT depth FROM g3_births WHERE id=? AND NOT rejected "
                         "AND NOT revoked", (node_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown, rejected, or revoked node")
        return row[0]

    @staticmethod
    def _spent(db) -> Fraction:
        return Fraction(db.execute("SELECT spent FROM g3_limits").fetchone()[0])

    def _reserve(self, db, charge: float) -> None:
        # Exact decimal charges avoid rounding away many small costs at the cap.
        _nonnegative(charge)
        spent = self._spent(db) + Fraction(str(charge))
        if spent > Fraction(str(self._compute)):
            raise ValueError("Compute cap exceeded")
        db.execute("UPDATE g3_limits SET spent=?", (str(spent),))

    def register(
        self, contract: StructuralRuleContract, parent: str | None = None, code: str | None = None,
        *, residual_capacity: int = 0, residual_charge: float = 0,
    ) -> float:
        _counts(residual_capacity)
        if bool(residual_capacity) != bool(residual_charge):
            raise ValueError("Each fitted residual requires both capacity and compute charges")
        with self._registry.transaction() as db:
            depth = 0 if parent is None else self._live_depth(db, parent) + 1
            count, width, capacity = db.execute(
                "SELECT COUNT(*), TOTAL(depth=?), TOTAL(capacity) FROM g3_births", (depth,)
            ).fetchone()
            if count >= self._nodes or width >= self._width:
                raise ValueError("Lifetime node or width cap exceeded")
            if capacity + residual_capacity > self._capacity:
                raise ValueError("Residual model capacity cap exceeded")
            self._reserve(db, residual_charge)
            allocator = LifetimeAlphaAllocator(self._alpha, self._method)
            for old_id, old_code in db.execute("SELECT id,code FROM g3_births ORDER BY rowid"):
                allocator.allocate(old_id, old_code)
            level = allocator.allocate(contract.contract_id, code)
            if level != contract.test_budget:
                raise ValueError("Contract must carry its scheduled lifetime allocation")
            self._registry.register(contract, connection=db)
            db.execute("INSERT INTO g3_births(id,parent,depth,code,level,capacity,cost) "
                       "VALUES (?,?,?,?,?,?,?)", (contract.contract_id, parent, depth, code,
                                                 level, residual_capacity, residual_charge))
            return level

    def dispatch(
        self, node_id: str, seed: int, charge: float, remaining_affected_exposure: float,
        schedule_kind: str,
    ) -> ExposureGate:
        gate = exposure_gate(remaining_affected_exposure, schedule_kind)
        if gate.decision != "ADMIT":
            return gate
        _counts(seed)
        with self._registry.transaction() as db:
            self._live_depth(db, node_id)
            count = db.execute("SELECT COUNT(*) FROM g3_dispatches").fetchone()[0]
            if count >= self._dispatches:
                raise ValueError("Lifetime dispatch cap exceeded")
            if db.execute("SELECT 1 FROM g3_dispatches WHERE seed=?", (str(seed),)).fetchone():
                raise ValueError("Seed already charged")
            self._reserve(db, charge)
            db.execute("INSERT INTO g3_dispatches VALUES (?,?,?,?,?)",
                       (str(seed), node_id, charge, remaining_affected_exposure, schedule_kind))
        return gate

    def charge_fallback(self, cost: float) -> None:
        with self._registry.transaction() as db:
            self._reserve(db, cost)
            db.execute("INSERT INTO g3_fallback VALUES (?)", (cost,))

    def reject(self, node_id: str) -> None:
        with self._registry.transaction() as db:
            self._live_depth(db, node_id)
            db.execute("UPDATE g3_births SET rejected=1, patch=NULL WHERE id=?", (node_id,))
            db.execute(
                "WITH RECURSIVE children(id) AS (SELECT id FROM g3_births WHERE parent=? "
                "UNION ALL SELECT b.id FROM g3_births b JOIN children c ON b.parent=c.id) "
                "UPDATE g3_births SET revoked=1, patch=NULL WHERE id IN (SELECT id FROM children)",
                (node_id,),
            )

    def commit_structure(self, patches: Mapping[str, str]) -> None:
        """Publish only live patches. Concurrent revocation vetoes the entire update."""
        with self._registry.transaction() as db:
            for node_id, patch in patches.items():
                self._live_depth(db, node_id)
                db.execute("UPDATE g3_births SET patch=? WHERE id=?", (patch, node_id))

    def snapshot(self) -> ResourceSnapshot:
        with self._registry.transaction() as db:
            rows = db.execute("SELECT id,level,rejected,revoked,patch,capacity,cost "
                              "FROM g3_births ORDER BY rowid").fetchall()
            seeds = tuple(int(s) for (s,) in db.execute("SELECT seed FROM g3_dispatches ORDER BY rowid"))
            charge = float(self._spent(db))
            fallback = fsum(c for (c,) in db.execute("SELECT cost FROM g3_fallback"))
        return ResourceSnapshot(
            levels={r[0]: r[1] for r in rows}, seeds=seeds, charge=charge,
            rejections=frozenset(r[0] for r in rows if r[2]),
            revocations=frozenset(r[0] for r in rows if r[3]),
            remaining_nodes=self._nodes - len(rows), remaining_dispatches=self._dispatches - len(seeds),
            remaining_compute=self._compute - charge, structure={r[0]: r[4] for r in rows if r[4]},
            residual_capacity=sum(r[5] for r in rows), residual_charge=fsum(r[6] for r in rows),
            fallback_charge=fallback,
        )


@dataclass(frozen=True)
class TransferAssessment:
    allowed: bool
    direct_budget: float
    displacement: float
    exposure_charge: float
    bound: float | None
    total_bound: float | None


@dataclass(frozen=True)
class BudgetedNegativeTransferGuard:
    """Compare to the isolated solver with B0-b left for its own search."""

    tau: float
    gamma: float
    beta: float
    B: float
    H: float
    B0: float
    b: float

    def __post_init__(self):
        _nonnegative(self.tau, self.gamma, self.B, self.H, self.B0, self.b)
        if not 0 <= self.beta <= 1 or self.b > self.B0:
            raise ValueError("Invalid failure probability or reserve")

    def evaluate(
        self, spend: float, switches: Iterable[tuple[float, float]],
        reference_loss: Callable[[float], float],
    ) -> TransferAssessment:
        """Check all switches jointly, using simultaneous conditional upper bounds.

        reference_loss returns deployment loss at a given search budget. Displaced
        value enters once, separately from the bound against the reduced reference.
        The reserve b reduces direct search. The cap tau covers all excess spend,
        including delay or maintenance charges outside that search budget.
        """
        _nonnegative(spend)
        pairs = tuple(switches)
        for h, upper in pairs:
            _nonnegative(h)
            if not isfinite(upper):
                raise ValueError("Require a finite upper bound for each switch")
        exposure = fsum(h for h, _ in pairs)
        risk = fsum(h * max(upper, 0) for h, upper in pairs)
        allowed = spend <= self.tau and exposure <= self.H and risk <= self.gamma
        direct = self.B0 - self.b
        displacement = reference_loss(direct) - reference_loss(self.B0)
        if not isfinite(displacement):
            raise ValueError("Invalid budget displacement")
        bound = self.tau + self.gamma + self.beta * self.B * self.H if allowed else None
        total = bound + displacement if allowed else None
        return TransferAssessment(allowed, direct, displacement, risk, bound, total)


@dataclass(frozen=True)
class GapDecision:
    decision: str
    lower: float
    upper: float
    new_blocks: int = 0


def _decision(lower: Fraction, upper: Fraction) -> GapDecision:
    action = "RETAIN" if lower > 0 else "SWITCH" if upper < 0 else "UNRESOLVED"
    return GapDecision(action, float(lower), float(upper))


def _box(intervals: Sequence[tuple[float, float]]) -> tuple:
    # Interpret public decimal inputs exactly, including strict zero boundaries.
    box = tuple((Fraction(str(lo)), Fraction(str(hi))) for lo, hi in intervals)
    if not box or any(lo > hi for lo, hi in box):
        raise ValueError("Require nonempty, ordered simultaneous intervals")
    return box


class SimultaneousConfidenceReuse:
    """Linear costs over a common simultaneous box of invariant primitive means.

    Supply all feasible actions after each change. The caller must replace
    the region if the underlying primitive laws change.
    """

    def __init__(self, intervals: Sequence[tuple[float, float]], *, assumption_independent=True):
        if not assumption_independent:
            raise ValueError("A rule-dependent certificate cannot survive falsification")
        self._box = _box(intervals)

    def _lower(self, coefficients: Sequence[Fraction]) -> Fraction:
        return sum(c * (lo if c >= 0 else hi)
                   for c, (lo, hi) in zip(coefficients, self._box, strict=True))

    def certify(self, incumbent: Hashable, actions: Mapping[Hashable, Sequence[float]]) -> bool:
        if incumbent not in actions:
            return False
        vectors = {a: tuple(Fraction(str(v)) for v in coeffs) for a, coeffs in actions.items()}
        if any(len(v) != len(self._box) for v in vectors.values()):
            raise ValueError("Every action requires one coefficient per primitive")
        for rival, costs in vectors.items():
            if rival != incumbent:
                difference = tuple(b - a for b, a in zip(costs, vectors[incumbent], strict=True))
                if self._lower(difference) <= 0:
                    return False
        return True

    def weight_shift(self, w: float) -> GapDecision:
        if not 0 <= w <= 1 or len(self._box) != 2:
            raise ValueError("Expected two paired gaps and a weight in [0, 1]")
        weight = Fraction(str(w))
        gap = (1 - weight, weight)
        return _decision(self._lower(gap), -self._lower(tuple(-v for v in gap)))

    @staticmethod
    def affected(decisions: Iterable, guard: Iterable, *, global_refit: bool = False) -> frozenset:
        universe = frozenset(decisions)
        local = frozenset(guard)
        if not local <= universe:
            raise ValueError("Guard references a missing decision")
        return universe if global_refit else local

    def recheck(self, policies: Mapping, guard: Iterable, *, global_refit: bool = False) -> dict:
        """Evaluate updated action costs for all decisions with possible dependence."""
        affected = self.affected(policies, guard, global_refit=global_refit)
        return {key: self.certify(*policies[key]) for key in affected}


class FlatSignedExactRecomputer:
    """Flat control enumerating the four box corners for a two-gap weight shift."""

    def __init__(self, intervals: Sequence[tuple[float, float]]):
        self._box = _box(intervals)

    def weight_shift(self, w: float) -> GapDecision:
        if not 0 <= w <= 1 or len(self._box) != 2:
            raise ValueError("Expected two paired gaps and a weight in [0, 1]")
        weight = Fraction(str(w))
        values = [x + weight * (y - x) for x in self._box[0] for y in self._box[1]]
        return _decision(min(values), max(values))


class FlatFIFOMargin:
    """Keep a strict margin only when the certified unsigned shift is smaller."""

    @staticmethod
    def renew(margin: float, absolute_shift: float) -> bool:
        _nonnegative(absolute_shift)
        if not isfinite(margin):
            raise ValueError("Invalid margin")
        return margin > absolute_shift

    @classmethod
    def revisit(cls, changes: Iterable[tuple[Hashable, float, float]]) -> tuple:
        """Return the unresolved queue in arrival order."""
        return tuple(key for key, margin, shift in changes if not cls.renew(margin, shift))


@dataclass(frozen=True)
class TraceComparison:
    identical: bool
    scheduling_credit: bool | None
    indexing_credit: bool | None
    overhead_delta: float


@dataclass(frozen=True)
class Attribution:
    attributable: bool
    effects: Mapping[str, float]


class FactorialAttributionAuditor:
    """Separate operational traces from accounting overhead and check intervention activity."""

    @staticmethod
    def compare(
        flat_trace: Sequence, graph_trace: Sequence, flat_overhead: float, graph_overhead: float,
    ) -> TraceComparison:
        _nonnegative(flat_overhead, graph_overhead)
        identical = tuple(flat_trace) == tuple(graph_trace)
        # A difference still needs a controlled experiment to attribute a cause.
        credit = False if identical else None
        return TraceComparison(identical, credit, credit, graph_overhead - flat_overhead)

    @staticmethod
    def audit(
        traces: Mapping[str, Sequence], activity: Mapping[str, int], losses: Mapping[str, float],
    ) -> Attribution:
        """H10 and F01 count active interventions, G11 counts overlapping activity.

        Traces encode actual eligibility, dispatch, and decision events. Exclude
        timing, storage metadata, and arm labels from the comparison.
        """
        arms = {"F00", "H10", "F01", "G11"}
        if not all(data.keys() == arms for data in (traces, activity, losses)):
            raise ValueError("Require all four factorial arms")
        _counts(*activity.values())
        if any(not isfinite(x) for x in losses.values()):
            raise ValueError("Invalid loss")
        edges = (("F00", "H10"), ("F00", "F01"), ("F01", "G11"), ("H10", "G11"))
        if any(activity[a] == 0 for a in arms - {"F00"}) or any(
            tuple(traces[a]) == tuple(traces[b]) for a, b in edges
        ):
            return Attribution(False, {})
        h = losses["H10"] - losses["F00"]
        v = losses["F01"] - losses["F00"]
        interaction = losses["G11"] - losses["F01"] - h
        return Attribution(True, {"H_at_V0": h, "V_at_H0": v, "interaction": interaction})
