"""Operational coverage, independent validation, lifetime spending, and evidence reuse."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from math import inf
from types import MappingProxyType
from typing import Callable, Hashable, Iterable, Mapping, Sequence

from shared_rule_simopt.contracts.rule_contract import (
    GlobalRuleRegistry,
    Number,
    exact_number,
    RuleLifecycle,
    StructuralRuleContract,
    normalize_token,
)
from shared_rule_simopt.discovery.e_process import ExposureGate, LifetimeAlphaAllocator, exposure_gate


def _require_id(x: str) -> str:
    if not isinstance(x, str) or not x.strip():
        raise ValueError("Expected a nonempty string ID")
    return x


def _nonnegative(*values: Number) -> None:
    if any(exact_number(x) < 0 for x in values):
        raise ValueError("Expected finite nonnegative quantities")


def _counts(*values: int) -> None:
    if any(type(x) is not int or x < 0 for x in values):
        raise ValueError("Expected nonnegative integer counts")


def _freeze_measure(weights: Mapping) -> Mapping:
    frozen = {j: exact_number(p) for j, p in weights.items()}
    total = sum(frozen.values(), Fraction())
    if min(frozen.values(), default=0) < 0 or abs(total - 1) > Fraction(1, 10**12):
        raise ValueError("A reference measure must sum to one")
    # Normalize near-unit input once. All subsequent comparisons are exact.
    return MappingProxyType({j: p / total for j, p in frozen.items()})


@dataclass(frozen=True)
class RootCoverage:
    """The same root measures apply to every revision, including recursive splits."""

    mu0: Mapping[Hashable, Number]
    nu0: Mapping[tuple, Number]
    omega0: Mapping[Hashable, Number]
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
    point_mass: Fraction
    tuple_mass: Fraction
    exposure_mass: Fraction
    missing_protected: frozenset


def check_nonvacuous_coverage(
    root: RootCoverage, kept: Iterable, *, eta_X: Number, eta_W: Number, eta_H: Number,
    kept_witnesses: Iterable[tuple] | None = None,
) -> Coverage:
    """G1. A surviving tuple requires both retained endpoints and retained eligibility."""
    eta_X, eta_W, eta_H = map(exact_number, (eta_X, eta_W, eta_H))
    if any(not 0 <= eta <= 1 for eta in (eta_X, eta_W, eta_H)):
        raise ValueError("Coverage thresholds must lie in [0, 1]")
    contexts = frozenset(kept)
    witnesses = root.nu0.keys() if kept_witnesses is None else frozenset(kept_witnesses)
    if not contexts <= root.mu0.keys() or not witnesses <= root.nu0.keys():
        raise ValueError("Unknown context or witness")
    x = sum((root.mu0[j] for j in contexts), Fraction())
    w = sum((root.nu0[t] for t in witnesses if contexts.issuperset(t)), Fraction())
    h = sum((root.omega0[j] for j in contexts), Fraction())
    missing = root.protected - contexts
    passed = x >= eta_X and w >= eta_W and w > 0 and h >= eta_H and not missing
    return Coverage(passed, x, w, h, missing)


@dataclass(frozen=True)
class ValidationDesign:
    """A fixed comparison of a complete patch-plus-fallback policy to a reference."""

    design_id: str
    original_reference_weights: Mapping[str, Number]
    complete_policy_id: str
    reference_policy_id: str
    protected_strata: frozenset[str]
    law_version: str
    fixed_stratum_counts: Mapping[str, int]
    bound_L: Number
    margin: Number
    allocated_validation_alpha: Number

    def __post_init__(self):
        for key in (self.design_id, self.complete_policy_id, self.reference_policy_id,
                    self.law_version, *self.original_reference_weights):
            _require_id(key)
        weights = _freeze_measure(self.original_reference_weights)
        counts = dict(self.fixed_stratum_counts)
        _counts(*counts.values())
        protected = frozenset(self.protected_strata)
        if counts.keys() != weights.keys() or not protected <= weights.keys():
            raise ValueError("Require counts for the original support and all protected strata")
        object.__setattr__(self, "original_reference_weights", weights)
        object.__setattr__(self, "fixed_stratum_counts", MappingProxyType(counts))
        object.__setattr__(self, "protected_strata", protected)
        for name in ("bound_L", "margin", "allocated_validation_alpha"):
            object.__setattr__(self, name, exact_number(getattr(self, name)))
        if self.bound_L <= 0 or not 0 < self.allocated_validation_alpha < 1:
            raise ValueError("Invalid validation level or paired envelope")

    def _encode(self) -> str:
        return json.dumps({
            "design_id": self.design_id,
            "original_reference_weights": {j: str(w) for j, w in self.original_reference_weights.items()},
            "complete_policy_id": self.complete_policy_id,
            "reference_policy_id": self.reference_policy_id,
            "protected_strata": sorted(self.protected_strata),
            "law_version": self.law_version,
            "fixed_stratum_counts": dict(self.fixed_stratum_counts),
            "bound_L": str(self.bound_L),
            "margin": str(self.margin),
            "allocated_validation_alpha": str(self.allocated_validation_alpha),
        }, sort_keys=True)

    @classmethod
    def _decode(cls, body: str) -> ValidationDesign:
        fields = json.loads(body)
        for name in ("bound_L", "margin", "allocated_validation_alpha"):
            fields[name] = Fraction(fields[name])
        weights = fields["original_reference_weights"]
        fields["original_reference_weights"] = {j: Fraction(p) for j, p in weights.items()}
        return cls(**fields)


@dataclass(frozen=True)
class Validation:
    decision: str
    mean: Fraction | None
    lower: Fraction | float
    upper: Fraction | float
    strata: Mapping[str, tuple[Fraction, Fraction]]


def _evaluate_panel(design: ValidationDesign, totals: Mapping[str, Fraction]) -> Validation:
    """Two-sided weighted Hoeffding intervals, jointly covering all protected claims."""
    n, weights = design.fixed_stratum_counts, design.original_reference_weights
    if not all(n.values()):
        return Validation("INCONCLUSIVE", None, -inf, inf, MappingProxyType({}))
    means = {j: totals[j] / n[j] for j in n}
    mean = sum(weights[j] * means[j] for j in weights)
    ratio = 2 * (1 + len(design.protected_strata)) / design.allocated_validation_alpha

    def radius(variance: Fraction) -> Fraction:
        # Decimal.ln and sqrt use nearest-even even in a ceiling context. Their
        # successors enclose the true values from above. Apply L exactly last
        # so no squaring or rescaling of a subnormal loss can erase the radius.
        with localcontext(Context(prec=80, rounding=ROUND_CEILING)):
            log_upper = (Decimal(ratio.numerator) / ratio.denominator).ln().next_plus()
            v = Decimal(variance.numerator) / variance.denominator
            root_upper = (2 * log_upper * v).sqrt().next_plus()
        return design.bound_L * Fraction(root_upper)

    def interval(center, variance):
        width = radius(variance)
        return center - width, center + width

    low, high = interval(mean, sum(weights[j] ** 2 / n[j] for j in weights))
    strata = {j: interval(means[j], Fraction(1, n[j])) for j in design.protected_strata}
    intervals = [(low, high), *strata.values()]
    decision = "INCONCLUSIVE"
    if all(upper <= design.margin for _, upper in intervals):
        decision = "CERTIFIED"
    elif any(lower > design.margin for lower, _ in intervals):
        decision = "INFERIOR"
    return Validation(decision, mean, low, high, MappingProxyType(strata))


class ValidationLedger:
    """G2 spends validation error at registration, including unfinished designs.

    A simulator adapter reserves the whole panel before collecting fresh paired
    differences. Each ID names one physical independent pair across all attempts.
    The adapter owns that sampling law. Only this ledger issues G2 decisions.
    """

    def __init__(self, registry: GlobalRuleRegistry, *, alpha_V: Number):
        level = exact_number(alpha_V)
        if not 0 < level < 1:
            raise ValueError("Expected a validation error budget in (0, 1)")
        self._registry = registry
        with registry.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS g2_budget (alpha TEXT, spent TEXT)")
            previous = db.execute("SELECT alpha FROM g2_budget").fetchone()
            if previous is None:
                db.execute("INSERT INTO g2_budget VALUES (?, '0')", (str(level),))
            elif Fraction(previous[0]) != level:
                raise ValueError("Validation budget cannot change on restart")
            db.execute("CREATE TABLE IF NOT EXISTS g2_designs (design_id TEXT PRIMARY KEY, "
                       "law_version TEXT NOT NULL, body TEXT NOT NULL, state TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS g2_receipts (receipt_id TEXT PRIMARY KEY, "
                       "design_id TEXT NOT NULL, stratum TEXT NOT NULL, paired_difference TEXT)")

    @property
    def spent(self) -> Fraction:
        with self._registry.transaction() as db:
            return Fraction(db.execute("SELECT spent FROM g2_budget").fetchone()[0])

    def register(self, design: ValidationDesign) -> None:
        with self._registry.transaction() as db:
            prior = db.execute("SELECT body FROM g2_designs WHERE law_version=? LIMIT 1",
                               (design.law_version,)).fetchone()
            if prior and (ValidationDesign._decode(prior[0]).original_reference_weights
                          != design.original_reference_weights):
                raise ValueError("Cannot substitute reference weights for a frozen law")
            alpha, spent = db.execute("SELECT alpha, spent FROM g2_budget").fetchone()
            total = Fraction(spent) + design.allocated_validation_alpha
            if total > Fraction(alpha):
                raise ValueError("Cumulative validation error budget exhausted")
            try:
                db.execute("INSERT INTO g2_designs VALUES (?, ?, ?, 'REGISTERED')",
                           (design.design_id, design.law_version, design._encode()))
            except sqlite3.IntegrityError as exc:
                raise ValueError("Validation design ID already registered") from exc
            db.execute("UPDATE g2_budget SET spent=?", (str(total),))

    @staticmethod
    def _load(db, design_id: str, state: str) -> ValidationDesign:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='g2_designs'").fetchone():
            raise ValueError("No registered validation designs")
        row = db.execute("SELECT body FROM g2_designs WHERE design_id=? AND state=?",
                         (_require_id(design_id), state)).fetchone()
        if row is None:
            raise ValueError(f"Require a {state} validation design")
        return ValidationDesign._decode(row[0])

    def reserve(self, design_id: str, receipt_ids: Mapping[str, Sequence[str]]) -> None:
        """Freeze stratum assignments and permanently reserve every physical ID."""
        with self._registry.transaction() as db:
            design = self._load(db, design_id, "REGISTERED")
            if any(isinstance(ids, str) for ids in receipt_ids.values()):
                raise ValueError("Expected a sequence of receipt IDs per stratum")
            assignments = {j: tuple(ids) for j, ids in receipt_ids.items()}
            if {j: len(ids) for j, ids in assignments.items()} != design.fixed_stratum_counts:
                raise ValueError("Receipt counts differ from the frozen design")
            try:
                db.executemany(
                    "INSERT INTO g2_receipts VALUES (?, ?, ?, NULL)",
                    ((_require_id(key), design_id, j) for j, ids in assignments.items() for key in ids),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("Validation receipt IDs must be fresh and unique") from exc
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='crn_blocks'").fetchone():
                if db.execute("SELECT 1 FROM g2_receipts r JOIN crn_blocks b "
                              "ON r.receipt_id=b.block_id WHERE r.design_id=? LIMIT 1",
                              (design_id,)).fetchone():
                    raise ValueError("Cannot recycle a discovery block for validation")
            db.execute("UPDATE g2_designs SET state='RESERVED' WHERE design_id=?", (design_id,))

    def _consume_panel(
        self, design_id: str, paired_differences: Mapping[str, Number],
    ) -> tuple[ValidationDesign, dict[str, str]]:
        """Commit INVALID before reading any values so a failed panel cannot be redrawn."""
        invalidate = "UPDATE g2_designs SET state='INVALID' WHERE design_id=? AND state='RESERVED'"
        complete = False
        try:
            with self._registry.transaction() as db:
                design = self._load(db, design_id, "RESERVED")
                panel = dict(db.execute("SELECT receipt_id, stratum FROM g2_receipts "
                                        "WHERE design_id=? AND paired_difference IS NULL", (design_id,)))
                if not isinstance(paired_differences, Mapping):
                    raise ValueError("Submit a mapping with exactly one difference per receipt")
                if paired_differences.keys() != panel.keys():
                    raise ValueError("Require every reserved paired receipt of this design exactly once")
                complete = True
                db.execute(invalidate, (design_id,))
        except BaseException:
            # If the invalidation itself rolled back, retry only that write.
            if complete:
                with self._registry.transaction() as db:
                    db.execute(invalidate, (design_id,))
            raise
        return design, panel

    def validate(self, design_id: str, paired_differences: Mapping[str, Number]) -> Validation:
        """Consume the panel once, then publish its differences and decision atomically."""
        design, panel = self._consume_panel(design_id, paired_differences)
        totals = {j: Fraction() for j in design.fixed_stratum_counts}
        differences = {}
        for key, j in panel.items():
            difference = exact_number(paired_differences[key])
            if abs(difference) > design.bound_L:
                raise ValueError("A paired loss violates its registered envelope")
            totals[j] += difference
            differences[key] = difference
        result = _evaluate_panel(design, totals)
        with self._registry.transaction() as db:
            db.executemany("UPDATE g2_receipts SET paired_difference=? WHERE receipt_id=?",
                           ((str(d), key) for key, d in differences.items()))
            db.execute("UPDATE g2_designs SET state=? WHERE design_id=?", (result.decision, design_id))
        return result

    @staticmethod
    def require_certified(db, design_id: str, complete_policy_id: str, law_version: str,
                          reference_policy_id: str, original_reference_weights: Mapping[str, Number],
                          protected_strata: Iterable[str], margin: Number) -> None:
        """Check the persisted decision and scope inside a lifecycle transaction."""
        design = ValidationLedger._load(db, design_id, "CERTIFIED")
        if (design.complete_policy_id != complete_policy_id or design.law_version != law_version
                or design.reference_policy_id != reference_policy_id
                or design.original_reference_weights != _freeze_measure(original_reference_weights)
                or design.protected_strata != frozenset(protected_strata)
                or design.margin != exact_number(margin)):
            raise ValueError("Validation certificate scope does not match the requested deployment")


@dataclass(frozen=True)
class AdmissionPolicy:
    """Root measures and admission criteria shared by all descendants."""

    root: RootCoverage
    eta_X: Number
    eta_W: Number
    eta_H: Number
    reference_policy_id: str
    margin: Number = 0

    def __post_init__(self):
        _require_id(self.reference_policy_id)
        for context in self.root.mu0:
            if normalize_token(context) != context:
                raise ValueError("Use canonical context IDs in the admission policy")
        for name in ("eta_X", "eta_W", "eta_H", "margin"):
            value = exact_number(getattr(self, name))
            if name != "margin" and not 0 <= value <= 1:
                raise ValueError("Invalid coverage threshold")
            object.__setattr__(self, name, value)

    def encode(self) -> str:
        measures = [sorted((key, str(weight)) for key, weight in law.items())
                    for law in (self.root.mu0, self.root.nu0, self.root.omega0)]
        return json.dumps([measures, sorted(self.root.protected), self.reference_policy_id,
                           str(self.margin), str(self.eta_X), str(self.eta_W), str(self.eta_H)])


@dataclass(frozen=True)
class ResourceSnapshot:
    levels: Mapping[str, Fraction]
    seeds: tuple[int, ...]
    charge: Fraction
    rejections: frozenset[str]
    revocations: frozenset[str]
    remaining_nodes: int
    remaining_dispatches: int
    remaining_compute: Fraction
    structure: Mapping[str, str]
    residual_capacity: int
    residual_charge: Fraction
    fallback_charge: Fraction
    states: Mapping[str, RuleLifecycle]


class LifecycleResourceController:
    """Serialize registration, structural transitions and exact lifetime charges.

    A registry without an admission policy can fund proposals but cannot screen
    or publish them. Freeze the same policy and limits on every restart.
    """

    def __init__(
        self, registry: GlobalRuleRegistry, *, alpha_F: Number, node_cap: int,
        width_cap: int, dispatch_cap: int, compute_cap: Number, residual_cap: int = 0,
        method: str = "summable_harmonic", admission: AdmissionPolicy | None = None,
    ):
        LifetimeAlphaAllocator(alpha_F, method)
        _counts(node_cap, width_cap, dispatch_cap, residual_cap)
        _nonnegative(compute_cap)
        self._registry = registry
        self._alpha, self._method = exact_number(alpha_F), method
        self._nodes, self._width, self._dispatches = node_cap, width_cap, dispatch_cap
        self._compute, self._capacity = exact_number(compute_cap), residual_cap
        self._admission = admission
        limits = json.dumps([str(self._alpha), method, node_cap, width_cap, dispatch_cap,
                             str(self._compute), residual_cap, admission and admission.encode()])
        with registry.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS g3_limits "
                       "(configuration TEXT NOT NULL, spent TEXT NOT NULL)")
            if "configuration" not in {row[1] for row in db.execute("PRAGMA table_info(g3_limits)")}:
                raise ValueError("Legacy ledger lacks verifiable birth histories")
            previous = db.execute("SELECT configuration FROM g3_limits").fetchone()
            if previous is None:
                if db.execute("SELECT 1 FROM rules").fetchone():
                    raise ValueError("Cannot omit prior unaccounted registrations")
                db.execute("INSERT INTO g3_limits VALUES (?,'0')", (limits,))
            elif previous[0] != limits:
                raise ValueError("Lifetime limits cannot change on restart")
            db.execute("""CREATE TABLE IF NOT EXISTS g3_births (
                id TEXT PRIMARY KEY REFERENCES rules(contract_id) DEFERRABLE INITIALLY DEFERRED,
                parent TEXT REFERENCES g3_births(id), depth INTEGER NOT NULL, code TEXT,
                level TEXT NOT NULL, capacity TEXT NOT NULL, cost TEXT NOT NULL,
                bound_L TEXT NOT NULL, wealth TEXT NOT NULL DEFAULT '1', state TEXT NOT NULL,
                revoked INTEGER DEFAULT 0, candidate TEXT, validation TEXT, patch TEXT)""")
            db.execute("""CREATE TRIGGER IF NOT EXISTS require_birth BEFORE INSERT ON rules
                WHEN NOT EXISTS (SELECT 1 FROM g3_births WHERE id=NEW.contract_id)
                BEGIN SELECT RAISE(ABORT, 'missing G3 birth'); END""")
            db.execute("""CREATE TABLE IF NOT EXISTS g3_history (
                seq INTEGER PRIMARY KEY, id TEXT REFERENCES g3_births(id), state TEXT NOT NULL)""")
            db.execute("""CREATE TRIGGER IF NOT EXISTS record_birth AFTER INSERT ON g3_births
                BEGIN INSERT INTO g3_history(id,state) VALUES(NEW.id,NEW.state); END""")
            db.execute("""CREATE TRIGGER IF NOT EXISTS record_transition AFTER UPDATE OF state ON g3_births
                WHEN NEW.state != OLD.state
                BEGIN INSERT INTO g3_history(id,state) VALUES(NEW.id,NEW.state); END""")
            db.execute("CREATE TABLE IF NOT EXISTS g3_dispatches "
                       "(seed TEXT PRIMARY KEY, id TEXT REFERENCES g3_births(id), "
                       "cost TEXT, exposure TEXT, kind TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS g3_fallback (cost TEXT)")

    @staticmethod
    def _require_state(db, node_id: str, *allowed: RuleLifecycle) -> int:
        _require_id(node_id)
        row = db.execute("SELECT depth,state FROM g3_births WHERE id=? AND NOT revoked",
                         (node_id,)).fetchone()
        if row is None or RuleLifecycle(row[1]) not in allowed:
            raise ValueError("Unknown, revoked or ineligible lifecycle state")
        return row[0]

    @staticmethod
    def _spent(db) -> Fraction:
        return Fraction(db.execute("SELECT spent FROM g3_limits").fetchone()[0])

    def _reserve(self, db, charge: Number) -> None:
        _nonnegative(charge)
        spent = self._spent(db) + exact_number(charge)
        if spent > self._compute:
            raise ValueError("Compute cap exceeded")
        db.execute("UPDATE g3_limits SET spent=?", (str(spent),))

    def register(
        self, contract: StructuralRuleContract, parent: str | None = None, code: str | None = None,
        *, residual_capacity: int = 0, residual_charge: Number = 0, bound_L: Number = 1,
    ) -> Fraction:
        _counts(residual_capacity)
        residual_charge, bound_L = map(exact_number, (residual_charge, bound_L))
        if bool(residual_capacity) != bool(residual_charge):
            raise ValueError("Each fitted residual requires both capacity and compute charges")
        if bound_L <= 0:
            raise ValueError("Require a positive finite envelope")
        with self._registry.transaction() as db:
            depth = 0 if parent is None else 1 + self._require_state(
                db, parent, RuleLifecycle.PROPOSED, RuleLifecycle.SCREENED,
                RuleLifecycle.PROVISIONAL, RuleLifecycle.DECISION_CERTIFIED)
            rows = db.execute("SELECT id,code,depth,capacity FROM g3_births ORDER BY rowid").fetchall()
            if len(rows) >= self._nodes or sum(row[2] == depth for row in rows) >= self._width:
                raise ValueError("Lifetime node or width cap exceeded")
            if sum(int(row[3]) for row in rows) + residual_capacity > self._capacity:
                raise ValueError("Residual model capacity cap exceeded")
            self._reserve(db, residual_charge)
            allocator = LifetimeAlphaAllocator(self._alpha, self._method)
            for old_id, old_code, _, _ in rows:
                allocator.allocate(old_id, old_code)
            level = allocator.allocate(contract.contract_id, code)
            if level != contract.test_budget:
                raise ValueError("Contract must carry its exact scheduled lifetime allocation")
            db.execute("INSERT INTO g3_births(id,parent,depth,code,level,capacity,cost,bound_L,state) "
                       "VALUES (?,?,?,?,?,?,?,?,?)", (contract.contract_id, parent, depth, code,
                       str(level), str(residual_capacity), str(residual_charge),
                       str(bound_L), RuleLifecycle.PROPOSED.value))
            self._registry._insert(db, contract)
            return level

    def screen(self, node_id: str) -> Coverage:
        with self._registry.transaction() as db:
            self._require_state(db, node_id, RuleLifecycle.PROPOSED)
            policy = self._admission
            if policy is None:
                raise ValueError("G1 requires a frozen admission policy")
            rule = self._registry._contract(db, node_id)
            coverage = check_nonvacuous_coverage(
                policy.root, rule.guard, kept_witnesses=rule.witness_set,
                eta_X=policy.eta_X, eta_W=policy.eta_W, eta_H=policy.eta_H)
            if not coverage.passed:
                raise ValueError("G1 coverage failed")
            db.execute("UPDATE g3_births SET state=? WHERE id=?", (RuleLifecycle.SCREENED.value, node_id))
            return coverage

    def history(self, node_id: str) -> tuple[RuleLifecycle, ...]:
        """Read transitions in commit order, including automatic revocations."""
        with self._registry.transaction() as db:
            rows = db.execute("SELECT state FROM g3_history WHERE id=? ORDER BY seq",
                              (_require_id(node_id),))
            return tuple(RuleLifecycle(state) for state, in rows)

    @staticmethod
    def _policy_id(rule: StructuralRuleContract, patch: str) -> str:
        body = json.dumps([rule.contract_id, rule.canonical_key, patch, rule.fallback])
        return hashlib.sha256(body.encode()).hexdigest()

    def provision(self, node_id: str, patch: str) -> str:
        """Freeze the patch and return its complete policy ID for G2."""
        _require_id(patch)
        with self._registry.transaction() as db:
            self._require_state(db, node_id, RuleLifecycle.SCREENED)
            rule = self._registry._contract(db, node_id)
            db.execute("UPDATE g3_births SET state=?,candidate=? WHERE id=?",
                       (RuleLifecycle.PROVISIONAL.value, patch, node_id))
            return self._policy_id(rule, patch)

    def _dispatch(self, db, node_id, seed, charge, remaining_affected_exposure, schedule_kind):
        _require_id(node_id)
        gate = exposure_gate(remaining_affected_exposure, schedule_kind)
        if gate.decision != "ADMIT":
            return gate
        _counts(seed)
        self._require_state(db, node_id, RuleLifecycle.PROVISIONAL, RuleLifecycle.DECISION_CERTIFIED)
        if db.execute("SELECT COUNT(*) FROM g3_dispatches").fetchone()[0] >= self._dispatches:
            raise ValueError("Lifetime dispatch cap exceeded")
        if db.execute("SELECT 1 FROM g3_dispatches WHERE seed=?", (str(seed),)).fetchone():
            raise ValueError("Seed already charged")
        self._reserve(db, charge)
        db.execute("INSERT INTO g3_dispatches VALUES (?,?,?,?,?)", (
            str(seed), node_id, str(exact_number(charge)), str(exact_number(remaining_affected_exposure)),
            schedule_kind))
        return gate

    def dispatch(
        self, node_id: str, seed: int, charge: Number, remaining_affected_exposure: Number,
        schedule_kind: str,
    ) -> ExposureGate:
        with self._registry.transaction() as db:
            return self._dispatch(db, node_id, seed, charge, remaining_affected_exposure, schedule_kind)

    def charge_fallback(self, cost: Number) -> None:
        with self._registry.transaction() as db:
            self._reserve(db, cost)
            db.execute("INSERT INTO g3_fallback VALUES (?)", (str(exact_number(cost)),))

    @staticmethod
    def _close(db, node_id: str, state: RuleLifecycle) -> None:
        """A dependent claim loses deployment rights even after certification."""
        db.execute("UPDATE g3_births SET state=?,patch=NULL WHERE id=?", (state.value, node_id))
        db.execute("""
            WITH RECURSIVE children(id) AS (
                SELECT id FROM g3_births WHERE parent=?
                UNION ALL SELECT b.id FROM g3_births b JOIN children c ON b.parent=c.id)
            UPDATE g3_births SET revoked=1, patch=NULL,
                state=CASE WHEN state=? THEN state ELSE ? END
            WHERE id IN (SELECT id FROM children)""",
            (node_id, RuleLifecycle.FALSIFIED.value, RuleLifecycle.RETIRED.value))

    def retire(self, node_id: str) -> None:
        with self._registry.transaction() as db:
            self._require_state(db, node_id, RuleLifecycle.PROVISIONAL, RuleLifecycle.DECISION_CERTIFIED)
            self._close(db, node_id, RuleLifecycle.RETIRED)

    def _validated_patch(self, db, node_id: str, design_id: str | None = None) -> str:
        self._require_state(db, node_id, RuleLifecycle.PROVISIONAL)
        patch, saved = db.execute("SELECT candidate,validation FROM g3_births WHERE id=?",
                                  (node_id,)).fetchone()
        rule = self._registry._contract(db, node_id)
        p = self._admission
        if p is None:
            raise ValueError("Missing G1 policy")
        ValidationLedger.require_certified(
            db, saved if design_id is None else design_id, self._policy_id(rule, patch),
            rule.law_version, p.reference_policy_id, p.root.mu0, p.root.protected, p.margin)
        return patch

    def attach_validation(self, node_id: str, design_id: str) -> None:
        with self._registry.transaction() as db:
            self._validated_patch(db, node_id, _require_id(design_id))
            db.execute("UPDATE g3_births SET validation=? WHERE id=?", (design_id, node_id))

    def commit_structure(self, patches: Mapping[str, str]) -> None:
        """Publish a validated candidate without granting deployment rights."""
        with self._registry.transaction() as db:
            for node_id, patch in patches.items():
                if _require_id(patch) != self._validated_patch(db, node_id):
                    raise ValueError("The validated patch cannot be replaced")
                db.execute("UPDATE g3_births SET patch=? WHERE id=?", (patch, node_id))

    def certify(self, node_id: str) -> None:
        with self._registry.transaction() as db:
            patch = self._validated_patch(db, node_id)
            if db.execute("SELECT patch FROM g3_births WHERE id=?", (node_id,)).fetchone()[0] != patch:
                raise ValueError("Publish the validated structure before certification")
            db.execute("UPDATE g3_births SET state=? WHERE id=?",
                       (RuleLifecycle.DECISION_CERTIFIED.value, node_id))

    def deploy(self, node_id: str) -> tuple[str, str]:
        with self._registry.transaction() as db:
            self._require_state(db, node_id, RuleLifecycle.DECISION_CERTIFIED)
            patch, = db.execute("SELECT patch FROM g3_births WHERE id=?", (node_id,)).fetchone()
            return patch, self._registry._contract(db, node_id).fallback

    def snapshot(self) -> ResourceSnapshot:
        with self._registry.transaction() as db:
            rows = db.execute("SELECT id,level,state,revoked,patch,capacity,cost "
                              "FROM g3_births ORDER BY rowid").fetchall()
            seeds = tuple(int(s) for (s,) in db.execute("SELECT seed FROM g3_dispatches ORDER BY rowid"))
            charge = self._spent(db)
            fallback = sum((Fraction(c) for (c,) in db.execute("SELECT cost FROM g3_fallback")), Fraction())
        states = {r[0]: RuleLifecycle(r[2]) for r in rows}
        return ResourceSnapshot(
            levels={r[0]: Fraction(r[1]) for r in rows}, seeds=seeds, charge=charge,
            rejections=frozenset(k for k, v in states.items() if v is RuleLifecycle.FALSIFIED),
            revocations=frozenset(r[0] for r in rows if r[3]),
            remaining_nodes=self._nodes - len(rows), remaining_dispatches=self._dispatches - len(seeds),
            remaining_compute=self._compute - charge, structure={r[0]: r[4] for r in rows if r[4]},
            residual_capacity=sum(int(r[5]) for r in rows),
            residual_charge=sum((Fraction(r[6]) for r in rows), Fraction()),
            fallback_charge=fallback, states=states,
        )


@dataclass(frozen=True)
class TransferAssessment:
    allowed: bool
    direct_budget: Fraction
    displacement: Fraction
    exposure_charge: Fraction
    bound: Fraction | None
    total_bound: Fraction | None


@dataclass(frozen=True)
class BudgetedNegativeTransferGuard:
    """Compare to the isolated solver with B0-b left for its own search."""

    tau: Number
    gamma: Number
    beta: Number
    B: Number
    H: Number
    B0: Number
    b: Number

    def __post_init__(self):
        for name in ("tau", "gamma", "beta", "B", "H", "B0", "b"):
            object.__setattr__(self, name, exact_number(getattr(self, name)))
        _nonnegative(self.tau, self.gamma, self.B, self.H, self.B0, self.b)
        if not 0 <= self.beta <= 1 or self.b > self.B0:
            raise ValueError("Invalid failure probability or reserve")

    def evaluate(
        self, spend: Number, switches: Iterable[tuple[Number, Number]],
        reference_loss: Callable[[Fraction], Number],
    ) -> TransferAssessment:
        """Check all switches jointly, using simultaneous conditional upper bounds.

        reference_loss returns deployment loss at a given search budget. Displaced
        value enters once, separately from the bound against the reduced reference.
        The reserve b reduces direct search. The cap tau covers all excess spend,
        including delay or maintenance charges outside that search budget.
        """
        spend = exact_number(spend)
        _nonnegative(spend)
        exposure = risk = Fraction()
        for weight, upper in switches:
            h = exact_number(weight)
            _nonnegative(h)
            exposure += h
            risk += h * max(exact_number(upper), 0)
        allowed = spend <= self.tau and exposure <= self.H and risk <= self.gamma
        direct = self.B0 - self.b
        displacement = exact_number(reference_loss(direct)) - exact_number(reference_loss(self.B0))
        bound = self.tau + self.gamma + self.beta * self.B * self.H if allowed else None
        total = bound + displacement if allowed else None
        return TransferAssessment(allowed, direct, displacement, risk, bound, total)


@dataclass(frozen=True)
class GapDecision:
    decision: str
    lower: Fraction
    upper: Fraction
    new_blocks: int = 0


def _decision(lower: Fraction, upper: Fraction) -> GapDecision:
    if lower > upper:
        raise ValueError("Inconsistent signed gap bounds")
    action = "RETAIN" if lower > 0 else "SWITCH" if upper < 0 else "UNRESOLVED"
    return GapDecision(action, lower, upper)


def _require_region(box: Sequence[tuple[Fraction, Fraction]]) -> None:
    """An empty primitive region can never certify even a sole feasible action."""
    if not box or any(not lo <= hi for lo, hi in box):
        raise ValueError("Empty or inconsistent primitive confidence region")


def _box(intervals: Sequence[tuple[Number, Number]]) -> tuple:
    box = tuple((exact_number(lo), exact_number(hi)) for lo, hi in intervals)
    _require_region(box)
    return box


class SimultaneousConfidenceReuse:
    """Linear costs over a common simultaneous box of invariant primitive means.

    Supply all feasible actions after each change. The caller must replace
    the region if the underlying primitive laws change.
    """

    def __init__(self, intervals: Sequence[tuple[Number, Number]], *,
                 assumption_independent=True, model_version: str = "v1"):
        if not assumption_independent:
            raise ValueError("A rule-dependent certificate cannot survive falsification")
        self._box = _box(intervals)
        self._versions = {"shared": _require_id(model_version)}
        self._dependencies: dict[str, frozenset[str]] = {}
        self._certified: dict[str, bool] = {}
        self._stale: set[str] = set()

    def _lower(self, coefficients: Sequence[Fraction]) -> Fraction:
        return sum(c * (lo if c >= 0 else hi)
                   for c, (lo, hi) in zip(coefficients, self._box, strict=True))

    def certify(self, incumbent: Hashable, actions: Mapping[Hashable, Sequence[Number]]) -> bool:
        _require_region(self._box)
        if incumbent not in actions:
            return False
        vectors = {a: tuple(map(exact_number, coeffs)) for a, coeffs in actions.items()}
        if any(len(v) != len(self._box) for v in vectors.values()):
            raise ValueError("Every action requires one coefficient per primitive")
        for rival, costs in vectors.items():
            if rival != incumbent:
                difference = tuple(b - a for b, a in zip(costs, vectors[incumbent], strict=True))
                if self._lower(difference) <= 0:
                    return False
        return True

    def weight_shift(self, w: Number) -> GapDecision:
        _require_region(self._box)
        weight = exact_number(w)
        if not 0 <= weight <= 1 or len(self._box) != 2:
            raise ValueError("Expected two paired gaps and a weight in [0, 1]")
        gap = (1 - weight, weight)
        return _decision(self._lower(gap), -self._lower(tuple(-v for v in gap)))

    def register_decision(self, decision_id: str, incumbent: Hashable, actions: Mapping,
                          *, dependencies: Iterable[str] = ("shared",)) -> bool:
        """Record every model used by the decision before issuing its certificate."""
        if _require_id(decision_id) in self._dependencies:
            raise ValueError("Decision already registered")
        models = frozenset(dependencies)
        if not models <= self._versions.keys():
            raise ValueError("Unknown model dependency")
        result = self.certify(incumbent, actions)
        self._dependencies[decision_id] = models
        self._certified[decision_id] = result
        return result

    @property
    def model_version(self) -> str:
        return self._versions["shared"]

    def update_model_version(self, version: str, *, model_id: str = "shared") -> frozenset[str]:
        """Invalidate every dependent decision immediately, regardless of guard."""
        if self._versions.get(_require_id(model_id)) == _require_id(version):
            return frozenset()
        self._versions[model_id] = version
        affected = frozenset(k for k, deps in self._dependencies.items() if model_id in deps)
        self._stale.update(affected)
        return affected

    def is_certified(self, decision_id: str) -> bool:
        _require_region(self._box)
        if decision_id not in self._dependencies:
            raise ValueError("Unknown decision")
        return decision_id not in self._stale and self._certified[decision_id]

    def recheck(self, policies: Mapping, guard: Iterable[str]) -> dict[str, bool]:
        """Omitted decisions stay invalid until fresh action sets arrive."""
        affected = self._stale.union(guard)
        if not affected.union(policies) <= self._dependencies.keys():
            raise ValueError("Unknown decision")
        self._stale.update(affected)
        results = {key: self.certify(*policies[key]) for key in affected.intersection(policies)}
        self._certified.update(results)
        self._stale.difference_update(results)
        return {key: self.is_certified(key) for key in affected}


class FlatSignedExactRecomputer:
    """Flat control enumerating the four box corners for a two-gap weight shift."""

    def __init__(self, intervals: Sequence[tuple[Number, Number]]):
        self._box = _box(intervals)

    def weight_shift(self, w: Number) -> GapDecision:
        _require_region(self._box)
        weight = exact_number(w)
        if not 0 <= weight <= 1 or len(self._box) != 2:
            raise ValueError("Expected two paired gaps and a weight in [0, 1]")
        values = [x + weight * (y - x) for x in self._box[0] for y in self._box[1]]
        return _decision(min(values), max(values))


class FlatFIFOMargin:
    """Keep a strict margin only when the certified unsigned shift is smaller."""

    @staticmethod
    def renew(margin: Number, absolute_shift: Number) -> bool:
        margin, absolute_shift = map(exact_number, (margin, absolute_shift))
        _nonnegative(absolute_shift)
        return margin > absolute_shift

    @classmethod
    def revisit(cls, changes: Iterable[tuple[Hashable, Number, Number]]) -> tuple:
        """Return the unresolved queue in arrival order."""
        return tuple(key for key, margin, shift in changes if not cls.renew(margin, shift))


@dataclass(frozen=True)
class TraceComparison:
    identical: bool
    scheduling_credit: bool | None
    indexing_credit: bool | None
    overhead_delta: Fraction


@dataclass(frozen=True)
class Attribution:
    attributable: bool
    effects: Mapping[str, Fraction]
    activity: Mapping[str, int]


@dataclass(frozen=True)
class TreatmentEvent:
    """A matched opportunity with the schedule and decision actually executed."""

    event_id: str
    schedule: str
    action: str

    def __post_init__(self):
        for value in (self.event_id, self.schedule, self.action):
            _require_id(value)


class FactorialAttributionAuditor:
    """Separate operational traces from accounting overhead and check intervention activity."""

    @staticmethod
    def compare(
        flat_trace: Sequence, graph_trace: Sequence, flat_overhead: Number, graph_overhead: Number,
    ) -> TraceComparison:
        flat_overhead, graph_overhead = map(exact_number, (flat_overhead, graph_overhead))
        _nonnegative(flat_overhead, graph_overhead)
        identical = tuple(flat_trace) == tuple(graph_trace)
        # A difference still needs a controlled experiment to attribute a cause.
        credit = False if identical else None
        return TraceComparison(identical, credit, credit, graph_overhead - flat_overhead)

    @staticmethod
    def audit(
        traces: Mapping[str, Sequence[TreatmentEvent]],
        activity: Mapping[str, int] | None,
        losses: Mapping[str, Number],
    ) -> Attribution:
        """Match operational events across all four arms. Counts are audit checks only."""
        arms = {"F00", "H10", "F01", "G11"}
        if traces.keys() != arms or losses.keys() != arms:
            raise ValueError("Require all four factorial arms")
        if activity is not None:
            _counts(*activity.values())
        losses = {arm: exact_number(loss) for arm, loss in losses.items()}
        logs = {}
        for arm, trace in traces.items():
            log = {}
            for event in trace:
                if not isinstance(event, TreatmentEvent) or event.event_id in log:
                    raise ValueError("Require unique recorded treatment events")
                log[event.event_id] = event.schedule, event.action
            logs[arm] = log
        ids = logs["F00"].keys()
        if any(log.keys() != ids for log in logs.values()):
            return Attribution(False, {}, {})

        def changed(left, right):
            return {key for key in ids if logs[left][key] != logs[right][key]}

        h_events = changed("F00", "H10")
        v_events = changed("F00", "F01")
        overlap = h_events & v_events & changed("F01", "G11") & changed("H10", "G11")
        counts = MappingProxyType({"F00": 0, "H10": len(h_events), "F01": len(v_events),
                                   "G11": len(overlap)})
        if not overlap or (activity is not None and activity != counts):
            return Attribution(False, {}, counts)
        h = losses["H10"] - losses["F00"]
        v = losses["F01"] - losses["F00"]
        interaction = losses["G11"] - losses["F01"] - h
        return Attribution(True, {"H_at_V0": h, "V_at_H0": v, "interaction": interaction}, counts)
