"""Sealed observations and authoritative, precommitted linear betting.

A trusted simulator adapter owns record and timeout. It hides all progress,
timing and arm values until release. The ledger cannot establish the simulator
law or authenticate a dishonest adapter. Each seed designates a fresh stream.
Only the controller's registry can hold funded processes. A memory-only
collector is available for observation and work accounting without any tests.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from math import prod
from typing import Iterable

from shared_rule_simopt.contracts.rule_contract import Number, RuleLifecycle, exact_number, normalize_token
from shared_rule_simopt.decision_risk.gates_and_reuse import LifecycleResourceController
from shared_rule_simopt.discovery.e_process import BoundedBetting


def _encode_wealth(value: Fraction) -> str:
    # Long products can exceed Python's integer-to-decimal digit limit.
    return f"{value.numerator:x}/{value.denominator:x}"


def _decode_wealth(value: str) -> Fraction:
    numerator, _, denominator = value.partition("/")
    return Fraction(int(numerator, 16), int(denominator or "1", 16))


def _identifiers(names: Iterable[str]) -> tuple[str, ...]:
    if isinstance(names, str):
        raise ValueError("Provide a sequence of IDs")
    ids = tuple(names)
    if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("IDs must be distinct nonempty strings")
    return ids


@dataclass(frozen=True, slots=True)
class BetCommitment:
    """The witness order fixes a scalar or a first-minus-second contrast.

    The contract's tolerance is always subtracted. Eligible arms are the
    physical names in that order, possibly a subset of a shared block.
    """

    test_id: str
    witness_id: tuple[str, ...]
    oriented_contrast: tuple[Number, ...]
    bet_fraction: Number
    eligible_arms: tuple[str, ...]
    allocated_level: Number

    def __post_init__(self):
        _identifiers((self.test_id,))
        witness = tuple(map(normalize_token, _identifiers(self.witness_id)))
        arms = _identifiers(self.eligible_arms)
        coefficients = tuple(map(exact_number, self.oriented_contrast))
        if (tuple(map(normalize_token, arms)) != witness or
                (len(witness), coefficients) not in ((1, (1,)), (2, (1, -1)))):
            raise ValueError("Eligible arms and orientation must match the ordered witness")
        bet, level = exact_number(self.bet_fraction), exact_number(self.allocated_level)
        if not 0 <= bet <= 1 or not 0 < level < 1:
            raise ValueError("Invalid bet or allocated level")
        object.__setattr__(self, "witness_id", witness)
        object.__setattr__(self, "eligible_arms", arms)
        object.__setattr__(self, "oriented_contrast", coefficients)
        object.__setattr__(self, "bet_fraction", bet)
        object.__setattr__(self, "allocated_level", level)


@dataclass(frozen=True, slots=True)
class CRNBlockReceipt:
    block_id: str
    seed: int
    arms: tuple[str, ...]
    commitments: tuple[BetCommitment, ...]
    trajectories: int
    batches: int
    shared_path: bool
    simultaneous: tuple[str, ...]
    values: tuple[Fraction, ...]

    @property
    def tests(self) -> tuple[str, ...]:
        return tuple(plan.test_id for plan in self.commitments)

    @property
    def joint_dependence(self) -> bool:
        return len(self.tests) > 1


@dataclass(frozen=True, slots=True)
class ProcessState:
    test_id: str
    allocated_level: Fraction
    value: Fraction
    rejected: bool


@dataclass(frozen=True, slots=True)
class SimultaneousCertificate:
    """A separately funded marginal through a named block, never a new increment."""

    block_id: str
    canonical_key: str
    law_version: str
    witness_id: tuple[str, ...]
    process: ProcessState


class IndependentTrialLedger:
    def __init__(self, controller: LifecycleResourceController | None = None):
        self._controller = controller
        if controller is None:
            self._memory = sqlite3.connect(":memory:")
        with self._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS crn_blocks (
                block_id TEXT PRIMARY KEY, seed TEXT UNIQUE, arms TEXT, trajectories INTEGER,
                batches INTEGER, shared INTEGER, status TEXT DEFAULT 'PENDING')""")
            db.execute("""CREATE TABLE IF NOT EXISTS crn_results (
                block_id TEXT, arm TEXT, outcome TEXT, PRIMARY KEY(block_id,arm))""")
            db.execute("""CREATE TABLE IF NOT EXISTS crn_bets (
                block_id TEXT, test_id TEXT, witness TEXT, coefficients TEXT, bet TEXT,
                eligible TEXT, level TEXT, simultaneous INTEGER, factor TEXT, wealth TEXT,
                PRIMARY KEY(block_id,test_id))""")

    @contextmanager
    def _transaction(self):
        if self._controller is None:
            with self._memory as db:
                yield db
        else:
            with self._controller._registry.transaction() as db:
                yield db

    def process(self, test_id: str) -> ProcessState:
        _identifiers((test_id,))
        if self._controller is None:
            raise ValueError("A funded process needs a persistent registry")
        with self._transaction() as db:
            row = db.execute("SELECT level,wealth,state FROM g3_births WHERE id=?", (test_id,)).fetchone()
            if not row:
                raise ValueError("Unknown birth")
            return ProcessState(test_id, Fraction(row[0]), _decode_wealth(row[1]),
                                row[2] == RuleLifecycle.FALSIFIED.value)

    def register(
        self, block_id: str, seed: int, arms: Iterable[str], tests: Iterable[BetCommitment] = (),
        *, trajectories: int | None = None, batches: int = 1, shared_path: bool = False,
        simultaneous: Iterable[str] = (), charge: Number | None = None,
        remaining_affected_exposure: Number | None = None, schedule_kind: str = "known_schedule",
    ) -> None:
        """Reserve mates and bets before observing any outcome.

        Every batch runs every arm at least once. Shared-path mode evaluates
        multiple quantities on exactly one trajectory in one batch.
        """
        _identifiers((block_id,))
        arms, plans = _identifiers(arms), tuple(tests)
        if not arms or len(set(map(normalize_token, arms))) != len(arms):
            raise ValueError("Require distinct physical arms")
        if any(not isinstance(plan, BetCommitment) for plan in plans):
            raise ValueError("Require pre-reveal bet commitments for every test")
        ids = _identifiers(p.test_id for p in plans)
        simultaneous = _identifiers(simultaneous)
        if not set(simultaneous) <= set(ids):
            raise ValueError("Simultaneous claims require separate funded commitments")
        if type(seed) is not int or seed < 0 or type(shared_path) is not bool:
            raise ValueError("Require a nonnegative seed and explicit work mode")
        if trajectories is None:
            trajectories = 1 if shared_path else len(arms)
        if any(type(n) is not int or n < 1 for n in (trajectories, batches)):
            raise ValueError("Work counts must be positive integers")
        if shared_path:
            if trajectories != 1 or batches != 1 or len(arms) < 2:
                raise ValueError("A shared path must have multiple arms and one trajectory and batch")
        elif trajectories < batches * len(arms):
            raise ValueError("Each arm requires at least one trajectory per batch")
        with self._transaction() as db:
            if db.execute("SELECT 1 FROM crn_blocks WHERE status='INVALID'").fetchone():
                raise ValueError("Dispatch halted after timeout or protocol violation")
            if db.execute("SELECT 1 FROM crn_blocks WHERE block_id=? OR seed=?",
                          (block_id, str(seed))).fetchone():
                raise ValueError("Expected a fresh block ID and seed")
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='g2_receipts'").fetchone():
                if db.execute("SELECT 1 FROM g2_receipts WHERE receipt_id=?", (block_id,)).fetchone():
                    raise ValueError("Cannot recycle a validation receipt for discovery")
            if self._controller is None:
                if plans:
                    raise ValueError("Funded testing requires a persistent controller")
            else:
                if not plans or charge is None or remaining_affected_exposure is None:
                    raise ValueError("Require a funded block, explicit charge and remaining exposure")
                gate = self._controller._dispatch(db, ids[0], seed, charge,
                                                  remaining_affected_exposure, schedule_kind)
                if gate.decision != "ADMIT":
                    raise ValueError("No remaining exposure")
            for p in plans:
                self._controller._require_state(db, p.test_id, RuleLifecycle.PROVISIONAL,
                                                RuleLifecycle.DECISION_CERTIFIED)
                rule = self._controller._registry._contract(db, p.test_id)
                if (p.witness_id not in rule.witness_set or p.allocated_level != rule.test_budget
                        or not set(p.eligible_arms) <= set(arms)):
                    raise ValueError("Bet outside the registered witness, arms or level")
                if p.test_id in simultaneous and len(rule.witness_set) != 1:
                    raise ValueError("Historical coverage requires an isolated witness claim")
                db.execute("INSERT INTO crn_bets VALUES (?,?,?,?,?,?,?,?,NULL,NULL)", (
                    block_id, p.test_id, json.dumps(p.witness_id),
                    json.dumps(list(map(str, p.oriented_contrast))), str(p.bet_fraction),
                    json.dumps(p.eligible_arms), str(p.allocated_level), p.test_id in simultaneous))
            db.execute("INSERT INTO crn_blocks VALUES (?,?,?,?,?,?,'PENDING')",
                       (block_id, str(seed), json.dumps(arms), trajectories, batches, shared_path))

    def _deposit(self, block_id, arm, value, *, late=False, timeout=False):
        _identifiers((block_id,))
        _identifiers((arm,))
        error = None
        with self._transaction() as db:
            row = db.execute("SELECT arms FROM crn_blocks WHERE block_id=? AND status='PENDING'",
                             (block_id,)).fetchone()
            if not row:
                raise ValueError("Unknown or closed block")
            if db.execute("SELECT 1 FROM crn_results WHERE block_id=? AND arm=?",
                          (block_id, arm)).fetchone():
                raise ValueError("An arm result is immutable")
            if arm not in json.loads(row[0]) or late:
                error = ValueError("Post-reveal or undeclared arm selection invalidates the block")
            else:
                try:
                    data = None if timeout else str(exact_number(value))
                    db.execute("INSERT INTO crn_results VALUES (?,?,?)", (block_id, arm, data))
                except ValueError as exc:
                    error = exc
            if timeout or error:
                db.execute("UPDATE crn_blocks SET status='INVALID' WHERE block_id=?", (block_id,))
        # Commit the broken seal before returning an error to the adapter.
        if error:
            raise error

    def record(self, block_id: str, arm: str, value: Number, *,
               selected_after_reveal: bool = False) -> None:
        self._deposit(block_id, arm, value, late=selected_after_reveal)

    def timeout(self, block_id: str, arm: str) -> None:
        self._deposit(block_id, arm, None, timeout=True)

    @staticmethod
    def _receipt(db, block_id: str) -> CRNBlockReceipt:
        seed, arms, trajectories, batches, shared = db.execute(
            "SELECT seed,arms,trajectories,batches,shared FROM crn_blocks WHERE block_id=?",
            (block_id,)).fetchone()
        arms = tuple(json.loads(arms))
        results = dict(db.execute("SELECT arm,outcome FROM crn_results WHERE block_id=?", (block_id,)))
        if len(results) != len(arms) or None in results.values():
            raise ValueError("Partial block cannot be released")
        plans, simultaneous = [], []
        for test, witness, coeff, bet, eligible, level, covered in db.execute(
            "SELECT test_id,witness,coefficients,bet,eligible,level,simultaneous "
            "FROM crn_bets WHERE block_id=? ORDER BY rowid", (block_id,)
        ):
            plans.append(BetCommitment(test, tuple(json.loads(witness)),
                                       tuple(map(Fraction, json.loads(coeff))), Fraction(bet),
                                       tuple(json.loads(eligible)), Fraction(level)))
            if covered:
                simultaneous.append(test)
        return CRNBlockReceipt(block_id, int(seed), arms, tuple(plans), trajectories, batches,
                               bool(shared), tuple(simultaneous), tuple(Fraction(results[a]) for a in arms))

    def _increments(self, db, receipt):
        outcomes = dict(zip(receipt.arms, receipt.values, strict=True))
        for plan in receipt.commitments:
            test = plan.test_id
            bound, wealth, state = db.execute(
                "SELECT bound_L,wealth,state FROM g3_births WHERE id=?", (test,)).fetchone()
            if state in (RuleLifecycle.FALSIFIED.value, RuleLifecycle.RETIRED.value):
                # Already dispatched work remains charged after a stopping time.
                continue
            rule = self._controller._registry._contract(db, test)
            z = sum(c * outcomes[a] for c, a in zip(plan.oriented_contrast, plan.eligible_arms,
                                                     strict=True)) - rule.tolerance
            factor = BoundedBetting.increment(Fraction(bound), plan.bet_fraction, z)
            yield test, factor, _decode_wealth(wealth) * factor, plan.allocated_level

    def release(self, block_id: str, *, order: str = "registration") -> CRNBlockReceipt:
        """Consume all eligible marginals atomically before revealing a sealed block."""
        _identifiers((block_id,))
        with self._transaction() as db:
            first = db.execute("SELECT block_id,status FROM crn_blocks WHERE status!='RELEASED' "
                               "ORDER BY rowid LIMIT 1").fetchone()
            if order != "registration" or first != (block_id, "PENDING"):
                raise ValueError("Release intact blocks once in registration order")
            receipt = self._receipt(db, block_id)
            try:
                updates = list(self._increments(db, receipt))
            except ValueError:
                db.execute("UPDATE crn_blocks SET status='INVALID' WHERE block_id=?", (block_id,))
            else:
                for test, factor, wealth, level in updates:
                    encoded = _encode_wealth(wealth)
                    db.execute("UPDATE crn_bets SET factor=?,wealth=? WHERE block_id=? AND test_id=?",
                               (str(factor), encoded, block_id, test))
                    db.execute("UPDATE g3_births SET wealth=? WHERE id=?", (encoded, test))
                    if wealth * level >= 1:
                        self._controller._close(db, test, RuleLifecycle.FALSIFIED)
                db.execute("UPDATE crn_blocks SET status='RELEASED' WHERE block_id=?", (block_id,))
                return receipt
        raise ValueError("Contrast outside its envelope invalidates the entire block")

    def simultaneous_evidence(self, block_id: str, claim_id: str) -> SimultaneousCertificate:
        _identifiers((block_id,))
        _identifiers((claim_id,))
        with self._transaction() as db:
            row = db.execute("SELECT level,wealth,witness FROM crn_bets WHERE block_id=? AND "
                             "test_id=? AND simultaneous AND wealth IS NOT NULL",
                             (block_id, claim_id)).fetchone()
            if not row:
                raise ValueError("Claim lacks preregistered simultaneous coverage")
            rule = self._controller._registry._contract(db, claim_id)
            level, wealth = Fraction(row[0]), _decode_wealth(row[1])
            return SimultaneousCertificate(
                block_id, rule.canonical_key, rule.law_version, tuple(json.loads(row[2])),
                ProcessState(claim_id, level, wealth, level * wealth >= 1))

    def independent_product(self, increments: Iterable[tuple[str, str]]) -> Fraction:
        """Reconstruct a funded process prefix without post-selection of factors."""
        keys = tuple(increments)
        if not keys or any(not isinstance(k, tuple) or len(k) != 2 for k in keys):
            raise ValueError("Supply only recorded (block_id, test_id) pairs")
        _identifiers(block for block, _ in keys)
        for _, test in keys:
            _identifiers((test,))
        with self._transaction() as db:
            rows = db.execute("SELECT block_id,test_id,factor FROM crn_bets WHERE test_id=? "
                              "AND factor IS NOT NULL ORDER BY rowid LIMIT ?",
                              (keys[0][1], len(keys))).fetchall()
            if keys != tuple((b, t) for b, t, _ in rows):
                raise ValueError("Require an intact, ordered, single-process prefix")
            return prod((Fraction(f) for _, _, f in rows), start=Fraction(1))

    @property
    def receipts(self) -> tuple[CRNBlockReceipt, ...]:
        with self._transaction() as db:
            return tuple(self._receipt(db, key) for key, in db.execute(
                "SELECT block_id FROM crn_blocks WHERE status='RELEASED' ORDER BY rowid"))

    @property
    def timeouts(self) -> tuple[tuple[str, str], ...]:
        with self._transaction() as db:
            return tuple(db.execute("SELECT block_id,arm FROM crn_results "
                                    "WHERE outcome IS NULL ORDER BY rowid"))

    @property
    def seed_history(self) -> tuple[int, ...]:
        with self._transaction() as db:
            return tuple(int(seed) for seed, in db.execute("SELECT seed FROM crn_blocks ORDER BY rowid"))

    @property
    def physical_blocks(self) -> int:
        with self._transaction() as db:
            return db.execute("SELECT COUNT(*) FROM crn_blocks").fetchone()[0]

    @property
    def simulated_arms(self) -> int:
        with self._transaction() as db:
            return sum(len(json.loads(arms)) for arms, in db.execute("SELECT arms FROM crn_blocks"))

    @property
    def trajectories(self) -> int:
        with self._transaction() as db:
            return sum(n for n, in db.execute("SELECT trajectories FROM crn_blocks"))

    @property
    def batches(self) -> int:
        with self._transaction() as db:
            return sum(n for n, in db.execute("SELECT batches FROM crn_blocks"))
