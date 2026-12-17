"""A sealed CRN collector with immutable registrations and public receipts.

Use one serialized collector per experiment. The simulator adapter owns
record, timeout, release and the timeout audit. It reports one aggregate per
fully completed arm and keeps progress, timing and intermediate results hidden
from the controller. Only released receipts may drive adaptive choices.
Each seed designates a fresh stream. Test IDs name frozen predictable designs.
The ledger can enforce release order, but cannot validate a simulator's law.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import isfinite, prod
from typing import Iterable


def _identifiers(names: Iterable[str]) -> tuple[str, ...]:
    if isinstance(names, str):
        raise ValueError("provide a sequence of IDs")
    ids = tuple(names)
    if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("IDs must be distinct nonempty strings")
    return ids


@dataclass(frozen=True, slots=True)
class _Registration:
    block_id: str
    seed: int
    arms: tuple[str, ...]
    tests: tuple[str, ...]
    trajectories: int
    batches: int
    simultaneous: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CRNBlockReceipt(_Registration):
    """A joint observation with values in the original arm order."""

    values: tuple[float, ...]

    def __post_init__(self) -> None:
        for field_name in ("arms", "tests", "simultaneous"):
            object.__setattr__(self, field_name, _identifiers(getattr(self, field_name)))
        values = tuple(map(float, self.values))
        if not self.arms or len(values) != len(self.arms) or not all(map(isfinite, values)):
            raise ValueError("a receipt requires one finite aggregate for every arm")
        object.__setattr__(self, "values", values)

    @property
    def joint_dependence(self) -> bool:
        return len(self.tests) + len(self.simultaneous) > 1


@dataclass(frozen=True, eq=False)
class IndependentTrialLedger:
    """Append-only accounting with a read-only public view.

    Registration is dispatch. All declared work is charged at that point.
    An informative timeout or a broken seal permanently blocks release from
    that position onward. Previously released evidence remains available.
    """

    _plans: dict[str, _Registration] = field(default_factory=dict, init=False, repr=False)
    _seeds: set[int] = field(default_factory=set, init=False, repr=False)
    _waiting: deque[str] = field(default_factory=deque, init=False, repr=False)
    _results: dict[str, dict[str, float]] = field(default_factory=dict, init=False, repr=False)
    _released: dict[str, CRNBlockReceipt] = field(default_factory=dict, init=False, repr=False)
    _test_order: dict[str, deque[str]] = field(default_factory=dict, init=False, repr=False)
    _credited: set[tuple[str, str]] = field(default_factory=set, init=False, repr=False)
    _invalid: set[str] = field(default_factory=set, init=False, repr=False)
    _timeouts: list[tuple[str, str]] = field(default_factory=list, init=False, repr=False)

    def register(self, block_id: str, seed: int, arms: Iterable[str], tests: Iterable[str],
                 *, trajectories: int | None = None, batches: int = 1,
                 simultaneous: Iterable[str] = ()) -> None:
        """Reserve all mates, readers and any already funded simultaneous claims."""
        _identifiers((block_id,))
        if self._invalid:
            raise ValueError("dispatch halted after timeout or protocol violation")
        if type(seed) is not int or seed < 0 or seed in self._seeds or block_id in self._plans:
            raise ValueError("expected a fresh block ID and unused nonnegative seed")
        arms, tests = _identifiers(arms), _identifiers(tests)
        simultaneous = _identifiers(simultaneous)
        if not arms or set(tests).intersection(simultaneous):
            raise ValueError("supply arms and separate fresh tests from simultaneous claims")
        if trajectories is None:
            trajectories = len(arms)
        if any(type(n) is not int or n < 1 for n in (trajectories, batches)):
            raise ValueError("work counts must be positive integers")

        self._plans[block_id] = _Registration(
            block_id, seed, arms, tests, trajectories, batches, simultaneous
        )
        self._seeds.add(seed)
        self._waiting.append(block_id)
        self._results[block_id] = {}
        for test in tests:
            self._test_order.setdefault(test, deque()).append(block_id)

    def _pending_arm(self, block_id: str, arm: str) -> None:
        if block_id not in self._results:
            raise ValueError("unknown or already released block")
        if arm not in self._plans[block_id].arms:
            self._invalid.add(block_id)
            raise ValueError("arm was not preregistered before seeing its CRN mate")
        if arm in self._results[block_id] or (block_id, arm) in self._timeouts:
            raise ValueError("arm result or timeout is immutable")

    def record(self, block_id: str, arm: str, value: float, *,
               selected_after_reveal: bool = False) -> None:
        """Deposit a complete arm without emitting any confirmatory outcome."""
        self._pending_arm(block_id, arm)
        if selected_after_reveal:
            self._invalid.add(block_id)
            raise ValueError("post-reveal arm selection invalidates the block")
        if not isfinite(value):
            self._invalid.add(block_id)
            raise ValueError("expected a finite complete arm outcome")
        self._results[block_id][arm] = float(value)

    def timeout(self, block_id: str, arm: str) -> None:
        self._pending_arm(block_id, arm)
        self._timeouts.append((block_id, arm))
        self._invalid.add(block_id)

    def release(self, block_id: str, *, order: str = "registration") -> CRNBlockReceipt:
        if order != "registration" or not self._waiting or self._waiting[0] != block_id:
            raise ValueError("release complete blocks once in registration order")
        if block_id in self._invalid:
            raise ValueError("abstain after timeout or broken seal")
        plan = self._plans[block_id]
        results = self._results[block_id]
        if len(results) != len(plan.arms):
            raise ValueError("partial block cannot be released")
        receipt = CRNBlockReceipt(
            block_id, plan.seed, plan.arms, plan.tests, plan.trajectories, plan.batches,
            plan.simultaneous, tuple(results[arm] for arm in plan.arms),
        )
        self._released[block_id] = receipt
        self._waiting.popleft()
        del self._results[block_id]
        return receipt

    def credit(self, block_id: str, test_id: str) -> CRNBlockReceipt:
        """Consume one preregistered marginal update, with no skipping or replay."""
        queue = self._test_order.get(test_id)
        if block_id not in self._released or not queue or queue[0] != block_id:
            raise ValueError("expected the next released, preregistered block for this test")
        queue.popleft()
        self._credited.add((block_id, test_id))
        return self._released[block_id]

    def simultaneous_evidence(self, block_id: str, claim_id: str) -> CRNBlockReceipt:
        """Reference a previously covered claim without granting a fresh bet."""
        receipt = self._released.get(block_id)
        if receipt is None or claim_id not in receipt.simultaneous:
            raise ValueError("claim lacks preregistered simultaneous coverage")
        return receipt

    def independent_product(self, factors: Iterable[tuple[str, str, float]]) -> float:
        """Require distinct physical blocks. Conditional factor validity is external."""
        used = set()
        values = []
        for block, test, factor in factors:
            if block in used:
                raise ValueError("cannot multiply dependent factors from the same CRN block")
            if (block, test) not in self._credited or not isfinite(factor) or factor < 0:
                raise ValueError("expected a finite nonnegative credited increment")
            used.add(block)
            values.append(factor)
        return prod(values, start=1.0)

    @property
    def receipts(self) -> tuple[CRNBlockReceipt, ...]:
        return tuple(self._released.values())

    @property
    def timeouts(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._timeouts)

    @property
    def seed_history(self) -> tuple[int, ...]:
        return tuple(plan.seed for plan in self._plans.values())

    @property
    def physical_blocks(self) -> int:
        return len(self._plans)

    @property
    def simulated_arms(self) -> int:
        return sum(len(plan.arms) for plan in self._plans.values())

    @property
    def trajectories(self) -> int:
        return sum(plan.trajectories for plan in self._plans.values())

    @property
    def batches(self) -> int:
        return sum(plan.batches for plan in self._plans.values())
