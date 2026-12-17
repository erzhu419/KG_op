"""Public Phase 0 interventions and the induced finite sign library."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from types import MappingProxyType
from typing import Iterable, Mapping

from shared_rule_simopt.contracts.rule_contract import exact_number, normalize_token

G0 = frozenset({"guarded_order", "approximate_symmetry", "localized_exception"})


def _sign(value: int) -> int:
    value = exact_number(value)
    if value not in (-1, 1):
        raise ValueError("expected an action sign of -1 or +1")
    return int(value)


@dataclass(frozen=True, slots=True)
class GuardedRule:
    """An explicit economic projection of a structural proposal.

    Order predicts an intervention direction. Symmetry proposes a common
    direction for matched contexts. Its tolerance alone cannot imply the
    direction, so the sign must be supplied separately. A local exception
    reverses a default action on the guard. Evidence still needs a contract.
    """

    kind: str
    guard: tuple[str, ...]
    sign: int
    fallback: int

    def __post_init__(self) -> None:
        if self.kind not in G0:
            raise ValueError("unknown Phase 0 grammar operation")
        if not isinstance(self.guard, (list, tuple)) or not self.guard:
            raise ValueError("expand the guard into a nonempty set of context IDs")
        guard = tuple(sorted(set(map(normalize_token, self.guard))))
        object.__setattr__(self, "guard", guard)
        object.__setattr__(self, "sign", _sign(self.sign))
        object.__setattr__(self, "fallback", _sign(self.fallback))
        if self.kind == "approximate_symmetry" and len(guard) < 2:
            raise ValueError("symmetry requires at least two matched contexts")
        if self.kind == "localized_exception" and self.sign == self.fallback:
            raise ValueError("a local exception must change the decision")


def decision_projection(rule: GuardedRule, contexts: Iterable[str]) -> tuple[int, ...]:
    """Return one sign per context in the frozen portfolio order."""
    if isinstance(contexts, str):
        raise ValueError("provide a sequence of context IDs")
    ordered = tuple(map(normalize_token, contexts))
    support = set(ordered)
    guard = set(rule.guard)
    if len(support) != len(ordered) or not guard <= support:
        raise ValueError("context IDs must be unique and include every guarded context")
    return tuple(rule.sign if j in guard else rule.fallback for j in ordered)


@dataclass(frozen=True, slots=True)
class PatternDiagnostics:
    patterns: tuple[tuple[int, ...], ...]
    distances: Mapping[tuple[int, int], int]
    duplicates: tuple[tuple[int, int], ...]
    min_separation: float | None
    coordinate_comparisons: int


def diagnose_patterns(patterns: Iterable[Iterable[int]]) -> PatternDiagnostics:
    """Include duplicates when reporting the minimum Hamming fraction."""
    rows = tuple(tuple(map(_sign, row)) for row in patterns)
    if not rows or not rows[0] or any(len(p) != len(rows[0]) for p in rows):
        raise ValueError("expected a nonempty rectangular sign library")
    distances = {
        (i, j): sum(a != b for a, b in zip(rows[i], rows[j]))
        for i, j in combinations(range(len(rows)), 2)
    }
    m = len(rows[0])
    return PatternDiagnostics(
        rows, MappingProxyType(distances),
        tuple(pair for pair, distance in distances.items() if distance == 0),
        min(distances.values()) / m if distances else None,
        len(distances) * m,
    )
