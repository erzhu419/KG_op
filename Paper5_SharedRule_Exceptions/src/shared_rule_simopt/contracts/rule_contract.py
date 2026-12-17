"""Finite-domain structural claims and the lifetime register of null hypotheses."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import unicodedata
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from numbers import Integral, Real
from operator import index
from pathlib import Path
from typing import Iterator


Number = int | float | Fraction | Decimal | Real


def exact_number(x: Number) -> Fraction:
    """Preserve the supplied value, including every bit of a binary float."""
    if isinstance(x, bool) or not isinstance(x, (Real, Decimal)):
        raise ValueError("Expected an integer, binary float, Fraction or Decimal")
    try:
        if isinstance(x, Integral):
            return Fraction(index(x))
        # Fractions can contain NumPy integers. Unwrap both components before
        # any arithmetic, preserving even extended-precision binary floats.
        numerator, denominator = x.as_integer_ratio()
        return Fraction(index(numerator), index(denominator))
    except (AttributeError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Expected a finite quantity") from exc


class RuleLifecycle(str, Enum):
    PROPOSED = "PROPOSED"
    SCREENED = "SCREENED"
    PROVISIONAL = "PROVISIONAL"
    FALSIFIED = "FALSIFIED"
    DECISION_CERTIFIED = "DECISION_CERTIFIED"
    RETIRED = "RETIRED"


def normalize_token(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty public identifier")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _tokens(items, *, ordered: bool = False) -> tuple[str, ...]:
    if not isinstance(items, (list, tuple)) or not items:
        raise ValueError("expected a nonempty sequence of identifiers")
    normalized = tuple(map(normalize_token, items))
    return normalized if ordered else tuple(sorted(set(normalized)))


@dataclass(frozen=True, slots=True)
class StructuralRuleContract:
    """Twelve scientific fields plus an administrative contract ID.

    Guards are expanded sets of public context IDs. Witness tuples encode
    oriented contrasts in a fixed vocabulary. Names use case-insensitive
    Unicode tokens with collapsed whitespace. The vocabulary must already
    equate synonyms and bind each estimand to its target population.
    """

    contract_id: str
    estimand: str
    guard: tuple[str, ...]
    witness_set: tuple[tuple[str, ...], ...]
    tolerance: Number
    sampling_law: str
    noise_envelope: str
    birth_time: int
    test_budget: Number
    decision_projection: str
    influence_scope: tuple[str, ...]
    fallback: str
    law_version: str

    def __post_init__(self) -> None:
        normalize_token(self.contract_id)
        for field in ("estimand", "sampling_law", "noise_envelope",
                      "decision_projection", "fallback", "law_version"):
            object.__setattr__(self, field, normalize_token(getattr(self, field)))
        for field in ("guard", "influence_scope"):
            object.__setattr__(self, field, _tokens(getattr(self, field)))
        if not isinstance(self.witness_set, (list, tuple)) or not self.witness_set:
            raise ValueError("the complete set of oriented witnesses is required")
        witnesses = {_tokens(w, ordered=True) for w in self.witness_set}
        if any(not set(w).issubset(self.guard) for w in witnesses):
            raise ValueError("each witness must lie entirely within the guard")
        object.__setattr__(self, "witness_set", tuple(sorted(witnesses)))
        if type(self.birth_time) is not int or self.birth_time < 0:
            raise ValueError("birth_time must be a nonnegative integer")
        object.__setattr__(self, "tolerance", exact_number(self.tolerance))
        object.__setattr__(self, "test_budget", exact_number(self.test_budget))
        if self.tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        if not 0 < self.test_budget < 1:
            raise ValueError("test_budget must lie strictly between zero and one")

    @property
    def canonical_key(self) -> str:
        """Identify the null independently of protocol, budget and consequences."""
        claim = (self.law_version, self.estimand, self.guard, self.witness_set, str(self.tolerance))
        return hashlib.sha256(json.dumps(claim, separators=(",", ":")).encode()).hexdigest()


class GlobalRuleRegistry:
    """Append-only claim identities shared by every branch using the same file."""

    def __init__(self, path: str | Path):
        if not str(path) or str(path) == ":memory:":
            raise ValueError("a persistent registry path is required")
        self.path = Path(path).resolve()
        with self.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS rules (contract_id TEXT PRIMARY KEY, "
                "canonical_key TEXT UNIQUE NOT NULL, body TEXT NOT NULL)"
            )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialize cap checks with durable, all-or-nothing registration."""
        connection = sqlite3.connect(self.path)
        try:
            with connection:
                connection.execute("PRAGMA foreign_keys=ON")
                connection.execute("BEGIN IMMEDIATE")
                yield connection
        finally:
            connection.close()

    def register(self, contract: StructuralRuleContract, *,
                 connection: sqlite3.Connection | None = None) -> None:
        """Catalog an unmanaged claim. A supplied transaction grants no privileges."""
        if connection is not None:
            raise ValueError("external registration transactions are forbidden")
        with self.transaction() as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='g3_limits'").fetchone():
                raise ValueError("use the lifecycle controller to register a managed rule")
            self._insert(conn, contract)

    @staticmethod
    def _insert(connection: sqlite3.Connection, contract: StructuralRuleContract) -> None:
        body = asdict(contract)
        for field in ("test_budget", "tolerance"):
            body[field] = str(body[field])
        try:
            connection.execute(
                "INSERT INTO rules(contract_id, canonical_key, body) VALUES (?, ?, ?)",
                (contract.contract_id, contract.canonical_key,
                 json.dumps(body, allow_nan=False)),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("duplicate contract ID or semantic alias of a registered null") from exc

    @staticmethod
    def _decode(body: str) -> StructuralRuleContract:
        fields = json.loads(body)
        for name in ("test_budget", "tolerance"):
            fields[name] = Fraction(fields[name])
        return StructuralRuleContract(**fields)

    @staticmethod
    def _contract(db: sqlite3.Connection, node_id: str) -> StructuralRuleContract:
        normalize_token(node_id)
        row = db.execute("SELECT body FROM rules WHERE contract_id=?", (node_id,)).fetchone()
        if row is None:
            raise ValueError("unknown contract ID")
        return GlobalRuleRegistry._decode(row[0])

    @property
    def contracts(self) -> tuple[StructuralRuleContract, ...]:
        with self.transaction() as conn:
            rows = conn.execute("SELECT body FROM rules ORDER BY rowid")
            return tuple(self._decode(body) for (body,) in rows)
