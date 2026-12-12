"""Offline check for compact completion records. This module has no dispatch path.

The caller supplies the reviewed run-manifest digest, which must include model,
inputs, environment and code digests. Check the complete history on each call.
Use a separate append-only attempt log for actual fees, failures and reuse.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import re

from . import contract as c

ORDER = ("search", "terminal", "verification", "truth")
SHA = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class Receipt:
    arm: str
    cell: c.Cell
    stage: str
    parent: str
    output: str
    status: str
    # Logical draws covered by the result, including any verified cache hits.
    search: int = 0
    verification: int = 0
    operating: int = 0
    law: int = 0
    certified: bool | None = None
    slots: int = 0
    guard: bool = False
    passed: tuple[bool, ...] = ()
    selected: int | None = None


def roster():
    """All new controls together, excluding completed references and Triple52."""
    return frozenset((arm, cell)
                     for cohort, arms in ((c.META, c.STRUCTURE), (c.FAC, c.FALLBACK))
                     for cell in c.cells(cohort) for arm in arms)


def _counts(row, last):
    if any(type(n) is not int or n < 0 for n in
           (row.search, row.verification, row.operating, row.law, row.slots)):
        raise ValueError("Invalid counts")
    if row.search != (136 if row.stage == "search" else 0):
        raise ValueError("Search fee or stage mismatch")
    if type(row.guard) is not bool or type(row.passed) is not tuple:
        raise ValueError("Invalid slot metadata")
    if row.stage == "terminal":
        if row.slots not in (1, 2, 3) or (row.slots == 1 and row.guard):
            raise ValueError("Invalid nomination count")
    elif row.slots or row.guard:
        raise ValueError("Nomination outside terminal stage")
    if row.stage == "verification":
        if type(row.certified) is not bool:
            raise ValueError("Missing decision")
        prefixes = (112, 240, 380)[:last.slots]
        if (row.verification not in prefixes or len(row.passed) != prefixes.index(row.verification) + 1
                or any(type(flag) is not bool for flag in row.passed)):
            raise ValueError("Incompatible verification prefix")
        winners = [i for i, ok in enumerate(row.passed) if ok]
        stop = max(2 if last.guard else 1, winners[0]+1 if winners else last.slots)
        if (len(row.passed) != stop or bool(winners) != row.certified
                or (winners and (type(row.selected) is not int or row.selected not in winners))
                or (not winners and row.selected is not None)):
            raise ValueError("Incompatible guard or selection")
    elif row.verification or row.certified is not None or row.selected is not None or row.passed:
        raise ValueError("Verification outside verification stage")
    if row.stage == "truth":
        grid = row.cell.family == "OPSD_EuroGrid"
        n = 8000 if grid else 2000
        expected_law = n if grid and last.certified else 0
        expected_operating = n if last.selected in (None, 0) else 2*n
        if row.law != expected_law or row.operating != expected_operating:
            raise ValueError("Wrong audit split or size")
    elif row.law or row.operating:
        raise ValueError("Premature truth evaluation")


def check_history(run_sha256, history):
    """Check an ordered prefix of complete stages. Never infer a missing success."""
    if not SHA.fullmatch(run_sha256) or not 1 <= len(history) <= len(ORDER):
        raise ValueError("Invalid run or stage count")
    keys = roster()
    parent = run_sha256
    last = {}
    totals = {}
    for stage, rows in zip(ORDER, history):
        current = {}
        for row in rows:
            key = row.arm, row.cell
            if key not in keys or key in current:
                raise ValueError("Unexpected or duplicate arm and stream")
            if (row.stage != stage or row.parent != parent or row.status != "complete"
                    or not SHA.fullmatch(row.output)):
                raise ValueError("Unsealed result or wrong parent stage")
            _counts(row, last.get(key))
            current[key] = row
        if current.keys() != keys:
            raise ValueError(f"Incomplete {stage}")
        encoded = sorted(json.dumps(asdict(r), sort_keys=True, separators=(",", ":")) for r in current.values())
        parent = hashlib.sha256("\n".join(encoded).encode()).hexdigest()
        totals[stage] = dict(records=len(current), seal=parent, **{
            k: sum(getattr(r, k) for r in current.values())
            for k in ("search", "verification", "operating", "law")})
        last = current
    return totals
