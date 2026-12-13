"""Atomic, checksummed independent simulation blocks."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .benchmarks import (
    ALLOCATIONS, BUDGETS, CONTAMINATION, EXPERIMENTS, N_EVAL, RATES,
    REGIMES, REVERSAL_BUDGETS,
)

VERSION = 1
COUNT = dict(zip(EXPERIMENTS, (4 * len(REVERSAL_BUDGETS), len(BUDGETS) * len(REGIMES),
                               4 * sum(map(len, ALLOCATIONS.values())), 2 + len(CONTAMINATION) * len(RATES))))


def filename(experiment: str, block: int, smoke: bool) -> str:
    return f"phase0_{experiment}_{'smoke' if smoke else 'full'}_{block:06d}.json"


def encode(value: object) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)


def atomic_write(path: Path, data: str) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(data + "\n", encoding="utf-8")
    tmp.replace(path)


def pack(experiment: str, block: int, smoke: bool, rows: list[dict]) -> dict:
    shard = dict(version=VERSION, experiment=experiment, block=block, smoke=smoke,
                 n_eval=N_EVAL, rows=rows)
    shard["sha256"] = hashlib.sha256(encode(shard).encode()).hexdigest()
    return shard


def load(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("invalid block object")
    checksum = data.pop("sha256", "")
    if hashlib.sha256(encode(data).encode()).hexdigest() != checksum:
        raise ValueError("invalid block checksum")
    exp, block, smoke = data["experiment"], data["block"], data["smoke"]
    expected = (2 if exp == EXPERIMENTS[0] else 1) if smoke else COUNT[exp]
    rows = data["rows"]
    if (data["version"] != VERSION or data["n_eval"] != N_EVAL
            or filename(exp, block, smoke) != path.name or len(rows) != expected
            or len({encode(row["cell"]) for row in rows}) != expected
            or any(not row["mse"] for row in rows)):
        raise ValueError("incomplete or incompatible block")
    return data


def completed(path: Path) -> bool:
    try:
        load(path)
        return True
    except (ValueError, KeyError, TypeError, FileNotFoundError):
        return False
