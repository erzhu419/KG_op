"""Publish independent blocks and validate them against the frozen experiment design."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
from typing import Iterator
import uuid

import numpy as np
import scipy

from .benchmarks import (
    BUDGETS, COMPARATORS, CONTAMINATION, EXPERIMENTS, M, MEAN_MODELS, MENU, N_EVAL,
    RATES, REGIMES, REVERSAL_AMPLITUDES, REVERSAL_BUDGETS, SPECTRAL_KERNELS,
    allocation_cells,
)
from .transfer import STATES

VERSION = 2
TRANSFER = ("GammaEB", "Protected", "GlobalProtected", "BlockOracle", "BasisGammaRidge",
            *(cls.__name__ for cls in COMPARATORS))
REVERSAL = (*TRANSFER, "FactorLaplace", "FactorQuadrature", "JointRaw", "BayesRaw",
            "BayesContrast", "FixedZeroBaseline")
ALLOCATION = ("GammaEB", "TargetOnlyOAK", "DecodedGamma", "DecodedLog")
SPECTRAL = (*SPECTRAL_KERNELS, "DCT8", "FPCA8")
PRODUCER_FIELDS = ("source_digest", "git_commit", "git_dirty", "solver_version",
                   "python_version", "numpy_version", "scipy_version")


def source_digest() -> str:
    """Hash all package sources and both V3 entry points relative to the study root."""
    package = Path(__file__).resolve().parent
    root = package.parents[1]
    scripts = (root / "scripts" / name for name in ("run_phase05_study.py", "summarize_phase05.py"))
    paths = {p.relative_to(root).as_posix(): p for p in (*package.rglob("*.py"), *scripts)}
    digest = hashlib.sha256()
    for name in sorted(paths):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(paths[name].read_bytes() + b"\0")
    return digest.hexdigest()


def producer_manifest(digest: str) -> dict | None:
    """Only the Git identity travels with a source-only deployment."""
    path = Path(__file__).resolve().with_name("PRODUCER_MANIFEST.json")
    if not path.exists():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    if not isinstance(manifest, dict) or manifest.get("source_digest") != digest:
        raise ValueError("stale PRODUCER_MANIFEST.json")
    if (not isinstance(manifest.get("git_commit"), str)
            or not re.fullmatch(r"[0-9a-f]{4,64}", manifest["git_commit"])
            or type(manifest.get("git_dirty")) is not bool):
        raise ValueError("invalid PRODUCER_MANIFEST.json Git identity")
    return manifest


def producer_fingerprint(provenance: dict) -> str:
    return _digest({field: provenance[field] for field in PRODUCER_FIELDS})


def code_provenance() -> dict:
    """Record the producer environment, including for source-only cluster jobs."""
    def git(*args: str) -> bytes:
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL, timeout=10).strip()

    digest = source_digest()
    manifest = producer_manifest(digest)
    if manifest is not None:
        commit, dirty = manifest["git_commit"], manifest["git_dirty"]
    else:
        try:
            commit = git("rev-parse", "HEAD").decode("ascii")
            dirty = bool(git("status", "--porcelain", "--", "src", "scripts"))
        except (OSError, subprocess.SubprocessError):
            commit, dirty = "unknown", None
    return dict(git_commit=commit, git_dirty=dirty, source_digest=digest,
                solver_version="newton2d_v1_skew_v1", python_version=platform.python_version(),
                numpy_version=np.__version__, scipy_version=scipy.__version__)


def is_clean_producer(provenance: dict) -> bool:
    """Confirm an identified, clean executable checkout or validated manifest."""
    commit = provenance.get("git_commit")
    return (isinstance(commit, str) and bool(re.fullmatch(r"[0-9a-f]{4,64}", commit))
            and provenance.get("git_dirty") is False)


def filename(experiment: str, block: int, smoke: bool) -> str:
    return f"phase0_{experiment}_{'smoke' if smoke else 'full'}_{block:06d}.json"


def encode(value: object) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _digest(value: object) -> str:
    return hashlib.sha256(encode(value).encode()).hexdigest()


def _cells(experiment: str, smoke: bool) -> list[dict]:
    if experiment == "sign_reversal":
        return [dict(b=b, N=N, r=r, world=world)
                for b in (REVERSAL_AMPLITUDES[-1:] if smoke else REVERSAL_AMPLITUDES)
                for N, r in (REVERSAL_BUDGETS[:1] if smoke else REVERSAL_BUDGETS)
                for world in ("plus", "minus")]
    if experiment == "partial_transfer":
        cells = [dict(regime=regime, N=N, r=r) for regime in REGIMES for N, r in BUDGETS]
    elif experiment == "allocation_sqrt2b":
        cells = list(allocation_cells())
    elif experiment == "spectral_and_contamination":
        cells = [dict(part="spectral", frequency=label, N=28, r=4) for label in ("low", "high")]
        cells.extend(dict(part="contamination", kind=kind, rho=rho, N=16, r=2)
                     for kind in CONTAMINATION for rho in RATES)
    else:
        raise ValueError("unknown experiment")
    return cells[:1] if smoke else cells


COUNT = {exp: len(_cells(exp, False)) for exp in EXPERIMENTS}


def _row_schema(cell: dict) -> dict:
    """Exact keys, vector lengths and leaf types, independent of the submitted rows."""
    if cell.get("part") == "spectral":
        losses = dict.fromkeys(SPECTRAL, "loss")
        return dict(cell="cell", mse=losses, mse_clipped=losses)
    if "polarity" in cell:
        theory = dict.fromkeys(("t", "rho", "J", "error_lower", "error_upper",
                                "weak_information"), "number")
        if cell["polarity"] == "random_sign":
            theory["r_star_weak_random_sign"] = "number"
        theory.update(recovered="bit", statistic_recovered="bit", screened="bit")
        losses = dict.fromkeys(ALLOCATION, "float_loss")
        return dict(cell="cell", archive_hash="digest", mse=losses, mse_clipped=losses,
                    theorem1=theory)

    methods = REVERSAL if "world" in cell else TRANSFER
    losses = dict.fromkeys(methods, "loss")
    protected = {
        name: dict(kl="number", expert_kl=["number"] * n, bounds=["number"] * n,
                   gap="number", eta="number", max_mgf="number", max_curvature="number")
        for name, n in (("Protected", 9), ("GlobalProtected", 2))
    }
    schema = dict(cell="cell", archive_hash="digest", mse=losses, mse_clipped=losses,
                  q=[["number"] * 3] * 2, oracle_mask=["state"] * 2, protected=protected)
    if "world" in cell:
        schema["quadrature"] = dict(log_Z="loss", mean="loss")
        schema["theorem2"] = {k: dict(lower="number", error="number", mistake="bit")
                              for k in ("contrast", "raw")}
    else:
        count = 3 if cell.get("regime") in REGIMES[2:] else 2
        schema["screen_recall"] = dict(main="fraction", pair="fraction")
        schema["screen_ranks"] = dict(main=["rank"] * 3, pair=["rank"] * count)
        if cell.get("part") == "contamination":
            schema["regret"] = {method: dict.fromkeys(MEAN_MODELS, "loss") for method in methods}
    return schema


@lru_cache(maxsize=8)
def _schema(experiment: str, smoke: bool) -> dict:
    return {encode(cell): _row_schema(cell) for cell in _cells(experiment, smoke)}


@lru_cache(maxsize=8)
def config_fingerprint(experiment: str, smoke: bool) -> str:
    return _digest(dict(version=VERSION, experiment=experiment, smoke=smoke, n_eval=N_EVAL,
                        sources=M, menu=MENU, cells=_schema(experiment, smoke)))


def _check(value, schema, key: str) -> None:
    if isinstance(schema, dict):
        if not isinstance(value, dict) or value.keys() != schema.keys():
            raise ValueError(f"incomplete or unexpected keys in {key}")
        for k, sub in schema.items():
            _check(value[k], sub, f"{key}.{k}")
        return
    if isinstance(schema, list):
        if not isinstance(value, list) or len(value) != len(schema):
            raise ValueError(f"invalid length in {key}")
        for v, sub in zip(value, schema):
            _check(v, sub, key)
        return
    if schema == "cell":  # Already matched by canonical JSON, including numeric types.
        return
    if schema == "digest":
        valid = isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
    elif schema == "state":
        valid = value in STATES
    elif schema == "bit":
        valid = type(value) is int and value in (0, 1)
    elif schema == "bool":
        valid = type(value) is bool
    elif schema == "rank":
        valid = type(value) is int and 1 <= value <= (100 if key.endswith(".main") else 4950)
    elif schema == "float_loss":
        valid = isinstance(value, float) and math.isfinite(value) and value >= 0
    else:
        valid = (isinstance(value, (float, int)) and not isinstance(value, bool)
                 and math.isfinite(value)
                 and (schema != "loss" or value >= 0)
                 and (schema != "fraction" or 0 <= value <= 1))
    if not valid:
        raise ValueError(f"invalid {schema} in {key}")


def atomic_write(path: Path, data: str) -> None:
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    stream = tmp.open("x", encoding="utf-8")
    try:
        with stream:
            stream.write(data + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@contextmanager
def claim(path: Path) -> Iterator[None]:
    """An atomic directory create gives one worker ownership through validation."""
    lock = path.with_name(f".{path.name}.lock")
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError(f"shard already claimed, retry after the worker finishes: {path}") from None
    try:
        yield
    finally:
        lock.rmdir()


def pack(experiment: str, block: int, smoke: bool, rows: list[dict]) -> dict:
    shard = dict(version=VERSION, experiment=experiment, block=block, smoke=smoke,
                 n_eval=N_EVAL, config_fingerprint=config_fingerprint(experiment, smoke), rows=rows)
    shard["sha256"] = _digest(shard)
    return shard


def validate(shard: dict) -> None:
    """Apply the same checks before publication, on resume and in memory."""
    if not isinstance(shard, dict) or set(shard) != {
        "version", "experiment", "block", "smoke", "n_eval", "config_fingerprint", "rows", "sha256"
    }:
        raise ValueError("invalid block keys or stale schema")
    if shard["sha256"] != _digest({k: v for k, v in shard.items() if k != "sha256"}):
        raise ValueError("invalid block checksum")
    exp, block, smoke = shard["experiment"], shard["block"], shard["smoke"]
    if (exp not in EXPERIMENTS or type(block) is not int or block < 0 or type(smoke) is not bool
            or type(shard["version"]) is not int or shard["version"] != VERSION
            or type(shard["n_eval"]) is not int or shard["n_eval"] != N_EVAL):
        raise ValueError("incompatible block metadata")
    if shard["config_fingerprint"] != config_fingerprint(exp, smoke):
        raise ValueError("stale config_fingerprint")
    expected = _schema(exp, smoke)
    rows = shard["rows"]
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("incomplete block cell count")
    remaining = set(expected)
    archives = {}
    for row in rows:
        cell = encode(row.get("cell")) if isinstance(row, dict) else None
        if cell not in remaining:
            raise ValueError(f"unexpected or duplicate cell {cell}")
        remaining.remove(cell)
        _check(row, expected[cell], cell)
        if exp == "allocation_sqrt2b":
            for method in ALLOCATION:
                if row["mse_clipped"][method] > row["mse"][method] + 1e-12:
                    raise ValueError(f"mse_clipped exceeds mse for {method} in {cell}")
        if exp in ("sign_reversal", "partial_transfer"):
            group = row["cell"]["b" if exp == "sign_reversal" else "regime"]
            if archives.setdefault(group, row["archive_hash"]) != row["archive_hash"]:
                raise ValueError(f"mismatched shared source archive in {cell}")


def _unique_keys(items: list[tuple]) -> dict:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON keys")
    return obj


def load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
        validate(data)
        if filename(data["experiment"], data["block"], data["smoke"]) != path.name:
            raise ValueError("filename does not match block metadata")
    except (ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return data


def completed(path: Path) -> bool:
    try:
        load(path)
        return True
    except (ValueError, FileNotFoundError):
        return False


def load_shards(directory: Path) -> Iterator[dict]:
    """Read a finished run, excluding the report itself and rejecting overlapping ranges."""
    if any(directory.rglob(".phase0_*.json.lock")):
        raise RuntimeError("active shard claim, summarize only after all workers finish")
    seen = set()
    smoke = None
    for path in sorted(directory.rglob("phase0_*.json")):
        if path.name == "phase0_summary.json":
            continue
        shard = load(path)
        if smoke is not None and smoke != shard["smoke"]:
            raise ValueError("mixed smoke and full shards")
        smoke = shard["smoke"]
        key = shard["experiment"], shard["block"]
        if key in seen:
            raise ValueError(f"duplicate experiment and block {key}")
        seen.add(key)
        yield shard
