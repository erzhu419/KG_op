"""Deterministic RNG streams, single-thread guards, SHA-256 hashing, and runtime metadata.

Conforms to KG_op AGENTS.md single-threaded deterministic execution policy and
Bidirectional Meta-Pruner v1.2.1 reproducibility contracts.
"""

from __future__ import annotations

import dataclasses
from enum import Enum
import hashlib
from importlib import metadata as importlib_metadata
import json
import math
import os
import platform
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import scipy

THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

MANDATORY_SINGLE_THREAD_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)


def enforce_single_thread_env(strict: bool = False) -> Dict[str, Any]:
    """Ensure single-thread BLAS/OpenMP environment variables are set to '1'.

    Parameters
    ----------
    strict:
        If True, raises RuntimeError when any mandatory variable is already set
        in the process environment to a value other than '1'.

    Returns
    -------
    Dict[str, Any]
        Snapshot of thread environment variables and compliance status.
    """
    violations: Dict[str, str] = {}
    resolved: Dict[str, str] = {}

    for var in THREAD_ENV_VARS:
        current = os.environ.get(var)
        if current is None or current.strip() == "":
            os.environ[var] = "1"
            resolved[var] = "1"
        else:
            cleaned = current.strip()
            resolved[var] = cleaned
            if var in MANDATORY_SINGLE_THREAD_VARS and cleaned != "1":
                violations[var] = cleaned

    if strict and violations:
        raise RuntimeError(
            f"Single-thread execution policy violated (expected '1'): {violations}"
        )

    return {
        "threads_env": resolved,
        "violations": violations,
        "is_single_thread_compliant": len(violations) == 0,
    }


def make_rng(
    seed: Union[int, np.random.SeedSequence, np.random.Generator] = 0,
) -> np.random.Generator:
    """Create an isolated, deterministic PCG64 Generator without touching global state."""
    if isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, np.random.SeedSequence):
        return np.random.Generator(np.random.PCG64(seed))
    if isinstance(seed, (int, np.integer)):
        if int(seed) < 0:
            raise ValueError(f"RNG seed must be non-negative, got {seed}")
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int(seed))))
    raise TypeError(f"Unsupported seed type: {type(seed)!r}")


def spawn_rngs(
    seed: Union[int, np.random.SeedSequence], n: int
) -> List[np.random.Generator]:
    """Deterministically spawn n statistically independent RNG substreams."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    seq = (
        seed
        if isinstance(seed, np.random.SeedSequence)
        else np.random.SeedSequence(int(seed))
    )
    if int(seq.entropy) < 0:
        raise ValueError("SeedSequence entropy must be non-negative")
    return [np.random.Generator(np.random.PCG64(child)) for child in seq.spawn(n)]


def hash_array(arr: Union[np.ndarray, Sequence[Any]]) -> str:
    """Compute deterministic SHA-256 hex digest of a NumPy array (shape + dtype + data)."""
    a = np.asarray(arr)
    hasher = hashlib.sha256()
    header = f"shape={a.shape}|kind={a.dtype.kind}|itemsize={a.dtype.itemsize}|".encode(
        "utf-8"
    )
    hasher.update(header)

    if a.dtype.kind == "f":
        canon = np.ascontiguousarray(a, dtype="<f8").copy()
        # Canonicalize signed zeros (-0.0 -> +0.0) and NaN payload bits
        zero_mask = canon == 0.0
        if np.any(zero_mask):
            canon[zero_mask] = 0.0
        nan_mask = np.isnan(canon)
        if np.any(nan_mask):
            canon[nan_mask] = np.nan
        hasher.update(canon.tobytes())
    elif a.dtype.kind in ("i", "u"):
        target_dtype = "<i8" if a.dtype.kind == "i" else "<u8"
        canon = np.ascontiguousarray(a, dtype=target_dtype)
        hasher.update(canon.tobytes())
    elif a.dtype.kind == "b":
        canon = np.ascontiguousarray(a, dtype=np.uint8)
        hasher.update(canon.tobytes())
    elif a.dtype.kind in ("U", "S"):
        items = [str(x) for x in a.ravel(order="C").tolist()]
        hasher.update(json.dumps(items, ensure_ascii=True).encode("utf-8"))
    else:
        items = [_canonicalize_for_json(x) for x in a.ravel(order="C").tolist()]
        hasher.update(
            json.dumps(items, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
    return hasher.hexdigest()


def _canonicalize_for_json(obj: Any) -> Any:
    """Convert arbitrary nested Python / NumPy objects into canonical JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, Enum):
        return {"__enum__": f"{obj.__class__.__name__}.{obj.name}", "value": obj.value}
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if math.isnan(val):
            return {"__float_special__": "NaN"}
        if math.isinf(val):
            return {"__float_special__": "+Inf" if val > 0 else "-Inf"}
        return 0.0 if val == 0.0 else val
    if isinstance(obj, np.ndarray):
        return {
            "__ndarray_sha256__": hash_array(obj),
            "shape": list(obj.shape),
            "dtype": str(obj.dtype),
        }
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            str(f.name): _canonicalize_for_json(getattr(obj, f.name))
            for f in dataclasses.fields(obj)
        }
    if isinstance(obj, Mapping):
        return {
            str(k): _canonicalize_for_json(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_for_json(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        canon_items = [_canonicalize_for_json(v) for v in obj]
        return sorted(
            canon_items, key=lambda v: json.dumps(v, sort_keys=True, separators=(",", ":"))
        )
    return repr(obj)


def hash_dict(data: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 hex digest of a mapping/config dictionary."""
    if not isinstance(data, Mapping):
        raise TypeError(f"hash_dict expects a Mapping, got {type(data)!r}")
    canonical = _canonicalize_for_json(data)
    payload = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _safe_dist_version(dist_name: str) -> Optional[str]:
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None


def collect_runtime_metadata(
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Collect lightweight deterministic runtime & package version metadata."""
    env_snapshot = {var: os.environ.get(var, "unset") for var in THREAD_ENV_VARS}
    is_compliant = all(
        os.environ.get(var) == "1" for var in MANDATORY_SINGLE_THREAD_VARS
    )
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "highspy_version": _safe_dist_version("highspy"),
        "torch_version": _safe_dist_version("torch"),
        "threads_env": env_snapshot,
        "is_single_thread_compliant": is_compliant,
    }
    if extra is not None:
        info["extra"] = dict(extra)
    return info
