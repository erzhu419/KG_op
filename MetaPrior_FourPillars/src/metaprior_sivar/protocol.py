"""Predeclared replay cells, frozen feature intervention and clock environment."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess

from .streams import Stream

DIRECT = ("saa", "proxy", "neighbor", "gp", "cold", "opt_design", "zero_screen",
          "mean_scale-25", "mean_scale-50", "es-25", "es-50")
SECONDARY = ("mean_score", "unnormalized", "log_variance", "joint_mean_var",
             "frozen_sign", "no_protection")
DEPTHS = (2, 4, 16, 32)


def secondary_names(depths):
    if len(set(depths)) != len(depths) or set(depths) - set(DEPTHS):
        raise ValueError("expected distinct secondary depths from 2, 4, 16, 32")
    return SECONDARY + tuple(f"depth_{d}" for d in sorted(depths))


def _digest(value):
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return sha256(payload).hexdigest()


def freeze_permutation(track, feature_names):
    """Store both the dictionary order and its image. No replay-dependent key."""
    ids = list(feature_names)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("expected a nonempty dictionary with distinct feature IDs")
    seed = Stream("p4v2", track, "portfolio", 0, "permutation")
    record = dict(feature_ids=ids, order=seed.generator().permutation(len(ids)).tolist(),
                  seed=asdict(seed))
    return dict(record, sha256=_digest(record))


def permuted_support(record, track, feature_names, support):
    if (not isinstance(record, dict) or record.get("feature_ids") != list(feature_names)
            or record.get("seed") != asdict(Stream("p4v2", track, "portfolio", 0, "permutation"))
            or sorted(record.get("order", [])) != list(range(len(feature_names)))
            or record.get("sha256") != _digest({k: v for k, v in record.items() if k != "sha256"})):
        raise ValueError("G0 support permutation or feature dictionary changed")
    return tuple(record["order"][i] for i in support)


@dataclass(frozen=True)
class ProtocolManifest:
    """Built from the custodian calendar and pre-outcome stress indicator."""
    track: str
    synthetic: bool
    expected_origins: tuple[str, ...]
    high_origins: tuple[str, ...]
    expected_g1_contrasts: frozenset[str]
    expected_g2_contrasts: frozenset[str]
    expected_g3_contrasts: frozenset[str]
    expected_timeout_keys: frozenset[str]
    horizons: frozenset[str]
    secondary: tuple[str, ...]

    @property
    def depths(self):
        return tuple(d for d in DEPTHS if any(label.split("/")[-1] == f"depth_{d}"
                                               for label in self.secondary))

    @property
    def sha256(self):
        return _digest({k: sorted(v) if isinstance(v, frozenset) else v
                        for k, v in asdict(self).items()})


def pin_worker(index=0):
    """Respect the scheduler's allowed cores, one per local worker."""
    if hasattr(os, "sched_setaffinity"):
        cores = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cores[index % len(cores)]})


def hardware_metadata():
    cpu = platform.processor() or platform.machine()
    path = Path("/proc/cpuinfo")
    if path.is_file():
        cpu = next((line.partition(":")[2].strip() for line in path.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    gcc = shutil.which("gcc")
    version = subprocess.check_output([gcc, "--version"], text=True).splitlines()[0] if gcc else None
    return dict(node=platform.node(), cpu=cpu, machine=platform.machine(), compiler=version,
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                threads={k: os.environ.get(k) for k in
                         ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})


def verify_smoke_calls(record, manifest):
    """Reconcile completed stages, including partial work before a timeout."""
    depths = record["depth_archives"]
    if (record["archive_calls"] != 6144
            or set(depths) != {f"depth_{d}" for d in manifest.depths}
            or any(item["calls"] != 6144 for item in depths.values())
            or record["research_archive_calls"] != 6144 * len(depths)):
        raise ValueError("incomplete smoke archive")
    for row in record["origins"].values():
        total = 0
        for name, decision in row["decisions"].items():
            stages = decision["log"]["stages"]
            calls = sum(stage["calls"] for stage in stages)
            if calls != decision["calls_charged"]:
                raise ValueError(f"stage count mismatch for {name}")
            for stage in stages:
                if stage["status"] == "completed" and stage["calls"] != (
                        len(stage["indices"])*stage["rows"]):
                    raise ValueError(f"policy-scenario count mismatch for {name}")
            if ("allowance_seconds" not in decision and not name.endswith("/nominal")
                    and (decision["fallback"] or decision["unused_calls"])):
                raise ValueError(f"incomplete fixed-budget smoke decision for {name}")
            total += calls
        if total != row["online_calls"]:
            raise ValueError("online call count mismatch")
        if manifest.track == "ems":
            # Each stress buys one uniform panel and two size-biased truth panels.
            truth = 32 * len(row["panel_risks"]) + 2 * row["ordinary_calls"]
        else:
            truth = 32 * sum(map(len, row["panel_risks"].values()))
        if truth != row["truth_calls"]:
            raise ValueError("smoke truth call count mismatch")
