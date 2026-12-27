"""Predeclared replay cells, frozen feature intervention and clock environment."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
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
HEDGING_TIMED_EXTRA = ("batched", "hist_enum")
ARCHIVE_CALLS = 24 * 256
MENU_SIZE = 2048


@dataclass(frozen=True)
class DecisionSpec:
    name: str
    calls: int  # Exact fixed cost, or pilot cost before timed refinement.
    clock_budget: int | None = None
    horizon: int = 0  # Zero denotes no advance credit.
    law: str = "base"
    reuse: str | None = None


def decision_schedule(track, synthetic, depths):
    """Independently price all deployments, including non-gate horizon fits."""
    ems = track == "ems"
    horizons = (0, 64) if ems and synthetic else (0, 1, 4, 16, 64, 256)
    timed = (0, 64) if ems else (0, 4, 64)
    extras = ("batched",) if ems else HEDGING_TIMED_EXTRA
    for b in (128, 256):
        primary = f"{b}/primary" if ems else f"primary/{b}"
        yield DecisionSpec(primary, b)
        yield DecisionSpec(primary+"/clock" if ems else "timed_"+primary, b, b)
        for h in horizons:
            tag = "delayed" if not h else (f"H{h}" if ems else f"advance_H{h}")
            fixed = f"{b}/{tag}" if ems else f"{tag}/{b}"
            clock = f"{b}/clock/{tag}" if ems else "timed_"+fixed
            cost = b + (ARCHIVE_CALLS // h if h else 0)
            methods = DIRECT + (("persistent",) if h == (64 if ems else 4) else ())
            if not ems or not h:  # EMS reuses the delayed nominal across horizons.
                yield DecisionSpec(fixed+"/nominal", 0)
            for method in methods:
                yield DecisionSpec(fixed+"/"+method, cost)
            if h in timed:
                yield DecisionSpec(clock+"/nominal", 0, b, h)
                for method in (*methods, *extras):
                    pilot = {"batched": 32, "hist_enum": MENU_SIZE * 21}.get(method, cost)
                    yield DecisionSpec(clock+"/"+method, pilot, b, h)
        stratum = "high_load" if ems else "high_vol"
        yield DecisionSpec(f"G3/{b}/{stratum}", 0, reuse=primary)
        yield DecisionSpec(f"G3/{b}/permuted", b)
        for law in (("fleet", "offload") if ems else ("double_cost", "maint_25")):
            yield DecisionSpec(f"G3/{b}/{law}", b, law=law)
    for method in ("random", "mean", "signed", "multitask", "cold_var_only",
                   "one_shot", "duel96", *secondary_names(depths)):
        yield DecisionSpec(method, 256)
    if ems:
        yield DecisionSpec("all_patients", 256)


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
    expected_decisions: tuple[DecisionSpec, ...]
    truth_rows: int
    expected_archive_calls: int = ARCHIVE_CALLS

    def decisions_for(self, origin):
        if origin not in self.expected_origins:
            raise ValueError("unknown protocol origin")
        return {d.name: d for d in self.expected_decisions
                if not d.reuse or origin in self.high_origins}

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


def reused_decision(decisions, primary):
    """A stratum observes the primary purchase without rerunning or billing it."""
    return dict(policy_idx=decisions[primary]["policy_idx"], reused_from=primary,
                calls_charged=0, unused_calls=0, fallback=None, wall_seconds=0.,
                log=dict(stages=[]))


def _count(value):
    return type(value) is int and value >= 0


def _policy(value):
    return _count(value) and value < MENU_SIZE


def _finite(value):
    return type(value) in (float, int) and isfinite(value)


def check_values(actual, expected, label):
    if (len(actual) != len(expected) or any(not _finite(x) or not _finite(y)
            or abs(x-y) > 1e-9 for x, y in zip(actual, expected))):
        raise ValueError(f"recorded values disagree with execution for {label}")


def panel_gains(panel, left, right):
    """Reconstruct both contrasts from the recorded identities and independent panels."""
    if left == right:
        return 0., 0.
    a, b = panel[str(left)], panel[str(right)]
    return b["within"] - a["crossed"], b["within"] - a["within"]


def _check_stages(spec, d, expired):
    name = spec.name
    stages = d["log"]["stages"]
    total = pilot = 0
    roles = set()
    if not isinstance(stages, list):
        raise ValueError(f"invalid stages for {name}")
    for i, stage in enumerate(stages):
        role, calls = stage["role"], stage["calls"]
        failed = stage["status"] == "failed"
        if (not _count(calls) or not isinstance(role, str) or not role or role in roles
                or stage["status"] not in ("completed", "failed")
                or (failed and (not expired or i != len(stages)-1))):
            raise ValueError(f"invalid stage for {name}")
        roles.add(role)
        if failed and "indices" not in stage and not calls and "rows" not in stage:
            continue  # Expired before dispatch.
        ids, rows = stage["indices"], stage["rows"]
        if (not isinstance(ids, list) or not ids or not all(map(_policy, ids))
                or not _count(rows) or not rows or not _count(stage["requested_calls"])
                or stage["requested_calls"] != len(ids)*rows
                or calls > len(ids)*rows or (not failed and calls != len(ids)*rows)):
            raise ValueError(f"policy-scenario count mismatch for {name}")
        if name.endswith("/hist_enum") and (
                role != "hist_enum" or rows != 21 or ids != list(range(MENU_SIZE))):
            raise ValueError("incomplete historical menu")
        if name.endswith("/batched"):
            if role != f"timed-{i}" or rows != 4 or len(ids) != 8:
                raise ValueError("invalid batched purchase")
        elif role.startswith("refine-"):
            if (spec.clock_budget is None or pilot != spec.calls or not pilot
                    or name.endswith("/hist_enum") or not 2 <= rows <= 128
                    or ids != [0, d["challenger_idx"]] or not ids[1]):
                raise ValueError(f"invalid refinement for {name}")
        else:
            if pilot + stage["requested_calls"] > spec.calls:
                raise ValueError(f"pilot exceeds the budget for {name}")
            if name.endswith("/opt_design"):
                n = min(128, spec.calls//16)
                depth = spec.calls//(4*n)
                plan = (("design:0", n, depth), ("design:1", n, depth),
                        ("duel", 2, (spec.calls-2*n*depth)//2))
                if i >= len(plan) or (role, len(ids), rows) != plan[i]:
                    raise ValueError(f"invalid elimination stage for {name}")
            pilot += calls
        total += calls
    if not _count(d["calls_charged"]) or total != d["calls_charged"]:
        raise ValueError(f"stage count mismatch for {name}")
    if spec.clock_budget is None:
        if (total != spec.calls or not _count(d["unused_calls"]) or d["unused_calls"]
                or "allowance_seconds" in d or (not spec.calls and stages)):
            raise ValueError(f"incomplete fixed-budget purchase for {name}")
    elif name.endswith("/batched"):
        if not expired and not total:
            raise ValueError("missing batched purchase")
    elif (not expired and pilot != spec.calls) or (not spec.calls and stages):
        raise ValueError(f"invalid timed purchase for {name}")
    return total


def _check_decision(record, row, spec):
    name = spec.name
    decisions = row["decisions"]
    d = decisions[name]
    wall = d["wall_seconds"]
    if not _policy(d["policy_idx"]) or not _finite(wall) or wall < 0:
        raise ValueError(f"invalid policy or elapsed time for {name}")
    expired = bool(d["fallback"] and d["fallback"].startswith("TimeoutError"))
    if d["fallback"] is not None and (not expired or spec.clock_budget is None):
        raise ValueError(f"invalid fallback for {name}")
    if (expired or name.endswith("/nominal")) and d["policy_idx"] != 0:
        raise ValueError(f"invalid incumbent for {name}")
    if spec.reuse and d != reused_decision(decisions, spec.reuse):
        raise ValueError(f"stratum did not reuse {spec.reuse}")
    calls = _check_stages(spec, d, expired)
    if spec.clock_budget is not None:
        cap = record["clock_caps"][str(spec.clock_budget)]
        credit = record["archive_cpu_seconds"]/spec.horizon if spec.horizon else 0.
        check_values((d["allowance_seconds"], d["total_seconds"]),
                     (cap+credit, wall+row["setup_seconds"]), name)
        if (expired and d["total_seconds"] + 2e-9 < d["allowance_seconds"]
                or not expired and d["total_seconds"] > d["allowance_seconds"] + 1e-9):
            raise ValueError(f"clock result disagrees with allowance for {name}")
        if name.startswith("timed_primary/") or name.endswith("/primary/clock"):
            key = str(spec.clock_budget) if name.startswith("timed_primary/") else name
            if (not _count(d["unused_calls"]) or calls+d["unused_calls"] != spec.calls
                    or row["timeouts"].get(key) is not expired):
                raise ValueError(f"primary timeout or budget mismatch for {name}")
        elif d["unused_calls"] is not None:
            raise ValueError(f"invalid clock-only call cap for {name}")
    return calls


def _verify_origin(record, row, specs, manifest):
    decisions = row["decisions"]
    if set(decisions) != set(specs):
        raise ValueError(f"incomplete decision roster: {sorted(set(specs) ^ set(decisions))}")
    if not _finite(row["setup_seconds"]) or row["setup_seconds"] < 0:
        raise ValueError("invalid setup time")
    online = sum(_check_decision(record, row, spec) for spec in specs.values())
    if not _count(row["online_calls"]) or not online or row["online_calls"] != online:
        raise ValueError("online call count mismatch")
    actions = {k: d["policy_idx"] for k, d in decisions.items()}
    policies, ordinary = {}, {}
    for name, spec in specs.items():
        policies.setdefault(spec.law, set()).add(str(actions[name]))
        if name.startswith("G3/"):
            policies[spec.law].add("0")
            ordinary.setdefault(spec.law, {"0"}).add(str(actions[name]))
    ems = manifest.track == "ems"
    for key in ("256/primary" if ems else "primary/256", "random"):
        nominee = decisions[key]["challenger_idx"]
        if not _policy(nominee):
            raise ValueError(f"missing challenger for {key}")
        actions[key+"/nominee"] = nominee
        policies["base"].add(str(nominee))
    panels = row["panel_risks"]
    if set(panels) != set(policies):
        raise ValueError("unexpected truth laws")
    for law, ids in policies.items():
        if set(panels[law]) != ids:
            raise ValueError(f"incomplete distinct truth policies for {law}")
        for idx, risk in panels[law].items():
            fields = ["within", "crossed", "disagreement"]
            if not ems:
                fields.append("mean_pnl_bp")
            elif idx in ordinary[law]:
                fields.append("ordinary_delay")
            if (not all(_finite(risk[k]) for k in fields) or risk["disagreement"] < 0
                    or risk["crossed"] < risk["within"]):
                raise ValueError("invalid truth panel")
    truth = 2 * manifest.truth_rows * sum(map(len, policies.values()))
    if not _count(row["truth_calls"]) or not truth or row["truth_calls"] != truth:
        raise ValueError("truth call count mismatch")
    if ems and (not _count(row["ordinary_calls"]) or
                row["ordinary_calls"] != manifest.truth_rows * sum(map(len, ordinary.values()))):
        raise ValueError("ordinary call count mismatch")
    return actions


def verify_purchases(record, manifest, *, clock_caps=None):
    """Check the same full execution evidence for smoke and both development looks."""
    try:
        cost = manifest.expected_archive_calls
        depths = record["depth_archives"]
        if (not _count(record["archive_calls"]) or record["archive_calls"] != cost or cost <= 0
                or set(depths) != {f"depth_{d}" for d in manifest.depths}
                or any(not _count(v["calls"]) or v["calls"] != cost for v in depths.values())
                or not _count(record["research_archive_calls"])
                or record["research_archive_calls"] != cost * len(depths)):
            raise ValueError("incomplete archive purchases")
        caps = record["clock_caps"]
        if (set(caps) != {"128", "256"} or any(not _finite(c) or c <= 0 for c in caps.values())
                or (clock_caps is not None and caps != clock_caps)
                or not _finite(record["archive_cpu_seconds"]) or record["archive_cpu_seconds"] < 0):
            raise ValueError("invalid replay clock")
        if (set(record["origins"]) != set(manifest.expected_origins)
                or not _count(record["truth_rows"]) or record["truth_rows"] != manifest.truth_rows):
            raise ValueError("incomplete origin or truth schedule")
        return {o: _verify_origin(record, row, manifest.decisions_for(o), manifest)
                for o, row in record["origins"].items()}
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"invalid execution evidence: {exc}") from exc


def verify_smoke_calls(record, manifest):
    verify_purchases(record, manifest)
