"""Study 2 physical CRN prefixes, paid policy replay and blind fixed-catalog analysis."""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import struct
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cached_property, lru_cache
from hashlib import sha256
from itertools import chain, product
from pathlib import Path
from statistics import mean, variance
from time import perf_counter, process_time

import numpy as np

from ..discovery import des_evidence as evidence
from ..simulation import perishable_inventory_des as des
from ..simulation.des_bounds import PairedBounds, paired_contrast_and_materiality_bounds
from ..simulation.des_rule_libraries import S_dev, S_original, project_library
from ..simulation.inventory_contexts import (
    LAW_VERSION, InventoryContext, confirmation_contexts, development_contexts, fast_control,
    intervention,
)
from . import study2_inference as inference

CODES = {"B": "raise_safety_buffer", "E": "disruption_expediting", "P": "priority_allocation"}
LIBRARIES = ("original", "dev")
HORIZONS = (365, 3650, 36500)
PRICE_SCALES = (0.1, 1.0, 10.0)
PRIMARY = "B-dev-b4-H3650"
VA = "SharedRule-Inspect-VA"
BEST_VA = "BestDevRule-Inspect-VA"
POOLED = "PooledPlusLocalOverride-DES"
CONTEXTUAL = "ContextualRS-DES"


@dataclass(frozen=True)
class Scenario:
    intervention: str = "B"
    library_set: str = "dev"
    batch_size: int = 4
    H_deploy: int = 3650
    price_scale: float = 1.0

    @property
    def key(self):
        key = f"{self.intervention}-{self.library_set}-b{self.batch_size}-H{self.H_deploy}"
        return key if self.price_scale == 1 else f"{key}-price{self.price_scale}"


@dataclass(frozen=True)
class Prefix:
    context: InventoryContext
    stream: str
    root_id: int | None
    intervention: str
    fit_count: int
    bounds: PairedBounds
    original: PairedBounds
    data: dict
    header: dict

    @property
    def b0(self):
        return self.context.network.expected_shortage_b0

    @cached_property
    def pairs(self):
        return tuple(zip(self.data["c_keep"], self.data["c_change"], strict=True))

    @cached_property
    def fit(self):
        return self.pairs[:self.fit_count]

    @cached_property
    def inspect(self):
        return self.pairs[self.fit_count:]

    @cached_property
    def D(self):
        return tuple(k - c for k, c in self.pairs)


FREEZE_FILE = "study2_dev_freeze_manifest.json"
DECISION_FILE = "decision_manifest.json"
NAMESPACES = {f"P5-S2-{split}-{stream}-v1": (split, stream)
              for split, stream in product(("dev", "confirm"), ("opt", "eval"))}
FIT_COUNT = 32
COST_FIELDS = ("c_keep", "c_change", "raw_keep", "raw_change")
PACKAGE = Path(__file__).resolve().parents[1]


def _encode_value(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"Unserializable Study 2 field {type(value)}")


def encode(obj):
    return json.dumps(obj, default=_encode_value, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode()


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def file_digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        tmp = Path(work) / path.name
        tmp.write_bytes(data)
        os.replace(tmp, path)


def save_json(path, obj):
    atomic_write(path, encode(obj) + b"\n")


@lru_cache(maxsize=1)
def commit_sha():
    root = PACKAGE.parents[1]
    try:
        value = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                        stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        for folder in (root, root.parent, Path.cwd()):
            marker = folder / "DEPLOYED_COMMIT.txt"
            if marker.is_file():
                value = marker.read_text().strip()
                break
        else:
            raise ValueError("Missing git revision and DEPLOYED_COMMIT.txt") from None
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("Expected a full deployment commit SHA")
    return value


@lru_cache(maxsize=1)
def source_digest():
    files = ("experiments/study2_runner.py", "experiments/study2_cluster.py",
             "experiments/study2_inference.py", "discovery/des_evidence.py",
             "simulation/perishable_inventory_des.py", "simulation/des_bounds.py",
             "simulation/inventory_contexts.py", "simulation/des_rule_libraries.py",
             "contracts/rule_contract.py", "discovery/_bounds.py")
    return digest({name: file_digest(PACKAGE / name) for name in files})


def _seal(obj, field):
    return {**obj, field: digest(obj)}


def _read_sealed(path, field):
    obj = json.loads(Path(path).read_bytes())
    if not isinstance(obj, dict):
        raise ValueError(f"Invalid {field} in {path}")
    checksum = obj.pop(field, None)
    if checksum != digest(obj):
        raise ValueError(f"Invalid {field} in {path}")
    obj[field] = checksum
    return obj


def _seed_words(*fields):
    h = sha256()
    for field in fields:
        data = str(field).encode("utf-8")
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return struct.unpack(">4I", h.digest()[:16])


def private_rng(namespace, root_id, method_name):
    """Solver-private randomness never enters a physical CRN address."""
    if not method_name or type(root_id) is not int or root_id < 0:
        raise ValueError("Expected a method name and optimization root")
    return np.random.default_rng(_seed_words("P5-S2-private-v1", namespace, root_id, method_name))


@lru_cache(maxsize=2)
def _catalog(split):
    contexts = (*development_contexts(), fast_control()) if split == "dev" else confirmation_contexts()
    return {c.instance_id: c for c in contexts}


def eligible(context, code):
    return code != "P" or len(set(context.network.penalties)) > 1


class Study2SeedChannel:
    """A physical stream authorized once, before enumerating or executing its work."""

    def __init__(self, namespace, *, unlock_confirm_opt=False, unlock_confirm_eval=False,
                 freeze_manifest=None, decision_manifest=None):
        if namespace not in NAMESPACES:
            raise ValueError("Unknown Study 2 namespace")
        self.namespace = namespace
        self.split, self.stream = NAMESPACES[namespace]
        self.freeze = self.decision = None
        if self.split == "confirm":
            if self.stream == "opt":
                if unlock_confirm_opt is not True or freeze_manifest is None:
                    raise ValueError("Require --unlock-confirm-opt and a development freeze manifest")
                self.freeze = verify_freeze(freeze_manifest, production=True)
            else:
                if unlock_confirm_eval is not True or decision_manifest is None:
                    raise ValueError("Require --unlock-confirm-eval and a decision manifest")
                freeze_manifest = freeze_manifest or Path(decision_manifest).with_name(FREEZE_FILE)
                self.freeze = verify_freeze(freeze_manifest, production=True)
                self.decision_directory = Path(decision_manifest).parent
                self.decision = _verified_rows(Path(decision_manifest), self.freeze)

    def context(self, root_id, network_id, code):
        if (NAMESPACES.get(self.namespace) != (self.split, self.stream)
                or self.split == "confirm" and (not self.freeze or
                   self.stream == "eval" and not self.decision)):
            raise ValueError("Seed channel no longer matches its authorization")
        context = _catalog(self.split).get(network_id)
        if context is None or code not in CODES or (context.scale == "fast_control" and code != "B"):
            raise ValueError("Network or intervention outside the authorized catalog")
        if self.stream == "eval":
            if root_id is not None:
                raise ValueError("Evaluation tapes have no optimization root")
        elif type(root_id) is not int or root_id < 0 or (
                self.freeze is not None and root_id >= self.freeze["R_opt"]):
            raise ValueError("Invalid optimization root")
        return context

    def seed(self, root_id, network_id, intervention, phase, visit):
        context = self.context(root_id, network_id, intervention)
        limits = ({"eval": self.freeze["N_eval"] if self.freeze else 16384}
                  if self.stream == "eval" else {"fit": FIT_COUNT, "inspect": 2048})
        if (phase not in limits or type(visit) is not int or not 0 <= visit < limits[phase]
                or self.stream == "opt" and not eligible(context, intervention)):
            raise ValueError("Invalid phase, visit or structural tie")
        return _seed_words(self.namespace, self.stream, root_id, network_id, intervention, phase, visit)


@lru_cache(maxsize=256)
def _support(context, code):
    policies = intervention(context, CODES[code])
    return tuple(paired_contrast_and_materiality_bounds(context.network, *policies, use_tightened=b)
                 for b in (False, True))


def _ledger(result):
    u = result.unit_ledger
    return (*u.holding_units_by_node, *u.spoilage_units_by_node, *u.transport_units_by_store,
            *u.expedite_units_by_store, *u.fulfilled_units_by_store, *u.demand_units_by_store,
            *u.opening_backlog_by_store, u.terminal_units)


def _physical_arrays(context, code, seeds, bounds):
    """Store numeric displays and exact signed 128-bit financial ticks, never pickle."""
    net = context.network
    policies = intervention(context, CODES[code])
    scale, _ = net._cost_ticks
    n = len(seeds)
    arrays = {field: np.empty(n, dtype="<f8") for field in (*COST_FIELDS, "sim_cpu_s", "sim_wall_s")}
    arrays["seeds"] = np.asarray(seeds, dtype=">u4").reshape(n, 4)
    arrays["unit_ledger"] = np.empty((n, 2, 7 * net.stores + 3), dtype="<i8")
    arrays["ticks"] = np.empty((n, 4), dtype="V16")
    for i, seed in enumerate(seeds):
        block = des.paired_block(net, *policies, seed)
        # Checks both arms, D and both Z signs using assert_within_support.
        bounds.check(block)
        if not eligible(context, code) and block.paired_centered_contrast != 0:
            raise ArithmeticError("Symmetric priority allocation changed centered cost")
        for j, arm in enumerate((block.keep, block.change)):
            if arm.expected_shortage_b0 != net.expected_shortage_b0:
                raise ArithmeticError("Unexpected paired demand offset")
            arrays["unit_ledger"][i, j] = _ledger(arm)
            for k, amount in ((j, arm.centered_cost), (j + 2, arm.raw_cost)):
                ticks = amount * scale
                if ticks.denominator != 1:
                    raise ArithmeticError("Cost outside the frozen financial lattice")
                arrays["ticks"][i, k] = ticks.numerator.to_bytes(16, "little", signed=True)
                arrays[COST_FIELDS[k]][i] = float(amount)
        arrays["sim_cpu_s"][i], arrays["sim_wall_s"][i] = block.cpu_sec, block.wall_sec
    return arrays


class PrefixBank:
    """Commit one immutable metadata/array pair per site and (for opt) root."""

    def __init__(self, directory, channel, *, inspect_cap=2048, n_eval=4096):
        if (type(inspect_cap) is not int or not 1 <= inspect_cap <= 2048
                or type(n_eval) is not int or not 2 <= n_eval <= 16384):
            raise ValueError("Invalid prefix length")
        if channel.freeze and (inspect_cap != 2048 or channel.stream == "eval"
                               and n_eval != channel.freeze["N_eval"]):
            raise ValueError("Confirmation bank counts disagree with freeze")
        self.directory = Path(directory) / "prefixes" / channel.namespace
        self.channel, self.inspect_cap, self.n_eval = channel, inspect_cap, n_eval

    def paths(self, network_id, code, root_id=None):
        self.channel.context(root_id, network_id, code)
        folder = self.directory / network_id / code / ("eval" if root_id is None else f"r{root_id}")
        return folder / "pairs.npz", folder / "header.json"

    def _metadata(self, network_id, code, root_id):
        ch = self.channel
        context = ch.context(root_id, network_id, code)
        original, bounds = _support(context, code)
        tie = not eligible(context, code)
        lengths = (dict(eval=self.n_eval) if ch.stream == "eval" else
                   dict(fit=0 if tie else FIT_COUNT, inspect=0 if tie else self.inspect_cap))
        return dict(namespace=ch.namespace, stream=ch.stream, network_id=network_id,
                    intervention=code, root_id=root_id, counts=lengths, law=LAW_VERSION,
                    expected_b0=str(context.network.expected_shortage_b0),
                    lemma3=original._asdict(), lemma3a=bounds._asdict(),
                    financial_scale=context.network._cost_ticks[0], tick_fields=COST_FIELDS,
                    unit_fields=tuple(des.UnitLedger.__dataclass_fields__),
                    structural_tie=("Equal penalties give identical allocation tiers, rotation and "
                                    "actions on every common path." if tie else None),
                    commit_sha=commit_sha(), source_sha256=source_digest(),
                    freeze_digest=ch.freeze and ch.freeze["dev_freeze_digest"],
                    decision_digest=ch.decision and ch.decision["decision_digest"])

    def build(self, network_id, code, root_id=None):
        path, header = self.paths(network_id, code, root_id)
        # Publish both files with a single directory rename. A killed writer
        # can leave only an unreferenced staging directory, never half a bank.
        folder = path.parent
        folder.parent.mkdir(parents=True, exist_ok=True)
        with folder.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not folder.exists():
                meta = self._metadata(network_id, code, root_id)
                context = self.channel.context(root_id, network_id, code)
                seeds = [self.channel.seed(root_id, network_id, code, phase, i)
                         for phase, n in meta["counts"].items() for i in range(n)]
                if len(set(seeds)) != len(seeds):
                    raise ValueError("Study 2 physical seed collision")
                arrays = _physical_arrays(context, code, seeds, _support(context, code)[1])
                with tempfile.TemporaryDirectory(dir=folder.parent) as work:
                    tmp = Path(work) / path.name
                    np.savez_compressed(tmp, **arrays)
                    meta.update(npz_sha256=file_digest(tmp), physical_blocks=len(seeds),
                                physical_trajectories=2 * len(seeds),
                                sim_cpu_seconds=math.fsum(arrays["sim_cpu_s"]),
                                sim_wall_seconds=math.fsum(arrays["sim_wall_s"]))
                    save_json(Path(work) / header.name, _seal(meta, "header_digest"))
                    os.rename(work, folder)
        return self.load(network_id, code, root_id)

    def checked_header(self, network_id, code, root_id=None):
        path, header = self.paths(network_id, code, root_id)
        meta = _read_sealed(header, "header_digest")
        expected = self._metadata(network_id, code, root_id)
        if (encode({k: meta.get(k) for k in expected}) != encode(expected)
                or file_digest(path) != meta["npz_sha256"]):
            raise ValueError(f"Prefix identity or SHA-256 mismatch at {path}")
        return meta

    def load(self, network_id, code, root_id=None):
        path, _ = self.paths(network_id, code, root_id)
        meta = self.checked_header(network_id, code, root_id)
        context = self.channel.context(root_id, network_id, code)
        n = sum(meta["counts"].values())
        with np.load(path, allow_pickle=False) as saved:
            ticks = saved["ticks"]
            data = {k: saved[k] for k in ("sim_cpu_s", "sim_wall_s")}
            if ticks.shape != (n, 4) or ticks.dtype != np.dtype("V16") or any(
                    a.shape != (n,) or not np.isfinite(a).all() or (a < 0).any()
                    for a in data.values()):
                raise ValueError("Malformed prefix data")
            for k, values in zip(COST_FIELDS, ticks.T, strict=True):
                data[k] = tuple(Fraction(int.from_bytes(x, "little", signed=True),
                                         meta["financial_scale"]) for x in values)
        original, bounds = _support(context, code)
        return Prefix(context, self.channel.stream, root_id, code, meta["counts"].get("fit", 0),
                      bounds, original, data, meta)



_CERTIFIED = "SharedRule-Inspect-Certified"
_EB = "SharedRule-Inspect-EB-CS"
_REUSE = "SimultaneousReuse-Certified"
_DIAGNOSTICS = (_CERTIFIED + "-Ungated", _EB + "-Ungated", _CERTIFIED + "-OrigBound")


def method_names(scenario, diagnostics=False):
    """Stable deployment order. Pair the two ungated supports at the reference cell."""
    if scenario.library_set not in LIBRARIES or scenario.intervention not in CODES:
        raise ValueError("Unknown Study 2 intervention or library")
    library = S_dev if scenario.library_set == "dev" else S_original
    methods = (
        "IncumbentOnly", "AlwaysChange", "BestDevRule", *library[scenario.intervention],
        "FitOnly", _CERTIFIED, _EB, VA, "BestDevRule-Inspect-Certified",
        "BestDevRule-Inspect-EB-CS", BEST_VA, _REUSE,
        "DirectLocal-Betting", "DirectLocal-Betting-DevFallback",
        "DirectLocal-VA", "DirectLocal-VA-DevFallback", POOLED, CONTEXTUAL,
    )
    if diagnostics or (scenario.key == PRIMARY and scenario.price_scale == 1):
        methods += _DIAGNOSTICS
    return methods


class _PilotedContextualRS(evidence.ContextualRSDES):
    """Force one paid batch per eligible column, then resume the ordinary purchase rule."""

    def _posterior(self, n, sums):
        self.piloting = any(ok and count == 0 for ok, count in zip(self.eligible, n))
        return super()._posterior(n, sums)

    def _value(self, j, count, posterior):
        # Equal positive priorities dispatch unvisited sites in catalog order.
        if self.piloting:
            return int(count == 0)
        return super()._value(j, count, posterior)


class _Deployment:
    """One public portfolio and matched optimization root. No evaluation inputs."""

    def __init__(self, prefs, scenario, config):
        self.prefs, self.config, self.b = prefs, config, scenario.batch_size
        if (self.b not in evidence.BATCH_SIZES or scenario.H_deploy not in HORIZONS
                or not math.isfinite(scenario.price_scale) or scenario.price_scale <= 0):
            raise ValueError("Invalid batch, exposure or price")
        contexts = tuple(p.context for p in prefs)
        ids = {ctx.instance_id for ctx in contexts}
        if (not prefs or len(ids) != len(prefs) or len({i.split('_')[0] for i in ids}) != 1
                or prefs[0].root_id is None or any(
                    p.stream != "opt" or p.root_id != prefs[0].root_id
                    or p.intervention != scenario.intervention for p in prefs)):
            raise ValueError("Require distinct, aligned optimization prefixes on one root")
        fast = contexts[0].scale == "fast_control"
        if (any(c.scale == "fast_control" for c in contexts)
                and (len(prefs) != 1 or scenario.intervention != "B"
                     or scenario.price_scale not in PRICE_SCALES)):
            raise ValueError("The fast control is a separate one-site B portfolio")
        self.rules = project_library(contexts, scenario.intervention, "S_" + scenario.library_set)
        self.eligible = self.rules.eligibility_mask
        self.active = tuple(j for j, ok in enumerate(self.eligible) if ok)
        lengths = set()
        for p, ok in zip(prefs, self.eligible):
            if p.fit_count != (FIT_COUNT if ok else 0) or (not ok and p.pairs):
                raise ValueError("Missing fit prefix or paid structural tie")
            if ok:
                lengths.add(len(p.pairs))
        # Portfolio engines validate the nominal budget even for an all-tie
        # portfolio. Every ineligible column still receives zero allowance.
        self.total = next(iter(lengths), evidence.TOTAL_CAP)
        if (len(lengths) > 1 or self.total % self.b or self.total > evidence.TOTAL_CAP
                or self.total < FIT_COUNT):
            raise ValueError("Require aligned complete optimization batches")
        self.sizes = tuple(c.scale for c in contexts)
        self.F = scenario.H_deploy / (8 if fast else 56)
        prices = inference.reference_block_prices().c_j
        self.prices = tuple(prices[s] * scenario.price_scale for s in self.sizes)
        self.costs = (config["K_fast"],) if fast else tuple(inference.K_SIZE[s] for s in self.sizes)
        self.caps = tuple(
            min(self.total - FIT_COUNT, inference.inspection_cap(self.F, price, cost, self.b)) if ok else 0
            for ok, price, cost in zip(self.eligible, self.prices, self.costs)
        )
        self.zeros = (0,) * len(prefs)

    def _fit(self):
        f = self.config["f"]
        if f not in (4, 16, 32):
            raise ValueError("Invalid balanced fit size")
        count = self.b * math.ceil(f / self.b)
        totals = [sum(k - c for k, c in p.fit[:count]) for p in self.prefs]
        # All eligible columns have the same denominator. Keep the exact tie order.
        rule = self.rules.select({
            name: sum(x * a for x, a in zip(totals, row))
            for name, row in self.rules.vectors.items()
        })
        return rule, tuple(count * ok for ok in self.eligible)

    def _fresh(self, j, n_fit=0):
        # Local and pooling controls can use the entire common allowance.
        # Spend the inspection prefix first and then the *unused* fit suffix.
        p = self.prefs[j]
        return chain(p.inspect, p.fit[n_fit:])

    def _portfolio(self, name):
        cfg = self.config
        common = dict(rules=self.rules, batch_size=self.b, n_cap=self.total,
                      expected_b0=[p.b0 for p in self.prefs],
                      support_bounds=[p.bounds for p in self.prefs])
        if name == POOLED:
            engine = evidence.PooledPlusLocalOverrideDES(
                **common, f=cfg["f"], dev_rule=cfg["best_rule"], **cfg["pooled"],
            )
            result = engine.run([p.fit for p in self.prefs],
                                [self._fresh(j, engine.n_fit) for j in range(len(self.prefs))])
            return result, dict(target="D")
        settings = cfg["contextual"]
        m = max(1, len(self.active))
        eps = {"half": 0.5 / m, "one": 1 / m, "two": 2 / m, "fixed": 0.1}[settings["eps"]]
        # The engine accepts probabilities through 1/2, including for tiny fixtures.
        eps = min(eps, 0.5)
        if settings["pilot_batches"] not in (0, 1):
            raise ValueError("Contextual pilot must use zero or one batch")
        cls = _PilotedContextualRS if settings["pilot_batches"] else evidence.ContextualRSDES
        engine = cls(**common, eps=eps, dev_variance=[cfg["noise"][s] for s in self.sizes],
                     F=self.F, c_j=self.prices)
        result = engine.run([self._fresh(j) for j in range(len(self.prefs))])
        return result, dict(target="D", eps=eps, pilot_batches=settings["pilot_batches"],
                            purchases=result.purchases, posterior_means=result.posterior_means)

    def _site(self, name, j, action):
        p, size = self.prefs[j], self.sizes[j]
        common = dict(expected_b0=p.b0, batch_size=self.b,
                      support_bounds=p.original if name.endswith("-OrigBound") else p.bounds)
        if name.startswith("DirectLocal-"):
            common.update(fallback_action=action, n_cap=self.total, target="D")
            if name.startswith("DirectLocal-VA"):
                return evidence.DirectLocalVA(**common, v_0=self.config["noise"][size],
                                              t=self.config["direct_t"])
            return evidence.DirectLocalBetting(**common, m_e=len(self.active))
        common.update(sign=2 * action - 1, n_cap=self.caps[j])
        if name in (VA, BEST_VA):
            return evidence.VarianceAdaptiveInspector(**common, v_0=self.config["v0"][size],
                                                      t=self.config["t"])
        cls = evidence.EmpiricalBernsteinCS if "EB-CS" in name else evidence.CertifiedMixtureBetting
        return cls(**common, m_e=len(self.active), g_star=0.01 * self.costs[j],
                   use_feasibility_screen=name not in _DIAGNOSTICS)

    def decide(self, name):
        if name in (POOLED, CONTEXTUAL):
            return self._portfolio(name)
        reuse = {}
        if name == _REUSE:
            # Fix both signs and their levels at every eligible site before selection.
            for j in self.active:
                p = self.prefs[j]
                reuse[j] = evidence.SimultaneousReuseCertified(
                    expected_b0=p.b0, support_bounds=p.bounds, m_e=len(self.active),
                    n_fit=self.b * math.ceil(self.config["f"] / self.b),
                    n_cap=self.caps[j], batch_size=self.b,
                )
        fit = self.zeros
        rule = None
        if name == "FitOnly" or name.startswith("SharedRule-") or name == _REUSE:
            rule, fit = self._fit()
        elif name.startswith("BestDevRule") or name.endswith("-DevFallback"):
            rule = self.config["best_rule"]
        elif name in self.rules.rule_ids:
            rule = name
        fallback = self.rules.vectors[rule] if rule else self.zeros
        if name == "AlwaysChange":
            fallback = tuple(map(int, self.eligible))
        if name in ("IncumbentOnly", "AlwaysChange", "BestDevRule", "FitOnly", *self.rules.rule_ids):
            status = "FIT_ONLY" if name == "FitOnly" else "ZERO_SAMPLE"
            reasons = tuple(status if ok else "STRUCTURAL_TIE" for ok in self.eligible)
            return evidence.PortfolioResult(fallback, fit, self.zeros, reasons, fit, fallback,
                                            rule, statistical_status=status), dict(target=None)

        results = [None] * len(self.prefs)
        elapsed = [0.0] * len(self.prefs)
        for j in self.active:
            start = process_time()
            p = self.prefs[j]
            if reuse:
                result = reuse[j].run(p.fit, p.inspect, 2 * fallback[j] - 1)
            else:
                engine = self._site(name, j, fallback[j])
                stream = self._fresh(j) if name.startswith("DirectLocal-") else p.inspect
                result = engine.run(stream)
            results[j] = result
            elapsed[j] = process_time() - start

        def column(field, tie=None):
            return tuple(getattr(r, field) if r else tie for r in results)

        first = results[self.active[0]] if self.active else None
        paid = tuple(n + (0 if reuse else f) for n, f in zip(column("paid_blocks", 0), fit))
        summary = evidence.PortfolioResult(
            column("action", 0), paid, column("unspent", 0), column("status", "STRUCTURAL_TIE"),
            fit, fallback, rule, statistical_status=first.statistical_status if first else "STRUCTURAL_TIE",
            formal_fwer_guarantee=bool(first and first.formal_fwer_guarantee),
        )
        details = dict(
            target=first.target if first else None,
            protection_scope=first.protection_scope if first else "none",
            alpha_j=str(first.alpha_j) if first and first.alpha_j else None,
            use_feasibility_screen=bool(first and first.use_feasibility_screen),
            batch_overshoot=column("batch_overshoot", 0),
            first_crossing_visit=column("first_crossing_visit"),
            inspection_cpu_seconds=elapsed,
        )
        for field in ("fit_crossings", "interval", "log_wealth", "statistic"):
            if any(x is not None for x in column(field)):
                details[field] = column(field)
        if any(column("screen")):
            details["screen"] = [dict(asdict(s), g_eff=str(s.g_eff)) if s else None
                                 for s in column("screen")]
        return summary, details

    def charge(self, result, details):
        paid, fit = result.paid_blocks, result.fit_blocks
        inspect = tuple(min(n - f, len(p.pairs) - p.fit_count)
                        for n, f, p in zip(paid, fit, self.prefs))
        used_fit = tuple(n - i for n, i in zip(paid, inspect))
        for p, n, f, used in zip(self.prefs, paid, fit, used_fit):
            if n % self.b or not 0 <= f <= used <= min(n, p.fit_count):
                raise ValueError("Incomplete or unfunded paid prefix")

        def seconds(key):
            return math.fsum(
                value for p, f, i in zip(self.prefs, used_fit, inspect)
                for value in chain(p.data[key][:f], p.data[key][p.fit_count:p.fit_count + i])
            )

        details.setdefault("batch_overshoot", self.zeros)
        details.setdefault("first_crossing_visit", (None,) * len(paid))
        return dict(
            actions=result.actions, rule_id=result.rule_id, paid_blocks=paid, fit_blocks=fit,
            fit_tape_blocks=used_fit, inspect_tape_blocks=inspect,
            physical_trajectories=tuple(2 * n for n in paid),
            stopping_reasons=result.statuses, fallback_actions=result.fitted or self.zeros,
            unspent_allowance=result.unspent, statistical_status=result.statistical_status,
            formal_fwer_guarantee=result.formal_fwer_guarantee,
            paid_cost=math.fsum(n * price for n, price in zip(paid, self.prices)),
            sim_cpu_seconds=seconds("sim_cpu_s"), sim_wall_seconds=seconds("sim_wall_s"), **details,
        )


def replay(prefs, scenario, config, *, methods=None, diagnostics=False):
    """Replay paid arms on independent iterators, measuring each controller live.

    All fitted arms recompute the same exact fit. Timers are read only after
    decisions, with the full dispatched batches charged even on early crossing.
    """
    names = method_names(scenario, diagnostics)
    if methods is not None:
        requested = (methods,) if isinstance(methods, str) else tuple(methods)
        if not requested or not set(requested) <= set(names) or len(set(requested)) != len(requested):
            raise ValueError("Invalid comparator subset")
        names = requested
    run = _Deployment(tuple(prefs), scenario, config)
    records = {}
    for name in names:
        cpu, wall = process_time(), perf_counter()
        result, details = run.decide(name)
        details.update(algo_cpu_seconds=process_time() - cpu, algo_wall_seconds=perf_counter() - wall)
        cpu, wall = process_time(), perf_counter()
        records[name] = run.charge(result, details)
        records[name].update(ledger_cpu_seconds=process_time() - cpu,
                             ledger_wall_seconds=perf_counter() - wall)
    return records


@dataclass(frozen=True)
class Design:
    """The miniature contract has its own counts and cannot authorize confirmation."""

    mini: bool = False

    @cached_property
    def folds(self):
        dev = development_contexts()
        return ((dev[2],), (dev[17],)) if self.mini else (dev[:16], dev[16:])

    @property
    def scenarios(self):
        if self.mini:
            return (Scenario(),)
        return tuple(Scenario(*args) for args in product(
            CODES, LIBRARIES, evidence.BATCH_SIZES, HORIZONS))

    @property
    def roots(self):
        return 4 if self.mini else 64

    @property
    def n_eval(self):
        return 16 if self.mini else 4096

    def bank(self, directory, stream):
        return PrefixBank(directory, Study2SeedChannel(f"P5-S2-dev-{stream}-v1"),
                          inspect_cap=32 if self.mini else 2048, n_eval=self.n_eval)


def _portfolio(bank, contexts, code, root_id=None):
    return tuple((bank.build if root_id is not None and not eligible(c, code) else bank.load)(
        c.instance_id, code, root_id) for c in contexts)


def _transfer(evals, scenario):
    """Learn only on the training tranche. Pool both orientations before taking medians."""
    code = scenario.intervention
    proj = project_library([p.context for p in evals], code, "S_" + scenario.library_set)
    z_vars, d_vars, ds = [], [], []
    for p in evals:
        if p.stream != "eval" or p.intervention != code or not p.context.instance_id.startswith("dev_"):
            raise ValueError("Transfer requires aligned development scoring banks")
        ds.append(mean(p.D))
        if eligible(p.context, code):
            d_vars.append((p.context.scale, variance(p.D)))
            for sign in (-1, 1):
                z_vars.append((p.context.scale, variance(
                    -sign * d - k / 100 for d, (k, _) in zip(p.D, p.pairs, strict=True))))
    best = proj.select({r: sum(a * d for a, d in zip(row, ds, strict=True))
                        for r, row in proj.vectors.items()})

    def scales(values):
        return {size: float(evidence.development_variance(
            (v for s, v in values if s == size), (v for _, v in values)))
            for size in inference.TAU_SIZE_MS}

    return dict(best_rule=best, v0=scales(z_vars), noise=scales(d_vars))


def tuning_grids():
    pooled = list(evidence.PooledPlusLocalOverrideDES.grid())
    pooled.extend(dict(f_frac=frac, t_patch=3, t_retain=1.5) for frac in (0, 0.25, 0.5, 1))
    return dict(f=[4, 16, 32], t=[2, 3, 4], direct_t=[2, 3, 4], pooled=pooled,
                contextual=[dict(eps=eps, pilot_batches=pilot)
                            for eps, pilot in product(("half", "one", "two", "fixed"), (0, 1))])


TUNING_ARMS = dict(f="FitOnly", t=VA, direct_t="DirectLocal-VA",
                   pooled=POOLED, contextual=CONTEXTUAL)


def run_fast_control(directory, design=Design()):
    """Measure the eight-period B boundary separately, sharing each root across prices.

    The fast development tape estimates its own incumbent scale and transfer
    constants. Its descriptive costs cannot enter the independent primary analysis.
    """
    directory = Path(directory)
    freeze = verify_freeze(directory / FREEZE_FILE)
    if freeze["mini"] != design.mini:
        raise ValueError("Fast control must use the frozen development design")
    cpu, wall = process_time(), perf_counter()
    site = fast_control().instance_id
    evaluation = design.bank(directory, "eval").build(site, "B")
    k_fast = float(mean(evaluation.data["c_keep"]) + evaluation.b0)
    if not math.isfinite(k_fast) or k_fast <= 0:
        raise ValueError("The development incumbent scale K_fast must be positive")
    config = {**freeze["configs"][PRIMARY], **_transfer((evaluation,), Scenario()), "K_fast": k_fast}
    scenarios = [Scenario(price_scale=scale) for scale in PRICE_SCALES]
    rows = {s: [] for s in scenarios}
    opt = design.bank(directory, "opt")
    headers = [evaluation.header]
    for root in range(design.roots):
        prefix = opt.build(site, "B", root)
        headers.append(prefix.header)
        for s in scenarios:
            rows[s].append(replay((prefix,), s, config, diagnostics=True))

    ledger = {key: sum(h[key] for h in headers) for key in (
        "physical_blocks", "physical_trajectories", "sim_cpu_seconds", "sim_wall_seconds")}
    ledger.update(eval_blocks=headers[0]["physical_blocks"],
                  opt_blocks=ledger["physical_blocks"] - headers[0]["physical_blocks"],
                  eval_header_digest=headers[0]["header_digest"],
                  opt_header_digests=[h["header_digest"] for h in headers[1:]])
    h = evaluation.context.network.horizon
    contrast = float(mean(evaluation.D))
    sensitivity = {}
    for s, deployments in rows.items():
        exposure = s.H_deploy / h
        price = float(_prices((evaluation,), s)[0])
        methods = {}
        for name in deployments[0]:
            records = [r[name] for r in deployments]
            timings = {"mean_" + key: mean(r[key] for r in records) for key in (
                "sim_cpu_seconds", "sim_wall_seconds", "algo_cpu_seconds", "algo_wall_seconds")}
            action = mean(r["actions"][0] for r in records)
            charge = mean(r["paid_cost"] for r in records)
            methods[name] = dict(
                **timings, change_rate=action, mean_paid_cost=charge,
                mean_paid_blocks=mean(r["paid_blocks"][0] for r in records),
                mean_development_cost=charge + exposure * (k_fast - action * contrast),
            )
        sensitivity[str(s.price_scale)] = dict(
            scenario=asdict(s), F=exposure, block_price=price, methods=methods,
            inspection_cap=min(opt.inspect_cap, inference.inspection_cap(
                exposure, price, k_fast, s.batch_size)),
        )
    report = dict(
        split="dev", scope="fast_control_timing_and_development_price_sensitivity",
        commit_sha=freeze["commit_sha"], dev_freeze_digest=freeze["dev_freeze_digest"],
        H_meas=h, K_fast=k_fast, support="Lemma 3", config=config,
        roots=design.roots, physical_ledger=ledger, sensitivity=sensitivity,
        cpu_seconds=process_time() - cpu, wall_seconds=perf_counter() - wall,
    )
    save_json(directory / "study2_fast_control.json", report)
    return report


def _prices(prefs, scenario):
    prices = inference.reference_block_prices().c_j
    return np.array([prices[p.context.scale] * scenario.price_scale for p in prefs])


def _rank(scores):
    """Pair root IDs across candidates and report per-fold stability."""
    ranked = []
    for idx, (candidate, folds) in enumerate(scores):
        summaries = []
        for rows in folds:
            costs, counts, cpu, replay_cpu = zip(*rows)
            summaries.append(dict(mean_cost=mean(costs), paid_blocks=sum(counts),
                                  root_costs=costs, root_blocks=counts, algo_cpu_seconds=sum(cpu),
                                  sim_cpu_seconds=sum(replay_cpu)))
        ranked.append(dict(id=f"{idx:03d}", candidate=candidate, folds=summaries,
                           mean_cost=mean(s["mean_cost"] for s in summaries),
                           paid_blocks=sum(s["paid_blocks"] for s in summaries), root_wins=0))
    ranked.sort(key=lambda x: (x["mean_cost"], x["paid_blocks"], x["id"]))
    for fold in range(2):
        for root in range(len(ranked[0]["folds"][fold]["root_costs"])):
            winner = min(ranked, key=lambda x: (x["folds"][fold]["root_costs"][root],
                                                x["folds"][fold]["root_blocks"][root], x["id"]))
            winner["root_wins"] += 1
    return [dict(rank=i, **row) for i, row in enumerate(ranked, 1)]


def tune_cell(directory, scenario, design=Design()):
    """Score a complete cell, holding the FitOnly winner common across fitted arms."""
    cpu, wall = process_time(), perf_counter()
    opt, scoring = design.bank(directory, "opt"), design.bank(directory, "eval")
    code = scenario.intervention
    folds = design.folds
    evals = [_portfolio(scoring, contexts, code) for contexts in folds]
    training = [_transfer(evals[1 - i], scenario) for i in range(2)]
    grids = tuning_grids()
    selected = {key: candidates[0] for key, candidates in grids.items()}
    ranks = {}
    headers = [p.header["header_digest"] for p in chain.from_iterable(evals)]
    for keys in (("f",), ("t", "direct_t", "pooled", "contextual")):
        scores = {k: [(candidate, ([], [])) for candidate in grids[k]] for k in keys}
        for i, contexts in enumerate(folds):
            prices = _prices(evals[i], scenario)
            keep = np.array([float(mean(p.data["c_keep"])) for p in evals[i]])
            b0 = np.array([float(p.b0) for p in evals[i]])
            d = np.array([float(mean(p.D)) for p in evals[i]])
            for root in range(design.roots):
                prefs = _portfolio(opt, contexts, code, root)
                if keys == ("f",):
                    headers.extend(p.header["header_digest"] for p in prefs)
                for key in keys:
                    arm = TUNING_ARMS[key]
                    for candidate, results in scores[key]:
                        config = {**training[i], **selected, key: candidate}
                        record = replay(prefs, scenario, config, methods=(arm,))[arm]
                        cost = inference.portfolio_loss(
                            [record["actions"]], [record["paid_blocks"]], prices,
                            keep, b0, d, scenario.H_deploy / 56)[0]
                        results[i].append((float(cost), sum(record["paid_blocks"]),
                                           record["algo_cpu_seconds"], record["sim_cpu_seconds"]))
        for key, candidates in scores.items():
            ranks[key] = _rank(candidates)
            selected[key] = ranks[key][0]["candidate"]

    result = dict(scenario=asdict(scenario), ranks=ranks, transfers=training,
                  config={**selected, **_transfer(evals[0] + evals[1], scenario)},
                  input_digest=digest(headers), mini=design.mini, commit_sha=commit_sha(),
                  source_sha256=source_digest())
    if scenario.key == PRIMARY:
        projections = []
        for i, contexts in enumerate(folds):
            config = {**training[i], **selected}
            rows = [replay(_portfolio(opt, contexts, code, root), scenario, config,
                           methods=(VA, "BestDevRule", "FitOnly", BEST_VA))
                    for root in range(design.roots)]
            projections.append(_plan_on_fold(rows, evals[i], scenario))
        result["precision"] = precision_plan(projections)
    result.update(cpu_seconds=process_time() - cpu, wall_seconds=perf_counter() - wall)
    return _seal(result, "cell_digest")


def confirmation_catalog():
    """Public covariates and action geometry only."""
    contexts = confirmation_contexts()
    projections = {}
    for code in CODES:
        projections[code] = {}
        for lib in LIBRARIES:
            p = project_library(contexts, code, "S_" + lib)
            projections[code][lib] = dict(
                rule_ids=p.rule_ids, vectors=dict(p.vectors), eligibility_mask=p.eligibility_mask,
                equivalence_classes=p.equivalence_classes, alias_map=dict(p.alias_map),
                mixture_weights=dict(p.mixture_weights), hamming_matrix=p.hamming_matrix,
                d_min=p.d_min)
    return dict(networks={c.instance_id: c.features for c in contexts}, projections=projections)


def _budgets(scenario):
    contexts = confirmation_contexts()
    code = scenario.intervention
    m = sum(eligible(c, code) for c in contexts)
    table = {}
    for c in contexts:
        scale = inference.K_SIZE[c.scale]
        price = inference.reference_block_prices().c_j[c.scale] * scenario.price_scale
        cap = inference.inspection_cap(scenario.H_deploy / 56, price, scale, scenario.batch_size)
        entry = dict(price=price, cap=cap if eligible(c, code) else 0, screens={})
        if eligible(c, code):
            for name, box in zip(("lemma3", "lemma3a"), _support(c, code)):
                for sign, interval in (("+", box.Z_plus), ("-", box.Z_minus)):
                    entry["screens"][name + sign] = asdict(evidence.feasibility_screen(
                        Fraction(1, 20 * m), 0.01 * scale, *interval, cap))
        table[c.instance_id] = entry
    return table


def _contract(design):
    return dict(version="P5-S2-v1", mini=design.mini, commit_sha=commit_sha(),
                source_sha256=source_digest(), law=LAW_VERSION, namespaces=NAMESPACES,
                R_dev=design.roots, N_dev_eval=design.n_eval,
                folds=[[c.instance_id for c in fold] for fold in design.folds],
                grids=tuning_grids(), confirmation_catalog=confirmation_catalog(),
                prices=inference.reference_block_prices()._asdict(), K_size=inference.K_SIZE,
                primary_cell=PRIMARY, primary_comparators=inference.PRIMARY_COMPARATORS,
                fit_pairs=FIT_COUNT, inspect_pairs=32 if design.mini else 2048,
                contextual_eps=dict(half="1/(2*m_e)", one="1/m_e", two="2/m_e", fixed="0.1"),
                price_equivalents_at_H3650={"0.1": 36500, "1.0": 3650, "10.0": 365},
                bootstrap_reps=50_000, bootstrap_namespace=inference.BOOTSTRAP_NAMESPACE,
                methods={s.key: method_names(s) for s in design.scenarios},
                budgets={s.key: _budgets(s) for s in design.scenarios})


def _bank_ledger(entries, *, seed_index=None, disjoint_from=None):
    """Verify every array digest and detect duplicate seeds across physical shards."""
    totals = Counter()
    headers, seeds = [], []
    for bank, network_id, code, root in entries:
        meta = bank.checked_header(network_id, code, root)
        headers.append(meta["header_digest"])
        path, _ = bank.paths(network_id, code, root)
        with np.load(path, allow_pickle=False) as arrays:
            words = arrays["seeds"]
            if words.shape != (meta["physical_blocks"], 4) or words.dtype != np.dtype(">u4"):
                raise ValueError("Malformed seed ledger")
            seeds.append(words.view("V16").ravel())
        totals[bank.channel.stream + "_blocks"] += meta["physical_blocks"]
        totals["npz_bytes"] += path.stat().st_size
        for key in ("physical_blocks", "physical_trajectories", "sim_cpu_seconds", "sim_wall_seconds"):
            totals[key] += meta[key]
    all_seeds = np.concatenate(seeds)
    seeds.clear()
    all_seeds.sort()
    if np.any(all_seeds[1:] == all_seeds[:-1]):
        raise ValueError("Physical seed collision across prefixes")
    if seed_index is not None:
        atomic_write(seed_index, memoryview(all_seeds).cast("B"))
    if disjoint_from is not None:
        index, expected = disjoint_from
        opt = np.memmap(index, dtype="V16", mode="r")
        if sha256(opt).hexdigest() != expected:
            raise ValueError("Optimization seed index changed after sealing")
        positions = np.searchsorted(opt, all_seeds)
        inside = positions < len(opt)
        if np.any(opt[positions[inside]] == all_seeds[inside]):
            raise ValueError("Evaluation seed collision with the optimization bank")
    return dict(totals, header_digest=digest(headers), seeds_sha256=sha256(all_seeds).hexdigest()), headers


def _dev_entries(directory, design):
    evaluation, opt = (design.bank(directory, s) for s in ("eval", "opt"))
    for code in ("B",) if design.mini else CODES:
        for fold in design.folds:
            for c in fold:
                yield evaluation, c.instance_id, code, None
        for fold in design.folds:
            for root in range(design.roots):
                for c in fold:
                    yield opt, c.instance_id, code, root


def tuning_path(directory, scenario):
    return Path(directory) / "tuning" / f"{scenario.key}.json"


def freeze_development(directory, design):
    cells = {s.key: _read_sealed(tuning_path(directory, s), "cell_digest") for s in design.scenarios}
    ledger, headers = _bank_ledger(_dev_entries(directory, design))
    width = sum(map(len, design.folds)) * (1 + design.roots)
    inputs = {code: digest(headers[i * width:(i + 1) * width])
              for i, code in enumerate(("B",) if design.mini else CODES)}
    for scenario in design.scenarios:
        c = cells[scenario.key]
        if (c["scenario"] != asdict(scenario) or c["commit_sha"] != commit_sha()
                or c["source_sha256"] != source_digest() or c["mini"] != design.mini
                or c["input_digest"] != inputs[scenario.intervention]):
            raise ValueError("Stale or mismatched tuning shard")
    ledger.update(tuning_cpu_seconds=sum(c["cpu_seconds"] for c in cells.values()),
                  tuning_worker_wall_seconds=sum(c["wall_seconds"] for c in cells.values()),
                  counterfactual_blocks=sum(
                      x["paid_blocks"] for c in cells.values() for ranks in c["ranks"].values()
                      for x in ranks))
    precision = cells[PRIMARY]["precision"]
    r, n = precision["R_opt"], precision["N_eval"]
    freeze = _seal(dict(
        **_contract(design), precision=precision, R_opt=r, N_eval=n, offline_ledger=ledger,
        configs={k: c["config"] for k, c in cells.items()},
        ranks={k: c["ranks"] for k, c in cells.items()},
        training={k: c["transfers"] for k, c in cells.items()},
        tuning_inputs=inputs,
        tuning_times={k: dict(cpu_seconds=c["cpu_seconds"], wall_seconds=c["wall_seconds"])
                      for k, c in cells.items()},
        cell_digests={k: c["cell_digest"] for k, c in cells.items()},
        planned_physical_pairs=dict(opt=80 * r * evidence.TOTAL_CAP, eval=96 * n),
        planned_cpu_hours_at_pilot_rate=(80 * r * evidence.TOTAL_CAP + 96 * n)
        * inference.TAU_STAR_MS / 3_600_000,
    ), "dev_freeze_digest")
    save_json(Path(directory) / FREEZE_FILE, freeze)
    return freeze


def verify_freeze(path, *, production=False):
    freeze = _read_sealed(path, "dev_freeze_digest")
    if type(freeze.get("mini")) is not bool or (production and freeze["mini"]):
        raise ValueError("A development miniature cannot unlock confirmation")
    design = Design(freeze["mini"])
    expected = _contract(design)
    if encode({k: freeze.get(k) for k in expected}) != encode(expected):
        raise ValueError("Mismatched freeze design, code or confirmation catalog")
    try:
        projection = precision_plan(freeze["precision"]["folds"])
        if (encode(projection) != encode(freeze["precision"]) or any(
                freeze[k] != projection[k] for k in ("R_opt", "N_eval"))):
            raise ValueError("Invalid precision allocation")
        for key in ("configs", "ranks", "training", "cell_digests"):
            if set(freeze[key]) != set(expected["methods"]):
                raise ValueError("Incomplete development freeze")
        for scenario in design.scenarios:
            config = freeze["configs"][scenario.key]
            ranks = freeze["ranks"][scenario.key]
            cell = dict(scenario=asdict(scenario), config=config, ranks=ranks,
                        transfers=freeze["training"][scenario.key], mini=design.mini,
                        input_digest=freeze["tuning_inputs"][scenario.intervention],
                        commit_sha=commit_sha(), source_sha256=source_digest(),
                        **freeze["tuning_times"][scenario.key])
            if scenario.key == PRIMARY:
                cell["precision"] = projection
            if digest(cell) != freeze["cell_digests"][scenario.key]:
                raise ValueError("Freeze disagrees with a sealed validation shard")
            for key, grid in expected["grids"].items():
                order = ranks[key]
                if (config[key] != order[0]["candidate"]
                        or [row["rank"] for row in order] != list(range(1, len(grid) + 1))
                        or [row["candidate"] for row in sorted(order, key=lambda r: r["id"])] != grid
                        or order != sorted(order, key=lambda r: (r["mean_cost"], r["paid_blocks"], r["id"]))):
                    raise ValueError("Invalid tuning grid or selection")
            rules = S_dev if scenario.library_set == "dev" else S_original
            if (config["best_rule"] not in rules[scenario.intervention]
                    or not all(math.isfinite(config[k][s]) and config[k][s] > 0
                               for s in inference.K_SIZE for k in ("v0", "noise"))):
                raise ValueError("Invalid transfer values")
        expected_opt = (2 if design.mini else 80) * design.roots * (
            expected["fit_pairs"] + expected["inspect_pairs"])
        expected_eval = (2 if design.mini else 96) * design.n_eval
        ledger = freeze["offline_ledger"]
        if (ledger["opt_blocks"] != expected_opt or ledger["eval_blocks"] != expected_eval
                or ledger["physical_blocks"] != expected_opt + expected_eval
                or ledger["physical_trajectories"] != 2 * (expected_opt + expected_eval)):
            raise ValueError("Incomplete physical development ledger")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Malformed freeze manifest") from exc
    return freeze


def _decision_path(directory, scenario, root):
    return Path(directory) / "decisions" / scenario.key / f"r{root}.json"


def _decision_design(freeze):
    design = Design(freeze["mini"])
    if design.mini:
        return design.scenarios, design.roots, sum(design.folds, ())
    return design.scenarios, freeze["R_opt"], confirmation_contexts()


def run_root(directory, bank, freeze, code, root):
    """Write each deployment once. A restart only completes missing cells."""
    scenarios, roots, contexts = _decision_design(freeze)
    if (bank.channel.stream != "opt" or (bank.channel.split == "dev") != freeze["mini"]
            or not 0 <= root < roots):
        raise ValueError("Invalid decision stream or root")
    if (Path(directory) / DECISION_FILE).exists():
        raise ValueError("Cannot replay new optimization decisions after sealing")
    prefs = _portfolio(bank, contexts, code, root)
    for s in scenarios:
        if s.intervention != code:
            continue
        path = _decision_path(directory, s, root)
        if not path.exists():
            arms = replay(prefs, s, freeze["configs"][s.key])
            obj = dict(root=root, scenario=asdict(s), dev_freeze_digest=freeze["dev_freeze_digest"],
                       headers=[p.header["header_digest"] for p in prefs], methods=arms)
            save_json(path, _seal(obj, "row_digest"))


def _check_row(row, scenario, root, contexts, freeze):
    if (row["root"] != root or row["scenario"] != asdict(scenario)
            or row["dev_freeze_digest"] != freeze["dev_freeze_digest"]
            or set(row["methods"]) != set(method_names(scenario))):
        raise ValueError("Mismatched deployment identity or comparator family")
    prices = inference.reference_block_prices().c_j
    for record in row["methods"].values():
        for field in ("sim_cpu_seconds", "algo_cpu_seconds", "sim_wall_seconds", "algo_wall_seconds"):
            if record[field] < 0 or not math.isfinite(record[field]):
                raise ValueError("Invalid deployment timer")
        paid = record["paid_blocks"]
        charge = math.fsum(n * (prices[c.scale] * scenario.price_scale)
                           for n, c in zip(paid, contexts, strict=True))
        if charge != record["paid_cost"]:
            raise ValueError("Mismatched deployment charges")
        for c, a, n, count, f, i in zip(
                contexts, record["actions"], paid, record["physical_trajectories"],
                record["fit_tape_blocks"], record["inspect_tape_blocks"], strict=True):
            if (type(a) is not int or a not in (0, 1) or type(n) is not int
                    or not 0 <= n <= evidence.TOTAL_CAP or n % scenario.batch_size
                    or not 0 <= f <= FIT_COUNT or not 0 <= i <= freeze["inspect_pairs"] or n != f + i
                    or count != 2 * n or not eligible(c, scenario.intervention) and (a or n)):
                raise ValueError("Invalid locked action or paid count")


def decision_paths(directory, freeze):
    scenarios, roots, _ = _decision_design(freeze)
    return (_decision_path(directory, s, r) for s in scenarios for r in range(roots))


def seal_decisions(directory, bank, freeze):
    if (Path(directory) / DECISION_FILE).exists():
        raise ValueError("Decision manifest already exists")
    scenarios, roots, contexts = _decision_design(freeze)
    codes = tuple(dict.fromkeys(s.intervention for s in scenarios))
    entries = ((bank, c.instance_id, code, r) for code in codes
               for r in range(roots) for c in contexts)
    ledger, headers = _bank_ledger(entries, seed_index=Path(directory) / "decisions/opt_seeds.bin")
    hashes = {}
    for s in scenarios:
        hashes[s.key] = []
        for root in range(roots):
            path = _decision_path(directory, s, root)
            row = _read_sealed(path, "row_digest")
            _check_row(row, s, root, contexts, freeze)
            offset = (codes.index(s.intervention) * roots + root) * len(contexts)
            if row["headers"] != headers[offset:offset + len(contexts)]:
                raise ValueError("Decisions used inconsistent optimization banks")
            hashes[s.key].append(file_digest(path))
    decision = _seal(dict(
        commit_sha=commit_sha(), source_sha256=source_digest(), split=bank.channel.split,
        dev_freeze_digest=freeze["dev_freeze_digest"], row_sha256=hashes,
        physical_ledger=ledger, R_opt=roots,
        N_eval=freeze["N_dev_eval"] if freeze["mini"] else freeze["N_eval"],
    ), "decision_digest")
    save_json(Path(directory) / DECISION_FILE, decision)
    return decision


def verify_decision(path, freeze_manifest=None, *, production=False):
    path = Path(path)
    freeze = verify_freeze(freeze_manifest or path.with_name(FREEZE_FILE), production=production)
    return _verified_rows(path, freeze)


def _verified_rows(path, freeze):
    decision = _read_sealed(path, "decision_digest")
    scenarios, roots, contexts = _decision_design(freeze)
    if (decision.get("split") != ("dev" if freeze["mini"] else "confirm")
            or decision.get("commit_sha") != commit_sha()
            or decision.get("source_sha256") != source_digest()
            or decision.get("R_opt") != roots
            or decision.get("N_eval") != (freeze["N_dev_eval"] if freeze["mini"] else freeze["N_eval"])
            or decision.get("dev_freeze_digest") != freeze["dev_freeze_digest"]):
        raise ValueError("Decision manifest does not match the freeze")
    if set(decision.get("row_sha256", {})) != set(freeze["methods"]):
        raise ValueError("Missing or altered decisions")
    ledger = decision.get("physical_ledger", {})
    total = (2 if freeze["mini"] else 80) * roots * (FIT_COUNT + freeze["inspect_pairs"])
    if (ledger.get("physical_blocks") != total or ledger.get("physical_trajectories") != 2 * total
            or file_digest(path.parent / "decisions/opt_seeds.bin") != ledger.get("seeds_sha256")):
        raise ValueError("Mismatched physical optimization ledger")
    headers = {}
    for s in scenarios:
        hashes = decision["row_sha256"][s.key]
        if len(hashes) != roots:
            raise ValueError("Missing optimization roots")
        for root, expected in enumerate(hashes):
            raw = _decision_path(path.parent, s, root).read_bytes()
            if sha256(raw).hexdigest() != expected:
                raise ValueError("Missing or altered decisions")
            row = json.loads(raw)
            _check_row(row, s, root, contexts, freeze)
            previous = headers.setdefault((s.intervention, root), row["headers"])
            if previous != row["headers"] or len(previous) != len(contexts):
                raise ValueError("Unmatched physical optimization prefixes")
    if digest(list(chain.from_iterable(headers.values()))) != ledger["header_digest"]:
        raise ValueError("Unmatched physical optimization ledger")
    return decision


def _score_locked(directory, bank, freeze, decision, reps):
    scenarios, roots, contexts = _decision_design(freeze)
    codes = tuple(dict.fromkeys(s.intervention for s in scenarios))
    rows_dir = getattr(bank.channel, "decision_directory", directory)
    entries = ((bank, c.instance_id, code, None) for code in codes for c in contexts)
    _bank_ledger(entries, disjoint_from=(Path(rows_dir) / "decisions/opt_seeds.bin",
                                         decision["physical_ledger"]["seeds_sha256"]))
    tapes = {code: _portfolio(bank, contexts, code) for code in codes}

    def load_rows(s):
        rows = []
        for root in range(roots):
            path = _decision_path(rows_dir, s, root)
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != decision["row_sha256"][s.key][root]:
                raise ValueError("Decision changed after sealing")
            methods = json.loads(raw)["methods"]
            rows.append({name: methods[name] for name in method_names(s)})
        return rows

    return _analyze(directory, scenarios, load_rows, tapes, freeze, decision,
                    split=bank.channel.split, reps=reps)


def run_dev_audit(directory, *, reps=200):
    """Exercise the blind decision and reporting contracts on the dev miniature only."""
    directory = Path(directory)
    freeze = verify_freeze(directory / FREEZE_FILE)
    if not freeze["mini"]:
        raise ValueError("Dev audit is restricted to the miniature fixture")
    design = Design(True)
    opt = design.bank(directory, "opt")
    if not (directory / DECISION_FILE).exists():
        for root in range(design.roots):
            run_root(directory, opt, freeze, "B", root)
        seal_decisions(directory, opt, freeze)
    decision = verify_decision(directory / DECISION_FILE)
    return _score_locked(directory, design.bank(directory, "eval"), freeze, decision, reps)


def analyze_confirmation(directory, bank):
    ch = bank.channel
    if ch.split != "confirm" or ch.stream != "eval" or not ch.decision or not ch.freeze:
        raise ValueError("Confirmation scoring requires the authorized evaluation channel")
    return _score_locked(directory, bank, ch.freeze, ch.decision, 50_000)



def _plan_on_fold(rows, evals, scenario):
    """Estimate both uncertainty sources on one held-out development tranche."""
    if (scenario.key != PRIMARY or scenario.price_scale != 1 or not evals
            or any(p.stream != "eval" or p.intervention != "B" or p.root_id is not None
                   or not p.context.instance_id.startswith("dev_network_") for p in evals)):
        raise ValueError("Precision planning requires the ordinary B development reference cell")
    F = scenario.H_deploy / 56
    k_sum = math.fsum(inference.K_SIZE[p.context.scale] for p in evals)
    tapes = [np.asarray(p.D, dtype=float) for p in evals]

    def inputs(method):
        return [r[method]["actions"] for r in rows], [r[method]["paid_cost"] for r in rows]

    a, pa = inputs(VA)
    projections = {}
    for name in inference.PRIMARY_COMPARATORS:
        c, pc = inputs(BEST_VA if name == "BestDevRule+VA" else name)
        plan = inference.paired_contrast_and_planning_variance(a, c, pa, pc, tapes, F)
        path = inference.project_precision_grid(plan, F, k_sum)
        root_variance = plan["optimization_roots"] * len(rows)
        eval_variance = float(np.dot(plan["evaluation_by_network"], plan["evaluation_counts"]))
        grid = []
        for r, n in product(inference.ROOT_GRID, inference.EVALUATION_GRID):
            opt, scoring = root_variance / r, eval_variance / n
            point = dict(optimization_roots=opt, evaluation_blocks=scoring, V_plan=opt + scoring)
            grid.append(dict(R=r, N=n, **point, **inference.check_precision_target(point, F, k_sum)))
        projections[name] = dict(
            F=F, k_size_sum=k_sum, target=path[0]["target"], path=path, grid=grid,
            q_bar=plan["q_bar"].tolist(), delta_hat=plan["delta_hat"],
            optimization_roots=plan["optimization_roots"], evaluation_blocks=plan["evaluation_blocks"],
            V_plan=plan["V_plan"], evaluation_counts=plan["evaluation_counts"], R_dev=len(rows),
        )
    return projections


def precision_plan(folds):
    """Check a single allocation against every contrast on both pseudo-portfolios."""
    names = inference.PRIMARY_COMPARATORS
    if len(folds) != 2 or any(set(fold) != set(names) for fold in folds):
        raise ValueError("Require both development folds and all primary contrasts")
    roots, sizes = inference.ROOT_GRID, inference.EVALUATION_GRID
    grids = {(i, name): {(p["R"], p["N"]): p for p in fold[name]["grid"]}
             for i, fold in enumerate(folds) for name in names}
    joint = {}
    for r, n in product(roots, sizes):
        cells = {key: grid[r, n] for key, grid in grids.items()}
        passed = {name: all(cells[i, name]["meets_target"] for i in range(2)) for name in names}
        # The two tranches may have different cost targets. Compare relative widths.
        worst = max(cells, key=lambda key: cells[key]["half_width"] / cells[key]["target"])
        point = cells[worst]
        joint[r, n] = dict(
            R=r, N=n, passed=passed, meets_target=all(passed.values()),
            worst_fold=worst[0], worst_contrast=worst[1],
            worst_ratio=point["half_width"] / point["target"],
            dominant_component=point["dominant_component"],
            physical_pairs=80 * evidence.TOTAL_CAP * r + 96 * n,
        )
    path = []
    i = j = 0
    while True:
        point = joint[roots[i], sizes[j]]
        path.append(point)
        more_r, more_n = i + 1 < len(roots), j + 1 < len(sizes)
        if point["meets_target"] or not (more_r or more_n):
            break
        if more_r and (point["dominant_component"] == "optimization_roots" or not more_n):
            i += 1
        else:
            j += 1
    smallest = min((p for p in joint.values() if p["meets_target"]),
                   key=lambda p: p["physical_pairs"], default=None)
    choice = smallest or path[-1]
    return dict(folds=folds, R_opt=choice["R"], N_eval=choice["N"], path=path,
                smallest_feasible=smallest, passed=choice["passed"],
                feasible=smallest is not None, descriptive_only=smallest is None)


def _evaluation_audit(eval_prefixes, split, freeze):
    """Audit each oriented site once, independently of the number of deployments."""
    audit, ledger = {}, {}
    for code, tapes in eval_prefixes.items():
        projection = project_library((p.context for p in tapes), code, "S_dev")
        for p, eligible in zip(tapes, projection.eligibility_mask, strict=True):
            key = f"{p.context.instance_id}|{code}"
            n = len(p.D)
            if (p.stream != "eval" or not p.context.instance_id.startswith(split + "_")
                    or p.intervention != code or p.root_id is not None or key in ledger
                    or n < 2 or (split == "confirm" and n != freeze["N_eval"])):
                raise ValueError("Expected unique, independent, complete evaluation tapes")
            if not eligible and any(p.D):
                raise ValueError("The structural priority tie failed on evaluation")
            sd = math.sqrt(variance(p.D))
            ledger[key] = dict(
                npz_sha256=p.header["npz_sha256"], header_sha256=digest(p.header),
                paired_blocks=n, physical_trajectories=2 * n, structural_tie=not eligible,
                sim_cpu_seconds=math.fsum(p.data["sim_cpu_s"]),
                sim_wall_seconds=math.fsum(p.data["sim_wall_s"]),
                mean_D=float(mean(p.D)), sd_D=sd, zero_variance_D=not sd,
                lemma3_D_scale=max(map(abs, p.original.D)) / sd if sd else None,
                lemma3a_D_scale=max(map(abs, p.bounds.D)) / sd if sd else None,
            )
            if eligible:
                directions = inference.adjudicate_patches(
                    p.data["c_keep"], p.data["c_change"], p.b0, p.bounds,
                    total_two_sided_intervals=160,
                )
                for sign, result in directions.items():
                    lo = p.bounds.Z_plus[0] if sign == 1 else p.bounds.Z_minus[0]
                    sigma = math.sqrt(variance(-sign * d - (k + p.b0) / 100
                                               for d, (k, _) in zip(p.D, p.pairs)))
                    audit[f"{key}|{sign}"] = dict(
                        **result, sd_Z=sigma, zero_variance_Z=not sigma,
                        lower_support_scale=-lo / sigma if sigma else None,
                    )
    if split == "confirm" and (len(ledger) != 96 or len(audit) != 160):
        raise ValueError("Incomplete confirmation evaluation or patch family")
    return audit, ledger


def _patch_summary(records, sites, audit):
    patches, decisions = {}, Counter()
    for root, row in enumerate(records):
        patches[root] = []
        for site, status, action, fallback in zip(
                sites, row["stopping_reasons"], row["actions"], row["fallback_actions"], strict=True):
            decisions[status] += 1
            if status.startswith("PATCHED") or status == "DETERMINISTIC_CERTIFIED":
                if action != 1 - fallback:
                    raise ValueError("Patch disagrees with locked fallback")
                patches[root].append(f"{site}|{2 * fallback - 1}")
    summary = inference.summarize_patch_accounting(
        audit, patches, retained=decisions["EARLY_RETAIN"] + decisions["CAP_RETAIN"],
        declined=sum(decisions[k] for k in
                     ("SCREEN_SKIP", "IMPOSSIBLE_SKIP", "BELOW_FIRST_LOOK", "SKIP_OVERRIDE")),
    )
    for flag in ("sign_error", "submaterial_gain"):
        summary[flag] = sum(audit[k][flag] for keys in patches.values() for k in keys)
    for label in ("SUPPORTED", "CONTRADICTED", "UNRESOLVED"):
        for key in ("unique_site_counts", "root_patch_counts"):
            summary[key].setdefault(label, 0)
    return dict(**summary, patches_by_root=patches, stopping_reasons=decisions)


def _score_cell(scenario, rows, tapes, audit):
    """Compute costs from the centered tapes only after the action ledger has closed."""
    h = tapes[0].context.network.horizon
    F = scenario.H_deploy / h
    reference = inference.reference_block_prices()
    cpu_price = 1000 * reference.c_star * scenario.price_scale / inference.TAU_STAR_MS
    prices = np.array([reference.c_j[p.context.scale] * scenario.price_scale for p in tapes])
    keep = np.array([float(mean(p.data["c_keep"])) for p in tapes])
    b0 = np.array([float(p.b0) for p in tapes])
    d = np.array([float(mean(p.D)) for p in tapes])
    sites = [f"{p.context.instance_id}|{scenario.intervention}" for p in tapes]
    inputs, table = {}, {}
    for name in rows[0]:
        records = [r[name] for r in rows]
        actions = np.array([r["actions"] for r in records])
        counts = np.array([r["paid_blocks"] for r in records])
        losses = inference.portfolio_loss(actions, counts, prices, keep, b0, d, F)
        charges = np.array([r["paid_cost"] for r in records])
        if any(paid != math.fsum(ns * prices) for paid, ns in zip(charges, counts)):
            raise ValueError("Locked charges disagree with the price schedule")
        inputs[name] = actions, charges
        means = {"mean_" + key: float(np.mean([sum(r[key]) for r in records]))
                 for key in ("paid_blocks", "fit_blocks", "physical_trajectories",
                             "batch_overshoot", "unspent_allowance")}
        means.update({"mean_" + key: float(np.mean([r[key] for r in records]))
                      for key in ("sim_cpu_seconds", "algo_cpu_seconds", "ledger_cpu_seconds",
                                  "sim_wall_seconds", "algo_wall_seconds", "ledger_wall_seconds")})
        total, paid = float(losses.mean()), float(charges.mean())
        savings = float(actions.mean(axis=0) @ d)
        # Hold the price schedule fixed and add algorithm CPU. The second
        # sensitivity reprices both components at their actual measured times.
        table[name] = dict(
            **means, mean_total_cost=total, mean_paid_cost=paid, mean_operating_cost=total - paid,
            mean_window_savings=savings, formal_fwer_guarantee=records[0]["formal_fwer_guarantee"],
            mean_all_in_cost=total + cpu_price * means["mean_algo_cpu_seconds"],
            mean_measured_cpu_cost=total - paid + cpu_price * (
                means["mean_sim_cpu_seconds"] + means["mean_algo_cpu_seconds"]),
            breakeven_H_vs_incumbent=inference.breakeven_exposure_H(paid, savings, h),
            patch_accounting=_patch_summary(records, sites, audit),
        )
        if len(tapes) == 32:
            by_site = prices * counts + F * (keep + b0 - actions * d)
            table[name]["tranche_mean_costs"] = [
                float(part.sum(axis=1).mean()) for part in np.hsplit(by_site, 2)]
    va = table[VA]
    for result in table.values():
        result["breakeven_H_VA_minus_method"] = inference.breakeven_exposure_H(
            va["mean_paid_cost"] - result["mean_paid_cost"],
            va["mean_window_savings"] - result["mean_window_savings"], h,
        )
    same = sum(r[_CERTIFIED]["actions"] == r["FitOnly"]["actions"]
               and r[_CERTIFIED]["paid_blocks"] == r["FitOnly"]["paid_blocks"] for r in rows)
    return dict(scenario=asdict(scenario), F=F, roots=len(rows), cpu_price_per_second=cpu_price,
                certified_equals_fit_only_roots=same, methods=table), inputs


def _economic_draws(tapes, roots, reps):
    """Use identical root and block indices for centered costs and D.

    The inference engine draws indices solely from the namespace, family ID
    and tape lengths. Resetting it with the same shapes retains each CRN pair.
    Root frequencies avoid creating a replicate-by-root-by-site tensor.
    """
    code = tapes[0].intervention
    family = "primary" if code == "B" else code
    bank = inference.draw_bootstrap_bank(
        roots, [p.D for p in tapes], reps=reps, contrast_id=family)
    keep = inference.draw_bootstrap_bank(
        roots, [p.data["c_keep"] for p in tapes], reps=reps, contrast_id=family)
    if not np.array_equal(bank.roots, keep.roots):
        raise ArithmeticError("Unpaired economic bootstrap")
    base = (keep.eval_means + [float(p.b0) for p in tapes]).sum(axis=1)
    weights = np.zeros((reps, roots))
    np.add.at(weights, (np.arange(reps)[:, None], bank.roots), 1)
    weights /= roots
    return bank, base, weights


def _economic_intervals(cell, inputs, draws):
    """Nominal descriptive cost and VA comparisons for every arm."""
    bank, base, weights = draws
    F = cell["F"]
    costs = {}
    for name, (actions, paid) in inputs.items():
        savings = np.einsum("ij,ij->i", weights @ actions, bank.eval_means)
        costs[name] = weights @ paid + F * (base - savings)
    for name, values in costs.items():
        row = cell["methods"][name]
        row["nominal_cost_ci"] = np.quantile(values, (0.025, 0.975)).tolist()
        row["nominal_VA_minus_method_ci"] = np.quantile(
            costs[VA] - values, (0.025, 0.975)).tolist()


def _reference_contrasts(inputs, tapes, F, precision, bank, split):
    """Use the very same crossed draws for the primary and descriptive comparisons."""
    contrasts = [np.asarray(p.D, dtype=float) for p in tapes]
    passed = precision["passed"]
    families = {}
    for policy in ("VA", "Certified", "EB-CS"):
        a, pa = inputs[f"SharedRule-Inspect-{policy}"]
        results = {}
        for name in ("BestDevRule", "FitOnly", f"BestDevRule-Inspect-{policy}"):
            c, pc = inputs[name]
            key = name.replace("-Inspect-", "+")
            result = inference.crossed_paired_bootstrap(
                a, c, pa, pc, contrasts, F, reps=len(bank.roots), bootstrap_bank=bank,
            )
            if policy == "VA":
                result["dev_precision_passed"] = passed[key]
                result["claim_supported"] = bool(
                    split == "confirm" and not precision["descriptive_only"] and passed[key]
                    and result["simultaneous_ci"][1] < 0)
            results[key] = result
        families[policy] = results
    primary = families.pop("VA")
    return dict(contrasts=primary, formal_fwer_guarantee=False,
                descriptive_only=split != "confirm" or precision["descriptive_only"],
                combined_claim_supported=all(r["claim_supported"] for r in primary.values())), families


def _report_markdown(report):
    lines = [
        f"# Study 2 {report['split']} results", "",
        "## Reference portfolio", "",
        "Negative contrasts favor shared-rule VA. Bootstrap intervals are approximate. "
        "VA has no formal FWER guarantee. Only confirmation can support a claim.", "",
        "| VA minus | Cost difference | Nominal 95% CI | Simultaneous CI | Precision passed |",
        "|---|---:|---:|---:|---|",
    ]
    for name, row in report["primary"]["contrasts"].items():
        intervals = [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in
                     (row["nominal_ci"], row["simultaneous_ci"])]
        lines.append(f"| {name} | {row['delta_hat']:.3f} | {intervals[0]} | {intervals[1]} "
                     f"| {row['dev_precision_passed']} |")
    lines.extend(["", "The combined economic claim is " + (
        "supported." if report["primary"]["combined_claim_supported"] else "unsupported."),
        "", "## Portfolio costs", "",
        "Each intervention stands alone. Costs and charged pairs are means over matched roots. "
        "All-in cost adds algorithm CPU at the normalized price. Patch counts include repeated "
        "deployments. Unresolved actions remain in the economic scores.", ""])
    for key, cell in report["cells"].items():
        lines.extend([f"### {key}", "",
                      "| Method | Total | All-in | Pairs | Supported | Contradicted | Unresolved |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for name, row in cell["methods"].items():
            counts = row["patch_accounting"]["root_patch_counts"]
            lines.append(f"| {name} | {row['mean_total_cost']:.3f} | {row['mean_all_in_cost']:.3f} "
                         f"| {row['mean_paid_blocks']:.2f} | {counts['SUPPORTED']} "
                         f"| {counts['CONTRADICTED']} | {counts['UNRESOLVED']} |")
        lines.append("")
    return "\n".join(lines)


def _analyze(output_dir, scenarios, load_rows, eval_prefixes, freeze, decision, *,
             reps=50_000, split="confirm"):
    """Score a verified decision manifest with a separate dev-only miniature mode."""
    if split not in ("dev", "confirm") or (split == "confirm" and reps != 50_000):
        raise ValueError("Use the frozen 50,000 draws for confirmation")
    audit, ledger = _evaluation_audit(eval_prefixes, split, freeze)
    report = dict(split=split, commit_sha=freeze["commit_sha"],
                  dev_freeze_digest=freeze["dev_freeze_digest"],
                  decision_digest=decision["decision_digest"], bootstrap_reps=reps,
                  adjudications=audit, evaluation_ledger=ledger, cells={})
    current_code = None
    for scenario in scenarios:
        rows = load_rows(scenario)
        if (len(rows) < 2 or (split == "confirm" and len(rows) != freeze["R_opt"])
                or any(r.keys() != rows[0].keys() for r in rows)
                or scenario.key in report["cells"]):
            raise ValueError("Incomplete matched deployments or duplicate cell")
        tapes = eval_prefixes[scenario.intervention]
        cell, inputs = _score_cell(scenario, rows, tapes, audit)
        if current_code != scenario.intervention:
            current_code = scenario.intervention
            draws = _economic_draws(tapes, len(rows), reps)
        _economic_intervals(cell, inputs, draws)
        report["cells"][scenario.key] = cell
        if scenario.key == PRIMARY and scenario.price_scale == 1:
            report["primary"], report["descriptive"] = _reference_contrasts(
                inputs, tapes, cell["F"], freeze["precision"], draws[0], split)
    if "primary" not in report:
        raise ValueError("Missing the B reference cell")
    directory = Path(output_dir)
    stem = directory / f"study2_{split}_report"
    save_json(stem.with_suffix(".json"), report)
    atomic_write(stem.with_suffix(".md"), _report_markdown(report).encode())
    manifest = dict(
        split=split, commit_sha=freeze["commit_sha"], dev_freeze_digest=freeze["dev_freeze_digest"],
        decision_digest=decision["decision_digest"], bootstrap_namespace=inference.BOOTSTRAP_NAMESPACE,
        source_sha256=source_digest(), law=LAW_VERSION, numpy_version=np.__version__,
        seed_namespaces=[k for k, (group, _) in NAMESPACES.items() if group == split],
        bootstrap_reps=reps, evaluation_ledger_sha256=digest(ledger),
        physical_optimization_totals=decision["physical_ledger"],
        planned_physical_pairs=freeze["planned_physical_pairs"],
        offline_development_totals=freeze["offline_ledger"],
        physical_evaluation_totals={k: math.fsum(v[k] for v in ledger.values())
                                    for k in ("sim_cpu_seconds", "sim_wall_seconds",
                                              "paired_blocks", "physical_trajectories")},
        eval_npz_sha256={k: v["npz_sha256"] for k, v in ledger.items()},
        archive_sha256={path.name: file_digest(path) for path in
                        (stem.with_suffix(".json"), stem.with_suffix(".md"))},
    )
    save_json(directory / "study2_provenance_manifest.json", manifest)
    return report
