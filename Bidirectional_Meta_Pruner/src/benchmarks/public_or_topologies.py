"""Recurring strong-forcing FC-MCNF instances from the pinned public networks.

Canad retains the native economics, with complete recourse added. SNDlib is
a directed fixed-charge adaptation, not a reproduction of its modular design
problem. Seed zero returns the nominal data for both. Sioux Falls follows
the sealed generator's random streams for every seed, including zero.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .optionc_loose_lp_families import MCNFInstance
except ModuleNotFoundError as exc:
    if exc.name != "highspy":
        raise

    # The sealed module imports highspy even for its data class. Keep the
    # same value interface for generation in a standalone SCIP environment.
    @dataclass(frozen=True)
    class MCNFInstance:
        instance_id: str
        seed: int
        n_nodes: int
        n_arcs: int
        n_comm: int
        arc_u: np.ndarray
        arc_v: np.ndarray
        fixed_cost: np.ndarray
        var_cost: np.ndarray
        arc_cap: np.ndarray
        comm_o: np.ndarray
        comm_d: np.ndarray
        comm_dem: np.ndarray
        outsource_penalty: float

        @property
        def n_bin(self) -> int:
            return self.n_arcs


RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "public_or_raw"
MANIFEST_SHA256 = "67ac8005c1554fd1001e79b22454672bdd31e3c4498e998029bbdee0f0df3327"


def _manifest() -> dict:
    raw = (RAW_DIR / "RAW_SOURCES_MANIFEST.json").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("SHA256 mismatch for RAW_SOURCES_MANIFEST.json")
    return json.loads(raw)


def _verified_bytes(entry: dict) -> bytes:
    path = RAW_DIR / entry["file"]
    raw = path.read_bytes()
    if len(raw) != entry["bytes"] or sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"Size or SHA256 mismatch for {path.name}")
    return raw


def verify_raw_manifest() -> dict:
    """Recheck the pinned roster and every member on disk, returning the manifest."""
    manifest = _manifest()
    for entry in manifest.values():
        _verified_bytes(entry)
    return manifest


def _family_name(prefix: str, name: str) -> str:
    family = prefix + name.removeprefix(prefix)
    if family not in PUBLIC_TOPOLOGY_REGISTRY:
        raise ValueError(f"Unknown public network {name!r}")
    return family


@dataclass(frozen=True)
class _Network:
    n_nodes: int
    arcs: list[tuple[int, int]]
    pairs: list[tuple[int, int]]

    def route(self, demand: np.ndarray) -> np.ndarray:
        """Check strong connectivity and load one minimum-hop path per OD.

        BFS breaks shortest-path ties by arc order (sorted for SNDlib).
        """
        if len(set(self.arcs)) != len(self.arcs):
            raise ValueError("Parallel directed arcs")
        out = [[] for _ in range(self.n_nodes)]
        for u, v in self.arcs + self.pairs:
            if not (0 <= u < self.n_nodes and 0 <= v < self.n_nodes and u != v):
                raise ValueError(f"Invalid endpoints {(u, v)}")
        for e, (u, v) in enumerate(self.arcs):
            out[u].append((e, v))
        load = np.zeros(len(self.arcs))
        for source in range(self.n_nodes):
            parent = {source: -1}
            queue = deque([source])
            while queue:
                for e, v in out[queue.popleft()]:
                    if v not in parent:
                        parent[v] = e
                        queue.append(v)
            if len(parent) != self.n_nodes:
                raise ValueError("Network is not strongly connected")
            for (o, d), amount in zip(self.pairs, demand, strict=True):
                if o == source:
                    while d != o:
                        e = parent[d]
                        load[e] += amount
                        d = self.arcs[e][0]
        return load

    def instance(self, family, seed, fixed, var, cap, dem) -> MCNFInstance:
        u, v = np.asarray(self.arcs, dtype=np.int32).T
        o, d = np.asarray(self.pairs, dtype=np.int32).T
        return MCNFInstance(f"{family}_s{seed}", seed, self.n_nodes, len(u), len(o),
                            u, v, fixed, var, cap, o, d, dem, _penalty(fixed, var, cap, dem))


def _penalty(fixed, var, cap, dem) -> float:
    for values in (fixed, var, cap, dem):
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError("Costs, capacities and demands must be finite and positive")
    price = float(var.max() * 12.0 + fixed.max() / max(dem.min(), 1.0) * 2.5)
    if not np.isfinite(price):
        raise ValueError("Invalid outsourcing penalty")
    return price


def _perturb(base: MCNFInstance, seed: int, demand_sigma: float,
             cost_jitter: float, cap_jitter: float) -> MCNFInstance:
    if not (np.isfinite(demand_sigma) and demand_sigma >= 0 and
            0 <= cost_jitter < 1 and 0 <= cap_jitter < 1):
        raise ValueError("Expected finite sigma >= 0 and jitter in [0, 1)")
    if seed == 0:
        return base
    rng = np.random.default_rng(seed)
    dem = base.comm_dem * rng.lognormal(0., demand_sigma, base.n_comm)
    var = base.var_cost * rng.uniform(1 - cost_jitter, 1 + cost_jitter, base.n_arcs)
    fixed = base.fixed_cost * rng.uniform(1 - cost_jitter, 1 + cost_jitter, base.n_arcs)
    cap = base.arc_cap * rng.uniform(1 - cap_jitter, 1 + cap_jitter, base.n_arcs)
    return replace(base, instance_id=f"{base.instance_id.removesuffix('_s0')}_s{seed}",
                   seed=seed, fixed_cost=fixed, var_cost=var, arc_cap=cap, comm_dem=dem,
                   outsource_penalty=_penalty(fixed, var, cap, dem))


def load_canad_base(name: str) -> MCNFInstance:
    """Read a nominal MULTIGEN .dow in file order, accepting e.g. r02.1 or canad_r02.1."""
    family = _family_name("canad_", name)
    header, counts, *rows = _verified_bytes(_manifest()[family]).decode("ascii").splitlines()
    n, e, k = map(int, counts.split())
    if header.strip() != "MULTIGEN.DAT:" or len(rows) != e + k:
        raise ValueError(f"Invalid MULTIGEN header or counts in {family}")
    arcs = []
    fixed, var, cap = np.empty((3, e))
    for i, row in enumerate(rows[:e]):
        u, v, var[i], cap[i], fixed[i], _, _ = map(int, row.split())
        arcs.append((u - 1, v - 1))
    pairs = []
    dem = np.empty(k)
    for i, row in enumerate(rows[e:]):
        o, d, dem[i] = map(int, row.split())
        pairs.append((o - 1, d - 1))
    network = _Network(n, arcs, pairs)
    network.route(dem)
    return network.instance(family, 0, fixed, var, cap, dem)


def generate_canad_instance(name: str, seed: int, demand_sigma: float = 0.25,
                            cost_jitter: float = 0.08, cap_jitter: float = 0.05) -> MCNFInstance:
    return _perturb(load_canad_base(name), seed, demand_sigma, cost_jitter, cap_jitter)


def _section(lines: list[str], name: str):
    """The pinned 1.0 files have one record per line and standalone section closers."""
    start = lines.index(name + " (") + 1
    for line in lines[start:lines.index(")", start)]:
        if line and not line.startswith("#"):
            yield line.split()


def load_sndlib_base(name: str, max_k: int = 36) -> MCNFInstance:
    """Convert native SNDlib data to a nominal directed FC-MCNF.

    Each direction buys one upper-middle module, paying its price plus setup
    and installed cost. Installed plus module capacities give relative sizes.
    Scale these to three times the mean directed load (total retained demand
    times demand-weighted mean hops divided by E). For concentrated OD cuts,
    provide at least 1.75 times the busier direction's nominal shortest-path
    load. Even with 5% capacity loss, this covers all OD multipliers up to
    exp(2 * 0.25), two standard deviations on the default log-demand scale.

    Use native positive routing prices. For zero prices, use a per-hop charge
    split equally between a constant and relative Euclidean link length in
    the supplied coordinate system. At mean length one mean demand covers
    a median fixed charge. This keeps the tradeoff independent of currency
    and demand units. Path restrictions and modular expansion are omitted.
    """
    if max_k < 1:
        raise ValueError("max_k must be positive")
    family = _family_name("sndlib_", name)
    raw = _verified_bytes(_manifest()[family]).decode("ascii")
    lines = [line.strip() for line in raw.splitlines()]
    nodes, coords = {}, []
    for node, _, x, y, _ in _section(lines, "NODES"):
        nodes[node] = len(nodes)
        coords.append((float(x), float(y)))

    links = {}
    for row in _section(lines, "LINKS"):
        u, v = nodes[row[2]], nodes[row[3]]
        installed, sunk, routing, setup = map(float, row[5:9])
        modules = np.asarray(row[10:-1], dtype=float).reshape(-1, 2)
        capacity, price = modules[len(modules) // 2]
        economics = (installed + capacity, sunk + setup + price, routing)
        # ta1 has four pairs of identical parallel links. Only merge equals.
        for arc in ((u, v), (v, u)):
            if links.setdefault(arc, economics) != economics:
                raise ValueError(f"Conflicting parallel links in {family} at {arc}")

    # Distinct demand IDs may have the same OD, notably in ta1.
    demands = [(nodes[r[2]], nodes[r[3]], float(r[6])) for r in _section(lines, "DEMANDS")]
    if len(demands) > max_k:
        demands.sort(key=lambda d: (-d[2], d[0], d[1]))
        demands = demands[:max_k]
    arcs = sorted(links)
    network = _Network(len(nodes), arcs, [(u, v) for u, v, _ in demands])
    dem = np.array([d for _, _, d in demands])
    size, fixed, routing = np.array([links[arc] for arc in arcs]).T
    load = network.route(dem)
    index = {arc: e for e, arc in enumerate(arcs)}
    reverse = [index[v, u] for u, v in arcs]
    cap = np.maximum(3.0 * load.mean() * size / size.mean(),
                     1.75 * np.maximum(load, load[reverse]))
    xy = np.asarray(coords)
    u, v = np.asarray(arcs).T
    length = np.linalg.norm(xy[u] - xy[v], axis=1)
    proxy = np.median(fixed) / dem.mean() * (0.5 + 0.5 * length / length.mean())
    var = np.where(routing > 0, routing, proxy)
    return network.instance(family, 0, fixed, var, cap, dem)


def generate_sndlib_instance(name: str, seed: int, max_k: int = 36, demand_sigma: float = 0.25,
                             cost_jitter: float = 0.08, cap_jitter: float = 0.05) -> MCNFInstance:
    return _perturb(load_sndlib_base(name, max_k), seed, demand_sigma, cost_jitter, cap_jitter)


def load_siouxfalls_instance(seed: int, mode: str = "hop_scaled") -> MCNFInstance:
    """Reproduce postseal_external._instance or adjust mean capacity before rounding."""
    if mode not in ("original", "hop_scaled"):
        raise ValueError(f"Unknown Sioux Falls mode {mode!r}")
    links = json.loads(_verified_bytes(_manifest()["siouxfalls"]))
    arcs = [(u, v) for u, v, _ in links]
    lengths = np.array([d for _, _, d in links])
    n, e, k = 24, len(arcs), 26
    topo = np.random.default_rng(779476)
    rng = np.random.default_rng(seed)
    pairs = []
    while len(pairs) < k:
        o, d = int(topo.integers(n)), int(topo.integers(n))
        if o != d and (o, d) not in pairs:
            pairs.append((o, d))
    network = _Network(n, arcs, pairs)
    mean_hops = network.route(np.ones(k)).sum() / k
    dem = np.round(topo.uniform(12., 35., k) * rng.lognormal(0., .28, k), 2)
    mean_cap = dem.sum() * 2.4 / (e * .35)
    if mode == "hop_scaled":
        mean_cap *= mean_hops
    cap = np.round(topo.uniform(.65, 1.45, e) * mean_cap * rng.uniform(.92, 1.08, e), 2)
    var = np.round((.8 + .55 * lengths) * rng.uniform(.88, 1.12, e), 3)
    fixed = np.round(12. * var * (cap / 2.2) * rng.uniform(.85, 1.15, e), 2)
    family = "sioux" if mode == "original" else "siouxfalls_hop_scaled"
    return network.instance(family, seed, fixed, var, cap, dem)


PUBLIC_TOPOLOGY_REGISTRY = {
    name: partial(generate_canad_instance if name.startswith("canad_") else generate_sndlib_instance, name)
    for name in _manifest() if name != "siouxfalls"
}
PUBLIC_TOPOLOGY_REGISTRY.update({
    "siouxfalls_original": partial(load_siouxfalls_instance, mode="original"),
    "siouxfalls_hop_scaled": partial(load_siouxfalls_instance, mode="hop_scaled"),
})


def list_public_topologies() -> list[str]:
    return list(PUBLIC_TOPOLOGY_REGISTRY)


def generate_public_mcnf_instance(family: str, seed: int) -> MCNFInstance:
    if family not in PUBLIC_TOPOLOGY_REGISTRY:
        raise ValueError(f"Unknown public topology {family!r}")
    return PUBLIC_TOPOLOGY_REGISTRY[family](seed)


def topology_metadata(family: str) -> dict:
    """Return source provenance and dimensions at the registry's default K."""
    base = generate_public_mcnf_instance(family, 0)
    key = "siouxfalls" if family.startswith("siouxfalls_") else family
    return dict(_manifest()[key], family=family, n_nodes=base.n_nodes,
                n_arcs=base.n_arcs, n_comm=base.n_comm)
