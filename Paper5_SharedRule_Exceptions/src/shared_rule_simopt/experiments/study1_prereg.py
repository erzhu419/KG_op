"""Locked Study 1 cells, sealed scoring worlds and paired observation channels.

Only PublicDesign and a fresh ObservationTape per method belong at the policy
boundary. Keep the cell, SeedChannel and World with the runner and scorer.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import InitVar, dataclass, field
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, product
from operator import index
from random import Random

import numpy as np


DELTA = Q(1, 5)
ALPHA_F = Q(1, 20)
CELL_DIGEST = "911ad42d0a54f2649f8c5cc9e8e5ce35866704e505f09069a1e52e29cfc8fc98"
DEV_NAMESPACE = "P5-S1-dev-v1"
DRY_NAMESPACE = "P5-S1-dry-v1"
EVAL_NAMESPACE = "P5-S1-eval-2c127815-v1"
BOOTSTRAP_NAMESPACE = "P5-S1-bootstrap-v1"


def generate_study1_cells() -> list[dict]:
    """Section 9 in canonical order, with the printed invariants asserted."""
    rows=[]
    def add(panel,n,**fields):
        rows.append(dict(panel=panel, roots=n,**fields))
    def scalar(P,n,m,k,L,r,t,x,law='binary',**kw):
        add(P,n,M=m,K=k,geometry='opposite' if L==2*m else 'walsh'+str(L),eta=str(Q(L,2*m)),r=r,flips=t,x=str(Q(x)),y=str(Q(x)*r/(m*m)),noise=law,**kw)
    for m in (16,32,64,128):
        for x,t in product((1,32,m*m//4,m*m,4*m*m,m**3),(0,1)):
            scalar('A',2048 if x==m**3 else 512,m,2,2*m,1,t,x)
    for m,k,L,r in [(32,4,32,1),(64,4,64,1),(64,16,64,1),(64,16,32,1),(64,16,64,3),(128,16,128,6)]:
        for y,t in product((Q(1,4),Q(1),Q(4)),(0,r)):
            scalar('B',512,m,k,L,r,t,y*m*m/r)
    for law,x,t in product(('pair28','pair52','pair76','ampHalf','hetero'),(4*64**2,64**3),(0,1)):
        scalar('C',512,64,2,128,1,t,x,law)
    for y,t in product((Q(63,64),Q(65,64)),(0,1)):
        scalar('D',512,64,2,128,1,t,y*64**2)
    for x,t in product((4*64**2,64**3),(8,32)):
        scalar('D',512,64,2,128,1,t,x)
    for t in (0,1):
        scalar('D',512,64,2,128,1,t,64**3,'unequal')
        scalar('D',512,64,2,2,0,t,64**2,'near')
    for p,delta in product(('3/2','32','48'),('1/20','1/200','1/10000','1/100000000')):
        add('E',1024,M=32,price=p,error=delta)
    for m,g in product((32,64,128),('1/5','1/2')):
        for t in ('clean','inside'):
            scalar('F',512,m,2,2*m,1,int(t!='clean'),m**3,cover='full',placement=t,gamma=g)
    for g,t in product(('1/5','1/2'),('clean','inside','outside')):
        scalar('F',512,64,2,128,1,int(t!='clean'),64**3,cover='partial',placement=t,gamma=g)
    for test in ('fair','child','select','clip'):
        add('G',8192,test=test)
    for i,row in enumerate(rows):row['id']='P5-%03d'%(i+1)
    assert len(rows)==150 and len(set(str({k:v for k,v in r.items() if k!='id'}) for r in rows))==150
    blob=json.dumps(rows,sort_keys=True,separators=(',',':')).encode()
    assert Counter(r["panel"] for r in rows) == dict(A=48, B=36, C=20, D=12, E=12, F=18, G=4)
    assert sum(r["roots"] for r in rows) == 125_952
    assert hashlib.sha256(blob).hexdigest() == CELL_DIGEST
    return rows


@dataclass(frozen=True, slots=True)
class SeedChannel:
    """Root-local SHA-256 keys. Fields are canonical JSON with 8-byte big-endian lengths."""

    namespace: str
    cell_id: str
    root_id: int
    unlock_eval: InitVar[bool] = field(default=False, kw_only=True)

    def __post_init__(self, unlock_eval: bool) -> None:
        if self.namespace not in (DEV_NAMESPACE, DRY_NAMESPACE, EVAL_NAMESPACE, BOOTSTRAP_NAMESPACE):
            raise ValueError("Unknown Study 1 seed namespace")
        if self.namespace == EVAL_NAMESPACE and unlock_eval is not True:
            raise ValueError("Evaluation namespace is locked")
        if not isinstance(self.cell_id, str) or not self.cell_id:
            raise ValueError("Require a cell ID")
        if type(self.root_id) is not int or self.root_id < 0:
            raise ValueError("Require a nonnegative integer root ID")

    def _prefix(self, *keys):
        h = hashlib.sha256()
        for value in (self.namespace, self.cell_id, self.root_id, *keys):
            data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            h.update(len(data).to_bytes(8, "big"))
            h.update(data)
        return h

    def _seed(self, *keys) -> int:
        return int.from_bytes(self._prefix(*keys).digest(), "big")

    def rng(self, *keys) -> np.random.Generator:
        return np.random.Generator(np.random.PCG64(self._seed(*keys)))

    def world(self) -> np.random.Generator:
        return self.rng("world")

    def mask(self) -> np.random.Generator:
        return self.rng("mask")

    def permutation(self) -> np.random.Generator:
        return self.rng("permutation")

    def scalar(self, context: int, visit: int, stage: str = "scalar") -> np.random.Generator:
        return self.rng("scalar", stage, index(context), index(visit))

    def joint(self, draw: int) -> np.random.Generator:
        return self.rng("joint", index(draw))

    def group_probe(self, pattern_digest: str, set_key, visit: int) -> np.random.Generator:
        return self.rng("group_probe", pattern_digest, tuple(sorted(map(index, set_key))), index(visit))

    def solver_private(self, method: str) -> Random:
        return Random(self._seed("solver_private", method))

    private = solver_private


Pattern = tuple[int, ...]


@lru_cache(maxsize=None)
def _library(m: int, k: int, geometry: str) -> tuple[Pattern, ...]:
    if geometry == "opposite":
        return ((1,) * m, (-1,) * m)
    length = int(geometry.removeprefix("walsh"))
    rows = tuple(tuple((-1)**((i & j).bit_count()) if j < length else 1
                       for j in range(m)) for i in range(k))
    distance = min(sum(a != b for a, b in zip(s, t)) for s, t in combinations(rows, 2))
    assert distance == length // 2
    return rows


def make_library(cell: dict) -> tuple[Pattern, ...]:
    """Return prototypes in original coordinate order, before public relabeling."""
    rows = _library(cell["M"], cell["K"], cell["geometry"])
    if not 0 <= cell["r"] < Q(cell["eta"]) * cell["M"] / 4:
        raise ValueError("Require integer 0 <= r < eta M / 4")
    return rows


def paired_probabilities(law: str, theta: int) -> dict[tuple[int, int], Q]:
    """Exact joint cost distribution. Only the difference of the costs is released."""
    nu = {"pair28": Q(28, 100), "pair52": Q(52, 100), "pair76": Q(76, 100)}[law]
    return {(1, 1): (1 - nu) / 2, (0, 0): (1 - nu) / 2,
            (1, 0): (nu + DELTA * theta) / 2, (0, 1): (nu - DELTA * theta) / 2}


def panel_g_data(test: str, rng: Random) -> tuple[int, ...]:
    """Fresh sign tape, or raw Z for clipping. Select reserves the first eight for exploration."""
    if test == "clip":
        return tuple(-99 if rng.randrange(100) == 0 else 1 for _ in range(256))
    n = {"fair": 7, "child": 128, "select": 8 + 512}[test]
    return tuple(2 * rng.getrandbits(1) - 1 for _ in range(n))


@dataclass(frozen=True, slots=True)
class PublicDesign:
    M: int
    prototypes: tuple[Pattern, ...] = ()
    r: int = 0
    x: Q = Q(0)
    cells: tuple[tuple[int, ...], ...] = ()
    gamma: Q | None = None
    price: Q | None = None
    error: Q | None = None


# A common denominator of 200 suffices for every scalar and group law, even
# the unequal-gap probabilities 21/40 and 27/40. NumPy samples integer tickets
# without rounding a probability or introducing modulo bias.
@lru_cache(maxsize=None)
def _tickets(law: str, sign: int, gap: Q, amplitude: Q) -> np.ndarray:
    if law.startswith("pair"):
        masses = ((a - b, p) for (a, b), p in paired_probabilities(law, sign).items())
    else:
        positive = (1 + sign * gap / amplitude) / 2
        masses = ((amplitude, positive), (-amplitude, 1 - positive))
    table = []
    for value, probability in masses:
        count = 200 * probability
        assert count.denominator == 1
        table.extend([float(value)] * int(count))
    assert len(table) == 200
    return np.asarray(table)


@lru_cache(maxsize=4096)
def _visit_field(visit: int) -> bytes:
    # Exact compact JSON representation of a nonnegative integer.
    field = str(visit).encode()
    return len(field).to_bytes(8, "big") + field


class _Stream:
    """Cache paired tickets, never unrequested visits.

    Use the SHA-256 key itself for a single discrete draw. Rejection on
    bytes avoids modulo bias and constructing a full PRNG for each ticket.
    The hash prefix ends just before the length-delimited visit field.
    """

    def __init__(self, prefix, table: np.ndarray):
        self.prefix = prefix
        self.table = table
        self.tickets = bytearray()

    def _ticket(self, visit: int) -> int:
        h = self.prefix.copy()
        h.update(_visit_field(visit))
        digest = h.digest()
        while True:
            for b in digest:
                if b < 200:
                    return b
            digest = hashlib.sha256(digest).digest()

    def one(self, visit: int) -> float:
        if visit == len(self.tickets):
            self.tickets.append(self._ticket(visit))
        return float(self.table[self.tickets[visit]])

    def batch(self, start: int, n: int) -> np.ndarray:
        self.tickets.extend(map(self._ticket, range(len(self.tickets), start + n)))
        # Fancy indexing detaches the result from the private tape.
        return self.table[np.frombuffer(self.tickets, dtype=np.uint8, count=n, offset=start)]


@dataclass(frozen=True, slots=True)
class World:
    """Private scoring and observation state. Public coordinates index theta, gaps and mask."""

    seed: SeedChannel
    public: PublicDesign
    theta: Pattern
    prototype_index: int | None
    mask: tuple[int, ...]
    permutation: tuple[int, ...]
    inverse: tuple[int, ...]
    gaps: tuple[Q, ...]
    amplitudes: tuple[Q, ...]
    law: str
    _scalars: dict = field(default_factory=dict, init=False, compare=False, repr=False)
    _groups: dict = field(default_factory=dict, init=False, compare=False, repr=False)
    _joint: list = field(default_factory=list, init=False, compare=False, repr=False)

    def terminal_loss(self, actions) -> Q:
        return self.public.x / self.public.M * sum(
            gap for a, t, gap in zip(actions, self.theta, self.gaps, strict=True) if a != t
        ) / DELTA

    def tape(self) -> ObservationTape:
        return ObservationTape(self)


def generate_world(cell: dict, seed: SeedChannel) -> World:
    """Draw a world independently of solver routing and apply one common permutation."""
    m = cell["M"]
    perm = tuple(map(int, seed.permutation().permutation(m)))
    inverse = tuple(map(int, np.argsort(perm)))
    gaps, amplitudes = (DELTA,) * m, (Q(1),) * m
    if cell["panel"] == "E":
        public = PublicDesign(m, price=Q(cell["price"]), error=Q(cell["error"]))
        signs = seed.world().choice((-1, 1), size=m)
        theta = tuple(int(signs[j]) for j in perm)
        return World(seed, public, theta, None, (), perm, inverse, gaps, amplitudes, "binary")

    original = make_library(cell)
    prototypes = tuple(tuple(row[j] for j in perm) for row in original)
    truth = int(seed.world().integers(len(prototypes)))
    law = cell["noise"]
    eligible = range(m)
    cells, gamma = (), None
    if cell["panel"] == "F":
        covered, width = (m, 4) if cell["cover"] == "full" else (48, 3)
        cells = tuple(inverse[j:j + width] for j in range(0, covered, width))
        gamma = Q(cell["gamma"])
        eligible = range(covered, m) if cell["placement"] == "outside" else range(covered)
    elif law == "near":
        eligible = [j for j in range(m) if original[0][j] == original[1][j]]
    elif law == "unequal":
        gaps = tuple(Q(7 if j % 2 else 1, 20) for j in perm)
    elif law in ("ampHalf", "hetero"):
        amplitudes = tuple(Q(1) if law == "hetero" and j % 2 else Q(1, 2) for j in perm)

    sampled = seed.mask().choice(eligible, size=cell["flips"], replace=False)
    mask = tuple(sorted(inverse[j] for j in sampled))
    theta = list(prototypes[truth])
    for j in mask:
        theta[j] *= -1
    public = PublicDesign(m, prototypes, cell["r"], Q(cell["x"]), cells, gamma)
    return World(seed, public, tuple(theta), truth, mask, perm, inverse, gaps, amplitudes, law)


class ObservationTape:
    """One method's paid observation callbacks. The counters are read-only snapshots."""

    __slots__ = ("scalar", "batch", "joint", "group_probe", "__visits", "__groups", "__draws")

    def __init__(self, world: World):
        design, seed = world.public, world.seed
        visits = self.__visits = {}
        groups = self.__groups = {}
        draws = self.__draws = [0]
        scalar_streams = world._scalars

        def scalar_stream(j, stage):
            if not 0 <= j < design.M or not isinstance(stage, str) or not stage:
                raise ValueError("Require a public coordinate and a stage")
            if stage not in visits:
                visits[stage] = [0] * design.M
            key = (stage, j)
            if key not in scalar_streams:
                table = _tickets(world.law, world.theta[j], world.gaps[j], world.amplitudes[j])
                scalar_streams[key] = _Stream(seed._prefix("scalar", stage, j), table)
            return visits[stage], scalar_streams[key]

        def scalar(j, stage="scalar"):
            j = index(j)
            counts, stream = scalar_stream(j, stage)
            value = stream.one(counts[j])
            counts[j] += 1
            return value

        def batch(j, n, stage="scalar"):
            j, n = index(j), index(n)
            if n < 0:
                raise ValueError("Require a nonnegative batch size")
            counts, stream = scalar_stream(j, stage)
            result = stream.batch(counts[j], n)
            counts[j] += n
            return result

        def joint():
            if design.price is None:
                raise ValueError("Joint observations require the vector menu")
            draw = draws[0]
            if draw == len(world._joint):
                tickets = seed.joint(draw).integers(5, size=design.M)
                threshold = (5 + np.asarray(world.theta)) // 2
                world._joint.append(np.where(tickets < threshold, 1, -1))
            draws[0] += 1
            return world._joint[draw].copy()

        def group_probe(indices, fitted):
            if design.gamma is None:
                raise ValueError("Group probes require the presence menu")
            raw_query = tuple(indices), tuple(fitted)
            if raw_query not in world._groups:
                members = tuple(sorted(map(index, raw_query[0])))
                fitted = raw_query[1]
                if (not members or len(set(members)) != len(members) or
                        members[0] < 0 or members[-1] >= design.M or fitted not in design.prototypes):
                    raise ValueError("Require a valid nonempty set and a fitted public pattern")
                query = members, fitted
                if query not in world._groups:
                    digest = hashlib.sha256(bytes(s == 1 for s in fitted)).hexdigest()
                    key = digest + ":" + ",".join(map(str, members))
                    mismatch = any(fitted[j] != world.theta[j] for j in members)
                    table = _tickets("presence", 1 if mismatch else -1, design.gamma, Q(1))
                    stream = _Stream(seed._prefix("group_probe", digest, members), table)
                    world._groups[query] = key, stream
                world._groups[raw_query] = world._groups[query]
            key, stream = world._groups[raw_query]
            visit = groups.get(key, 0)
            value = int(stream.one(visit))
            groups[key] = visit + 1
            return value

        self.scalar, self.batch = scalar, batch
        self.joint, self.group_probe = joint, group_probe

    @property
    def visits(self) -> dict[str, list[int]]:
        return {k: v.copy() for k, v in self.__visits.items()}

    @property
    def joint_draws(self) -> int:
        return self.__draws[0]

    @property
    def group_visits(self) -> dict[str, int]:
        return self.__groups.copy()

    @property
    def blocks(self) -> int:
        return sum(map(sum, self.__visits.values())) + self.joint_draws + sum(self.__groups.values())
