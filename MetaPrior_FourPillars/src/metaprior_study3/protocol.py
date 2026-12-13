"""Frozen design, stream addressing, and menu disclosure for Study 3."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtri

STUDY_ID = "metaprior_paper4_study3_v1"
K = D = 128
DIM = 2 * D
B, B_T, B_S, R_S = 0.4, 32, 256, 8
N, A = B_S // R_S, (R_S - 1) / 2
T = N * A
M, REFERENCE_M = 48, 12
A_OFF = M * B_S
GROUPS = (2, 8, 32, 128)
RHOS = (0.0, 0.5, 0.75, 0.9, 1.0)
HORIZONS = (1, 4, 16, 64, 256, math.inf)
PRIMARY = (128, 64, 0.9)
MENU_CONTROLS = ("balanced_likelihood", "adaptive_likelihood", "two_stage_race")
CUBE_CONTROLS = ("cube_iid_map", "cube_greedy_sign_balance")
MENU_CELLS = tuple((L, C) for L in (8, 32, 128) for C in (800, 224, 32))
CUBE_CELL = (128, 224)
RISKS = tuple((L, C, rule) for L, C in MENU_CELLS for rule in MENU_CONTROLS) + tuple(
    (*CUBE_CELL, rule) for rule in CUBE_CONTROLS)
FAMILY_SIZE, ALPHA, MATERIALITY = 29, 0.05, 0.02
N_DRAWS, SMOKE_DRAWS, CHECK_DRAWS = 16384, 32, 256
ROOT = Path(__file__).resolve().parents[2]
PREREGISTRATION = "docs/study3_preregistration.md"
PRODUCER_FILES = (PREREGISTRATION, "scripts/run_study3.py", "scripts/summarize_study3.py",
                  *(f"src/metaprior_study3/{name}.py" for name in
                    ("__init__", "protocol", "controls", "runner", "summary")))


def protocol_sha256():
    return sha256((ROOT / PREREGISTRATION).read_bytes()).hexdigest()


def study3_producer_digest():
    """Bind the estimator, constants, reporting code and CLI to the protocol."""
    digest = sha256()
    for name in sorted(PRODUCER_FILES):
        digest.update(name.encode() + b"\0")
        digest.update(sha256((ROOT / name).read_bytes()).digest())
    return digest.hexdigest()


def cell_id(L, C):
    # The unrestricted extension shares the *same* outer deployment.
    return f"L{L}_C{C}"


def validate_mode(mode):
    if type(mode) is not str or mode not in ("official", "smoke"):
        raise ValueError("mode must be 'official' or 'smoke'")


def philox(cell, draw, stream, index=0, *, mode="smoke"):
    """One key per mode and stream, one four-word counter per query."""
    validate_mode(mode)
    address = json.dumps([STUDY_ID, mode, cell, int(draw), stream], separators=(",", ":"))
    key = int.from_bytes(sha256(address.encode()).digest()[:16], "little")
    return np.random.Philox(key=key, counter=int(index))


def generator(cell, draw, stream, *, mode="smoke"):
    """For a single vector-valued auxiliary draw at counter zero."""
    return np.random.Generator(philox(cell, draw, stream, mode=mode))


def normals(cell, draw, stream, start, size, *, mode="smoke"):
    # Variable-length rejection sampling would break direct indexing by t.
    words = philox(cell, draw, stream, start, mode=mode).random_raw(4 * size)[::4]
    return ndtri(((words >> 12).astype(float) + 0.5) * 2.0**-52)


def probe_bits(cell, draw, stream, start, size, *, mode="smoke"):
    """Rows of 256 fair signs. The greedy rule uses the first 128 per step."""
    words = philox(cell, draw, stream, start, mode=mode).random_raw(4 * size)
    words = words.astype("<u8", copy=False)
    bits = np.unpackbits(words.view(np.uint8), bitorder="little").view(np.int8)
    return (bits * 2 - 1).reshape(size, DIM)


@dataclass(frozen=True)
class Menu:
    g: np.ndarray
    h: np.ndarray
    matrix: np.ndarray
    representatives: np.ndarray

    @property
    def L(self):
        return len(self.representatives)


def characters(x):
    return x[..., ::2] * x[..., 1::2]


def collapse_menu(matrix, h, L):
    """Check equality of character classes in *both* directions before play."""
    chi = np.ascontiguousarray(characters(matrix), dtype=np.int8)
    keys = chi.view(np.dtype((np.void, D))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if (len(first) != L or not np.array_equal(np.sort(h[first]), np.arange(L))
            or not np.array_equal(h[first][inverse], h)):
        raise ValueError("character classes disagree with action labels")
    return first[np.argsort(h[first])]


def pair_partition(L, cell, draw, *, mode="smoke"):
    return generator(cell, draw, "partition_g", mode=mode).permutation(D) % L


def make_menu(L, cell, draw, *, mode="smoke"):
    if L < 2 or K % L:
        raise ValueError("L must divide K")
    g = pair_partition(L, cell, draw, mode=mode)
    h = generator(cell, draw, "partition_h", mode=mode).permutation(K) % L
    if L == D:
        # Relabel the singleton classes by physical pair for cube probes.
        h = np.argsort(g)[h]
        g = np.arange(D)
    x = np.ones((K, DIM), dtype=np.int8)
    # Seven free first bits encode the action injectively.
    x[:, :14:2] = 1 - 2 * ((np.arange(K)[:, None] >> np.arange(7)) & 1)
    x[:, 1::2] = x[:, ::2] * (1 - 2 * (h[:, None] == g))
    return Menu(g, h, x, collapse_menu(x, h, L))


def delayed_reveal(build_archive, L, draw, *, mode="smoke"):
    """Only after construction can labels be assigned or a target be opened."""
    validate_mode(mode)
    archive = build_archive()
    return archive, make_menu(L, cell_id(L, B_T), draw, mode=mode)
