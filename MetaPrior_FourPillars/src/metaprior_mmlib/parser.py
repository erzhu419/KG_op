"""Strict reader for the pinned 102-job MMLIB100 text format."""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heapify, heappop, heappush

import numpy as np

from .manifest import DATA_DIR, verified_bytes


@dataclass(frozen=True)
class Instance:
    filename: str
    sha256: str
    split: str
    dur: np.ndarray
    r1: np.ndarray
    r2: np.ndarray
    nr1: np.ndarray
    nr2: np.ndarray
    ren_cap: np.ndarray
    nonren_cap: np.ndarray
    succ_ptr: np.ndarray
    succ_idx: np.ndarray
    pred_ptr: np.ndarray
    pred_idx: np.ndarray
    topo: np.ndarray
    job_ids: np.ndarray
    w: np.ndarray


def _csr(rows):
    ptr = np.cumsum([0] + list(map(len, rows)), dtype=np.int32)
    return ptr, np.array([v for row in rows for v in row], np.int32)


def _topological(succ, pred):
    degree = list(map(len, pred))
    queue = [j for j, d in enumerate(degree) if not d]
    heapify(queue)
    order = []
    while queue:
        u = heappop(queue)
        order.append(u)
        for v in succ[u]:
            degree[v] -= 1
            if not degree[v]:
                heappush(queue, v)
    if len(order) != 100:
        raise ValueError("cyclic precedence graph")
    return np.array(order, np.int32)


def parse_mm(template, data_dir=DATA_DIR, *, allow_confirm=False, confirm_token=None) -> Instance:
    row, raw = verified_bytes(template, data_dir, allow_confirm=allow_confirm,
                              confirm_token=confirm_token)
    lines = [s.strip() for s in raw.decode("ascii").splitlines()]
    start = lines.index("PRECEDENCE RELATIONS:") + 2
    succ, pred = [[] for _ in range(100)], [[] for _ in range(100)]
    for i in range(102):
        job, n_modes, degree, *targets = map(int, lines[start + i].split())
        if job != i + 1 or len(targets) != degree or n_modes != (1 if i in (0, 101) else 3):
            raise ValueError("invalid job or edge count")
        if 2 <= job <= 101:
            for v in targets:
                if v != 102:
                    succ[job - 2].append(v - 2)
                    pred[v - 2].append(job - 2)
    start = lines.index("REQUESTS/DURATIONS") + 4
    table = np.empty((5, 100, 3), np.int32)
    for i in range(300):
        j, m = divmod(i, 3)
        entry = list(map(int, lines[start + i].split()))
        if entry[:-5] != ([j + 2, 1] if m == 0 else [m + 1]):
            raise ValueError("invalid mode row")
        table[:, j, m] = entry[-5:]
    caps = np.array(lines[lines.index("RESOURCE AVAILABILITIES") + 2].split(), np.int32)
    if caps.tolist() != row["ren_cap"] + row["nonren_cap"]:
        raise ValueError("resource availability mismatch")
    u, v = table[1] / caps[0], table[2] / caps[1]
    w = np.divide(u, u + v, out=np.full_like(u, 0.5), where=(u + v) > 0)
    return Instance(row["filename"], row["sha256"], row["split"], *table, caps[:2], caps[2:],
                    *_csr(succ), *_csr(pred), _topological(succ, pred),
                    np.arange(2, 102, dtype=np.int32), w)


def remaining_path(instance: Instance, modes) -> np.ndarray:
    """Inclusive nominal length to sink. Accept one assignment or a batch."""
    modes = np.asarray(modes)
    if modes.shape[-1:] != (100,) or modes.dtype.kind not in "iu" or np.any((modes < 0) | (modes > 2)):
        raise ValueError("expected 100 modes in {0, 1, 2}")
    path = instance.dur[np.arange(100), modes]
    for u in instance.topo[::-1]:
        lo, hi = instance.succ_ptr[u:u + 2]
        if hi > lo:
            path[..., u] += path[..., instance.succ_idx[lo:hi]].max(axis=-1)
    return path
