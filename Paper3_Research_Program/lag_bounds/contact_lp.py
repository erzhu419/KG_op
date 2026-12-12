"""Suggest unit prices for the complete-contact bound. The caller certifies them."""

from array import array
from itertools import accumulate
import time
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csc_matrix


SCALE = 1_000_000
MAX_COLUMNS = 80_000
MAX_ENTRIES = 1_600_000


def optimize(dc, dd, pairs, cpu_deadline):
    """Return left then right unit prices and diagnostic information.

    Each pair has one inclusive range of right-minus-left start differences.
    A column takes the entire overlap at one difference. Each covered unit
    and the pair itself have capacity one. Only a full optimal solve sets
    complete=True. Even then the caller must repair prices on every pair.
    """
    offsets = list(accumulate(dc + dd, initial=0))
    units = offsets[-1]
    info = dict(
        status="time_limit",
        complete=False,
        timed_out=True,
        all_columns=False,
        units=units,
        pairs=len(pairs),
        total_columns=None,
        columns=0,
        rows=0,
        nnz=0,
    )
    zero = [0] * units
    if time.process_time() >= cpu_deadline:
        return zero, info
    if not pairs:
        info.update(
            status="empty",
            complete=True,
            timed_out=False,
            all_columns=True,
            total_columns=0,
            rows=units,
        )
        return zero, info

    # Keep whole right jobs, favouring those with few possible partners.
    # This also permits covering all omitted columns by pricing their right
    # units at one, without paying once per omitted pair.
    groups = [{} for _ in dd]
    counts = [0] * len(dd)
    sizes = [0] * len(dd)
    for pos, (i, j, lo, hi) in enumerate(pairs):
        if pos % 1024 == 0 and time.process_time() >= cpu_deadline:
            return zero, info
        if (
            not (0 <= i < len(dc) and 0 <= j < len(dd) and 1 - dd[j] <= lo <= hi < dc[i])
            or i in groups[j]
        ):
            raise ValueError("invalid or duplicate contact pair")
        groups[j][i] = (lo, hi)
        width = int(hi - lo + 1)
        counts[j] += width
        sizes[j] += width * (1 + 2 * min(dc[i], dd[j]))
    info["total_columns"] = sum(counts)
    order = sorted(
        (j for j in range(len(dd)) if groups[j]), key=lambda j: (len(groups[j]), counts[j], j)
    )
    kept, omitted = [], []
    ncols = entry_bound = 0
    for j in order:
        if ncols + counts[j] > MAX_COLUMNS or entry_bound + sizes[j] > MAX_ENTRIES:
            omitted.append(j)
        else:
            kept.append(j)
            ncols += counts[j]
            entry_bound += sizes[j]
    if not kept:
        if time.process_time() < cpu_deadline:
            info.update(status="size_limit", timed_out=False, omitted_right=len(omitted))
        return zero, info

    # CSC entries in each column are already sorted by row index.
    indices = array("i")
    indptr = array("i", [0])
    costs = array("d")
    row = units
    for j in kept:
        right = offsets[len(dc) + j]
        for i, (lo, hi) in groups[j].items():
            for delta in range(lo, hi + 1):
                if len(costs) % 1024 == 0 and time.process_time() >= cpu_deadline:
                    return zero, info
                a = max(delta, 0)
                b = a - delta
                length = min(dc[i] - a, dd[j] - b)
                indices.extend(range(offsets[i] + a, offsets[i] + a + length))
                indices.extend(range(right + b, right + b + length))
                indices.append(row)
                indptr.append(len(indices))
                costs.append(-length)
            row += 1
    info.update(
        all_columns=not omitted,
        columns=ncols,
        rows=row,
        nnz=len(indices),
        omitted_right=len(omitted),
    )
    matrix = csc_matrix(
        (np.ones(len(indices)), np.asarray(indices), np.asarray(indptr)), shape=(row, ncols)
    )
    remaining = cpu_deadline - time.process_time()
    if remaining <= 0.05:
        return zero, info

    # HiGHS uses elapsed time. Leave room for SciPy conversion and cleanup.
    options = dict(time_limit=min(remaining * 0.9, remaining - 0.05), threads=1)
    with warnings.catch_warnings():
        # SciPy forwards the native HiGHS threads option with this warning.
        warnings.filterwarnings("ignore", "Unrecognized options.*threads", OptimizeWarning)
        result = linprog(
            np.asarray(costs), A_ub=matrix, b_ub=np.ones(row), method="highs-ds", options=options
        )
    timeout = int(result.status) == 1 or time.process_time() >= cpu_deadline
    status = (
        "time_limit"
        if timeout
        else "solver_failed" if not result.success else "restricted" if omitted else "optimal"
    )
    info.update(
        status=status,
        solver_status=int(result.status),
        timed_out=timeout,
        complete=status == "optimal",
    )
    # Optional positive columns for an exact feasible fractional lower witness.
    # They are stored only on the server. Omitted columns remain at zero.
    sol = result.get("x")
    if sol is not None and len(sol) == ncols and np.isfinite(sol).all():
        mass = np.rint(np.clip(sol, 0, 1) * SCALE).astype(np.int64)
        entries = []
        pos = 0
        for j in kept:
            for i, (lo, hi) in groups[j].items():
                for delta in range(lo, hi + 1):
                    if mass[pos] > 0:
                        entries.append((i, j, delta, int(mass[pos])))
                    pos += 1
        info["_packing"] = entries
    marginals = (result.get("ineqlin") or {}).get("marginals")
    if marginals is None or len(marginals) < units or not np.isfinite(marginals[:units]).all():
        if result.success and not timeout:
            info.update(status="no_prices", complete=False)
        return zero, info
    # Maximizing overlap was encoded by minimizing its negative.
    prices = [int(v) for v in np.rint(np.maximum(0, -np.asarray(marginals[:units])) * SCALE)]
    for j in omitted:
        start = offsets[len(dc) + j]
        prices[start : start + dd[j]] = [SCALE] * dd[j]
    if time.process_time() >= cpu_deadline:
        info.update(status="time_limit", timed_out=True, complete=False)
    return prices, info
