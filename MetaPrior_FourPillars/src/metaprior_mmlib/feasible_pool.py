"""Indexed multiple-choice MILPs, with nominal scheduling after pool construction."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, eye, hstack, kron, vstack

from .manifest import guard
from .parser import remaining_path


@dataclass(frozen=True)
class Pool:
    template_sha256: str
    modes: np.ndarray
    nominal: np.ndarray
    cp: np.ndarray
    menu: np.ndarray  # row indices in nominal, then lexical order
    D: float


def _model(instance, critical):
    # Real starts follow the binary variables. Column 400 is S_sink.
    n = 401 if critical else 300
    feasible = (instance.r1 <= instance.ren_cap[0]) & (instance.r2 <= instance.ren_cap[1])
    upper = np.r_[feasible.ravel(), np.full(n - 300, np.inf)]
    binary = np.arange(n) < 300
    A = vstack((kron(eye(100), np.ones((1, 3))),
                csr_matrix(instance.nr1.reshape(1, -1)), csr_matrix(instance.nr2.reshape(1, -1))))
    lo = np.r_[np.ones(100), -np.inf, -np.inf]
    hi = np.r_[np.ones(100), instance.nonren_cap]
    if critical:
        # Add a zero-duration sink edge at every leaf.
        u, v = [], []
        for job in range(100):
            a, b = instance.succ_ptr[job:job + 2]
            dest = instance.succ_idx[a:b] if b > a else [100]
            u.extend([job] * len(dest))
            v.extend(dest)
        u, v = np.asarray(u), np.asarray(v)
        cols = np.column_stack((3 * u[:, None] + np.arange(3), 300 + u, 300 + v))
        vals = np.column_stack((instance.dur[u], np.ones(len(u)), -np.ones(len(u))))
        edges = coo_matrix((vals.ravel(), (np.arange(len(u)).repeat(5), cols.ravel())),
                           shape=(len(u), n))
        A = vstack((hstack((A, csr_matrix((102, 101)))), edges))
        lo = np.r_[lo, np.full(len(u), -np.inf)]
        hi = np.r_[hi, np.zeros(len(u))]
    return Bounds(0, upper), binary, LinearConstraint(A.tocsc(), lo, hi)


def _solve(model, c, extra, *, probe=False):
    bounds, binary, base = model
    with warnings.catch_warnings():
        # SciPy forwards this HiGHS setting. In particular do not start a
        # machine-wide HiGHS worker pool in every shard.
        warnings.filterwarnings("ignore", "Unrecognized options.*threads", RuntimeWarning)
        # HiGHS presolve can report a feasible fixed prefix as infeasible
        # (e.g. J1003_1). Verify failures on the unreduced constraints,
        # including before discarding any critical-path deadline.
        for presolve in (True, False):
            answer = milp(c, integrality=binary, bounds=bounds, constraints=[base, *extra],
                          options={"mip_rel_gap": 0.0, "threads": 1, "presolve": presolve})
            if answer.success:
                break
    if probe and answer.status == 2:
        return None
    if not answer.success:
        raise RuntimeError(f"feasible assignment MILP failed: {answer.message}")
    return answer


def _lex_optimum(model, c, horizon=None):
    """Integer objectives 0 and 1 have ties. Fix the optimum, then ternary prefixes.

    Fixing 10 digits per solve avoids infinitesimal coefficients below the
    solver's tolerances. Every prefix extends to an optimum of the original MILP.
    """
    if horizon is not None:
        # Integral durations imply an integral earliest finish even with
        # continuous starts. Tight deadlines greatly improve HiGHS presolve.
        bounds, binary, base = model
        lp = _solve((bounds, np.zeros_like(binary), base), c, [])
        limit = int(np.ceil(lp.fun - 1e-6))
        while limit <= horizon:
            result = _solve(model, c, [LinearConstraint(c, limit, limit)], probe=True)
            if result is not None:
                break
            limit += 1
        else:
            raise RuntimeError("no feasible critical path")
    else:
        result = _solve(model, c, [])
    optimum = round(result.fun)
    fixed = [LinearConstraint(c, -np.inf, optimum)]
    for start in range(0, 100, 10):
        key = np.zeros_like(c)
        key[3 * start:3 * (start + 10)] = np.kron(3 ** np.arange(9, -1, -1), np.arange(3))
        result = _solve(model, key, fixed)
        # Fix the chosen indicators without ill-conditioned prefix rows.
        modes = result.x[:300].reshape(100, 3).argmax(1)
        jobs = np.arange(start, start + 10)
        rows = csr_matrix((np.ones(10), (np.arange(10), 3 * jobs + modes[jobs])), (10, len(c)))
        fixed.append(LinearConstraint(rows, 1, 1))
    return modes


def _assignments(instance, count):
    linear = _model(instance, False)
    bounds, binary, base = linear
    # A cheaper, weakly less resource-intensive feasible mode always dominates
    # for a linear objective, until exclusion cuts couple different activities.
    replaces = (bounds.ub.reshape(100, 1, 3).astype(bool)
                & (instance.nr1[:, None, :] <= instance.nr1[:, :, None])
                & (instance.nr2[:, None, :] <= instance.nr2[:, :, None]))
    words = np.frombuffer(bytes.fromhex(instance.sha256), dtype="<u4").tolist()
    seen, excluded, cuts = set(), set(), []
    rows = []
    for attempt in range(10 * count + 2):
        if attempt == 0:
            modes = _lex_optimum(linear, instance.dur.ravel().astype(float))
        elif attempt == 1:
            modes = _lex_optimum(_model(instance, True), np.r_[np.zeros(400), 1.],
                                 remaining_path(instance, rows[0]).max())
        else:
            rng = np.random.default_rng(np.random.SeedSequence([*words, attempt]))
            c = rng.standard_normal(300)
            model = linear
            if not cuts:
                cheaper = c.reshape(100, 1, 3) < c.reshape(100, 3, 1)
                dominated = (replaces & cheaper).any(axis=2).ravel()
                model = Bounds(0, bounds.ub * ~dominated), binary, base
            modes = _solve(model, c, cuts).x.reshape(100, 3).argmax(1)
        key = tuple(modes)
        if key in seen:
            if key not in excluded:
                excluded.add(key)
                cut = np.zeros(300)
                cut[3 * np.arange(100) + modes] = 1
                cuts.append(LinearConstraint(cut, -np.inf, 99))
            continue
        seen.add(key)
        rows.append(modes)
        if len(rows) == count:
            return np.array(rows, np.int32)
    raise RuntimeError(f"{instance.filename}: found only {len(rows)}/{count} distinct assignments")


def _pool(instance, modes, nominal, cp, n_pool, n_menu):
    j = np.arange(100)
    if (modes.shape != (n_pool, 100) or modes.dtype.kind not in "iu"
            or np.any((modes < 0) | (modes > 2)) or len(np.unique(modes, axis=0)) != n_pool
            or np.any(instance.r1[j, modes] > instance.ren_cap[0])
            or np.any(instance.r2[j, modes] > instance.ren_cap[1])
            or np.any(instance.nr1[j, modes].sum(1) > instance.nonren_cap[0])
            or np.any(instance.nr2[j, modes].sum(1) > instance.nonren_cap[1])
            or nominal.shape != (n_pool,) or cp.shape != nominal.shape
            or not np.all(np.isfinite(nominal) & (nominal >= cp) & (cp > 0))):
        raise RuntimeError(f"{instance.filename}: invalid feasible pool")
    menu = np.lexsort((*modes.T[::-1], nominal))[:n_menu]
    return Pool(instance.sha256, modes, nominal, cp, menu, float(nominal[menu[0]]))


def build_pool(instance, n_pool=2048, n_menu=64, *, cache_dir=None,
               allow_confirm=False, confirm_token=None):
    auth = dict(allow_confirm=allow_confirm, confirm_token=confirm_token)
    guard(instance, **auth)
    if not 1 <= n_menu <= n_pool:
        raise ValueError("require 1 <= n_menu <= n_pool")
    key = f"pool-v1-{instance.sha256}-{n_pool}-{n_menu}"
    if cache_dir is not None:
        path = Path(cache_dir) / (key + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as f:
                if f["key"].item() != key:
                    raise RuntimeError(f"wrong pool cache key: {path}")
                return _pool(instance, f["modes"], f["nominal"], f["cp"], n_pool, n_menu)
    from .scheduler import simulate_batch
    modes = _assignments(instance, n_pool)
    cp = remaining_path(instance, modes).max(1)
    nominal = simulate_batch(instance, modes, **auth)[:, 0]
    pool = _pool(instance, modes, nominal, cp, n_pool, n_menu)
    if cache_dir is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            np.savez_compressed(f, key=key, modes=modes, nominal=nominal, cp=cp)
        os.replace(f.name, path)
    return pool
