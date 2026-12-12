"""Time-bounded direct score minimization for one fresh calibration record.

Import during worker setup, along with the other policies. The returned index is
only for this call. The caller keeps the better of it and the shared initial
witness. No dual bound is interpreted as an exclusion or optimality certificate.
"""
import math
import time

import highspy
import numpy as np

from src.benchmarks.optionc_loose_lp_families import build_mcnf_highs
from src.stalactite.mcnf_localization import (
    EPS_FP, OPTSET_GAMMA_GRID, PROB_CLAMP, export_optset_gamma_cuts,
)

FULL = len(OPTSET_GAMMA_GRID) - 1
TOL = 1e-6  # absolute MIP residual and integrality checks, never objective slack
RETURN_FRACTION = .005


def _ok(status):
    if status != highspy.HighsStatus.kOk:
        raise RuntimeError(f"Direct score model setup failed: {status}")


def _model(inst, weights, prediction, cutoff):
    h, meta = build_mcnf_highs(inst)
    e, k = inst.n_arcs, inst.n_comm
    # Original column order: y, arc-major x, outsourcing. Preserve all rows.
    c = np.concatenate((inst.fixed_cost, np.repeat(inst.var_cost, k),
                        np.full(k, inst.outsource_penalty))).astype(np.float64)
    n = c.size
    if (meta["n_cols"] != n or h.getNumCol() != n or
            h.getNumRow() != inst.n_nodes*k + e + e*k):
        raise RuntimeError("Unexpected original MCNF dimensions")
    idx = np.arange(n, dtype=np.int32)
    inf = highspy.kHighsInf
    _ok(h.addRow(-inf, cutoff, n, idx, c))
    _ok(h.changeColsCost(n, idx, np.zeros(n)))
    _ok(h.addCol(1., 0., inf, 0, np.empty(0, dtype=np.int32), np.empty(0)))
    for j, w in enumerate(weights):
        if w == 0:
            continue
        # t >= w*y for prediction 0, t + w*y >= w for prediction 1.
        # Scale tiny positive weights above the HiGHS matrix drop threshold.
        scale = max(1., 1e-7 / w)
        a = w*scale
        _ok(h.addRow(a if prediction[j] else 0., inf, 2, [j, n],
                     [a if prediction[j] else -a, scale]))
    _ok(h.setOptionValue("threads", 1))
    _ok(h.setOptionValue("mip_rel_gap", 1e-4))
    return h


def _index(score):
    return next(i for i, g in enumerate(OPTSET_GAMMA_GRID) if g - EPS_FP > score)


def _check(inst, p, weights, prediction, cutoff, cols, raw):
    """Recheck the original primal vector, including rounded binary decisions."""
    e, k = inst.n_arcs, inst.n_comm
    z = np.asarray(cols, dtype=np.float64)
    if z.shape != (e + e*k + k + 1,) or not np.all(np.isfinite(z)):
        return ["invalid_vector"]
    y = np.rint(z[:e])
    if np.any((y < 0) | (y > 1)) or np.max(np.abs(y-z[:e])) > TOL:
        return ["nonbinary"]
    x = z[e:e+e*k].reshape(e, k)
    v = z[e+e*k:-1]
    dem = inst.comm_dem
    raw["min_flow"] = float(min(x.min(), v.min()))
    # Never let small negative values create an artificially cheap witness.
    x, v = np.maximum(x, 0.), np.maximum(v, 0.)
    balance = np.zeros((inst.n_nodes, k))
    np.add.at(balance, inst.arc_u, x)
    np.add.at(balance, inst.arc_v, -x)
    balance[inst.comm_o, np.arange(k)] += v - dem
    balance[inst.comm_d, np.arange(k)] += dem - v
    residual = max(0., -raw["min_flow"], np.max(np.abs(balance)), np.max(v-dem),
                   np.max(x.sum(axis=1)-inst.arc_cap*y),
                   np.max(x - np.minimum(inst.arc_cap[:, None], dem)*y[:, None]))
    cost = float(inst.fixed_cost @ y + inst.var_cost @ x.sum(axis=1)
                 + inst.outsource_penalty*v.sum())
    score = float(weights[y != prediction].max(initial=0.))
    idx = _index(score)
    lo, hi, _ = export_optset_gamma_cuts(p, OPTSET_GAMMA_GRID[idx])
    if not math.isfinite(residual) or not math.isfinite(cost):
        return ["nonfinite_primal"]
    raw.update(y="".join(str(int(b)) for b in y), score=score, idx=idx,
               t=float(z[-1]), max_violation=float(residual), cost=cost)
    errors = []
    if residual > TOL:
        errors.append("infeasible_primal")
    if not 0 < cost <= cutoff:
        errors.append("cost_cutoff")
    if z[-1] < score - TOL:
        errors.append("epigraph")
    if np.any((y < lo) | (y > hi)):
        errors.append("mask")
    return errors


def _attempt(inst, p, cutoff, start, limit, raw):
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (inst.n_arcs,) or not np.all((p >= 0.) & (p <= 1.)):
        raise ValueError("Malformed direct score probabilities")
    p = np.clip(p, PROB_CLAMP, 1.-PROB_CLAMP)
    weights, prediction = np.abs(np.log(p/(1.-p))), p >= .5
    h = _model(inst, weights, prediction, cutoff)
    raw["setup_sec"] = time.monotonic()-start
    remaining = limit*(1.-RETURN_FRACTION)-raw["setup_sec"]
    if remaining <= 1e-4:
        return "no_time", []
    raw["solver_limit_sec"] = remaining
    _ok(h.setOptionValue("time_limit", remaining))
    run = h.run()
    raw["return_sec"] = time.monotonic()-start
    status, info = h.getModelStatus(), h.getInfo()
    raw.update(run_status=run.name, model_status=status.name,
               primal_status=int(info.primal_solution_status))
    for key in ("objective_function_value", "mip_dual_bound"):
        value = float(getattr(info, key))
        raw[key] = value if math.isfinite(value) else None
    if run == highspy.HighsStatus.kError:
        return "solver_error", ["solver_error"]
    if info.primal_solution_status != int(highspy.kSolutionStatusFeasible):
        return "no_incumbent", []
    if status not in (highspy.HighsModelStatus.kOptimal, highspy.HighsModelStatus.kTimeLimit):
        return "unexpected_status", ["unexpected_status"]
    solution = h.getSolution()
    if not solution.value_valid:
        return "invalid_solution", ["invalid_solution"]
    errors = _check(inst, p, weights, prediction, cutoff, solution.col_value, raw)
    return ("invalid_witness" if errors else "found"), errors


def solve(inst, p, l_ref, limit=40.):
    """Return only an on-time, independently checked witness, even on a time limit."""
    start = time.monotonic()
    limit = float(limit)
    if not 0. < limit <= 40.:
        raise ValueError("Direct calibration requires a positive limit up to 40s")
    cutoff = 1.01*float(l_ref)
    raw = {}
    if not math.isfinite(cutoff) or not l_ref > 1e-9:
        status, errors = "invalid_lref", ["invalid_lref"]
    else:
        raw["cutoff"] = cutoff
        status, errors = _attempt(inst, p, cutoff, start, limit, raw)
    # _attempt has also returned the solver object to the allocator.
    elapsed = time.monotonic()-start
    raw["outcome"] = status
    if elapsed > limit:
        status = "overdue"
    accepted = status == "found"
    return dict(idx=raw["idx"] if accepted else FULL,
                wall_sec=elapsed, limit_sec=limit, overdue=elapsed > limit,
                accepted=accepted, status=status, anomalies=errors, raw=raw,
                score=raw["score"] if accepted else None,
                y=raw["y"] if accepted else None, cost=raw["cost"] if accepted else None)
