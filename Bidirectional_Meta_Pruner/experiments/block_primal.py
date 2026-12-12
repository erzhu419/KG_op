"""One primal check for the shared references and both bisection orders.

Use the frozen solver calls and keep their model handles long enough to check
the original columns. Only final witnesses are audited here. The target
service trace and first-receipt scoring belong to the existing online code.
"""
import math
import time
from types import FunctionType

import highspy
import numpy as np

if __package__:
    from .postseal_external import GRID, PROBE, REF
else:
    from postseal_external import GRID, PROBE, REF


TOL = 1e-6
SOLVE_FRACTION = .995


def _with_model(fn, *args, **kwargs):
    """Call the frozen Python function with a private observer on its builder.

    Both original functions discard the solver object. Reuse their exact code
    with an isolated binding instead of changing any module's live globals.
    No extra solve, new random stream or callback is introduced.
    """
    build = fn.__globals__["build_mcnf_highs"]
    model = None

    def observe(*a, **kw):
        nonlocal model
        if model is not None:
            raise ValueError("Unexpected second solver")
        model, meta = build(*a, **kw)
        return model, meta

    namespace = dict(fn.__globals__, build_mcnf_highs=observe)
    observed = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
    observed.__kwdefaults__ = fn.__kwdefaults__
    result = observed(*args, **kwargs)
    return result, model


def _flow_violation(inst, y, x, v):
    """Maximum absolute constraint violation for this particular set of flows."""
    dem = inst.comm_dem
    k = inst.n_comm
    balance = np.zeros((inst.n_nodes, k))
    np.add.at(balance, inst.arc_u, x)
    np.add.at(balance, inst.arc_v, -x)
    balance[inst.comm_o, np.arange(k)] += v - dem
    balance[inst.comm_d, np.arange(k)] += dem - v
    return float(np.max([0., -x.min(), -v.min(), np.max(np.abs(balance)), np.max(v-dem),
                         np.max(x.sum(axis=1)-inst.arc_cap*y),
                         np.max(x - np.minimum(inst.arc_cap[:, None], dem)*y[:, None])]))


def _check_columns(inst, cols, cutoff, bounds, audit):
    """Keep direct's cost arithmetic and also check the original signed flows."""
    e, k = inst.n_arcs, inst.n_comm
    z = np.asarray(cols, dtype=np.float64)
    if z.shape != (e + e*k + k,) or not np.isfinite(z).all():
        return "invalid_vector"
    y = np.rint(z[:e])
    audit["integrality_error"] = float(np.max(np.abs(z[:e]-y)))
    if np.any((y < 0) | (y > 1)) or audit["integrality_error"] > TOL:
        return "nonbinary"
    audit["y"] = "".join(str(int(b)) for b in y)
    x, v = z[e:e+e*k].reshape(e, k), z[e+e*k:]
    audit["min_flow"] = float(min(x.min(), v.min()))
    # Clipping several small negative entries can hide or create a balance
    # violation. Both vectors must pass. Only the nonnegative one sets cost.
    raw = _flow_violation(inst, y, x, v)
    x, v = np.maximum(x, 0.), np.maximum(v, 0.)
    repaired = _flow_violation(inst, y, x, v)
    cost = float(inst.fixed_cost @ y + inst.var_cost @ x.sum(axis=1)
                 + inst.outsource_penalty*v.sum())
    if not all(math.isfinite(value) for value in (cost, raw, repaired)):
        return "nonfinite_primal"
    residual = max(raw, repaired)
    audit.update(cost=cost, max_violation=residual, raw_violation=raw,
                 repaired_violation=repaired)
    if residual > TOL:
        return "infeasible_primal"
    if bounds is not None and np.any((y < bounds[0]) | (y > bounds[1])):
        return "mask"
    if not 0 < cost <= cutoff:
        return "cost_cutoff"
    return "ok"


def _audit(inst, model, cutoff=math.inf, bounds=None):
    audit = dict(valid=False, reason="no_incumbent", cost=None, max_violation=None,
                 raw_violation=None, repaired_violation=None,
                 y=None, solver_u=None, integrality_error=None, min_flow=None)
    if model is None:
        return audit
    info = model.getInfo()
    if info.primal_solution_status != int(highspy.kSolutionStatusFeasible):
        return audit
    u = float(info.objective_function_value)
    audit["solver_u"] = u if math.isfinite(u) else None
    sol = model.getSolution()
    if not sol.value_valid:
        audit["reason"] = "invalid_solution"
        return audit
    audit["reason"] = _check_columns(inst, sol.col_value, cutoff, bounds, audit)
    audit["valid"] = audit["reason"] == "ok"
    return audit


def validated_reference(inst, **kwargs):
    """Reserve the last 0.5% of the common clock for return and validation.

    Keep the trace's censored dual bound. Its final upper bound and binary
    vector must come from an on-time independently checked full solution.
    The separate 1% test uses these fields in the original bracket rule.
    """
    from src.baselines.conformal_early_stopping import record_mcnf_solver_trace

    limit = float(kwargs.pop("time_limit", REF))
    start = kwargs.get("arm_start_monotonic")
    if start is None:
        start = kwargs["arm_start_monotonic"] = time.monotonic()
    if not 0 < limit <= REF or not math.isfinite(start):
        raise ValueError("Invalid reference clock")
    tr, model = _with_model(record_mcnf_solver_trace, inst,
                            time_limit=limit*SOLVE_FRACTION, **kwargs)
    audit = _audit(inst, model, bounds=kwargs.get("bin_lb_ub"))
    del model
    y = np.array([int(b) for b in audit["y"]], dtype=float) if audit["valid"] else None
    tr.wall_sec = max(tr.wall_sec, time.monotonic()-start)
    if tr.wall_sec > limit:
        audit.update(valid=False, reason="overdue")
    tr.u_final = audit["cost"] if audit["valid"] else math.inf
    tr.y_final = y if audit["valid"] else None
    return tr, audit


def probe(inst, row, mid, loc):
    """One fresh restricted query, with mask construction and audit charged."""
    start = time.monotonic()
    lower = row["l_ref"]
    if not math.isfinite(lower) or lower <= 1e-9 or not 0 <= mid < len(GRID)-1:
        raise ValueError("Invalid bisection request")
    lb, ub, n_fix = loc.export_optset_gamma_cuts(row["p"], GRID[mid])
    cap = max(0., PROBE*SOLVE_FRACTION - (time.monotonic()-start))
    raw, model = _with_model(loc.check_restricted_feasible_rcut_detailed,
                             inst, lb, ub, lower, r_cut=.01, cal_solve_cap=cap)
    audit = _audit(inst, model, 1.01*lower, (lb, ub))
    del model
    elapsed = max(raw["wall_sec"], time.monotonic()-start)
    overdue = elapsed > PROBE
    if overdue:
        audit.update(valid=False, reason="overdue")
    status = "unresolved"
    if audit["valid"]:
        status = "found"
    elif not overdue and raw["probe_status"] == "proven_excluded":
        status = "proven_excluded"
    return dict(i=row["i"], grid_idx=mid, n_fix=n_fix, wall_sec=elapsed, cap_sec=cap,
                solver_wall_sec=raw["wall_sec"], overdue=overdue,
                solver_probe_status=raw["probe_status"], raw_status=status,
                feasible=audit["valid"], probe_status=status, audit=audit,
                u_best=audit["cost"] if audit["valid"] else None,
                l_best=None if overdue else raw["l_best"])
