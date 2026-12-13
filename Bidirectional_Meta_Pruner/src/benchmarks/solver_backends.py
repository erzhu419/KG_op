"""Single-threaded strong-forcing FC-MCNF on HiGHS or SCIP.

The SCIP path has no import-time dependency on the HiGHS model builder.
Event times and wall_sec include model construction and warm-start completion.
Bounds are for the requested binary domain, including any supplied fixings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from importlib import import_module
from math import inf, isfinite
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .optionc_loose_lp_families import MCNFInstance


@dataclass
class UnifiedSolveResult:
    backend: str
    status: str
    wall_sec: float
    l_final: float
    u_final: float
    y_final: list[int] | None
    incumbent_events: list[tuple[float, float]]      # elapsed seconds, primal
    bound_events: list[tuple[float, float, float]]   # elapsed seconds, dual, nodes
    n_fixed_binaries: int
    rel_gap: float
    outsource_total: float
    time_limit: float
    in_budget_l_final: float
    in_budget_u_final: float
    in_budget_rel_gap: float
    certified_gap_ok: bool
    certified_in_budget: bool
    has_preterminal_events: bool
    n_primal_callbacks: int
    n_dual_callbacks: int
    scip_binding: str | None
    warm_start_lp_obj: float | None
    warm_start_accepted: bool | None


def _optional(module):
    try:
        return import_module(module)
    except (ImportError, OSError):
        return None


def available_backends() -> dict[str, bool]:
    """Probe the bindings, including whether OR-Tools was built with SCIP."""
    lp = _optional("ortools.linear_solver.pywraplp")
    return {
        "highspy": _optional("highspy") is not None,
        "pyscipopt": _optional("pyscipopt") is not None,
        "ortools_scip": lp is not None and lp.Solver.SupportsProblemType(
            lp.Solver.SCIP_MIXED_INTEGER_PROGRAMMING
        ),
    }


def _relative_gap(lower, upper):
    if not (isfinite(lower) and 0 < upper < inf):
        return inf
    return max(0., upper - lower) / upper


def _certified_gap(lower, upper, gap):
    if not 0 < lower <= upper < inf:
        return False
    u = Fraction(upper)
    return u - Fraction(lower) <= Fraction(gap) * u


def _configure_highs_gap(model, gap):
    model.setOptionValue("mip_rel_gap", gap)
    model.setOptionValue("mip_abs_gap", 0.)


def _scip_gap(gap):
    # SCIP uses the smaller positive bound L, while users specify (U-L)/U.
    return gap / (1. - gap)


def _configure_scip_gap(model, gap):
    model.setRealParam("limits/gap", _scip_gap(gap))
    model.setRealParam("limits/absgap", 0.)


def _configure_ortools_gap(model, params, gap):
    converted = _scip_gap(gap)
    settings = f"limits/gap = {converted:.17g}\nlimits/absgap = 0.0"
    if not model.SetSolverSpecificParametersAsString(settings):
        raise RuntimeError("OR-Tools SCIP rejected gap settings")
    # Solve(params) also sets SCIP's relative gap.
    params.SetDoubleParam(params.RELATIVE_MIP_GAP, converted)


@dataclass
class _Trace:
    backend: str
    n_fixed: int
    limit: float
    start: float = field(default_factory=monotonic)
    gap: float = 0.
    scip_binding: str | None = None
    warm_start_lp_obj: float | None = None
    warm_start_accepted: bool | None = None
    n_primal_callbacks: int = 0
    n_dual_callbacks: int = 0
    incumbents: list[tuple[float, float]] = field(default_factory=list)
    bounds: list[tuple[float, float, float]] = field(default_factory=list)

    def remaining(self):
        return self.limit - (monotonic() - self.start)

    def record(self, lower, upper, nodes=0, *, callback=True):
        elapsed = monotonic() - self.start
        if elapsed > self.limit:
            return elapsed
        if callback:
            self.n_primal_callbacks += int(isfinite(upper))
            self.n_dual_callbacks += int(isfinite(lower))
        if isfinite(upper) and (not self.incumbents or upper < self.incumbents[-1][1]):
            self.incumbents.append((elapsed, float(upper)))
        if isfinite(lower) and (not self.bounds or lower > self.bounds[-1][1]):
            self.bounds.append((elapsed, float(lower), int(nodes)))
        return elapsed

    def finish(self, status="Time limit reached", lower=-inf, upper=inf, y=None, v=None, nodes=0):
        # Keep the raw terminal snapshot for diagnostics even after the deadline.
        wall = self.record(lower, upper, nodes, callback=False)
        lo = self.bounds[-1][1] if self.bounds else -inf
        hi = self.incumbents[-1][1] if self.incumbents else inf
        certified = _certified_gap(lo, hi, self.gap)
        return UnifiedSolveResult(
            backend=self.backend, status=status, wall_sec=wall, time_limit=self.limit,
            l_final=float(lower), u_final=float(upper), rel_gap=_relative_gap(lower, upper),
            y_final=None if y is None else np.rint(y).astype(int).tolist(),
            outsource_total=inf if v is None else float(np.sum(v)),
            incumbent_events=self.incumbents, bound_events=self.bounds,
            n_fixed_binaries=self.n_fixed, in_budget_l_final=lo, in_budget_u_final=hi,
            in_budget_rel_gap=_relative_gap(lo, hi),
            certified_gap_ok=certified, certified_in_budget=certified,
            has_preterminal_events=bool(self.n_primal_callbacks or self.n_dual_callbacks),
            n_primal_callbacks=self.n_primal_callbacks, n_dual_callbacks=self.n_dual_callbacks,
            scip_binding=self.scip_binding, warm_start_lp_obj=self.warm_start_lp_obj,
            warm_start_accepted=self.warm_start_accepted,
        )


def _complete_warm_start_lp(inst, warm_y, remaining_sec):
    """Return the optimal fixed-y columns [y, x (arc-major), v] and objective.

    Charge imports and LP construction before passing the residual time to
    the solver. An incomplete LP never supplies a partial hint.
    """
    deadline = monotonic() + remaining_sec
    if remaining_sec <= 0:
        return None, inf
    if _optional("highspy") is not None:
        from .optionc_loose_lp_families import build_mcnf_highs, solve_lp_value

        lp, _ = build_mcnf_highs(inst, lp_relaxation=True, fixed_y=warm_y)
        upper, cols = solve_lp_value(lp, time_limit=deadline - monotonic())
    else:
        cols, upper = _scipy_fixed_y_lp(inst, warm_y, deadline)
    size = inst.n_arcs * (1 + inst.n_comm) + inst.n_comm
    if (not isfinite(upper) or cols is None or cols.shape != (size,)
            or not np.isfinite(cols).all() or not np.array_equal(cols[:inst.n_arcs], warm_y)):
        return None, inf
    return cols, float(upper)


def _scipy_fixed_y_lp(inst, warm_y, deadline):
    """Eliminate fixed y, retaining its cost, capacity and strong forcing."""
    import warnings
    from scipy import sparse
    from scipy.optimize import OptimizeWarning, linprog

    n, e, k = inst.n_nodes, inst.n_arcs, inst.n_comm
    arcs = np.arange(e)
    incidence = sparse.coo_matrix((
        np.r_[np.ones(e), -np.ones(e)],
        (np.r_[inst.arc_u, inst.arc_v], np.r_[arcs, arcs]),
    ), shape=(n, e))
    # Rows are (node, commodity). An outsourced unit cancels one unit
    # of the corresponding origin/destination imbalance.
    idx = np.arange(k)
    signs = sparse.coo_matrix((
        np.r_[np.ones(k), -np.ones(k)],
        (np.r_[inst.comm_o * k + idx, inst.comm_d * k + idx], np.r_[idx, idx]),
    ), shape=(n * k, k))
    flow = sparse.hstack([sparse.kron(incidence, sparse.eye(k)), signs])
    capacity = sparse.hstack([sparse.kron(sparse.eye(e), np.ones((1, k))),
                              sparse.csr_matrix((e, k))])
    limit = np.minimum(inst.arc_cap[:, None], inst.comm_dem) * warm_y[:, None]
    bounds = np.column_stack((np.zeros(e*k + k), np.r_[limit.ravel(), inst.comm_dem]))
    costs = np.r_[np.repeat(inst.var_cost, k), np.full(k, inst.outsource_penalty)]
    remaining = deadline - monotonic()
    if remaining <= 0:
        return None, inf
    with warnings.catch_warnings():
        # SciPy passes this native thread option through to HiGHS.
        warnings.filterwarnings("ignore", "Unrecognized options detected: .*threads", OptimizeWarning)
        result = linprog(costs, A_ub=capacity, b_ub=inst.arc_cap * warm_y,
                         A_eq=flow, b_eq=signs @ inst.comm_dem, bounds=bounds,
                         method="highs", options={"time_limit": remaining, "threads": 1})
    if not result.success:
        return None, inf
    return np.r_[warm_y, result.x], float(inst.fixed_cost @ warm_y + result.fun)


def _highs(inst, lb, ub, cols, gap, trace):
    import highspy
    from .optionc_loose_lp_families import build_mcnf_highs

    upper = trace.warm_start_lp_obj if cols is not None else inf

    def timeout():
        if cols is None:
            return trace.finish()
        return trace.finish(upper=upper, y=cols[:inst.n_arcs], v=cols[-inst.n_comm:])

    def callback(event):
        out = event.data_out
        trace.record(out.mip_dual_bound, out.mip_primal_bound, out.mip_node_count)

    if trace.remaining() <= 0:
        return timeout()
    model, _ = build_mcnf_highs(inst, bin_lb_ub=(lb, ub))
    if cols is not None and trace.remaining() > 0:
        hint = highspy.HighsSolution()
        hint.col_value = cols.tolist()
        trace.warm_start_accepted = model.setSolution(hint) == highspy.HighsStatus.kOk
    model.cbMipImprovingSolution.subscribe(callback)
    model.cbMipInterrupt.subscribe(callback)
    _configure_highs_gap(model, gap)
    remaining = trace.remaining()
    if remaining <= 0:
        return timeout()
    model.setOptionValue("time_limit", remaining)
    if model.run() == highspy.HighsStatus.kError:
        raise RuntimeError("HiGHS failed to solve the FC-MCNF model")
    info = model.getInfo()
    status = model.modelStatusToString(model.getModelStatus())
    if info.primal_solution_status == highspy.kSolutionStatusFeasible:
        upper = info.objective_function_value
        cols = model.getSolution().col_value
    y = cols[:inst.n_arcs] if cols is not None else None
    v = cols[-inst.n_comm:] if cols is not None else None
    return trace.finish(status, info.mip_dual_bound, upper, y, v, info.mip_node_count)


def _build_scip(inst, lb, ub, variable, add, quicksum):
    """One formulation for both SCIP wrappers. Match build_mcnf_highs bounds too."""
    arcs, commodities = range(inst.n_arcs), range(inst.n_comm)
    y = [variable(f"y{e}", lb[e], ub[e], inst.fixed_cost[e], True) for e in arcs]
    cap, demand = inst.arc_cap, inst.comm_dem
    limit = np.minimum(cap[:, None], demand[None, :])
    x = [[variable(f"x{e}_{k}", 0, limit[e, k], inst.var_cost[e]) for k in commodities]
         for e in arcs]
    v = [variable(f"v{k}", 0, demand[k], inst.outsource_penalty) for k in commodities]
    outgoing = [[] for _ in range(inst.n_nodes)]
    incoming = [[] for _ in range(inst.n_nodes)]
    for e in arcs:
        outgoing[inst.arc_u[e]].append(e)
        incoming[inst.arc_v[e]].append(e)
    for k in commodities:
        for node in range(inst.n_nodes):
            net = quicksum(x[e][k] for e in outgoing[node]) - quicksum(x[e][k] for e in incoming[node])
            sign = int(node == inst.comm_o[k]) - int(node == inst.comm_d[k])
            add(net + sign * v[k] == sign * float(demand[k]))
    for e in arcs:
        add(quicksum(x[e]) <= float(cap[e]) * y[e])
    for e in arcs:
        for k in commodities:
            add(x[e][k] <= float(limit[e, k]) * y[e])
    return y, x, v


def _pyscipopt(scip, inst, lb, ub, cols, gap, trace):
    model = scip.Model()
    model.hideOutput()
    model.setIntParam("parallel/maxnthreads", 1)
    model.setIntParam("lp/threads", 1)
    _configure_scip_gap(model, gap)
    infinity = model.infinity()
    events = scip.SCIP_EVENTTYPE
    mask = events.BESTSOLFOUND | getattr(events, "DUALBOUNDIMPROVED", events.NODESOLVED)

    class Progress(scip.Eventhdlr):
        def eventinit(self):
            self.model.catchEvent(mask, self)

        def eventexit(self):
            self.model.dropEvent(mask, self)

        def eventexec(self, event):
            primal = event.getType() == events.BESTSOLFOUND
            lo = -inf if primal else self.model.getDualbound()
            hi = self.model.getPrimalbound() if primal else inf
            trace.record(lo if abs(lo) < infinity else -inf,
                         hi if abs(hi) < infinity else inf, self.model.getNNodes())

    model.includeEventhdlr(Progress(), "mcnf_progress", "Primal and dual progress")

    def variable(name, low, high, obj, binary=False):
        return model.addVar(name, vtype="B" if binary else "C",
                            lb=float(low), ub=float(high), obj=float(obj))

    y, x, v = _build_scip(inst, lb, ub, variable, model.addCons, scip.quicksum)
    if cols is not None and trace.remaining() > 0:
        sol = model.createSol()
        all_vars = y + [var for row in x for var in row] + v
        for var, val in zip(all_vars, cols, strict=True):
            model.setSolVal(sol, var, float(val))
        trace.warm_start_accepted = bool(model.addSol(sol, free=True))
    remaining = trace.remaining()
    if remaining <= 0:
        return trace.finish()
    model.setRealParam("limits/time", remaining)
    model.optimize()
    raw = str(model.getStatus())
    status = {"optimal": "Optimal", "gaplimit": "Gap limit reached",
              "timelimit": "Time limit reached", "infeasible": "Infeasible"}.get(raw, raw)
    lower = model.getDualbound()
    if abs(lower) >= infinity:
        lower = -inf
    best = model.getBestSol()
    if best is None:
        return trace.finish(status, lower, nodes=model.getNNodes())
    return trace.finish(status, lower, model.getSolObjVal(best),
                        [best[a] for a in y], [best[a] for a in v], model.getNNodes())


def _ortools(inst, lb, ub, cols, gap, trace):
    lp = _optional("ortools.linear_solver.pywraplp")
    model = lp.Solver.CreateSolver("SCIP") if lp is not None else None
    if model is None:
        raise ImportError("SCIP requires PySCIPOpt or an OR-Tools build with SCIP")
    if model.SetNumThreads(1) is False:
        raise RuntimeError("OR-Tools SCIP rejected the single-thread setting")
    params = lp.MPSolverParameters()
    _configure_ortools_gap(model, params, gap)
    objective = model.Objective()
    objective.SetMinimization()

    def variable(name, low, high, obj, binary=False):
        create = model.IntVar if binary else model.NumVar
        var = create(float(low), float(high), name)
        objective.SetCoefficient(var, float(obj))
        return var

    y, x, v = _build_scip(inst, lb, ub, variable, model.Add, model.Sum)
    if cols is not None and trace.remaining() > 0:
        model.SetHint(y + [var for row in x for var in row] + v, cols.tolist())
    remaining_ms = int(1000 * trace.remaining())
    if remaining_ms <= 0:  # Zero milliseconds disables the OR-Tools limit.
        return trace.finish()
    model.SetTimeLimit(remaining_ms)
    code = model.Solve(params)
    status = {model.OPTIMAL: "Optimal", model.FEASIBLE: "Feasible",
              model.INFEASIBLE: "Infeasible", model.UNBOUNDED: "Unbounded",
              model.NOT_SOLVED: "Not solved", model.MODEL_INVALID: "Invalid model",
              model.ABNORMAL: "Abnormal"}[code]
    # MPSolver exposes the terminal snapshot only. SCIP uses 1e20 for infinity.
    lower = objective.BestBound()
    if abs(lower) >= 1e20:
        lower = -inf
    if code not in (model.OPTIMAL, model.FEASIBLE):
        return trace.finish(status, lower)
    upper = objective.Value()
    if cols is not None:
        # SetHint has no acceptance return value. Check terminal quality only.
        obj = trace.warm_start_lp_obj
        trace.warm_start_accepted = upper <= obj + 1e-6 * max(1., obj)
    return trace.finish(status, lower, upper, [a.solution_value() for a in y],
                        [a.solution_value() for a in v], model.nodes())


def solve_mcnf_unified(
    inst: MCNFInstance,
    backend: str = "highs",
    time_limit: float = 30.0,
    mip_rel_gap: float = 0.02 / 1.02 - 1e-6,
    fixed_lb: np.ndarray | None = None,
    fixed_ub: np.ndarray | None = None,
    warm_start_y: np.ndarray | None = None,
) -> UnifiedSolveResult:
    """Solve within one wall budget. Warm hints are projected onto the binary mask.

    The gap is (U-L)/U on positive objectives. Raw terminal fields may be
    late. Both certification flags use only in-budget evidence, independent
    of native solver status. OR-Tools exposes only a terminal snapshot and
    warm-start acceptance there means matching or beating the LP objective.
    """
    start = monotonic()
    if backend not in ("highs", "scip"):
        raise ValueError(f"Unknown backend {backend!r}")
    if not 0 <= time_limit < inf or not 0 <= mip_rel_gap < 1:
        raise ValueError("require finite time_limit >= 0 and 0 <= mip_rel_gap < 1")

    def binary(values, name):
        array = np.asarray(values, dtype=float)
        if array.shape != (inst.n_arcs,) or not np.all((array == 0) | (array == 1)):
            raise ValueError(f"{name} must be a binary vector of length {inst.n_arcs}")
        return array

    lb = np.zeros(inst.n_arcs) if fixed_lb is None else binary(fixed_lb, "fixed_lb")
    ub = np.ones(inst.n_arcs) if fixed_ub is None else binary(fixed_ub, "fixed_ub")
    if np.any(lb > ub):
        raise ValueError("fixed_lb exceeds fixed_ub")
    warm = None if warm_start_y is None else np.clip(binary(warm_start_y, "warm_start_y"), lb, ub)
    trace = _Trace(backend, int(np.count_nonzero(lb == ub)), float(time_limit),
                   start=start, gap=float(mip_rel_gap),
                   warm_start_accepted=None if warm is None else False)
    if trace.remaining() <= 0:
        return trace.finish()
    if backend == "scip":
        scip = _optional("pyscipopt")
        trace.scip_binding = "pyscipopt" if scip is not None else "ortools_scip"
    cols = None
    if warm is not None:
        cols, upper = _complete_warm_start_lp(inst, warm, trace.remaining())
        if cols is not None:
            trace.warm_start_lp_obj = upper
            if trace.scip_binding != "ortools_scip":
                # The fixed-y LP provides a feasible incumbent, never a global dual.
                trace.record(-inf, upper, callback=False)
    args = (inst, lb, ub, cols, trace.gap, trace)
    if backend == "highs":
        return _highs(*args)
    if trace.remaining() <= 0:
        return trace.finish()
    return _pyscipopt(scip, *args) if scip is not None else _ortools(*args)
