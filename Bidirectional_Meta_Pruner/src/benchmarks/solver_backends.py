"""Single-threaded strong-forcing FC-MCNF on HiGHS or SCIP.

The SCIP path has no import-time dependency on the HiGHS model builder.
Event times and wall_sec include model construction and warm-start completion.
Bounds are for the requested binary domain, including any supplied fixings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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


@dataclass
class _Trace:
    backend: str
    n_fixed: int
    limit: float
    start: float = field(default_factory=monotonic)
    incumbents: list[tuple[float, float]] = field(default_factory=list)
    bounds: list[tuple[float, float, float]] = field(default_factory=list)

    def remaining(self):
        return self.limit - (monotonic() - self.start)

    def record(self, lower, upper, nodes=0):
        elapsed = monotonic() - self.start
        if isfinite(upper) and (not self.incumbents or upper < self.incumbents[-1][1]):
            self.incumbents.append((elapsed, float(upper)))
        if isfinite(lower) and (not self.bounds or lower > self.bounds[-1][1]):
            self.bounds.append((elapsed, float(lower), int(nodes)))
        return elapsed

    def finish(self, status="Time limit reached", lower=-inf, upper=inf, y=None, v=None, nodes=0):
        # Include final/presolve-only discoveries even without a callback.
        wall = self.record(lower, upper, nodes)
        gap = inf
        if isfinite(upper) and isfinite(lower):
            gap = max(0.0, upper - lower) / max(abs(upper), 1e-12)
        return UnifiedSolveResult(
            self.backend, status, wall, float(lower), float(upper),
            None if y is None else np.rint(y).astype(int).tolist(),
            self.incumbents, self.bounds, self.n_fixed, float(gap),
            inf if v is None else float(np.sum(v)),
        )


def _highs(inst, lb, ub, warm, gap, trace):
    import highspy
    from .optionc_loose_lp_families import build_mcnf_highs, solve_lp_value

    cols, upper = None, inf
    if warm is not None:
        lp, _ = build_mcnf_highs(inst, lp_relaxation=True, fixed_y=warm)
        obj, values = solve_lp_value(lp, time_limit=trace.remaining())
        if isfinite(obj):
            cols, upper = values, obj
            trace.record(-inf, upper)  # Fixed-y LP gives no global lower bound.

    def timeout():
        if cols is None:
            return trace.finish()
        return trace.finish(upper=upper, y=warm, v=cols[-inst.n_comm:])

    def callback(event):
        out = event.data_out
        trace.record(out.mip_dual_bound, out.mip_primal_bound, out.mip_node_count)

    if trace.remaining() <= 0:
        return timeout()
    model, _ = build_mcnf_highs(inst, bin_lb_ub=(lb, ub), warm_start_col_value=cols)
    model.cbMipImprovingSolution.subscribe(callback)
    model.cbMipInterrupt.subscribe(callback)
    model.setOptionValue("mip_rel_gap", gap)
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
    return y, v


def _pyscipopt(scip, inst, lb, ub, warm, gap, trace):
    model = scip.Model()
    model.hideOutput()
    model.setIntParam("parallel/maxnthreads", 1)
    model.setIntParam("lp/threads", 1)
    model.setRealParam("limits/gap", gap)
    infinity = model.infinity()
    events = scip.SCIP_EVENTTYPE
    mask = events.BESTSOLFOUND | getattr(events, "DUALBOUNDIMPROVED", events.NODESOLVED)

    class Progress(scip.Eventhdlr):
        def eventinit(self):
            self.model.catchEvent(mask, self)

        def eventexit(self):
            self.model.dropEvent(mask, self)

        def eventexec(self, event):
            lo, hi = self.model.getDualbound(), self.model.getPrimalbound()
            trace.record(lo if abs(lo) < infinity else -inf,
                         hi if abs(hi) < infinity else inf, self.model.getNNodes())

    model.includeEventhdlr(Progress(), "mcnf_progress", "Primal and dual progress")

    def variable(name, low, high, obj, binary=False):
        return model.addVar(name, vtype="B" if binary else "C",
                            lb=float(low), ub=float(high), obj=float(obj))

    y, v = _build_scip(inst, lb, ub, variable, model.addCons, scip.quicksum)
    if warm is not None:
        hint = model.createPartialSol()
        for var, val in zip(y, warm):
            model.setSolVal(hint, var, float(val))
        model.addSol(hint)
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


def _ortools(inst, lb, ub, warm, gap, trace):
    lp = _optional("ortools.linear_solver.pywraplp")
    model = lp.Solver.CreateSolver("SCIP") if lp is not None else None
    if model is None:
        raise ImportError("SCIP requires PySCIPOpt or an OR-Tools build with SCIP")
    if model.SetNumThreads(1) is False:
        raise RuntimeError("OR-Tools SCIP rejected the single-thread setting")
    if not model.SetSolverSpecificParametersAsString(f"limits/gap = {gap:.17g}"):
        raise RuntimeError("OR-Tools SCIP rejected limits/gap")
    params = lp.MPSolverParameters()
    params.SetDoubleParam(params.RELATIVE_MIP_GAP, gap)
    objective = model.Objective()
    objective.SetMinimization()

    def variable(name, low, high, obj, binary=False):
        create = model.IntVar if binary else model.NumVar
        var = create(float(low), float(high), name)
        objective.SetCoefficient(var, float(obj))
        return var

    y, v = _build_scip(inst, lb, ub, variable, model.Add, model.Sum)
    if warm is not None:
        model.SetHint(y, warm.tolist())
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
    return trace.finish(status, lower, objective.Value(), [a.solution_value() for a in y],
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

    rel_gap uses the incumbent denominator on both backends. A native Optimal
    status may be tolerance-based. Missing incumbent means y_final=None and
    infinite u_final, rel_gap and outsource_total.
    """
    if backend not in ("highs", "scip"):
        raise ValueError(f"Unknown backend {backend!r}")
    if not isfinite(time_limit) or time_limit < 0 or not isfinite(mip_rel_gap) or mip_rel_gap < 0:
        raise ValueError("time_limit and mip_rel_gap must be finite and nonnegative")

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
    trace = _Trace(backend, int(np.count_nonzero(lb == ub)), float(time_limit))
    if time_limit == 0:
        return trace.finish()
    args = (inst, lb, ub, warm, float(mip_rel_gap), trace)
    if backend == "highs":
        return _highs(*args)
    scip = _optional("pyscipopt")
    return _pyscipopt(scip, *args) if scip is not None else _ortools(*args)
