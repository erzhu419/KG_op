"""Single-threaded strong-forcing FC-MCNF on HiGHS or SCIP.

The SCIP path has no import-time dependency on the HiGHS model builder.
Event times and wall_sec include model construction and warm-start completion.
Bounds are for the requested binary domain, including any supplied fixings.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
import json
from math import inf, isfinite, nextafter
from time import monotonic
from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:
    from .optionc_loose_lp_families import MCNFInstance


CSCallback = Callable[[float, float, float, int], tuple[str | None, float | None]]
# Common denominator and sparse (column, numerator) pairs for repaired x and v.
RepairedWitness = tuple[int, tuple[tuple[int, int], ...]]


def instance_sha256(inst) -> str:
    fields = {k: v.tolist() if isinstance(v, (np.ndarray, np.generic)) else v
              for k, v in vars(inst).items()}
    return sha256(json.dumps(fields, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def mask_sha256(lb, ub) -> str:
    return sha256(np.asarray([lb, ub], dtype=np.uint8).tobytes()).hexdigest()


class _FrozenList(list):
    """Keep the list interface and JSON representation without mutable receipt data."""
    def _reject(self, *args, **kwargs):
        raise TypeError("first delivery is immutable")

    __setitem__ = __delitem__ = __iadd__ = __imul__ = _reject
    append = clear = extend = insert = pop = remove = reverse = sort = _reject


@dataclass(frozen=True)
class FirstDeliveryReceipt:
    issued: bool
    issue_time_sec: float | None
    return_wall_sec: float
    cert_type: str | None
    bound_scope: str
    u_verified: float | None
    l_verified: float | None
    l_source: str | None
    pred_gap_at_issue: float | None
    y_vec: list[int] | None
    outsource_total: float | None
    max_primal_violation: float | None
    integrality_error: float | None
    primal_verified: bool
    mask_sha256: str
    instance_id: str
    solver_backend: str
    solver_status: str
    overdue_suppressed: bool
    col_values: tuple[float, ...] | None = None
    incumbent_time_sec: float | None = None
    instance_sha256: str = ""
    repaired_witness: RepairedWitness | None = None
    initial_full_lp_bound: float | None = None
    trigger_source: str | None = None

    def __post_init__(self):
        if self.y_vec is not None:
            object.__setattr__(self, "y_vec", _FrozenList(self.y_vec))
        if self.col_values is not None:
            object.__setattr__(self, "col_values", tuple(self.col_values))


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
    first_delivery: FirstDeliveryReceipt
    terminal_audit: dict | None
    in_budget_audit: dict | None
    solver_seed: int | None
    crossing_history: list[dict] = field(default_factory=list)


def _evidence_fraction(value):
    # Fraction(np.int64(...)) retains a fixed-width numerator on some Python
    # versions. Promote before doing any multiplication or subtraction.
    if isinstance(value, Fraction):
        return Fraction(int(value.numerator), int(value.denominator))
    if isinstance(value, np.integer):
        return Fraction(int(value))
    if isinstance(value, np.floating):
        return Fraction(*value.as_integer_ratio())
    return Fraction(value)


def delivery_gap_ok(upper, lower, restricted_domain=False):
    """Apply the decimal contract exactly to the supplied solver evidence."""
    if upper is None or lower is None or not (0 < lower < inf and 0 < upper < inf):
        return False
    upper, lower = _evidence_fraction(upper), _evidence_fraction(lower)
    return lower <= upper and (101 if restricted_domain else 100) * upper <= 102 * lower


def _scaled_integers(*vectors):
    """Represent binary64 values exactly in common units (all denominators divide max)."""
    ratios = [[float(x).as_integer_ratio() for x in vec] for vec in vectors]
    unit = max(q for vec in ratios for _, q in vec)
    return unit, [[p * (unit // q) for p, q in vec] for vec in ratios]


def _routed_cost(inst, flows, capacities, demand, prices, penalty):
    """Conservative recourse when tolerance-sized residuals remain.

    Extract paths in commodity and arc order, discard circulations, trim to
    exact remaining demand/capacity and outsource every remaining unit. All
    arithmetic is integer, including prices. No LP solve or new evidence.
    """
    total = 0
    repaired = {}
    for k, flow in enumerate(flows):
        source, sink = int(inst.comm_o[k]), int(inst.comm_d[k])
        outgoing = [[] for _ in range(inst.n_nodes)]
        for e in flow:
            outgoing[inst.arc_u[e]].append(e)
        unmet = demand[k]
        while unmet > 0:
            queue = deque([source])
            parent = {source: None}
            while queue and sink not in parent:
                for e in outgoing[queue.popleft()]:
                    head = int(inst.arc_v[e])
                    if capacities[e] and flow[e] and head not in parent:
                        parent[head] = e
                        queue.append(head)
            if sink not in parent:
                break
            path = []
            node = sink
            amount = unmet
            while node != source:
                e = parent[node]
                path.append(e)
                node = int(inst.arc_u[e])
                amount = min(amount, flow[e], capacities[e])
            for e in path:
                capacities[e] -= amount
                flow[e] -= amount
                total += prices[e] * amount
                col = inst.n_arcs + e * inst.n_comm + k
                repaired[col] = repaired.get(col, 0) + amount
            unmet -= amount
        total += unmet * penalty
        if unmet:
            repaired[inst.n_arcs * (1 + inst.n_comm) + k] = unmet
    return total, tuple(sorted(repaired.items()))


def verify_mcnf_primal_solution(inst, col_values, fixed_lb=None, fixed_ub=None) -> dict:
    """Independently audit the original [y, arc-major x, v] vector.

    The immutable columns can be replayed without access to the solver. Only
    y is rounded for feasibility. Check signed flows before discarding any
    negative noise. Price the witness with exact dyadic arithmetic and round
    the final upper bound toward +infinity.
    """
    e, k = inst.n_arcs, inst.n_comm
    audit = dict(primal_verified=False, valid=False, cost=None, y_vec=None, col_values=None,
                 outsource_total=None, max_primal_violation=None, max_violation=None,
                 integrality_error=None)
    try:
        cols = np.asarray(col_values, dtype=float)
        lb = np.zeros(e) if fixed_lb is None else np.asarray(fixed_lb, dtype=float)
        ub = np.ones(e) if fixed_ub is None else np.asarray(fixed_ub, dtype=float)
    except (ValueError, TypeError, OverflowError):
        return audit
    if (cols.shape != (e + e*k + k,) or not np.isfinite(cols).all()
            or any(a.shape != (e,) or not np.all((a == 0) | (a == 1)) for a in (lb, ub))):
        return audit
    y = np.rint(cols[:e])
    error = float(np.max(np.abs(y - cols[:e])))
    audit["integrality_error"] = error
    if error > 1e-6 or np.any(y < lb) or np.any(y > ub):
        return audit

    # Scale only nonzero flows. The same exact residual checks apply even
    # with cancellation, tiny negative entries or very large demands.
    x = cols[e:-k]
    indices = np.flatnonzero(x)
    unit, (dem, cap, v, values) = _scaled_integers(
        inst.comm_dem, inst.arc_cap, cols[-k:], x[indices])
    capacity = [u if bit else 0 for bit, u in zip(y, cap)]
    balance = [[0] * k for _ in range(inst.n_nodes)]
    load = [0] * e
    flows = [{} for _ in range(k)]
    violation = 0
    for i, q in zip(indices.tolist(), values):
        a, b = divmod(i, k)
        load[a] += q
        balance[inst.arc_u[a]][b] += q
        balance[inst.arc_v[a]][b] -= q
        violation = max(violation, -q, q - min(capacity[a], dem[b]))
        if q > 0:
            flows[b][a] = q
    for b, q in enumerate(v):
        balance[inst.comm_o[b]][b] += q - dem[b]
        balance[inst.comm_d[b]][b] -= q - dem[b]
        violation = max(violation, -q, q - dem[b])
    violation = max(violation, max(q - u for q, u in zip(load, capacity)),
                    max(abs(r) for row in balance for r in row))
    try:
        audit["max_primal_violation"] = audit["max_violation"] = violation / unit
    except OverflowError:
        return audit
    if violation * 1_000_000 > unit:
        return audit

    scale, (fixed, prices, penalty) = _scaled_integers(
        inst.fixed_cost, inst.var_cost, [inst.outsource_penalty])
    variable = (sum(prices[a] * q for flow in flows for a, q in flow.items())
                + penalty[0] * sum(max(0, q) for q in v))
    audit["repaired_witness"] = None
    if violation:
        repaired_cost, witness = _routed_cost(inst, flows, capacity, dem, prices, penalty[0])
        variable = max(variable, repaired_cost)
        audit["repaired_witness"] = (unit, witness)
    total = unit * sum(p for bit, p in zip(y, fixed) if bit) + variable
    exact = Fraction(total, unit * scale)
    try:
        cost = float(exact)
    except OverflowError:
        return audit
    if Fraction(cost) < exact:
        cost = nextafter(cost, inf)
    if isfinite(cost):
        audit.update(primal_verified=True, valid=True, cost=cost, y_vec=y.astype(int).tolist(),
                     outsource_total=sum(v) / unit, col_values=tuple(cols.tolist()))
    return audit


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
    if not (0 < lower < inf and 0 < upper < inf):
        return False
    upper, lower = _evidence_fraction(upper), _evidence_fraction(lower)
    return lower <= upper and upper - lower <= _evidence_fraction(gap) * upper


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
    l_source: str | None = None
    crossing_history: list[dict] = field(default_factory=list)
    inst: MCNFInstance | None = None
    lb: np.ndarray | None = None
    ub: np.ndarray | None = None
    restricted_domain: bool = False
    solver_seed: int | None = None
    cs_callback: CSCallback | None = None
    initial_full_lp_bound: float | None = None
    stop_on_delivery: bool = True
    first_delivery: FirstDeliveryReceipt = field(init=False)
    in_budget_audit: dict | None = None
    terminal_audit: dict | None = None
    last_elapsed: float = 0.

    def __post_init__(self):
        n = self.inst.n_arcs if self.inst is not None else 0
        self.lb = np.zeros(n) if self.lb is None else np.asarray(self.lb).copy()
        self.ub = np.ones(n) if self.ub is None else np.asarray(self.ub).copy()
        # Legacy callers may pass a mask without a domain flag. Such a
        # model can never supply a full-domain bound.
        if self.n_fixed or np.any(self.lb == self.ub):
            self.restricted_domain = True
        if self.restricted_domain and self.cs_callback is not None:
            raise ValueError("CS requires the full domain")
        if self.initial_full_lp_bound is not None and (
                self.restricted_domain or not 0 < self.initial_full_lp_bound < inf):
            raise ValueError("initial_full_lp_bound requires a positive finite full-domain LP")
        self.first_delivery = FirstDeliveryReceipt(
            issued=False, issue_time_sec=None, return_wall_sec=0., cert_type=None,
            bound_scope="restricted_domain" if self.restricted_domain else "full_domain",
            u_verified=None, l_verified=None, l_source=None, pred_gap_at_issue=None,
            y_vec=None, outsource_total=None, max_primal_violation=None,
            integrality_error=None, primal_verified=False, mask_sha256=mask_sha256(self.lb, self.ub),
            instance_id=self.inst.instance_id if self.inst is not None else "",
            instance_sha256=instance_sha256(self.inst) if self.inst is not None else "",
            initial_full_lp_bound=self.initial_full_lp_bound,
            solver_backend=self.backend, solver_status="pending", overdue_suppressed=False)

    def remaining(self):
        return self.limit - (monotonic() - self.start)

    def _log_crossing(self, event, decision, trigger, prediction=None, certified=False):
        """Keep effective changes through first issue, including pre-dual ticks."""
        if self.inst is None or not (self.bounds or self.incumbents):
            return
        upper = self.incumbents[-1][1] if self.incumbents else None
        lower = self.bounds[-1][1] if self.bounds else None
        if self.crossing_history:
            last = self.crossing_history[-1]
            if (last["u"] == upper and last["l"] == lower and last["prediction"] == prediction
                    and last["trigger_source"] == trigger and last["certified"] == certified):
                return
        self.crossing_history.append(dict(
            event_sec=event, elapsed_sec=decision, u=upper, l=lower, l_source=self.l_source,
            prediction=None if prediction is None else float(prediction),
            trigger_source=trigger, certified=bool(certified)))

    def _consider(self, elapsed, nodes, terminal, callback):
        audit = self.in_budget_audit
        if self.first_delivery.issued:
            return elapsed
        trigger = "terminal" if terminal else "callback" if callback else "warm_start_lp"
        if audit is None:
            self._log_crossing(elapsed, elapsed, trigger)
            return elapsed
        upper = audit["cost"]
        lower = self.bounds[-1][1] if self.bounds else -inf
        deterministic = delivery_gap_ok(upper, lower, self.restricted_domain)
        reason = prediction = None
        if self.cs_callback is not None:
            # Calibration and live prediction observe identical prefixes,
            # including the warm LP, pre-dual ticks and deterministic ties.
            reason, prediction = self.cs_callback(elapsed, upper, lower, int(nodes))
            if prediction is not None and not 0 <= prediction < inf:
                prediction = None
        statistical = (reason == "conformal_early_stop" and prediction is not None
                       and 0 < lower <= upper < inf and not self.restricted_domain)
        # Read the clock only after completing the independent audit, exact
        # predicate and prediction. A callback can itself cross the deadline.
        now = monotonic() - self.start
        certified = (elapsed <= now <= self.limit and (self.stop_on_delivery or terminal)
                     and (deterministic or statistical))
        self._log_crossing(elapsed, now, trigger, prediction, certified)
        if certified:
            # The solver certifies only the supplied domain. A calibration
            # guarantee, if applicable, is a separate population statement.
            kind = "deterministic_restricted" if self.restricted_domain else "deterministic_global"
            self.first_delivery = replace(
                self.first_delivery, issued=True, issue_time_sec=now,
                cert_type=kind if deterministic else "conformal_early_stop",
                u_verified=upper, l_verified=lower, l_source=self.l_source,
                pred_gap_at_issue=prediction, y_vec=audit["y_vec"],
                outsource_total=audit["outsource_total"],
                max_primal_violation=audit["max_primal_violation"],
                integrality_error=audit["integrality_error"], primal_verified=True,
                col_values=audit["col_values"], incumbent_time_sec=audit["elapsed_sec"],
                trigger_source=trigger,
                repaired_witness=audit["repaired_witness"])
        return now

    def record(self, lower, upper, nodes=0, *, callback=True, col_values=None,
               terminal=False, bound_scope=None):
        if bound_scope is not None and bound_scope != self.first_delivery.bound_scope:
            raise ValueError("dual bound from the wrong domain")
        audit = None
        if self.inst is not None and col_values is not None:
            audit = verify_mcnf_primal_solution(self.inst, col_values, self.lb, self.ub)
        elapsed = monotonic() - self.start
        if audit is not None:
            audit["elapsed_sec"] = elapsed
            if terminal:
                self.terminal_audit = audit
        if not self.last_elapsed <= elapsed <= self.limit:
            return elapsed
        source = "native_restricted_dual" if self.restricted_domain else "native_full_dual"
        if callback:
            self.n_primal_callbacks += int(col_values is not None)
            self.n_dual_callbacks += int(isfinite(lower))
            # Full-domain EB arms share the same lower bound. The unfixed
            # feature LP provides a valid initial full-domain lower bound.
            if self.initial_full_lp_bound is not None and (
                    not isfinite(lower) or lower < self.initial_full_lp_bound):
                lower = self.initial_full_lp_bound
                source = "initial_full_lp"
        if self.inst is not None:
            # Scalar progress can improve a dual, never create a primal.
            upper = audit["cost"] if audit and audit["primal_verified"] else inf
        if isfinite(upper) and (not self.incumbents or upper <= self.incumbents[-1][1]):
            # Prefer the native vector at this tick on a tie with a warm LP.
            if not self.incumbents or upper < self.incumbents[-1][1]:
                self.incumbents.append((elapsed, float(upper)))
            self.in_budget_audit = audit
        if isfinite(lower) and (not self.bounds or lower > self.bounds[-1][1]):
            self.bounds.append((elapsed, float(lower), int(nodes)))
            self.l_source = source
        self.last_elapsed = self._consider(elapsed, nodes, terminal, callback)
        return self.last_elapsed

    def finish(self, status="Time limit reached", lower=-inf, upper=inf, y=None, v=None, nodes=0,
               *, col_values=None):
        # Keep the raw terminal snapshot for diagnostics even after the deadline.
        wall = self.record(lower, upper, nodes, callback=False, col_values=col_values, terminal=True)
        if col_values is not None and self.inst is not None:
            y, v = col_values[:self.inst.n_arcs], col_values[-self.inst.n_comm:]
        lo = self.bounds[-1][1] if self.bounds else -inf
        hi = self.incumbents[-1][1] if self.incumbents else inf
        delivery = replace(self.first_delivery, return_wall_sec=wall, solver_status=status,
                           overdue_suppressed=wall > self.limit and not self.first_delivery.issued)
        # Preserve the diagnostic scalar-only trace API. A real model never
        # gets certification from a scalar or a status.
        scalar = self.inst is None and wall <= self.limit and _certified_gap(lo, hi, self.gap)
        certified = delivery.issued or scalar
        return UnifiedSolveResult(
            backend=self.backend, status=status, wall_sec=wall, time_limit=self.limit,
            l_final=float(lower), u_final=float(upper), rel_gap=_relative_gap(lower, upper),
            y_final=None if y is None else np.rint(y).astype(int).tolist(),
            outsource_total=inf if v is None else float(np.sum(v)),
            incumbent_events=self.incumbents, bound_events=self.bounds,
            n_fixed_binaries=self.n_fixed, in_budget_l_final=lo, in_budget_u_final=hi,
            in_budget_rel_gap=_relative_gap(lo, hi),
            certified_gap_ok=certified and delivery.cert_type != "conformal_early_stop",
            certified_in_budget=certified,
            has_preterminal_events=bool(self.n_primal_callbacks or self.n_dual_callbacks),
            n_primal_callbacks=self.n_primal_callbacks, n_dual_callbacks=self.n_dual_callbacks,
            scip_binding=self.scip_binding, warm_start_lp_obj=self.warm_start_lp_obj,
            warm_start_accepted=self.warm_start_accepted, first_delivery=delivery,
            terminal_audit=self.terminal_audit, in_budget_audit=self.in_budget_audit,
            solver_seed=self.solver_seed, crossing_history=self.crossing_history,
        )


def _complete_warm_start_lp(inst, warm_y, *, deadline, solver_seed=None):
    """Return the optimal fixed-y columns [y, x (arc-major), v] and objective.

    Charge imports and LP construction before passing the residual time to
    the solver. An incomplete LP never supplies a partial hint.
    """
    if monotonic() >= deadline:
        return None, inf
    if _optional("highspy") is not None:
        from .optionc_loose_lp_families import build_mcnf_highs, solve_lp_value

        lp, _ = build_mcnf_highs(inst, lp_relaxation=True, fixed_y=warm_y)
        if solver_seed is not None:
            lp.setOptionValue("random_seed", solver_seed)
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

    errors = []

    def callback(event, improving=False):
        if not errors and not trace.first_delivery.issued:
            try:
                out = event.data_out
                # The native memoryview is valid only during this callback.
                trace.record(out.mip_dual_bound, out.mip_primal_bound, out.mip_node_count,
                             col_values=out.mip_solution if improving else None)
            except Exception as exc:
                errors.append(exc)
        if errors or trace.first_delivery.issued or trace.remaining() <= 0:
            # highspy exposes data_in.user_interrupt through event.interrupt().
            # Repeat at the next interrupt hook if the improving hook lacks input.
            event.interrupt()

    if trace.remaining() <= 0:
        return trace.finish()
    model, _ = build_mcnf_highs(inst, bin_lb_ub=(lb, ub))
    if trace.solver_seed is not None:
        if model.setOptionValue("random_seed", trace.solver_seed) != highspy.HighsStatus.kOk:
            raise RuntimeError("HiGHS rejected the solver seed")
    if cols is not None and trace.remaining() > 0:
        hint = highspy.HighsSolution()
        hint.col_value = cols.tolist()
        trace.warm_start_accepted = model.setSolution(hint) == highspy.HighsStatus.kOk
    model.cbMipImprovingSolution.subscribe(lambda event: callback(event, improving=True))
    model.cbMipInterrupt.subscribe(callback)
    _configure_highs_gap(model, gap)
    remaining = trace.remaining()
    if remaining <= 0:
        return trace.finish()
    model.setOptionValue("time_limit", remaining)
    run_status = model.run()
    if errors:
        raise errors[0]
    if run_status == highspy.HighsStatus.kError:
        raise RuntimeError("HiGHS failed to solve the FC-MCNF model")
    info = model.getInfo()
    status = model.modelStatusToString(model.getModelStatus())
    # The LP hint can be a verified in-budget incumbent even when the solver
    # returns no terminal vector. Keep those two kinds of evidence separate.
    if info.primal_solution_status != highspy.kSolutionStatusFeasible:
        return trace.finish(status, info.mip_dual_bound, nodes=info.mip_node_count)
    return trace.finish(status, info.mip_dual_bound, info.objective_function_value,
                        nodes=info.mip_node_count, col_values=model.getSolution().col_value)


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
    if trace.solver_seed is not None:
        for name in ("randomseedshift", "lpseed", "permutationseed"):
            model.setIntParam(f"randomization/{name}", trace.solver_seed)
    _configure_scip_gap(model, gap)
    infinity = model.infinity()
    events = scip.SCIP_EVENTTYPE
    mask = events.BESTSOLFOUND | events.NODESOLVED | getattr(events, "DUALBOUNDIMPROVED", 0)
    errors = []

    class Progress(scip.Eventhdlr):
        def eventinit(self):
            self.model.catchEvent(mask, self)

        def eventexit(self):
            self.model.dropEvent(mask, self)

        def eventexec(self, event):
            if not errors and not trace.first_delivery.issued:
                try:
                    primal = event.getType() == events.BESTSOLFOUND
                    best = self.model.getBestSol() if primal else None
                    lo = self.model.getDualbound()
                    trace.record(lo if abs(lo) < infinity else -inf,
                                 self.model.getPrimalbound() if primal else inf,
                                 self.model.getNNodes(),
                                 col_values=[best[a] for a in all_vars] if best is not None else None)
                except Exception as exc:
                    # PySCIPOpt dispatches events from C. Re-raise in Python
                    # after interruption instead of losing a callback error.
                    errors.append(exc)
            if errors or trace.first_delivery.issued or trace.remaining() <= 0:
                self.model.interruptSolve()

    model.includeEventhdlr(Progress(), "mcnf_progress", "Primal and dual progress")

    def variable(name, low, high, obj, binary=False):
        return model.addVar(name, vtype="B" if binary else "C",
                            lb=float(low), ub=float(high), obj=float(obj))

    y, x, v = _build_scip(inst, lb, ub, variable, model.addCons, scip.quicksum)
    all_vars = y + [var for row in x for var in row] + v
    if cols is not None and trace.remaining() > 0:
        sol = model.createSol()
        for var, val in zip(all_vars, cols, strict=True):
            model.setSolVal(sol, var, float(val))
        trace.warm_start_accepted = bool(model.addSol(sol, free=True))
    remaining = trace.remaining()
    if remaining <= 0:
        return trace.finish()
    model.setRealParam("limits/time", remaining)
    model.optimize()
    if errors:
        raise errors[0]
    raw = str(model.getStatus())
    status = {"optimal": "Optimal", "gaplimit": "Gap limit reached",
              "timelimit": "Time limit reached", "infeasible": "Infeasible"}.get(raw, raw)
    lower = model.getDualbound()
    if abs(lower) >= infinity:
        lower = -inf
    best = model.getBestSol()
    if best is None:
        return trace.finish(status, lower, nodes=model.getNNodes())
    return trace.finish(status, lower, model.getSolObjVal(best), nodes=model.getNNodes(),
                        col_values=[best[a] for a in all_vars])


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
    all_vars = y + [var for row in x for var in row] + v
    return trace.finish(status, lower, upper, nodes=model.nodes(),
                        col_values=[a.solution_value() for a in all_vars])


def solve_mcnf_unified(
    inst: MCNFInstance,
    backend: str = "highs",
    time_limit: float = 30.0,
    mip_rel_gap: float = 2 / 102,
    fixed_lb: np.ndarray | None = None,
    fixed_ub: np.ndarray | None = None,
    warm_start_y: np.ndarray | None = None,
    *,
    restricted_domain: bool = False,
    require_pyscipopt: bool = False,
    solver_seed: int | None = None,
    cs_callback: CSCallback | None = None,
    origin_mono: float | None = None,
    pre_elapsed_sec: float = 0.0,
    stop_on_delivery: bool | None = None,
    initial_full_lp_bound: float | None = None,
) -> UnifiedSolveResult:
    """Solve within one wall budget. Warm hints are projected onto the binary mask.

    Native gaps use (U-L)/U. All fixed masks imply a restricted domain.
    Online runs interrupt at the first verified delivery. For independent
    reference or probe collection set stop_on_delivery=False to record
    progress without early issuance. This is also the legacy zero-gap mode.
    OR-Tools exposes terminal evidence only and hint acceptance there
    means matching or beating the LP objective.

    Pass origin_mono from before preprocessing to charge all intervening
    time. The legacy pre_elapsed_sec offset is only for standalone callers
    with no shared origin. Unfixed arms may supply the optimal feature LP
    objective on this same instance as initial_full_lp_bound.
    Incorporate it starting at the first native MIP event, identically for
    calibration and deployment. As with MIP duals, solver validity is assumed.
    """
    entry = monotonic()
    if backend not in ("highs", "scip"):
        raise ValueError(f"Unknown backend {backend!r}")
    if not 0 <= time_limit < inf or not 0 <= mip_rel_gap < 1:
        raise ValueError("require finite time_limit >= 0 and 0 <= mip_rel_gap < 1")
    if not 0 <= pre_elapsed_sec < inf:
        raise ValueError("require finite pre_elapsed_sec >= 0")
    if origin_mono is None:
        origin_mono = entry - pre_elapsed_sec
    elif pre_elapsed_sec or not isfinite(origin_mono) or origin_mono > entry:
        raise ValueError("require a finite past origin_mono without pre_elapsed_sec")
    if solver_seed is not None:
        if not isinstance(solver_seed, (int, np.integer)) or not 0 <= solver_seed < 2**31:
            raise ValueError("solver_seed must be a nonnegative signed 32-bit integer")
        solver_seed = int(solver_seed)
    if stop_on_delivery is None:
        stop_on_delivery = mip_rel_gap > 0 or cs_callback is not None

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
                   start=origin_mono, gap=float(mip_rel_gap), inst=inst, lb=lb, ub=ub,
                   solver_seed=solver_seed, cs_callback=cs_callback, restricted_domain=restricted_domain,
                   stop_on_delivery=stop_on_delivery, initial_full_lp_bound=initial_full_lp_bound)
    if stop_on_delivery:
        trace.gap = min(trace.gap, (1 if trace.restricted_domain else 2) / 102)
    if backend == "scip":
        scip = _optional("pyscipopt")
        if scip is None and (require_pyscipopt or cs_callback is not None):
            raise ImportError("PySCIPOpt is required for this SCIP run")
        trace.scip_binding = "pyscipopt" if scip is not None else "ortools_scip"
    if entry - origin_mono >= time_limit or trace.remaining() <= 0:
        return trace.finish()
    cols = None
    if warm is not None:
        cols, upper = _complete_warm_start_lp(inst, warm, deadline=origin_mono + time_limit,
                                              solver_seed=solver_seed)
        if cols is not None:
            trace.warm_start_lp_obj = upper
            if trace.scip_binding != "ortools_scip":
                # The fixed-y LP provides a feasible incumbent, never a global dual.
                trace.record(-inf, upper, callback=False, col_values=cols)
    args = (inst, lb, ub, cols, trace.gap, trace)
    if backend == "highs":
        result = _highs(*args)
    elif trace.remaining() <= 0:
        result = trace.finish()
    else:
        result = _pyscipopt(scip, *args) if scip is not None else _ortools(*args)
    # Include backend teardown in the resource clock without moving issue time.
    result.wall_sec = monotonic() - trace.start
    result.first_delivery = replace(result.first_delivery, return_wall_sec=result.wall_sec)
    return result
