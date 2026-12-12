"""Small, single-process reconstruction of the all-start ordered control.

Use one absolute process CPU deadline and a separate hard external guard.
This library never launches another process or reads any instance or archive.
"""
from fractions import Fraction
from math import floor, isfinite, isnan
from time import process_time

import highspy as hs
import numpy as np
from pyscipopt import Model, quicksum

from bracket import bracket
from order_bounds import Prepared
from reduced import assemble
from warm import exact_score, warm


class Incomplete(RuntimeError):
    """No valid full-arm conclusion. Preserve earlier checkpoint events."""


def _left(deadline, phase):
    remain = deadline-process_time()
    if not isfinite(remain) or remain <= 0:
        raise Incomplete('CPU limit during '+phase)
    return remain


def _ok(status):
    if status != hs.HighsStatus.kOk:
        raise Incomplete(f'HiGHS returned {status}')


def _linear(system, n, deadline):
    A, b, c = system
    lp = hs.HighsLp()
    lp.num_row_, lp.num_col_ = A.shape
    lp.sense_ = hs.ObjSense.kMaximize
    lp.col_cost_ = c
    lp.col_lower_ = np.zeros(len(c))
    lp.col_upper_ = np.r_[np.ones(n), np.full(len(c)-n, hs.kHighsInf)]
    lp.row_lower_ = np.full(len(b), -hs.kHighsInf)
    lp.row_upper_ = b
    matrix = lp.a_matrix_
    matrix.format_ = hs.MatrixFormat.kRowwise
    matrix.start_ = A.indptr
    matrix.index_ = A.indices
    matrix.value_ = A.data
    solver = hs.Highs()
    for key, value in [('output_flag', False), ('threads', 1), ('parallel', 'off'),
                       ('random_seed', 0)]:
        _ok(solver.setOptionValue(key, value))
    _ok(solver.passModel(lp))
    _ok(solver.setOptionValue('time_limit', _left(deadline, 'LP build')))
    flag = solver.run()
    status = solver.getModelStatus()
    if status != hs.HighsModelStatus.kOptimal:
        raise Incomplete(f'incomplete continuous order evaluation {status}')
    _ok(flag)
    solution = solver.getSolution()
    val = solver.getObjectiveValue()
    if not (solution.value_valid and solution.dual_valid and isfinite(val)):
        raise Incomplete('invalid LP solution')
    return val, solution.col_value[:n], solution.row_dual


def _lift(system, x):
    A, _, c = system
    n = len(x)
    m = (n-1)*(n-2)//2
    vec = np.zeros(len(c))
    vec[:n] = x
    vec[n:n+m] = np.maximum((A @ vec)[1:1+m], 0)
    vec[n+m:] = np.maximum((A @ vec)[1+m:], 0)
    return vec


def _binary(system, x, deadline, checkpoint, finish_reserve):
    A, b, c = system
    n = len(x)
    model = Model()
    model.hideOutput()
    model.setIntParam('timing/clocktype', 1)
    model.setIntParam('parallel/maxnthreads', 1)
    model.setIntParam('lp/threads', 1)
    variables = [model.addVar(vtype='B' if j<n else 'C', lb=0, obj=float(a))
                 for j, a in enumerate(c)]
    model.setMaximize()
    for r in range(len(b)):
        model.addCons(quicksum(float(A.data[k])*variables[A.indices[k]]
                              for k in range(A.indptr[r], A.indptr[r+1])) <= float(b[r]))
    candidate = model.createSol()
    for v, val in zip(variables, _lift(system,x)):
        model.setSolVal(candidate,v,float(val))
    if not model.checkSol(candidate, printreason=False, completely=True, original=True):
        raise Incomplete('rejected lift of feasible start')
    if not model.addSol(candidate):
        raise Incomplete('SCIP did not store warm solution')
    checkpoint(dict(stage='warm_submitted'))
    model.setRealParam('limits/time', _left(deadline-finish_reserve, 'MIP build'))
    model.optimize()
    status = str(model.getStatus())
    if status not in ('optimal', 'timelimit'):
        raise Incomplete(f'unexpected SCIP status {status}')
    sol = model.getBestSol()
    if sol is None:
        raise Incomplete('lost primal solution')
    values = [model.getSolVal(sol,v) for v in variables[:n]]
    if not all(map(isfinite, values)):
        raise Incomplete('invalid solution')
    bits = tuple(round(v) for v in values)
    if any(z not in (0,1) or abs(v-z)>1e-6 for v,z in zip(values,bits)):
        raise Incomplete('nonintegral solution')
    dual = model.getDualbound()
    if isnan(dual) or dual <= -model.infinity() or (
            status == 'optimal' and (not isfinite(dual) or model.isInfinity(abs(dual)))):
        raise Incomplete('invalid dual bound')
    return (bits, status, float(model.getSolObjVal(sol)),
            None if not isfinite(dual) or model.isInfinity(abs(dual)) else float(dual))


def _check_score(score, lb, upper, mipval, dual):
    # Convert the report exactly, never coerce an integer total to binary64.
    quarter = Fraction(1,4)
    if (not isfinite(mipval) or abs(Fraction.from_float(mipval)-score) >= quarter
            or score < lb or score > upper or (dual is not None and
            (not isfinite(dual) or Fraction.from_float(dual) < score-quarter))):
        raise Incomplete('MIP result inconsistent with integer evaluation')


def evaluate(C, P, D, W, B, *, deadline, finish_reserve=0.25, checkpoint=lambda event: None):
    """Evaluate all starts. deadline is absolute process_time, set before setup.

    checkpoint receives JSON-safe events during the call, including a bound
    per successful order. A caller must reject any overrun and preserve partial
    events without presenting them as a completed all-start selection.
    """
    _left(deadline, 'entry')
    if not isfinite(finish_reserve) or finish_reserve < 0:
        raise ValueError('invalid reserve')
    start, lb = warm(C,P,D,W,B)
    n = len(start)
    if n < 2 or max(map(int,W)) > int(B):
        raise ValueError('at least two individually feasible items required')
    # Use the already validated, original integer order. Do not coerce via floats.
    C = np.asarray(C) if isinstance(C,np.ndarray) else np.asarray(C,dtype=object)
    W = np.asarray(W) if isinstance(W,np.ndarray) else np.asarray(W,dtype=object)
    B = int(B)
    checkpoint(dict(stage='warm', bits=start, score=lb))
    obj = Prepared(P,D,W)
    best = None
    lo, hi = [], []
    for first in range(n):
        _left(deadline, 'ordering')
        order = obj.order_for(first)
        ordered = obj.bounds_exact(B,order)
        c, w = C[order], W[order]
        system = assemble(c,w,B,ordered)
        value, x, dual = _linear(system,n,deadline)
        low, high = bracket(c,w,B,ordered,x,dual)
        # Check solver tolerances and a witnessed absolute bracket. The
        # endpoints themselves do not require trusting the LP solve.
        tol = Fraction(1, 1_000_000)*max(1, high)
        if high < lb or high-low > tol or not low-tol <= value <= high+tol:
            raise Incomplete(f'LP numerical audit failed for start {first}')
        _left(deadline,'order audit')
        lo.append(low)
        hi.append(high)
        checkpoint(dict(stage='lp', start=first, order=list(order), reported=value,
                        x=list(x), dual=list(dual),
                        lower=str(low), upper=str(high)))
        # The first start wins exact binary64 ties. No extra order is tried.
        if best is None or value < best[0]:
            best = (value,first,order,system)
    value, first, order, system = best
    if len(lo) != n:
        raise Incomplete('missing order evaluations')
    if any(hi[k] < lo[first] for k in range(n)):
        raise Incomplete('numerical argmin refuted by exact brackets')
    cutoff = min(hi)
    selection = dict(start=first, order=list(order), n_lp=n, reported=value,
                     rank_certified=all(k == first or hi[first] <= lo[k] for k in range(n)),
                     possible_starts=[k for k in range(n) if lo[k] <= cutoff],
                     integer_upper=floor(cutoff))
    checkpoint(dict(stage='selected', **selection))
    _left(deadline,'selection')
    bits, status, mipval, dual = _binary(system, [start[k] for k in order],
                                         deadline,checkpoint,finish_reserve)
    orig = [0]*n
    for j,k in enumerate(order):
        orig[k] = bits[j]
    score = exact_score(C,P,D,W,B,orig)
    _check_score(score, lb, selection['integer_upper'], mipval, dual)
    if status == 'optimal' and (dual is None or abs(Fraction.from_float(dual)-score) >= Fraction(1,4)):
        raise Incomplete('inconsistent optimal dual')
    _left(deadline,'rescore')
    return dict(stage='rescored', selection=selection, status=status,
                mip_finished=(status=='optimal'),
                bits=orig, score=score, warm=lb, reported_mip=mipval,
                reported_dual=dual, arithmetic_closure=score==selection['integer_upper'])
