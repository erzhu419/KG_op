"""Stage-2b CKP controls. All deadlines use absolute process CPU time."""
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import accumulate, combinations
from math import comb, isfinite, isnan
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import highspy as hs
import numpy as np
from pyscipopt import Model

from ckp_phase1 import controls as phase1
from ckp_stage2 import controls_s2 as s2, h1_v2
from ordered.warm import exact_score
from products.covers import PreparedCovers
from products.stats import flower_config, flower_report


def _frozen(module, name):
    """Only the proof-producing solvers take case and NPZ identifiers."""
    def solve(C, P, D, W, B, *, deadline, warm_bits, warm_score,
              finish_reserve=2.5, proof_path=None, stats_path=None,
              case_key='', npz_sha256='') -> dict:
        identity = dict(case_key=case_key, npz_sha256=npz_sha256) if module is h1_v2 else {}
        return getattr(module, name)(
            C, P, D, W, B, deadline=deadline, warm_bits=warm_bits, warm_score=warm_score,
            finish_reserve=finish_reserve, proof_path=proof_path, stats_path=stats_path,
            **identity)

    solve.__name__ = name
    return solve


solve_c2 = _frozen(s2, 'solve_c2')
solve_c7 = _frozen(h1_v2, 'solve_c7')
solve_c11 = _frozen(h1_v2, 'solve_c11')
solve_c12 = _frozen(h1_v2, 'solve_c12')


def solve_c6(C, P, D, W, B, *, deadline, warm_bits, warm_score,
             finish_reserve=2.5, proof_path=None, stats_path=None,
             case_key='', npz_sha256='') -> dict:
    """Leave time for the frozen LP solver to return and release its masters."""
    reserve = max(12.0, finish_reserve)
    out = s2.solve_c6(
        C, P, D, W, B, deadline=deadline, warm_bits=warm_bits, warm_score=warm_score,
        finish_reserve=reserve, proof_path=proof_path, stats_path=stats_path)
    out['telemetry']['finish_reserve'] = reserve
    return out


def solve_c13(C, P, D, W, B, *, deadline, warm_bits, warm_score,
              finish_reserve=2.5, proof_path=None, stats_path=None,
              case_key='', npz_sha256='') -> dict:
    started = process_time()
    out = h1_v2.solve_c13(
        C, P, D, W, B, deadline=deadline, warm_bits=warm_bits, warm_score=warm_score,
        finish_reserve=finish_reserve, proof_path=proof_path, stats_path=stats_path,
        case_key=case_key, npz_sha256=npz_sha256)
    info = out['telemetry']
    cutoff = deadline - finish_reserve - 0.5
    elapsed = info.get('stage_times', {}).get('total', 0)
    if out['certified_closed']:
        reason = 'certified'
    elif process_time() >= cutoff or started + elapsed >= cutoff:
        reason = 'cpu_cutoff'
    elif max(info.get('route_b_subsets', 0), info.get('subsets_enumerated', 0)) >= 1_500_000:
        reason = 'enum_cap'
    else:
        reason = 'no_eligible_cell'
    if reason in ('enum_cap', 'no_eligible_cell'):
        out['status'] = 'incomplete'
    info['termination_reason'] = reason
    return out


# C5+ uses the cap only to order work. All recorded counts remain exact.
_SMALL_LAYER = 500_000
_COUNT_CAP = 100_000_000


def _layer_priority(k, total, upper):
    # Above the scheduling cap, select the largest surviving bound first.
    return total < _COUNT_CAP, -min(total, _COUNT_CAP), upper, k


def solve_c5p(C, P, D, W, B, *, deadline, warm_bits, warm_score,
              finish_reserve=2.5, proof_path=None, stats_path=None,
              case_key='', npz_sha256='') -> dict:
    """Sweep small layers downward, then use exact counts to schedule the rest."""
    stop = deadline - finish_reserve - 0.1
    n = len(W)
    order = sorted(range(n), key=lambda i: int(W[i]))
    weights = [int(W[i]) for i in order]
    prefix = list(accumulate(weights, initial=0))
    budget = min(int(B), prefix[-1])
    k_max = bisect_right(prefix, budget) - 1
    arrays = [a if isinstance(a, np.ndarray) else np.asarray(a, dtype=object)
              for a in (C, P, D, W)]
    maxima = [int(a.max()) if n else 0 for a in arrays[:3]]
    upper = [sum(comb(k, j)*m for j, m in enumerate(maxima, 1)) for k in range(k_max+1)]
    counts = [None] * (k_max+1)
    info = dict(k_max=k_max, k_upper=upper, cell_counts=counts, count_cap=_COUNT_CAP,
                layers_fully_enumerated=0, subsets_enumerated=0, k_max_enumerated=False,
                enumerated_k_list=[], phase1_k_list=[], complement_k_list=[])
    bits, score = warm_bits, int(warm_score)

    def improve(value, anchor, flips):
        nonlocal bits, score
        if value > score:
            bits, score = [0]*n, value
            for i in order[:anchor]:
                bits[i] = 1
            for i, sign in flips:
                bits[order[i]] += sign

    try:
        phase1._left(stop, 'C5+ preparation')
        # Use C5's arithmetic envelope for the conditional bounds and packed DFS.
        scale = 6 * n * max(1, *maxima) * max(n*n, prefix[-1])
        dtype = np.int64 if scale < 2**63 else object
        c, p, d, w = (phase1._arithmetic_array(a, dtype) for a in arrays)
        sums = [phase1._prefix(np.sort(a.ravel())[::-1]) for a in (c, p, d)]
        c, w = c[order], w[order]
        p = (p + p.T)[np.ix_(order, order)]
        d = d + d.swapaxes(0, 1)
        d = (d + d.transpose(0, 2, 1) + d.transpose(2, 0, 1))[np.ix_(order, order, order)]
        pairs = phase1._Pairs(p, d, w, budget) if k_max >= 2 else None
        for k in range(k_max, -1, -1):
            phase1._left(stop, 'C5+ conditional bounds')
            top = sum(int(v[comb(k, j)]) for j, v in enumerate(sums, 1))
            if k >= 2:
                upper[k] = min(top, *phase1._conditioned(pairs, c, w, budget, k))
            else:
                upper[k] = min(top, int(phase1._knapsack(c, w, budget, k)))

        # Each packed lane can hold the largest all-ones marginal without carry.
        width = max(1, (maxima[0] + n*maxima[1] + comb(n, 2)*maxima[2]).bit_length())

        def pack(row):
            return sum(int(x) << (i * width) for i, x in enumerate(row))

        @cache
        def expand(anchor):
            linear = p[:anchor].sum(axis=0)
            cross = d[:anchor].sum(axis=0)
            triples = cross[:anchor].sum(axis=0) // 2
            value = (int(c[:anchor].sum()) + int(linear[:anchor].sum()) // 2
                     + int(triples[:anchor].sum()) // 3)
            return value, pack(c + linear + triples), list(map(pack, p + cross))

        cubic = []

        def finish(k):
            if not cubic:
                for matrix in d:
                    phase1._left(stop, 'C5+ packing')
                    cubic.append(list(map(pack, matrix)))
            # _c5_layer checks each exact count and raises on cutoff. Incumbent
            # improvements survive a partial layer, its original upper survives too.
            peak = s2._c5_layer(k, counts[k], weights, budget, expand, cubic, width,
                                info, stop, improve)
            if not 0 <= peak <= upper[k]:
                raise ArithmeticError('C5+ inconsistent layer maximum')
            upper[k] = peak
            info['enumerated_k_list'].append(k)
            info['layers_fully_enumerated'] += 1
            if k == k_max:
                info['k_max_enumerated'] = True

        remaining = []
        # The frozen DP yields k_max ... 0, including for wide weights.
        for k, row in s2._c5_counts(weights, budget, k_max, stop):
            counts[k] = row
            if upper[k] <= score:
                continue
            total = sum(row)
            if total <= _SMALL_LAYER:
                finish(k)
                info['phase1_k_list'].append(k)
            else:
                remaining.append(_layer_priority(k, total, upper[k]))
        for *_, k in sorted(remaining, reverse=True):
            if upper[k] > score:
                finish(k)
    except phase1.Incomplete as exc:
        info['stop'] = str(exc)
    if exact_score(C, P, D, W, B, bits) != score:
        raise ArithmeticError('C5+ incremental score mismatch')
    out = phase1._result('C5P', bits, score, max(upper), None, 'timelimit', info)
    out['proof_file'] = None
    return out


def _solve_rlt2(system, stop):
    """Certify any usable HiGHS row dual, including at the Stage 8B time limit."""
    A, b, c = system
    if not len(c):
        return 0, 0., 'optimal'
    scale = 1 << max(0, int(max(c)).bit_length() - 32)
    costs = np.array([v / scale for v in c])
    model = hs.Highs()
    options = [('output_flag', False), ('threads', 1), ('parallel', 'off'),
               ('random_seed', 0)]
    # Large RLT-2 LPs trigger multi-ten-second uninterruptible dual-simplex
    # Markowitz LU refactorizations; IPM without crossover honors time_limit
    # tightly and produces tighter interior-point duals on large sparse lifts.
    if len(c) >= 1000:
        options.extend([('solver', 'ipm'), ('run_crossover', 'off')])
    for key, value in options:
        phase1._ok(model.setOptionValue(key, value))
    phase1._ok(model.addCols(len(c), costs, np.zeros(len(c)), np.ones(len(c)), 0, [], [], []))
    phase1._ok(model.addRows(len(b), np.full(len(b), -hs.kHighsInf), b, A.nnz,
                             A.indptr, A.indices, A.data))
    model.setMaximize()
    # Leave time for the last solver step and exact dyadic certification.
    left = stop - process_time() - 12.0
    if left <= 0.05:
        return None, None, 'timelimit'
    phase1._ok(model.setOptionValue('time_limit', left))
    flag = model.run()
    status = model.getModelStatus()
    timed_out = status == hs.HighsModelStatus.kTimeLimit
    if not timed_out and status != hs.HighsModelStatus.kOptimal:
        phase1._ok(flag)
        raise phase1.Incomplete(f'RLT-2 LP status {status}')
    sol = model.getSolution()
    y = sol.row_dual if sol.dual_valid else None
    if y is None or len(y) != len(b) or not all(map(isfinite, y)):
        if timed_out:
            return None, None, 'timelimit'
        raise phase1.Incomplete('missing or malformed RLT-2 dual')
    # The certifier clips negative row prices and charges all positive reduced
    # costs at the box upper bound using exact dyadic arithmetic.
    bound, numerical = s2._certify_box_lp_dual(A, b, c, y, cost_scale=scale)
    return bound, numerical, 'timelimit' if timed_out else 'optimal'


def solve_c8p(C, P, D, W, B, *, deadline, warm_bits, warm_score,
              finish_reserve=2.5, proof_path=None, stats_path=None,
              case_key='', npz_sha256='') -> dict:
    reserve = max(6.0, finish_reserve)
    stop = deadline - reserve
    info = dict(finish_reserve=reserve, cert_8a=None, cert_8b=None, rlt2_dual_upper=None,
                lp1_status='not_started', rlt2_status='not_started',
                rlt2_dual_certified_on_timelimit=False)
    upper = numerical = None
    status = 'incomplete'
    for stage in ('lp1', 'rlt2'):
        start = process_time()
        try:
            phase1._left(stop, stage + ' entry')
            if stage == 'lp1':
                rules = PreparedCovers(W, B)
                pairs = list(combinations(range(len(W)), 2))
                base, triples = s2._pair_lp(C, P, D, rules, pairs, stop)
                system = s2._lp1(base, triples, rules, pairs, stop)
            else:
                system = s2._rlt2(base, triples, rules, pairs, stop)
            info[stage + '_build_cpu'] = process_time() - start
            info[stage + '_shape'] = list(system[0].shape)
            if stage == 'lp1':
                bound, dual, state = s2._solve_box(system, 3, stop, lp1_cutoff=start + 4.5)
                info['cert_8a'] = bound
            else:
                info['rlt2_solver'] = 'ipm' if len(system[2]) >= 1000 else 'choose'
                bound, dual, state = _solve_rlt2(system, stop)
                info['cert_8b'] = info['rlt2_dual_upper'] = bound
                info['rlt2_dual_certified_on_timelimit'] = (
                    state == 'timelimit' and bound is not None)
            info[stage + '_status'] = state
            if state == 'timelimit':
                status = 'timelimit'
            if bound is not None:
                if bound < warm_score:
                    raise ArithmeticError('box LP certificate contradicts warm solution')
                upper = bound if upper is None else min(upper, bound)
            if dual is not None and (numerical is None or dual < numerical):
                numerical = dual
        except phase1.Incomplete as exc:
            info['stop'] = str(exc)
            status = 'timelimit' if 'CPU limit' in str(exc) else 'incomplete'
            info[stage + '_status'] = status
            break
        finally:
            info[stage + '_cpu'] = process_time() - start
    info['lp_complete'] = info['lp1_status'] == info['rlt2_status'] == 'optimal'
    out = phase1._result('C8P', warm_bits, warm_score, upper, numerical, status, info)
    if status == 'timelimit':
        out['status'] = status
    out['proof_file'] = None
    return out


def _native(C, P, D, W, B, warm_bits, warm_score, deadline, reserve, stats_path):
    """SCIP native AND + flower, lifting the caller's incumbent directly."""
    def remaining(until, stage):
        left = until - process_time()
        if not isfinite(left) or left <= 0:
            raise phase1.Incomplete('CPU limit during ' + stage)
        return left

    stop = deadline - reserve
    remaining(stop, 'native entry')
    if exact_score(C, P, D, W, B, warm_bits) != warm_score:
        raise phase1.Incomplete('incorrect warm score')
    weights, budget = list(map(int, W)), int(B)
    n = len(weights)
    if n < 2 or max(weights) > budget:
        raise phase1.Incomplete('at least two individually feasible items required')
    c, p, d = (a if isinstance(a, np.ndarray) else np.asarray(a, dtype=object)
               for a in (C, P, D))
    bound = sum(comb(n, r)*int(a.max()) for r, a in enumerate((c, p, d), 1))
    if max(budget, sum(weights), bound) >= 2**52:
        raise phase1.Incomplete('unsupported magnitude')
    model = Model()
    model.hideOutput()
    model.setIntParam('timing/clocktype', 1)
    model.setIntParam('parallel/maxnthreads', 1)
    model.setIntParam('lp/threads', 1)
    model.setBoolParam('constraints/and/linearize', False)
    model.setBoolParam('separating/flower/scanand', True)
    model.setIntParam('separating/flower/freq', 1)
    config = flower_config(model)
    x = [model.addVar(vtype='B', obj=int(a)) for a in c]
    model.addConsKnapsack(x, weights, budget)
    model.setMaximize()
    products, counts = {}, Counter()
    for degree, profits in ((2, p), (3, d)):
        for key in combinations(range(n), degree):
            coef = int(profits[key])
            if coef:
                y = model.addVar(vtype='B', obj=coef)
                products[key] = y
                model.addConsAnd([x[i] for i in key], y, initial=True, removable=False)
                counts[f'and{degree}'] += 1
        remaining(stop, 'native products')

    candidate = model.createSol()
    for var, bit in zip(x, warm_bits):
        model.setSolVal(candidate, var, int(bit))
    for key, y in products.items():
        model.setSolVal(candidate, y, int(all(warm_bits[i] for i in key)))
    if not model.checkSol(candidate, printreason=False, completely=True, original=True):
        raise phase1.Incomplete('lifted warm start not feasible')
    if not model.addSol(candidate):
        raise phase1.Incomplete('warm solution not stored')
    left = remaining(stop, 'warm submission')
    if left <= 0.1:
        raise phase1.Incomplete('CPU limit before native optimize')
    model.setRealParam('limits/time', left)
    model.optimize()
    status = str(model.getStatus())
    if status not in ('optimal', 'timelimit'):
        raise phase1.Incomplete('unexpected solver state ' + status)
    report = flower_report(model, config, stats_path)
    if (not isinstance(report, dict) or report.get('status') != status
            or report.get('config') != config or 'counts' not in report
            or not report.get('statistics_sha256')):
        raise phase1.Incomplete('invalid flower report')
    sol = model.getBestSol()
    if sol is None:
        raise phase1.Incomplete('lost primal solution')
    vals = [model.getSolVal(sol, v) for v in x]
    if not all(map(isfinite, vals)):
        raise phase1.Incomplete('invalid primary bits')
    bits = [round(v) for v in vals]
    if any(z not in (0, 1) or abs(v-z) > 1e-6 for z, v in zip(bits, vals)):
        raise phase1.Incomplete('fractional primary bits')
    for key, y in products.items():
        value = model.getSolVal(sol, y)
        if not isfinite(value) or abs(value - int(all(bits[i] for i in key))) > 1e-6:
            raise phase1.Incomplete('bad product in solution')
    score = exact_score(C, P, D, W, B, bits)
    primal, dual = float(model.getSolObjVal(sol)), float(model.getDualbound())
    if not isfinite(primal) or abs(primal - score) >= 0.25 or score < warm_score:
        raise phase1.Incomplete('reported primal not supported')
    if isnan(dual) or dual < score - 0.25:
        raise phase1.Incomplete('invalid dual')
    if not isfinite(dual) or model.isInfinity(abs(dual)):
        dual = None
    if status == 'optimal' and (dual is None or abs(dual - score) >= 0.25):
        raise phase1.Incomplete('inconsistent optimal status')
    remaining(deadline, 'native validation')
    info = dict(stage='rescored', status=status, mip_finished=status == 'optimal',
                mode='native', warm=int(warm_score), score=score, counts=dict(counts),
                reported_mip=primal, reported_dual=dual, flower=report, finish_reserve=reserve)
    return status, bits, score, dual, info


def solve_c9p(C, P, D, W, B, *, deadline, warm_bits, warm_score,
              finish_reserve=2.5, proof_path=None, stats_path=None,
              case_key='', npz_sha256='') -> dict:
    """Accept a numerical veto only after normal solver return and validation."""
    reserve = max(6.0, finish_reserve)
    try:
        args = C, P, D, W, B, warm_bits, warm_score, deadline, reserve
        if stats_path is None:
            with TemporaryDirectory() as tmp:
                result = _native(*args, Path(tmp) / 'scip_stats.txt')
        else:
            result = _native(*args, stats_path)
        status, bits, score, dual, info = result
    except Exception as exc:
        # SCIP, statistics export, and validation failures are incomplete even
        # when they happen during the final seconds of a time-limited solve.
        status, bits, score, dual = 'incomplete', list(map(int, warm_bits)), int(warm_score), None
        info = dict(native_error=str(exc), finish_reserve=reserve)
    closed = status == 'optimal' or (dual is not None and Fraction(dual) - score < 1 - 1e-6)
    return dict(arm='C9P', certified_upper=None, numerical_upper=dual,
                best_score=score, best_bits=bits, certified_closed=False,
                numerical_closed=closed, status=status, proof_file=None, telemetry=info)
