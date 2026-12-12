"""SCIP AND controls. Single worker. No file loading or scheduler logic."""
from collections import Counter
from itertools import combinations
from math import comb, isfinite, isnan
from time import process_time

import numpy as np
from pyscipopt import Model, quicksum

from covers import PreparedCovers
from stats import flower_config, flower_report
from warm import warm, exact_score


class Incomplete(RuntimeError):
    """Preserve partial receipts for any unfinished control."""


def _left(deadline, where):
    t = deadline-process_time()
    if not isfinite(t) or t <= 0:
        raise Incomplete('CPU limit during '+where)
    return t


def _conditional(model, x, products, w, b):
    """Every present anchor. Add global rows rather than wait for a callback."""
    n = len(x)
    rules = PreparedCovers(w,b)
    audit = Counter()
    for r in range(3):
        for key in combinations(range(n),r):
            anchor = 1 if not r else x[key[0]] if r == 1 else products[key]
            residual, count, covers = rules.rows(key)
            audit[f'anchors{r}'] += 1
            if residual < 0:
                # Positive children are impossible by the explicit monotone rows.
                model.chgVarUb(anchor,0)
                audit['impossible_anchors'] += 1
                continue
            children = {k:(products[tuple(sorted(key+(k,)))] if r else x[k])
                        for k in range(n) if k not in key}
            if not children:
                continue
            if r:
                model.addCons(quicksum(w[k]*z for k,z in children.items()) <= residual*anchor)
                audit[f'weight{r}'] += 1
            model.addCons(quicksum(children.values()) <= count*anchor)
            audit[f'count{r}'] += 1
            for k, var in children.items():
                if w[k] > residual:
                    model.chgVarUb(var,0)
                    audit[f'singletons{r}'] += 1
            for cover in covers:
                if len(cover) > 1:
                    model.addCons(quicksum(children[k] for k in cover) <= (len(cover)-1)*anchor)
                    audit[f'covers{r}'] += 1
    return audit


def build(C,P,D,W,B, *, mode, deadline, checkpoint=lambda event: None):
    if mode not in ('native','conditional'):
        raise ValueError('unknown control')
    _left(deadline, 'entry')
    # warm authenticates shapes and canonical, integer, increasing supports.
    bits, score = warm(C,P,D,W,B)
    n = len(bits)
    w, b = list(map(int,W)), int(B)
    if n < 2 or max(w)>b:
        raise ValueError('at least two individually feasible items required')
    c,p,d = (a if isinstance(a,np.ndarray) else np.asarray(a,dtype=object)
             for a in (C,P,D))
    bound = sum(comb(n,r)*int(a.max()) for r,a in enumerate((c,p,d),1))
    if max(b,sum(w),bound) >= 2**52:
        raise ValueError('unsupported magnitude')
    checkpoint(dict(stage='warm',bits=bits,score=score))
    model = Model()
    model.hideOutput()
    model.setIntParam('timing/clocktype',1)
    model.setIntParam('parallel/maxnthreads',1)
    model.setIntParam('lp/threads',1)
    model.setBoolParam('constraints/and/linearize',False)
    model.setBoolParam('separating/flower/scanand',True)
    model.setIntParam('separating/flower/freq',1)
    config = flower_config(model)
    x = [model.addVar(vtype='B',obj=int(a)) for a in c]
    model.addConsKnapsack(x,w,b)
    model.setMaximize()
    products = {}
    counts = Counter()
    full = mode=='conditional'
    for r,a in ((2,p),(3,d)):
        for key in combinations(range(n),r):
            coef = int(a[key])
            if not full and coef == 0:
                continue
            y = model.addVar(vtype='B',obj=coef)
            products[key] = y
            model.addConsAnd([x[k] for k in key],y,initial=True,removable=False)
            counts[f'and{r}'] += 1
            if full:
                # z_ij <= x_i, x_j and y_ijk <= every z on its three pairs.
                for small in combinations(key,r-1):
                    parent = x[small[0]] if r==2 else products[small]
                    model.addCons(y <= parent,initial=True,removable=False)
                    counts[f'monotone{r}'] += 1
        _left(deadline, 'products')
    if full:
        counts.update(_conditional(model,x,products,w,b))
    checkpoint(dict(stage='built', mode=mode, counts=dict(counts), config=config))
    _left(deadline, 'model build')
    return model,x,products,bits,score,config,dict(counts)


def _start(model,x,products,bits):
    candidate = model.createSol()
    for i,xi in enumerate(x):
        model.setSolVal(candidate,xi,bits[i])
    for key,y in products.items():
        model.setSolVal(candidate,y,int(all(bits[k] for k in key)))
    return candidate


def evaluate(C,P,D,W,B, *, mode, deadline, statistics, finish_reserve=0.25,
             checkpoint=lambda event: None):
    """Caller supplies a fresh server statistics path and absolute CPU deadline."""
    if not isfinite(finish_reserve) or finish_reserve<0:
        raise ValueError('bad finish reserve')
    model,x,products,start,lb,config,counts = build(
        C,P,D,W,B,mode=mode,deadline=deadline,checkpoint=checkpoint)
    candidate = _start(model,x,products,start)
    if not model.checkSol(candidate, printreason=False, completely=True, original=True):
        raise Incomplete('lifted warm start not feasible')
    if not model.addSol(candidate):
        raise Incomplete('warm solution not stored')
    checkpoint(dict(stage='warm_submitted'))
    model.setRealParam('limits/time',_left(deadline-finish_reserve,'start'))
    model.optimize()
    status = str(model.getStatus())
    if status not in ('optimal','timelimit'):
        raise Incomplete('unexpected solver state '+status)
    report = flower_report(model,config,statistics)
    sol = model.getBestSol()
    if sol is None:
        raise Incomplete('lost primal solution')
    vals = [model.getSolVal(sol,v) for v in x]
    if not all(map(isfinite,vals)):
        raise Incomplete('invalid primary bits')
    bits = tuple(round(v) for v in vals)
    if any(z not in (0,1) or abs(v-z)>1e-6 for z,v in zip(bits,vals)):
        raise Incomplete('fractional primary bits')
    # Check the lifted assignments including all zero-profit terms.
    for key, y in products.items():
        val = model.getSolVal(sol,y)
        if not isfinite(val) or abs(val-int(all(bits[k] for k in key)))>1e-6:
            raise Incomplete('bad product in solution')
    score = exact_score(C,P,D,W,B,bits)
    primal,dual = float(model.getSolObjVal(sol)),float(model.getDualbound())
    if not isfinite(primal) or abs(primal-score)>=0.25 or score < lb:
        raise Incomplete('reported primal not supported')
    if isnan(dual) or dual < score-0.25:
        raise Incomplete('invalid dual')
    if not isfinite(dual) or model.isInfinity(abs(dual)):
        dual = None
    if status=='optimal' and (dual is None or abs(dual-score)>=0.25):
        raise Incomplete('inconsistent optimal status')
    _left(deadline,'validation')
    return dict(stage='rescored', status=status, mip_finished=status=='optimal',
                mode=mode, bits=bits, warm=lb, score=score, counts=counts,
                reported_mip=primal, reported_dual=dual, flower=report)
