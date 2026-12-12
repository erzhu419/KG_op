"""Hand-sized model checks. No campaign inputs, performance tests or sweeps."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
import unittest
from unittest.mock import patch
import native

import numpy as np

from native import Incomplete, build, evaluate, _start
from stats import flower_counts


def small():
    p = np.zeros((4,4),int)
    p[0,1] = 7
    d = np.zeros((4,)*3,int)
    d[0,1,2],d[0,2,3] = 9,11
    return [1,2,1,3],p,d,[1,2,2,3],6


class TestControls(unittest.TestCase):
    def test_lifts_and_scores(self):
        for mode in ('native','conditional'):
            for data in (small(),
                         ([3,5],[[0,2],[0,0]],np.zeros((2,)*3,int),[4,3],5),
                         ([3,4,2],np.zeros((3,3),int),np.zeros((3,)*3,int),[3,4,2],5)):
                m,x,prods,*_ = build(*data,mode=mode,deadline=process_time()+4)
                w,b = data[-2:]
                for bits in product((0,1),repeat=len(w)):
                    sol = _start(m,x,prods,bits)
                    self.assertEqual(m.checkSol(sol,printreason=False,completely=True,original=True),
                                     sum(a*v for a,v in zip(w,bits))<=b)
                    m.freeSol(sol)
                # Flip each product on an otherwise feasible zero selection.
                for y in prods.values():
                    sol = _start(m,x,prods,[0]*len(w))
                    m.setSolVal(sol,y,1)
                    self.assertFalse(m.checkSol(sol,printreason=False,completely=True,original=True))
                    m.freeSol(sol)

    def test_submitted_monotone_capacity_and_count_rows(self):
        m,x,p,*_ = build(*small(),mode='conditional',deadline=process_time()+4)
        w,b = small()[-2:]
        names = {v.name:(i,) for i,v in enumerate(x)}
        names.update({v.name:k for k,v in p.items()})
        def row(d,rhs=0):
            return (tuple(sorted((k,v) for k,v in d.items() if v)),rhs)
        rows = Counter()
        gates = {}
        for con in m.getConss(transformed=False):
            self.assertTrue(con.isInitial())
            self.assertFalse(con.isRemovable() or con.isLocal())
            kind = con.getConshdlrName()
            if kind=='and':
                gates[names[m.getResultantAnd(con).name]] = tuple(
                    sorted(names[v.name][0] for v in m.getVarsAnd(con)))
            if kind=='linear':
                rows[row({names[k]:a for k,a in m.getValsLinear(con).items()},
                         m.getRhs(con))] += 1
        expected = set(combinations(range(4),2)) | set(combinations(range(4),3))
        self.assertEqual(gates,{k:k for k in expected})
        for k in expected:
            for t in combinations(k,len(k)-1):
                self.assertIn(row({k:1,t:-1}),rows)
        for r in (1,2):
            for key in combinations(range(4),r):
                rem = sorted(set(range(4))-set(key))
                cap = b-sum(w[i] for i in key)
                k = max(sum(z) for z in product((0,1),repeat=len(rem))
                        if sum(w[i]*a for i,a in zip(rem,z)) <= cap)
                for coef,limit in ((w,cap),([1]*4,k)):
                    v = {tuple(sorted(key+(j,))):coef[j] for j in rem}
                    v[key] = -limit
                    self.assertIn(row(v),rows)
        # Actual cover on the two heaviest free items at anchor 1.
        self.assertIn(row({(1,2):1,(1,3):1,(1,):-1}),rows)
        self.assertEqual(p[1,2,3].getUbOriginal(),0)

    def test_both_native_and_conditional(self):
        with TemporaryDirectory() as folder:
            for mode in ('native','conditional'):
                path = Path(folder)/(mode+'.json')
                events = []
                out = evaluate(*small(),mode=mode,deadline=process_time()+5,
                               statistics=path,checkpoint=events.append)
                self.assertEqual(out['score'],20)
                self.assertEqual(out['warm'],20)
                self.assertTrue(out['mip_finished'])
                self.assertEqual(out['bits'],(1,1,1,0))
                self.assertEqual(out['flower']['counts'],flower_counts(path.read_bytes()))
                self.assertTrue(out['flower']['config']['flower']['scanand'])
                self.assertTrue(out['flower']['frequency_enabled'])
                self.assertEqual([e['stage'] for e in events],['warm','built','warm_submitted'])
                counts = out['counts']
                if mode=='native':
                    self.assertEqual(counts,dict(and2=1,and3=2))
                else:
                    self.assertEqual([counts[k] for k in ('and2','and3','monotone2','monotone3')],
                                     [6,4,12,12])

    def test_zero_time_presolve_incumbent(self):
        real = native._left
        def zero_on_mip(end, where):
            return 0.0 if where=='start' else real(end,where)
        with TemporaryDirectory() as folder, patch.object(native,'_left',zero_on_mip):
            for mode in ('native','conditional'):
                path = Path(folder)/mode
                out = evaluate(*small(),mode=mode,deadline=process_time()+4,statistics=path)
                self.assertEqual(out['score'],20)
                self.assertEqual(out['bits'],(1,1,1,0))
                self.assertEqual(out['status'],'timelimit')
                self.assertFalse(out['mip_finished'])
                self.assertIsNone(out['reported_dual'])
                report = out['flower']
                self.assertIn(report['stage'],range(3,9))
                self.assertIsNone(report['counts'])
                self.assertEqual(report['unavailable'],'before_solving')
                with self.assertRaises(ValueError):
                    flower_counts(path.read_bytes())

    def test_why_ordinary_and_is_insufficient(self):
        # Carrier u first, ten endpoints arranged in five pairs. K=5.
        # Nonzero z for all pairs of a paid triple, nonzero y only if paid.
        x,z,y = F(5,11),F(5,33),F(5,11)
        self.assertEqual(11*x,5)
        self.assertLessEqual(2*x-1,0)
        self.assertLessEqual(3*x-2,0)
        self.assertTrue(0<=z<=x and 0<=y<=x)
        self.assertLessEqual(10*z,4*x)
        self.assertEqual(y,3*z)
        self.assertGreater(y,z)
        # Ordered envelope at u is at most min(4u,(5-u)/2).
        self.assertGreater(5*y,F(20,9))
        items = range(11)
        paid = {(0,k,k+1) for k in range(1,11,2)}
        pairs = {pair for t in paid for pair in combinations(t,2)}
        def mass(key):
            if not key:
                return F(1)
            if len(key)==1:
                return x
            if len(key)==2:
                return z if key in pairs else 0
            return y if key in paid else 0
        missing = 0
        for r in range(4):
            for key in combinations(items,r):
                if r>=2:
                    self.assertTrue(max(0,r*x-(r-1))<=mass(key)<=x)
                if r==3:
                    missing += sum(mass(key)>mass(p) for p in combinations(key,2))
                    continue
                children = [mass(tuple(sorted(key+(k,)))) for k in items if k not in key]
                # At unit weights the count row implies every ordinary cover.
                self.assertLessEqual(sum(children),(5-r)*mass(key))
        self.assertEqual(missing,15)

    def test_refuse_bad_contract(self):
        with self.assertRaises(ValueError):
            build(*small(),mode='other',deadline=process_time()+4)
        with self.assertRaises(ValueError):
            build(*small()[:-1],2,mode='native',deadline=process_time()+4)
        with self.assertRaises(Incomplete):
            build(*small(),mode='native',deadline=0)
        with self.assertRaises(ValueError):
            build([2**52]*4,*small()[1:],mode='conditional',deadline=process_time()+4)


if __name__=='__main__':
    unittest.main()
