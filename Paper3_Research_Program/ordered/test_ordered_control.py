"""Tiny deterministic solver and audit wiring. No instance files or profiling."""
from fractions import Fraction as F
import json
from time import process_time
import unittest
from unittest.mock import patch

import numpy as np

import ordered_control as oc
from bracket import bracket
from order_bounds import Prepared


def fixture():
    p = np.zeros((4,4), int)
    p[0,1] = 7
    d = np.zeros((4,4,4), int)
    d[0,1,2], d[0,2,3] = 9, 11
    return [1,2,1,3], p, d, [1,2,2,3], 6


class OrderedTest(unittest.TestCase):
    def test_all_starts_real_solvers_and_replay(self):
        data = fixture()
        events = []
        answer = oc.evaluate(*data, deadline=process_time()+5, checkpoint=events.append)
        self.assertEqual([e['stage'] for e in events],
                         ['warm']+['lp']*4+['selected','warm_submitted'])
        self.assertEqual(answer['selection']['start'], 0)
        self.assertEqual(answer['selection']['possible_starts'], [0])
        self.assertTrue(answer['selection']['rank_certified'])
        self.assertEqual(answer['selection']['integer_upper'], 25)
        self.assertEqual(answer['bits'], [1,1,1,0])
        self.assertEqual(answer['score'], 20)
        self.assertEqual(answer['status'], 'optimal')
        self.assertFalse(answer['arithmetic_closure'])
        c,p,d,w,b = data
        obj = Prepared(p,d,w)
        # Solve numerically, serialize, then recompute the exact brackets.
        for first, event in enumerate(json.loads(json.dumps(events))[1:5]):
            self.assertEqual(event['start'],first)
            order = obj.order_for(first)
            self.assertEqual(order,event['order'])
            o = obj.bounds_exact(b,order)
            lo, hi = bracket(np.array(c)[order], np.array(w)[order], b, o,
                             event['x'],event['dual'])
            self.assertEqual((str(lo),str(hi)),(event['lower'], event['upper']))
            self.assertLess(hi-lo,F(1,10**6))

    def test_strong_hand_bracket(self):
        # CKP2 (Forrester-Waddell p.11), natural order, strong equations.
        p = [[0,10,65],[0,0,19],[0,0,0]]
        d = np.zeros((3,)*3,int)
        d[0,1,2] = 63
        w,b,c = [39,40,10],81,[1,31,4]
        obj = Prepared(p,d,w)
        o = obj.bounds_exact(b,range(3))
        system = oc.assemble(c,w,b,o)
        val,x,dual = oc._linear(system,3,process_time()+5)
        lo,hi = bracket(c,w,b,o,x,dual)
        # Primal (1,4/5,1). Dual alpha=1113/800, beta=0,
        # gamma=(1/4,0), with nonnegative residuals at x[0],x[2].
        exact = F(3202,25)
        self.assertEqual(81*F(1113,800) + F(2102,25)-F(2077,100)
                         -39*F(1113,800)+4+F(65,4)-10*F(1113,800),exact)
        self.assertLessEqual(lo,exact)
        self.assertGreaterEqual(hi,exact)
        self.assertAlmostEqual(float(exact),val)
        for x,dual in (([2,-1,4],[-1,10,3,-7]),([1]*3,[9,-4,-3,2]),
                       ([1e308]*3,[1e308]*4)):
            lo,hi = bracket(c,w,b,o,x,dual)
            self.assertTrue(lo <= exact <= hi)
        with self.assertRaises(ValueError):
            bracket(c,w,b,obj.bounds(b,range(3)),x,dual)
        with self.assertRaises(ValueError):
            bracket(c,w,b,o,[float('nan')]*3,dual)

    def test_wide_integer_certificates(self):
        d = np.zeros((3,)*3, dtype=np.uint64)
        d[0,1,2] = 2**55
        w = [1]*3
        o = Prepared(np.zeros((3,3),int),d,w).bounds_exact(3,range(3))
        self.assertEqual(bracket([0]*3,w,3,o,[1]*3,[0]*4),(2**55,2**55))

    def test_adaptive_grid_and_clipping(self):
        b = 2**40
        w = [b,b]
        d = np.zeros((2,)*3,int)
        obj = Prepared([[0,0],[0,0]],d,w)
        o = obj.bounds_exact(b,range(2))
        self.assertEqual(bracket([1,1],w,b,o,[1,0],[1/b,0]),(1,1))
        w = [b-1,b]
        o = Prepared([[0,b],[0,0]],d,w).bounds_exact(b,range(2))
        self.assertEqual(bracket([0,0],w,b,o,[1,1/b],[0,0]),(1,1))
        self.assertEqual(bracket([0,0],w,b,o,[1,1/b],[0,5e-324]),(1,1))

    def test_time_limited_final_is_not_optimal(self):
        with patch.object(oc,'_binary',return_value=([1,0,1,1],'timelimit',20.,23.)):
            ans = oc.evaluate(*fixture(),deadline=process_time()+5)
        self.assertEqual(ans['status'],'timelimit')
        self.assertFalse(ans['mip_finished'])
        self.assertFalse(ans['arithmetic_closure'])

    def test_two_items_reverse_and_ties(self):
        d = np.zeros((2,)*3,int)
        ans = oc.evaluate([2,3],[[0,6],[0,0]],d,[3,5],6,deadline=process_time()+5)
        self.assertEqual(ans['selection']['order'],[1,0])
        self.assertEqual(ans['bits'],[0,1])
        self.assertEqual(ans['score'],3)
        ans = oc.evaluate([1,1],[[0,1],[0,0]],d,[2,2],4,deadline=process_time()+5)
        self.assertEqual(ans['selection']['possible_starts'],[0,1])
        self.assertEqual(ans['selection']['start'],0)
        self.assertTrue(ans['arithmetic_closure'])

    def test_incomplete_order_never_runs_mip(self):
        linear = oc._linear
        events = []
        def second_fails(*args):
            if len(events)>1:
                raise oc.Incomplete('interrupted')
            return linear(*args)
        with patch.object(oc,'_linear',side_effect=second_fails), patch.object(oc,'_binary') as mip:
            with self.assertRaisesRegex(oc.Incomplete,'interrupted'):
                oc.evaluate(*fixture(),deadline=process_time()+5,checkpoint=events.append)
            self.assertEqual([e['stage'] for e in events],['warm','lp'])
            mip.assert_not_called()
        with self.assertRaises(oc.Incomplete):
            oc.evaluate(*fixture(),deadline=0)

    def test_score_above_consecutive_binary64_integers(self):
        score = 2**53+1
        with self.assertRaises(oc.Incomplete):
            oc._check_score(score, score, score, float(score), float(score))
        with self.assertRaises(oc.Incomplete):
            oc._check_score(2**52, 0, score, float(2**52), float(2**52-1))
        oc._check_score(score+1, 0, score+1, float(score+1), None)

    def test_bad_solver_output(self):
        with patch.object(oc,'_binary',return_value=([1]*4,'optimal',99,99)):
            with self.assertRaisesRegex(ValueError,'infeasible'):
                oc.evaluate(*fixture(),deadline=process_time()+5)
        with patch.object(oc,'_binary',return_value=([1,0,1,1],'optimal',19,20)):
            with self.assertRaises(oc.Incomplete):
                oc.evaluate(*fixture(),deadline=process_time()+5)


if __name__ == '__main__':
    unittest.main()
