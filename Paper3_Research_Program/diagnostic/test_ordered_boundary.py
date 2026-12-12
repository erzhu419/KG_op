"""R42 hand checks against the unmodified R40 ordered module on PYTHONPATH.

Only CKP2 and small algebraic fixtures. Failure paths use mock reports or a
mock clock. No inference about actual solver time limits follows from them.
"""
from fractions import Fraction as F
from time import process_time
import unittest
from unittest.mock import Mock, patch

import numpy as np

import ordered_control as oc
from order_bounds import Prepared


def ckp2():
    d = np.zeros((3, 3, 3), dtype=np.int64)
    d[0, 1, 2] = 63
    return [1, 31, 4], [[0, 10, 65], [0, 0, 19], [0, 0, 0]], d, [39, 40, 10], 81


def two():
    return [1, 1], [[0, 1], [0, 0]], np.zeros((2, 2, 2), int), [1, 1], 2


class OrderedBoundary(unittest.TestCase):
    def test_minor01_numerical_lift(self):
        w, b, c = [2, 1, 5, 1], 5, [0, 1, 0, 0]
        p = np.zeros((4, 4), int)
        p[0, 2], p[2, 3] = 3, 5
        d = np.zeros((4, 4, 4), int)
        d[0, 1, 2] = 1
        prep = Prepared(p, d, w)
        order = prep.order_for(0)
        self.assertEqual(order, [0, 1, 2, 3])
        bits, score = oc.warm(c, p, d, w, b)
        self.assertEqual((bits, score), ((1, 1, 0, 1), 1))
        obj = prep.bounds_exact(b, order)
        self.assertEqual((obj.U[0, 1], obj.V[0]), (F(2, 5), F(9, 5)))
        system = oc.assemble(c, w, b, obj)
        A, rhs, profit = system
        vec = oc._lift(system, bits)
        # The first s row follows the capacity row and the three v rows.
        u, v = float(A[1, 1]), float(A[4, 0])
        self.assertEqual((u, v), (0.4, 1.8))
        error = F(v) - F((v-u)+u)
        self.assertEqual(error, F(1, 2**52))
        dot = lambda row: sum(F(float(a))*F(float(z)) for a, z in zip(row, vec))
        residual = dot(A.toarray()[4])-F(float(rhs[4]))
        # The order of a library's sparse summation may change. The ordered
        # binary64 example above is unconditional. Report the exact row here.
        self.assertIn(residual, (0, error))
        self.assertEqual(dot(profit)-score, residual)
        self.assertEqual(oc.exact_score(c, p, d, w, b, bits), 1)

    def test_minor02_rebuild_bounds_for_replay(self):
        c, p, d, w, b = two()
        c = [0, 0]
        ordered = Prepared(p, d, w).bounds_exact(b, [0, 1])
        fake = ordered._replace(V=np.zeros(2, dtype=object))
        # Denominator validation cannot establish provenance of the gates.
        self.assertEqual(oc.bracket(c, w, b, fake, [0., 0.], [0., 0.]), (0, 0))
        self.assertEqual(oc.bracket(c, w, b, ordered, [1., 1.], [0., 0.]), (1, 1))
        self.assertEqual(oc.exact_score(c, p, d, w, b, (1, 1)), 1)

    def certificate(self, o, u, v, x, alpha, gamma, value):
        # Independent three-item envelopes and dual box bounds, with beta=0.
        c, p, d, w, b = ckp2()
        c, w = [[a[j] for j in o] for a in (c, w)]
        pair = lambda j, k: p[min(o[j], o[k])][max(o[j], o[k])]
        self.assertTrue(all(0 <= a <= 1 for a in x))
        self.assertEqual(sum(a*t for a, t in zip(w, x)), b)
        y = min(u*x[1], int(d[0, 1, 2])*x[2])
        z0 = min(v[0]*x[0], pair(0, 1)*x[1]+pair(0, 2)*x[2]+y)
        z1 = min(v[1]*x[1], pair(1, 2)*x[2])
        self.assertEqual(sum(a*t for a, t in zip(c, x))+z0+z1, value)
        g, h = gamma
        self.assertTrue(alpha >= 0 and 0 <= g <= 1 and 0 <= h <= 1)
        residuals = (c[0]+(1-g)*v[0]-alpha*w[0],
                     c[1]+(1-h)*v[1]-alpha*w[1]+g*(pair(0, 1)+u),
                     c[2]-alpha*w[2]+g*pair(0, 2)+h*pair(1, 2))
        self.assertEqual(alpha*b+sum(max(0, r) for r in residuals), value)

    def test_ckp2_simple_bounds_176_7(self):
        # The displayed 176.7 is consistent with simple bounds on order 123.
        # This is a separate arithmetic check, never an alternative timed arm.
        self.certificate([0, 1, 2], 63, (138, 19), (F(7783, 8367), F(7263, 8367), 1),
                         F(17047, 8367), (F(3610, 8367), 0), F(1478455, 8367))

    def test_ckp2_all_starts_and_exact_certificates(self):
        data = ckp2()
        _, p, d, w, b = data
        prepared = Prepared(p, d, w)
        alpha = F(659928, 423545)
        g = (49*alpha-70)/F(208, 5)
        h = (10*alpha-4-19*g)/65
        cases = (
            ([0, 1, 2], F(63, 5), (F(2077, 25), 19), (1, F(4, 5), 1),
             F(1113, 800), (F(1, 4), 0), F(3202, 25)),
            ([1, 0, 2], F(63, 5), (F(7208, 195), 65),
             tuple(F(81*t, 84709) for t in (1014, 901, 901)),
             alpha, (g, h), F(53454168, 423545)),
            ([2, 1, 0], F(651, 13), (F(4709, 39), 10), (1, 1, F(31, 39)),
             F(11, 39), (0, 1), F(6415, 39)))
        events = []
        out = oc.evaluate(*data, deadline=process_time()+5, checkpoint=events.append)
        self.assertEqual([e['stage'] for e in events],
                         ['warm', 'lp', 'lp', 'lp', 'selected', 'warm_submitted'])
        for first, case in enumerate(cases):
            self.certificate(*case)
            order, u, v, _, _, _, truth = case
            self.assertEqual(prepared.order_for(first), order)
            o = prepared.bounds_exact(b, order)
            self.assertEqual((o.U[0, 1], tuple(o.V)), (u, (*v, 0)))
            event = events[first+1]
            self.assertEqual((event['start'], event['order']), (first, order))
            self.assertLessEqual(F(event['lower']), truth)
            self.assertGreaterEqual(F(event['upper']), truth)
            self.assertAlmostEqual(float(truth), event['reported'], places=7)
        sel = out['selection']
        self.assertEqual((sel['order'], sel['possible_starts'], sel['integer_upper']),
                         ([1, 0, 2], [1], 126))
        self.assertTrue(sel['rank_certified'] and out['mip_finished'])
        self.assertEqual((out['warm'], out['score'], out['bits']), (70, 70, [1, 0, 1]))
        self.assertFalse(out['arithmetic_closure'])

    def test_overlap_and_censored_but_arithmetically_closed(self):
        # Real interval arithmetic with slightly imperfect suggested x.
        # The simulated MIP timeout has a feasible solution matching floor(hi).
        events = []
        def censored(system, x, deadline, checkpoint, reserve):
            checkpoint(dict(stage='warm_submitted'))
            return x, 'timelimit', 3., None
        with patch.object(oc, '_linear', return_value=(3., [1.-2**-27, 1.], [0., 0.])), \
                patch.object(oc, '_binary', side_effect=censored):
            result = oc.evaluate(*two(), deadline=process_time()+5, checkpoint=events.append)
        self.assertFalse(result['selection']['rank_certified'])
        self.assertEqual(result['selection']['possible_starts'], [0, 1])
        self.assertEqual(result['selection']['start'], 0)
        self.assertEqual(events[-1]['stage'], 'warm_submitted')
        self.assertEqual(result['status'], 'timelimit')
        self.assertFalse(result['mip_finished'])
        self.assertTrue(result['arithmetic_closure'])

    def test_numerical_argmin_refuted(self):
        # The two actual LP values differ by 3.6 - 1.2. On this scale both
        # deliberately reversed reports pass individual relative audits.
        m = 10**7
        data = ([m+2, m+3], [[0, 6], [0, 0]], two()[2], [3, 5], 6)
        base = m+2+0.6*(m+3)
        suggestions = [(base+2.3, [1., .6], [(m+3)/5, 0.]),
                       (base+2.4, [.6, 1.], [(m+5)/5, 0.])]
        events = []
        with patch.object(oc, '_linear', side_effect=suggestions), patch.object(oc, '_binary') as mip:
            with self.assertRaisesRegex(oc.Incomplete, 'argmin refuted'):
                oc.evaluate(*data, deadline=process_time()+5, checkpoint=events.append)
            mip.assert_not_called()
        self.assertEqual(len(events), 3)
        self.assertLess(F(events[2]['upper']), F(events[1]['lower']))

    def test_warm_rejections(self):
        for reject, error in [('checkSol', 'rejected lift'), ('addSol', 'did not store')]:
            with self.subTest(reject=reject):
                model = Mock(wraps=oc.Model())
                getattr(model, reject).return_value = False
                events = []
                with patch.object(oc, 'Model', return_value=model):
                    with self.assertRaisesRegex(oc.Incomplete, error):
                        oc.evaluate(*two(), deadline=process_time()+5, checkpoint=events.append)
                model.optimize.assert_not_called()
                self.assertEqual(events[-1]['stage'], 'selected')

    def test_deadline_after_callback_or_rescore(self):
        original = oc.exact_score
        for point, error in [('warm_submitted', 'MIP build'), ('rescore', 'rescore')]:
            with self.subTest(point=point):
                now = [0.]
                def checkpoint(event):
                    if point == event['stage']:
                        now[0] = 6.
                def rescore(*args):
                    score = original(*args)
                    now[0] = 6.
                    return score
                with patch.object(oc, 'process_time', side_effect=lambda: now[0]), \
                        patch.object(oc, 'exact_score', side_effect=rescore):
                    with self.assertRaisesRegex(oc.Incomplete, 'CPU limit during '+error):
                        oc.evaluate(*two(), deadline=5., checkpoint=checkpoint)


if __name__ == '__main__':
    unittest.main()
