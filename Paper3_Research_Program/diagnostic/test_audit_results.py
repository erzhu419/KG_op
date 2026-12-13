"""Synthetic JSON fixtures. No external files, model builds or optimizer calls."""
from copy import deepcopy
import json
import unittest

from audit_results import verify_events, verify_prefix


def config():
    return {
        'pyscipopt': '6.2.1', 'scip': [10, 0, 3],
        'flower': dict(freq=1, priority=100000, maxbounddist=1.0, delay=False,
                       expbackoff=4, scanand=True, scanproduct=False, maxstandard=0,
                       maxoneflower=10000000, maxtwoflower=10000000, minnoverlaps=1,
                       delaystandard=False, maxuselessoneflower=1, maxuselesstwoflower=1),
        'context': {'presolving/maxrounds': -1, 'separating/maxruns': -1,
                    'separating/maxrounds': -1, 'separating/maxroundsroot': -1,
                    'separating/maxcuts': 100, 'separating/maxcutsroot': 2000,
                    'constraints/and/linearize': False, 'constraints/and/sepafreq': 1}}


def products(mode, n):
    # Weight (1,2,2,3), capacity 6. Only the triple (2,2,3) is infeasible.
    # The second fixture has just two incompatible items, each fitting alone.
    if n == 4:
        counts = dict(and2=1, and3=2) if mode == 'native' else dict(
            and2=6, and3=4, monotone2=12, monotone3=12, anchors0=1, anchors1=4,
            anchors2=6, count0=1, count1=4, weight1=4, count2=6, weight2=6,
            singletons2=3, covers0=1, covers1=4, covers2=3)
    else:
        counts = {} if mode == 'native' else dict(
            and2=1, monotone2=2, anchors0=1, anchors1=2, anchors2=1,
            count0=1, count1=2, weight1=2, impossible_anchors=1, singletons1=2, covers0=1)
    built = dict(stage='built', mode=mode, counts=counts, config=config())
    statistics = dict(calls=0, root_calls=0, cutoffs=0, domreds_found=0,
                      constraints_found=0, cuts_found=0, cuts_added_via_pool=0,
                      cuts_added_direct=0, cuts_applied=0, cuts_applied_via_pool=0,
                      cuts_applied_direct=0)
    flower = dict(config=config(), statistics_sha256='b'*64, counts=statistics,
                  frequency_enabled=True, actual_scan_count=None, stage=10, unavailable=None)
    return [built], dict(mode=mode, counts=counts, flower=flower)


def fixture(mode='ordered', status='optimal', n=None):
    if mode == 'ordered':
        # 3 equal linear profits, two unit items fit. All numerical orders tie.
        n, bits, score = 3, [0,1,1], 6
        lps = [dict(stage='lp', start=i, order=[i]+[j for j in range(n) if j != i],
                    x=[1.,1.,0.], dual=[3.,0.,0.,0.], lower='6', upper='6', reported=6.)
               for i in range(n)]
        selected = dict(start=0, order=[0,1,2], reported=6., n_lp=3, rank_certified=True,
                        possible_starts=[0,1,2], integer_upper=6)
        middle = lps+[dict(stage='selected', **selected)]
        extra = dict(selection=selected, arithmetic_closure=True)
    else:
        n = n or 4
        bits, score = ([1,1,1,0], 20) if n == 4 else ([0,1], 5)
        middle, extra = products(mode, n)
        extra['flower']['status'] = status
    events = [dict(stage='warm', bits=bits, score=score), *middle, dict(stage='warm_submitted')]
    out = dict(stage='rescored', bits=bits, warm=score, score=score, reported_mip=float(score),
               reported_dual=float(score) if status == 'optimal' else None,
               status=status, mip_finished=status == 'optimal', **extra)
    return json.loads(json.dumps([mode,n,events,out]))


class Audit(unittest.TestCase):
    def bad(self, args, *changes):
        for path, value in changes:
            with self.subTest(field=path, value=value):
                case = deepcopy(args)
                node = case
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                with self.assertRaises(ValueError):
                    verify_events(*case)

    def test_early_timeout_with_no_counters(self):
        for mode in ('native','conditional'):
            args = fixture(mode,'timelimit')
            flower = args[-1]['flower']
            flower.update(counts=None,unavailable='before_solving',stage=5)
            self.assertEqual(verify_events(*args),args[-1])
            self.bad(args,((3,'flower','stage'),9),((3,'flower','unavailable'),None))

    def test_complete_and_prefixes(self):
        for mode in ('ordered','native','conditional'):
            for status in ('optimal','timelimit'):
                for size in ([3] if mode == 'ordered' else [2,4]):
                    args = fixture(mode, status, size)
                    _,n,events,outcome = args
                    for i in range(len(events)+1):
                        self.assertTrue(verify_prefix(mode, n, events[:i]))
                        if i < len(events):
                            with self.assertRaises(ValueError):
                                verify_events(mode,n,events[:i],outcome)
                    self.assertEqual(verify_events(*args),outcome)
                    with self.assertRaises(ValueError):
                        verify_prefix(mode,n,events+[events[-1]])
                    with self.assertRaises(ValueError):
                        verify_prefix(mode,n,[events[1],events[0]])
                    self.bad(args, ((0,), 'other'), ((1,), True), ((2,),tuple(events)),
                             ((2,0,'bits',0),False), ((2,0,'score'),float(outcome['score'])),
                             ((2,0,'seconds'),0), ((2,-1,'stage'),'submitted'),
                             ((3,'stage'),'solved'), ((3,'mip_finished'),int(status=='optimal')),
                             ((3,'status'),'unknown'), ((3,'bits',0),2), ((3,'warm'),0),
                             ((3,'score'),True), ((3,'reported_mip'),outcome['score']+0.25),
                             ((3,'reported_dual'),float('nan')), ((3,'reported_dual'),1e20))

    def test_ordered_reject(self):
        self.bad(fixture(), ((2,1,'start'),False), ((2,2,'order'),[0,1,2]),
                 ((2,2,'order'),[1,1,2]), ((2,1,'x',0),1), ((2,1,'dual'),[0.]*3),
                 ((2,1,'dual',1),float('inf')), ((2,1,'lower'),'5'), ((2,1,'upper'),'5'),
                 ((2,1,'lower'),'6e0'), ((2,1,'upper'),'12/2'), ((2,1,'reported'),7.),
                 ((2,4,'start'),1), ((2,4,'possible_starts'),[0]), ((2,4,'n_lp'),2),
                 ((2,4,'integer_upper'),6.), ((2,4,'rank_certified'),1),
                 ((3,'selection','order'),[1,0,2]), ((3,'arithmetic_closure'),False),
                 ((3,'reported_dual'),None), ((3,'reported_dual'),6.25))

    def test_overlap_and_contradiction(self):
        args = fixture()
        lps, out = args[2], args[3]
        lps[1]['upper'] = '6000001/1000000'
        for sel in (lps[-2],out['selection']):
            sel['rank_certified'] = False
        self.assertFalse(verify_events(*args)['selection']['rank_certified'])
        # The reported difference is within tolerance, the rank is refuted.
        lps[1]['lower'] = lps[1]['upper']
        self.assertTrue(verify_prefix('ordered',3,lps[:4]))
        with self.assertRaises(ValueError):
            verify_prefix('ordered',3,lps[:5])

    def test_integers_and_censoring(self):
        args = fixture('ordered','timelimit')
        self.bad(args, ((3,'reported_dual'),5.749), ((3,'mip_finished'),True))
        args[3]['reported_dual'] = 5.75
        self.assertTrue(verify_events(*args)['arithmetic_closure'])
        args[3].update(bits=[1,1,1], score=7, reported_mip=7., reported_dual=None)
        with self.assertRaises(ValueError):
            verify_events(*args)
        args = fixture('ordered')
        # 2**53+1 is unrepresentable. A float difference would silently lose 1.
        z = 2**53+1
        for lp in args[2][1:4]:
            lp.update(lower=str(z), upper=str(z), reported=float(z))
        for s in (args[2][-2],args[3]['selection']):
            s.update(reported=float(z), integer_upper=z)
        args[3].update(bits=[1,1,1], score=z, reported_mip=float(z), reported_dual=float(z))
        with self.assertRaises(ValueError):
            verify_events(*args)

    def test_zero_flower_calls_reject_activity(self):
        for mode in ('native', 'conditional'):
            args = fixture(mode)
            counts = args[-1]['flower']['counts']
            for change in (dict(domreds_found=1), dict(constraints_found=1), dict(cuts_found=1),
                           dict(cuts_added_via_pool=1), dict(cuts_added_direct=1),
                           dict(cuts_applied=1, cuts_applied_direct=1),
                           dict(cuts_found=1, cuts_applied=1, cuts_applied_via_pool=1)):
                self.bad(args, ((3, 'flower', 'counts'), dict(counts, **change)))

    def test_native_and_conditional(self):
        for mode in ('conditional','native'):
            args = fixture(mode)
            self.bad(args, ((2,1,'mode'),'ordered'), ((3,'counts','and3'),0),
                     ((3,'flower','status'),'timelimit'), ((3,'flower','statistics_sha256'),'z'*64),
                     ((3,'flower','actual_scan_count'),0), ((3,'flower','frequency_enabled'),1),
                     ((3,'flower','counts','root_calls'),1), ((3,'flower','counts','cuts_applied'),1),
                     ((3,'flower','counts','cuts_found'),False),
                     ((3,'flower','config','scip',2),2), ((2,1,'config','flower','freq'),True),
                     ((2,1,'config','flower','scanand'),False),
                     ((2,1,'config','context','constraints/and/linearize'),True))
            for key,v in [('and2',7), ('and3',True), ('other',1), ('and3',0)]:
                case = deepcopy(args)
                case[2][1]['counts'][key] = case[3]['counts'][key] = v
                with self.assertRaises(ValueError):
                    verify_events(*case)
        for key,v in [('and3',3), ('count1',3), ('monotone3',11), ('weight2',5),
                      ('anchors2',7), ('singletons2',2), ('covers0',3), ('singletons1',2)]:
            case = fixture('conditional')
            case[2][1]['counts'][key] = case[3]['counts'][key] = v
            with self.assertRaises(ValueError):
                verify_events(*case)


if __name__ == '__main__':
    unittest.main()
