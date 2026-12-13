"""Deterministic in-process wiring only. The four-item mock is never dispatchable."""
from contextlib import contextmanager, redirect_stdout
from io import BytesIO, StringIO
from itertools import combinations
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import process_time
import unittest
from unittest.mock import patch

import numpy as np
import scipy
import highspy
import pyscipopt

import audit_results
import driver
from driver import validate, invalid_result
import identity as it
import native
import preflight
import reconcile
from reconcile import classify, timing_cost, slot
from test_audit_results import fixture
import worker


def mock_manifest():
    return dict(format='classical-proof-v1',commit='a'*40,seal=it.SEAL,cpu=30,
                slots=[it.slot_id(i) for i in range(24)],
                cases={k:it.digest(k.encode()) for k in it.KEYS},
                code={f:it.digest(f.encode()) for f in it.SOURCES})


def mock_input(capacity=33):
    c = np.array([10,1,1,1],dtype='<i8')
    p = np.triu(np.ones((4,4),dtype='<i8'),1)
    d = np.zeros((4,)*3,dtype='<i8')
    for i,j,k in combinations(range(4),3):
        d[i,j,k]=2
    w = np.array([10,11,12,14],dtype='<i8')
    stream = BytesIO()
    np.savez(stream,C=c,P=p,D=d,W=w,B=np.array(capacity,dtype='<i8'))
    return stream.getvalue()


def gap_result(key, mode):
    """A complete 80-item receipt with both upper bounds above the incumbent."""
    out = fixture(mode,'timelimit')[-1]
    bits = [1]+[0]*79
    out.update(bits=bits,warm=8,score=8,reported_mip=8.,reported_dual=11.)
    if mode=='ordered':
        out['selection'].update(n_lp=80,order=list(range(80)),reported=12.,integer_upper=12)
        out['arithmetic_closure'] = False
    elif mode=='native':
        density = int(key.split('_')[0])
        out['counts'] = dict(and2=3160*density//100,and3=82160*density//100)
    else:
        out['counts'] = dict(and2=3160,and3=82160,monotone2=6320,monotone3=246480,
                             anchors0=1,anchors1=80,anchors2=3160,count0=1,count1=80,
                             weight1=80,count2=3160,weight2=3160,covers0=1,covers1=80,covers2=3160)
    warm = it.digest(it.encode(dict(stage='warm',bits=bits,score=8)))
    return dict(dependency=it.VERSIONS,failure=None,last='rescored',last_cpu=1.,
                n_lp=80 if mode=='ordered' else 0,warm_sha=warm,outcome=out)


class Wiring(unittest.TestCase):
    def test_frozen_contract(self):
        obj = mock_manifest()
        names = obj['slots']
        self.assertEqual(len(set(names)),24)
        self.assertEqual(names[1],'01_25_80_1_ordered')
        self.assertEqual(names[-1],'23_100_80_2_conditional')
        with TemporaryDirectory() as d:
            root = Path(d)
            for f in it.SOURCES:
                p = root/f
                p.parent.mkdir(exist_ok=True)
                p.write_text(f)
            data = it.encode(obj)
            file = root/'manifest.json'
            file.write_bytes(data)
            h = it.digest(data)
            self.assertEqual(it.load(root,h),obj)
            with self.assertRaises(ValueError):
                it.verify(dict(obj,cpu=31))
            with self.assertRaises(ValueError):
                it.verify(dict(obj,slots=names[:-1]+names[:1]))
            (root/it.SOURCES[0]).write_text('altered')
            with self.assertRaises(ValueError):
                it.load(root,h)
            with self.assertRaises(ValueError):
                it.read(b'{"a":1,"a":1}\\n')
            with self.assertRaises(ValueError):
                it.freeze(root,'a'*40,b'{}')

    @contextmanager
    def mock_slot(self, mode, capacity=33):
        # Keep the real array parser and solvers. Substitute only the
        # four-item slot identity and the version of a local SCIP build.
        model = pyscipopt.Model()
        scip = [model.getMajorVersion(),model.getMinorVersion(),model.getTechVersion()]
        self.assertIn(scip,([10,0,2],[10,0,3]))
        deps = dict(python=list(sys.version_info[:3]),numpy=np.__version__,
                    scipy=scipy.__version__,highs=highspy.Highs().version(),
                    pyscipopt=pyscipopt.__version__,scip=scip)
        key = '100_4_1'
        blob = mock_input(capacity)
        sha = it.digest(blob)
        cwd = Path.cwd()
        with TemporaryDirectory() as t:
            root = Path(t).resolve()
            target = root/key
            target.mkdir()
            (target/'canonical.npz').write_bytes(blob)
            name = '00_'+key+'_'+mode
            stamp = dict(slot=name,array=sha,manifest='b'*64)
            folder = root/'attempts'/name
            folder.mkdir(parents=True)
            with patch.object(worker,'ROOT',root), patch.object(worker,'VERSIONS',deps), \
                 patch.dict(audit_results._CONFIG,scip=scip), patch.object(sys,'path',sys.path.copy()), \
                 patch.object(worker,'slot_id',return_value=name), \
                 patch.object(worker,'SLOTS',[(key,mode)]), \
                 patch.object(worker,'load',return_value={'cases':{key:sha}}):
                try:
                    os.chdir(folder)
                    yield root,folder,stamp
                finally:
                    os.chdir(cwd)

    def test_end_to_end_mock_input(self):
        for mode in it.MODES:
            with self.subTest(mode=mode), self.mock_slot(mode) as (root,folder,stamp):
                worker.work(0,stamp['manifest'],root,process_time()+6)
                with self.assertRaises((FileExistsError,ValueError)):
                    worker.work(0,stamp['manifest'],root,process_time()+6)
                timing = dict(rc=0,wall_timeout=False,wall=1.0)
                result = validate(folder,stamp,mode,timing)
                self.assertEqual(result['outcome']['score'],17)
                self.assertEqual(result['n_lp'],4 if mode=='ordered' else 0)
                self.assertEqual(validate(folder,stamp,mode,dict(timing,wall=180.0)),result)
                for change in (dict(rc=-27),dict(wall_timeout=True),dict(wall=181.0)):
                    failed = validate(folder,stamp,mode,dict(timing,**change))
                    self.assertIsNone(failed['outcome'])
                    self.assertEqual(failed['warm_sha'],result['warm_sha'])
                for wall in (False,1,-1.0,math.nan,math.inf):
                    with self.subTest(wall=wall), self.assertRaisesRegex(ValueError,'bad wall clock'):
                        validate(folder,stamp,mode,dict(timing,wall=wall))
                invalid = invalid_result(folder,mode,4,ValueError('later error'))
                self.assertEqual(invalid['warm_sha'],result['warm_sha'])
                self.assertIsNone(invalid['outcome'])
                (folder/'e001.json').unlink()
                with self.assertRaises(ValueError):
                    validate(folder,stamp,mode,timing)
                (folder/'e000.json').write_bytes(b'{')
                self.assertEqual(invalid_result(folder,mode,4,ValueError())['warm_sha'],'malformed')

    def test_bad_mock_input(self):
        blob = mock_input()
        with self.assertRaises(ValueError):
            worker.inputs(blob,'0'*64,'100_4_1')
        with self.assertRaises(ValueError):
            worker.inputs(blob,it.digest(blob),'50_4_1')

    def test_result_commit_overrun(self):
        put = worker.put
        def commit(path, record):
            put(path,record)
            if path.name=='result.json':
                clock.return_value = 29.509

        for mode in it.MODES:
            with self.subTest(mode=mode), self.mock_slot(mode) as (root,folder,stamp), \
                 patch.object(worker,'process_time',return_value=29.499) as clock, \
                 patch.object(worker,'put',side_effect=commit):
                with self.assertRaisesRegex(ValueError,'^result commit overrun$') as caught:
                    worker.work(0,stamp['manifest'],root,29.5)
                result = it.read((folder/'result.json').read_bytes())
                self.assertEqual(result['cpu'],29.499)
                self.assertEqual(result['outcome']['score'],17)
                exc = caught.exception
                worker.put(folder/'failure.json',dict(kind=type(exc).__name__,detail=str(exc),cpu=clock()))
                failed = validate(folder,stamp,mode,dict(rc=1,wall_timeout=False,wall=30.0))
                self.assertIsNone(failed['outcome'])
                self.assertEqual(failed['failure'],['ValueError','result commit overrun'])
                warm = it.read((folder/'e000.json').read_bytes())['event']
                self.assertEqual(failed['warm_sha'],it.digest(it.encode(warm)))

    def test_corrupt_first_event(self):
        warm = dict(stage='warm',bits=[1,0,0,0],score=10)
        row = dict(cpu=1.0,event=warm)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            first = folder/'e000.json'
            def recover():
                return invalid_result(folder,'native',4,ValueError())['warm_sha']
            self.assertIsNone(recover())
            first.write_bytes(it.encode(row))
            self.assertEqual(recover(),it.digest(it.encode(warm)))
            for bad in (dict(row,cpu=False),dict(event=warm),dict(row,extra=1),dict(row,cpu=30.0)):
                with self.subTest(record=bad):
                    first.write_bytes(it.encode(bad))
                    self.assertEqual(recover(),'malformed')
            first.unlink()
            (folder/'e001.json').write_bytes(it.encode(row))
            self.assertEqual(recover(),'malformed')

    def test_conditional_cover_mismatch(self):
        conditional = native._conditional
        def tamper(model, x, products, w, b):
            counts = conditional(model,x,products,w,b)
            # At total weight 47, only the full set can be overweight.
            # Flip all three cover counts so the structural audit still passes.
            covers = dict(covers0=1,covers1=4,covers2=6)
            if sum(w)>b:
                for key,value in covers.items():
                    self.assertEqual(counts.pop(key),value)
            else:
                self.assertNotIn('covers0',counts)
                counts.update(covers)
            return counts

        for capacity in (46,47,48):
            with self.subTest(capacity=capacity), self.mock_slot('conditional',capacity) as (root,folder,stamp), \
                 patch.object(native,'_conditional',side_effect=tamper):
                with self.assertRaisesRegex(ValueError,'conditional cover mismatch'):
                    worker.work(0,stamp['manifest'],root,process_time()+6)
                self.assertFalse((folder/'result.json').exists())

    def test_unbuffered_launch_and_wall_overrun(self):
        timing = dict(rc=0,wall_timeout=False,wall=181.0,user=1.0,system=0.1)
        def late_check(argv, folder, log):
            log.write_bytes(preflight._CHECKS)
            return timing

        manifest = mock_manifest()
        expected = it.digest(it.encode(manifest))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'attempts').mkdir()
            with patch.object(driver,'ROOT',root), patch.object(driver,'run_one',return_value=timing) as run:
                driver.attempt(0,manifest,expected,root)
                self.assertEqual(run.call_args.args[0][1:4],['-I','-B','-u'])
            with patch.object(preflight,'ROOT',root), patch.object(preflight,'load',return_value=manifest), \
                 patch.object(preflight,'run_one',side_effect=late_check) as run, redirect_stdout(StringIO()):
                with self.assertRaisesRegex(ValueError,'preflight failure'):
                    preflight.launch(expected)
                self.assertEqual(run.call_args.args[0][1:4],['-I','-B','-u'])

    def test_wall_overrun_receipts(self):
        manifest = mock_manifest()
        expected = it.digest(it.encode(manifest))
        prior = [dict(d=d,n=n,i=i,reports={'mock':dict(total=8)})
                 for d,n,i in (map(int,k.split('_')) for k in it.KEYS)]
        joined = it.encode(dict(canonical_sha256=manifest['cases'],rows=prior))
        blobs, trusted = {}, {}
        def record(index, timing, result):
            name = it.slot_id(index)
            key,mode = it.SLOTS[index]
            inventory = it.digest(name.encode())
            blobs[name] = it.encode(dict(slot=name,array=manifest['cases'][key],manifest=expected,
                                         inventory=inventory,timing=timing,result=result))
            trusted[name] = dict(receipt=it.digest(blobs[name]),inventory=inventory)

        timing = dict(rc=0,wall_timeout=False,wall=180.,user=1.,system=0.25,maxrss_kb=45000)
        for index,(key,mode) in enumerate(it.SLOTS):
            record(index,timing,gap_result(key,mode))
        first = it.slot_id(0)
        result = it.read(blobs[first])['result']
        with patch.object(reconcile,'JOIN',it.digest(joined)):
            baseline = reconcile.summarize(manifest,joined,blobs,trusted)
            self.assertEqual(baseline['cases'][it.KEYS[0]]['status'],'remaining_gap')
            self.assertEqual(baseline['wall_overrun'],[])
            for late in (dict(timing,wall=181.),dict(timing,wall_timeout=True)):
                with self.subTest(timing=late):
                    record(0,late,result)
                    with self.assertRaisesRegex(ValueError,'failed attempt retained a score'):
                        slot(blobs[first],manifest,expected,0,trusted)
                    with self.assertRaisesRegex(ValueError,'failed attempt retained a score'):
                        reconcile.summarize(manifest,joined,blobs,trusted)
                    record(0,late,dict(result,last='warm_submitted',outcome=None))
                    cost, failed = slot(blobs[first],manifest,expected,0,trusted)
                    self.assertEqual(cost,1.25)
                    self.assertIsNone(failed['outcome'])
                    self.assertEqual(failed['warm_sha'],result['warm_sha'])
                    summary = reconcile.summarize(manifest,joined,blobs,trusted)
                    self.assertEqual(summary['cpu'],24*1.25)
                    self.assertEqual(summary['overrun'],[])
                    self.assertEqual(summary['wall_overrun'],[first])
                    case = summary['cases'][it.KEYS[0]]
                    self.assertEqual((case['status'],case['complete']),('incomplete',2))

    def test_incomplete_is_not_difficulty(self):
        def outcome(status='timelimit',price=11,upper=12):
            return dict(warm_sha='a'*64,outcome=dict(status=status,score=8,reported_dual=price,
                                                     selection=dict(integer_upper=upper)))
        early = outcome()
        early['outcome']['flower'] = dict(unavailable='before_solving')
        self.assertEqual(classify(8,[early,outcome(),outcome()])['status'],'early_timeout')
        self.assertEqual(classify(8,[outcome()]*3)['status'],'remaining_gap')
        self.assertEqual(classify(8,[outcome(price=8.2)]*3)['status'],'numerical_only')
        self.assertEqual(classify(8,[outcome(upper=8)]*3)['status'],'arithmetic')
        self.assertEqual(classify(8,[outcome(),None,outcome()])['status'],'incomplete')
        self.assertEqual(classify(8,[outcome(price=None)]*3)['status'],'unresolved_bound')
        with self.assertRaises(ValueError):
            classify(13,[outcome()]*3)
        with self.assertRaises(ValueError):
            classify(8,[outcome(),dict(outcome(),warm_sha='c'*64),outcome()])
        with self.assertRaises(ValueError):
            classify(8,[None,None])

    def test_failed_receipts(self):
        t = dict(rc=-27,wall_timeout=False,user=28.,system=1.86,wall=30.1,maxrss_kb=45000)
        name = it.slot_id(0)
        h = 'f'*64
        m = dict(cases={it.KEYS[0]:h})
        def receipt(out):
            return it.encode(dict(slot=name,array=h,manifest=h,inventory=h,
                                  timing=t,result=dict(outcome=out,warm_sha=h)))
        blob = receipt(None)
        inventory = {name:dict(receipt=it.digest(blob),inventory=h)}
        cost, failed = slot(blob,m,h,0,inventory)
        self.assertEqual((cost,failed),(29.86,dict(warm_sha=h,outcome=None)))
        solved = dict(warm_sha=h,outcome=dict(score=8,reported_dual=8,
                                             selection=dict(integer_upper=8)))
        partial = classify(8,[solved,solved,failed])
        self.assertEqual((partial['status'],partial['complete']),('incomplete',2))
        self.assertTrue(partial['arithmetic_closed'])
        self.assertIsNone(classify(8,[solved,failed,solved])['arithmetic_upper'])
        with self.assertRaisesRegex(ValueError,'inconsistent warm'):
            classify(8,[solved,solved,dict(failed,warm_sha='c'*64)])
        for warm in ('malformed',None):
            blob = it.encode(dict(slot=name,array=h,manifest=h,inventory=h,
                                  timing=t,result=dict(outcome=None,warm_sha=warm)))
            inventory[name]['receipt'] = it.digest(blob)
            if warm is None:
                _, unstarted = slot(blob,m,h,0,inventory)
                self.assertEqual(classify(8,[solved,solved,unstarted])['complete'],2)
            else:
                with self.assertRaisesRegex(ValueError,'malformed'):
                    slot(blob,m,h,0,inventory)
        for bad in (dict(user=math.nan),dict(rc=True),dict(system=-1.)):
            with self.assertRaises(ValueError):
                timing_cost(dict(t,**bad))
        with self.assertRaises(ValueError):
            slot(blob,m,h,1,inventory)
        blob = receipt({'score':1})
        inventory[name]['receipt'] = it.digest(blob)
        with self.assertRaises(ValueError):
            slot(blob,m,h,0,inventory)


if __name__=='__main__':
    unittest.main()
