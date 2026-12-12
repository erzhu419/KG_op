"""Deterministic in-process wiring only. The four-item mock is never dispatchable."""
from io import BytesIO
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
from driver import validate, invalid_result
import identity as it
from reconcile import classify, timing_cost, slot
import worker


class Wiring(unittest.TestCase):
    def test_frozen_contract(self):
        names = [it.slot_id(i) for i in range(24)]
        self.assertEqual(len(set(names)),24)
        self.assertEqual(names[1],'01_25_80_1_ordered')
        self.assertEqual(names[-1],'23_100_80_2_conditional')
        with TemporaryDirectory() as d:
            root = Path(d)
            for f in it.SOURCES:
                p = root/f
                p.parent.mkdir(exist_ok=True)
                p.write_text(f)
            obj = dict(format='classical-proof-v1',commit='a'*40,seal=it.SEAL,cpu=30,
                       slots=names,cases={k:it.digest(k.encode()) for k in it.KEYS},
                       code={f:it.digest(f.encode()) for f in it.SOURCES})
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

    def test_end_to_end_mock_input(self):
        # Mock only the control-plane identity and the environment version
        # of a local build. No change to the input parser or model outputs.
        model = pyscipopt.Model()
        scip = [model.getMajorVersion(),model.getMinorVersion(),model.getTechVersion()]
        self.assertIn(scip,([10,0,2],[10,0,3]))
        deps = dict(python=list(sys.version_info[:3]),numpy=np.__version__,
                    scipy=scipy.__version__,highs=highspy.Highs().version(),
                    pyscipopt=pyscipopt.__version__,scip=scip)
        key = '100_4_1'
        c = np.array([10,1,1,1],dtype='<i8')
        p = np.triu(np.ones((4,4),dtype='<i8'),1)
        d = np.zeros((4,)*3,dtype='<i8')
        for i,j,k in combinations(range(4),3):
            d[i,j,k]=2
        w = np.array([10,11,12,14],dtype='<i8')
        stream = BytesIO()
        np.savez(stream,C=c,P=p,D=d,W=w,B=np.array(33,dtype='<i8'))
        blob = stream.getvalue()
        sha = it.digest(blob)
        cwd = Path.cwd()
        with TemporaryDirectory() as t:
            root = Path(t).resolve()
            target = root/key
            target.mkdir()
            (target/'canonical.npz').write_bytes(blob)
            for mode in it.MODES:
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
                        worker.work(0,'b'*64,root,process_time()+6)
                        with self.assertRaises((FileExistsError,ValueError)):
                            worker.work(0,'b'*64,root,process_time()+6)
                    finally:
                        os.chdir(cwd)
                    timing = dict(rc=0,wall_timeout=False)
                    result = validate(folder,stamp,mode,timing)
                    self.assertEqual(result['outcome']['score'],17)
                    self.assertEqual(result['n_lp'],4 if mode=='ordered' else 0)
                    failed = validate(folder,stamp,mode,dict(timing,rc=-27))
                    self.assertIsNone(failed['outcome'])
                    self.assertEqual(failed['warm_sha'],result['warm_sha'])
                    invalid = invalid_result(folder,mode,4,ValueError('later error'))
                    self.assertEqual(invalid['warm_sha'],result['warm_sha'])
                    self.assertIsNone(invalid['outcome'])
                    (folder/'e001.json').unlink()
                    with self.assertRaises(ValueError):
                        validate(folder,stamp,mode,timing)
                    (folder/'e000.json').write_bytes(b'{')
                    self.assertEqual(invalid_result(folder,mode,4,ValueError())['warm_sha'],'malformed')
        with self.assertRaises(ValueError):
            worker.inputs(blob,'0'*64,key)
        with self.assertRaises(ValueError):
            worker.inputs(blob,sha,'50_4_1')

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
