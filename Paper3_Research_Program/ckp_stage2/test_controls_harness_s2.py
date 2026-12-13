"""Synthetic CKPs, independent exhaustive checks and guarded Stage-2 replay."""
from contextlib import redirect_stdout
from fractions import Fraction
from io import StringIO
from itertools import combinations
import json
from math import comb, inf, nextafter
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
from time import process_time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from ckp_stage2 import controls_s2 as ctl, guard120, harness_s2 as harness
from ordered.warm import exact_score, warm


class GuardTests(unittest.TestCase):
    def test_live_limits_before_and_after_child_setup(self):
        self.assertEqual((guard120._CPU, guard120._PROFILE, guard120._DEADLINE, guard120._WALL),
                         (120, 119.5, 118.5, 360.0))
        script = """
import json, os, resource, signal, sys, time
sys.path.insert(0, sys.argv[1])
from ckp_stage2 import guard120
os.chdir(os.environ['SLOT_DIRECTORY'])
cpu = resource.getrlimit(resource.RLIMIT_CPU)
core = resource.getrlimit(resource.RLIMIT_CORE)
deadline = guard120.child_limits()
profile = signal.getitimer(signal.ITIMER_PROF)[0] + time.process_time()
print(json.dumps([cpu, core, deadline, profile, os.getcwd(), os.getpgrp() == os.getpid(),
                  len(os.listdir('/proc/self/task')), [os.environ[k] for k in sys.argv[2:]]]))
"""
        argv = [sys.executable, '-I', '-B', '-c', script, str(Path(__file__).resolve().parents[1]),
                'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'TBB_NUM_THREADS']
        with TemporaryDirectory() as folder, patch.dict(os.environ, OPENBLAS_NUM_THREADS='7',
                                                        MKL_DOMAIN_NUM_THREADS='MKL_ALL=8'):
            log = Path(folder) / 'worker.log'
            receipt = guard120.run_one(argv, folder, log)
            self.assertEqual(receipt['rc'], 0, log.read_text())
            self.assertFalse(receipt['wall_timeout'])
            self.assertGreater(receipt['user'] + receipt['system'], 0)
            cpu, core, deadline, profile, cwd, leader, threads, limits = json.loads(log.read_text())
            self.assertEqual((cpu, core, deadline), ([120, 120], [0, 0], 118.5))
            self.assertAlmostEqual(profile, 119.5, delta=0.05)
            self.assertEqual(Path(cwd), Path(folder).resolve())
            self.assertTrue(leader)
            self.assertEqual((threads, limits), (1, ['1'] * 5))
            with self.assertRaises(FileExistsError):
                guard120.run_one(argv, folder, log)

    def test_wall_cutoff_kills_and_reaps(self):
        with TemporaryDirectory() as folder, patch.object(guard120, '_WALL', 0.05):
            argv = [sys.executable, '-I', '-B', '-c', 'import time; time.sleep(3)']
            receipt = guard120.run_one(argv, folder, Path(folder) / 'worker.log')
            self.assertTrue(receipt['wall_timeout'])
            self.assertEqual(receipt['rc'], -signal.SIGKILL)


def _instances():
    rng = np.random.default_rng(4501)
    for n in range(5, 10):
        for percent in (20, 35, 50, 65, 80, 90):
            c = rng.integers(0, 21, n)
            p = np.triu(rng.integers(0, 31, (n, n)), 1)
            d = np.zeros((n, n, n), dtype=int)
            for triple in combinations(range(n), 3):
                if rng.random() < percent / 100:
                    d[triple] = rng.integers(1, 101)
            w = rng.integers(1, 16, n)
            yield c, p, d, w, max(int(w.max()), int(w.sum()) * percent // 100)


def _exhaustive(data):
    """Score in original index order and count feasible sets by shell independently."""
    c, p, d, w, b = data
    n = len(w)
    order = sorted(range(n), key=w.__getitem__)
    maxima, counts = [], []
    for k in range(n + 1):
        if sum(int(w[i]) for i in order[:k]) > b:
            break
        maxima.append(0)
        counts.append([0] * (min(k, n-k) + 1))
        for items in combinations(range(n), k):
            if sum(int(w[i]) for i in items) <= b:
                counts[k][len(set(items).difference(order[:k]))] += 1
                score = (sum(int(c[i]) for i in items) +
                         sum(int(p[ij]) for ij in combinations(items, 2)) +
                         sum(int(d[ijk]) for ijk in combinations(items, 3)))
                maxima[k] = max(maxima[k], score)
    return maxima, counts


def _solve(fn, data, *, empty=False, seconds=10, **kwargs):
    bits, score = ([0] * len(data[3]), 0) if empty else warm(*data)
    out = fn(*data, deadline=process_time()+seconds, warm_bits=bits, warm_score=score, **kwargs)
    json.dumps(out, allow_nan=False)
    return out


class ControlTests(unittest.TestCase):
    def test_c5_exact_layers_and_swap_counts(self):
        for index, data in enumerate(_instances()):
            with self.subTest(index=index):
                maxima, counts = _exhaustive(data)
                out = _solve(ctl.solve_c5, data, empty=True)
                self.assertEqual(out['status'], 'certified')
                self.assertTrue(out['certified_closed'])
                self.assertEqual(out['certified_upper'], max(maxima))
                self.assertEqual(out['best_score'], exact_score(*data, out['best_bits']))
                self.assertEqual(out['best_score'], max(maxima))
                t = out['telemetry']
                self.assertEqual(t['k_max'], len(maxima)-1)
                self.assertEqual(t['cell_counts'], counts)
                done = t['enumerated_k_list']
                self.assertEqual(t['layers_fully_enumerated'], len(done))
                self.assertEqual(t['subsets_enumerated'], sum(sum(counts[k]) for k in done))
                for k, optimum in enumerate(maxima):
                    self.assertGreaterEqual(t['k_upper'][k], optimum)
                    if k in done:
                        self.assertEqual(t['k_upper'][k], optimum)

    def test_c5_complement_breaks_both_old_count_limits(self):
        # Every positive k has the same upper bound. Highest k wins the tie.
        n, k = 18, 11
        c = np.zeros(n, int)
        c[-1] = 1
        data = c, np.zeros((n, n), int), np.zeros((n,)*3, int), np.ones(n, int), k
        out = _solve(ctl.solve_c5, data, empty=True)
        t = out['telemetry']
        self.assertEqual(t['enumerated_k_list'], [k])
        self.assertIn(k, t['complement_k_list'])
        self.assertEqual(t['subsets_enumerated'], comb(n, k))
        self.assertGreater(t['subsets_enumerated'], 20_000)
        self.assertGreater(max(t['cell_counts'][k]), 2_000)
        self.assertEqual(out['best_bits'][-1], 1)
        self.assertEqual(out['certified_upper'], 1)

    def test_c5_bound_priority_precedes_cardinality(self):
        # Only a singleton can contain the profitable heavy item.
        data = (np.array([0, 0, 0, 0, 0, 100]), np.zeros((6, 6), int),
                np.zeros((6,)*3, int), np.array([1, 1, 1, 1, 1, 5]), 5)
        out = _solve(ctl.solve_c5, data, empty=True)
        self.assertEqual(out['telemetry']['k_max'], 5)
        self.assertEqual(out['telemetry']['enumerated_k_list'], [1])
        self.assertEqual(out['certified_upper'], 100)

    def test_c5_wide_weights_and_unbounded_integer_scores(self):
        c, p, d, w, b = list(_instances())[-2]
        factor = 2**67 + 13
        data = tuple(a.astype(object) * factor for a in (c, p, d, w)) + (b * factor,)
        maxima, counts = _exhaustive(data)
        out = _solve(ctl.solve_c5, data, empty=True)
        self.assertEqual(out['telemetry']['cell_counts'], counts)
        self.assertEqual(out['best_score'], max(maxima))
        self.assertEqual(out['certified_upper'], max(maxima))

    def test_c5_cutoff_keeps_all_unfinished_bounds(self):
        data = list(_instances())[-1]
        out = _solve(ctl.solve_c5, data, empty=True, seconds=0)
        self.assertEqual(out['status'], 'timelimit')
        self.assertEqual(out['telemetry']['subsets_enumerated'], 0)
        maxima, _ = _exhaustive(data)
        for bound, optimum in zip(out['telemetry']['k_upper'], maxima, strict=True):
            self.assertGreaterEqual(bound, optimum)

    def test_c5_mid_layer_cutoff_retains_unseen_triple(self):
        # The first positive score needs at least three swaps. Interrupt
        # during the long r=2 cell, when the observed maximum is still zero.
        n, k = 24, 12
        d = np.zeros((n,)*3, int)
        d[-3, -2, -1] = 1
        data = np.zeros(n, int), np.zeros((n, n), int), d, np.ones(n, int), k
        left = ctl.phase1._left

        def cutoff(stop, stage):
            if stage == 'enumeration':
                raise ctl.phase1.Incomplete('CPU limit during enumeration')
            return left(stop, stage)

        with patch.object(ctl.phase1, '_left', cutoff):
            out = _solve(ctl.solve_c5, data, empty=True)
        t = out['telemetry']
        self.assertEqual(t['cell_counts'][k], [comb(k, r)**2 for r in range(k+1)])
        self.assertGreater(t['subsets_enumerated'], 0)
        self.assertEqual(t['enumerated_k_list'], [])
        self.assertEqual(t['k_upper'][k], 1)
        self.assertEqual(out['best_score'], 0)
        self.assertEqual(out['status'], 'timelimit')

    def test_c8_both_lp_certificates(self):
        tightened = 0
        for index, data in enumerate(_instances()):
            with self.subTest(index=index):
                optimum = max(_exhaustive(data)[0])
                out = _solve(ctl.solve_c8, data)
                t = out['telemetry']
                self.assertTrue(t['lp_complete'])
                self.assertEqual(t['lp1_status'], 'optimal')
                self.assertEqual(t['rlt2_status'], 'optimal')
                self.assertIs(type(t['cert_8a']), int)
                self.assertIs(type(t['cert_8b']), int)
                self.assertGreaterEqual(t['rlt2_dual_upper'], optimum)
                self.assertLessEqual(t['rlt2_dual_upper'], t['cert_8a'])
                self.assertGreaterEqual(t['cert_8b'], optimum)
                self.assertLessEqual(t['cert_8b'], t['cert_8a'])
                tightened += t['cert_8b'] < t['cert_8a']
                self.assertEqual(out['certified_upper'], t['cert_8b'])
                self.assertEqual(out['best_score'], exact_score(*data, out['best_bits']))
        self.assertGreater(tightened, 0)

    def test_box_dual_exact_residual_and_upward_rounding(self):
        a = csr_matrix([[1.5, -0.75, 0.], [0., 1.25, 1.]])
        # Clip the negative suggestion. U = 2**53 + 2 - y0/4.
        exact = 2**53 + 2 - Fraction(0.1)/4
        value, numerical = ctl._certify_box_lp_dual(
            a, [0.5, 1.], [2**53+1, 1, -1], [0.1, -100.])
        self.assertEqual(value, 2**53+1)
        self.assertGreaterEqual(Fraction(numerical), exact)
        self.assertLess(Fraction(nextafter(numerical, -inf)), exact)
        # A binary64 subtraction would erase the entire residual here.
        self.assertEqual(ctl._certify_box_lp_dual(
            csr_matrix([[1]]), [0], [2**60+1], [float(2**60)]), (1, 1.))

    def test_box_dual_numpy_scale_rescales_beyond_int64(self):
        with np.errstate(over='raise'):
            bound, dual = ctl._certify_box_lp_dual(
                csr_matrix([[1]]), [1], [1], [float(2**32)], cost_scale=np.int64(2**31))
        self.assertIs(type(bound), int)
        self.assertEqual((bound, dual), (2**63, float(2**63)))

    def test_c8_tight_pairs_and_oversized_profits(self):
        w = np.array([2, 3, 4, 5, 6])
        c, p, d = np.zeros(5, int), np.zeros((5, 5), int), np.zeros((5,)*3, int)
        p[0, 1], p[3, 4], d[0, 1, 2] = 37, 10000, 20000
        data = c, p, d, w, 5
        self.assertEqual(_solve(ctl.solve_c8, data)['certified_upper'], 37)
        with self.assertRaises(ArithmeticError):
            ctl.solve_c8(*data, deadline=process_time()+10, warm_bits=[0]*5, warm_score=38)
        c[0] = 2**60 + 1
        out = _solve(ctl.solve_c8, data)
        self.assertGreaterEqual(out['certified_upper'], 2**60 + 38)
        self.assertEqual(out['best_score'], 2**60 + 38)

    def test_c8_rlt_timeout_preserves_lp1(self):
        data = list(_instances())[-1]
        with patch.object(ctl, '_rlt2', side_effect=ctl.phase1.Incomplete('CPU limit during 8B')):
            out = _solve(ctl.solve_c8, data, empty=True)
        t = out['telemetry']
        self.assertFalse(t['lp_complete'])
        self.assertEqual(out['status'], 'timelimit')
        self.assertEqual(t['rlt2_status'], 'timelimit')
        self.assertIsNone(t['cert_8b'])
        self.assertEqual(out['certified_upper'], t['cert_8a'])
        self.assertGreaterEqual(t['cert_8a'], max(_exhaustive(data)[0]))

    def test_c8_lp1_timeout_followed_by_optimal_rlt_is_partial(self):
        data = list(_instances())[-1]
        upper = max(_exhaustive(data)[0])
        with patch.object(ctl, '_solve_box', side_effect=[
                (upper, float(upper), 'timelimit'), (upper, float(upper), 'optimal')]):
            out = _solve(ctl.solve_c8, data)
        self.assertFalse(out['telemetry']['lp_complete'])

    def test_c8_highs_timelimit_before_dual_is_available(self):
        data = list(_instances())[-1]
        with patch.object(ctl.hs, 'Highs') as highs:
            solver = highs.return_value
            for method in (solver.setOptionValue, solver.addCols, solver.addRows):
                method.return_value = ctl.hs.HighsStatus.kOk
            solver.getModelStatus.return_value = ctl.hs.HighsModelStatus.kTimeLimit
            solver.getSolution.return_value.dual_valid = False
            out = _solve(ctl.solve_c8, data)
        t = out['telemetry']
        self.assertEqual((t['lp1_status'], t['rlt2_status']), ('timelimit', 'timelimit'))
        self.assertGreaterEqual(t['cert_8a'], max(_exhaustive(data)[0]))
        self.assertIsNone(t['cert_8b'])
        self.assertEqual(out['certified_upper'], t['cert_8a'])

    def test_frozen_arithmetic_wrappers(self):
        data = list(_instances())[3]
        optimum = max(_exhaustive(data)[0])
        for arm in ('C1', 'C2', 'C3', 'C4', 'C6', 'C10'):
            with self.subTest(arm=arm):
                out = _solve(getattr(ctl, 'solve_' + arm.lower()), data,
                             proof_path=None, stats_path=None, finish_reserve=2.5)
                self.assertEqual(out['arm'], arm)
                self.assertIsNone(out['proof_file'])
                self.assertGreaterEqual(out['certified_upper'], optimum)
                self.assertEqual(out['best_score'], exact_score(*data, out['best_bits']))
                self.assertEqual(out['best_score'], optimum)
                self.assertIs(out['certified_closed'], out['certified_upper'] == optimum)

    @staticmethod
    def _load_native():
        root = Path(__file__).resolve().parents[1]
        sys.path[:0] = [str(root / 'products'), str(root / 'ordered')]
        try:
            from products import native
            return native
        finally:
            del sys.path[:2]

    def test_native_incomplete_near_deadline_never_counts_as_timelimit(self):
        native = self._load_native()

        data = list(_instances())[3]
        bits, score = warm(*data)
        with patch.object(ctl, 'process_time', return_value=115.51), \
             patch.object(native, 'evaluate', side_effect=native.Incomplete('invalid dual')):
            out = ctl.solve_c9(*data, deadline=118.5, warm_bits=bits, warm_score=score,
                               stats_path=Path('unused'))
        self.assertEqual(out['status'], 'incomplete')
        self.assertEqual(out['telemetry']['native_error'], 'invalid dual')
        self.assertNotIn('flower', out['telemetry'])
        self.assertFalse(out['numerical_closed'])
        self.assertIsNone(out['numerical_upper'])
        self.assertEqual((tuple(out['best_bits']), out['best_score']), (bits, score))

    def test_native_timelimit_requires_normal_return_with_flower(self):
        native = self._load_native()

        data = list(_instances())[3]
        bits, score = warm(*data)
        result = dict(bits=bits, score=score, reported_dual=None, status='timelimit')
        with patch.object(native, 'evaluate', return_value=result):
            self.assertEqual(_solve(ctl.solve_c9, data, stats_path=Path('unused'))['status'],
                             'incomplete')
            result['flower'] = {}
            out = _solve(ctl.solve_c9, data, stats_path=Path('unused'))
        self.assertEqual(out['status'], 'timelimit')
        self.assertIn('flower', out['telemetry'])

    def test_native_scip_only_closes_numerically(self):
        data = list(_instances())[3]
        with TemporaryDirectory() as tmp:
            stats = Path(tmp) / 'scip_stats.txt'
            out = _solve(ctl.solve_c9, data, stats_path=stats)
            self.assertIn('flower', json.loads(stats.read_bytes())['separator']['plugins'])
            self.assertEqual(out['arm'], 'C9')
            self.assertIsNone(out['proof_file'])
            self.assertIsNone(out['certified_upper'])
            self.assertFalse(out['certified_closed'])
            self.assertTrue(out['numerical_closed'])
            self.assertEqual(out['status'], 'optimal')
            self.assertEqual(out['best_score'], exact_score(*data, out['best_bits']))
            self.assertEqual(out['best_score'], max(_exhaustive(data)[0]))
            self.assertAlmostEqual(out['numerical_upper'], out['best_score'])
            late = _solve(ctl.solve_c9, data, stats_path=Path(tmp) / 'late.txt', seconds=0)
            self.assertEqual(late['status'], 'incomplete')
            self.assertIn('CPU limit', late['telemetry']['native_error'])
            self.assertFalse(late['numerical_closed'])
            self.assertIsNone(late['numerical_upper'])
            self.assertEqual((tuple(late['best_bits']), late['best_score']), warm(*data))


def _outcome(arm, upper, score=100, bits=None):
    return dict(arm=arm, certified_upper=upper, numerical_upper=None, best_score=score,
                best_bits=[0]*80 if bits is None else bits, certified_closed=upper == score,
                numerical_closed=False, status='certified' if upper == score else 'timelimit',
                proof_file=harness.PROOF_FILE if arm in harness.PROOF_ARMS else None,
                telemetry={'flower': {}} if arm == 'C9' else {})


def _proof_result(out):
    return dict(valid=True, certified_upper=out['certified_upper'],
                incumbent_score=out['best_score'], certified_closed=out['certified_closed'],
                nodes_checked=len(out['best_bits'])+1, error=None)


def _report_for(row, key):
    out = row['result']['outcome']
    return dict(_proof_result(out), manifest=row['manifest'], slot=row['slot'],
                arm=out['arm'], case_key=key, npz_sha256=row['array'],
                receipt_sha256=harness.digest(harness.encode(row)),
                inventory_sha256=row['inventory'], proof_sha256=row['proof_sha256'])


class ReconciliationTests(unittest.TestCase):
    """Four R44 closures, two exclusive additions and two mutually open cases."""

    def setUp(self):
        self.keys = [f'{d}_80_{i}' for d in (25, 50, 75, 100) for i in (1, 2)]
        cases = {key: str(i)*64 for i, key in enumerate(self.keys)}
        self.manifest = dict(cases=cases, cpu=120)
        expected = harness.manifest_digest(self.manifest)
        self.prior = dict.fromkeys(cases, 98)
        self.receipts, self.proofs, self.slot = {}, {}, {}
        for name, (key, arm) in harness._slots(self.manifest).items():
            i = self.keys.index(key)
            self.slot[i, arm] = name
            upper = 100 if i in (1, 3, 4, 5) else 200
            if arm == 'C11':
                upper = ([100]*6 + [150, 160])[i]
            elif arm == 'C9':
                upper = None
            out = _outcome(arm, upper)
            result = dict(outcome=out, warm_score=95, warm_sha='a'*64, last_cpu=0.9,
                          failure=None)
            timing = dict(rc=0, wall_timeout=False, user=1., system=0.1, wall=1.5, maxrss_kb=12)
            row = self.receipts[name] = dict(slot=name, manifest=expected, array=cases[key],
                                             inventory='b'*64, timing=timing, result=result)
            if arm in harness.PROOF_ARMS:
                row['proof_sha256'] = harness.digest(name.encode())
                self.proofs[name] = _report_for(row, key)

    def set_upper(self, i, arm, upper):
        name = self.slot[i, arm]
        out = self.receipts[name]['result']['outcome'] = _outcome(arm, upper)
        if name in self.proofs:
            self.proofs[name] = _report_for(self.receipts[name], self.keys[i])
        return out

    def report(self):
        return harness.reconcile_stage2(self.manifest, self.receipts, self.prior, self.proofs)

    def test_complete_gate_and_exact_ratios(self):
        report = self.report()
        self.assertEqual(report['reserved'], 13*8*120)
        for field in ('failed', 'overrun', 'wall_overrun', 'missing'):
            self.assertEqual(report[field], [])
        row = report['cases'][self.keys[6]]
        self.assertEqual((row['L'], row['U_strong']), (100, 200))
        self.assertEqual(row['GCR'], dict(C10=[0, 1], C11=[1, 2], C12=[0, 1], C13=[0, 1]))
        self.assertIsNone(report['cases'][self.keys[1]]['GCR']['C11'])
        gate = report['gate']
        self.assertEqual(gate['decision'], 'GO')
        self.assertTrue(all(gate[k]['passed'] for k in 'ABC'))
        self.assertEqual(gate['A']['proofs_verified'], 8)
        b = gate['B']
        self.assertEqual((b['closed'], b['exclusive'], b['tightened'], b['strong_open']),
                         (6, 2, 3, 4))
        self.assertEqual(set(gate['C']['contrasts']), {'C5', 'C7', 'C12', 'C13'})
        for contrast in [gate['C']['vs_c10'], *gate['C']['contrasts'].values()]:
            self.assertEqual(contrast['exclusive_cases'], [self.keys[0], self.keys[2]])
            self.assertEqual(contrast['upper_reduction'][self.keys[6]], 50)

    def test_gate_a_requires_matching_verified_proofs_and_prior_closures(self):
        no_proof = harness.reconcile_stage2(self.manifest, self.receipts, self.prior)
        self.assertFalse(no_proof['gate']['A']['passed'])
        proof = self.proofs[self.slot[0, 'C11']]
        for bad in [dict(valid=False), dict(valid=1), dict(certified_upper=99),
                    dict(incumbent_score=99), dict(certified_closed=False), dict(error='bad')]:
            with self.subTest(change=bad), patch.dict(proof, bad):
                self.assertFalse(self.report()['gate']['A']['passed'])
        # Legacy receipt missing proof_sha256 must also fail closed.
        slot0 = self.slot[0, 'C11']
        saved = self.receipts[slot0].pop('proof_sha256')
        try:
            self.proofs[slot0] = dict(self.proofs[slot0],
                                      receipt_sha256=harness.digest(harness.encode(self.receipts[slot0])),
                                      proof_sha256='f'*64)
            self.assertFalse(self.report()['gate']['A']['passed'])
        finally:
            self.receipts[slot0]['proof_sha256'] = saved
            self.proofs[slot0] = _report_for(self.receipts[slot0], self.keys[0])
        self.set_upper(1, 'C11', 101)
        gate = self.report()['gate']
        self.assertFalse(gate['A']['passed'])
        self.assertEqual(gate['A']['lost_prior_closures'], ['25_80_2'])

    def test_proof_binding_rejects_stale_or_cross_slot_reports_with_equal_scores(self):
        name, key = self.slot[0, 'C11'], self.keys[0]
        proof = self.proofs[name]
        for bad in (dict(manifest='a'*64), dict(slot=self.slot[2, 'C11']), dict(arm='C7'),
                    dict(case_key=self.keys[2]), dict(npz_sha256='d'*64),
                    dict(receipt_sha256='e'*64), dict(inventory_sha256='f'*64),
                    dict(proof_sha256='x'*64), dict(proof_sha256='a'*64),
                    self.proofs[self.slot[2, 'C11']]):
            with self.subTest(change=bad), patch.dict(proof, bad):
                report = self.report()
                self.assertEqual(report['rejected'][key], ['C11'])
                self.assertIsNone(report['cases'][key]['certified_upper']['C11'])
                self.assertFalse(any(report['gate'][g]['passed'] for g in 'ABC'))
        # The same result on a later run has a different authenticated receipt.
        self.receipts[name]['timing']['wall'] += 0.01
        self.assertEqual(self.report()['gate']['A']['unverified'], [key])

    def test_missing_proof_excludes_each_arm_from_certified_comparisons(self):
        key = self.keys[0]
        for arm in harness.PROOF_ARMS:
            with self.subTest(arm=arm), patch.dict(self.proofs):
                del self.proofs[self.slot[0, arm]]
                report = self.report()
                row, gate = report['cases'][key], report['gate']
                self.assertEqual(report['rejected'][key], [arm])
                self.assertIsNone(row['certified_upper'][arm])
                self.assertNotIn(arm, row['certified_closed'])
                self.assertNotIn(arm, row['numerical_closed'])
                self.assertEqual(gate['decision'], 'INCOMPLETE')
                if arm == 'C11':
                    self.assertEqual(gate['A']['unverified'], [key])
                    self.assertEqual((gate['B']['closed'], gate['B']['exclusive']), (5, 1))
                    self.assertEqual(gate['C']['vs_c10']['missing'], [key])
                    self.assertFalse(any(gate[g]['passed'] for g in 'ABC'))
                else:
                    self.assertEqual(gate['C']['contrasts'][arm]['missing'], [key])
                    if arm == 'C7':
                        self.assertIsNone(row['U_strong'])
                        self.assertNotIn(key, gate['B']['exclusive_cases'])

    def test_gate_a_requires_successful_c9_and_flower(self):
        out = self.receipts[self.slot[0, 'C9']]['result']['outcome']
        for status, telemetry in [('incomplete', {'native_error': 'invalid dual'}),
                                  ('incomplete', {'flower': {}}), ('timelimit', {})]:
            with self.subTest(status=status, telemetry=telemetry):
                out.update(status=status, telemetry=telemetry)
                gate = self.report()['gate']
                self.assertFalse(gate['A']['passed'])
                self.assertEqual(gate['A']['incomplete_controls'], [self.keys[0]])
                self.assertEqual(gate['decision'], 'INCOMPLETE')

    def test_rejected_proof_excluded_from_comparisons(self):
        self.proofs[self.slot[0, 'C7']] = dict(valid=False, error='bad proof')
        report = self.report()
        self.assertFalse(report['gate']['A']['passed'])
        row = report['cases'][self.keys[0]]
        self.assertIsNone(row['U_strong'])
        self.assertIsNone(row['GCR']['C11'])
        self.assertEqual(row['arms']['C7']['certified_upper'], 200)
        self.assertEqual(report['gate']['C']['contrasts']['C7']['missing'], [self.keys[0]])

    def test_frozen_roster_and_additional_closure_evidence(self):
        report = harness.reconcile_stage2(self.manifest, self.receipts, self.prior,
                                          self.proofs, v1_closures={self.keys[7]})
        self.assertEqual(report['gate']['A']['lost_prior_closures'], [self.keys[7]])
        # Replace just one of the four previously open cases in the whole run.
        manifest, receipts, prior, proofs = json.loads(json.dumps(
            [self.manifest, self.receipts, self.prior, self.proofs]).replace('100_80_2', '100_80_3'))
        for name, (key, arm) in harness._slots(manifest).items():
            row = receipts[name]
            row['manifest'] = harness.manifest_digest(manifest)
            if arm in harness.PROOF_ARMS:
                proofs[name] = _report_for(row, key)
        gate = harness.reconcile_stage2(manifest, receipts, prior, proofs)['gate']
        self.assertFalse(gate['A']['roster_ok'])
        self.assertEqual(gate['decision'], 'INCOMPLETE')

    def test_gate_b_veto_does_not_change_gcr_or_arithmetic_bound(self):
        control = self.set_upper(0, 'C9', None)
        control.update(numerical_upper=100.5, numerical_closed=True)
        report = self.report()
        self.assertEqual(report['gate']['decision'], 'KILL')
        self.assertEqual(report['gate']['B']['exclusive'], 1)
        self.assertEqual(report['gate']['B']['numerical_veto'], [self.keys[0]])
        row = report['cases'][self.keys[0]]
        self.assertEqual((row['U_strong'], row['GCR']['C11']), (200, [1, 1]))
        self.assertTrue(row['numerical_control_closed'])
        with self.assertRaisesRegex(ValueError, 'SCIP'):
            self.set_upper(0, 'C9', 200)
            self.report()

    def test_gate_b_gcr_threshold_and_v1_regression(self):
        self.set_upper(6, 'C11', 151)
        self.assertFalse(self.report()['gate']['B']['passed'])
        self.set_upper(6, 'C11', 150)
        self.set_upper(7, 'C10', 100)
        gate = self.report()['gate']
        self.assertTrue(gate['A']['passed'])
        self.assertFalse(gate['B']['passed'])
        self.assertEqual(gate['B']['lost_v1_closures'], [self.keys[7]])

    def test_gate_c_exact_median_minimum_sample_and_saturation(self):
        for i in (0, 2):
            self.set_upper(i, 'C10', 100)
        self.set_upper(7, 'C11', 190)
        gate = self.report()['gate']
        self.assertEqual(gate['C']['vs_c10']['median_gap_reduction'], [3, 10])
        self.assertEqual(gate['decision'], 'GO')
        self.set_upper(7, 'C11', 191)
        self.assertFalse(self.report()['gate']['C']['passed'])
        for i in (7, 6):
            for arm in ('C10', 'C11'):
                self.set_upper(i, arm, 100)
            c = self.report()['gate']['C']
            self.assertEqual(c['passed'], i == 6)
            self.assertEqual(c['saturated'], i == 6)

    def test_gate_c_one_additional_closure_is_sufficient(self):
        self.set_upper(0, 'C10', 100)
        self.set_upper(6, 'C10', 150)
        self.set_upper(7, 'C10', 160)
        c = self.report()['gate']['C']
        self.assertTrue(c['passed'])
        self.assertEqual(c['vs_c10']['exclusive_cases'], [self.keys[2]])
        self.assertEqual(c['vs_c10']['median_gap_reduction'], [0, 1])

    def test_missing_certificate_failed_control_and_overrun(self):
        self.set_upper(0, 'C8', None)
        report = self.report()
        self.assertFalse(report['gate']['A']['passed'])
        self.assertIsNone(report['cases'][self.keys[0]]['U_strong'])
        self.set_upper(0, 'C8', 200)
        name = self.slot[0, 'C9']
        row = self.receipts[name]
        row['timing'].update(user=120., wall=360.01)
        row['result'].update(outcome=None, failure='overrun')
        report = self.report()
        for field in ('failed', 'overrun', 'wall_overrun'):
            self.assertEqual(report[field], [name])
        self.assertFalse(report['gate']['A']['passed'])
        del self.receipts[name]
        self.assertEqual(self.report()['missing'], [name])
        self.assertFalse(self.report()['gate']['A']['passed'])

    def test_warm_identity_and_timing_rejection(self):
        row = self.receipts[self.slot[0, 'C13']]
        for target, change in [(row, dict(array='e'*64)), (row, dict(manifest='0'*64)),
                               (row['result'], dict(warm_sha='c'*64)),
                               (row['result'], dict(warm_score=94)),
                               (row['result'], dict(last_cpu=118.5)),
                               (row['timing'], dict(user=120.)), (row['timing'], dict(wall=361.))]:
            with self.subTest(change=change), patch.dict(target, change), self.assertRaises(ValueError):
                self.report()


class WorkerTests(unittest.TestCase):
    key = '100_4_1'

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / self.key / 'canonical.npz'
        self.source.parent.mkdir()
        d = np.zeros((4, 4, 4), dtype='<i8')
        for triple in combinations(range(4), 3):
            d[triple] = 2
        np.savez(self.source, C=np.array([10, 1, 1, 1]), P=np.triu(np.ones((4, 4), int), 1),
                 D=d, W=np.array([10, 11, 12, 14]), B=np.array(33))
        self.sha = harness.digest(self.source.read_bytes())
        self.path, self.prior = self.root / 'manifest.json', self.root / 'prior.json'
        harness.put(self.path, dict(cases={self.key: self.sha}))
        harness.put(self.prior, {self.key: 16})

    def test_real_isolated_slots_and_offline_inventory(self):
        with redirect_stdout(StringIO()) as output:
            receipts = harness.driver_main(self.path, self.root, 7, 10, 2)
        self.assertEqual(output.getvalue().splitlines()[-1], 'DONE stage2 receipts')
        for name, row in receipts.items():
            folder = self.root / 'attempts' / name
            inventory = harness.read((folder / 'inventory.json').read_bytes())
            self.assertIn('worker.log', inventory)
            self.assertEqual(inventory, harness._inventory(folder))
            self.assertIsNone(row['result']['failure'], (folder / 'worker.log').read_text())
            self.assertEqual(row['result']['outcome']['best_score'], 17)
            self.assertIn(f'RECEIPT {name} {harness.digest(harness.encode(row))}', output.getvalue())
            if name.endswith('_C9'):
                self.assertIn('scip_stats.txt', inventory)
        report = harness._collect(self.path, self.prior)
        self.assertEqual((report['failed'], len(report['missing'])), ([], 10))
        self.assertEqual(report['gate']['decision'], 'INCOMPLETE')
        with self.assertRaisesRegex(ValueError, 'reserved'):
            harness.driver_main(self.path, self.root, 7, 8, 1)
        (folder / 'worker.log').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'inventory'):
            harness._collect(self.path, self.prior)

    def test_incorrect_npz_identity_fails_before_warm(self):
        self.source.write_bytes(b'changed')
        with redirect_stdout(StringIO()):
            row, = harness.driver_main(self.path, self.root, 4, 5, 1).values()
        self.assertIn('canonical hash', row['result']['failure'])
        self.assertIsNone(row['result']['warm_sha'])
        self.assertIsNone(row['result']['outcome'])
        self.assertEqual(harness._collect(self.path, self.prior)['failed'], [row['slot']])

    def test_live_proof_replay_rejects_changed_digest_at_join(self):
        with redirect_stdout(StringIO()):
            row, = harness.driver_main(self.path, self.root, 10, 11, 1).values()
        name = row['slot']
        reports = harness.verify_proofs(self.path, self.root, 'C11')
        self.assertTrue(reports[name]['valid'], reports[name]['error'])
        self.assertEqual(reports[name]['proof_sha256'], row['proof_sha256'])
        for valid in (True, False):
            if not valid:
                reports[name]['proof_sha256'] = '0'*64
            path = self.root / f'reports-{valid}.json'
            harness.put(path, reports)
            joined = harness._collect(self.path, self.prior, path)
            self.assertEqual(joined['verified'][self.key], ['C11'] if valid else [])
            self.assertEqual(joined['cases'][self.key]['certified_upper']['C11'],
                             17 if valid else None)

    def test_proof_worker_and_bound_replay(self):
        import gzip

        def solve(*data, deadline, finish_reserve, warm_bits, warm_score, proof_path,
                  case_key, npz_sha256):
            self.assertEqual((deadline, finish_reserve), (118.5, 2.5))
            self.assertEqual((case_key, npz_sha256), (self.key, self.sha))
            self.assertEqual((warm_bits, warm_score), ((1, 1, 1, 0), 17))
            self.assertFalse(any(a.flags.writeable for a in data[:4]))
            proof_path.write_bytes(gzip.compress(harness.encode(dict(case=case_key))))
            return _outcome('C11', 17, 17, list(warm_bits))

        def run(argv, folder, log):
            log.touch()
            harness.worker_main(*argv[-5:])
            return dict(rc=0, wall_timeout=False, wall=1., user=0.8, system=0.1, maxrss_kb=100)

        with patch.object(harness, 'import_module', return_value=SimpleNamespace(solve_c11=solve)) as load, \
             patch.object(guard120, 'run_one', run), patch.object(guard120, 'child_limits', return_value=118.5), \
             patch.object(harness, 'process_time', return_value=0.5), redirect_stdout(StringIO()):
            row, = harness.driver_main(self.path, self.root, 10, 11, 1).values()
            load.assert_called_once_with('ckp_stage2.h1_v2')
        name = row['slot']
        out = row['result']['outcome']
        proof_file = self.root / 'attempts' / name / 'proof.json.gz'
        answer = dict(_proof_result(out), arm='C11', case_key=self.key, npz_sha256=self.sha, n=4)

        def verify(npz, sha, proof, *, expected_proof_sha256):
            self.assertEqual((npz, sha, proof), (self.source, self.sha, proof_file))
            self.assertEqual(expected_proof_sha256, harness.digest(proof.read_bytes()))
            self.assertEqual(harness.read(gzip.decompress(proof.read_bytes())), dict(case=self.key))
            return answer

        with patch.object(harness, 'import_module', return_value=SimpleNamespace(verify_proof=verify)) as load:
            absent = harness.verify_proofs(self.path, self.root, 'C7')
            slot = f'06_{self.key}_C7'
            self.assertEqual(list(absent), [slot])
            missing = absent[slot]
            self.assertFalse(missing['valid'])
            self.assertEqual(missing['error'], 'missing attempt directory')
            self.assertEqual((missing['manifest'], missing['slot'], missing['arm'],
                              missing['case_key'], missing['npz_sha256']),
                             (row['manifest'], slot, 'C7', self.key, self.sha))
            load.assert_not_called()
            report = harness.verify_proofs(self.path, self.root)
            load.assert_called_once_with('ckp_stage2.verifier')
            self.assertEqual(len(report), len(harness.PROOF_ARMS))
            self.assertEqual(report[slot], missing)
            self.assertEqual(report[name], _report_for(row, self.key))
            self.assertEqual(report[name]['proof_sha256'], harness.digest(proof_file.read_bytes()))
            evidence = self.root / 'proofs.json'
            harness.put(evidence, report)
            joined = harness._collect(self.path, self.prior, evidence)
            self.assertEqual(joined['verified'][self.key], ['C11'])
            for change in (dict(arm='C7'), dict(case_key='100_4_2'), dict(case_key=''),
                           dict(certified_upper=16), dict(incumbent_score=16)):
                with patch.dict(answer, change):
                    self.assertFalse(harness.verify_proofs(self.path, self.root)[name]['valid'])
            proof_file.write_bytes(b'changed')
            self.assertIn('inventory', harness.verify_proofs(self.path, self.root)[name]['error'])

    def test_no_commit_on_empty_proof_or_inconsistent_score(self):
        for index, score in enumerate([17, 18]):
            folder = self.root / str(index)
            folder.mkdir()

            def solve(*data, deadline, finish_reserve, warm_bits, warm_score, proof_path):
                proof_path.touch()
                return _outcome('C7', score, score, list(warm_bits))

            with patch.object(guard120, 'child_limits', return_value=118.5), \
                 patch.object(harness, 'load_arm', return_value=solve), \
                 self.assertRaisesRegex(ValueError, 'empty proof' if index == 0 else 'score mismatch'):
                harness.worker_main(self.key, 'C7', self.sha, self.root, folder)
            self.assertFalse((folder / 'result.json').exists())


if __name__ == '__main__':
    unittest.main()
