"""Synthetic inputs only. Exercise the actual isolated launcher and receipt join."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import harness
else:
    import harness


KEY = '100_4_1'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def outcome(arm, upper=17, score=17):
    return dict(arm=arm, best_bits=[1, 1, 1, 0], best_score=score, certified_upper=upper,
                certified_closed=upper == score, numerical_upper=None, numerical_closed=False,
                status='certified' if upper == score else 'timelimit', telemetry={})


class Harness(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        array = self.root / KEY / 'canonical.npz'
        array.parent.mkdir()
        d = np.zeros((4, 4, 4), dtype='<i8')
        for ijk in combinations(range(4), 3):
            d[ijk] = 2
        # Only triple 012 fits, worth 12 + 3 + 2. Every pair is worth <= 12.
        np.savez(array, C=np.array([10, 1, 1, 1], dtype='<i8'),
                 P=np.triu(np.ones((4, 4), dtype='<i8'), 1), D=d,
                 W=np.array([10, 11, 12, 14], dtype='<i8'), B=np.array(33, dtype='<i8'))
        self.sha = digest(array)
        self.manifest = dict(cases={KEY: self.sha})
        self.path = self.root / 'manifest.json'

    def drive(self, count, workers=1):
        self.path.write_text(json.dumps(self.manifest))
        with redirect_stdout(StringIO()):
            return harness.driver_main(self.path, self.root, 0, count, workers)

    def check_inventory(self, name, receipt):
        folder = self.root / 'attempts' / name
        self.assertEqual(harness.read((folder / 'receipt.json').read_bytes()), receipt)
        self.assertEqual(receipt['inventory'], digest(folder / 'inventory.json'))
        files = harness.read((folder / 'inventory.json').read_bytes())
        self.assertIn('worker.log', files)
        self.assertEqual(files, {p.name: digest(p) for p in folder.iterdir()
                                 if p.name not in ('receipt.json', 'inventory.json')})
        return files

    def receipt_line(self, name, tag):
        folder = self.root / 'attempts' / name
        receipt = digest(folder / 'receipt.json')
        inventory = digest(folder / 'inventory.json')
        return f'RECEIPT {name} {receipt} {inventory} {tag}'

    def test_lazy_candidate_dispatch(self):
        with patch.object(harness, 'import_module') as loader:
            for arm, module in [('H1', 'h1_swap_cert'), ('H2', 'h2_dual_proj')]:
                loader.reset_mock()
                self.assertIs(harness.load_arm(arm), loader.return_value.solve_arm)
                loader.assert_called_once_with((harness.__package__ or 'ckp_phase1') + '.' + module)
            with self.assertRaises(ValueError):
                harness.load_arm('B5')

    def test_isolated_controls_and_no_retries(self):
        self.assertEqual(harness.ARMS, ('B1', 'B2', 'B3', 'B4', 'H1', 'H2'))
        with patch.object(harness.guard, 'run_one', wraps=harness.guard.run_one) as run:
            receipts = self.drive(4, workers=2)
            with self.assertRaises((FileExistsError, ValueError)):
                self.drive(4)
            self.assertEqual(run.call_count, 4)
            for call in run.call_args_list:
                self.assertEqual(list(call.args[0][1:4]), ['-I', '-B', '-u'])
        for i, arm in enumerate(harness.ARMS[:4]):
            name = f'{i:02d}_{KEY}_{arm}'
            receipt = receipts[name]
            files = self.check_inventory(name, receipt)
            self.assertTrue({'warm.json', 'result.json'} <= files.keys())
            t, result = receipt['timing'], receipt['result']
            self.assertEqual(t['rc'], 0, result)
            self.assertFalse(t['wall_timeout'])
            self.assertTrue(0 < t['user'] + t['system'] <= 30)
            self.assertEqual(result['warm_score'], 17)
            out = result['outcome']
            self.assertEqual((out['arm'], out['best_score'], out['best_bits']),
                             (arm, 17, [1, 1, 1, 0]))
            self.assertGreaterEqual(out['certified_upper'], 17)
        self.assertEqual(len({r['result']['warm_sha'] for r in receipts.values()}), 1)
        prior = self.root / 'prior.json'
        prior.write_text(json.dumps({KEY: 16}))
        report = harness._collect(self.path, prior)
        self.assertEqual(report['cases'][KEY]['U_B'], 17)
        self.assertEqual(report['gate']['decision'], 'INCOMPLETE')
        # Reject a changed file even when the original receipt is present.
        (self.root / 'attempts' / next(iter(receipts)) / 'worker.log').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'inventory'):
            harness._collect(self.path, prior)

    def test_failed_authentication_keeps_failure_inventory(self):
        self.manifest['cases'][KEY] = '0' * 64
        (name, receipt), = self.drive(1).items()
        self.assertNotEqual(receipt['timing']['rc'], 0)
        self.assertIsNone(receipt['result']['outcome'])
        files = self.check_inventory(name, receipt)
        self.assertIn('failure.json', files)
        self.assertNotIn('result.json', files)
        self.assertNotIn('warm.json', files)

    def test_cli_keeps_exception_details_off_stdout(self):
        self.path.write_text(json.dumps(self.manifest))
        # A missing canonical file fails the worker, but collection succeeds.
        argv = ['harness.py', 'run', str(self.path), str(self.root / KEY), '0', '1', '1']
        with patch.object(sys, 'argv', argv), redirect_stdout(StringIO()) as output:
            harness._main()
        name = f'00_{KEY}_B1'
        receipt = harness.read((self.root / 'attempts' / name / 'receipt.json').read_bytes())
        self.assertIn('FileNotFoundError', receipt['result']['failure'])
        self.check_inventory(name, receipt)
        self.assertEqual(output.getvalue().splitlines(),
                         [self.receipt_line(name, 'FAILED'), 'DONE phase1 receipts'])

    def test_controller_error_drains_and_flushes_siblings(self):
        self.path.write_text(json.dumps(self.manifest))
        inventory = harness._inventory
        flushed = Event()

        class Output(StringIO):
            def flush(self):
                super().flush()
                if self.getvalue().startswith(f'RECEIPT 02_{KEY}_B3 '):
                    flushed.set()

        def controlled(folder):
            if folder.name.endswith('_B2'):
                raise OSError('inventory unavailable')
            if folder.name.endswith('_B1'):
                # B1 cannot finish until the later slot's receipt is visible.
                self.assertTrue(flushed.wait(5))
            return inventory(folder)

        with patch.object(harness, '_inventory', side_effect=controlled), \
             redirect_stdout(Output()) as output, self.assertRaisesRegex(OSError, 'inventory unavailable'):
            harness.driver_main(self.path, self.root, 0, 3, 2)
        self.assertEqual(output.getvalue().splitlines(),
                         [self.receipt_line(f'02_{KEY}_B3', 'OK'),
                          self.receipt_line(f'00_{KEY}_B1', 'OK')])

    def test_missing_wait4_accounting_fails_collection(self):
        self.path.write_text(json.dumps(self.manifest))
        with patch.object(harness.guard, 'run_one', side_effect=OSError('wait4 failed')), \
             redirect_stdout(StringIO()) as output, self.assertRaisesRegex(OSError, 'wait4 failed'):
            harness.driver_main(self.path, self.root, 0, 1, 1)
        self.assertEqual(output.getvalue(), '')
        path = self.root / 'attempts' / f'00_{KEY}_B1' / 'receipt.json'
        self.assertIn('wait4 failed', harness.read(path.read_bytes())['result']['failure'])

    def test_matching_hash_does_not_excuse_wrong_support(self):
        key = '50_4_1'
        (self.root / KEY).rename(self.root / key)
        with patch.object(harness.guard, 'child_limits', return_value=29.5), \
             self.assertRaisesRegex(ValueError, 'support'):
            harness.worker_main(key, 'B1', self.sha, self.root, self.root)
        self.assertFalse((self.root / 'warm.json').exists())

    def test_live_guard_wall_timeout(self):
        with patch.object(harness.guard, '_WALL', 0.001):
            (name, receipt), = self.drive(1).items()
        self.assertTrue(receipt['timing']['wall_timeout'])
        self.assertIsNone(receipt['result']['outcome'])
        self.check_inventory(name, receipt)

    def test_live_guard_profile_timeout(self):
        # Exercise the real profiling signal with a shortened limit in a
        # synthetic child. Keep the ordinary start, input and warm journal.
        run = harness.guard.run_one
        program = """
import os, sys
sys.path.insert(0, sys.argv[1])
from ckp_phase1 import harness
os.chdir(os.environ['SLOT_DIRECTORY'])
harness.guard._PROFILE = 1.0
def busy(*args, **kwargs):
    while True:
        pass
harness.load_arm = lambda arm: busy
harness.worker_main(*sys.argv[2:])
"""

        def busy_worker(argv, cwd, log):
            return run([*argv[:4], '-c', program, str(harness.ROOT), *argv[6:]], cwd, log)

        with patch.object(harness.guard, 'run_one', side_effect=busy_worker):
            (name, receipt), = self.drive(1).items()
        self.assertEqual(receipt['timing']['rc'], -signal.SIGPROF)
        self.assertIsNone(receipt['result']['outcome'])
        self.assertEqual(receipt['result']['warm_score'], 17)
        self.assertNotIn('result.json', self.check_inventory(name, receipt))
        self.assertEqual(harness.reconcile_phase1(self.manifest, {name: receipt},
                                                 {KEY: 16})['failed'], [name])

    def test_late_clean_exits_preserve_files_but_lose_scores(self):
        # Keep real children, logs and committed solutions. Change only the
        # parent observations after wait4 to exercise each independent veto.
        run = harness.guard.run_one
        changes = iter([dict(wall=180.01), dict(wall_timeout=True), dict(user=30.01)])

        def late(*args):
            return dict(run(*args), **next(changes))

        with patch.object(harness.guard, 'run_one', side_effect=late):
            receipts = self.drive(3)
        for name, receipt in receipts.items():
            self.assertEqual(receipt['timing']['rc'], 0)
            self.assertIn('result.json', self.check_inventory(name, receipt))
            self.assertIsNone(receipt['result']['outcome'])
        report = harness.reconcile_phase1(self.manifest, receipts, {KEY: 16})
        self.assertEqual(report['overrun'], [f'02_{KEY}_B3'])
        self.assertEqual(report['wall_overrun'], [f'00_{KEY}_B1', f'01_{KEY}_B2'])
        self.assertFalse(report['cases'][KEY]['complete'])
        self.assertIsNone(report['cases'][KEY]['U_B'])

    def test_late_warm_retains_identity_and_both_overruns(self):
        def overrun(argv, cwd, log):
            stamp = dict(case_key=KEY, arm='B1', array=self.sha)
            harness.put(cwd / 'start.json', dict(stamp, cpu=0.1))
            harness.put(cwd / 'warm.json', dict(stamp, cpu=29.500, bits=[1, 1, 1, 0], score=17))
            return dict(rc=-27, user=30.2, system=0., wall=180.1, wall_timeout=False, maxrss_kb=1)

        self.manifest['cases'].update({f'100_4_{i}': str(i)*64 for i in range(2, 9)})
        with patch.object(harness.guard, 'run_one', side_effect=overrun):
            receipts = self.drive(1)
        (name, row), = receipts.items()
        self.assertEqual(row['result']['warm_sha'], harness.digest(harness.encode([[1, 1, 1, 0], 17])))
        self.assertIsNone(row['result']['outcome'])
        self.assertIsNotNone(row['result']['failure'])
        prior = self.root / 'prior.json'
        prior.write_text(json.dumps(dict.fromkeys(self.manifest['cases'], 16)))
        report = harness._collect(self.path, prior)
        self.assertEqual(report['cpu'], 30.2)
        self.assertEqual(report['reserved'], 1440)
        self.assertEqual(len(report['missing']), 47)
        for field in ('failed', 'overrun', 'wall_overrun'):
            self.assertEqual(report[field], [name])

    def test_result_deadline_and_warm_integrity(self):
        stamp = dict(case_key=KEY, arm='B1', array=self.sha)
        timing = dict(rc=0, user=30., system=0., wall=180., wall_timeout=False, maxrss_kb=1)
        for i, (warm, end) in enumerate([(29.49, 29.499), (29.5, 29.5), (None, 0.5), (-1., 0.5)]):
            folder = self.root / str(i)
            folder.mkdir()
            harness.put(folder / 'start.json', dict(stamp, cpu=0.1))
            if warm is not None:
                harness.put(folder / 'warm.json', dict(stamp, cpu=warm, bits=[1, 1, 1, 0], score=17))
            harness.put(folder / 'result.json', dict(stamp, cpu=end, outcome=outcome('B1')))
            result = harness._observation(folder, KEY, 'B1', self.sha, timing)
            self.assertEqual(result['outcome'] is not None, i == 0)
            self.assertEqual(result['warm_sha'] == 'malformed', i >= 2)

    def worker(self, folder, **changes):
        with patch.object(harness.guard, 'child_limits', return_value=29.5), \
             patch.object(harness, 'load_arm') as load:
            load.return_value.return_value = dict(outcome('B4'), **changes)
            harness.worker_main(KEY, 'B4', self.sha, self.root, folder)
            load.assert_called_once_with('B4')
            self.assertEqual(load.return_value.call_args.kwargs,
                             dict(deadline=29.5, finish_reserve=1.5,
                                  warm_bits=(1, 1, 1, 0), warm_score=17))

    def test_warm_and_numerical_tolerance_boundary(self):
        with patch.object(harness, 'process_time', return_value=1.0):
            self.worker(self.root, numerical_upper=16.75, numerical_closed=True)
        out = json.loads((self.root / 'result.json').read_bytes())['outcome']
        self.assertEqual((out['numerical_upper'], out['certified_upper']), (16.75, 17))

    def test_optimal_and_numerical_closure_require_consistent_dual(self):
        for arm, status in [('B1', 'optimal'), ('H1', 'certified')]:
            out = dict(outcome(arm), status=status, numerical_closed=True)
            for dual in (None, float('nan'), float('inf'), 16.749, 18., 100.):
                with self.subTest(arm=arm, dual=dual), self.assertRaises(ValueError):
                    harness._validate(dict(out, numerical_upper=dual), arm, 4, 17)
            for dual in (16.75, 17.9999999):
                harness._validate(dict(out, numerical_upper=dual), arm, 4, 17)

    def test_exact_closure_at_binary64_integer_boundary(self):
        score = 2**53
        out = dict(outcome('B1', score, score), numerical_upper=float(score), numerical_closed=True)
        harness._validate(out, 'B1', 4, score)
        with self.assertRaisesRegex(ValueError, 'optimal dual'):
            harness._validate(dict(out, numerical_upper=float(score + 2)), 'B1', 4, score)

    def test_reject_invalid_outcomes_before_commit(self):
        invalid = [dict(arm='B1'), dict(best_bits=[1, 1, 1, 1]),
                   dict(best_bits=[1, 0, 0, 0]),
                   dict(best_bits=[1, 0, 0, 0], best_score=10, certified_closed=False),
                   dict(certified_upper=16, certified_closed=False), dict(certified_upper=17.0),
                   dict(numerical_upper=16.749, numerical_closed=True),
                   dict(numerical_upper=float('inf')), dict(numerical_upper=float('nan')),
                   dict(telemetry={'bad': float('nan')}), dict(certified_closed=False),
                   dict(numerical_closed=True)]
        for index, changes in enumerate(invalid):
            folder = self.root / str(index)
            folder.mkdir()
            with self.subTest(changes=changes), patch.object(harness, 'process_time', return_value=1.0), \
                 self.assertRaises(ValueError):
                self.worker(folder, **changes)
            self.assertFalse((folder / 'result.json').exists())

    def test_post_commit_deadline_includes_rename(self):
        target = self.root / 'result.json'
        with patch.object(harness, 'process_time', side_effect=lambda: 29.5 if target.exists() else 29.499), \
             self.assertRaisesRegex(ValueError, 'result commit overrun'):
            self.worker(self.root)
        record = json.loads(target.read_bytes())
        self.assertEqual(record['cpu'], 29.499)
        self.assertEqual(record['outcome']['best_score'], 17)
        self.assertFalse((self.root / 'result.partial').exists())


class Reconciliation(unittest.TestCase):
    """Synthetic complete roster. The last case is closed by B3 already."""

    def setUp(self):
        cases = {f'100_4_{i}': str(i) * 64 for i in range(1, 9)}
        self.manifest = dict(cases=cases, ablation={'H1': True})
        manifest_sha = harness.manifest_digest(self.manifest)
        self.prior = dict.fromkeys(cases, 1990)
        self.receipts = {}
        self.results = {}
        for i, (key, array) in enumerate(cases.items()):
            controls = [2300, 2400, 2000 if i == 7 else 2200, 2500]
            h1 = [2000, 2000, 2100, 2100, 2100, 2100, 2201, 2000][i]
            for arm, upper in zip(harness.ARMS, controls + [h1, 2300]):
                name = f'{len(self.receipts):02d}_{key}_{arm}'
                result = dict(outcome=outcome(arm, upper, 2000), failure=None,
                              warm_sha='a' * 64, warm_score=1900, last_cpu=0.9)
                self.results[i, arm] = result
                self.receipts[name] = dict(
                    slot=name, array=array, manifest=manifest_sha, inventory='d' * 64, result=result,
                    timing=dict(rc=0, wall_timeout=False, wall=1.5, user=1.0,
                                system=0.1, maxrss_kb=12))

    def report(self):
        return harness.reconcile_phase1(self.manifest, self.receipts, self.prior)

    def test_exact_gcr_and_gate(self):
        report = self.report()
        rows = list(report['cases'].values())
        self.assertEqual((rows[0]['L'], rows[0]['U_B']), (2000, 2200))
        self.assertEqual([r['GCR']['H1'] for r in rows],
                         [[1, 1]] * 2 + [[1, 2]] * 4 + [[-1, 200], None])
        self.assertEqual(rows[0]['GCR']['H2'], [-1, 2])
        gate = report['gate']
        self.assertEqual(gate['decision'], 'GO')
        self.assertEqual(gate['H1']['compliant'], 8)
        self.assertEqual(gate['H1']['tightened'], 6)
        self.assertEqual(gate['H1']['new_closed'], 2)
        self.assertEqual(gate['H2']['regressions'], 1)
        self.assertEqual(gate['H2']['decision'], 'KILL')
        before = harness.manifest_digest(self.manifest)
        self.manifest.pop('ablation')
        self.assertEqual(harness.manifest_digest(self.manifest), before)
        self.assertEqual(self.report()['gate']['decision'], 'PENDING_ABLATION')
        self.manifest['cases'][KEY] = 'f' * 64
        self.assertNotEqual(harness.manifest_digest(self.manifest), before)

    def test_seven_control_closures_stop_early(self):
        for index in range(5):
            self.results[index, 'B4']['outcome'] = outcome('B4', 2000, 2000)
        self.assertFalse(self.report()['gate']['early_stop'])
        self.results[5, 'B4']['outcome'] = outcome('B4', 2000, 2000)
        gate = self.report()['gate']
        self.assertTrue(gate['early_stop'])
        self.assertEqual(gate['controls_closed'], 7)
        self.assertEqual(gate['decision'], 'KILL')

    def test_near_closure_boundary_and_regression(self):
        for i in (0, 1):
            self.results[i, 'H1']['outcome'] = outcome('H1', 2010, 2000)
        gate = self.report()['gate']
        self.assertEqual(gate['H1']['near_closed'], 2)
        self.assertEqual(gate['decision'], 'GO')
        self.results[0, 'H1']['outcome']['certified_upper'] += 1
        self.assertEqual(self.report()['gate']['decision'], 'KILL')
        self.results[0, 'H1']['outcome']['certified_upper'] -= 1
        self.results[7, 'H1']['outcome'] = outcome('H1', 2001, 2000)
        self.assertEqual(self.report()['gate']['decision'], 'KILL')

    def test_numerical_veto_and_missing_candidates(self):
        control = self.results[0, 'B1']['outcome']
        control.update(numerical_closed=True, numerical_upper=2000.5)
        report = self.report()
        self.assertEqual(report['cases'][KEY]['U_B'], 2200)
        self.assertEqual(report['gate']['H1']['numerical_veto'], 1)
        self.assertEqual(report['gate']['decision'], 'KILL')
        control.update(numerical_closed=False, numerical_upper=None)
        self.receipts.pop('40_100_4_7_H1')
        gate = self.report()['gate']
        self.assertEqual(gate['H1']['certificates'], 7)
        self.assertEqual(gate['decision'], 'KILL')

    def test_contradictions_and_identity_rejected(self):
        row = self.receipts[f'00_{KEY}_B1']
        for target, change in [(self.prior, {KEY: 2001}), (row, dict(array='0' * 64)),
                               (row['result']['outcome'], dict(status='optimal', numerical_upper=2300.,
                                                               numerical_closed=True)),
                               (row['result'], dict(warm_sha='malformed')),
                               (row['result'], dict(warm_sha=None)),
                               (row['result'], dict(warm_sha='b' * 64)),
                               (row['result'], dict(last_cpu=29.5)),
                               (row['timing'], dict(wall=181.0)),
                               (row['timing'], dict(user=30.0)),
                               (row['timing'], dict(wall=float('nan')))]:
            with self.subTest(change=change), patch.dict(target, change), self.assertRaises(ValueError):
                self.report()


if __name__ == '__main__':
    unittest.main()
