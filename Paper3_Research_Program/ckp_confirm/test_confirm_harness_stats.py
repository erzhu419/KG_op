"""Confirmation protocol checks using synthetic cases and a real guarded run."""
from contextlib import redirect_stdout
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
from itertools import combinations, product
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Also run from the unmerged namespace directory.
from ckp_confirm import confirm_harness as harness, confirm_stats as stats


class ExactTests(unittest.TestCase):
    def test_mcnemar_protocol_table(self):
        for b, c, exact, passed in (
                (5, 0, [1, 16], False), (6, 0, [1, 32], True),
                (7, 1, [9, 128], False), (8, 1, [5, 128], True),
                (0, 0, [1, 1], False), (3, 3, [1, 1], False)):
            with self.subTest(b=b, c=c):
                test = stats.exact_mcnemar(b, c)
                self.assertEqual(test, dict(b=b, c=c, diff=b-c, p=exact[0]/exact[1],
                                            p_exact=exact))
                self.assertEqual(test['diff'] >= 6 and test['p'] <= 0.05, passed)
                self.assertEqual(stats.exact_mcnemar(c, b)['p_exact'], exact)

    def test_signed_rank_against_exhaustive_signs(self):
        # Independent ranks by pairwise comparison and tails by distance from center.
        values = [2, -2, 1, -4, 1, -2, 3, 5, -3, 2, 4, 2]
        for m in range(1, 13):
            with self.subTest(m=m):
                sample = values[:m]
                ranks = [1 + sum(abs(y) < abs(x) for y in sample)
                         + (sum(abs(y) == abs(x) for y in sample) - 1)/2
                         for x in sample]
                plus = sum(r for x, r in zip(sample, ranks) if x > 0)
                minus = sum(ranks) - plus
                extreme = sum(abs(sum(s*r for s, r in zip(signs, ranks))) >= abs(plus-minus)
                              for signs in product((-1, 1), repeat=m))
                p = Fraction(extreme, 2**m)
                result = stats.exact_wilcoxon_signed_rank([0., *sample, -0.])
                self.assertEqual((result['m'], result['w_plus'], result['w_minus']),
                                 (m, plus, minus))
                self.assertIs(result['favors_s'], plus > minus)
                self.assertEqual(result['p_exact'], [p.numerator, p.denominator])
                self.assertEqual(result['p'], float(p))
        self.assertEqual(stats.exact_wilcoxon_signed_rank([0., -0.]),
                         dict(m=0, w_plus=0., w_minus=0., median_diff=0.,
                              favors_s=False, p=1., p_exact=[1, 1]))
        full = stats.exact_wilcoxon_signed_rank([1.] * 32)
        self.assertEqual((full['median_diff'], full['p_exact']), (1., [1, 1 << 31]))

    def test_holm_exact_ties_running_max_and_original_order(self):
        p = [Fraction(v, 1000) for v in (40, 10, 11, 40)]
        adjusted = [Fraction(v, 100) for v in (8, 4, 4, 8)]
        self.assertEqual(stats.holm_adjust_exact(p), adjusted)
        self.assertEqual(stats.holm_adjust(list(map(float, p))), list(map(float, adjusted)))
        self.assertEqual(stats.holm_adjust([0.9, 0.6]), [1., 1.])
        self.assertEqual(stats.holm_adjust([]), [])


class GateTests(unittest.TestCase):
    def setUp(self):
        self.cases = {}
        self.verified = {}
        for i in range(32):
            key = f'25_80_{i+1}'
            arms = {}
            for arm in harness.ARMS:
                proof = arm in harness.PROOF_ARMS
                upper = None if arm == 'C9P' else 100 if proof else 120
                arms[arm] = dict(arm=arm, receipt_valid=True, status='certified' if proof
                                 else 'timelimit', best_score=100, certified_upper=upper,
                                 certified_closed=proof, numerical_closed=False, warm_score=90,
                                 warm_sha='a'*64, overrun=False, wall_overrun=False,
                                 internal_cpu=5., child_cpu=10., telemetry={})
                if proof:
                    arms[arm]['per_k_bounds'] = [0, 75, 100]
            arms['C5P']['telemetry'] = dict(k_max=2, k_upper=[0, 75, 120],
                                            cell_counts=[[1], [8], [2, 5]],
                                            k_max_enumerated=True)
            arms['S'].update(verified_rule_counts={'enumerate_k': 3}, exploratory_same_node={})
            self.cases[key] = dict(n=80, arms=arms, c9p_complete=True)
            self.verified[key] = list(harness.PROOF_ARMS)
        self.keys = list(self.cases)

    def evaluate(self):
        return stats.evaluate_confirm_gates(self.cases, self.verified)

    def set_bound(self, index, arm, upper):
        row = self.cases[self.keys[index]]['arms'][arm]
        closed = row['best_score'] == upper
        row.update(certified_upper=upper, certified_closed=closed,
                   status='certified' if closed else 'timelimit')
        if arm in harness.PROOF_ARMS:
            row['per_k_bounds'][-1] = upper
        elif arm == 'C5P':
            row['telemetry']['k_upper'][-1] = upper

    def test_integrity_failures_override_both_endpoints(self):
        key = self.keys[0]
        arms = self.cases[key]['arms']
        baseline = self.evaluate()
        self.assertEqual(baseline['decision'], 'PASS_EXTERNAL_ONLY')
        for field, value in dict(expected_cases=32, valid_receipts=256, proofs_verified=128,
                                 warm_agreement=32, overrun_count=0, wall_overrun_count=0,
                                 external_arith_complete=32, c9p_complete=32).items():
            self.assertEqual(baseline['Q'][field], value)
        for target, change, counter, count in (
                (arms['C7'], dict(receipt_valid=False), 'valid_receipts', 255),
                (self.verified, {key: ['S', 'C7', 'C11']}, 'proofs_verified', 127),
                (arms['C6'], dict(warm_sha='b'*64), 'warm_agreement', 31),
                (arms['C7'], dict(warm_score=91), 'warm_agreement', 31),
                (arms['C7'], dict(overrun=True), 'overrun_count', 1),
                (arms['C13'], dict(wall_overrun=True), 'wall_overrun_count', 1),
                (arms['C8P'], dict(certified_upper=None), 'external_arith_complete', 31),
                (self.cases[key], dict(c9p_complete=False), 'c9p_complete', 31)):
            with self.subTest(counter=counter), patch.dict(target, change):
                result = self.evaluate()
                self.assertEqual(result['Q'][counter], count)
                self.assertFalse(result['Q']['passed'])
                self.assertEqual(result['decision'], 'INCOMPLETE')
        with patch.dict(self.cases):
            del self.cases[key]
            self.assertEqual(self.evaluate()['decision'], 'INCOMPLETE')

    def test_unverified_proof_excluded_from_comparisons(self):
        key = self.keys[0]
        self.verified[key].remove('S')
        result = self.evaluate()
        self.assertEqual(result['decision'], 'INCOMPLETE')
        self.assertEqual(result['E']['s_closed'], 31)
        self.assertEqual(result['I']['tests'][0]['pairs'], 31)
        self.assertNotIn(key, result['relative_gaps']['S']['cases'])

    def test_external_union_and_numerical_veto(self):
        # Each of the three external arms closes a different subset of 26 ties.
        for i in range(6, 32):
            self.set_bound(i, harness.EXTERNAL_ARITH[i % 3], 100)
        self.cases[self.keys[3]]['arms']['C9P'].update(numerical_closed=True, numerical_upper=100.)
        result = self.evaluate()
        self.assertEqual(result['decision'], 'PASS_EXTERNAL_ONLY')
        gate = result['E']
        self.assertEqual(gate['mcnemar'], stats.exact_mcnemar(6, 0))
        self.assertEqual(gate['c9p_veto_cases'], [self.keys[3]])
        self.assertEqual(gate['net_exclusive_after_c9p'], 5)
        self.set_bound(5, 'C6', 100)
        self.assertEqual(self.evaluate()['decision'], 'FAIL_EXTERNAL')

    def test_common_lower_bound_cannot_create_self_closures(self):
        key = self.keys[0]
        for arm in ('C6', 'C7'):
            self.cases[key]['arms'][arm]['best_score'] = 90
            self.set_bound(0, arm, 100)
        result = self.evaluate()
        self.assertEqual(result['L_star'][key], 100)
        self.assertEqual(result['relative_gaps']['C6']['cases_exact'][key], [0, 1])
        self.assertEqual(result['E']['external_closed'], 0)
        self.assertEqual(result['I']['tests'][0]['b'], 1)

    def test_holm_family_and_capped_times(self):
        for i in range(8):
            self.set_bound(i, 'C7', 120)
            self.cases[self.keys[i]]['arms']['C7']['child_cpu'] = 1.
        result = self.evaluate()
        self.assertEqual(result['decision'], 'PASS_EXTERNAL_AND_INTERNAL')
        closure, other, speed, other_speed = result['I']['tests']
        self.assertEqual((closure['b'], closure['c']), (8, 0))
        for test in (closure, speed):
            self.assertTrue(test['favors_s'])
            self.assertEqual(test['p_holm_exact'], [1, 32])
            self.assertEqual(test['p_holm'], 1/32)
        self.assertEqual((other['p_holm'], other_speed['p_holm']), (1., 1.))
        self.assertEqual(speed['m'], 8)
        self.assertAlmostEqual(speed['median_diff'], math.log(120 / 10))
        self.set_bound(7, 'C7', 100)
        self.cases[self.keys[7]]['arms']['C7']['child_cpu'] = 10.
        self.assertEqual(self.evaluate()['decision'], 'PASS_EXTERNAL_ONLY')

    def test_primary_cpu_and_rival_closure_guard(self):
        for case in self.cases.values():
            case['arms']['S']['internal_cpu'] = 1.
        exploratory = self.evaluate()
        self.assertTrue(exploratory['I']['exploratory_internal_cpu'][0]['favors_s'])
        self.assertEqual(exploratory['decision'], 'PASS_EXTERNAL_ONLY')
        for case in self.cases.values():
            case['arms']['S']['child_cpu'] = 3.
        self.assertEqual(self.evaluate()['decision'], 'PASS_EXTERNAL_AND_INTERNAL')
        self.set_bound(0, 'S', 120)
        self.set_bound(0, 'C6', 100)
        result = self.evaluate()
        self.assertEqual(result['E']['mcnemar'], stats.exact_mcnemar(31, 1))
        self.assertFalse(result['E']['passed'])
        self.assertFalse(result['I']['passed'])
        self.assertEqual(result['decision'], 'FAIL_EXTERNAL')

    def test_layer_combination_and_unavailable_data(self):
        a, b, c, d = self.keys[:4]
        self.set_bound(0, 'S', 110)
        self.set_bound(0, 'C13', 160)
        self.cases[a]['arms']['C5P']['telemetry']['k_upper'] = [0, 120, 100]
        self.set_bound(1, 'C13', 110)
        self.cases[c]['arms']['C13']['per_k_bounds'] = None
        self.cases[d]['arms']['C5P']['telemetry']['k_upper'] = [0, 75]
        layer = stats.layer_combination({k: self.cases[k] for k in (a, b, c, d)})
        self.assertEqual(layer['layer_closed_count'], 1)
        self.assertEqual(layer['layer_closed_cases'], [a])
        self.assertEqual(layer['s_exclusive_vs_layer'], [b])
        self.assertEqual(layer['layer_exclusive_vs_s'], [a])
        self.assertEqual(layer['cases'][a]['U_layer_k'], [0, 75, 100])
        self.assertEqual(layer['cases'][a]['U_layer'], 100)
        self.assertEqual(layer['cases'][a]['L_layer'], 100)
        self.assertTrue(layer['cases'][a]['layer_closed'])
        for key in (c, d):
            self.assertIsNone(layer['cases'][key]['U_layer'])
        self.assertEqual(layer['combined_resource_note'],
                         '2-arm 240s combined resource; excluded from 120s single-arm speed rankings')

    def test_posthoc_diagnostics_are_outside_the_gates(self):
        key = self.keys[0]
        row = self.cases[key]['arms']['S']
        row['best_score'] = 90
        self.set_bound(0, 'S', 110)
        result = self.evaluate()
        self.assertEqual(result['L_star'][key], 100)
        gap = result['relative_gaps']['S']
        self.assertEqual((gap['mean'], gap['median'], gap['max']), (0.1/32, 0., 0.1))
        record = result['structural'][key]
        for field, value in dict(k_max=2, k_max_ratio=2/80, k_max_exact_count=7,
                                 k_max_solved_by_c5p=True, s_open_layers_count=1, s_max_open_k=2,
                                 verified_rule_counts_s={'enumerate_k': 3}).items():
            self.assertEqual(record[field], value)
        for summary in (dict(count=0, samples=[]), dict(count=99, comb_wins=-1), None):
            row['telemetry']['same_node_summary'] = row['exploratory_same_node'] = summary
            changed = self.evaluate()
            for gate in ('Q', 'E', 'I', 'decision'):
                self.assertEqual(changed[gate], result[gate])


PYTHON = [sys.executable, '-B'] + (['-O'] if sys.flags.optimize else [])


class HarnessTests(unittest.TestCase):
    def test_manifest_and_numeric_slot_order(self):
        keys = [f'{d}_{n}_{i}' for n in (80, 100) for d in (25, 50, 75, 100)
                for i in range(101, 105)]
        manifest = dict(cpu=120, tier='tier2_fresh', input_mode='tier2_rounded',
                        cases={k: sha256(k.encode()).hexdigest() for k in reversed(keys)})
        expected = [f'{i:03d}_{k}_{a}' for i, (k, a) in enumerate(product(keys, harness.ARMS))]
        self.assertEqual(list(harness._slots(manifest)), expected)
        self.assertEqual((expected[0], expected[-1]), ('000_25_80_101_S', '255_100_100_104_C9P'))
        for change in (dict(cpu=119), dict(cases={}), dict(input_mode='unknown'),
                       dict(input_mode='tier1_exact'), dict(cases=[]),
                       dict(tier='other'), dict(slots=expected[:-1])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                harness._slots(dict(manifest, **change))

        # All slots, even failed external arms, must retain their own inventory.
        receipts = {}
        digest = harness.manifest_digest(manifest)
        for name, (key, _) in harness._slots(manifest).items():
            receipts[name] = dict(slot=name, manifest=digest, array=manifest['cases'][key],
                                  inventory=sha256(name.encode()).hexdigest(), timing=None,
                                  result=dict(failure='controller failed', outcome=None))
        joined = harness.reconcile_confirm(manifest, receipts)
        self.assertEqual(joined['reserved'], 30720)
        self.assertEqual(joined['failed'], expected)
        self.assertEqual(len(joined['receipts']), 256)
        self.assertEqual(joined['inventories'], {k: v['inventory'] for k, v in receipts.items()})
        self.assertEqual(joined['gate']['decision'], 'INCOMPLETE')

    def test_proof_loader_in_clean_interpreter(self):
        code = """
import sys
from ckp_confirm.confirm_harness import load_arm
for arm in ('C7', 'C11', 'C13'):
    if not callable(load_arm(arm)):
        raise RuntimeError(arm)
    for name in ('pyscipopt', 'highspy', 'ckp_stage2b.controls_s2b'):
        if name in sys.modules:
            raise RuntimeError(f'{arm} imported {name}')
"""
        subprocess.run([*PYTHON, '-c', code], cwd=ROOT, check=True)

    def test_c13_cutoff_enum_and_ineligible_reasons(self):
        solve = harness.load_arm('C13')
        for elapsed, subsets, reason in ((97., 0, 'cpu_cutoff'), (1., 1_500_000, 'enum_cap'),
                                         (1., 0, 'no_eligible_cell')):
            out = dict(status='timelimit', certified_closed=False,
                       telemetry=dict(stage_times=dict(total=elapsed), route_b_subsets=subsets))
            with self.subTest(reason=reason), patch('ckp_stage2.h1_v2.solve_c13', return_value=out), \
                    patch.object(harness, 'process_time', return_value=0.):
                result = solve(*([None]*5), deadline=100., finish_reserve=2.5,
                               warm_bits=[], warm_score=0)
                self.assertEqual(result['telemetry']['termination_reason'], reason)
                self.assertEqual(result['status'], 'timelimit' if elapsed == 97 else 'incomplete')

    def test_worker_mode_read_only_arrays_and_reserves(self):
        import numpy as np
        key = '25_100_101'
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / key).mkdir()
        (root / key / 'canonical.npz').write_bytes(b'fixture')
        data = (np.ones(100), np.zeros((100, 100)), np.zeros((100,)*3), np.ones(100), 50)
        inputs = SimpleNamespace(inputs_v2=Mock(return_value=data))
        with patch.dict(sys.modules, {'ckp_confirm.canonical_v2': inputs}), \
                patch.object(harness.guard120, 'child_limits', return_value=118.5), \
                patch('ckp_stage2b.warm_s2b.warm_s2b', return_value=([0]*100, 0)):
            for arm in harness.ARMS:
                folder = root / arm
                folder.mkdir()
                solver = Mock(side_effect=RuntimeError('solver entry'))
                with self.subTest(arm=arm), patch.object(harness, 'load_arm', return_value=solver), \
                        self.assertRaisesRegex(RuntimeError, 'solver entry'):
                    harness.worker_main(key, arm, 'a'*64, root, folder, 'tier2_rounded')
                inputs.inputs_v2.assert_called_with(b'fixture', 'a'*64, key, mode='tier2_rounded')
                args, kwargs = solver.call_args
                self.assertTrue(all(not a.flags.writeable for a in args[:-1]))
                reserve = {'C6': 12., 'C8P': 6., 'C9P': 6.}.get(arm, 2.5)
                self.assertEqual(kwargs['finish_reserve'], reserve)

    def test_frozen_flower_config_stages_and_counts(self):
        from products.stats import _FIELDS
        counts = dict.fromkeys(_FIELDS, 0)
        counts.update(calls=2, root_calls=1, cuts_applied=2, cuts_applied_direct=2)
        config = deepcopy(harness.FROZEN_SCIP_CONFIG)
        flower = dict(config=config, stage=9, status='timelimit', unavailable=None,
                      frequency_enabled=True, actual_scan_count=None, counts=counts,
                      statistics_sha256='a'*64)
        out = dict(status='timelimit', telemetry=dict(flower=flower))
        complete = harness._flower_complete_confirm
        for stage in (9, 10):
            with patch.dict(flower, stage=stage):
                self.assertTrue(complete(out))
        for stage in range(3, 9):
            with patch.dict(flower, stage=stage, counts=None, unavailable='before_solving'):
                self.assertTrue(complete(out))
                with patch.dict(out, status='optimal'), patch.dict(flower, status='optimal'):
                    self.assertFalse(complete(out))
        for target, change in (
                (config, dict(scip=[0, 0, 0])), (config, dict(pyscipopt='6.2.0')),
                (config['context'], {'separating/maxroundsroot': 0}),
                (config['flower'], dict(freq=True)), (flower, dict(stage=99)),
                (flower, dict(stage=8)), (flower, dict(extra=0)),
                (flower, dict(frequency_enabled=1)), (flower, dict(actual_scan_count=0)),
                (flower, dict(statistics_sha256='bad')), (flower, dict(unavailable='unknown')),
                (counts, dict(root_calls=3)), (counts, dict(cutoffs=3)),
                (counts, dict(cuts_applied=1)), (counts, dict(cuts_found=-1)),
                (counts, dict(cuts_found=False))):
            with self.subTest(change=change), patch.dict(target, change):
                self.assertFalse(complete(out))
        for target in (counts, flower):
            for name in list(target):
                with self.subTest(missing=name), patch.dict(target):
                    del target[name]
                    self.assertFalse(complete(out))


# Before Worktree 1 lands, inject just its Tier-1 interfaces in test subprocesses.
# The same Python interpreter, guard120, worker CLI and frozen proof replay run.
_TIER1_ADAPTER = """
import runpy, sys
from pathlib import Path
from types import SimpleNamespace
sys.argv.pop(0)
sys.path.insert(0, str(Path(sys.argv[0]).resolve().parents[1]))

def load(blob, sha, key, *, mode):
    from diagnostic.worker import inputs
    if mode != 'tier1_exact':
        raise ValueError(mode)
    return inputs(blob, sha, key)

def verify(source, sha, proof, *, input_mode, expected_proof_sha256):
    from ckp_stage2b.verifier_v2 import verify_proof_v2
    if input_mode != 'tier1_exact':
        raise ValueError(input_mode)
    return verify_proof_v2(source, sha, proof, expected_proof_sha256=expected_proof_sha256)

sys.modules['ckp_confirm.canonical_v2'] = SimpleNamespace(inputs_v2=load)
sys.modules['ckp_confirm.verifier_confirm'] = SimpleNamespace(verify_proof_confirm=verify)
runpy.run_path(sys.argv[0], run_name='__main__')
"""


class GuardedTests(unittest.TestCase):
    key = '100_8_1'

    @classmethod
    def setUpClass(cls):
        """Run the eight real solvers once. Each negative test restores its changes."""
        import numpy as np
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = cls.root = Path(tmp.name)
        source = root / cls.key / 'canonical.npz'
        source.parent.mkdir()
        d = np.zeros((8,)*3, dtype='<i8')
        for triple in combinations(range(8), 3):
            d[triple] = 6
        np.savez(source, C=np.arange(1, 9), P=np.triu(np.full((8, 8), 2), 1),
                 D=d, W=np.full(8, 12), B=np.array(48))
        cls.manifest = dict(cases={cls.key: sha256(source.read_bytes()).hexdigest()},
                            cpu=120, input_mode='tier1_exact', tier='tier1_classical')
        path = cls.path = root / 'manifest.json'
        path.write_text(json.dumps(cls.manifest))
        script = cls.script = str(Path(harness.__file__).resolve())
        guarded_run = harness.guard120.run_one

        def with_inputs(argv, folder, log):
            i = argv.index(script)
            return guarded_run([*argv[:i], '-c', _TIER1_ADAPTER, *argv[i:]], folder, log)

        launch = (with_inputs if find_spec('ckp_confirm.canonical_v2') is None else guarded_run)
        with patch.object(harness.guard120, 'run_one', launch), redirect_stdout(StringIO()):
            cls.receipts = harness.driver_main(path, root, 0, 8, 2)
        verify = [*PYTHON]
        if find_spec('ckp_confirm.verifier_confirm') is None:
            verify.extend(['-c', _TIER1_ADAPTER])
        cls.reports = json.loads(subprocess.check_output(
            [*verify, script, 'verify-proofs', path, root, '--arms', 'S,C7,C11,C13']))
        cls.evidence = root / 'evidence.json'
        cls.evidence.write_text(json.dumps(cls.reports))

    def test_all_arms_replay_and_reconciliation(self):
        key, attempts = self.key, self.root / 'attempts'
        self.assertEqual(len(self.receipts), 8)
        for slot, receipt in self.receipts.items():
            self.assertIsNone(receipt['result']['failure'], (attempts / slot / 'worker.log').read_text())
        with self.assertRaisesRegex(ValueError, 'reserved'):
            harness.driver_main(self.path, self.root, 0, 1, 1)
        self.assertEqual(len(self.reports), 4)
        for report in self.reports.values():
            self.assertTrue(report['valid'], report['error'])
        joined = json.loads(subprocess.check_output(
            [*PYTHON, self.script, 'reconcile', self.path, '--proofs', self.evidence]))
        gate = joined['gate']
        self.assertEqual(gate['decision'], 'INCOMPLETE')  # One case of 32.
        self.assertEqual((gate['Q']['valid_receipts'], gate['Q']['proofs_verified'],
                          gate['Q']['warm_agreement'], gate['Q']['c9p_complete']), (8, 4, 1, 1))
        self.assertEqual(joined['verified'][key], list(harness.PROOF_ARMS))
        arms = joined['cases'][key]['arms']
        self.assertEqual(len({a['warm_sha'] for a in arms.values()}), 1)
        self.assertEqual(set(joined['inventories']), set(self.receipts))
        self.assertEqual(set(joined['receipts']), set(self.receipts))
        for slot, (_, arm) in harness._slots(self.manifest).items():
            for collection, file in [('inventories', 'inventory.json'), ('receipts', 'receipt.json')]:
                digest = sha256((attempts / slot / file).read_bytes()).hexdigest()
                self.assertEqual(joined[collection][slot], digest)
            row = arms[arm]
            self.assertTrue(row['receipt_valid'])
            self.assertEqual(row['best_score'], 62)  # 26 linear + 12 pair + 24 triple.
            self.assertEqual(row['warm_score'], 62)
            self.assertTrue({'status', 'certified_closed', 'numerical_closed',
                             'certified_upper', 'numerical_upper'} <= row.keys())
            timing = self.receipts[slot]['timing']
            self.assertEqual(row['child_cpu'], timing['user'] + timing['system'])
            self.assertEqual(row['maxrss_kb'], timing['maxrss_kb'])
            info = self.receipts[slot]['result']['outcome']['telemetry']
            self.assertEqual(row['internal_cpu'], info.get('stage_times', {}).get('total'))
        self.assertTrue({'branch_nodes', 'verified_rule_counts', 'cond_slice_checks',
                         'exploratory_same_node'} <= arms['S'].keys())
        self.assertEqual(arms['C13']['termination_reason'], 'certified')
        self.assertIn('interruption', arms['C6'])
        self.assertTrue({'lp1_status', 'rlt2_status', 'cert_8a', 'cert_8b', 'rlt2_solver',
                         'bound_source'} <= arms['C8P'].keys())
        self.assertTrue({'stage', 'flower_calls', 'flower_cuts_applied',
                         'flower_unavailable'} <= arms['C9P'].keys())

    def join(self):
        return harness.reconcile_confirm(self.manifest, self.receipts, self.reports)

    def test_solver_status_and_bound_source_are_separate_from_receipt_validity(self):
        c6 = self.receipts[f'005_{self.key}_C6']['result']['outcome']
        c8 = self.receipts[f'006_{self.key}_C8P']['result']['outcome']
        with patch.dict(c6['telemetry'], interruption='kError'):
            row = self.join()['cases'][self.key]['arms']['C6']
            self.assertTrue(row['receipt_valid'])
            self.assertEqual(row['interruption'], 'kError')
        for a, b, expected in ((70, None, '8A'), (72, 70, '8B'), (70, 70, '8A+8B')):
            with self.subTest(expected=expected), patch.dict(c8, certified_upper=70,
                    certified_closed=False, status='timelimit'), patch.dict(
                    c8['telemetry'], cert_8a=a, cert_8b=b, rlt2_status='timelimit'):
                result = self.join()
                row = result['cases'][self.key]['arms']['C8P']
                self.assertTrue(row['receipt_valid'])
                self.assertEqual(row['bound_source'], expected)
                self.assertEqual(row['rlt2_status'], 'timelimit')
                self.assertEqual(result['gate']['Q']['external_arith_complete'], 1)

    def test_scip_integrity_and_self_closure(self):
        arms = self.join()['cases'][self.key]['arms']
        self.assertTrue(harness._c9p_complete(arms))
        with patch.dict(arms['S'], best_score=63):
            self.assertFalse(harness._c9p_complete(arms))
        with patch.dict(arms['C9P'], status='timelimit', best_score=61,
                        numerical_upper=62., numerical_closed=False), \
                patch.dict(arms['C9P']['telemetry']['flower'], status='timelimit'):
            self.assertTrue(harness._c9p_complete(arms))
            self.assertFalse(arms['C9P']['numerical_closed'])

    def test_all_bindings_and_unconditional_evidence(self):
        slot = f'000_{self.key}_S'
        proof = self.reports[slot]
        changes = dict(manifest='0'*64, slot=f'001_{self.key}_C7', arm='C7', case_key='100_8_2',
                       npz_sha256='0'*64, receipt_sha256='0'*64, inventory_sha256='0'*64,
                       proof_sha256='0'*64, incumbent_bits=[0]*8, per_k_bounds=[0],
                       rule_counts={'trivial_k': 999}, slice_mode_counts={'invalid': 1},
                       cond_slice_checks=-1)
        for field, value in changes.items():
            for missing in (True, False):
                with self.subTest(field=field, missing=missing), patch.dict(proof, {field: value}):
                    if missing:
                        del proof[field]
                    invalid = self.join()
                    self.assertEqual(invalid['gate']['Q']['proofs_verified'], 3)
                    self.assertNotIn('S', invalid['verified'][self.key])
        info = self.receipts[slot]['result']['outcome']['telemetry']
        for field in ('per_k_bounds', 'final_rule_counts'):
            with self.subTest(field=field), patch.dict(info), patch.dict(proof):
                del info[field]
                proof['receipt_sha256'] = sha256(harness.encode(self.receipts[slot])).hexdigest()
                self.assertNotIn('S', self.join()['verified'][self.key])

    def test_missing_and_failed_attempts(self):
        slot = f'000_{self.key}_S'
        with patch.dict(self.receipts):
            del self.receipts[slot]
            missing = self.join()
            self.assertEqual(missing['missing'], [slot])
            self.assertEqual(missing['gate']['Q']['valid_receipts'], 7)
            self.assertEqual(missing['gate']['Q']['proofs_verified'], 3)
        timing = self.receipts[slot]['timing']
        for field, change in [('overrun', dict(user=121.)), ('wall_overrun', dict(wall=361.))]:
            with self.subTest(field=field), patch.dict(timing, change):
                invalid = self.join()
                self.assertEqual(invalid[field], [slot])
                self.assertFalse(invalid['cases'][self.key]['arms']['S']['receipt_valid'])
        no_proofs = harness._collect(self.path)
        self.assertEqual(no_proofs['verified'][self.key], [])
        self.assertIsNone(no_proofs['gate']['layer_combination']['cases'][self.key]['U_layer'])

    def test_p101_substituted_roster_rejected_and_p102_reciprocal_ties(self):
        # P1-01: substituting one key in a 32-case tier2 roster must fail Gate Q.
        valid_keys = sorted(stats.TIER2_ROSTER)
        bad_keys = valid_keys[:-1] + ['100_100_105']
        def make_cases(keys):
            cases, verified = {}, {}
            for k in keys:
                n = int(k.split('_')[1])
                arms = {}
                for a in stats.ARMS:
                    row = dict(receipt_valid=True, overrun=False, wall_overrun=False,
                               warm_sha='a'*64, warm_score=100, best_score=100,
                               certified_upper=100 if a == 'S' else (None if a == 'C9P' else 200),
                               numerical_closed=False, child_cpu=10.0, internal_cpu=9.0,
                               proof_verified=(a in stats.PROOF_ARMS))
                    if a in stats.PROOF_ARMS:
                        row['per_k_bounds'] = [0, row['certified_upper']]
                    if a == 'C5P':
                        row['telemetry'] = dict(k_max=1, k_upper=[0, 200], cell_counts=[[1], [1]],
                                                k_max_enumerated=True)
                    arms[a] = row
                cases[k] = dict(n=n, arms=arms, c9p_complete=True)
                verified[k] = list(stats.PROOF_ARMS)
            return cases, verified

        ok_gate = stats.evaluate_confirm_gates(*make_cases(valid_keys), tier='tier2_fresh')
        self.assertTrue(ok_gate['Q']['roster_exact'])
        self.assertTrue(ok_gate['Q']['passed'])
        bad_gate = stats.evaluate_confirm_gates(*make_cases(bad_keys), tier='tier2_fresh')
        self.assertFalse(bad_gate['Q']['roster_exact'])
        self.assertFalse(bad_gate['Q']['passed'])
        self.assertEqual(bad_gate['decision'], 'INCOMPLETE')

        # P1-02: exact audit counterexample (8 ratios of 10, 1 ratio of 0.1, 23 ratios of 1).
        pairs = [(10.0, 1.0)] * 8 + [(0.1, 1.0)] + [(1.0, 1.0)] * 23
        res = stats.exact_wilcoxon_time_ratios(pairs)
        self.assertEqual((res['m'], res['w_plus'], res['w_minus']), (9, 40.0, 5.0))
        self.assertEqual(res['p_exact'], [5, 128])
        # Verify Gate I fails under Holm correction when C7 matches this exact timing pattern!
        cases, verified = make_cases(valid_keys)
        for idx, k in enumerate(valid_keys):
            for a in ('S', 'C7', 'C11'):
                cases[k]['arms'][a]['certified_upper'] = 100
            if idx < 8:
                cases[k]['arms']['C7']['child_cpu'] = 10.0
                cases[k]['arms']['S']['child_cpu'] = 1.0
                cases[k]['arms']['C11']['child_cpu'] = 1.0
            elif idx == 8:
                cases[k]['arms']['C7']['child_cpu'] = 0.1
                cases[k]['arms']['S']['child_cpu'] = 1.0
                cases[k]['arms']['C11']['child_cpu'] = 1.0
            else:
                cases[k]['arms']['C7']['child_cpu'] = 1.0
                cases[k]['arms']['S']['child_cpu'] = 1.0
                cases[k]['arms']['C11']['child_cpu'] = 1.0
        g = stats.evaluate_confirm_gates(cases, verified, tier='tier2_fresh')
        self.assertTrue(g['Q']['passed'] and g['E']['passed'])
        self.assertFalse(g['I']['passed'])
        self.assertEqual(g['decision'], 'PASS_EXTERNAL_ONLY')
        c7_t = [t for t in g['I']['tests'] if t['rival'] == 'C7' and t['metric'] == 'child_cpu'][0]
        self.assertEqual(c7_t['p_exact'], [5, 128])
        self.assertEqual(c7_t['p_holm_exact'], [5, 32])

    def test_tampered_artifacts_and_receipts(self):
        for slot, name in ((f'007_{self.key}_C9P', 'scip_stats.txt'),
                           (f'000_{self.key}_S', 'proof.json.gz'),
                           (f'004_{self.key}_C5P', 'receipt.json')):
            with self.subTest(name=name):
                artifact = self.root / 'attempts' / slot / name
                original = artifact.read_bytes()
                try:
                    artifact.write_bytes(b'changed')
                    with self.assertRaises(ValueError):
                        harness._collect(self.path, self.evidence)
                finally:
                    artifact.write_bytes(original)


if __name__ == '__main__':
    unittest.main()
