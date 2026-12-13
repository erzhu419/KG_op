"""Synthetic CKPs and replay checks for the Stage-2b controls and harness."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import highspy as hs
import numpy as np
from pyscipopt import Model

from ckp_phase1.h1_swap_cert import _Problem
from ckp_stage2b import controls_s2b as ctl
from ckp_stage2b import harness_s2b as harness
from ckp_stage2b.warm_s2b import _delta_22, warm_s2b
from ordered.warm import exact_score, warm
from products.stats import flower_counts


def _ckp(n=8, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.integers(1, 31, n)
    p = np.triu(rng.integers(0, 51, (n, n)), 1)
    d = np.zeros((n,) * 3, dtype=int)
    triples = np.array(list(combinations(range(n), 3)))
    d[tuple(triples.T)] = rng.integers(0, 101, len(triples))
    w = rng.integers(1, 16, n)
    return c, p, d, w, max(int(w.max()), int(w.sum()) // 2)


def _optima(data):
    """Score feasible subsets in canonical coordinates, grouped by cardinality."""
    c, p, d, w, budget = data
    maxima = []
    for k in range(len(w) + 1):
        if sum(sorted(w)[:k]) > budget:
            break
        best = 0
        for items in combinations(range(len(w)), k):
            if sum(w[i] for i in items) <= budget:
                score = (sum(int(c[i]) for i in items) +
                         sum(int(p[ij]) for ij in combinations(items, 2)) +
                         sum(int(d[ijk]) for ijk in combinations(items, 3)))
                best = max(score, best)
        maxima.append(best)
    return maxima


def _solve(fn, data, **kwargs):
    options = dict(deadline=process_time() + 15, warm_bits=[0] * len(data[0]), warm_score=0)
    options.update(kwargs)
    out = fn(*data, **options)
    json.dumps(out, allow_nan=False)
    return out


class WarmTests(unittest.TestCase):
    def test_tied_starts_and_empty_budget(self):
        data = (np.ones(6, int), np.zeros((6, 6), int), np.zeros((6,) * 3, int),
                np.ones(6, int), 3)
        self.assertEqual(warm_s2b(*data), ([1, 1, 1, 0, 0, 0], 3))
        bits, score = warm(*data)
        self.assertEqual(warm_s2b(*data, budget_sec=0.), (list(bits), score))

    def test_exact_four_item_delta(self):
        rng = np.random.default_rng(4601)
        for seed in range(50):
            n = 5 + seed % 7
            c, p, d, w, _ = _ckp(n, seed)
            budget = int(w.sum())
            data = c, p, d, w, budget
            problem = _Problem(c, p, d, w.tolist(), budget, 100, float('inf'))
            order = rng.permutation(n)
            ids = order[:rng.integers(2, n - 1)]
            bits = np.zeros(n, int)
            bits[ids] = 1
            before = exact_score(*data, bits)
            _, g, h = problem.expand(ids)
            i1, i2 = order[:2]
            j1, j2 = order[-2:]
            gain = _delta_22(g, h, problem.d, i1, i2, j1, j2)
            bits[[i1, i2]], bits[[j1, j2]] = 0, 1
            self.assertEqual(before + gain, exact_score(*data, bits), seed)

    def test_shared_warm_determinism_and_cpu(self):
        for n, seed in [(9, 4), (10, 2), (80, 46)]:
            data = _ckp(n, seed)
            _, base = warm(*data)
            start = process_time()
            bits, score = warm_s2b(*data)
            self.assertLess(process_time() - start, 0.45)
            self.assertEqual(score, exact_score(*data, bits))
            self.assertGreaterEqual(score, base)
            if n < 80:
                # The frozen warm start is trapped at a 1-swap local optimum.
                self.assertGreater(score, base)
            self.assertEqual(warm_s2b(*data), (bits, score))

        script = ('from ckp_stage2b.test_controls_harness_s2b import _ckp, warm_s2b, json\n'
                  'print(json.dumps(warm_s2b(*_ckp(80, 46))))')
        flags = ['-O'] if sys.flags.optimize else []
        child = subprocess.check_output(
            [sys.executable, '-B', *flags, '-c', script],
            cwd=Path(__file__).resolve().parents[1], env=dict(os.environ, PYTHONHASHSEED='97'))
        self.assertEqual(json.loads(child), [bits, score])


class ControlTests(unittest.TestCase):
    def test_frozen_wrappers_forward_shared_incumbent_and_proof_identity(self):
        data = _ckp()
        bits, score = warm_s2b(*data)
        shared = dict(deadline=118.5, warm_bits=bits, warm_score=score,
                      finish_reserve=3., proof_path=None, stats_path=None)
        identity = dict(case_key='100_8_1', npz_sha256='a' * 64)
        for arm in ('c2', 'c6', 'c7', 'c11', 'c12'):
            proof = arm in ('c7', 'c11', 'c12')
            module = ctl.h1_v2 if proof else ctl.s2
            name = 'solve_' + arm
            with patch.object(module, name) as frozen:
                out = getattr(ctl, name)(*data, **shared, **identity)
            self.assertIs(out, frozen.return_value)
            frozen.assert_called_once_with(*data, **shared, **(identity if proof else {}))

    def test_c5p_highest_k_precedes_stronger_singleton(self):
        data = (np.array([1, 1, 1, 1, 1, 100]), np.zeros((6, 6), int),
                np.zeros((6,) * 3, int), np.array([1, 1, 1, 1, 1, 5]), 5)
        out = _solve(ctl.solve_c5p, data)
        info = out['telemetry']
        self.assertEqual(info['k_max'], 5)
        self.assertTrue(info['k_max_enumerated'])
        self.assertEqual(info['phase1_k_list'], [5, 1])
        self.assertEqual(info['enumerated_k_list'], [5, 1])
        self.assertEqual(out['certified_upper'], 100)

    def test_c5p_remaining_count_then_bound_priority(self):
        data = (np.ones(6, int), np.zeros((6, 6), int), np.zeros((6,) * 3, int),
                np.ones(6, int), 3)
        # The three open layers contain 6, 15 and 20 subsets. Lower the
        # thresholds to exercise both scheduling decisions without a huge DFS.
        for cap, expected in [(21, [1, 2, 3]), (15, [1, 3])]:
            with patch.object(ctl, '_SMALL_LAYER', 0), patch.object(ctl, '_COUNT_CAP', cap):
                out = _solve(ctl.solve_c5p, data)
            self.assertEqual(out['telemetry']['phase1_k_list'], [])
            self.assertEqual(out['telemetry']['enumerated_k_list'], expected)
            self.assertEqual(out['certified_upper'], 3)

    def test_c5p_exact_layers(self):
        for seed in range(25):
            data = _ckp(6 + seed % 5, seed)
            maxima = _optima(data)
            out = _solve(ctl.solve_c5p, data)
            self.assertTrue(out['certified_closed'])
            self.assertEqual(out['certified_upper'], max(maxima))
            self.assertEqual(out['best_score'], max(maxima))
            self.assertEqual(exact_score(*data, out['best_bits']), max(maxima))
            info = out['telemetry']
            done = info['enumerated_k_list']
            self.assertEqual(done[0], len(maxima) - 1)
            self.assertEqual(done, sorted(set(done), reverse=True))
            self.assertEqual(info['layers_fully_enumerated'], len(done))
            self.assertEqual(len(info['k_upper']), len(maxima))
            for k, value in enumerate(maxima):
                self.assertGreaterEqual(info['k_upper'][k], value)
                if k in done:
                    self.assertEqual(info['k_upper'][k], value)

    def test_c5p_mid_layer_cutoff_preserves_bound(self):
        data = _ckp(10)
        before = []

        def interrupt(k, counts, weights, budget, expand, cubic, width, info, stop, improve):
            before.extend(info['k_upper'])
            info['subsets_enumerated'] += 1
            raise ctl.phase1.Incomplete('CPU limit during enumeration')

        with patch.object(ctl.s2, '_c5_layer', interrupt):
            out = _solve(ctl.solve_c5p, data)
        info = out['telemetry']
        self.assertEqual(info['subsets_enumerated'], 1)
        self.assertEqual(info['enumerated_k_list'], [])
        self.assertEqual(info['k_upper'], before)
        self.assertGreaterEqual(before[-1], _optima(data)[-1])

    def test_c8p_real_box_certificates(self):
        for n in (6, 8, 9, 10, 12, 16):
            data = _ckp(n)
            optimum = max(_optima(data))
            out = _solve(ctl.solve_c8p, data)
            info = out['telemetry']
            self.assertTrue(info['lp_complete'])
            self.assertFalse(info['rlt2_dual_certified_on_timelimit'])
            self.assertEqual(info['rlt2_status'], 'optimal')
            for tag in ('cert_8a', 'cert_8b'):
                self.assertIs(type(info[tag]), int)
                self.assertGreaterEqual(info[tag], optimum)
            self.assertEqual(out['certified_upper'], min(info['cert_8a'], info['cert_8b']))

    def test_c8p_timeout_dual(self):
        data = _ckp()
        optimum = max(_optima(data))
        # Simulate a stop after the last basis update, retaining real multipliers.
        first, second = hs.Highs(), Mock(wraps=hs.Highs())
        second.getModelStatus.return_value = hs.HighsModelStatus.kTimeLimit
        now = round(process_time())
        with patch.object(hs, 'Highs', side_effect=[first, second]), \
                patch.object(ctl, 'process_time', return_value=now):
            out = _solve(ctl.solve_c8p, data, deadline=now + 15)
        second.setOptionValue.assert_any_call('time_limit', 15 - 2.5 - 4.)
        info = out['telemetry']
        self.assertEqual(info['rlt2_status'], 'timelimit')
        self.assertTrue(info['rlt2_dual_certified_on_timelimit'])
        self.assertFalse(info['lp_complete'])
        self.assertIs(type(info['cert_8b']), int)
        self.assertGreaterEqual(info['cert_8b'], optimum)
        self.assertLess(info['cert_8b'], info['cert_8a'])
        self.assertEqual(out['certified_upper'], info['cert_8b'])

    def test_c8p_nonoptimal_timeout_dual_with_positive_residuals(self):
        data = c, p, d, w, budget = _ckp()
        first, second = hs.Highs(), Mock(wraps=hs.Highs())
        second.run.return_value = hs.HighsStatus.kWarning
        second.getModelStatus.return_value = hs.HighsModelStatus.kTimeLimit
        second.getSolution.side_effect = lambda: SimpleNamespace(
            dual_valid=True, row_dual=[-1.] * second.getNumRow())
        with patch.object(hs, 'Highs', side_effect=[first, second]):
            out = _solve(ctl.solve_c8p, data)
        # All row prices clip to zero. Every positive objective coefficient
        # (including just the feasible triples) must be paid at its box limit.
        expected = int(c.sum() + p.sum()) + sum(
            int(d[ijk]) for ijk in combinations(range(len(w)), 3)
            if sum(w[i] for i in ijk) <= budget)
        info = out['telemetry']
        self.assertTrue(info['rlt2_dual_certified_on_timelimit'])
        self.assertEqual(info['cert_8b'], expected)
        self.assertGreater(info['cert_8b'], info['cert_8a'])
        self.assertEqual(out['certified_upper'], info['cert_8a'])

    def test_c8p_timeout_without_usable_dual_preserves_lp1(self):
        for valid, bad in [(False, None), (True, []), (True, float('nan'))]:
            first, second = hs.Highs(), Mock(wraps=hs.Highs())
            second.getModelStatus.return_value = hs.HighsModelStatus.kTimeLimit
            second.getSolution.side_effect = lambda: SimpleNamespace(
                dual_valid=valid, row_dual=bad if isinstance(bad, list) else [bad] * second.getNumRow())
            with patch.object(hs, 'Highs', side_effect=[first, second]):
                out = _solve(ctl.solve_c8p, _ckp())
            info = out['telemetry']
            self.assertIsNone(info['cert_8b'])
            self.assertFalse(info['rlt2_dual_certified_on_timelimit'])
            self.assertEqual(out['certified_upper'], info['cert_8a'])

    def test_c9p_shared_start_reserve_and_real_flower(self):
        data = _ckp(9, 4)
        bits, score = warm_s2b(*data)
        self.assertGreater(score, warm(*data)[1])
        submitted = []
        limits = []

        class RecordingModel(Model):
            def addSol(self, sol, *args, **kwargs):
                submitted.append([self.getSolVal(sol, x) for x in self.getVars()[:len(bits)]])
                return super().addSol(sol, *args, **kwargs)

            def optimize(self):
                limits.append(self.getParam('limits/time'))
                return super().optimize()

        now = round(process_time())
        with TemporaryDirectory() as tmp, patch.object(ctl, 'Model', RecordingModel), \
                patch.object(ctl, 'process_time', return_value=now), \
                patch('ordered.warm.warm', side_effect=AssertionError('duplicate warm start')):
            path = Path(tmp) / 'scip_stats.txt'
            out = _solve(ctl.solve_c9p, data, warm_bits=bits, warm_score=score,
                         deadline=now + 20., finish_reserve=2.5, stats_path=path)
            self.assertEqual(out['status'], 'optimal', out)
            blob = path.read_bytes()
        self.assertEqual(submitted, [bits])
        self.assertEqual(limits, [14.])
        self.assertIsNone(out['certified_upper'])
        self.assertTrue(out['numerical_closed'])
        self.assertEqual(out['best_score'], max(_optima(data)))
        report = out['telemetry']['flower']
        self.assertEqual(report['statistics_sha256'], sha256(blob).hexdigest())
        self.assertEqual(report['counts'], flower_counts(blob))
        self.assertTrue(report['config']['flower']['scanand'])
        self.assertEqual(report['config']['flower']['freq'], 1)
        self.assertFalse(report['config']['context']['constraints/and/linearize'])

    def test_c9p_insufficient_time_or_failed_export_is_incomplete(self):
        data = _ckp()
        bits, score = warm_s2b(*data)
        for remaining in (5., 20.):
            with patch.object(ctl, 'flower_report', side_effect=ValueError('bad export')) as report:
                out = _solve(ctl.solve_c9p, data, warm_bits=bits, warm_score=score,
                             deadline=process_time() + remaining, stats_path=Path('unused'))
            self.assertEqual(report.called, remaining > 6.)
            self.assertEqual(out['status'], 'incomplete')
            self.assertFalse(out['numerical_closed'])
            self.assertIsNone(out['numerical_upper'])
            self.assertEqual((out['best_bits'], out['best_score']), (bits, score))

    def test_c9p_late_validation_keeps_failure(self):
        data = _ckp(6)
        bits, score = warm_s2b(*data)
        # Consume all remaining CPU during the real statistics export.
        now = 4.
        export = ctl.flower_report

        def delayed(*args):
            nonlocal now
            report = export(*args)
            now = 26.
            return report

        with patch.object(ctl, 'process_time', side_effect=lambda: now), \
                patch.object(ctl, 'flower_report', delayed):
            out = _solve(ctl.solve_c9p, data, warm_bits=bits, warm_score=score, deadline=25.)
        self.assertEqual(out['status'], 'incomplete')
        self.assertIn('validation', out['telemetry']['native_error'])
        self.assertIsNone(out['numerical_upper'])

    def test_c13_termination_reason(self):
        for closed, elapsed, route, total, reason, status in [
                (True, 1, 0, 0, 'certified', 'certified'),
                (False, 1, 1_500_000, 0, 'enum_cap', 'incomplete'),
                (False, 1, 1_499_999, 1_500_000, 'enum_cap', 'incomplete'),
                (False, 1, 1_499_998, 1_499_999, 'no_eligible_cell', 'incomplete'),
                (False, 115.5, 0, 0, 'cpu_cutoff', 'timelimit')]:
            frozen = dict(certified_closed=closed, status='certified' if closed else 'timelimit',
                          telemetry=dict(route_b_subsets=route, subsets_enumerated=total,
                                         stage_times=dict(total=elapsed)))
            with patch.object(ctl.h1_v2, 'solve_c13', return_value=frozen), \
                    patch.object(ctl, 'process_time', return_value=0.):
                out = _solve(ctl.solve_c13, _ckp(), deadline=118.5)
            self.assertEqual(out['telemetry']['termination_reason'], reason)
            self.assertEqual(out['status'], status)


def _verified(out, rules):
    return dict(valid=True, error=None, certified_upper=out['certified_upper'],
                incumbent_score=out['best_score'], certified_closed=out['certified_closed'],
                incumbent_bits=out['best_bits'].copy(), rule_counts=rules,
                per_k_bounds=out['telemetry']['per_k_bounds'].copy(),
                nodes_checked=sum(rules.values()), slice_mode_counts={}, cond_slice_checks=0)


class GateTests(unittest.TestCase):
    """An eight-case synthetic roster at the exact hard-case and GCR thresholds."""

    def setUp(self):
        self.manifest = dict(cases={k: harness.digest(k.encode()) for k in harness.KEYS})
        self.expected = harness.manifest_digest(self.manifest)
        self.prior = dict.fromkeys(harness.KEYS, 100)
        self.prior['25_80_1'] = 1_058_853
        self.slots, self.rows, self.proofs = {}, {}, {}
        for name, (key, arm) in harness._slots(self.manifest).items():
            i = harness.KEYS.index(key)
            self.slots[i, arm] = name
            # Only cases 0, 1, 6, 7 are open against the arithmetic controls.
            upper = 1_397_684 if i == 0 else 200 if i in (1, 6, 7) else 100
            if arm == 'S':
                upper = 1_228_269 if i == 0 else 100
            elif arm == 'C7':
                upper = 1_341_213 if i == 0 else 200 if i == 7 else 100
            elif arm == 'C11':
                upper = 1_300_000 if i == 0 else 200 if i >= 6 else 100
            elif arm == 'C9P':
                upper = None
            self.set_result(i, arm, upper)

    def set_result(self, i, arm, upper, score=None):
        key = harness.KEYS[i]
        name = self.slots[i, arm]
        sha = self.manifest['cases'][key]
        if score is None:
            score = self.prior[key]
        proof = arm in harness.PROOF_ARMS
        info = dict(per_k_bounds=[0, upper]) if proof else {}
        if arm == 'C9P':
            config = dict(flower=dict(freq=1, scanand=True),
                          context={'constraints/and/linearize': False})
            info['flower'] = dict(status='timelimit', stage=9, config=config,
                                  counts={'calls': 1}, statistics_sha256='d'*64)
        out = dict(arm=arm, best_bits=[1] + [0]*79, best_score=score,
                   certified_upper=upper, certified_closed=score == upper,
                   numerical_upper=None, numerical_closed=False, telemetry=info,
                   status='certified' if score == upper else 'timelimit',
                   proof_file=harness.PROOF_FILE if proof else None)
        result = dict(outcome=out, warm_score=90, warm_sha='a'*64, failure=None, last_cpu=0.8)
        timing = dict(rc=0, wall_timeout=False, user=1., system=0.1, wall=1.5, maxrss_kb=12)
        row = self.rows[name] = dict(slot=name, manifest=self.expected, array=sha,
                                      inventory='b'*64, timing=timing, result=result)
        if proof:
            row['proof_sha256'] = harness.digest(name.encode())
            rules = {'trivial_k': 2}
            if arm == 'S':
                rules = {'nonspec_topsum': 2} if i else {'dual_group_spectral': 2}
            self.proofs[name] = dict(
                _verified(out, rules), manifest=self.expected, slot=name, arm=arm, case_key=key,
                npz_sha256=sha, receipt_sha256=harness.digest(harness.encode(row)),
                inventory_sha256=row['inventory'], proof_sha256=row['proof_sha256'])
        return out

    def report(self):
        return harness.reconcile_stage2b(self.manifest, self.rows, self.prior, self.proofs)

    def test_exact_passing_boundaries(self):
        report = self.report()
        self.assertEqual(report['reserved'], 9600)
        gate = report['gate']
        a, b, c = (gate[k] for k in 'ABC')
        self.assertEqual(gate['decision'], 'GO')
        self.assertEqual((a['valid_receipts'], a['proofs_verified'], a['c9p_complete']), (80, 40, 8))
        self.assertEqual((b['closed'], b['hard_upper']), (7, 1_228_269))
        self.assertEqual((b['tightened'], b['external_open']), (3, 4))
        self.assertEqual(b['vs_c7']['added_cases'], ['100_80_2'])
        self.assertEqual(c['vs_c11']['added_cases'], ['100_80_1', '100_80_2'])
        self.assertEqual(c['hard_gap_reduction'], [2, 5])
        self.assertEqual(c['certificate_families'], ['dual_group_spectral', 'nonspec_topsum'])

    def test_all_eight_bindings_and_full_proof_values(self):
        name = self.slots[1, 'S']
        proof = self.proofs[name]
        changes = dict(manifest='f'*64, slot=self.slots[2, 'S'], arm='C7', case_key='50_80_1',
                       npz_sha256='e'*64, receipt_sha256='c'*64, inventory_sha256='a'*64,
                       proof_sha256='a'*64, incumbent_bits=[0, 1] + [0]*78,
                       per_k_bounds=[1, 100], incumbent_score=99, certified_upper=101,
                       certified_closed=False, valid=1, cond_slice_checks=-1)
        for field, value in changes.items():
            with self.subTest(field=field), patch.dict(proof, {field: value}):
                report = self.report()
                self.assertEqual(report['rejected']['25_80_2'], ['S'])
                self.assertIsNone(report['cases']['25_80_2']['certified_upper']['S'])
                self.assertEqual(report['gate']['A']['proofs_verified'], 39)
                self.assertEqual(report['gate']['decision'], 'INCOMPLETE')
        self.rows[name]['timing']['wall'] += 0.01
        self.assertFalse(self.report()['gate']['A']['passed'])

    def test_missing_failed_late_and_inconsistent_warm(self):
        name = self.slots[0, 'C12']
        with patch.dict(self.rows):
            self.rows.pop(name)
            report = self.report()
            self.assertEqual(report['missing'], [name])
            self.assertFalse(report['gate']['A']['passed'])
        row = self.rows[name]
        with patch.dict(row['result'], warm_sha='e'*64), self.assertRaisesRegex(ValueError, 'warm'):
            self.report()
        for field, timing in [('failed', {'rc': 1}), ('overrun', {'user': 120.}),
                              ('wall_overrun', {'wall': 361.})]:
            with self.subTest(field=field), patch.dict(row['timing'], timing), \
                    patch.dict(row['result'], outcome=None, failure='guard'):
                report = self.report()
                self.assertEqual(report[field], [name])
                self.assertEqual(report['gate']['decision'], 'INCOMPLETE')

    def test_gate_a_requires_complete_flower_evidence(self):
        out = self.set_result(1, 'C9P', None)
        flower = out['telemetry']['flower']
        for target, change in [(out, dict(status='incomplete')), (out, dict(telemetry={})),
                               (flower, dict(statistics_sha256='bad')), (flower, dict(counts=None)),
                               (flower['config']['flower'], dict(scanand=False))]:
            with self.subTest(change=change), patch.dict(target, change):
                gate = self.report()['gate']
                self.assertEqual(gate['A']['c9p_complete'], 7)
                self.assertEqual(gate['decision'], 'INCOMPLETE')
        self.set_result(1, 'C8P', None)
        self.assertFalse(self.report()['gate']['A']['passed'])

    def test_gate_b_hard_cap_and_self_closure(self):
        self.set_result(0, 'S', 1_228_270)
        gate = self.report()['gate']
        self.assertFalse(gate['B']['hard_cap_met'])
        self.assertFalse(gate['B']['passed'])
        self.assertEqual(gate['decision'], 'KILL')
        self.set_result(0, 'S', 1_228_269)
        self.set_result(7, 'S', 100, score=99)
        report = self.report()
        self.assertTrue(report['cases']['100_80_2']['certified_closed']['S'])
        b = report['gate']['B']
        self.assertEqual(b['closed'], 6)
        self.assertFalse(b['both_dense_closed'])
        self.assertFalse(b['passed'])

    def test_gate_b_frozen_and_live_closures(self):
        self.set_result(7, 'C7', 100)
        self.assertFalse(self.report()['gate']['B']['passed'])
        self.set_result(7, 'C7', 200)
        self.set_result(0, 'S', 1_058_853)
        self.set_result(3, 'S', 101)
        b = self.report()['gate']['B']
        self.assertEqual(b['closed'], 7)
        self.assertEqual(b['lost_r45_c7_closures'], ['50_80_2'])
        self.assertEqual(b['vs_c7']['lost_cases'], ['50_80_2'])
        self.assertFalse(b['passed'])

    def test_external_numerical_veto_and_gcr_denominator(self):
        self.set_result(1, 'C9P', None).update(numerical_closed=True, numerical_upper=100.5)
        b = self.report()['gate']['B']
        self.assertEqual(b['exclusive'], 2)
        self.assertTrue(b['passed'])
        self.set_result(7, 'C2', 200).update(numerical_closed=True, numerical_upper=100.0)
        b = self.report()['gate']['B']
        self.assertEqual((b['exclusive'], b['tightened'], b['external_open']), (1, 3, 4))
        self.assertEqual(b['numerical_veto'], ['25_80_2', '100_80_2'])
        self.assertFalse(b['passed'])
        # Leave three arithmetic gaps. Two successes no longer meet 75%.
        self.set_result(7, 'C2', 100)
        self.set_result(1, 'C9P', None)
        b = self.report()['gate']['B']
        self.assertEqual((b['exclusive'], b['tightened'], b['external_open']), (2, 2, 3))
        self.assertFalse(b['passed'])
        for arm in harness.ARITHMETIC_EXTERNAL:
            self.set_result(0, arm, 1_397_685)
        report = self.report()
        self.assertEqual(report['cases']['25_80_1']['GCR']['S'], [1, 2])
        self.assertTrue(report['gate']['B']['passed'])

    def test_gate_c_exact_reduction_live_c11_and_verified_families(self):
        self.set_result(0, 'C7', 1_341_212)
        gate = self.report()['gate']
        self.assertTrue(gate['B']['passed'])
        self.assertFalse(gate['C']['hard_reduction_met'])
        self.assertFalse(gate['C']['passed'])
        self.set_result(0, 'C7', 1_341_213)
        self.set_result(0, 'C11', 1_058_853)
        self.assertFalse(self.report()['gate']['C']['passed'])
        self.set_result(0, 'C11', 1_300_000)
        for i in (6, 7):
            self.set_result(i, 'C11', 100)
        self.assertFalse(self.report()['gate']['C']['passed'])
        self.set_result(7, 'C11', 200)
        proof = self.proofs[self.slots[0, 'S']]
        with patch.dict(proof, rule_counts={'nonspec_topsum': 2, 'dual_group_spectral': 0},
                        slice_mode_counts={'cond_dual_group': 1}):
            gate = self.report()['gate']
            self.assertTrue(gate['A']['passed'])
            self.assertFalse(gate['C']['passed'])
        with patch.dict(proof, rule_counts={'cond_dual_group': 2}):
            self.assertTrue(self.report()['gate']['C']['passed'])
        with patch.dict(proof, valid=False):
            self.assertEqual(self.report()['gate']['C']['certificate_families'], ['nonspec_topsum'])


class WorkerTests(unittest.TestCase):
    key = '100_4_1'

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / self.key / 'canonical.npz'
        self.source.parent.mkdir()
        d = np.zeros((4, 4, 4), int)
        for triple in combinations(range(4), 3):
            d[triple] = 2
        np.savez(self.source, C=np.array([10, 1, 1, 1]), P=np.triu(np.ones((4, 4), int), 1),
                 D=d, W=np.array([10, 11, 12, 14]), B=np.array(33))
        self.sha = harness.digest(self.source.read_bytes())
        self.manifest, self.prior = self.root / 'manifest.json', self.root / 'prior.json'
        harness.put(self.manifest, dict(cases={self.key: self.sha}))
        harness.put(self.prior, {self.key: 16})

    def run_arm(self, arm):
        start = harness.ARMS.index(arm)
        with redirect_stdout(StringIO()):
            row, = harness.driver_main(self.manifest, self.root, start, start+1, 1).values()
        return row

    def test_real_guard_and_scip_artifacts(self):
        rows = [self.run_arm(arm) for arm in ('C7', 'C9P')]
        for row in rows:
            self.assertIsNone(row['result']['failure'])
            self.assertEqual(row['result']['outcome']['best_score'], 17)
        self.assertEqual(rows[0]['result']['warm_sha'], rows[1]['result']['warm_sha'])
        folder = self.root / 'attempts' / rows[1]['slot']
        stats = folder / 'scip_stats.txt'
        info = rows[1]['result']['outcome']['telemetry']
        self.assertEqual(info['finish_reserve'], 6.)
        self.assertEqual(info['flower']['statistics_sha256'], harness.digest(stats.read_bytes()))
        joined = harness._collect(self.manifest, self.prior)
        self.assertTrue(joined['cases'][self.key]['c9p_complete'])
        self.assertEqual(joined['gate']['decision'], 'INCOMPLETE')
        with self.assertRaisesRegex(ValueError, 'reserved'):
            self.run_arm('C9P')
        stats.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'inventory'):
            harness._collect(self.manifest, self.prior)

    def test_failed_proof_arm_keeps_null_hash(self):
        self.source.write_bytes(b'changed')
        row = self.run_arm('C7')
        self.assertIn('canonical hash', row['result']['failure'])
        self.assertIsNone(row['proof_sha256'])
        self.assertEqual(harness._collect(self.manifest, self.prior)['failed'], [row['slot']])

    def test_lazy_candidate_and_replay_cross_checks(self):
        # Stand in for the two unmerged modules while exercising the real
        # worker, proof bytes, inventory, report and offline reconciliation.
        import gzip

        def solve(*data, deadline, warm_bits, warm_score, finish_reserve, proof_path,
                  case_key, npz_sha256):
            self.assertEqual((case_key, npz_sha256), (self.key, self.sha))
            self.assertEqual((deadline, finish_reserve), (118.5, 2.5))
            self.assertEqual((warm_bits, warm_score), ([1, 1, 1, 0], 17))
            self.assertFalse(any(x.flags.writeable for x in data[:4]))
            proof = dict(schema='ckp_stage2_proof_v2', arm='S', case_key=case_key,
                         npz_sha256=npz_sha256, n=4, incumbent_bits=warm_bits,
                         incumbent_score=warm_score, per_k_bounds=[0, 10, 12, 17])
            proof_path.write_bytes(gzip.compress(harness.encode(proof)))
            return dict(arm='S', best_score=warm_score, best_bits=warm_bits,
                        certified_upper=17, certified_closed=True,
                        numerical_upper=None, numerical_closed=False,
                        status='certified', proof_file=proof_path.name,
                        telemetry=dict(per_k_bounds=proof['per_k_bounds'],
                                       final_rule_counts={'trivial_k': 4}))

        def run(cmd, folder, log):
            log.touch()
            harness.worker_main(*cmd[-5:])
            return dict(rc=0, wall_timeout=False, user=1., system=0.1, wall=1.5, maxrss_kb=12)

        with patch.object(harness, 'import_module', return_value=SimpleNamespace(solve_s=solve)) as load, \
                patch.object(harness, 'process_time', return_value=0.5), \
                patch.object(harness.guard120, 'child_limits', return_value=118.5), \
                patch.object(harness.guard120, 'run_one', run):
            row = self.run_arm('S')
            load.assert_called_once_with('ckp_stage2b.swapcert')

        name = row['slot']
        out = row['result']['outcome']
        answer = dict(_verified(out, {'trivial_k': 4}), n=4, arm='S', case_key=self.key,
                      npz_sha256=self.sha, schema='ckp_stage2_proof_v2')

        def verify(source, sha, payload):
            self.assertEqual((source, sha), (self.source, self.sha))
            self.assertEqual(payload['incumbent_bits'], out['best_bits'])
            self.assertEqual(payload['per_k_bounds'], out['telemetry']['per_k_bounds'])
            return answer

        verifier = SimpleNamespace(verify_proof_v2=verify)
        with patch.object(harness, 'import_module', return_value=verifier) as load:
            reports = harness.verify_proofs(self.manifest, self.root)
            load.assert_called_once_with('ckp_stage2b.verifier_v2')
            report = reports[name]
            self.assertTrue(report['valid'], report['error'])
            self.assertEqual(report['proof_sha256'], row['proof_sha256'])
            for field in ('incumbent_bits', 'per_k_bounds', 'rule_counts',
                          'slice_mode_counts', 'cond_slice_checks'):
                self.assertEqual(report[field], answer[field])
            evidence = self.root / 'evidence.json'
            harness.put(evidence, reports)
            joined = harness._collect(self.manifest, self.prior, evidence)
            self.assertEqual(joined['verified'][self.key], ['S'])
            for change in (dict(incumbent_bits=[1, 0, 1, 1]), dict(per_k_bounds=[0, 11, 12, 17]),
                           dict(rule_counts={'nonspec_topsum': 4}), dict(case_key='100_4_2')):
                with self.subTest(change=change), patch.dict(answer, change):
                    invalid = harness.verify_proofs(self.manifest, self.root, 'S')[name]
                    self.assertFalse(invalid['valid'])
                    self.assertIn('proof', invalid['error'])
            (self.root / 'attempts' / name / harness.PROOF_FILE).write_bytes(b'changed')
            invalid = harness.verify_proofs(self.manifest, self.root, 'S')[name]
            self.assertIn('inventory', invalid['error'])


if __name__ == '__main__':
    unittest.main()
