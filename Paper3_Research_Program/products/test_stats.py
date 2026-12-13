"""Three-item wiring fixture. The isolation settings are for these tests only."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pyscipopt import Model, SCIP_PARAMSETTING

from stats import stage_counts, flower_config, flower_counts, flower_report


def fixture(freq=1, scan=True, rounds=True):
    model = Model()
    model.hideOutput()
    model.setIntParam('parallel/maxnthreads', 1)
    model.setIntParam('lp/threads', 1)
    model.setPresolve(SCIP_PARAMSETTING.OFF)
    model.setHeuristics(SCIP_PARAMSETTING.OFF)
    model.setSeparating(SCIP_PARAMSETTING.OFF)
    model.setIntParam('separating/flower/freq', freq)
    model.setBoolParam('separating/flower/scanand', scan)
    model.setBoolParam('separating/flower/scanproduct', False)
    model.setIntParam('separating/flower/maxstandard', 0)
    if not rounds:
        model.setIntParam('separating/maxrounds', 0)
        model.setIntParam('separating/maxroundsroot', 0)
    # The triple cannot be selected. At the fractional point x_i = 2/3,
    # p = 1/3 and t = 2/3 satisfy the basic AND rows but violate t <= p.
    x = [model.addVar(name=f'x{i}', vtype='B') for i in range(3)]
    p = model.addVar('p', vtype='B')
    t = model.addVar('t', vtype='B')
    model.addConsAnd(x[:2], p)
    model.addConsAnd(x, t)
    model.addCons(sum(x) <= 2)
    model.setObjective(6*t, 'maximize')
    return model


class TestFlower(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'scip.json'

    def solve(self, **kwargs):
        model = fixture(**kwargs)
        config = flower_config(model)
        model.optimize()
        report = flower_report(model, config, self.path)
        self.assertEqual(report['status'], 'optimal')
        self.assertEqual(model.getObjVal(), 0)
        self.assertIsNone(report['actual_scan_count'])
        blob = self.path.read_bytes()
        self.assertEqual(sha256(blob).hexdigest(), report['statistics_sha256'])
        self.assertEqual(flower_counts(blob), report['counts'])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        return model, report

    def test_native_flower_counter(self):
        model, report = self.solve()
        self.assertTrue(report['frequency_enabled'])
        self.assertTrue(report['config']['flower']['scanand'])
        counts = report['counts']
        self.assertGreater(counts['root_calls'], 0)
        self.assertGreater(counts['cuts_found'], 0)
        self.assertGreater(counts['cuts_added_via_pool'] + counts['cuts_added_direct'], 0)
        self.assertGreater(counts['cuts_applied'], 0)
        with self.assertRaises(FileExistsError):
            flower_report(model, report['config'], self.path)

    def test_called_without_scans_configured(self):
        _, report = self.solve(scan=False)
        self.assertTrue(report['frequency_enabled'])
        self.assertFalse(report['config']['flower']['scanand'])
        self.assertFalse(report['config']['flower']['scanproduct'])
        self.assertGreater(report['counts']['calls'], 0)
        self.assertEqual(report['counts']['cuts_found'], 0)
        self.assertEqual(report['counts']['cuts_applied'], 0)

    def test_enabled_but_rounds_disabled(self):
        _, report = self.solve(rounds=False)
        self.assertTrue(report['frequency_enabled'])
        self.assertEqual(report['counts']['calls'], 0)
        self.assertEqual(report['counts']['cuts_applied'], 0)

    def test_disabled(self):
        _, report = self.solve(freq=-1)
        self.assertFalse(report['frequency_enabled'])
        self.assertTrue(report['config']['flower']['scanand'])
        self.assertEqual(report['counts']['calls'], 0)
        self.assertEqual(report['counts']['cuts_found'], 0)

    def test_incomplete_and_changed(self):
        model = fixture()
        snapshot = flower_config(model)
        with self.assertRaises(ValueError):
            flower_report(model, snapshot, self.path)
        model.setIntParam('separating/flower/freq', -1)
        model.optimize()
        with self.assertRaises(ValueError):
            flower_report(model, snapshot, self.path)
        self.assertFalse(self.path.exists())

    def test_missing_separator_only_at_pre_solving_time_limit(self):
        t = dict(status={'status':'time limit reached'},timing={},origprob={})
        blob = json.dumps(t)
        self.assertIsNone(stage_counts(blob,5,'timelimit'))
        for stage, status in ((5,'optimal'),(9,'timelimit'),(10,'optimal'),(2,'timelimit')):
            with self.assertRaises(ValueError):
                stage_counts(blob,stage,status)
        for item in ({},dict(t,separator=None),dict(t,separator={'plugins':{}}),
                     dict(t,status={'status':'optimal'})):
            with self.assertRaises(ValueError):
                stage_counts(json.dumps(item),5,'timelimit')
        self.solve()
        t = json.loads(self.path.read_bytes())
        del t['separator']['plugins']['flower']
        with self.assertRaises(ValueError):
            stage_counts(json.dumps(t),10,'optimal')

    def test_normal_stage_tables_and_status(self):
        _, report = self.solve()
        table = json.loads(self.path.read_bytes())
        limited = dict(table, status={'status': 'time limit reached'})
        self.assertEqual(stage_counts(json.dumps(limited), 9, 'timelimit'), report['counts'])
        for case, bad, status in (
                ('separator only', {'separator': table['separator']}, 'optimal'),
                ('wrong optimal', limited, 'optimal'), ('wrong limit', table, 'timelimit'),
                ('empty status', dict(table, status={}), 'optimal'),
                ('null origprob', dict(table, origprob=None), 'optimal'),
                ('array timing', dict(table, timing=[]), 'optimal')):
            with self.subTest(case=case), self.assertRaises(ValueError):
                stage_counts(json.dumps(bad), 10, status)

    def test_zero_calls_reject_activity(self):
        _, report = self.solve(rounds=False)
        row = report['counts']
        for change in (dict(domreds_found=1), dict(constraints_found=1), dict(cuts_found=1),
                       dict(cuts_added_via_pool=1), dict(cuts_added_direct=1),
                       dict(cuts_applied=1, cuts_applied_direct=1),
                       dict(cuts_found=1, cuts_applied=1, cuts_applied_via_pool=1)):
            table = {'separator': {'plugins': {'flower': dict(row, **change)}}}
            with self.subTest(change=change), self.assertRaises(ValueError):
                flower_counts(json.dumps(table))

    def test_bad_rows_and_pool_only(self):
        _, report = self.solve()
        table = json.loads(self.path.read_bytes())
        row = table['separator']['plugins']['flower']
        # Synthetic counter replay. An addition alone is not application.
        row.update(cuts_added_via_pool=1, cuts_applied=0,
                   cuts_applied_via_pool=0, cuts_applied_direct=0)
        self.assertEqual(flower_counts(json.dumps(table))['cuts_applied'], 0)
        for key, value in (('cutoffs',row['calls']+1), ('calls', False), ('cuts_found', -1), ('cuts_applied', 1),
                           ('root_calls', report['counts']['calls']+1)):
            with self.subTest(key=key):
                old, row[key] = row[key], value
                with self.assertRaises(ValueError):
                    flower_counts(json.dumps(table))
                row[key] = old
        del row['cuts_applied']
        with self.assertRaises(ValueError):
            flower_counts(json.dumps(table))
        for blob in (b'{}', b'{"separator":1,"separator":{}}', b'{"bad":NaN}', b'{'):
            with self.assertRaises(ValueError):
                flower_counts(blob)


if __name__ == '__main__':
    unittest.main()
