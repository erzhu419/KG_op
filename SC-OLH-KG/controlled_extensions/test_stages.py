"""Synthetic metadata only. No jobs, simulation calls or historical scores."""
from dataclasses import replace
from hashlib import sha256
import unittest

from . import stages as s


class Stages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_sha = sha256(b"synthetic metadata fixture").hexdigest()
        parent = cls.run_sha
        cls.history = []
        for stage in s.ORDER:
            rows = []
            for arm, cell in s.roster():
                grid = cell.family == "OPSD_EuroGrid"
                fake = sha256(repr((arm, cell, stage)).encode()).hexdigest()
                kw = {"search": dict(search=136), "terminal": dict(slots=3),
                      "verification": dict(verification=380, certified=True, passed=(False, False, True), selected=2),
                      "truth": dict(operating=16000 if grid else 4000, law=8000 if grid else 0)}
                rows.append(s.Receipt(arm, cell, stage, parent, fake, "complete", **kw[stage]))
            cls.history.append(rows)
            parent = s.check_history(cls.run_sha, cls.history)[stage]["seal"]

    def test_caps_and_order(self):
        report = s.check_history(self.run_sha, [rows[::-1] for rows in self.history])
        self.assertEqual(report["search"]["records"], 784)
        self.assertEqual(report["search"]["search"], 106624)
        self.assertEqual(report["verification"]["verification"], 297920)
        self.assertEqual(report["truth"]["operating"] + report["truth"]["law"], 5376000)
        self.assertEqual(report["truth"]["law"], 896000)

    def test_missing_duplicate_wrong_arm_or_seed(self):
        rows = self.history[0]
        row = rows[0]
        for bad in (rows[:-1], [*rows, row], [replace(row, arm=s.c.REFERENCES[0]), *rows[1:]],
                    [replace(row, cell=replace(row.cell, audit_seed=99)), *rows[1:]]):
            with self.assertRaises(ValueError):
                s.check_history(self.run_sha, [bad])

    def test_chain_and_fees(self):
        for i, change in [(0, dict(status="failed")), (0, dict(search=135)),
                          (0, dict(operating=2000)), (1, dict(slots=4)),
                          (1, dict(verification=112)), (1, dict(parent=self.run_sha)),
                          (2, dict(verification=381)), (2, dict(certified=False, verification=112)),
                          (3, dict(law=2000)), (3, dict(operating=0))]:
            rows = self.history[i]
            with self.subTest(stage=i, change=change), self.assertRaises(ValueError):
                s.check_history(self.run_sha, [*self.history[:i], [replace(rows[0], **change), *rows[1:]]])
        # A changed output invalidates the next global stage, even if costs are identical.
        rows = self.history[0]
        with self.assertRaises(ValueError):
            s.check_history(self.run_sha, [[replace(rows[0], output=self.run_sha), *rows[1:]], self.history[1]])

    def test_abstention_and_splits(self):
        row = next(r for r in self.history[2] if r.cell.family == "OPSD_EuroGrid")
        one = replace(row, verification=112, certified=False, passed=(False,), selected=None)
        terminal = replace(self.history[1][0], slots=1)
        s._counts(one, terminal)
        audit = replace(one, stage="truth", certified=None, verification=0, operating=8000, passed=())
        s._counts(audit, one)
        with self.assertRaises(ValueError):
            s._counts(replace(audit, law=8000), one)
        with self.assertRaises(ValueError):
            s._counts(audit, row)
        primary = replace(one, certified=True, passed=(True,), selected=0)
        s._counts(primary, terminal)
        with self.assertRaises(ValueError):
            s._counts(replace(audit, law=8000, operating=16000), primary)
        with self.assertRaises(ValueError):
            s._counts(replace(audit, law=8000), row)
        guarded = replace(terminal, slots=3, guard=True)
        with self.assertRaises(ValueError):
            s._counts(primary, guarded)
        both = replace(primary, verification=240, passed=(True, True))
        s._counts(both, guarded)
        s._counts(replace(both, selected=1), guarded)
        with self.assertRaises(ValueError):
            s._counts(both, replace(guarded, guard=False))
