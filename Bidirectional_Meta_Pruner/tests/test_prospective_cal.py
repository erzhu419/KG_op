"""Synthetic wiring checks. Do not import model libraries or call a solver."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
import prospective_cal as c  # noqa: E402


def row(i, valid=True, witnessed=False):
    return dict(i=i, stage="ref", seed=44000000+i, ok=True, model_sha256=c.MODEL_SHA,
                ref_valid=valid, ref_wall_sec=0., l_ref=100. if valid else None,
                u_ref=101. if witnessed else None if not valid else 103.,
                p=[.8]*110 if valid else None, y_ref="0"*110 if valid else None,
                verified_1pct=witnessed, witness_gamma=math.log(4.)+2e-9 if witnessed else None,
                idx_wit=4 if witnessed else 15)


def solve(inst, p, l_ref, limit):
    return dict(idx=0, score=0., cost=101., y="1"*110, status="found", accepted=True,
                wall_sec=0., limit_sec=limit, overdue=False)


class Fake:
    def __init__(self, outcome="unresolved", delay=0.):
        self.outcome = outcome
        self.delay = delay
        self.calls = []

    def export_optset_gamma_cuts(self, p, gamma):
        return c.GRID.index(gamma), None, 0

    def check_restricted_feasible_rcut_detailed(self, inst, lb, ub, lo, r_cut, cal_solve_cap):
        self.calls.append((inst, lb, cal_solve_cap))
        return dict(wall_sec=self.delay, feasible=self.outcome == "found",
                    probe_status=self.outcome, u_best=101., l_best=100.)


class TestProspectiveCalibration(unittest.TestCase):
    def test_partial_reversal_and_fresh_clocks(self):
        rows = [row(i) for i in range(60)]
        rows[50] = row(50, witnessed=True)
        solver = Fake()
        with patch.object(c, "_prepare", return_value=(int, solve, solver)):
            pairs = [c.paired(i, r) for i, r in enumerate(rows)]
            n = len(solver.calls)
            p = c.partial(rows)
        self.assertEqual(len(solver.calls)-n, 180)
        self.assertTrue(all(0 < z <= 9.95 for _, _, z in solver.calls))
        self.assertEqual(p["depth"], [4]*3 + [3]*47 + [0] + [3]*9)
        self.assertEqual([t["i"] for t in p["trace"][:59]], [i for i in range(60) if i != 50])
        self.assertEqual(sum(pr["order"][0] == "direct" for pr in pairs), 30)
        final = c.finalize(rows, pairs, p)
        self.assertEqual(final["indices"], dict(direct=0, full=15, partial=15))
        self.assertEqual(final, c.finalize(*json.loads(json.dumps([rows, pairs, p]))))
        self.assertEqual(final["n_full_probes"], 239)
        for field, value in (("i", 21), ("grid_idx", 8), ("probe_status", "found"), ("overdue", True)):
            bad = deepcopy(p)
            bad["trace"][0][field] = value
            with self.assertRaises(ValueError):
                c.finalize(rows, pairs, bad)
        bad = deepcopy(p)
        bad["trace"].pop()
        with self.assertRaises(ValueError):
            c.finalize(rows, pairs, bad)
        bad = deepcopy(pairs)
        bad[0]["direct"]["solve"]["cost"] = 101.00000001
        with self.assertRaises(ValueError):
            c.finalize(rows, bad, p)

    def test_no_valid_reference_no_probe(self):
        rows = [row(i, valid=False) for i in range(60)]
        with patch.object(c, "_prepare", return_value=(None, None, None)):
            pairs = [c.paired(i, r) for i, r in enumerate(rows)]
            p = c.partial(rows)
        cut = c.finalize(rows, pairs, p)
        self.assertEqual(set(cut["indices"].values()), {15})
        self.assertEqual(cut["n_full_probes"]+cut["n_partial_probes"], 0)

    def test_found_and_late(self):
        r = row(0)
        for delay, expected in ((10., 0), (10.0001, 15)):
            s = Fake("found", delay)
            with patch.object(c, "_prepare", return_value=(int, solve, s)):
                res = c.paired(0, r)["full"]
            self.assertEqual(res["idx"], expected)
            self.assertEqual([p["grid_idx"] for p in res["probes"]],
                             [7, 3, 1, 0] if expected == 0 else [7, 11, 13, 14])
            self.assertEqual(res["probes"][0]["wall_sec"], delay)
            self.assertEqual(res["probes"][0]["probe_status"], "found" if expected == 0 else "unresolved")

    def test_witness_retained_and_identity(self):
        def late(*a, **kw):
            return dict(idx=15, score=None, cost=None, y=None, status="overdue",
                        accepted=False, wall_sec=40.1, limit_sec=40., overdue=True)
        r = row(0, witnessed=True)
        with patch.object(c, "_prepare", return_value=(int, late, Fake())):
            out = c.paired(0, r)
        self.assertEqual((out["full"]["idx"], out["direct"]["idx"]), (4, 4))
        for field, val in (("seed", 44000001), ("idx_wit", 3), ("witness_gamma", math.log(4.))):
            with self.assertRaises(ValueError):
                c.paired(0, {**r, field: val})


if __name__ == "__main__":
    unittest.main()
