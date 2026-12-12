"""Deterministic wiring checks. No model, LP feature extraction or solver is run."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import postseal_external as ex  # noqa: E402


def trace(u=100., l=100.):
    return SimpleNamespace(incumbent_events=[(1., u)], bound_events=[(2., l, 0)],
                           wall_sec=3., status="fixture", l_final=l, u_final=u,
                           y_final=[0] * ex.E)


def calibration():
    rows = []
    for i in range(60):
        row = dict(stage="cal", i=i, seed=43000000+i, ok=True, **ex.PINS)
        if i >= 58:
            ex._reference(row, trace(l=0.))
            ex._calibrate(row, None, None, None, None, None)
        else:
            ex._reference(row, trace())
            row.update(witness_gamma=.5, idx_wit=1, best_idx=0, probes=[
                dict(grid_idx=0, probe_status="found", u_best=101., wall_sec=10., overdue=False)])
        rows.append(row)
    return rows


class ExternalTests(unittest.TestCase):
    def test_pins_and_roster(self):
        self.assertEqual(len(ex._links()), 76)
        manifest = ex.TOPOLOGY.with_name("study2_confirmation_v2p1_SHA256SUMS.txt")
        self.assertIn(f"{ex.MODEL_SHA}  {ex.MODEL}", manifest.read_text().splitlines())
        with patch.object(ex, "TOPOLOGY_SHA", "0" * 64), self.assertRaises(ValueError):
            ex._links()
        for stage, i, cut in (("cal", -1, None), ("target", 24, None),
                              ("cal", 4, {}), ("target", 0, None)):
            self.assertFalse(ex.run(stage, i, Path("/"), cut)["ok"])

    def test_rank_replay(self):
        rows = calibration()
        cut = ex.finalize(rows)
        ex._check_cutoff(cut)
        self.assertEqual((cut["k"], cut["gamma_opt"], cut["gamma_wit"]), (58, .4, .7))
        self.assertEqual(cut, ex.finalize(json.loads(json.dumps(rows, allow_nan=False))))
        for mutate in (lambda r: r.pop(), lambda r: r.reverse(),
                       lambda r: r[1].update(ok=False), lambda r: r[1].update(i=0),
                       lambda r: r[1].update(model_sha256="x"), lambda r: r[1].update(probes=[]),
                       lambda r: r[1].update(u_ref=102.), lambda r: r[1].update(y_ref=None),
                       lambda r: r[1]["probes"][0].update(overdue=True),
                       lambda r: r[1]["probes"][0].update(wall_sec=10.00000001, overdue=True),
                       lambda r: r[1]["probes"][0].update(u_best=101.00000001)):
            bad = deepcopy(rows)
            mutate(bad)
            with self.assertRaises(ValueError):
                ex.finalize(bad)
        with self.assertRaises(ValueError):
            ex._check_cutoff(dict(cut, gamma_opt=.7))
        rows[57] = dict(rows[58], i=57, seed=43000057)
        cut = ex.finalize(rows)
        self.assertIsNone(cut["gamma_opt"])
        self.assertIsNone(cut["gamma_wit"])

    def test_late_probe_fails_closed(self):
        row = dict(l_ref=100., idx_wit=15, best_idx=15, probes=[])
        probe = Mock(return_value=dict(feasible=True, probe_status="found", n_fix=6, wall_sec=10.01,
                                       u_best=100., l_best=99.))
        ex._search(row, probe)
        self.assertEqual([p["grid_idx"] for p in row["probes"]], [7, 11, 13, 14])
        self.assertTrue(all(p["probe_status"] == "unresolved" for p in row["probes"]))
        self.assertEqual(row["best_idx"], 15)
        self.assertEqual(ex._witness_index(.4 - 1e-9), 1)

    def test_first_proof_and_exact_quality(self):
        tr = trace()
        tr.incumbent_events = [(1., 102.)]
        self.assertIsNone(ex._first(tr, True))
        tr.incumbent_events.append((3., 100.))
        first = ex._first(tr, False)
        self.assertEqual((first["decision_time_sec"], first["incumbent_u"]), (2., 102.))
        self.assertEqual(ex._first(tr, True)["decision_time_sec"], 3.)
        row = dict(ref_valid=True, l_ref=100., u_ref=101.)
        self.assertEqual(ex._score(row, first), ("GOOD", 2.))
        self.assertEqual(ex._score(row, dict(first, incumbent_u=102.00000001)), ("AMBIGUOUS", 30.))
        self.assertEqual(ex._score(row, dict(first, incumbent_u=104.)), ("BAD", 30.))
        self.assertEqual(ex._score(dict(ref_valid=False), first), ("AMBIGUOUS", 30.))
        tr.bound_events = [(30.0000000001, 100., 0)]
        self.assertIsNone(ex._first(tr, False))

    def test_unusable_reference(self):
        for l in (0., -math.inf, 101.):
            row = {}
            ex._reference(row, trace(l=l))
            self.assertFalse(row["ref_valid"])
            self.assertFalse(row["verified_1pct"])
            json.dumps(row, allow_nan=False)
        row = {}
        placeholder = trace(u=math.inf)
        placeholder.y_final = [math.nan] * ex.E
        ex._reference(row, placeholder)
        self.assertIsNone(row["y_ref"])
        ex._reference(row, trace(l=100. + math.ulp(100.)))
        self.assertTrue(row["l_ref"] <= row["u_ref"] and row["raw_l_ref"] > row["raw_u_ref"])

    def test_shared_and_distinct_executions(self):
        empty = "." * 76
        one = "1" + "." * 75
        for i in range(6):
            for opt, wit, solves, features in [(None, None, 1, 0), (one, None, 2, 1),
                                               (one, one, 2, 1), (empty, empty, 2, 1),
                                               (one, empty, 3, 2)]:
                cut = dict(gamma_opt=None if opt is None else .4, gamma_wit=None if wit is None else .7)
                masks = {k: (v, object()) for k, v in [("opt", opt), ("wit", wit)] if v is not None}
                row = dict(i=i, cutoff=cut)
                ex._reference(row, trace())
                record = Mock(return_value=trace())
                with patch.object(ex, "_masks", return_value=masks) as prep:
                    ex._target(row, None, None, None, record)
                self.assertEqual((record.call_count, prep.call_count), (solves, features))
                self.assertEqual(set(row["arms"]), {"cold", "opt", "wit"})
                self.assertEqual(sum(a["reused_from"] is None for a in row["arms"].values()), solves)
                for arm in row["arms"].values():
                    if arm["reused_from"]:
                        self.assertEqual(arm["primary_receipt"],
                                         row["arms"][arm["reused_from"]]["primary_receipt"])
                    self.assertEqual(arm["n_fixed_binaries"], 76 - arm["mask"].count("."))
                json.dumps(row, allow_nan=False)

    def test_feature_timeout(self):
        row = dict(i=0, cutoff=dict(gamma_opt=.4, gamma_wit=.7))
        ex._reference(row, trace())
        with patch.object(ex, "_masks", side_effect=TimeoutError("late")):
            ex._target(row, None, None, None, Mock(return_value=trace()))
        self.assertEqual(row["arms"]["wit"]["status"], "feature_timeout")
        self.assertEqual(row["arms"]["opt"]["y_primary"], 30.)
        self.assertEqual(row["arms"]["cold"]["y_primary"], 2.)


if __name__ == "__main__":
    unittest.main()
