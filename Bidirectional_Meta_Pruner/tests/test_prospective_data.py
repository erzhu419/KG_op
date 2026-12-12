"""Synthetic clock, identity and receipt checks. No instance or solver calls."""
from collections import Counter
from itertools import permutations
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import prospective_data as d  # noqa: E402


def trace(u=100., l=100., t=2.):
    return SimpleNamespace(l_final=l, u_final=u, status="fixture", wall_sec=3.,
                           incumbent_events=[(1., u)], bound_events=[(t, l, 0)],
                           y_final=[0] * 110)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.loc = Mock()
        self.loc.witness_min_valid_gamma.return_value = .4 - 1e-9
        self.loc.export_optset_gamma_cuts.return_value = ([1] + [0]*109, [1]*110, 1)
        self.ens = object()
        self.solve = Mock(side_effect=lambda *a, **kw: trace())
        for name, kw in [
            ("_dependencies", dict(return_value=(self.loc, self.ens, self.solve))),
            ("_generate", dict(return_value=object())),
            ("_predict", dict(return_value=[.72]*110)),
        ]:
            patcher = patch.object(d, name, **kw)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_roster(self):
        self.assertEqual(Counter(d.ORDERS), Counter({x: 8 for x in permutations(d.ARMS)}))
        ref = [d._seed("ref", i) for i in range(60)]
        targets = [d._seed("target", i) for i in range(48)]
        self.assertEqual(ref, list(range(44000000, 44000060)))
        self.assertEqual(targets, list(range(44100000, 44100048)))
        self.assertEqual(len(set(ref + targets)), 108)
        for i in (-1, True, 60):
            with self.assertRaises(ValueError):
                d.instance(i)
        self.assertFalse(d.target(48, "/", {"indices": dict.fromkeys(d.ARMS, 1)})["ok"])
        for bad in (None, {}, {"direct": 2}, dict.fromkeys(d.ARMS, 16),
                    dict.fromkeys(d.ARMS, True), dict.fromkeys(d.ARMS, -1)):
            self.assertFalse(d.target(1, "/", {"indices": bad})["ok"])
        d._generate.assert_not_called()
        manifest = Path(d.__file__).with_name("study2_confirmation_v2p1_SHA256SUMS.txt")
        self.assertIn(f"{d.MODEL_SHA}  {d.protocol.MODEL}", manifest.read_text().splitlines())

    def test_reference_witness(self):
        row = d.reference(5, "/")
        self.assertTrue(row["ok"], row)
        self.assertTrue(row["verified_1pct"])
        self.assertEqual((row["y_ref"], row["p"], row["idx_wit"]), ("0"*110, [.72]*110, 1))
        self.assertGreaterEqual(row["shared_sec"], row["prediction_sec"])
        self.assertEqual(self.solve.call_args.kwargs["time_limit"], 150.)
        d.instance(5)
        self.assertEqual([x.args for x in d._generate.call_args_list], [(44000005,), (44000005,)])
        json.dumps(row, allow_nan=False)

    def test_invalid_and_missing(self):
        for u, l, valid in ((103., 100., True), (math.inf, 99., False), (100., 101., False)):
            self.solve.side_effect = [trace(u, l)]
            row = d.reference(0, "/")
            self.assertTrue(row["ok"], row)
            self.assertEqual(row["ref_valid"], valid)
            self.assertFalse(row["verified_1pct"])
            self.assertIsNone(row["witness_gamma"])
            self.assertEqual(row["idx_wit"], 15)
            json.dumps(row, allow_nan=False)
        self.loc.extract_mcnf_predecision_features.side_effect = TimeoutError("late")
        row = d.reference(1, "/")
        self.assertTrue(row["ok"], row)
        self.assertFalse(row["ref_valid"])
        self.assertIsNone(row["p"])
        self.assertEqual(row["idx_wit"], 15)

    def test_independent_clocks_even_if_identical(self):
        for idx in (3, 15):
            self.solve.reset_mock()
            self.loc.reset_mock()
            row = d.target(2, "/", {"indices": dict.fromkeys(d.ARMS, idx)})
            self.assertTrue(row["ok"], row)
            self.assertEqual(row["order"], list(d.ORDERS[2]))
            self.assertEqual(row["seed"], 44100002)
            self.assertEqual(self.loc.extract_mcnf_predecision_features.call_count, 4 if idx == 3 else 1)
            calls = [x.kwargs for x in self.solve.call_args_list]
            self.assertEqual([x["time_limit"] for x in calls], [150., 30., 30., 30.])
            self.assertEqual(len({x["arm_start_monotonic"] for x in calls}), 4)
            for arm in row["arms"].values():
                self.assertEqual(arm["score_s"], 2.)
                self.assertEqual(arm["primary_quality_label"], "GOOD")
                self.assertEqual(arm["witness_retained"], idx == 15)
                self.assertEqual(arm["mask"], ("1" if idx == 3 else ".") + "."*109)
                self.assertEqual(arm["primary_receipt"]["cert_type"],
                                 "restricted_conformal" if idx == 3 else "deterministic_global")
            json.dumps(row, allow_nan=False)

    def test_audit_and_timeout(self):
        self.solve.side_effect = [trace(), trace(110., 110.), trace(100., 100., t=30.1)]
        self.loc.extract_mcnf_predecision_features.side_effect = [
            object(), TimeoutError("late"), object(), object()]
        row = d.target(0, "/", {"indices": dict.fromkeys(d.ARMS, 2)})
        self.assertTrue(row["ok"], row)
        arms = [row["arms"][k] for k in row["order"]]
        self.assertEqual([a["primary_quality_label"] for a in arms],
                         ["UNCERTIFIED", "BAD", "UNCERTIFIED"])
        self.assertEqual([a["score_s"] for a in arms], [30.]*3)
        self.assertIsNone(arms[0]["mask"])
        self.assertIsNone(arms[2]["primary_receipt"])
        json.dumps(row, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
