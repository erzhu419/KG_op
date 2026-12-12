"""Direct score MILP wiring with fake HiGHS calls only. No optimizer is launched."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import highspy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"experiments")]
import prospective_direct as dr  # noqa: E402


def fixture():
    # Both commodities use arc 0. One unit of the second demand is outsourced.
    return SimpleNamespace(n_arcs=2, n_comm=2, n_nodes=2,
                           arc_u=np.array([0, 1]), arc_v=np.array([1, 0]),
                           fixed_cost=np.array([4., 5.]), var_cost=np.array([2., 3.]),
                           arc_cap=np.array([5., 2.]), comm_o=np.array([0, 0]),
                           comm_d=np.array([1, 1]), comm_dem=np.array([3., 3.]),
                           outsource_penalty=10.)


P = [.25, .8]
# y=[1,0], x=[[3,2],[0,0]], v=[0,1], cost=24, score=log(4).
VALID = [1., 0., 3., 2., 0., 0., 0., 1., math.log(4.)]


def fake_model():
    h = Mock()
    h.getNumCol.return_value = 8
    h.getNumRow.return_value = 10
    for op in (h.addRow, h.changeColsCost, h.addCol, h.setOptionValue):
        op.return_value = highspy.HighsStatus.kOk
    h.run.return_value = highspy.HighsStatus.kWarning
    h.getModelStatus.return_value = highspy.HighsModelStatus.kTimeLimit
    h.getInfo.return_value = SimpleNamespace(primal_solution_status=2,
                                             objective_function_value=VALID[-1],
                                             mip_dual_bound=-math.inf)
    h.getSolution.return_value = SimpleNamespace(value_valid=True, col_value=VALID.copy())
    return h


def call(h, times=(0., .1, 39.81, 39.9), p=P, lower=24.):
    with patch.object(dr, "build_mcnf_highs", return_value=(h, {"n_cols": 8})), \
            patch.object(dr.time, "monotonic", side_effect=times):
        out = dr.solve(fixture(), p, lower)
    json.dumps(out, allow_nan=False)
    return out


class DirectTest(unittest.TestCase):
    def test_epigraph_and_cost_row(self):
        h = fake_model()
        result = call(h)
        self.assertTrue(result["accepted"])
        self.assertEqual((result["status"], result["idx"], result["y"], result["cost"]),
                         ("found", 4, "10", 24.))
        self.assertAlmostEqual(result["score"], math.log(4.))
        self.assertIsNone(result["raw"]["mip_dual_bound"])
        orig, a, b = [c.args for c in h.addRow.call_args_list]
        self.assertEqual(orig[1], 24.*1.01)
        np.testing.assert_array_equal(orig[3], np.arange(8))
        np.testing.assert_array_equal(orig[4], [4, 5, 2, 2, 3, 3, 10, 10])
        np.testing.assert_array_equal(h.changeColsCost.call_args.args[2], np.zeros(8))
        self.assertEqual(h.addCol.call_args.args[:2], (1., 0.))
        self.assertEqual(a[3], [0, 8])
        self.assertEqual(b[3], [1, 8])
        self.assertEqual(a[0], 0.)
        self.assertAlmostEqual(b[0], math.log(4.))
        np.testing.assert_allclose(a[4], [-math.log(3.), 1.])
        np.testing.assert_allclose(b[4], [math.log(4.), 1.])
        options = dict(c.args for c in h.setOptionValue.call_args_list)
        self.assertEqual(options["threads"], 1)
        self.assertAlmostEqual(options["time_limit"], 39.7)

    def test_strict_unpadded_mask(self):
        boundary = .4-dr.EPS_FP
        self.assertEqual(dr._index(math.nextafter(boundary, -math.inf)), 0)
        self.assertEqual(dr._index(boundary), 1)
        self.assertEqual(dr._index(6.8), 15)
        self.assertEqual(call(fake_model(), p=[.8, .25])["score"], 0.)
        h = fake_model()
        h.getSolution.return_value.col_value[-1] = 7.
        out = call(h, p=[0., .5])
        self.assertEqual((out["accepted"], out["idx"]), (True, 15))
        self.assertAlmostEqual(out["score"], math.log(999.))

    def test_deadlines(self):
        h = fake_model()
        late = call(h, times=(0., .1, 39.95, 40.001))
        self.assertEqual((late["idx"], late["score"], late["y"], late["status"]),
                         (15, None, None, "overdue"))
        self.assertEqual(late["raw"]["outcome"], "found")
        h = fake_model()
        self.assertEqual(call(h, times=(0., 39.9, 40.))["status"], "no_time")
        h.run.assert_not_called()

    def test_invalid_solutions(self):
        for pos, value, err in ((0, .9, "nonbinary"), (1, -1., "nonbinary"),
                                (2, 1., "infeasible_primal"), (3, 3., "infeasible_primal"),
                                (4, .1, "infeasible_primal"), (6, -1., "infeasible_primal"),
                                (7, math.inf, "invalid_vector"), (8, 0., "epigraph")):
            h = fake_model()
            h.getSolution.return_value.col_value[pos] = value
            result = call(h)
            self.assertIn(err, result["anomalies"])
            self.assertFalse(result["accepted"])
        self.assertEqual(call(fake_model(), lower=(24.-1e-10)/1.01)["anomalies"],
                         ["cost_cutoff"])
        h = fake_model()
        h.getSolution.return_value.value_valid = False
        self.assertFalse(call(h)["accepted"])
        h.getInfo.return_value.primal_solution_status = 0
        self.assertEqual(call(h)["status"], "no_incumbent")

    def test_bad_input_or_failed_setup(self):
        h = fake_model()
        self.assertEqual(call(h, lower=math.nan)["status"], "invalid_lref")
        with self.assertRaises(ValueError):
            call(h, p=[.2, math.nan])
        h.addCol.return_value = highspy.HighsStatus.kError
        with self.assertRaises(RuntimeError):
            call(h)
        h.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
