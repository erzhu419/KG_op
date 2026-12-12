"""Deterministic wiring only. All model construction and solve calls use mocks."""
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import highspy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"experiments")]
import block_primal as bp
import prospective_cal as cal
import prospective_direct as direct
from src.baselines import conformal_early_stopping as frozen
from src.stalactite import mcnf_localization as loc


def instance():
    return SimpleNamespace(n_arcs=2, n_comm=2, n_nodes=2,
                           arc_u=np.array([0, 1]), arc_v=np.array([1, 0]),
                           fixed_cost=np.array([4., 5.]), var_cost=np.array([2., 3.]),
                           arc_cap=np.array([5., 2.]), comm_o=np.array([0, 0]),
                           comm_d=np.array([1, 1]), comm_dem=np.array([3., 3.]),
                           outsource_penalty=10.)


GOOD = [1., 0., 3., 2., 0., 0., 0., 1.]  # cost = 24


def model():
    h = Mock()
    h.getInfo.return_value = SimpleNamespace(primal_solution_status=2, mip_dual_bound=23.9,
                                             objective_function_value=23.999, mip_node_count=5)
    h.getSolution.return_value = SimpleNamespace(value_valid=True, col_value=GOOD.copy())
    h.getModelStatus.return_value = highspy.HighsModelStatus.kOptimal
    h.modelStatusToString.return_value = "Optimal"
    return h


def reference(h, elapsed=.3):
    t = time.monotonic()
    with patch.object(frozen, "build_mcnf_highs", return_value=(h, {"n_bin": 2})) as builder, \
            patch.object(bp, "time", SimpleNamespace(monotonic=lambda: t+elapsed)):
        tr, audit = bp.validated_reference(instance(), time_limit=150., arm_start_monotonic=t,
                                            mip_rel_gap=1e-4, dt=.25)
        # Capturing the model never replaces the binding in the source module.
        if frozen.build_mcnf_highs is not builder:
            raise RuntimeError("Leaked builder")
    json.dumps(audit, allow_nan=False)
    return tr, audit


def probe(h, *, elapsed=.2, lower=24., p=(.85, .15)):
    t = Mock(side_effect=[0., .01, elapsed])
    row = dict(i=0, l_ref=lower, p=p)
    with patch.object(loc, "build_mcnf_highs", return_value=(h, {"n_bin": 2})), \
            patch.object(bp, "time", SimpleNamespace(monotonic=t)):
        out = bp.probe(instance(), row, 0, loc)
    json.dumps(out, allow_nan=False)
    return out, cal._advance(row, 0, 1, out)


class BlockPrimal(unittest.TestCase):
    def test_full_column_agreement_with_direct(self):
        p = np.array([.85, .15])
        weights = np.abs(np.log(p/(1.-p)))
        for index, value in ((0, 1.), (0, .98), (0, 1.-1e-7), (2, 4.), (2, 1.),
                             (4, .01), (4, -1e-8), (6, -1.), (7, math.inf)):
            z = GOOD.copy()
            z[index] = value
            raw, other = {}, {}
            errors = direct._check(instance(), p, weights, p >= .5, 24., z+[7.], raw)
            reason = bp._check_columns(instance(), z, 24., None, other)
            self.assertEqual(reason, errors[0] if errors else "ok")
            for key in ("cost", "min_flow", "y"):
                self.assertEqual(raw.get(key), other.get(key))
            if "max_violation" in raw:
                # Direct checks the repaired balances and the raw minimum.
                self.assertEqual(raw["max_violation"],
                                 max(-raw["min_flow"], other["repaired_violation"]))
                self.assertEqual(other["max_violation"],
                                 max(other["raw_violation"], other["repaired_violation"]))

    def test_original_and_repaired_balances_must_both_pass(self):
        # A single unit routed through two parallel arcs, fixed decisions open.
        inst = instance()
        inst.n_comm = 1
        inst.comm_dem = np.array([1.])
        inst.comm_o, inst.comm_d = np.array([0]), np.array([1])
        inst.arc_u, inst.arc_v = np.array([0, 0]), np.array([1, 1])
        p = np.array([.85, .85])
        weights = np.abs(np.log(p/(1.-p)))
        for flows, raw, repaired in [
            ([.9999994, -.0000006, 0.], 1.2e-6, .6e-6),
            ([.6, .4000012, -.0000006], .6e-6, 1.2e-6),
        ]:
            z = [1., 1.] + flows
            old, new = {}, {}
            errors = direct._check(inst, p, weights, p >= .5, 30., z+[7.], old)
            self.assertEqual(errors, [] if repaired <= bp.TOL else ["infeasible_primal"])
            self.assertEqual(bp._check_columns(inst, z, 30., None, new), "infeasible_primal")
            self.assertAlmostEqual(new["raw_violation"], raw, places=14)
            self.assertAlmostEqual(new["repaired_violation"], repaired, places=14)
            self.assertEqual(new["max_violation"], max(new["raw_violation"],
                                                       new["repaired_violation"]))
            self.assertEqual(old["cost"], new["cost"])

    def test_shared_reference_and_probe_reject_hidden_violation(self):
        h = model()
        # A small negative outsourcing value hides a deficit after repair.
        h.getSolution.return_value.col_value[2] = 2.9999994
        h.getSolution.return_value.col_value[6] = -.0000006
        tr, audit = reference(h)
        out, step = probe(h)
        self.assertEqual(out["solver_probe_status"], "found")
        self.assertEqual(out["audit"], audit)
        self.assertGreater(audit["raw_violation"], bp.TOL)
        self.assertLess(audit["repaired_violation"], bp.TOL)
        self.assertEqual((tr.u_final, tr.y_final), (math.inf, None))
        self.assertEqual((out["probe_status"], step), ("unresolved", (1, 1)))

    def test_reference_reprices_checked_vector(self):
        h = model()
        tr, a = reference(h)
        h.run.assert_called_once()
        self.assertTrue(a["valid"])
        self.assertEqual((a["reason"], a["y"], a["solver_u"]), ("ok", "10", 23.999))
        self.assertEqual((tr.u_final, tr.l_final), (24., 23.9))
        np.testing.assert_array_equal(tr.y_final, [1., 0.])
        self.assertLessEqual(dict(c.args for c in h.setOptionValue.call_args_list)["time_limit"],
                             149.25)

    def test_reference_clock_and_bad_columns(self):
        for reason in ("overdue", "invalid_vector", "invalid_solution", "no_incumbent"):
            h = model()
            if reason == "invalid_vector":
                h.getSolution.return_value.col_value.pop()
            if reason == "invalid_solution":
                h.getSolution.return_value.value_valid = False
            if reason == "no_incumbent":
                h.getInfo.return_value.primal_solution_status = 0
            tr, a = reference(h, 150.001 if reason == "overdue" else .3)
            self.assertEqual((a["reason"], a["valid"]), (reason, False))
            self.assertEqual((tr.u_final, tr.y_final, tr.l_final), (math.inf, None, 23.9))

    def test_expired_clock_does_not_start_solver(self):
        with patch.object(frozen, "build_mcnf_highs") as build:
            tr, a = bp.validated_reference(instance(), arm_start_monotonic=time.monotonic()-151.)
            build.assert_not_called()
        self.assertEqual((tr.u_final, tr.y_final, a["reason"]), (math.inf, None, "overdue"))
        with patch.object(loc, "build_mcnf_highs") as build, \
                patch.object(bp, "time", SimpleNamespace(monotonic=Mock(side_effect=[0., 10., 11.]))):
            p = bp.probe(instance(), dict(i=0, l_ref=24., p=(.85, .15)), 0, loc)
            build.assert_not_called()
        self.assertEqual((p["cap_sec"], p["overdue"], p["probe_status"]), (0., True, "unresolved"))

    def test_return_window_and_closed_cutoff(self):
        tr, a = reference(model(), 149.9)
        self.assertTrue(a["valid"])
        self.assertEqual(tr.u_final, 24.)
        p, step = probe(model(), elapsed=10., lower=24./1.01)
        self.assertEqual((p["u_best"], step), (24., (0, 0)))
        p, step = probe(model(), elapsed=math.nextafter(10., math.inf))
        self.assertEqual((p["u_best"], step), (None, (1, 1)))

    def test_probe_cost_mask_and_cross_arm_consistency(self):
        h = model()
        out, step = probe(h)
        h.run.assert_called_once()
        self.assertEqual(step, (0, 0))
        self.assertEqual((out["u_best"], out["audit"]["y"]), (24., "10"))
        self.assertAlmostEqual(out["cap_sec"], 9.94)
        self.assertEqual(out["audit"], reference(model())[1])
        out, step = probe(model(), lower=(24.-1e-10)/1.01)
        self.assertEqual((out["solver_probe_status"], out["audit"]["reason"]),
                         ("found", "cost_cutoff"))
        self.assertEqual(step, (1, 1))
        out, step = probe(model(), p=(.15, .85))
        self.assertEqual((out["audit"]["reason"], out["probe_status"]), ("mask", "unresolved"))
        self.assertEqual(step, (1, 1))

    def test_probe_infeasible_late_and_excluded(self):
        h = model()
        h.getSolution.return_value.col_value[4] = .1
        out, _ = probe(h)
        self.assertEqual(out["audit"]["reason"], "infeasible_primal")
        out, step = probe(model(), elapsed=10.001)
        self.assertEqual((out["probe_status"], out["overdue"], out["u_best"]),
                         ("unresolved", True, None))
        self.assertEqual(step, (1, 1))
        h = model()
        h.getInfo.return_value.primal_solution_status = 0
        h.getInfo.return_value.mip_dual_bound = 25.
        out, step = probe(h)
        self.assertEqual((out["probe_status"], out["l_best"]), ("proven_excluded", 25.))
        self.assertEqual(step, (1, 1))
        out, _ = probe(h, elapsed=11.)
        self.assertEqual((out["probe_status"], out["l_best"]), ("unresolved", None))


if __name__ == "__main__":
    unittest.main()
