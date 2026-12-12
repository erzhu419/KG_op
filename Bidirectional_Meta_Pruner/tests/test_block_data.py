"""Pure wiring and tamper tests. No generated instances, model loading or solves."""
from collections import Counter
from copy import deepcopy
from itertools import permutations
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import block_data as d  # noqa: E402


def trace(u=100., l=100., t=2.):
    return SimpleNamespace(l_final=l, u_final=u, status="fixture", wall_sec=3.,
                           incumbent_events=[(1., u)], bound_events=[(t, l, 0)],
                           y_final=[0]*110 if math.isfinite(u) else None)


class BlockDataTests(unittest.TestCase):
    def setUp(self):
        self.clock = Mock()
        self.now = 0.
        self.clock.monotonic.side_effect = self.clock.perf_counter.side_effect = lambda: self.now
        self.loc = Mock()
        self.loc.witness_min_valid_gamma.return_value = math.log(.72/.28)+2e-9
        self.loc.export_optset_gamma_cuts.return_value = ([1]+[0]*109, [1]*110, 1)
        self.ens = object()
        self.service = Mock(side_effect=self.online)
        self.solve = Mock(side_effect=self.audited)
        self.ref = trace()
        self.audit = dict(valid=True, cost=100., max_violation=0., y="0"*110, reason="ok",
                          solver_u=100., min_flow=0., integrality_error=0.,
                          raw_violation=0., repaired_violation=0.)
        self.cutoff = dict(block=5, indices=dict.fromkeys(d.ARMS, 3), k=58)
        self.results = [trace(), trace(), trace()]
        self.generate = Mock(return_value=object())
        for module, name, replacement in (
            (d, "time", self.clock),
            (d.data, "time", self.clock),
            (d.data, "_dependencies", Mock(return_value=(self.loc, self.ens, self.service))),
            (d.data, "_generate", self.generate),
            (d.data, "_predict", Mock(return_value=[.72]*110)),
            (d, "_validated_solver", Mock(return_value=self.solve)),
        ):
            p = patch.object(module, name, replacement)
            p.start()
            self.addCleanup(p.stop)

    def audited(self, inst, **kwargs):
        self.now += self.ref.wall_sec
        return self.ref, self.audit

    def online(self, inst, **kwargs):
        tr = self.results.pop(0)
        self.now += tr.wall_sec
        return tr

    def test_roster(self):
        ids = set()
        for b in range(8):
            perm = list(permutations(("whole", "partial", "grid")))*8
            random.Random(45300000+b).shuffle(perm)
            self.assertEqual(d.orders(b), tuple(perm))
            self.assertEqual(sorted(Counter(perm).values()), [8]*6)
            for stage, n, first in [("ref", 60, 45000000), ("target", 48, 45100000)]:
                for i in range(n):
                    self.assertEqual(d.seed(stage, b, i), first+1000*b+i)
                    ids.add(d.seed(stage, b, i))
        self.assertEqual(len(ids), 480+384)
        for b, i in [(-1, 0), (8, 0), (True, 0), (0, True), (0, 60), (1, -1)]:
            with self.assertRaises(ValueError):
                d.instance(b, i)
        for cutoff in [dict(self.cutoff, block=6), {}, None, {"indices": self.cutoff["indices"]},
                       dict(self.cutoff, indices={"whole": 3}),
                       dict(self.cutoff, indices=dict.fromkeys(d.ARMS, True)),
                       dict(self.cutoff, indices=dict(whole=2, partial=3, grid=1))]:
            self.assertFalse(d.target(5, 0, "/", cutoff)["ok"])
        self.assertFalse(d.target(5, 48, "/", self.cutoff)["ok"])
        self.generate.assert_not_called()

    def test_verified_reference(self):
        row = d.reference(7, 59, "/")
        self.assertTrue(row["ok"], row)
        self.assertEqual(row["seed"], 45007059)
        self.assertEqual((row["y_ref"], row["idx_wit"]), ("0"*110, 2))
        self.assertEqual(self.solve.call_args.kwargs["time_limit"], 150.)
        self.assertEqual(self.solve.call_args.kwargs["arm_start_monotonic"], 0.)
        self.service.assert_not_called()
        d.instance(7, 59)
        self.assertEqual([call.args for call in self.generate.call_args_list], [(45007059,)]*2)
        d.validate_ref(7, 59, json.loads(json.dumps(row, allow_nan=False)))
        for key, bad in [("idx_wit", 0), ("witness_gamma", .5), ("i", 58), ("seed", 45000059),
                         ("model_sha256", "x"), ("verified_1pct", False), ("l_ref", 99.),
                         ("p", [1.]*110), ("prediction_sec", 300.), ("block", 0)]:
            with self.assertRaises(ValueError, msg=key):
                d.validate_ref(7, 59, dict(row, **{key: bad}))
        for key, bad in [("valid", False), ("cost", 99.), ("max_violation", .002),
                         ("solver_u", math.inf), ("integrality_error", .01), ("min_flow", -.03),
                         ("y", "1"*110), ("reason", "no")]:
            with self.assertRaises(ValueError, msg=key):
                d.validate_ref(7, 59, dict(row, primal=dict(self.audit, **{key: bad})))

        for field in ("integrality_error", "min_flow"):
            audit = self.audit.copy()
            del audit[field]
            with self.assertRaisesRegex(ValueError, "Primal tolerance"):
                d.validate_ref(7, 59, dict(row, primal=audit))

    def test_raw_and_repaired_residuals(self):
        row = d.reference(7, 59, "/")
        for raw, repaired in [(1e-8, 1e-7), (1e-7, 1e-8)]:
            audit = dict(self.audit, raw_violation=raw, repaired_violation=repaired,
                         max_violation=1e-7)
            d.validate_ref(7, 59, dict(row, primal=audit))
            for mutation in (dict(raw_violation=-1e-8), dict(repaired_violation=-1e-8),
                             dict(max_violation=1e-8), dict(raw_violation=None),
                             dict(repaired_violation=None)):
                with self.assertRaisesRegex(ValueError, "Primal residuals"):
                    d.validate_ref(7, 59, dict(row, primal=dict(audit, **mutation)))

    def test_reference_fallbacks(self):
        for lower, valid, verified in [(98., True, False), (101., False, False),
                                       (100.+math.ulp(100.), True, True)]:
            self.ref = trace(l=lower)
            row = d.reference(0, 1, "/")
            self.assertEqual((row["ref_valid"], row["verified_1pct"]), (valid, verified))
            d.validate_ref(0, 1, row)
        self.ref = trace(u=math.inf)
        self.audit.update(valid=False, reason="residual", max_violation=.01)
        row = d.reference(0, 3, "/")
        d.validate_ref(0, 3, row)
        self.assertIsNone(row["y_ref"])
        self.assertEqual(row["idx_wit"], 15)
        self.loc.extract_mcnf_predecision_features.side_effect = TimeoutError("late")
        row = d.reference(3, 1, "/")
        d.validate_ref(3, 1, row)
        self.assertIsNone(row["p"])
        self.assertEqual(row["primal"]["reason"], "reference_feature_timeout")
        self.assertEqual(row["idx_wit"], 15)

    def test_no_service_reuse(self):
        for idx in (3, 15):
            self.results = [trace(), trace(), trace()]
            self.service.reset_mock()
            self.solve.reset_mock()
            self.loc.reset_mock()
            cutoff = dict(self.cutoff, indices=dict.fromkeys(d.ARMS, idx))
            row = d.target(5, 47, "/", cutoff)
            self.assertTrue(row["ok"], row)
            d.validate_target(5, 47, json.loads(json.dumps(row, allow_nan=False)), cutoff)
            self.assertEqual(row["seed"], 45105047)
            self.assertEqual(self.solve.call_count, 1)
            calls = [call.kwargs for call in self.service.call_args_list]
            self.assertEqual([k["time_limit"] for k in calls], [30.]*3)
            self.assertEqual(len({k["arm_start_monotonic"] for k in calls}), 3)
            self.assertEqual(self.loc.extract_mcnf_predecision_features.call_count, 1 if idx == 15 else 4)
            self.assertEqual(row["order"], list(d.orders(5)[47]))
            for arm in row["arms"].values():
                self.assertEqual(arm["score_s"], 2.)
                self.assertEqual(arm["witness_retained"], idx == 15)
                self.assertEqual(arm["n_fixed_binaries"], int(idx < 15))

    def test_status_clock_is_absolute_but_receipts_stop_at_thirty(self):
        self.now = 2.**23 - self.ref.wall_sec
        late = 30. + 2.**-29
        self.assertGreater(late, 30. + 1e-9)
        t = trace(t=late)
        t.wall_sec = late
        self.results = [t, trace(), trace()]
        row = d.target(5, 0, "/", self.cutoff)
        d.validate_target(5, 0, row, self.cutoff)
        arm = row["arms"][row["order"][0]]
        self.assertEqual(arm["normal_wall_limit_sec"], late)
        self.assertIsNone(arm["primary_receipt"])
        self.assertEqual(arm["score_s"], 30.)
        for mutation in (dict(normal_wall_limit_sec=30.+1e-9),
                         dict(normal_wall_limit_sec=31.),
                         dict(normal_wall_limit_sec=None)):
            with self.assertRaises(ValueError):
                d._check_arm(row, dict(arm, **mutation), arm["idx"])
        receipt = row["arms"][row["order"][1]]["primary_receipt"]
        with self.assertRaisesRegex(ValueError, "Invalid first proof"):
            d._check_arm(row, dict(arm, primary_receipt=dict(receipt, decision_time_sec=late)),
                         arm["idx"])

    def test_exhaustion_and_rounded_limit_below_thirty(self):
        start = 2.**24 - 15. + 2.**-29
        self.now = start - self.ref.wall_sec
        tr = trace()
        tr.status = "budget_exhausted_before_solve"
        tr.wall_sec = 30.
        tr.u_final, tr.l_final = math.inf, -math.inf
        tr.incumbent_events, tr.bound_events = [], []
        self.results = [tr, trace(), trace()]
        self.service.side_effect = self._delayed
        row = d.target(5, 0, "/", self.cutoff)
        arm = row["arms"][row["order"][0]]
        self.assertEqual(arm["normal_wall_limit_sec"], 30. - 2.**-29)
        self.assertEqual(arm["wall_sec"], 30.)
        self.assertEqual(arm["score_s"], 30.)
        d.validate_target(5, 0, row, self.cutoff)
        for mutation in (dict(wall_sec=30.00001), dict(status="Optimal"),
                         dict(primary_receipt={"decision_time_sec": 30.})):
            with self.assertRaises(ValueError):
                d._check_arm(row, dict(arm, **mutation), arm["idx"])

    def _delayed(self, *args, **kw):
        self.now += .01
        return self.online(*args, **kw)

    def test_exhausted_between_export_and_solver(self):
        original = d.data._arm

        def late(*args):
            arm = original(*args)
            self.now += 27.01
            arm.update(status="budget_exhausted_before_solve", primary_receipt=None,
                       overhead_sec=30.001, wall_sec=30., elapsed_sec=30.01,
                       u_final=None, l_final=None)
            return arm

        with patch.object(d.data, "_arm", side_effect=late):
            row = d.target(5, 0, "/", self.cutoff)
        d.validate_target(5, 0, row, self.cutoff)
        arm = row["arms"]["whole"]
        self.assertEqual((arm["primary_quality_label"], arm["score_s"]), ("UNCERTIFIED", 30.))
        self.assertEqual((arm["overhead_sec"], arm["wall_sec"], arm["elapsed_sec"]),
                         (30.001, 30., 30.01))
        for mutation in (dict(status="Optimal"), dict(wall_sec=29.999), dict(elapsed_sec=30.),
                         dict(score_s=30.001), dict(primary_receipt={})):
            bad = deepcopy(row)
            bad["arms"]["whole"].update(mutation)
            with self.assertRaises(ValueError):
                d.validate_target(5, 0, bad, self.cutoff)

    def test_grades_and_timeouts(self):
        self.loc.extract_mcnf_predecision_features.side_effect = [
            object(), TimeoutError("late"), object(), object()]
        self.results = [trace(110., 110.), trace(100., 100., t=30.1)]
        row = d.target(5, 0, "/", self.cutoff)
        d.validate_target(5, 0, row, self.cutoff)
        arms = [row["arms"][k] for k in row["order"]]
        self.assertEqual([a["primary_quality_label"] for a in arms],
                         ["UNCERTIFIED", "BAD", "UNCERTIFIED"])
        self.assertEqual([a["score_s"] for a in arms], [30.]*3)
        self.assertIsNone(arms[0]["mask"])
        self.assertIsNone(arms[2]["primary_receipt"])
        self.loc.extract_mcnf_predecision_features.side_effect = TimeoutError("late")
        self.results = [trace(), trace(), trace()]
        cutoff = dict(self.cutoff, indices=dict.fromkeys(d.ARMS, 15))
        row = d.target(5, 1, "/", cutoff)
        d.validate_target(5, 1, row, cutoff)
        self.assertTrue(all(a["primary_quality_label"] == "AMBIGUOUS" and a["score_s"] == 30.
                            for a in row["arms"].values()))

    def test_guard_against_foreign_seal_or_altered_proof(self):
        row = d.target(5, 1, "/", self.cutoff)
        d.validate_target(5, 1, row, self.cutoff)
        for mutate in (lambda r: r["order"].reverse(), lambda r: r.update(block=1),
                       lambda r: r["indices"].update(grid=2), lambda r: r.update(audit_sec=0.),
                       lambda r: r["arms"]["whole"].update(mask="."*110),
                       lambda r: r["arms"]["whole"].update(mask=".1"+"."*108),
                       lambda r: r["arms"]["partial"].update(witness_retained=True),
                       lambda r: r["arms"]["partial"].update(score_s=30.),
                       lambda r: r["arms"]["grid"].update(reused_from="whole"),
                       lambda r: r["arms"]["grid"]["primary_receipt"].update(decision_time_sec=31.),
                       lambda r: r["arms"]["grid"]["primary_receipt"].update(bound_l=90.),
                       lambda r: r["arms"]["grid"]["primary_receipt"].update(bound_scope="full_domain")):
            bad = deepcopy(row)
            mutate(bad)
            with self.assertRaises(ValueError):
                d.validate_target(5, 1, bad, self.cutoff)
        with self.assertRaises(ValueError):
            d.validate_target(5, 1, row, dict(self.cutoff, k=57))


if __name__ == "__main__":
    unittest.main()
