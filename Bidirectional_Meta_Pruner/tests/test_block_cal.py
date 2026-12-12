"""Deterministic wiring checks using synthetic compact records and a fake clock."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
import block_cal as cal


def reference(i, b=0, initial=15):
    valid = initial is not None
    witnessed = valid and initial != 15
    p = .74 if initial == 3 else .5
    gamma = (math.log(p/(1-p))+2e-9 if initial else 0.) if witnessed else None
    y = ("0" if initial == 3 else "1")*110 if valid else None
    cost = (101. if witnessed else 103.) if valid else None
    return dict(block=b, i=i, stage="ref", seed=45000000+1000*b+i,
                ok=True, model_sha256=cal.old.MODEL_SHA, raw_l_ref=100., l_ref=100.,
                raw_u_ref=cost, u_ref=cost, ref_valid=valid, ref_status="Optimal",
                p=[p]*110, y_ref=y, verified_1pct=witnessed, witness_gamma=gamma,
                idx_wit=initial if valid else 15, wall_sec=2., shared_sec=1.5,
                ref_wall_sec=1., prediction_sec=.1,
                primal=dict(valid=valid, reason="ok" if valid else "no_solution",
                            min_flow=0., integrality_error=0., raw_violation=0., repaired_violation=0., max_violation=0., cost=cost, y=y, solver_u=cost))


class Fake:
    def __init__(self, target, dt=1.):
        self.target = target
        self.dt = dt
        self.time = 0.
        self.built = []

    def instance(self, b, j):
        self.time += .125
        self.built.append((b, j))
        return len(self.built)

    def probe(self, inst, row, mid, loc):
        self.time += self.dt
        valid = mid >= self.target and self.dt <= 10
        status = "found" if valid else "unresolved"
        cost = 101. if valid else None
        return dict(i=row["i"], grid_idx=mid, n_fix=110 if row["p"][0] == .74 and mid < 3 else 0,
                    wall_sec=self.dt, cap_sec=9.9, solver_wall_sec=self.dt,
                    overdue=self.dt > 10., feasible=valid, raw_status=status, probe_status=status,
                    u_best=cost, l_best=None, instance_token=inst,
                    solver_probe_status=status,
                    audit=dict(valid=valid, reason="overdue" if self.dt > 10. else
                               ("ok" if valid else "unresolved"), integrality_error=0., min_flow=0.,
                               cost=cost, raw_violation=0., repaired_violation=0., max_violation=0., solver_u=cost, y="1"*110 if valid else None))

    def simulate(self, b, rows):
        with patch.object(cal, "_prepare", return_value=(self.instance, self.probe, None)), \
                patch.object(cal, "perf_counter", side_effect=lambda: self.time):
            return cal.run(b, rows)


class BlockCalibration(unittest.TestCase):
    def test_interleaving_fresh_instances_and_replay(self):
        rows = [reference(i) for i in range(60)]
        rows[50] = reference(50, initial=3)
        fake = Fake(15)
        record = fake.simulate(0, rows)
        self.assertEqual(record["order"][:6], ["whole", "partial", "partial",
                                                "whole", "whole", "partial"])
        self.assertEqual(record["order"][24:], ["partial"]*168)
        self.assertEqual(fake.built.count((0, 0)), 2)
        whole, partial = [record["arms"][s] for s in cal.ACTIVE]
        self.assertEqual(whole["wall_sec"], 12+3*.125)
        self.assertEqual(partial["wall_sec"], 180+59*.125)
        self.assertEqual(whole["wall_sec"]+partial["wall_sec"], fake.time)
        self.assertEqual(record["arms"]["grid"]["wall_sec"], 0.)
        self.assertEqual([p["i"] for p in whole["trace"]], [0]*4 + [1]*4 + [2]*4)
        self.assertFalse({p["instance_token"] for p in whole["trace"]} &
                         {p["instance_token"] for p in partial["trace"]})
        expected = cal.old._search(rows,
                                   lambda r, m: fake.probe(0, r, m, None), True)
        for key in ("depth", "lo", "hi", "idx"):
            self.assertEqual(partial[key], expected[key])
        self.assertEqual([(p["i"], p["grid_idx"]) for p in partial["trace"]],
                         [(p["i"], p["grid_idx"]) for p in expected["trace"]])
        with patch.object(cal, "_prepare", side_effect=AssertionError("No live work")):
            seal = cal.finalize(0, rows, json.loads(json.dumps(record)))
            self.assertEqual(seal["reference_sha256"], cal.old._digest(rows))
            self.assertEqual(seal["calibration_sha256"], cal.old._digest(record))
            self.assertEqual(seal["probe_counts"], dict(whole=12, partial=180, grid=0))
            with self.assertRaises(ValueError):
                cal.finalize(0, rows, None)

    def test_whole_must_finish_last_record(self):
        rows = [reference(i, initial=0 if i < 56 else 3 if i < 58 else None) for i in range(60)]
        r = Fake(1).simulate(0, rows)
        seal = cal.finalize(0, rows, r)
        self.assertEqual(seal["indices"], dict(whole=1, partial=1, grid=3))
        self.assertEqual(seal["probe_counts"], dict(whole=4, partial=3, grid=0))
        self.assertEqual([p["i"] for p in r["arms"]["whole"]["trace"]], [56, 56, 57, 57])
        self.assertEqual([p["i"] for p in r["arms"]["partial"]["trace"]], [56, 57, 56])

    def test_first_arm_balance_and_deadline(self):
        for b in range(8):
            rows = [reference(i, b, 0 if i < 57 else 3) for i in range(60)]
            for elapsed in (10., 10.001):
                r = Fake(0, elapsed).simulate(b, rows)
                seal = cal.finalize(b, rows, r)
                self.assertEqual(r["order"][0], "whole" if b in (0, 4, 6, 7) else "partial")
                self.assertEqual(seal["indices"]["partial"], 0 if elapsed == 10. else 3)
                self.assertEqual(seal["indices"]["whole"], seal["indices"]["partial"])

    def test_joint_charge_includes_late_calls(self):
        rows = [reference(i, initial=15) for i in range(60)]
        result = Fake(15, 14.).simulate(0, rows)
        sealed = cal.finalize(0, rows, result)
        self.assertGreater(sealed["policy_wall_sec"]["partial"], 2470.)
        self.assertEqual(sealed["probe_counts"], dict(partial=183, whole=12, grid=0))
        self.assertLess(sum(sealed["policy_wall_sec"].values()), 4940.)

    def test_no_queries(self):
        for initial in (None, 0):
            rows = [reference(i, initial=initial) for i in range(60)]
            r = Fake(0).simulate(0, rows)
            self.assertEqual(r["order"], [])
            seal = cal.finalize(0, rows, r)
            self.assertEqual(set(seal["indices"].values()), {0 if initial == 0 else 15})

    def test_corruptions(self):
        rows = [reference(i, initial=0 if i < 57 else 3) for i in range(60)]
        record = Fake(1).simulate(0, rows)
        for edit in (lambda r, t: r["order"].pop(),
                     lambda r, t: r["indices"].update(grid=0),
                     lambda r, t: r["arms"]["grid"].update(wall_sec=.01),
                     lambda r, t: r["arms"]["whole"].update(setup_sec=4941.),
                     lambda r, t: t[0].update(turn=1),
                     lambda r, t: t[0].update(i=58),
                     lambda r, t: t[0].update(step_sec=0.),
                     lambda r, t: t[0].update(n_fix=0),
                     lambda r, t: t[0]["audit"].update(max_violation=.01),
                     lambda r, t: t[0]["audit"].update(raw_violation=.01),
                     lambda r, t: t[0]["audit"].update(integrality_error=.01),
                     lambda r, t: t[0]["audit"].update(min_flow=-.01),
                     lambda r, t: t[0]["audit"].update(y="0"*110),
                     lambda r, t: t[0]["audit"].update(cost=101.00000001),
                     lambda r, t: t.reverse(),
                     lambda r, t: t.append(t[0]),
                     lambda r, t: t.pop()):
            bad = deepcopy(record)
            edit(bad, bad["arms"]["whole"]["trace"])
            with self.assertRaises(ValueError):
                cal.finalize(0, rows, bad)
        with self.assertRaises(ValueError):
            cal.finalize(1, rows, record)
        with self.assertRaises(ValueError):
            cal.finalize(0, rows[:-1], record)


if __name__ == "__main__":
    unittest.main()
