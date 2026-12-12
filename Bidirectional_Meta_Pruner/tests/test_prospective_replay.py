"""Verify compact records and targeted synthetic failures without an optimizer."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"replication_package"))
import verify_prospective as audit


def block(i, stage):
    return dict(i=i, stage=stage, seed=(44000000 if stage == "ref" else 44100000)+i,
                ok=True, model_sha256=audit.MODEL, raw_l_ref=100., raw_u_ref=101.,
                l_ref=100., u_ref=101., y_ref="0"*110, ref_valid=True, verified_1pct=True,
                ref_wall_sec=8., ref_status="Optimal", wall_sec=40. if stage == "target" else 12.)


def proof(t):
    first = dict(decision_time_sec=t, bound_l=100.5, incumbent_u=101.,
                 bound_scope="restricted_domain", cert_type="restricted_conformal", pred_gap=None)
    return dict(idx=0, gamma=.4, mask="0"*110, n_fixed_binaries=110, status="Optimal",
                primary_receipt=first, primary_quality_label="GOOD", score_s=t, witness_retained=True,
                wall_sec=t+1, elapsed_sec=t+2, overhead_sec=.5)


def probe(i):
    return dict(i=i, grid_idx=0, n_fix=110, wall_sec=.5, cap_sec=9.9, solver_wall_sec=.4,
                raw_status="found", probe_status="found", feasible=True, overdue=False,
                u_best=101., l_best=100.)


def solve():
    raw = dict(y="1"*110, t=0., score=0., idx=0, cost=100., cutoff=101., max_violation=0.,
               min_flow=0., setup_sec=.25, solver_limit_sec=39.55, return_sec=1.,
               model_status="kOptimal", primal_status=2, run_status="kOk", outcome="found")
    return dict(raw=raw, y=raw["y"], accepted=True, status="found", score=0., idx=0,
                cost=100., anomalies=[], overdue=False, wall_sec=1.5, limit_sec=40.)


def seal(packet):
    cut = packet["cutoff"]
    cut["reference_sha256"] = audit.digest(packet["ref"])
    cut["paired_sha256"] = audit.digest(packet["paired"])
    cut["partial_sha256"] = audit.digest(packet["partial"][0])


def make_packet():
    refs, pairs, targets, shards = [], [], [], []
    for i in range(60):
        row = block(i, "ref")
        row.update(p=[.625]*110, witness_gamma=math.log(5/3)+2e-9, idx_wit=1,
                   shared_sec=10., prediction_sec=.25)
        refs.append(row)
        order = ["direct", "full"] if i in audit.DIRECT_FIRST else ["full", "direct"]
        pairs.append(dict(i=i, seed=row["seed"], order_seed=44200000, order=order,
                          direct=dict(solve=solve(), wall_sec=2., idx=0),
                          full=dict(probes=[probe(i)], wall_sec=1., idx=0),
                          reference_sha256=audit.digest(row)))
    part = dict(i=0, idx=0, depth=[1]*58+[0]*2, lo=[0]*60, hi=[0]*58+[1]*2,
                trace=[probe(i) for i in range(58)], wall_sec=30., reference_sha256=audit.digest(refs))
    cut = dict(k=58, n_cal=60, n_full_probes=60, n_partial_probes=58,
               indices=dict.fromkeys(audit.ARMS, 0), policy_wall_sec=dict(direct=120., full=60., partial=30.))
    for i, order in enumerate(audit.ORDERS):
        row = block(i, "target")
        row.update(order=list(order), audit_sec=9., indices=cut["indices"].copy(),
                   arms=dict(direct=proof(5.), full=proof(6.), partial=proof(4.)))
        targets.append(row)
    for stage, (n, cap) in audit.LIMITS.items():
        shards.append(dict(stage=stage, start=0, end=n, workers=n, cap=cap, success=True,
                           codes=[0]*n, wall=45., hours=45.*n/3600))
    packet = dict(ref=refs, paired=pairs, target=targets, partial=[part], cutoff=cut, shards=shards)
    seal(packet)
    return packet


class ProspectiveReplay(unittest.TestCase):
    def setUp(self):
        self.p = make_packet()

    def test_sealed_packet(self):
        data = audit.verify_file()
        cal = data["calibration"]
        self.assertEqual(cal["indices"], dict(direct=11, full=9, partial=9))
        self.assertEqual(cal["direct"]["accepted_at_solver_time_limit"], 2)
        self.assertEqual((cal["direct"]["improved"], cal["full"]["improved"]), (15, 33))
        self.assertEqual(cal["posthoc"]["included"], 27)
        self.assertEqual(cal["posthoc"]["relaxed_idx"], 9)
        self.assertEqual(cal["posthoc"]["strict_vs_full"]["all"]["higher"], 18)
        self.assertEqual(cal["posthoc"]["relaxed_vs_full"]["all"]["higher"], 4)
        self.assertEqual(data["full_vs_partial"]["common_masks"], 48)
        self.assertEqual(data["full_vs_partial"]["same_grade"], 48)
        self.assertEqual(data["full_vs_partial"]["same_by_grade"]["BAD"], 1)
        self.assertEqual(data["full_vs_partial"]["same_by_grade"]["AMBIGUOUS"], 1)
        self.assertEqual(data["accounting"]["shards"], 13)
        self.assertAlmostEqual(data["accounting"]["hours"], 4.54682355603)
        for name, gap, floor in (("full", 22.031655453, 14.542870484),
                                 ("partial", 25.905365912, 18.416580943)):
            c = data["direct_minus"][name]
            self.assertAlmostEqual(c["loss"]["mean_s"], gap)
            self.assertAlmostEqual(c["zero_direct_service_floor_s"], floor)
            self.assertEqual([c["score"][k] for k in ("wins", "ties", "losses")], [40, 1, 7])

    def test_economics(self):
        data = audit.evaluate(self.p)
        self.assertEqual(data["arms"]["direct"]["loss_s"], 20.)
        self.assertEqual(data["direct_minus"]["full"]["score"]["losses"], 48)
        self.assertEqual(data["direct_minus"]["full"]["loss"]["wins"], 48)
        self.assertEqual(data["direct_minus"]["partial"]["common_masks"], 48)
        self.assertEqual(data["direct_minus"]["partial"]["loss"]["mean_s"], 2.875)
        self.assertEqual(data["accounting"]["reserved_s"], 31270)

    def test_cost_sensitivity_cannot_change_primary_rank(self):
        amount = math.ulp(101.)
        for pair in self.p["paired"][:3]:
            s = pair["direct"]["solve"]
            s["raw"].update(cost=101.+amount, outcome="invalid_witness")
            s.update(idx=15, score=None, cost=None, y=None, status="invalid_witness",
                     anomalies=["cost_cutoff"], accepted=False)
            pair["direct"]["idx"] = 1
        seal(self.p)
        with self.assertRaises(ValueError):
            audit.calibration(self.p)
        self.p["cutoff"]["indices"]["direct"] = 1
        cal = audit.calibration(self.p)
        self.assertEqual(cal["indices"]["direct"], 1)
        self.assertEqual(cal["posthoc"]["relaxed_idx"], 0)
        self.assertEqual(cal["posthoc"]["excess_in_cutoff_ulps"], [1., 1.])
        self.assertEqual(cal["posthoc"]["transitions"][0]["absolute_tolerance"], amount)
        with self.assertRaises(ValueError):
            audit.evaluate(self.p)  # Targets still use the unapproved index.

    def test_first_proof(self):
        row = self.p["target"][0]
        for first, grade in [(None, "UNCERTIFIED"), (102.5, "AMBIGUOUS"), (104., "BAD")]:
            arm = proof(5.)
            if first is None:
                arm["primary_receipt"] = None
            else:
                arm["primary_receipt"].update(incumbent_u=first, bound_l=first)
            with self.assertRaises(ValueError):
                audit.proof(row, arm, 0)
            arm.update(primary_quality_label=grade, score_s=30.)
            audit.proof(row, arm, 0)
        for key, value in (("cert_type", "deterministic_global"), ("bound_l", 98.),
                           ("decision_time_sec", 31.), ("bound_scope", "full_domain")):
            arm = proof(5.)
            arm["primary_receipt"][key] = value
            with self.assertRaises(ValueError):
                audit.proof(row, arm, 0)

    def test_strict_cutoff_and_fallback(self):
        boundary = audit.GRID[3]-1e-9
        self.assertEqual(audit.index(boundary), 4)
        self.assertEqual(audit.index(math.nextafter(boundary, 0)), 3)
        self.assertEqual(audit.index(None), 15)
        row = self.p["target"][0]
        a = proof(10.)
        a.update(idx=15, gamma=None, mask="."*110, n_fixed_binaries=0)
        with self.assertRaises(ValueError):
            audit.proof(row, a, 15)
        a["primary_receipt"].update(bound_scope="full_domain", cert_type="deterministic_global")
        audit.proof(row, a, 15)
        # At a global incumbent of 102, a lower bound of 100 suffices only on the full domain.
        a["primary_receipt"].update(incumbent_u=102., bound_l=100.)
        audit.proof(row, a, 15)
        a.update(n_fixed_binaries=1, mask="0"+"."*109, idx=0, gamma=.4)
        a["primary_receipt"].update(bound_scope="restricted_domain", cert_type="restricted_conformal")
        with self.assertRaises(ValueError):
            audit.proof(row, a, 0)

    def test_late_direct_incumbent_cannot_tighten(self):
        row, arm = self.p["ref"][0], self.p["paired"][0]["direct"]
        arm.update(idx=1, wall_sec=41.)
        arm["solve"].update(idx=15, y=None, cost=None, score=None, overdue=True,
                            status="overdue", accepted=False, wall_sec=40.1)
        audit.direct(row, arm)
        arm["idx"] = 0
        with self.assertRaises(ValueError):
            audit.direct(row, arm)

    def test_orders_shards_and_seals(self):
        for change in (
            lambda p: p["target"][0].update(seed=44000000),
            lambda p: p["target"][0]["order"].reverse(),
            lambda p: p["target"][0]["arms"]["full"].update(n_fixed_binaries=1),
            lambda p: p["shards"].append(p["shards"][1]),
            lambda p: p["shards"][2].update(hours=0.),
            lambda p: p["shards"][0].update(workers=17),
            lambda p: p["cutoff"]["policy_wall_sec"].update(full=0.),
            lambda p: p["cutoff"].update(k=59),
            lambda p: p["ref"][0].update(shared_sec=11.),
        ):
            p = deepcopy(self.p)
            change(p)
            with self.assertRaises(ValueError):
                audit.evaluate(p)

    def test_forged_trace_and_late_results(self):
        for change in (
            lambda p: p["partial"][0]["trace"][0].update(i=12),
            lambda p: p["partial"][0]["trace"][1].update(n_fix=0),
            lambda p: p["partial"][0]["trace"].pop(),
            lambda p: p["paired"][0]["order"].reverse(),
            lambda p: p["paired"][0]["full"]["probes"][0].update(overdue=True),
            lambda p: p["paired"][0]["direct"]["solve"]["raw"].update(cost=101.+1e-12),
            lambda p: p["paired"][0]["direct"]["solve"].update(overdue=True),
        ):
            p = deepcopy(self.p)
            change(p)
            seal(p)
            with self.assertRaises(ValueError):
                audit.evaluate(p)


if __name__ == "__main__":
    unittest.main()
