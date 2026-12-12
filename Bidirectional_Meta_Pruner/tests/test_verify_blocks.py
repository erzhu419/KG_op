"""Small deterministic fixtures for the standalone block verifier. No solver or files."""
from copy import deepcopy
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import permutations
import json
import math
import random
import unittest
from unittest.mock import patch

from replication_package import verify_blocks as v


def audit(y="1"*110):
    return dict(valid=True, reason="ok", y=y, cost=101., solver_u=101.,
                raw_violation=1e-8, repaired_violation=2e-8, max_violation=2e-8,
                min_flow=-1e-8, integrality_error=1e-9)


def missing(reason="no_incumbent"):
    return dict(valid=False, reason=reason, y=None, cost=None, solver_u=None,
                raw_violation=None, repaired_violation=None, max_violation=None,
                min_flow=None, integrality_error=None)


def ref(b, i):
    y = ("1" if i < 56 else "0")*110 if i < 58 else None
    cost = None if y is None else 101.
    gamma = (0. if i < 56 else math.log(.74/.26)+2e-9) if i < 58 else None
    return dict(stage="ref", block=b, i=i, ok=True, seed=45000000+1000*b+i, model_sha256=v.MODEL,
                p=[.74]*110, idx_wit=0 if i < 56 else 3 if i < 58 else 15, witness_gamma=gamma,
                raw_l_ref=100., raw_u_ref=cost, l_ref=100., u_ref=cost, y_ref=y,
                verified_1pct=i < 58, ref_valid=i < 58, primal=audit(y) if i < 58 else missing(),
                ref_wall_sec=1., prediction_sec=.1, shared_sec=1.5, wall_sec=2., ref_status="mock")


def cal(b, rows):
    # Whole must finish record 57. Partial stops on record 56, its third query.
    steps = {"whole": [(56, 1), (56, 0), (57, 1), (57, 0)],
             "partial": [(56, 1), (57, 1), (56, 0)], "grid": []}
    # Paired steps 0, 1, 2 are reversed on odd steps. Whole survives alone.
    order = list("wppwwpw" if b in (0, 4, 6, 7) else "pwwppww")
    order = ["whole" if c == "w" else "partial" for c in order]
    arms = {}
    for k, queries in steps.items():
        turns = [i for i, x in enumerate(order) if k == x]
        trace = []
        for turn, (i, mid) in zip(turns, queries):
            late = not mid and i == 56
            status = "found" if mid else "unresolved" if late else "proven_excluded"
            a = audit() if mid else dict(audit(), valid=False, reason="overdue") if late else missing()
            trace.append(dict(arm=k, i=i, turn=turn, grid_idx=mid, n_fix=110,
                              cap_sec=9.94, wall_sec=10.01 if late else 10., solver_wall_sec=9.99,
                              step_sec=10.25, solver_probe_status="found" if late else status,
                              overdue=late, feasible=bool(mid), raw_status=status,
                              probe_status=status, u_best=101. if mid else None, l_best=None,
                              audit=a))
        pre = [0]*56
        grid = k == "grid"
        arms[k] = dict(idx=3 if grid else 1, trace=trace, setup_sec=0. if grid else .25,
                       wall_sec=0. if grid else .25+10.25*len(trace),
                       lo=pre+{"grid": [0, 0], "partial": [1, 0], "whole": [1, 1]}[k]+[15]*2,
                       hi=pre+([3, 3] if grid else [1, 1])+[15]*2,
                       depth=pre+{"grid": [0, 0], "partial": [2, 1], "whole": [2, 2]}[k]+[0]*2)
    indices = dict(whole=1, partial=1, grid=3)
    record = dict(block=b, reference_sha256=v.digest(rows), order_seed=45200000, first=order[0],
                  order=order, indices=indices, arms=arms)
    seal = dict(block=b, reference_sha256=v.digest(rows), calibration_sha256=v.digest(record),
                indices=indices, k=58, n_cal=60, probe_counts=dict(whole=4, partial=3, grid=0),
                policy_wall_sec=dict(whole=41.25, partial=31., grid=0.))
    return record, seal


def run(idx, t):
    grid = idx == 3
    proof = dict(decision_time_sec=t, pred_gap=None, incumbent_u=102., bound_l=100. if grid else 101.,
                 bound_scope="full_domain" if grid else "restricted_domain",
                 cert_type="deterministic_global" if grid else "restricted_conformal")
    return dict(idx=idx, gamma=v.GRID[idx], mask=("." if grid else "1")*110,
                n_fixed_binaries=0 if grid else 110, status="mock", primary_receipt=proof,
                score_s=t, primary_quality_label="GOOD", overhead_sec=.2, wall_sec=10.,
                normal_wall_limit_sec=30.+1e-9, elapsed_sec=10.25,
                l_final=proof["bound_l"], u_final=102., witness_retained=True)


def packet():
    refs, streams, blocks, tests = [], [], [], []
    for b in range(8):
        rows = [ref(b, i) for i in range(60)]
        record, seal = cal(b, rows)
        refs.extend(rows)
        streams.append(record)
        blocks.append(seal)
        orders = list(permutations(("whole", "partial", "grid")))*8
        random.Random(45300000+b).shuffle(orders)
        for i, order in enumerate(orders):
            row = ref(b, i)
            for k in ("p", "idx_wit", "shared_sec", "prediction_sec", "witness_gamma"):
                del row[k]
            row.update(stage="target", seed=45100000+1000*b+i, order=list(order),
                       cutoff_sha256=v.digest(seal), indices=seal["indices"].copy(), audit_sec=2.,
                       wall_sec=33., arms=dict(whole=run(1, 8.), partial=run(1, 8.), grid=run(3, 9.)))
            tests.append(row)
    shards = [dict(stage=k, start=0, end=n, workers=8, wall=wall, cap=n//8*cost,
                   success=True, codes=[0]*n)
              for k, n, cost, wall in (("ref", 480, 170, 200.), ("cal", 8, 4940, 100.),
                                       ("target", 384, 265, 1800.))]
    return dict(refs=refs, cal=streams, targets=tests, seals=dict(stage="cal", blocks=blocks),
                shards=shards)


class VerifyBlocks(unittest.TestCase):
    def test_presolve_exhaustion_at_rounded_limit(self):
        row = packet()["targets"][0]
        arm = row["arms"]["whole"]
        arm.update(normal_wall_limit_sec=30.-2.**-29, wall_sec=30., elapsed_sec=30.01,
                   primary_receipt=None, primary_quality_label="UNCERTIFIED", score_s=30.,
                   status=v.EXHAUSTED, l_final=None, u_final=None)
        v.service(row, arm, arm["idx"])
        for change in (dict(status="Optimal"), dict(wall_sec=30.001)):
            self.assertRaises(ValueError, v.service, row, dict(arm, **change), arm["idx"])

    def test_price_envelope_ties_and_interior(self):
        f = Fraction
        a = [(f(1), f(-1)), (f(-1), f(1)), (f(0), f(0))]
        b = [(f(-1), f(2)), (f(-2), f(1)), (f(-1), f(0))]
        result = v.price_envelope({"a": a, "b": b})
        self.assertEqual(result["at_full"], {"a": 0, "b": 1, "simultaneous": 0})
        self.assertEqual(result["max_strict_wins"], {"a": 1, "b": 2, "simultaneous": 1})
        # A narrow open interval gives a strict win on both. A tie never does.
        delta = f(1, 2**70)
        result = v.price_envelope({"a": a[:1], "b": [(delta-1, f(1))]})
        self.assertEqual(result["max_strict_wins"]["simultaneous"], 1)
        self.assertEqual(result["at_full"]["simultaneous"], 0)

    def test_frozen_bad_severity_and_counts(self):
        result = v.verify_file(include_diagnostics=True)
        self.assertFalse(result["joint_repeatable_saving"])
        self.assertEqual([result["contrasts"][k]["wins"] for k in ("whole", "grid")], [4, 3])
        d = result["diagnostics"]
        self.assertEqual(len(d["posthoc_bad_claims"]), 1)
        prices = d["posthoc_common_price"]
        self.assertEqual(prices["max_strict_wins"], {"whole": 5, "grid": 5, "simultaneous": 4})
        self.assertEqual(prices["max_strict_wins"], prices["at_one_percent"])
        self.assertEqual(prices["at_full"], {"whole": 4, "grid": 3, "simultaneous": 3})
        diagnostic = d["posthoc_index_sensitivity"]
        self.assertEqual(diagnostic["blocks"], [0, 2, 4])
        self.assertEqual([x["hypothetical_index"] for x in diagnostic["rows"]], [11, 5, 12, 6, 2])
        self.assertEqual(diagnostic["hypothetical_initial_grid"], [12, 11, 15, 12, 15, 15, 15, 12])
        self.assertEqual(diagnostic["strict_win_ceiling_holding_other_blocks_fixed"],
                         {"whole": 7, "grid": 6})
        bad = d["posthoc_bad_claims"][0]
        self.assertEqual((bad["block"], bad["i"]), (1, 37))
        self.assertEqual(bad["lower"], bad["upper"])
        for k, arm in bad["arms"].items():
            self.assertEqual(arm["conflict_indices"], [79, 94])
            self.assertTrue(arm["exceeds_2pct_even_at_lower"])
            self.assertEqual(arm["score"], 30.)
            self.assertEqual(arm["scope"], "restricted_domain")
            self.assertEqual(arm["extra_fixed"], 0 if k == "grid" else 5)
            self.assertEqual(round(arm["excess_pct_over_ref_upper"], 2),
                             3.84 if k == "grid" else 125.75)
            if k != "grid":
                self.assertGreater(arm["lower_over_grid_upper"], 2.15)
        self.assertEqual([sum(x[k] for x in d["posthoc_no_hit_counts"])
                          for k in ("whole_calls", "partial_calls")], [40, 79])

    def test_full_replay_and_digest(self):
        raw = gzip.compress(json.dumps(packet()).encode(), mtime=0)
        with patch.object(v.Path, "read_bytes", return_value=raw):
            with patch.object(v, "PACKET_SHA", "PENDING"):
                self.assertRaises(ValueError, v.verify_file)
            with patch.object(v, "PACKET_SHA", sha256(raw).hexdigest()):
                result = v.verify_file()
        self.assertEqual(result["accounting"]["reserved_s"], 222880)
        self.assertAlmostEqual(result["accounting"]["hours"], 2100*8/3600)
        self.assertTrue(result["joint_repeatable_saving"])
        self.assertEqual(result["contrasts"]["whole"]["values_s"], [10.25/48]*8)
        self.assertEqual(result["contrasts"]["grid"]["values_s"], [17/48]*8)
        grid = result["blocks"][0]["arms"]["grid"]
        self.assertEqual((grid["loss_s"], grid["calls"], grid["quality"]), (9+90/48, 0, {"GOOD": 48}))

    def test_order_and_bindings(self):
        data = packet()
        data["refs"][0], data["refs"][1] = data["refs"][1], data["refs"][0]
        self.assertRaisesRegex(ValueError, "identity", v.verify, data)
        data["refs"][0], data["refs"][1] = data["refs"][1], data["refs"][0]
        data["seals"]["blocks"][0]["k"] = 57
        self.assertRaisesRegex(ValueError, "seals", v.verify, data)
        data["seals"]["blocks"][0]["k"] = 58
        tests = data["targets"][:48]
        for change in (dict(cutoff_sha256="wrong"), dict(order=tests[0]["order"][::-1]),
                       dict(wall_sec=31.)):
            self.assertRaises(ValueError, v.targets, 0, [dict(tests[0], **change)]+tests[1:],
                              data["seals"]["blocks"][0])
        tests[0]["arms"]["partial"]["mask"] = "0"*110
        tests[0]["arms"]["partial"]["witness_retained"] = False
        self.assertRaisesRegex(ValueError, "masks", v.targets, 0, tests, data["seals"]["blocks"][0])
        data["targets"].pop()
        self.assertRaisesRegex(ValueError, "complete", v.verify, data)

    def test_queries_stops_and_interleaving(self):
        refs = [ref(0, i) for i in range(60)]
        record, _ = cal(0, refs)
        for edit in (lambda a, p: p.update(turn=1), lambda a, p: p.update(i=57),
                     lambda a, p: p.update(n_fix=0), lambda a, p: p.update(step_sec=0.),
                     lambda a, p: p.update(overdue=True), lambda a, p: p.update(cap_sec=9.951),
                     lambda a, p: p["audit"].update(y="0"*110),
                     lambda a, p: p["audit"].update(raw_violation=.002),
                     lambda a, p: a["whole"]["trace"].pop(),
                     lambda a, p: a["partial"]["trace"].append(p),
                     lambda a, p: a["grid"].update(setup_sec=.1, wall_sec=.1),
                     lambda a, p: a["partial"].update(wall_sec=30.),
                     lambda a, p: a["whole"]["trace"][1].update(l_best=100.)):
            bad = deepcopy(record)
            arms = bad["arms"]
            edit(arms, arms["whole"]["trace"][0])
            self.assertRaises(ValueError, v.calibration, 0, refs, bad)

    def test_reference_deadlines_and_bracket(self):
        row = ref(0, 0)
        lo = math.nextafter(101., math.inf)
        row.update(raw_l_ref=lo, l_ref=101., u_ref=lo, ref_wall_sec=150.,
                   shared_sec=151., wall_sec=152.)
        v.reference(row, 0, 0, "ref")
        row["ref_wall_sec"] = 150.001
        self.assertRaises(ValueError, v.reference, row, 0, 0, "ref")
        row.update(raw_u_ref=None, y_ref=None, l_ref=lo, u_ref=None, idx_wit=15,
                   verified_1pct=False, ref_valid=False, witness_gamma=None,
                   primal=dict(audit(), valid=False, reason="overdue"))
        v.reference(row, 0, 0, "ref")
        row.update(raw_l_ref=None, l_ref=None, p=None, ref_status="reference_feature_timeout",
                   primal=dict(valid=False, reason="reference_feature_timeout", y=None,
                               solver_u=None, cost=None, max_violation=None))
        v.reference(row, 0, 0, "ref")

    def test_no_outward_rounding_and_both_residuals(self):
        self.assertTrue(v.primal(audit(), False, cutoff=101.))
        for bad in (dict(cost=math.nextafter(101., math.inf)), dict(integrality_error=.0001),
                    dict(raw_violation=.002, max_violation=.002), dict(min_flow=-1e-7),
                    dict(repaired_violation=.002, max_violation=.002)):
            self.assertRaises(ValueError, v.primal, dict(audit(), **bad), False, None, 101.)

    def test_service_and_exhaustion(self):
        row = ref(0, 0)
        arm = run(1, 8.)
        for change in (dict(bound_l=100.), dict(bound_scope="full_domain"),
                       dict(decision_time_sec=10.01), dict(decision_time_sec=.1)):
            claim = dict(arm["primary_receipt"], **change)
            self.assertRaises(ValueError, v.service, row, dict(arm, primary_receipt=claim), 1)
        for u, label in ((103., "AMBIGUOUS"), (104., "BAD")):
            claim = dict(arm["primary_receipt"], incumbent_u=u, bound_l=u)
            v.service(row, dict(arm, primary_receipt=claim, primary_quality_label=label,
                                score_s=30., l_final=u, u_final=u), 1)
        exhausted = dict(arm, status=v.EXHAUSTED, wall_sec=30., overhead_sec=30.001,
                         elapsed_sec=30.02, primary_receipt=None, u_final=None, l_final=None,
                         score_s=30., primary_quality_label="UNCERTIFIED")
        self.assertEqual(v.service(row, exhausted, 1), 30.02)
        for bad in (dict(wall_sec=29.99), dict(score_s=30.01), dict(elapsed_sec=30.),
                    dict(status=v.RESTORED), dict(primary_receipt=arm["primary_receipt"])):
            self.assertRaises(ValueError, v.service, row, dict(exhausted, **bad), 1)
        timeout = dict(exhausted, status="feature_timeout", wall_sec=30.02, overhead_sec=30.02,
                       normal_wall_limit_sec=None, mask=None, n_fixed_binaries=None,
                       witness_retained=None)
        v.service(row, timeout, 1)
        self.assertRaises(ValueError, v.service, row, dict(timeout, normal_wall_limit_sec=30.), 1)
        claim = dict(arm["primary_receipt"], decision_time_sec=30.)
        restored = dict(arm, wall_sec=30.2, elapsed_sec=30.3, status=v.RESTORED,
                        primary_receipt=claim, score_s=30.)
        v.service(row, restored, 1)
        claim["decision_time_sec"] = math.nextafter(30., math.inf)
        self.assertRaises(ValueError, v.service, row, restored, 1)

    def test_absolute_clock_rounding(self):
        origin = float(2**23)
        limit = ((origin + 30.) + 1e-9) - origin
        self.assertGreater(limit, 30.+1e-9)
        row = ref(0, 0)
        arm = dict(run(1, 30.), normal_wall_limit_sec=limit, wall_sec=limit, elapsed_sec=30.05)
        v.service(row, arm, 1)
        late = dict(arm, wall_sec=math.nextafter(limit, math.inf))
        self.assertRaises(ValueError, v.service, row, late, 1)
        v.service(row, dict(late, status=v.RESTORED), 1)
        for bad in (None, -1., True, math.inf, math.nan, 30.+2e-6, 30.-2e-6):
            self.assertRaises(ValueError, v.service, row,
                              dict(arm, normal_wall_limit_sec=bad, status=v.RESTORED), 1)
        arm["primary_receipt"]["decision_time_sec"] = limit
        arm["score_s"] = limit
        self.assertRaisesRegex(ValueError, "First receipt clock", v.service, row, arm, 1)

    def test_accounting(self):
        data = packet()
        shards = data["shards"]
        for bad in (dict(workers=7), dict(wall=50.), dict(cap=1), dict(success=False),
                    dict(codes=[0]*479+[124])):
            self.assertRaises(ValueError, v.accounting,
                              dict(data, shards=[dict(shards[0], **bad)]+shards[1:]))
        for changed in (shards[1:], shards+[shards[1]]):
            self.assertRaises(ValueError, v.accounting, dict(data, shards=changed))

    def test_exact_signs_and_joint_criterion(self):
        self.assertFalse(v.contrast([1.]*7+[-7.])["passes"])
        self.assertFalse(v.contrast([1.]*6+[0., 0.])["passes"])
        self.assertTrue(v.contrast([1.]*6+[Fraction(1, 2**80), -6.])["passes"])
        self.assertEqual(v.contrast([1.]*7+[0.])["upper_tail"], 9/256)
        data = packet()
        for row in data["targets"][:96]:
            row["arms"]["grid"] = run(3, 8.)
        result = v.verify(data)
        self.assertFalse(result["joint_repeatable_saving"])
        self.assertTrue(result["contrasts"]["whole"]["passes"])
        self.assertEqual(result["contrasts"]["grid"]["wins"], 6)


if __name__ == "__main__":
    unittest.main()
