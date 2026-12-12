"""Tiny synthetic paired panels and receipts. No real ledgers or science jobs."""
from dataclasses import replace
import math
from pathlib import Path
from unittest.mock import Mock, patch
import unittest

from . import analysis as a
from . import worker as w
from .test_worker import POINTS, _verification, _step

c, e = a.c, a.e


def cells(family):
    return tuple(c.Cell(family, i, f"t{i}", seed, seed + 10007*i, 200+i, "fp" if family == a.FAC else "")
                 for i in (0, 1) for seed in (3, 5))


def fixture():
    rosters = {c.META: cells("small") + cells("large"), c.FAC: cells(a.FAC)}
    new, old = [], []
    for group, arms, refs in ((c.META, c.STRUCTURE, c.REFERENCES), (c.FAC, c.FALLBACK, c.FAC_REFERENCES)):
        for cell in rosters[group]:
            for arm in arms + refs:
                fac = group == c.FAC
                unit = 10. if cell.family == "large" else 1.
                anchor = 30.+unit*cell.index
                if fac:
                    loss = anchor + (2 if arm.startswith("SingleSlot") else 1 if arm in arms else 0)
                elif arm in arms:
                    loss = anchor + unit * (cell.index + (1 if cell.rep_seed == 3 else -1))
                else:
                    loss = anchor
                changes = 1 if arm in arms else None
                row = a.Observation(cell, arm, loss, anchor, .01, .01, None, 0, 112, .5,
                                    loss if fac else None, (1, 1, changes, changes, changes) if fac else None)
                (new if arm in arms else old).append(row)
    return new, old, rosters


def grid_packet():
    cell, arm = cells(a.GRID)[0], c.STRUCTURE[0]
    def request(split, hit):
        body = dict(family=cell.family, index=cell.index, task_id=cell.task_id, fingerprint="",
                    policy=POINTS[0].tolist(), split=split, seed=cell.audit_seed+(500009 if split == "verification" else 0),
                    n_eval=8000)
        key = e._sha(e._json(body))
        return dict(body, role="primary" if split == "audit" else "deployed", cache_hit=hit,
                    key=key, evaluated_key=key, source="cache" if hit else "new")
    reqs = [request("audit", True), request("verification", False)]
    keys = dict(primary=reqs[0]["key"], deployed=reqs[0]["key"], law=reqs[1]["key"],
                anchor=w.audit_request(cell, [.7, .2], "audit")["key"])
    audit = dict(mc_objective_mean=2., mc_violation_prob=.01)
    counts = dict(operating=8000, law=8000)
    fees = dict(operating=0, law=8000, search=0, verification=0)
    packet = dict(cell=cell, arm=arm, stage="truth", certified=True, selected_slot=0,
                  anchor_audit=dict(mc_objective_mean=4., mc_violation_prob=.2, request_key=keys["anchor"]),
                  primary_audit=audit.copy(), deployed_audit=audit.copy(),
                  verification_law_audit=dict(mc_objective_mean=3., mc_violation_prob=.02),
                  status_quo_loss=2., operating_viol_prob=.01, anchor_mc_obj=4., anchor_mc_viol_prob=.2,
                  primary_slot0_mc_obj=2., certified_deployed_mc_obj=2., deployed_mc_viol_prob=.01,
                  verif_law_mc_viol_prob=.02, counts=counts.copy(), fees=fees.copy(), requests=reqs, steps=[])
    meta = dict(counts=counts.copy(), fees=fees.copy(),
                audits=[dict(key=r["key"], hit=r["cache_hit"], historical=False) for r in reqs])
    decision = dict(selected=0, certified=True, verification=240, passed=(True, True))
    return packet, arm, cell, decision, counts, meta, 3., keys


class Analysis(unittest.TestCase):
    def test_task_weighting_units_families_and_telemetry(self):
        new, old, rosters = fixture()
        report = a._report(new[::-1], old[::-1], rosters)
        self.assertTrue(e._json(report))
        result = report["structure"]["contrasts"][0]
        self.assertEqual(result["tasks"], 4)
        self.assertAlmostEqual(result["mean"], 1/math.sqrt(2))
        self.assertEqual(result["right_wins_losses_ties"], [2, 0, 2])
        self.assertEqual(result["descriptive_native"]["large"]["mean"], 5.)
        self.assertIsNone(result["favored"])
        self.assertEqual(len(report["structure"]["contrasts"]), 4)
        for group in ("contrasts", "csv_sensitivity"):
            tests = report["facsize"][group]
            self.assertEqual(len(tests), 4)
            self.assertTrue(all(t["mean"] == 1 and t["favored"] is None
                                and t["inference_withheld"] and t["p_holm_4"] == 1 for t in tests))
        for branch in report["facsize"]["decomposition"].values():
            self.assertEqual((branch["s0_minus_c"], branch["max_task_error"]), (2, 0))
        self.assertEqual(report["arms"][c.FALLBACK[0]]["steps"]["changed_query"], 4)
        self.assertEqual(report["arms"][c.FALLBACK[0]]["steps"]["changed_policy"], 4)
        self.assertEqual(report["arms"][c.FALLBACK[0]]["steps"]["changed_model_key"], 4)
        self.assertIsNone(report["arms"][c.FAC_REFERENCES[0]]["steps"]["changed_policy"])
        self.assertIsNone(report["arms"][c.FAC_REFERENCES[0]]["steps"]["changed_query"])
        self.assertEqual(report["online"]["new"]["total"], len(new)*248)

    def test_incomplete_or_changed_panel_cannot_pass(self):
        new, old, rosters = fixture()
        first, others = new[0], new[1:]
        for broken in (None, new[1], replace(first, arm=c.OPTIONAL), replace(first, anchor=17.),
                       replace(first, cell=replace(first.cell, audit_seed=0)),
                       replace(first, cell=replace(first.cell, rep_seed=0)),
                       replace(first, loss=float("nan")), replace(first, verification=380),
                       replace(first, online_seconds=-1), replace(first, slot=None)):
            with self.subTest(row=broken), self.assertRaises(ValueError):
                a._report(others+([broken] if broken else []), old, rosters)
        with self.assertRaises(ValueError):
            a._report(new, old[:-1], rosters)
        single = cells("one")[::2]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            a._panel([replace(first, cell=cell) for cell in single], single, (first.arm,))

    def test_paired_t_holm_and_sign(self):
        # Shift (-1, 0, 1) by 2/sqrt(3) to give t=2 with two degrees of freedom.
        m = 2/math.sqrt(3)
        out = a._statistics([m-1, m, m+1])
        self.assertAlmostEqual(out["p_two_sided"], 1-2/math.sqrt(6))
        self.assertAlmostEqual(out["ci95"][0], m-4.30265272975/math.sqrt(3))
        self.assertEqual(a._statistics([0., 0.])["p_two_sided"], 1.)
        tests = [dict(p_two_sided=p, left="l", right="r", mean=sign)
                 for p, sign in ((.03, 1), (.01, -1), (.2, -1), (.011, 1))]
        a._holm(tests)
        self.assertEqual([t["p_holm_4"] for t in tests], [.06, .04, .2, .04])
        self.assertEqual([t["favored"] for t in tests], [None, "l", None, "r"])
        with self.assertRaises(ValueError):
            a._holm(tests[:3])

    def test_constant_and_all_tied_contrasts_keep_their_holm_slots(self):
        panels = [[5e-13]*24, [2., 2.+1e-13]*12, [0., 5e-13]*12, [-1., -2.]*12]
        tests = [dict(a._statistics(vector), left="l", right="r") for vector in panels]
        a._holm(tests)
        for item in tests[:3]:
            self.assertTrue(item["inference_withheld"])
            self.assertIsNone(item["ci95"])
            self.assertEqual((item["p_two_sided"], item["p_holm_4"], item["favored"]), (1., 1., None))
        self.assertEqual(tests[0]["right_wins_losses_ties"], [0, 0, 24])
        self.assertEqual(tests[2]["inference_withheld"], "all_ties")
        self.assertEqual(tests[3]["favored"], "l")
        self.assertEqual(tests[3]["p_holm_4"], 4*tests[3]["p_two_sided"])

    def test_anchors_and_exact_intervals(self):
        row = fixture()[0][0]
        bad_anchor = replace(row, slot=None, verification=380, loss=row.anchor, anchor_prob=.1, operating_prob=.1)
        results = a._arm([row, bad_anchor.check()])
        self.assertEqual(results["abstention_anchors"]["ci95_classes"], {"confidently_unsafe": 1})
        self.assertEqual(results["operating"]["point_above_05"], 1)
        self.assertEqual(results["deployed"]["point_above_05"], 0)
        self.assertAlmostEqual(a._risk(0., 2000)["ci95"][1], 1-.025**(1/2000))
        self.assertEqual(a._risk(.05, 2000)["classification"], "boundary_ambiguous")
        with self.assertRaises(ValueError):
            a._risk(.01001, 2000)
        with self.assertRaises(ValueError):
            replace(bad_anchor, operating_prob=.01).check()

    def test_grid_law_and_cache_billing(self):
        row = a._new(*grid_packet())
        self.assertEqual((row.operating_prob, row.law_prob, row.verification), (.01, .02, 240))
        for key, field, value in (("fees", "law", 0), ("verification_law_audit", "audit_split", "audit"),
                                  ("deployed_audit", "mc_violation_count", 800),
                                  ("primary_audit", "mc_objective_mean", 10.),
                                  ("anchor_audit", "mc_viol_ci95_lo", .9)):
            args = grid_packet()
            args[0][key][field] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                a._new(*args)
        for field, value in (("key", "a"*64), ("seed", 200), ("cache_hit", True)):
            args = grid_packet()
            args[0]["requests"][1][field] = value
            with self.assertRaises(ValueError):
                a._new(*args)
        args = grid_packet()
        args[5]["fees"]["law"] = args[0]["fees"]["law"] = 0
        with self.assertRaisesRegex(ValueError, "billing"):
            a._new(*args)

    def test_self_consistent_alien_request_rejected_against_verification(self):
        for i in (0, 1):
            args = grid_packet()
            req = args[0]["requests"][i]
            other = w.audit_request(args[2], POINTS[0] + 1e-11, req["split"])
            req.update(other, evaluated_key=other["key"])
            args[5]["audits"][i]["key"] = other["key"]
            with self.assertRaisesRegex(ValueError, "Audit identity"):
                a._new(*args)
        args = grid_packet()
        args[0]["requests"][0]["evaluated_key"] = "a"*64
        with self.assertRaisesRegex(ValueError, "Audit identity"):
            a._new(*args)

    def test_only_historical_grid_law_may_omit_objective(self):
        args = grid_packet()
        packet, meta = args[0], args[5]
        law = packet["verification_law_audit"]
        law.update(mc_objective_mean=None, objective_not_retained=True)
        with self.assertRaisesRegex(ValueError, "historical"):
            a._new(*args, historical_law=True)
        packet["requests"][-1].update(source="cache", cache_hit=True)
        packet["fees"]["law"] = meta["fees"]["law"] = 0
        meta["audits"][-1]["hit"] = True
        with self.assertRaisesRegex(ValueError, "Missing audit objective"):
            a._new(*args)
        self.assertEqual(a._new(*args, historical_law=True).law_prob, .02)
        with self.assertRaisesRegex(ValueError, "Missing audit objective"):
            a._audit(law, 8000, "audit", historical=True)
        with self.assertRaisesRegex(ValueError, "audit interval"):
            a._audit(dict(law, mc_viol_ci95_hi=.9), 8000, "verification", historical=True)
        del law["objective_not_retained"]
        with self.assertRaisesRegex(ValueError, "Missing audit objective"):
            a._new(*args, historical_law=True)

    def test_one_sealed_stream_stage_costs_and_lineage(self):
        packet, arm, cell, decision, counts, truth_meta, _, keys = grid_packet()
        store = Mock(run_sha="run", pairs=[(arm, cell)])
        store.verified_truth.return_value = [packet]
        saved = dict(arm=arm, cell=cell, stage="verification", receipt=_verification((True, True), 0, (1., 2.)),
                     counts=decision, steps=[], anchor_policy=[.7, .2], request_keys=keys)
        store._input.return_value = saved
        stages = dict(source_fit={}, search=dict(search=136), terminal={}, verification=decision, truth=counts)
        seals, meta = {}, {}
        parent = store.run_sha
        for stage, values in stages.items():
            record = dict(values, parent=parent, output=stage)
            seals[stage] = [record]
            details = truth_meta if stage == "truth" else dict(fees=e._sum([values]), reused_model=False)
            meta[stage] = e._json(dict(details, seconds=1.))
            parent = stage
        store._seal.side_effect = lambda stage, seal: seals[seal]
        store._dir.return_value = Path("stub")
        with patch.object(e, "_scheduled"), patch.object(c, "checked", side_effect=lambda path, key: meta[key]):
            rows, charges = a._completed(store, "truth")
            store.verified_truth.assert_called_once_with("truth")
            self.assertEqual(rows[0].online_seconds, 3.)
            self.assertEqual(charges["logical"]["operating"], 8000)
            self.assertEqual(charges["physical"], dict(search=136, verification=240, operating=0, law=8000))
            self.assertEqual(charges["groups"]["structure"]["physical"], charges["physical"])
            self.assertEqual(charges["groups"]["facsize"]["streams"], 0)
            store._input.assert_called_once_with("verification", 0, seals["verification"][0])
            saved["anchor_policy"] = [.7, .20000000001]
            with self.assertRaisesRegex(ValueError, "differs from verification"):
                a._completed(store, "truth")
            seals["source_fit"][0]["parent"] = "changed"
            with self.assertRaisesRegex(ValueError, "Wrong initial"):
                a._completed(store, "truth")

    def test_ultimate_audit_sources_are_disjoint(self):
        packet, _, _, _, _, meta, _, _ = grid_packet()
        within = a._reuse_sources([packet], [meta])
        self.assertEqual(within["within_batch"]["operating"], 8000)
        self.assertEqual(within["new"]["law"], 8000)
        meta["audits"][0]["historical"] = True
        old = a._reuse_sources([packet], [meta])
        self.assertEqual(old["historical"]["operating"], 8000)
        self.assertEqual(old["within_batch"]["operating"], 0)
        meta["audits"][1]["historical"] = True
        with self.assertRaisesRegex(ValueError, "billed"):
            a._reuse_sources([packet], [meta])

    def test_fallback_threshold_differs_from_changed_query(self):
        arm = c.FALLBACK[1]
        quiet = dict(_step(0), raw_max=.3, fallback=False)
        low = dict(quiet, raw_max=1e-14, fallback=True)
        duplicate = dict(low, chosen_query=3)
        same_rounded = dict(duplicate, chosen_policy_sha="b"*64)
        steps = [quiet]*56 + [low, duplicate, same_rounded, _step(1)]
        self.assertEqual(a._steps(arm, steps), (4, 4, 3, 2, 1))
        for bad in (steps[:-1], steps[1:]+[dict(quiet, chosen_query=3)],
                    steps[1:]+[dict(low, chosen_policy_sha="a"*64)],
                    steps[1:]+[dict(duplicate, chosen_model_sha="b"*64)],
                    steps[1:]+[dict(low, fallback=False)], steps[1:]+[dict(low, chosen_query=160)]):
            with self.assertRaises(ValueError):
                a._steps(arm, bad)

    def test_plan_b_precision_and_reference_join(self):
        cell, arm = cells(a.FAC)[0], c.FAC_REFERENCES[0]
        loss = 2.79800281499999
        self.assertEqual(a._cost(cell, loss), 2.798002815)
        row = dict(method_name=arm, selected_slot="", certified="False", verification_calls_used="380",
                   total_target_calls="516", search_calls_used="136", status_quo_loss="2.79800281",
                   anchor_obj="2.79800281", operating_viol_prob="0.01")
        run = dict(method_name=arm, selected_slot=None, certified=False, verification_calls_used=380,
                   total_target_calls=516, operating_viol=.01, anchor_obj=a._cost(cell, loss), anchor_viol=.01,
                   sq_loss=a._cost(cell, loss), wall_time_sec=5., safety_audit_class="abstained_not_deployed",
                   trace_summary=dict(small_score_le_1e14_steps=5, actual_tiebreak_fallback_steps=0, n_steps=60))
        item = dict(audited_runs={arm: run}, anchor_obj=run["anchor_obj"], anchor_viol=.01)
        obs = a._old(row, cell, item)
        self.assertNotEqual(obs.loss, obs.csv_loss)
        with self.assertRaises(ValueError):
            a._old(dict(row, status_quo_loss="2.79800280"), cell, item)

    def test_local_refusal_and_failed_store_before_analysis(self):
        with patch.object(e.socket, "gethostname", return_value="local"), patch.object(e, "Store") as constructor:
            with self.assertRaisesRegex(ValueError, "scheduleurm"):
                a.analyze("unused", "a"*64, "b"*64)
            constructor.assert_not_called()
        store = Mock()
        store.verified_truth.side_effect = ValueError("Failed attempt")
        with patch.object(e, "_scheduled"), patch.object(e, "Store", return_value=store), patch.object(a, "_history") as old:
            with self.assertRaisesRegex(ValueError, "Failed attempt"):
                a.analyze("unused", "a"*64, "b"*64)
            store.verified_truth.assert_called_once_with("b"*64)
            old.assert_not_called()


if __name__ == "__main__":
    unittest.main()
