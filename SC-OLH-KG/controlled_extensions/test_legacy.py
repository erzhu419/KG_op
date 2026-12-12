"""Synthetic server receipts only. No task construction or historical panel reads."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from . import contract as c, historical, legacy as h


GRID = c.Cell(h.GRID, 2, "market", 21, 20035, 110)
DES = replace(GRID, family=historical.DES[0], task_id="inventory")
ANCHOR = 2.012345678901234
LOSS = 1.2345678901234567


def _identity(cell):
    return dict(family=cell.family, target_task_idx=cell.index, rep_seed=cell.rep_seed)


def _deployed(x=.1):
    return dict(deployed_policy=[x], certified=True, selected_slot=0)


def _outcome():
    return dict(certified=True, status_quo_loss=LOSS, operating_viol_prob=.01, verif_pool_viol_prob=.02)


class Legacy(TestCase):
    def setUp(self):
        self.index = historical.Index()
        self.index.files["paid"] = "a"*64
        for cell in (GRID, DES):
            self.index.anchor(cell, ANCHOR, .05, [.9])

    def value(self, cell, x=.1, split="audit"):
        key = h.audit_request(cell, [x], split)["key"]
        return self.index.records[key]["value"]

    def test_rev7_decision_and_rounded_gate_projection(self):
        first = dict(_deployed(), job_id="one", task_id=GRID.task_id, truth_used=False,
                     method_name="test", selected_role="winner", execution_code_sha256=c.SEALED)
        last = dict(_outcome(), job_id="two", sv_job_id="one", task_id=GRID.task_id, truth_used=True,
                    method_name="test", selected_role="winner", selected_slot=0)
        csv = {k: str(v) for k, v in last.items()}
        h._rev7(self.index, GRID, first, last, csv, "paid")
        self.assertEqual(self.value(GRID)["mc_objective_mean"], LOSS)
        self.assertEqual(self.value(GRID, split="verification")["mc_violation_prob"], .02)
        controls = {str(i): _deployed(.2 + i/10) for i in range(4)}
        first.update(method_name=h.GATES, extra_info={"gate_designs": controls})
        last.update(method_name=h.GATES, gate_audits={k: _outcome() for k in controls})
        compact = h._projection(last, 7)
        h._rev7(self.index, GRID, first, last, compact, "paid")
        self.assertEqual(self.value(GRID, .2)["mc_objective_mean"], LOSS)
        self.assertEqual(len(self.index.records), 10)
        last["gate_audits"]["1"]["operating_viol_prob"] = .11
        with self.assertRaises(ValueError):
            h._rev7(self.index, GRID, first, last, compact, "paid")

    def test_rev7_oracles_are_outside_the_policy_items(self):
        compact = dict(execution_code_sha256=c.SEALED, gate_sensitivity=[])
        jobs = [dict(execution_code_sha256=c.SEALED, jobs=group)
                for group in ([], [dict(kind="oracle")])]
        with (patch.object(h, "_pinned", side_effect=[compact, *jobs]),
              patch.object(h, "_ledger", return_value=[]), patch.object(self.index, "read") as read):
            h._panels(self.index, {}, 7)
            read.assert_not_called()

    def test_rev8_join_requires_both_stages(self):
        fields = _identity(GRID)
        first = dict(fields, job_id="one", seed=GRID.seed, truth_used=False,
                     **{arm: _deployed() for arm in h.REPLAYS})
        last = dict(fields, job_id="two", truth_used=True, anchor_obj=ANCHOR, anchor_viol_prob=.05,
                    **{arm: _outcome() for arm in h.REPLAYS})
        compact = dict(execution_code_sha256=c.SEALED, cell_audits=[last])
        jobs = [dict(execution_code_sha256=c.SEALED, jobs=[j]) for j in
                (dict(fields, job_id="one"), dict(job_id="two", replay_job_id="one", kind="cell_audit"))]
        jobs[1]["jobs"].append(dict(kind="confirm72_definitive"))
        src = (h.R8 / "stage2/items/two.json").relative_to(h.ART).as_posix()
        self.index.files[src] = "b"*64
        with (patch.object(h, "_pinned", side_effect=[compact, *jobs]*2),
              patch.object(self.index, "read", side_effect=[first, last, dict(first, seed=1), last])):
            h._panels(self.index, {h._key(fields): GRID}, 8)
            self.assertEqual(len(self.index.records), 2)
            with self.assertRaises(ValueError):
                h._panels(self.index, {h._key(fields): GRID}, 8)

    def test_baselines_both_laws_and_wrong_identity(self):
        ident = dict(idx=4, cell_id=f"{GRID.family}_t02_s21_one", arm="one", certified=True)
        search = dict(ident, search_calls=136, verif_seed=GRID.seed+200_007, shortlist=[["candidate", [.1]]], K=253)
        decision = dict(ident, verification_calls=253, deployed_policy=[.1])
        audit = dict(ident, status_quo_loss=LOSS, deployed_mc_obj=LOSS, deployed_mc_viol_prob=.01,
                     verif_law_viol_prob=.02, safety_audit_class="confidently_safe", audit_calls=8000)
        row = dict(audit, task_id=GRID.task_id, certified="True", total_calls="389", K="253")
        h._baseline(self.index, GRID, 4, row, search, decision, audit, "paid")
        self.assertTrue(self.value(GRID, split="verification")["objective_not_retained"])
        for change in (dict(audit_seed=0), dict(verif_law_audit_calls=0), dict(audit_split="verification")):
            with self.assertRaises(ValueError):
                h._baseline(self.index, GRID, 4, row, search, decision, dict(audit, **change), "paid")
        for bad in (dict(decision, idx=0), dict(decision, deployed_policy=None), dict(decision, cell_id="x"),
                    dict(decision, deployed_policy=[.2])):
            with self.assertRaises(ValueError):
                h._baseline(self.index, GRID, 4, row, search, bad, audit, "paid")
        del row["K"]
        row.update(selected_slot="1", selected_role="candidate")
        search["shortlist"].insert(0, ["other", [.3]])
        decision.update(selected_slot=1, selected_role="candidate")
        h._baseline(self.index, GRID, 4, row, search, decision, audit, "paid")
        with self.assertRaises(ValueError):
            h._baseline(self.index, GRID, 4, row, dict(search, verif_seed=1), decision, audit, "paid")

    def test_abstention_does_not_create_a_paid_policy(self):
        x = dict(deployed_policy=None, certified=False)
        audit = dict(status_quo_loss=ANCHOR, operating_viol_prob=.05,
                     certified=False, verif_pool_viol_prob=None)
        h._deployment(self.index, DES, x, audit, "paid")
        self.assertFalse(self.index.records)
        with self.assertRaises(ValueError):
            h._deployment(self.index, DES, x, dict(audit, status_quo_loss=0.), "paid")

    def test_round14_reuse_keeps_full_precision(self):
        def submit(loss, origin, decision, law_draws=None):
            op, vl = 8000 if origin == "fresh" else 0, 8000 if origin in ("fresh", "original anchor") else 0
            data = dict(attempted=dict(search=0, audit=0, verification=0), audit_source=origin, anchor_obj=h._projection(ANCHOR, 12), anchor_viol=.05,
                        audit_seed=GRID.audit_seed, audit_samples_per_policy=8000, sq_loss=loss,
                        operating_viol=.05, verif_viol=.02)
            row = dict(originally_metered_audit="0", originally_metered_verification_law_audit="0",
                       new_audit_calls=str(op), new_verification_law_audit_calls=str(vl if law_draws is None else law_draws),
                       certified="True", scale_anchor=ANCHOR, status_quo_loss=loss, operating_violation=.05,
                       audit_source=origin, verification_law_violation=.02)
            h._round14(self.index, GRID, row, decision, data, "paid")

        submit(LOSS, "fresh", _deployed())
        submit(h._projection(LOSS, 12), "prior-task/arm", _deployed())
        self.assertEqual(self.value(GRID)["mc_objective_mean"], LOSS)
        for x in (.5, .9-1e-13):
            with self.assertRaisesRegex(ValueError, "different policy"):
                submit(h._projection(ANCHOR, 12), "original anchor", _deployed(x))
        with self.assertRaisesRegex(ValueError, "audit counters"):
            submit(h._projection(ANCHOR, 12), "original anchor", _deployed(.9), law_draws=0)
        self.assertEqual(len(self.index.records), 2)
        submit(h._projection(ANCHOR, 12), "original anchor", _deployed(.9))
        self.assertEqual(self.value(GRID, .9)["mc_objective_mean"], ANCHOR)
        with self.assertRaises(ValueError):
            submit(1., "prior-task/arm", _deployed())

    def test_unscheduled_refused_before_access(self):
        with patch.dict("os.environ", {}, clear=True), self.assertRaises(ValueError):
            h.extend(self.index, ())
