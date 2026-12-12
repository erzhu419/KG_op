"""Synthetic provenance checks. Never deserialize a model or construct a task."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import contract as c, execution as e, historical as h


class TestHistory(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.folder = Path(d.name)
        self.grid = c.Cell(h.GRID, 3, "task", 7, 30028, 901)
        self.i = h.Index()
        self.i.files["old"] = "b"*64
        self.i.anchor(self.grid, 2., .1)
        self.i.add(self.grid, [.25], "audit", 3., .01, "old")

    def test_policy_and_law(self):
        i, g = self.i, self.grid
        i.add(replace(g, rep_seed=8, seed=g.seed+1), [.25], "audit", 3., .01, "old")
        self.assertEqual(len(i.records), 1)
        i.add(g, [.25], "verification", None, .02, "old")
        i.add(g, [.25], "verification", 3.5, .02, "old")
        i.add(g, [.2500000000001], "audit", 3., .01, "old")
        i.add(replace(g, audit_seed=23), [.25], "audit", 3., .01, "old")
        self.assertEqual(len(i.records), 4)
        k = h.audit_request(g, [.25], "verification")["key"]
        self.assertEqual(i.records[k]["value"]["mc_objective_mean"], 3.5)
        self.assertFalse(i.records[k]["value"]["objective_not_retained"])

    def test_conflicts(self):
        for x, p, source in [(3.1,.01,"old"), (3.,.02,"old"), (3.,.01,"other"),
                             (None,.01,"old"), (3.,.00101,"old"), (float("nan"),.01,"old")]:
            with self.assertRaises(ValueError):
                self.i.add(self.grid, [.25], "audit", x, p, source)
        with self.assertRaises(ValueError):
            self.i.check_anchor(self.grid, 2., .3)
        with self.assertRaises(ValueError):
            self.i.add(replace(self.grid, family=h.DES[0]), [.25], "verification", None, .01, "old")

    def doc(self):
        p = self.folder / "historical.json"
        data = {"anchors":self.i.anchors, "records":self.i.records, "files":self.i.files}
        for n in range(109):
            data["anchors"][str(n)] = {}
        sha = e._new(p.with_name("audit-index.json"), e._json(data))
        parity = dict(status="complete", simulation_calls=0, fits=0, v2_or=c.SEALED,
                      direct_scores_are_unconditional_fallback=False, cases=dict(
                          zero_innovation_revisit={}, all_zero={}, positive=dict(single={}, admission={}),
                          no_eligible={}))
        raw = e._json(dict(schema=1, runtime={}, models=h.models(), parity=parity,
                           anchors=110, keys=1, files=1, truth_sha=sha))
        return p, e._new(p, raw)

    @patch.object(e, "_runtime", return_value={})
    @patch.object(e, "_scheduled", return_value={})
    def test_lazy(self, *_):
        p, sha = self.doc()
        hist = h.Historical(p, sha)
        self.assertIsNone(hist.prior("Unary36", h.DES[0]))
        self.assertIsNone(hist.prior("NoPruning", h.GRID))
        self.assertIsNone(hist._truth)
        req = h.audit_request(self.grid, [.25], "audit")
        self.assertEqual(hist.audit(req)["mc_objective_mean"], 3.)
        self.assertIsNone(hist.audit(h.audit_request(self.grid, [.25], "verification")))
        self.assertEqual(hist.anchor(self.grid)["mc_objective_mean"], 2.)
        with self.assertRaises(ValueError):
            hist.audit(dict(req, seed=0))
        p.with_name("audit-index.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            h.Historical(p, sha).anchor(self.grid)

    @patch.object(e, "_runtime", return_value={})
    def test_seals(self, *_):
        p, sha = self.doc()
        with self.assertRaises(ValueError):
            h.Historical(p, "0"*64)
        content = json.loads(p.read_bytes())
        content["parity"]["cases"].pop("all_zero")
        p.write_bytes(e._json(content))
        with self.assertRaises(ValueError):
            h.Historical(p, e._hash(p))
        content["models"] = {}
        with self.assertRaises(ValueError):
            h._accept(content)
        self.assertEqual(len(h.models()), 9)
        self.assertEqual(len({x["sha"] for x in h.models().values()}), 9)

    @patch.object(e, "_runtime", return_value={})
    @patch.object(e, "_scheduled", return_value={})
    def test_no_fallback_on_missing_or_corrupt_prior(self, *_):
        hist = h.Historical(*self.doc())
        with patch.object(h, "ART", self.folder), patch.object(h.pickle, "loads") as load:
            with self.assertRaises(FileNotFoundError):
                hist.prior("NoPruning", h.DES[0])
            model = self.folder / h.models()["NoPruning/"+h.DES[0]]["paths"][0]
            model.parent.mkdir(parents=True)
            model.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                hist.prior("NoPruning", h.DES[0])
            load.assert_not_called()

    def test_only_remote(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ValueError):
                h.prepare(self.folder)
        self.assertFalse(any(self.folder.iterdir()))

    def test_pinned_metrics_reject_first_seen_corruption(self):
        from copy import deepcopy
        m = h._measure(8000, "audit", 2., .01)
        a = dict(certified=True, selected_slot=0, primary_audit=m.copy(), deployed_audit=m.copy(),
                 anchor_audit=m.copy(), verif_law_audit=h._measure(8000, "verification", 2., .03),
                 status_quo_loss=2.)
        row = dict(status_quo_loss="2", certified_deployed_mc_obj="2", deployed_mc_viol_prob=".01",
                   verif_law_mc_viol_prob=".03", safety_audit_class=m["safety_audit_class"])
        h._core_metrics(self.grid, row, a)
        for slot, field in (("deployed_audit", "mc_objective_mean"), ("primary_audit", "mc_violation_count"),
                            ("verif_law_audit", "mc_violation_prob"), ("anchor_audit", "n_audit_samples")):
            bad = deepcopy(a)
            bad[slot][field] = 0
            with self.assertRaises(ValueError):
                h._core_metrics(self.grid, row, bad)
        for key in ("deployed_mc_viol_prob", "verif_law_mc_viol_prob", "certified_deployed_mc_obj"):
            with self.assertRaises(ValueError):
                h._core_metrics(self.grid, dict(row, **{key: "0"}), a)
        with self.assertRaisesRegex(ValueError, "own deployment"):
            h._core_metrics(self.grid, row, dict(a, primary_audit=dict(m, mc_objective_mean=9.)))
        fair = dict(deployed_mc_obj=2., status_quo_loss=2., deployed_mc_viol_prob=.01,
                    safety_audit_class=m["safety_audit_class"])
        h._fair_metrics(row, fair)
        with self.assertRaises(ValueError):
            h._fair_metrics(row, dict(fair, deployed_mc_obj=1.))

    def test_fac_precision_and_stale_stage(self):
        from .earlier import _projection
        compact = dict(execution_code_sha256=c.SEALED, items=[dict(loss=1.23456789012, parent="sealed")])
        raw = dict(loss=1.234567890121, parent="sealed")
        def check(row):
            h._fac_metrics(lambda x: _projection(x, 12), compact, [(row, "stub")])
        check(raw)
        for bad in (dict(raw, loss=1.25), dict(raw, parent="drift")):
            with self.assertRaises(ValueError):
                check(bad)

    def test_nominee_and_slot_consistency(self):
        roles = ["primary", "incumbent"]
        sv = dict(policy_dim=1, selected_slot=1, selected_role=roles[1], shortlist_roles=roles,
                  primary_policy=[.1], deployed_policy=[.2], certified=True,
                  shortlist_policies=[[.1], [.2]])
        row = dict(policy_dim="1", selected_slot="1", selected_role=roles[1])
        audit = dict(policy_dim=1, selected_slot=1, selected_role=roles[1], shortlist_roles=roles)
        h._core_identity(sv, audit, row)
        for bad in (dict(sv, primary_policy=[.5]), dict(sv, deployed_policy=[.1]), dict(sv, selected_slot=0),
                    dict(sv, policy_dim=2)):
            with self.assertRaises(ValueError):
                h._core_identity(bad, audit, row)
        search = dict(fair_nominees={"253": dict(policy=[.2])}, shortlist=[("single", [.2])])
        for k in (None, "253"):
            h._fair_choice(search, sv, k)
            with self.assertRaises(ValueError):
                h._fair_choice(search, dict(sv, deployed_policy=[.3]), k)

    def test_core_abstention_must_use_anchor(self):
        m = h._measure(8000, "audit", 1., .02)
        anchor = h._measure(8000, "audit", 4., .08)
        sv = dict(certified=False, selected_slot=None, selected_role="abstained_uncertified",
                  policy_dim=1, deployed_policy=None, primary_policy=[.2],
                  shortlist_roles=["primary"], shortlist_policies=[[.2]])
        audit = dict(sv, primary_audit=m, deployed_audit=None, anchor_audit=anchor,
                     verif_law_audit=None, status_quo_loss=4.)
        row = dict(selected_slot="", selected_role=sv["selected_role"], policy_dim="1",
                   certified_deployed_mc_obj="", deployed_mc_viol_prob="",
                   status_quo_loss="4", verif_law_mc_viol_prob="")
        h._core_identity(sv, audit, row)
        h._core_metrics(self.grid, row, audit)
        with self.assertRaisesRegex(ValueError, "Operating cost"):
            h._core_metrics(self.grid, dict(row, status_quo_loss="1"), dict(audit, status_quo_loss=1.))
        with self.assertRaisesRegex(ValueError, "nomination"):
            h._core_identity(dict(sv, deployed_policy=[.2]), audit, row)
        with self.assertRaisesRegex(ValueError, "Unexpected deployed"):
            h._core_metrics(self.grid, row, dict(audit, deployed_audit=m))

    def test_b1_search_hash_rejected_before_cache_write(self):
        # Only one synthetic file chain. The other roster keys are inert metadata.
        for lane in ("b1a", "b1b"):
            with self.subTest(lane=lane), patch.object(h, "ART", self.folder):
                root = self.folder / h.B1
                root.mkdir(exist_ok=True)
                raw = ("job_id,cell_id,arm\n" + "".join(
                    f"x{i},x{i},test\n" for i in range(344))).encode()
                (root / (lane+"_paired_rows.csv")).write_bytes(raw)
                for stage in ("search", "verify", "audit"):
                    d = root / "stages" / (lane+"_"+stage)
                    d.mkdir(parents=True)
                    rec = dict(idx=0, cell_id="x0", execution_code_sha256=c.SEALED)
                    if stage != "search":
                        rec.update(search_receipt_sha256="0"*64)
                    (d / "000.json").write_bytes(e._json(rec))
                index = h.Index()
                with patch.object(h, "FAIR", {lane: e._sha(raw)}), self.assertRaisesRegex(
                        ValueError, "B1 search provenance"):
                    h._fair(index, {})
                self.assertFalse(index.records)
