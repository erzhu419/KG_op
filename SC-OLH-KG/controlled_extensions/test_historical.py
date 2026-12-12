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

    def test_only_objective_providers_can_corroborate_a_grid_law_cost(self):
        for additional in (False, True):
            index = h.Index()
            for i, (src, value) in enumerate([("core", 999.), ("fair", None), ("other", 999.)]):
                if not additional and src == "other":
                    break
                path = h.ART / (src + "_decision")
                index.record(path, str(2*i)*64)
                index.files[src] = str(2*i+1)*64
                index.bind(src, [path], src, chain=src == "fair")
                index.add(self.grid, [.2], "verification", value, .01, src)
            self.assertEqual(index.finalize(), 0)
            entry = next(iter(index.records.values()))
            self.assertEqual(entry["value"]["mc_objective_mean"], 999. if additional else None)
            self.assertEqual(entry["value"]["objective_not_retained"], not additional)
            self.assertFalse(entry["provenance"][1]["provides_objective"])

    def test_conflicts(self):
        for x, p, source in [(3.1,.01,"old"), (3.,.02,"old"), (3.,.01,"other"),
                             (None,.01,"old"), (3.,.00101,"old"), (float("nan"),.01,"old")]:
            with self.assertRaises(ValueError):
                self.i.add(self.grid, [.25], "audit", x, p, source)
        with self.assertRaises(ValueError):
            self.i.check_anchor(self.grid, 2., .3)
        with self.assertRaises(ValueError):
            self.i.add(replace(self.grid, family=h.DES[0]), [.25], "verification", None, .01, "old")

    def doc(self, *, chain=True):
        self.i.files["decision"] = "c"*64
        self.i.bind("old", [h.ART / "decision"], "fixture", chain=chain)
        quarantined = self.i.finalize()
        p = self.folder / "historical.json"
        data = {"anchors":self.i.anchors, "records":self.i.records, "files":self.i.files}
        for n in range(109):
            data["anchors"][str(n)] = {}
        sha = e._new(p.with_name("audit-index.json"), e._json(data))
        from .test_parity import fake_backend
        from . import parity as witness
        with patch.object(witness, "_backend", return_value=fake_backend()), \
                patch.object(witness, "_scheduled", return_value={"node":"node001", "task":"fixture"}):
            parity = witness.run()
        parity.update(v2_or=c.SEALED)
        raw = e._json(dict(schema=1, runtime={}, models=h.models(), parity=parity,
                           anchors=110, keys=1, files=2, truth_sha=sha,
                           u3_completion=h.U3_COMPLETION, quarantined=quarantined))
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
            h.Historical(p, sha)  # Must fail before any model or truth access.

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

    @patch.object(e, "_scheduled", return_value={"node": "node001", "task": "fixture"})
    def test_preflight_retry_preserves_failures(self, _):
        history = self.folder / "history"
        def fake(directory, owner):
            sha = e._new(directory / "historical.json", b"{}")
            return dict(historical_sha=sha)
        with patch.object(e, "CAMPAIGN", self.folder):
            with patch.object(h, "_prepare_index", side_effect=ValueError("fixture")):
                with self.assertRaisesRegex(RuntimeError, "Failure SHA-256"):
                    h.prepare(history)
            self.assertFalse(history.exists())
            failure = self.folder / "preflight-attempts/000000/failed.json"
            digest = e._hash(failure)
            with patch.object(h, "_prepare_index", side_effect=fake) as call:
                for wrong in (None, "0"*64):
                    with self.assertRaisesRegex(ValueError, "failure digest"):
                        h.prepare(history, retry_failed=wrong)
                call.assert_not_called()
                result = h.prepare(history, retry_failed=digest)
                self.assertEqual(result["historical"], str(history / "historical.json"))
                self.assertEqual(result["historical_sha"], e._hash(Path(result["historical"])))
                self.assertEqual(e._hash(failure), digest)
                with self.assertRaisesRegex(ValueError, "already present"):
                    h.prepare(history, retry_failed=digest)
                call.assert_called_once()

    @patch.object(e, "_scheduled", return_value={})
    def test_preflight_rejects_inflight_or_registered(self, _):
        with patch.object(e, "CAMPAIGN", self.folder), patch.object(h, "_prepare_index") as call:
            (self.folder / "preflight-attempts/000000").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "interrupted"):
                h.prepare(self.folder / "history")
            (self.folder / "controlled-ab.registration").touch()
            with self.assertRaisesRegex(ValueError, "already present"):
                h.prepare(self.folder / "history")
            call.assert_not_called()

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

    @patch.object(e, "_runtime", return_value={})
    @patch.object(e, "_scheduled", return_value={})
    def test_uncorroborated_key_is_blocked_not_a_miss(self, *_):
        hist = h.Historical(*self.doc(chain=False))
        req = h.audit_request(self.grid, [.25], "audit")
        self.assertEqual(hist.doc["quarantined"], 1)
        with self.assertRaisesRegex(ValueError, "Ambiguous historical"):
            hist.audit(req)

    def test_alias_and_substituted_abstention(self):
        index, cell = h.Index(), self.grid
        index.anchor(cell, 2., .1, [.4])
        with self.assertRaisesRegex(ValueError, "Approximate"):
            index.check_alias(cell, [.4-1e-11])
        with self.assertRaisesRegex(ValueError, "Approximate"):
            index.check_alias(cell, [.7-1e-11], primary=[.7])
        # Internally consistent edits to an unlinked historical decision
        # cannot create a usable cache hit, even if that file is copied.
        row = dict(selected_slot="", selected_role="abstained", policy_dim="1")
        audit = dict(policy_dim=1, selected_slot=None, selected_role="abstained", shortlist_roles=["primary"])
        edited = dict(audit, certified=False, deployed_policy=None,
                      primary_policy=[.8], shortlist_policies=[[.8]])
        h._core_identity(edited, audit, row)
        for source, decision, digest in (("a","first","1"), ("b","copy","1"), ("c","other","2")):
            index.files.update({source:source*64, decision:digest*64})
            index.bind(source, [h.ART / decision], "fixture")
            index.add(cell, [.8], "audit", 1., .01, source)
            self.assertEqual(index.finalize(), int(source != "c"))
        item = next(iter(index.records.values()))
        self.assertEqual(item["provenance"][0]["parent_sha"], {"first":"1"*64})

    def fair_fixture(self, lane, cert=True):
        cell = self.grid
        frozen = lane == "b1a"
        self.i.primaries["camp", "job"] = [.4]
        label = "job" if frozen else f"{cell.family}_t{cell.index:02d}_s{cell.rep_seed}_B1b-FairCoDesigned-K253"
        s, v, t = [dict(stage=lane+"_"+name, truth_used=name=="audit", idx=0, cell_id=label)
                   for name in ("search", "verify", "audit")]
        s.update(search_calls=136, verif_seed=cell.seed+200_007)
        n, obs = (8000, 1) if cert else (0, 9)
        if frozen:
            for rec in (s,v,t):
                rec.update(job_id=label, stream_idx=0)
            s.update(fair_nominees={}, campaign="camp", family=cell.family, target_task_idx=cell.index,
                     rep_seed=cell.rep_seed, seed=cell.seed, cascade_primary_policy=[.4])
            v.update(arms={}, verif_seed=cell.seed+200_007)
            t.update(arms={}, audit_seed=cell.audit_seed, audit_calls_executed=n, verif_law_audit_calls_executed=n)
        rows = []
        for k, ks in ([(253,6),(260,7)] if frozen else [(253,6)]):
            arm = ("B1a-FairFrozen-K" if frozen else "B1b-FairCoDesigned-K") + str(k)
            fields = dict(arm=arm, K=k, k_star=ks)
            decision = dict(fields, certified=cert, deployed_policy=[.25] if cert else None, observed_violations=obs)
            result = dict(arm=arm, certified=cert, status_quo_loss=3. if cert else 2.,
                          deployed_mc_obj=3. if cert else None, deployed_mc_viol_prob=.01 if cert else None,
                          safety_audit_class="safe" if cert else "abstained", verif_law_viol_prob=.02 if cert else None)
            if frozen:
                s["fair_nominees"][str(k)] = dict(fields, policy=[.25])
                v["arms"][str(k)] = dict(decision, configured_verification_calls=k)
                t["arms"][str(k)] = dict(result, K=k, arm_audit_calls=n, arm_verif_law_calls=n)
            else:
                s.update(fields, shortlist=[["primary", [.25]]])
                v.update(decision, verification_calls=k)
                t.update(result, audit_calls=n, verif_law_audit_calls=n)
            data = dict(fields, job_id=label, campaign="camp", audit_seed=cell.audit_seed, verif_seed=s["verif_seed"],
                        search_calls=136, verification_calls=k, observed_violations=obs,
                        certified=cert, status_quo_loss=result["status_quo_loss"], anchor_mc_obj=2.,
                        deployed_mc_viol_prob=.01 if cert else "", verif_law_viol_prob=.02 if cert else "",
                        safety_audit_class=result["safety_audit_class"], stream_audit_calls_executed=n,
                        stream_verif_law_calls_executed=n, audit_calls=n, verif_law_audit_calls=n)
            rows.append({k:str(x) for k,x in data.items()})
        return s, v, t, rows

    def test_b1a_shared_payment_seed_and_count_rejections(self):
        s,v,t,rows = self.fair_fixture("b1a")
        def consume(receipt):
            h._fair_stream(self.i, "b1a", s, v, receipt, rows, self.grid, "old")
        bad = dict(t)
        del bad["audit_seed"]
        for rec in (bad, dict(t, audit_seed=1), dict(t, audit_calls_executed=16000),
                    dict(t, verif_law_audit_calls_executed=0), dict(t, truth_used=False),
                    dict(t, arms=dict(t["arms"], **{"253":dict(t["arms"]["253"], arm_audit_calls=0)})),
                    dict(t, arms=dict(t["arms"], **{"260":dict(t["arms"]["260"], arm_verif_law_calls=0)}))):
            with self.assertRaises(ValueError):
                consume(rec)
        consume(t)
        self.assertEqual(len(self.i.records), 2)

    def test_b1b_grid_and_abstained_counters(self):
        for cert in (True, False):
            s,v,t,rows = self.fair_fixture("b1b", cert)
            def consume(receipt):
                h._fair_stream(self.i, "b1b", s, v, receipt, rows, self.grid, "old")
            wrong = 0 if cert else 8000
            for rec in (dict(t, verif_law_audit_calls=wrong), dict(t, audit_calls=wrong),
                        dict(t, audit_seed=1), dict(t, verif_law_split="audit"),
                        dict(t, stage="b1b_search"), dict(t, arm="wrong")):
                with self.assertRaises(ValueError):
                    consume(rec)
            consume(t)
