"""Synthetic sealed receipts, fixed audit values and in-process scheduler stubs only."""

import contextlib
from copy import deepcopy
from dataclasses import replace
import errno
import io
import json
import os
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from controlled_extensions import analysis as a, contract as c, execution as e
from controlled_extensions import historical as h, stages as s, truth_unblocked as t, worker as w
from controlled_extensions.test_worker import FAC, GRID, POINTS, _step, _verification


GRID2 = replace(GRID, index=1, seed=GRID.seed+10007, audit_seed=GRID.audit_seed+997, task_id="other")


def anchor_policy(cell):
    return POINTS[0].tolist() if cell == GRID2 else [.95, .6]


def snapshot(*roots):
    return {p: (p.stat().st_mtime_ns, e._hash(p) if p.is_file() else None)
            for root in roots for p in (root, *root.rglob("*"))}


def allocation(total, start, end, workers):
    values = dict(TOTAL_ITEMS=total, SHARD_START=start, SHARD_END=end, WORKERS=workers)
    return patch.dict(os.environ, {"SCHEDULEURM_CPU_"+k: str(v) for k, v in values.items()})


class Problem:
    """Counter semantics of the sealed simulator, with no simulation."""

    def __init__(self, cell, calls, measurements):
        self.cell, self.calls, self.measurements = cell, calls, measurements
        self.search_calls = self.verification_calls = self.audit_calls = 0
        self.attempted_calls = {}

    def domain_heuristic_anchor(self):
        return anchor_policy(self.cell)

    def audit_ground_truth(self, x, *, n_eval, seed, split):
        key = w.audit_request(self.cell, x, split)["key"]
        self.calls.append((key, seed, n_eval))
        self.audit_calls += n_eval
        self.attempted_calls["audit"] = self.audit_calls
        return h._measure(n_eval, split, *self.measurements.get(key, (2., .02)))


class Campaign(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.base = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "campaign"
        self.base.mkdir()
        self.run_root = self.base / "run"
        self.out = self.base / "truth_resolved"
        self.index = self.base / "history/historical.json"
        self.index.parent.mkdir()
        self.calls = []
        self.measurements = {}
        rosters = {c.META: (GRID, GRID2), c.FAC: (FAC,)}
        for obj, name, value in (
            (e, "CAMPAIGN", self.base), (e, "_runtime", lambda: {}),
            (e, "_scheduled", lambda: dict(node="node001", task="synthetic")),
            (e, "_plan_b", lambda: True), (h, "_accept", lambda doc: None),
            (w.a, "_guard", lambda: None),
            (w, "_problem", lambda cell, pb: Problem(cell, self.calls, self.measurements)),
            (c, "cells", rosters.__getitem__), (c, "check_roster", lambda group, cells: None),
            (c, "ARCHIVES", {GRID.family: "stub"}), (c, "STRUCTURE", c.STRUCTURE[:2]),
            (c, "FALLBACK", c.FALLBACK[:1]), (t, "_release", lambda: None),
            (t, "COHORTS", {"structure": (4, 96000), "facsize": (1, 4000)}),
        ):
            stack.enter_context(patch.object(obj, name, value))
        index = h.Index()
        index.files = {"corroborated": "a"*64, "old": "b"*64, "decision": "c"*64}
        for src in ("corroborated", "old"):
            index.bind(src, [h.ART / "decision"], "synthetic", chain=src == "corroborated")
        for cell in (GRID, GRID2, FAC):
            index.anchor(cell, 3., .2, anchor_policy(cell))
        index.add(GRID, POINTS[0], "audit", 1., .04, "corroborated")
        index.add(GRID, POINTS[1], "audit", 5., .1, "old")
        index.add(GRID, POINTS[1], "verification", 9., .02, "old")
        index.add(GRID2, POINTS[1], "verification", None, .01, "corroborated")
        index.add(FAC, POINTS[1], "audit", 2., .02, "old")
        self.assertEqual(index.finalize(), 3)
        digest = e._new(self.index.with_name("audit-index.json"), e._json(vars(index)))
        pin = e._new(self.index, e._json(dict(anchors=3, keys=5, files=3, truth_sha=digest)))
        self.run_sha = e.Store.create(self.run_root, self.index, pin)["run_sha"]
        source = e.Store(self.run_root, self.run_sha)
        parent = self.run_sha

        def inputs(stage, i, parents, attempt):
            # Only synthetic pre-truth handoffs. The companion reads them with
            # the real Store and runs the original truth worker on fixed values.
            if stage == "source_fit":
                return None, {}, {}, False
            arm, cell = source.pairs[i]
            if stage == "search":
                attempt.meter(search=136)
                return None, dict(search=136), dict(search=136), False
            if stage == "terminal":
                return None, dict(slots=3, guard=True), {}, False
            self.assertEqual(stage, "verification")
            receipt = _verification((True, True), 1)
            counts = dict(verification=240, certified=True, selected=1, passed=(True, True))
            attempt.meter(verification=240)
            anchor = anchor_policy(cell)
            payload = dict(stage=stage, cell=cell, arm=arm, counts=counts, receipt=receipt,
                           request_keys=w._request_keys(cell, receipt, anchor), anchor_policy=anchor,
                           steps=[_step(1) for _ in range(60)] if cell == FAC else [])
            return payload, counts, dict(verification=240), False

        with patch.object(source, "_invoke", inputs):
            for stage in e.ORDER[:-1]:
                source.run(stage, parent, list(range(len(source.jobs(stage)))))
                parent = source.seal(stage, parent)["seal"]
        self.parent = parent
        self.args = self.run_root, self.run_sha, self.parent, self.out
        arms = ("NoWhitening", "Unary36")
        self.amendment = dict(
            t.AMENDMENT, run_sha=self.run_sha, verification_seal=self.parent,
            historical_index_sha=pin, audit_index_sha=digest, non_anchor=7, brand_new=2,
            corroborated_historical=2, quarantined_cache_miss=3, quarantined_streams=3, fresh=5,
            logical_draws=100000, physical_draws_min=28000, physical_draws_max=28000,
            quarantined_draws=dict(operating=10000, law=8000),
            quarantined_profile=(
                (FAC.family, ("SingleSharedFallback-Trace",), "audit", ("deployed",), 2000),
                (GRID.family, arms, "audit", ("deployed",), 8000),
                (GRID.family, arms, "verification", ("law",), 8000),
            ),
        )
        self.db = t.TruthStore(*self.args, amendment=self.amendment)
        self.before = snapshot(self.run_root, self.index.parent)
        self.indices = list(range(5))
        self.key = w.audit_request(GRID, POINTS[1], "audit")["key"]
        self.law_key = w.audit_request(GRID, POINTS[1], "verification")["key"]

    def full(self):
        self.db.describe()
        self.db.run(self.indices)
        return self.db.seal()

    @contextlib.contextmanager
    def matching_analysis(self):
        """Verify real tiny receipts, stubbing only the full panel size and inference."""
        self.measurements[self.key] = (5., .1)
        seal = self.full()["truth_seal"]
        completed = a._completed

        def tiny_panel(db, digest):
            rows, costs = completed(db, digest)
            costs["stages"]["source_fit"]["attempts"] = 16
            return rows + [None] * (784 - len(rows)), costs

        with (patch.object(a, "_completed", side_effect=tiny_panel),
              patch.object(a, "_history", return_value=([None]*708, {})),
              patch.object(a, "_source_charges", return_value={}),
              patch.object(a, "_report", return_value={}) as report):
            yield seal, report

    def test_amendment_required_by_default_and_cli_for_all_commands(self):
        with self.assertRaisesRegex(ValueError, "run_sha"):
            t.TruthStore(*self.args)
        for action, extra in (("describe", []), ("run", ["--indices", "0"]), ("status", []), ("seal", []),
                              ("analyze", ["--truth-seal", "x", "--output", "file"])):
            argv = [action, "--run-root", str(self.run_root), "--out-root", str(self.out),
                    "--run-sha", self.run_sha, "--verification-seal", self.parent, *extra]
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "run_sha"):
                t.main(argv)
            with patch.object(t, "AMENDMENT", None), self.assertRaisesRegex(ValueError, "amendment"):
                t.main(argv)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.calls)

    def test_amendment_rejects_identity_or_tolerance_drift(self):
        changes = dict.fromkeys(("release_sha256", "run_sha", "verification_seal",
                                 "historical_index_sha", "audit_index_sha"), "f"*64)
        changes.update(id="other", float_abs_tol=1e-6)
        for field, value in changes.items():
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                t.TruthStore(*self.args, amendment=dict(self.amendment, **{field: value}))
        self.assertFalse(self.out.exists())
        self.assertFalse(self.calls)

    def test_amendment_rejects_each_inventory_mismatch_before_publication(self):
        changes = {k: self.amendment[k] + 1 for k in (
            "non_anchor", "brand_new", "corroborated_historical", "quarantined_cache_miss",
            "quarantined_streams", "fresh", "logical_draws")}
        profile = json.loads(e._json(self.amendment["quarantined_profile"]))
        profile[1][3].append("primary")
        changes.update(physical_draws_min=28001, physical_draws_max=27999,
                       quarantined_draws=dict(operating=8000, law=10000), quarantined_profile=profile)
        for field, value in changes.items():
            db = t.TruthStore(*self.args, amendment=dict(self.amendment, **{field: value}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Amendment"):
                db.describe()
            self.assertFalse(self.out.exists())
        self.assertFalse(self.calls)

    def test_inventory_aggregates_all_roles_for_a_shared_key(self):
        verified_keys = w.verified_keys

        def shared(cell, arm, payload):
            keys = verified_keys(cell, arm, payload)
            if cell == GRID and arm == "Unary36":
                keys = dict(keys, primary=keys["deployed"])
            return keys

        amendment = json.loads(e._json(self.amendment))
        amendment["quarantined_profile"][1][3].append("primary")
        db = t.TruthStore(*self.args, amendment=amendment)
        with patch.object(w, "verified_keys", side_effect=shared):
            inventory, _ = db._inventory(db.source._parents("truth", self.parent))
        self.assertEqual(inventory["quarantined_profile"], amendment["quarantined_profile"])
        self.assertEqual(inventory["quarantined_draws"], amendment["quarantined_draws"])

    def test_dispatch_rechecks_amendment_on_rehashed_preflight(self):
        self.db.describe()
        manifest, marker = self.out / "manifest.json", self.out / "ready.json"
        doc = json.loads(manifest.read_bytes())
        doc["inventory"]["fresh"] += 1
        manifest.write_bytes(e._json(doc))
        ready = json.loads(marker.read_bytes())
        marker.write_bytes(e._json(dict(ready, manifest_sha256=e._hash(manifest))))
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.db.run([0])
        self.assertFalse(self.calls)

    def test_describe_verified_inventory_idempotent_and_read_only(self):
        with self.assertRaisesRegex(ValueError, "quarantined"):
            h.check_requests(self.db.source, self.parent)
        with patch.object(self.db.source, "verify", wraps=self.db.source.verify) as verify:
            report = self.db.describe()
            verify.assert_called_once_with("verification", self.parent)
        inv = report["inventory"]
        self.assertEqual([inv[k] for k in ("anchor", "non_anchor", "brand_new", "corroborated_historical",
                                          "quarantined_cache_miss", "fresh", "quarantined_streams")],
                         [3, 7, 2, 2, 3, 5, 3])
        self.assertEqual(inv["projected_physical"], dict(operating=20000, law=8000, total=28000))
        self.assertEqual(inv["logical_draws"], 100000)
        self.assertEqual(inv["quarantined_draws"], dict(operating=10000, law=8000))
        self.assertEqual(inv["quarantined_profile"], json.loads(e._json(self.amendment["quarantined_profile"])))
        manifest = json.loads((self.out / "manifest.json").read_bytes())
        self.assertEqual(manifest["inventory"], inv)
        self.assertEqual(manifest["amendment_id"], self.amendment["id"])
        self.assertEqual(manifest["amendment_sha256"], e._sha(e._json(self.amendment)))
        self.assertEqual(manifest["audit_index_sha"], self.amendment["audit_index_sha"])
        self.assertEqual(report["pending"], self.indices)
        self.assertFalse(self.calls)
        self.assertEqual(self.db.describe(), report)
        self.assertEqual(snapshot(self.run_root, self.index.parent), self.before)
        for name in ("ready.json", "manifest.json"):
            path = self.out / name
            raw = path.read_bytes()
            path.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                self.db.describe()
            self.assertEqual(path.read_bytes(), b"{}")
            path.write_bytes(raw)

    def test_chain_exact_once_and_forensic_deltas(self):
        self.db.describe()
        self.db.run(self.indices[::-1])
        with patch.object(s, "check_history", wraps=s.check_history) as check:
            summary = self.db.seal()
            source_seal, chain = check.call_args.args
            self.assertEqual(source_seal, e._digest(json.loads((self.run_root/"source_fit/seal.json").read_bytes())))
            self.assertEqual([rows[0].stage for rows in chain], list(s.ORDER))
            self.assertEqual([len(rows) for rows in chain], [5]*4)
        self.assertEqual(self.db.seal(), summary)
        self.assertEqual(summary["quarantined_evaluated"], 3)
        self.assertEqual(summary["audit_hits"], 7)
        self.assertEqual(summary["logical"], e._sum([dict(operating=68000, law=32000)]))
        self.assertEqual(summary["physical"], e._sum([dict(operating=20000, law=8000)]))
        self.assertEqual(self.db.run(self.indices)["reused"], self.indices)
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(len({key for key, _, _ in self.calls}), 5)
        self.assertIn((self.law_key, GRID.audit_seed+500009, 8000), self.calls)
        records = json.loads(c.checked(self.out / t.RECONCILIATION, summary["reconciliation_sha256"]))
        self.assertEqual(records["comparable_exact_matches"], 2)
        self.assertEqual(records["comparable_within_tolerance"], 2)
        self.assertEqual(records["not_comparable_objective_count"], 1)
        self.assertEqual(records["material_discrepancies"], 1)
        self.assertIs(records["gate_passed"], False)
        self.assertEqual(records["tolerance_policy"],
                         dict(float_abs_tol=1e-12, int_exact=True, class_exact=True,
                              missing_grid_law_objective="not_comparable"))
        by_key = {r["key"]: r for r in records["records"]}
        op, law = by_key[self.key], by_key[self.law_key]
        self.assertEqual(op["indices"], [0, 1])
        self.assertEqual((op["obj_diff"], op["count_diff"], op["comparable_exact_match"]), (-3., -640, False))
        self.assertAlmostEqual(op["prob_diff"], -.08)
        self.assertFalse(op["matches"]["safety_audit_class"])
        self.assertIsNone(law["historical"]["mc_objective_mean"])
        self.assertIsNone(law["obj_diff"])
        self.assertEqual(law["fresh"]["mc_objective_mean"], 2.)
        self.assertTrue(op["material_discrepancy"])
        self.assertTrue(law["comparable_exact_match"])
        self.assertTrue(law["matches"]["mc_violation_prob"])
        slot = self.out / "audits" / self.key
        meta = json.loads((slot / "complete.json").read_bytes())
        self.assertEqual((meta["owner"], meta["event"]), ("0001", 0))
        self.assertIs(meta["historical"], False)
        self.assertIs(meta["quarantined_cache_miss"], True)
        self.assertTrue(t._witness(slot))
        self.assertEqual(snapshot(self.run_root, self.index.parent), self.before)

    def test_material_discrepancy_seals_receipts_but_withholds_inference(self):
        summary = self.full()
        self.assertEqual(summary["records"], 5)
        self.assertEqual(summary["physical"], e._sum([dict(operating=20000, law=8000)]))
        self.assertEqual(e._digest(json.loads((self.out / "seal.json").read_bytes())), summary["truth_seal"])
        records = json.loads(c.checked(self.out / t.RECONCILIATION, summary["reconciliation_sha256"]))
        self.assertEqual(records["material_discrepancies"], 1)
        self.assertFalse(records["gate_passed"])
        self.assertEqual([r["obj_diff"] for r in records["records"] if r["material_discrepancy"]], [-3.])
        before = snapshot(self.out)
        output = self.out / "diagnostics.json"
        with (patch.object(a, "_history") as history, patch.object(a, "_report") as report,
              self.assertRaisesRegex(ValueError, "official Holm inference withheld")):
            self.db.analyze(summary["truth_seal"], output)
        history.assert_not_called()
        report.assert_not_called()
        self.assertFalse(output.exists())
        self.assertEqual(snapshot(self.out), before)
        self.assertEqual(self.db.seal(), summary)
        self.assertEqual(len(self.calls), 5)

    def test_missing_grid_law_objective_is_not_comparable_and_allows_analysis(self):
        output = self.out / "diagnostics.json"
        with self.matching_analysis() as (seal, report):
            summary = self.db.analyze(seal, output)
            report.assert_called_once()
        result = json.loads(c.checked(output, summary["report_sha256"]))
        records = result["quarantined_reconciliation"]
        self.assertEqual(records, json.loads((self.out / t.RECONCILIATION).read_bytes()))
        self.assertTrue(records["gate_passed"])
        self.assertEqual(records["material_discrepancies"], 0)
        self.assertEqual(records["comparable_exact_matches"], 3)
        self.assertEqual(records["comparable_within_tolerance"], 3)
        self.assertEqual(records["not_comparable_objective_count"], 1)
        law = next(r for r in records["records"] if r["key"] == self.law_key)
        self.assertEqual(law["not_comparable_fields"], ["mc_objective_mean"])
        self.assertEqual(law["comparable_fields"], ["mc_violation_prob", "mc_violation_count", "safety_audit_class"])
        self.assertIsNone(law["matches"]["mc_objective_mean"])
        self.assertIsNone(law["within_tolerance"]["mc_objective_mean"])
        self.assertTrue(law["historical_objective_missing"])
        self.assertTrue(law["comparable_exact_match"])
        self.assertTrue(law["comparable_within_tolerance"])
        self.assertFalse(law["material_discrepancy"])

    def test_sealed_replay_reads_and_decodes_once_but_checks_every_row(self):
        self.full()
        seal = self.out / "seal.json"
        raw = seal.read_bytes()
        with (patch.object(Path, "read_bytes", autospec=True, side_effect=Path.read_bytes) as read,
              patch.object(json, "loads", wraps=json.loads) as decode):
            self.assertEqual(self.db.run(self.indices)["reused"], self.indices)
        self.assertEqual(sum(call.args == (seal,) for call in read.call_args_list), 1)
        self.assertEqual(sum(call.args == (raw,) for call in decode.call_args_list), 1)

        rows = json.loads(raw)
        rows[-1]["output"] = "0"*64
        seal.write_bytes(e._json(rows))
        with self.assertRaisesRegex(ValueError, "Sealed item drift"):
            self.db.run(self.indices)
        seal.write_bytes(b"null")
        with self.assertRaisesRegex(ValueError, "Invalid truth seal"):
            self.db.run(self.indices)
        self.assertEqual(len(self.calls), 5)

    def test_pinned_reduction_grid_law_and_disjoint_fees(self):
        seal = self.full()["truth_seal"]
        with patch.object(a, "_new", wraps=a._new) as new:
            rows, costs = a._completed(self.db, seal)
        self.assertEqual([call.kwargs["historical_law"] for call in new.call_args_list],
                         [False, False, True, True, False])
        self.assertEqual([r.law_prob for r in rows], [.02, .02, .01, .01, None])
        self.assertEqual([r.loss for r in rows], [2.]*5)
        self.assertEqual(costs["historical_law_objective_not_retained"], 2)
        self.assertEqual(costs["physical"], dict(search=680, verification=1200, operating=20000, law=8000))
        t._budgets(costs["groups"])
        t._split_charges(costs, self.db.reconciliation)
        self.assertEqual(costs["audit_origins"], {
            "new": dict(operating=10000, law=0), "quarantined_fresh_eval": dict(operating=10000, law=8000),
            "within_batch": dict(operating=16000, law=8000), "anchor": dict(operating=16000, law=0),
            "historical": dict(operating=16000, law=16000)})
        self.assertEqual(snapshot(self.run_root, self.index.parent), self.before)

    def test_overlap_and_symlink_rejection_before_writes(self):
        alias = self.base / "alias"
        alias.symlink_to(self.index.parent)
        for root in (self.run_root, self.index.parent, self.base, alias / "sub",
                     self.run_root / "truth", self.index.parent / "x", self.base / "dispatch/x",
                     self.base / "preflight-attempts/x", self.base / "pretruth_report_v1/x"):
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, "overlap|Indirect"):
                t.TruthStore(*self.args[:3], root, amendment=self.amendment)
        self.out.mkdir()
        (self.out / "items").symlink_to(self.run_root)
        with self.assertRaisesRegex(ValueError, "Indirect"):
            self.db.describe()
        for path in (self.out/"items/new", self.index.parent/"new", self.out/"STOP", self.out/"audits/extra"):
            with self.assertRaises(ValueError):
                self.db.analyze("0"*64, path)
        self.assertEqual(snapshot(self.run_root, self.index.parent), self.before)

    def test_unique_out_root_and_no_symlinked_campaign_directories(self):
        other = self.base / "alt_resolved"
        with self.assertRaisesRegex(ValueError, "truth_resolved"):
            t.main(["describe", "--run-root", str(self.run_root), "--out-root", str(other),
                    "--run-sha", self.run_sha, "--verification-seal", self.parent])
        self.assertFalse(other.exists())
        other.mkdir()
        alias = self.base / "alias"
        alias.symlink_to(self.out)
        parent_alias = self.base / "campaign-alias"
        parent_alias.symlink_to(self.base)
        for root in (alias, parent_alias / self.out.name):
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, "Indirect"):
                t.TruthStore(*self.args[:3], root, amendment=self.amendment)
        for name in ("dispatch", "preflight-attempts", "pretruth_report_v1", "truth_resolved"):
            path = self.base / name
            path.symlink_to(other)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Indirect"):
                t.TruthStore(*self.args, amendment=self.amendment)
            if path == self.out:
                with self.assertRaisesRegex(ValueError, "Indirect"):
                    t.TruthStore(*self.args[:3], other, amendment=self.amendment)
            path.unlink()
        self.assertFalse(list(other.iterdir()))
        self.assertEqual(snapshot(self.run_root, self.index.parent), self.before)

    def test_destination_compares_to_literal_sibling_during_resolution(self):
        other = self.base / "alternate"
        other.mkdir()
        resolve = Path.resolve

        def swap_on_resolve(path, *args, **kwargs):
            if path == self.out and not path.is_symlink():
                path.symlink_to(other)
            return resolve(path, *args, **kwargs)

        with patch.object(Path, "resolve", swap_on_resolve), self.assertRaisesRegex(ValueError, "truth_resolved"):
            t.TruthStore(*self.args, amendment=self.amendment)
        self.assertEqual(list(other.iterdir()), [])
        self.assertFalse(self.calls)

    def test_preflight_never_follows_output_swap_during_inventory(self):
        original = self.run_root / "truth"
        inventory = self.db._inventory

        def swap(parents):
            result = inventory(parents)
            self.out.symlink_to(original)
            return result

        with patch.object(self.db, "_inventory", side_effect=swap), self.assertRaises(OSError) as error:
            self.db.describe()
        self.assertIn(error.exception.errno, (errno.ENOTDIR, errno.ELOOP))
        self.assertEqual(list(original.iterdir()), [])
        self.assertEqual(snapshot(self.run_root, self.index.parent), self.before)
        self.assertFalse(self.calls)

    def test_preflight_publication_stays_in_open_directory_during_link(self):
        original = self.base / "original"
        protected = self.run_root / "truth"
        link = os.link

        def swap(tmp, name, **kwargs):
            if name == "manifest.json":
                self.out.rename(original)
                self.out.symlink_to(protected)
            return link(tmp, name, **kwargs)

        with patch.object(os, "link", side_effect=swap), self.assertRaisesRegex(ValueError, "Indirect"):
            self.db.describe()
        self.assertEqual({p.name for p in original.iterdir()}, {"manifest.json", "items", "audits"})
        self.assertEqual(list(protected.iterdir()), [])
        self.assertFalse(self.calls)

    def test_output_open_rejects_replaced_registered_run_or_campaign(self):
        for path in (self.run_root, self.base):
            original = path.with_name("original")
            path.rename(original)
            self.run_root.mkdir(parents=True)
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "registered"):
                self.db._open_out_dir(create=True)
            self.assertFalse(self.out.exists())
            self.run_root.rmdir()
            if path == self.base:
                self.base.rmdir()
            original.rename(path)

    def test_competing_original_claims_rejected_at_every_barrier(self):
        self.db.describe()
        output = self.out / "diagnostics.json"
        for name in ("truth", "audits"):
            original = self.run_root / name
            claim = original / "claim"
            claim.touch()
            for operation in (self.db.describe, self.db._ready, lambda: self.db.run([0]), self.db.seal,
                              lambda: self.db.analyze("a"*64, output)):
                with self.subTest(name=name, operation=operation), self.assertRaisesRegex(ValueError, f"run/{name}"):
                    operation()
            claim.unlink()
            saved = self.base / name
            original.rename(saved)
            for operation in (self.db.describe, self.db._ready, lambda: self.db.run([0]), self.db.seal,
                              lambda: self.db.analyze("a"*64, output)):
                with self.subTest(missing=name, operation=operation), self.assertRaisesRegex(ValueError, f"run/{name}"):
                    operation()
            original.symlink_to(saved)
            with self.assertRaisesRegex(ValueError, f"Indirect original {name}"):
                self.db.describe()
            original.unlink()
            saved.rename(original)
        self.assertEqual(list((self.out / "items").iterdir()), [])
        self.assertFalse(self.calls)
        self.assertFalse(output.exists())

    def test_diagnostics_reject_nested_symlinked_and_reserved_paths_before_reduction(self):
        self.out.mkdir()
        (self.out / "reports").mkdir()
        (self.out / "link.json").symlink_to(self.out / "result.json")
        with patch.object(a, "_completed") as completed:
            for name in ("reports/result.json", "reports/../result.json", "reports", "link.json",
                         "items", "audits", "STOP", "manifest.json", "ready.json", "seal.json",
                         t.RECONCILIATION, "recovery-x.json", "admission-x.json"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    self.db.analyze("0"*64, self.out / name)
            self.out.rename(self.base / "previous")
            self.out.symlink_to(self.run_root)
            with self.assertRaises(ValueError):
                self.db.analyze("0"*64, self.out / "result.json")
            completed.assert_not_called()
        self.assertEqual(snapshot(self.run_root, self.index.parent), self.before)

    def test_diagnostics_publication_stays_in_open_directory_after_root_swap(self):
        self.out.mkdir()
        original = self.base / "original"
        output = self.out / "diagnostics_resolved.json"
        real_open = os.open

        def swap_after_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            if path == self.out.name and kwargs.get("dir_fd") is not None:
                self.out.rename(original)
                self.out.symlink_to(self.run_root)
            return fd

        with patch.object(os, "open", side_effect=swap_after_open), contextlib.ExitStack() as stack:
            dfd = self.db._open_out_dir()
            stack.callback(os.close, dfd)
            t._publish_at(dfd, output.name, b"{}", prefix=".diagnostics-")
        self.assertEqual(list(original.iterdir()), [original / output.name])
        self.assertEqual((original / output.name).read_bytes(), b"{}")
        with self.assertRaises(OSError):
            self.db._open_out_dir()
        self.assertEqual(snapshot(self.run_root, self.index.parent), self.before)

    def test_diagnostics_keep_original_descriptor_across_campaign_swap_during_reduction(self):
        original = self.base.with_name("original")
        output = self.out / "diagnostics.json"
        with self.matching_analysis() as (seal, _):
            completed = a._completed

            def swap(*args):
                result = completed(*args)
                self.base.rename(original)
                self.out.mkdir(parents=True)
                return result

            with patch.object(a, "_completed", side_effect=swap):
                summary = self.db.analyze(seal, output)
        actual = original / self.out.name / output.name
        self.assertEqual(e._hash(actual), summary["report_sha256"])
        self.assertEqual(list(self.out.iterdir()), [])

    def test_stop_in_retained_directory_blocks_diagnostics_after_swap(self):
        original = self.base.with_name("original")
        output = self.out / "diagnostics.json"

        def swap(*args):
            self.base.rename(original)
            self.out.mkdir(parents=True)
            (original / self.out.name / "STOP").touch()
            return {}

        with self.matching_analysis() as (seal, report):
            report.side_effect = swap
            with self.assertRaisesRegex(ValueError, "stopped"):
                self.db.analyze(seal, output)
        self.assertFalse((original / self.out.name / output.name).exists())
        self.assertEqual(list(self.out.iterdir()), [])

    def test_diagnostics_replay_refuses_leaf_symlink_inserted_at_link_time(self):
        self.out.mkdir()
        output = self.out / "diagnostics_resolved.json"
        target = self.base / "other.json"
        target.write_bytes(b"{}")
        real_link = os.link

        def insert_link(*args, **kwargs):
            output.symlink_to(target)
            return real_link(*args, **kwargs)

        with contextlib.ExitStack() as stack:
            dfd = self.db._open_out_dir()
            stack.callback(os.close, dfd)
            with patch.object(os, "link", side_effect=insert_link), self.assertRaises(OSError) as error:
                t._publish_at(dfd, output.name, b"{}", prefix=".diagnostics-")
        self.assertEqual(error.exception.errno, errno.ELOOP)
        self.assertEqual(list(self.out.iterdir()), [output])
        self.assertTrue(output.is_symlink())

    def test_diagnostics_replay_rejects_prefilled_fifo_before_read(self):
        self.out.mkdir()
        output = self.out / "diagnostics.json"
        raw = b'{"status":"complete"}'
        os.mkfifo(output)
        with contextlib.ExitStack() as stack:
            writer = os.open(output, os.O_RDWR | os.O_NONBLOCK)
            stack.callback(os.close, writer)
            os.write(writer, raw)
            dfd = self.db._open_out_dir()
            stack.callback(os.close, dfd)
            with self.assertRaisesRegex(ValueError, "Non-regular file"):
                t._publish_at(dfd, output.name, raw, prefix=".diagnostics-")
            self.assertEqual(os.read(writer, len(raw)), raw)
        self.assertEqual(list(self.out.iterdir()), [output])

    def test_no_draw_on_parent_preflight_or_anchor_drift(self):
        wrong = t.TruthStore(self.run_root, self.run_sha, "b"*64, self.out, amendment=None)
        with self.assertRaises(ValueError):
            wrong.describe()
        with self.assertRaises(FileNotFoundError):
            self.db.run([0])
        with patch.object(self.db.source.historical(), "anchor", return_value={"request_key": "a"*64}):
            with self.assertRaisesRegex(ValueError, "anchor"):
                self.db.describe()
        self.db.describe()
        (self.out / "ready.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "preflight"):
            self.db.run([0])
        self.assertFalse(self.calls)

    def test_missing_output_trees_cannot_be_reinitialized(self):
        self.db.describe()
        self.db.run([0])
        for name in ("items", "audits"):
            original, lost = self.out / name, self.base / name
            original.rename(lost)
            with self.assertRaises(ValueError):
                self.db.describe()
            self.assertFalse(original.exists())
            lost.rename(original)
        self.assertEqual(len(self.calls), 2)

    def test_partial_preflight_never_recreates_missing_tree_over_claims(self):
        self.db.describe()
        (self.out / "ready.json").rename(self.base / "marker")
        (self.out / "items").rmdir()
        (self.out / "audits/claim").touch()
        with self.assertRaisesRegex(ValueError, "existing claims"):
            self.db.describe()
        self.assertFalse((self.out / "items").exists())
        self.assertFalse((self.out / "ready.json").exists())
        self.assertFalse(self.calls)

    def test_preflight_rejects_nonregular_manifest_or_marker(self):
        self.db.describe()
        for name in ("manifest.json", "ready.json"):
            path, saved = self.out / name, self.base / name
            path.rename(saved)
            os.mkfifo(path)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Non-regular file"):
                self.db.run([0])
            saved.replace(path)
        self.assertFalse(self.calls)

    def test_interrupted_grid_call_keeps_journal_stop_and_reserve(self):
        self.db.describe()
        original = Problem.audit_ground_truth

        def fail(problem, x, **kwargs):
            if kwargs["split"] == "verification":
                raise RuntimeError("simulated interruption")
            return original(problem, x, **kwargs)

        with patch.object(Problem, "audit_ground_truth", fail), self.assertRaisesRegex(RuntimeError, "interruption"):
            self.db.run([0])
        state = self.db.status()
        self.assertTrue(state["stopped"])
        self.assertEqual(state["failed"], [0])
        self.assertEqual(state["recorded_physical"], e._sum([dict(operating=8000)]))
        self.assertEqual(state["journal_unresolved"], e._sum([dict(law=8000)]))
        self.assertEqual(state["unresolved_upper"], e._sum([dict(operating=8000, law=8000)]))
        self.assertEqual(state["physical_upper"], e._sum([dict(operating=16000, law=8000)]))
        with self.assertRaisesRegex(ValueError, "stopped"):
            self.db.run([1])
        with self.assertRaisesRegex(ValueError, "stopped"):
            self.db.seal()
        self.assertEqual(snapshot(self.run_root, self.index.parent), self.before)

    def test_claim_loss_is_unaccounted_never_retried(self):
        self.db.describe()
        self.db.run([0])
        self.db._dir("truth", 0).rename(self.base / "lost")
        state = self.db.status()
        self.assertEqual((state["claimed"], state["unaccounted"]), ([0], [0]))
        self.assertIsNone(state["physical_upper"])
        with self.assertRaisesRegex(ValueError, "Existing claim"):
            self.db.run([0])
        with self.assertRaisesRegex(ValueError, "stopped"):
            self.db.describe()
        self.assertEqual(len(self.calls), 2)

    def test_unfinished_existing_claim_stops_sibling_shard_before_draws(self):
        self.db.describe()
        sibling = t.TruthStore(*self.args, amendment=self.amendment)
        item = self.db._dir("truth", 0)
        item.mkdir()
        with allocation(5, 0, 1, 1), self.assertRaisesRegex(ValueError, "Existing claim"):
            self.db.run(start=0, end=1, workers=1)
        stop = json.loads((self.out / "STOP").read_bytes())
        self.assertEqual(stop["kind"], "ExistingClaim")
        self.assertEqual(stop["job"], self.db.jobs()[0])
        self.assertEqual(stop["error"], "Existing claim. Never retry automatically")
        self.assertGreater(stop["ended_ns"], 0)
        self.assertTrue(sibling.status()["stopped"])
        with allocation(5, 1, 2, 1), self.assertRaisesRegex(ValueError, "stopped"):
            sibling.run(start=1, end=2, workers=1)
        self.assertEqual(list(item.iterdir()), [])
        self.assertFalse(sibling._dir("truth", 1).exists())
        self.assertFalse(self.calls)

    def test_concurrent_claim_at_mkdir_preserves_first_stop(self):
        self.db.describe()
        item = self.db._dir("truth", 0)
        mkdir = Path.mkdir

        def race(path, *args, **kwargs):
            if path == item:
                mkdir(path)
                (self.out / "STOP").write_bytes(b"first failure")
            return mkdir(path, *args, **kwargs)

        with patch.object(Path, "mkdir", race), self.assertRaisesRegex(ValueError, "Existing claim"):
            self.db.run([0])
        self.assertEqual((self.out / "STOP").read_bytes(), b"first failure")
        self.assertFalse(self.calls)

    def test_sparse_recovery_checks_census_order_and_prior_hash(self):
        self.db.describe()
        self.db.run([0])
        with self.assertRaisesRegex(ValueError, "Reconcile"):
            self.db.run([1])
        indices = [4, 3, 2, 1]
        exits = self.base / "exits.json"
        task = dict(task="synthetic", signature="sig", state="done", exit_code=1)
        proof = dict(stage="truth", run=self.run_sha, parent=self.parent, indices=indices, tasks=[task])

        def describe():
            exits.write_bytes(e._json(proof))
            return self.db.describe(exits=exits, exits_sha=e._hash(exits))

        with self.assertRaisesRegex(ValueError, "successful"):
            describe()
        task.update(exit_code=0, task="other")
        with self.assertRaisesRegex(ValueError, "Missing scheduler"):
            describe()
        task.update(task="synthetic")
        proof["indices"] = [1]
        with self.assertRaisesRegex(ValueError, "pending"):
            describe()
        proof["indices"] = indices
        digest = describe()["recovery_sha"]
        recovery = self.out / f"recovery-{digest}.json"
        self.assertEqual(e._hash(recovery), digest)
        with self.assertRaisesRegex(ValueError, "order"):
            self.db.run(indices[::-1], recovery_sha=digest)
        path = self.db._dir("truth", 0) / "complete.json"
        raw = path.read_bytes()
        path.write_bytes(raw+b" ")
        with self.assertRaisesRegex(ValueError, "Previous receipt"):
            self.db.run(indices, recovery_sha=digest)
        path.write_bytes(raw)
        with patch.object(c, "checked", wraps=c.checked) as checked:
            self.assertEqual(self.db.run(indices, recovery_sha=digest)["completed"], indices)
            self.assertEqual(sum(call.args == (recovery, digest) for call in checked.call_args_list), 1)
            checked.reset_mock()
            self.assertEqual(self.db.seal()["records"], 5)
            self.assertEqual(sum(call.args == (recovery, digest) for call in checked.call_args_list), 1)
        for stage, parent in (("search", self.parent), ("truth", "0"*64)):
            with self.subTest(stage=stage, parent=parent), self.assertRaisesRegex(ValueError, "Wrong recovery"):
                self.db._recovery_plan(stage, parent, digest)
        recovery.write_bytes(recovery.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.db.seal()
        self.assertEqual(len(self.calls), 5)

    def test_batch_shards_reopen_store_with_compact_arguments(self):
        self.db.describe()
        with allocation(5, 0, 5, 1), self.assertRaisesRegex(ValueError, "allocation"):
            self.db.run(start=0, end=5, workers=2)

        def local_stub(fn, *args):
            self.assertIs(fn, t._shard)
            self.assertEqual(args[:4], self.args)
            self.assertEqual(args[-1], self.amendment)
            result = fn(*args)
            return Mock(result=lambda: result)

        with patch.object(t, "ProcessPoolExecutor") as pool, allocation(5, 0, 5, 2):
            pool.return_value.__enter__.return_value.submit.side_effect = local_stub
            result = self.db.run(start=0, end=5, workers=2)
            pool.assert_called_once_with(max_workers=2)
        self.assertEqual(result["completed"], self.indices)
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.db.seal()["physical"]["operating"], 20000)

    def test_verify_recomputes_reconciliation_and_seal_before_analysis(self):
        self.measurements[self.key] = (5., .1)
        digest = self.full()["truth_seal"]
        output = self.out / "diagnostics_resolved.json"
        with self.assertRaisesRegex(ValueError, "Untrusted"):
            self.db.analyze("f"*64, output)
        for name in (t.RECONCILIATION, "seal.json"):
            path = self.out / name
            raw = path.read_bytes()
            path.write_bytes(raw+b" ")
            with self.assertRaisesRegex(ValueError, "Changed"):
                self.db.analyze(digest, output)
            path.write_bytes(raw)
        with patch.object(a, "_history", return_value=([], {})), self.assertRaisesRegex(ValueError, "cohort"):
            self.db.analyze(digest, output)
        self.assertFalse(output.exists())

    def test_seal_refuses_incomplete_orphan_damaged_journal_and_witness(self):
        self.db.describe()
        self.db.run([0])
        with self.assertRaisesRegex(ValueError, "claims"):
            self.db.seal()
        with allocation(5, 1, 5, 1):
            self.db.run(start=1, end=5, workers=1)
        orphan = self.out / "audits" / ("f"*64)
        orphan.mkdir()
        with self.assertRaisesRegex(ValueError, "Orphan"):
            self.db.seal()
        orphan.rename(self.base / "orphan")
        path = self.db._dir("truth", 0)
        fee = path / "fee-0000.json"
        raw = fee.read_bytes()
        fee.write_bytes(raw+b" ")
        with self.assertRaisesRegex(ValueError, "fee log"):
            self.db.seal()
        fee.write_bytes(raw)
        for target in (path, self.out/"audits"/self.key):
            witness = target.with_suffix(".started")
            saved = self.base / witness.name
            witness.rename(saved)
            witness.symlink_to(target/"claimed.json")
            with self.assertRaisesRegex(ValueError, "witness"):
                self.db.seal()
            saved.replace(witness)
        self.assertFalse((self.out / "seal.json").exists())
        self.assertEqual(self.db.seal()["records"], 5)

    def test_seal_binds_payload_to_cache_even_with_rehashed_metadata(self):
        self.db.describe()
        self.db.run(self.indices)
        path = self.db._dir("truth", 0)
        payload, complete = path/"payload.pkl", path/"complete.json"
        packet = pickle.loads(payload.read_bytes())
        packet["deployed_audit"]["mc_objective_mean"] = 5.
        payload.write_bytes(pickle.dumps(packet, protocol=5))
        meta = json.loads(complete.read_bytes())
        complete.write_bytes(e._json(dict(meta, payload=e._hash(payload))))
        with self.assertRaisesRegex(ValueError, "measurement"):
            self.db.seal()
        self.assertFalse((self.out / "seal.json").exists())

    def test_reject_foreign_owner_duplicate_payer_and_counterfeit_origin(self):
        self.db.describe()
        self.db.run(self.indices)
        metadata = [json.loads((self.db._dir("truth", i)/"complete.json").read_bytes()) for i in self.indices]
        for i in (0, 1):
            forged = deepcopy(metadata)
            ref = next(r for r in forged[i]["audits"] if r["key"] == self.key)
            ref["hit"] = not ref["hit"]
            with self.assertRaisesRegex(ValueError, "payment"):
                self.db._audit_owners(forged)
        slot = self.out / "audits" / self.key
        claim = json.loads((slot/"claimed.json").read_bytes())
        original = json.loads((slot/"complete.json").read_bytes())
        for change in (dict(quarantined_cache_miss=False), dict(historical=True), dict(owner="0099")):
            forged = dict(original, **change)
            (slot/"complete.json").write_bytes(e._json(forged))
            (slot/"claimed.json").write_bytes(e._json(dict(claim, owner=forged["owner"])))
            for m in metadata:
                for ref in m["audits"]:
                    if ref["key"] == self.key:
                        ref["sha256"] = e._hash(slot/"complete.json")
            with self.assertRaises(ValueError):
                self.db._audit_owners(metadata)

    def test_corrupted_cache_cannot_be_consumed_by_sibling(self):
        self.db.describe()
        self.db.run([0])
        slot = self.out / "audits" / self.key
        (slot/"audit.pkl").write_bytes(b"damaged")
        with allocation(5, 1, 2, 1), self.assertRaisesRegex(ValueError, "SHA-256"):
            self.db.run(start=1, end=2, workers=1)
        self.assertEqual(self.db.status()["failed"], [1])
        self.assertEqual(len(self.calls), 2)

    def test_cli_describe_run_status_seal(self):
        def cli(action, *extra):
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                t.main([action, "--run-root", str(self.run_root), "--out-root", str(self.out),
                        "--run-sha", self.run_sha, "--verification-seal", self.parent, *extra])
            return json.loads(stdout.getvalue())

        with patch.object(t, "AMENDMENT", self.amendment):
            self.assertEqual(cli("describe")["n_jobs"], 5)
            self.assertEqual(cli("run", "--indices", "0,1,2,3,4")["completed"], self.indices)
            self.assertEqual(cli("status")["complete"], self.indices)
            self.assertEqual(cli("seal")["quarantined_evaluated"], 3)


class SharedAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "audits").mkdir()
        self.req = w.audit_request(GRID, POINTS[1], "verification")
        self.slot = self.root / "audits" / self.req["key"]
        self.history = Mock()
        self.history._outcomes.return_value = {"records": {}}
        self.history.audit.side_effect = AssertionError("Unverified historical reuse")
        self.first, self.second = (self.attempt(i) for i in range(2))
        self.never = Mock(side_effect=AssertionError("Duplicate computation"))

    def attempt(self, i):
        path = self.root / f"{i:04d}"
        path.mkdir()
        return t.Attempt(path, self.root, dict(run="1"*64))

    def compute(self):
        self.first.meter.intent("law", 8000)
        self.first.meter.outcome("law", 8000, 8000, 8000)
        return h._measure(8000, "verification", 3., .02)

    def test_wait_for_marker_then_verify_historical_flag_and_fee(self):
        expected, hit = self.first.resolve(self.history, self.req, self.compute)
        self.assertFalse(hit)
        marker = self.slot / "complete.json"
        hidden = self.root / "hidden"
        marker.rename(hidden)
        with patch.object(t.time, "sleep", side_effect=lambda delay: hidden.rename(marker)) as sleep:
            self.assertEqual(self.second.resolve(self.history, self.req, self.never), (expected, True))
            sleep.assert_called_once_with(.2)
        self.assertEqual(self.first.meter.settled()["law"], 8000)
        self.assertFalse(self.second.meter.events)
        self.assertFalse(self.second.refs[0]["historical"])
        self.assertFalse(json.loads(marker.read_bytes())["quarantined_cache_miss"])

    def test_wait_times_out_or_stops_without_stealing(self):
        self.slot.mkdir()
        with patch.object(t.time, "monotonic", side_effect=[1., 301.]), self.assertRaisesRegex(RuntimeError, "Unfinished"):
            self.first.resolve(self.history, self.req, self.never)
        with patch.object(t.time, "sleep", side_effect=lambda _: (self.root/"STOP").touch()):
            with self.assertRaisesRegex(RuntimeError, "Unfinished"):
                self.second.resolve(self.history, self.req, self.never)
        self.assertFalse(list(self.slot.iterdir()))
        self.never.assert_not_called()

    def test_meter_identity_and_finite_fresh_law_required(self):
        with self.assertRaisesRegex(ValueError, "key"):
            self.first.resolve(self.history, dict(self.req, seed=5), self.never)
        with self.assertRaisesRegex(ValueError, "meter"):
            self.first.resolve(self.history, self.req, lambda: h._measure(8000, "verification", 3., .02))
        self.assertFalse((self.slot / "complete.json").exists())
        other = w.audit_request(GRID, POINTS[2], "verification")

        def missing():
            self.compute()
            return h._measure(8000, "verification", None, .02)

        with self.assertRaisesRegex(ValueError, "objective"):
            self.first.resolve(self.history, other, missing)
        self.assertFalse((self.root / "audits" / other["key"] / "complete.json").exists())

    def test_history_rechecks_request_and_provenance_on_hit(self):
        item = dict(request=self.req, quarantined=False)
        self.history._outcomes.return_value = {"records": {self.req["key"]: item}}
        self.history.audit.side_effect = None
        self.history.audit.return_value = h._measure(8000, "verification", None, .01)
        _, hit = self.first.resolve(self.history, self.req, self.never)
        self.assertTrue(hit)
        self.assertFalse(self.first.meter.events)
        self.history.audit.return_value = h._measure(8000, "verification", None, .02)
        with self.assertRaisesRegex(ValueError, "historical"):
            self.second.resolve(self.history, self.req, self.never)
        item["request"] = dict(self.req, policy=[.4])
        with self.assertRaisesRegex(ValueError, "request"):
            self.second.resolve(self.history, self.req, self.never)
        self.never.assert_not_called()


class Protocol(unittest.TestCase):
    def test_production_constants_match_truth_amendment_v1_and_published_profile(self):
        # The frozen amendment specifies one entry per exceptional key, including duplicates.
        evidence = c.ROOT / "controlled_evidence"
        provenance = json.loads(c.checked(evidence / "provenance.json",
            "f1540a7a4d79966561bfcb96330c380da6b281d884a4a8c596886a11dbb2f588"))
        profile = tuple(sorted((row["domain"], (row["arm"],), row["split"],
                                tuple(sorted(row["requested_for"])), row["draws"])
                               for row in provenance["support"]))
        self.assertEqual(t.QUARANTINED_PROFILE, profile)
        self.assertEqual(t.RELEASE, e._hash(evidence / "server/release.sha256"))
        self.assertEqual(t.RECONCILIATION_ABS_TOL, 1e-12)
        self.assertEqual(t.AMENDMENT, dict(
            id="TRUTH_AMENDMENT_V1",
            release_sha256="e6bdf33701b97d43c9604bd2f6dcca7ed0d3f36ee9558836efd1cabe87760c41",
            run_sha="b57e5607ced8134b421607c9fe65cf1ea1e5feac7def0273ccb4ff5301ce304a",
            verification_seal="cf2f1e6664ee707f1977b11d8601db6c639b1fe93cb183a6998623067f73b2ce",
            historical_index_sha="8f64f93938ceed8887b1b7618ee6d2ba551320c3ec4ec5b050362e3eb43c3f7f",
            audit_index_sha="488362569e65a3b7c849c92718ca16adc669a9f2a316f6542a08f0c573c75e11",
            non_anchor=1133, brand_new=1093, corroborated_historical=32, quarantined_cache_miss=8,
            quarantined_streams=7, fresh=1101, logical_draws=3_894_000,
            physical_draws_min=3_102_000, physical_draws_max=3_696_000,
            quarantined_draws=dict(operating=20_000, law=8_000), quarantined_profile=profile,
            float_abs_tol=1e-12,
        ))

    def test_float_tolerance_is_absolute_inclusive_and_logged_separately(self):
        req = w.audit_request(GRID, POINTS[1], "audit")
        old = h._measure(8000, "audit", 0., 0.)
        for field in ("mc_objective_mean", "mc_violation_prob"):
            for diff, within in ((1e-12, True), (1.01e-12, False)):
                with self.subTest(field=field, diff=diff):
                    row = t._compare(req, old, dict(old, **{field: diff}), [0])
                    self.assertIs(row["matches"][field], False)
                    self.assertIs(row["within_tolerance"][field], within)
                    self.assertFalse(row["comparable_exact_match"])
                    self.assertEqual(row["comparable_within_tolerance"], within)
                    self.assertEqual(row["material_discrepancy"], not within)
        large = dict(old, mc_objective_mean=1e9)
        self.assertTrue(t._compare(req, large, dict(large, mc_objective_mean=1e9 + .001), [0])
                        ["material_discrepancy"])
        with self.assertRaisesRegex(ValueError, "operating objective"):
            t._compare(req, dict(old, mc_objective_mean=None), old, [0])

    def test_count_and_class_are_exact_even_for_missing_law_objective(self):
        req = w.audit_request(GRID, POINTS[1], "verification")
        old = h._measure(8000, "verification", None, .02)
        fresh = h._measure(8000, "verification", 2., .02)
        for field, value in (("mc_violation_count", 161), ("safety_audit_class", "different")):
            with self.subTest(field=field):
                row = t._compare(req, old, dict(fresh, **{field: value}), [0], abs_tol=2.)
                self.assertIs(row["matches"][field], False)
                self.assertIs(row["within_tolerance"][field], False)
                self.assertTrue(row["material_discrepancy"])


class Reduction(unittest.TestCase):
    def test_all_commands_guarded_before_open(self):
        with patch.object(e.socket, "gethostname", return_value="local"), patch.object(e, "Store") as store:
            for action, extra in (("describe", []), ("run", ["--indices", "0"]), ("status", []), ("seal", []),
                                  ("analyze", ["--truth-seal", "x", "--output", "file"])):
                with self.subTest(action=action), self.assertRaisesRegex(ValueError, "scheduleurm"):
                    t.main([action, "--run-root", ".", "--run-sha", "x", "--verification-seal", "y",
                            "--out-root", "z", *extra])
            store.assert_not_called()

    def test_release_manifest_and_contents_are_both_checked(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(c, "ROOT", Path(tmp)):
            directory = c.ROOT / "controlled_extensions"
            directory.mkdir()
            pin = e._new(directory / "sample.py", b"# synthetic")
            digest = e._new(directory / "RELEASE.sha256", f"{pin}  controlled_extensions/sample.py\n".encode())
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                t._release()
            with patch.object(t, "RELEASE", digest):
                t._release()
                (directory / "sample.py").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Changed release"):
                    t._release()

    @staticmethod
    def groups():
        result = {}
        for group, (n, cap) in t.COHORTS.items():
            charge = dict(search=n*136, verification=112*n, operating=cap, law=0)
            result[group] = dict(streams=n, physical=charge.copy(), logical=charge)
        return result

    def test_exact_caps_and_both_fee_directions(self):
        t._budgets(self.groups())
        for group in ("structure", "facsize"):
            for field in ("logical", "physical"):
                broken = self.groups()
                broken[group][field]["law"] += 1
                with self.subTest(group=group, field=field), self.assertRaises(ValueError):
                    t._budgets(broken)
        with patch.object(t, "CAP", 5375999), self.assertRaisesRegex(ValueError, "Total"):
            t._budgets(self.groups())

    def test_full_synthetic_panel_and_atomic_diagnostics(self):
        # Fixed scalars only. The real _report receives both complete paired families.
        new, history = [], []
        rosters = {c.META: [], c.FAC: []}
        for family in (*c.ARCHIVES, a.FAC):
            fac = family == a.FAC
            arms, refs = (c.FALLBACK, c.FAC_REFERENCES) if fac else (c.STRUCTURE, c.REFERENCES)
            for i in range(14 if family == a.GRID else 24):
                for seed in (1, 2):
                    cell = c.Cell(family, i, f"t{i}", seed, seed+10007*i, 99+i)
                    rosters[c.FAC if fac else c.META].append(cell)
                    for j, arm in enumerate(arms + refs):
                        anchor = float(10+i)
                        loss = anchor + j*(1+i)
                        row = a.Observation(cell, arm, loss, anchor, .01, .01,
                                            .02 if family == a.GRID else None, 0, 112, .5,
                                            loss if fac else None, (0, 0, 0, 0, 0) if fac else None)
                        (new if arm in arms else history).append(row)
        self.assertEqual((len(new), len(history)), (784, 708))
        groups = self.groups()
        total = e._sum([g["physical"] for g in groups.values()])
        origins = {k: dict(operating=0, law=0) for k in ("new", "within_batch", "anchor", "primary", "historical")}
        origins["new"]["operating"] = total["operating"]
        costs = dict(stages={"source_fit": {"attempts": 16}}, groups=groups,
                     physical=total, logical=total, audit_origins=origins)
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            source = SimpleNamespace(root=root/"run", index=root/"history/historical.json", pairs=[],
                                     rosters=rosters, index_sha="a"*64, _live=lambda: None)
            stack.enter_context(patch.object(e, "Store", return_value=source))
            stack.enter_context(patch.object(e, "_scheduled"))
            source.root.mkdir()
            (source.root / "truth").mkdir()
            (source.root / "audits").mkdir()
            db = t.TruthStore(source.root, "b"*64, "c"*64, root/"truth_resolved", amendment=None)
            db.root.mkdir()
            db.reconciliation = dict(records=[dict(split="audit", n_eval=2000)],
                                     gate_passed=True, material_discrepancies=0)
            stack.enter_context(patch.object(a, "_completed", side_effect=lambda *_: (new, deepcopy(costs))))
            stack.enter_context(patch.object(a, "_history", return_value=(history, {"prior": 1})))
            stack.enter_context(patch.object(a, "_source_charges", return_value={"source": 2}))
            output = db.root / "diagnostics_resolved.json"
            with patch.object(a, "_report", wraps=a._report) as reducer:
                summary = db.analyze("d"*64, output)
                reducer.assert_called_once_with(new, history, rosters)
            report = json.loads(c.checked(output, summary["report_sha256"]))
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["historical_u3_sources"], {"source": 2})
            self.assertEqual(report["historical_audits"], {"prior": 1})
            self.assertEqual(report["quarantined_reconciliation"], db.reconciliation)
            for cohort, tasks in (("structure", 86), ("facsize", 24)):
                contrasts = report[cohort]["contrasts"]
                self.assertEqual(len(contrasts), 4)
                self.assertTrue(all(r["tasks"] == tasks and 0 <= r["p_holm_4"] <= 1 for r in contrasts))
            self.assertEqual(db.analyze("d"*64, output), summary)
            with self.assertRaisesRegex(ValueError, "replace"):
                db.analyze("e"*64, output)
            self.assertEqual(e._hash(output), summary["report_sha256"])
            costs["stages"]["source_fit"]["attempts"] = 15
            with self.assertRaisesRegex(ValueError, "source-fit"):
                db.analyze("d"*64, output)


if __name__ == "__main__":
    unittest.main()
