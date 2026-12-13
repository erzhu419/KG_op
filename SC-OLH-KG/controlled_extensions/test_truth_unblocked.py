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

    def __init__(self, cell, calls):
        self.cell, self.calls = cell, calls
        self.search_calls = self.verification_calls = self.audit_calls = 0
        self.attempted_calls = {}

    def domain_heuristic_anchor(self):
        return anchor_policy(self.cell)

    def audit_ground_truth(self, x, *, n_eval, seed, split):
        self.calls.append((w.audit_request(self.cell, x, split)["key"], seed, n_eval))
        self.audit_calls += n_eval
        self.attempted_calls["audit"] = self.audit_calls
        return h._measure(n_eval, split, 2., .02)


class Campaign(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.base = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.run_root = self.base / "run"
        self.out = self.base / "truth_resolved"
        self.index = self.base / "history/historical.json"
        self.index.parent.mkdir()
        self.calls = []
        rosters = {c.META: (GRID, GRID2), c.FAC: (FAC,)}
        for obj, name, value in (
            (e, "CAMPAIGN", self.base), (e, "_runtime", lambda: {}),
            (e, "_scheduled", lambda: dict(node="node001", task="synthetic")),
            (e, "_plan_b", lambda: True), (h, "_accept", lambda doc: None),
            (w.a, "_guard", lambda: None), (w, "_problem", lambda cell, pb: Problem(cell, self.calls)),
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
        self.db = t.TruthStore(*self.args)
        self.before = snapshot(self.run_root, self.index.parent)
        self.indices = list(range(5))
        self.key = w.audit_request(GRID, POINTS[1], "audit")["key"]
        self.law_key = w.audit_request(GRID, POINTS[1], "verification")["key"]

    def full(self):
        self.db.describe()
        self.db.run(self.indices)
        return self.db.seal()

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
        self.assertEqual(records["exact_matches"], 1)
        by_key = {r["key"]: r for r in records["records"]}
        op, law = by_key[self.key], by_key[self.law_key]
        self.assertEqual(op["indices"], [0, 1])
        self.assertEqual((op["obj_diff"], op["count_diff"], op["exact_match"]), (-3., -640, False))
        self.assertAlmostEqual(op["prob_diff"], -.08)
        self.assertFalse(op["matches"]["safety_audit_class"])
        self.assertIsNone(law["historical"]["mc_objective_mean"])
        self.assertIsNone(law["obj_diff"])
        self.assertEqual(law["fresh"]["mc_objective_mean"], 2.)
        self.assertFalse(law["exact_match"])
        self.assertTrue(law["matches"]["mc_violation_prob"])
        slot = self.out / "audits" / self.key
        meta = json.loads((slot / "complete.json").read_bytes())
        self.assertEqual((meta["owner"], meta["event"]), ("0001", 0))
        self.assertIs(meta["historical"], False)
        self.assertIs(meta["quarantined_cache_miss"], True)
        self.assertTrue(t._witness(slot))
        self.assertEqual(snapshot(self.run_root, self.index.parent), self.before)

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
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, "overlap"):
                t.TruthStore(*self.args[:3], root)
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
                t.TruthStore(*self.args[:3], root)
        for name in ("dispatch", "preflight-attempts", "pretruth_report_v1", "truth_resolved"):
            path = self.base / name
            path.symlink_to(other)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Indirect"):
                t.TruthStore(*self.args)
            if path == self.out:
                with self.assertRaisesRegex(ValueError, "Indirect"):
                    t.TruthStore(*self.args[:3], other)
            path.unlink()
        self.assertFalse(list(other.iterdir()))
        self.assertEqual(snapshot(self.run_root, self.index.parent), self.before)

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
            if path == self.out:
                self.out.rename(original)
                self.out.symlink_to(self.run_root)
            return fd

        with patch.object(os, "open", side_effect=swap_after_open):
            self.db._publish_diagnostics(output, b"{}")
        self.assertEqual(list(original.iterdir()), [original / output.name])
        self.assertEqual((original / output.name).read_bytes(), b"{}")
        with self.assertRaises(OSError):
            self.db._publish_diagnostics(output, b"{}")
        self.assertEqual(snapshot(self.run_root, self.index.parent), self.before)

    def test_diagnostics_replay_refuses_leaf_symlink_inserted_at_link_time(self):
        self.out.mkdir()
        output = self.out / "diagnostics_resolved.json"
        target = self.base / "other.json"
        target.write_bytes(b"{}")
        real_link = os.link

        def insert_link(*args, **kwargs):
            output.symlink_to(target)
            return real_link(*args, **kwargs)

        with patch.object(os, "link", side_effect=insert_link), self.assertRaises(OSError) as error:
            self.db._publish_diagnostics(output, b"{}")
        self.assertEqual(error.exception.errno, errno.ELOOP)
        self.assertEqual(list(self.out.iterdir()), [output])
        self.assertTrue(output.is_symlink())

    def test_no_draw_on_parent_preflight_or_anchor_drift(self):
        wrong = t.TruthStore(self.run_root, self.run_sha, "b"*64, self.out)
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
        with self.assertRaisesRegex(ValueError, "Unfinished"):
            self.db.describe()
        self.assertEqual(len(self.calls), 2)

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
            db = t.TruthStore(source.root, "b"*64, "c"*64, root/"truth_resolved")
            db.root.mkdir()
            db.reconciliation = dict(records=[dict(split="audit", n_eval=2000)])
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
