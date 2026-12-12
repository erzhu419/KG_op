"""Temporary synthetic ledgers and pure stubs only. No scientific imports."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import execution as e

c = e.c
GRID = "OPSD_EuroGrid"


class ModelStub:
    def __init__(self, arm, family):
        self.identity = arm, family

    def checked_model(self, arm, family):
        if self.identity != (arm, family):
            raise ValueError("Mismatched model")


class HistoryStub:
    def prior(self, arm, family):
        return None if arm == "Unary36" else ModelStub(arm, family)

    def anchor(self, cell):
        return {"anchor": cell.task_id}

    def audit(self, req):
        return {"tag": "history"} if req["split"] == "verification" else None


def packet(stage, cell, arm, counts, fees=None, **fields):
    return dict(stage=stage, cell=cell, arm=arm, counts=counts,
                fees=e._sum([counts if fees is None else fees]), **fields)


class WorkerStub:
    def __init__(self):
        self.fits = self.audit_draws = self.searches = 0
        self.fail = False

    def fit_control(self, arm, family, *, meter):
        self.fits += 1
        return ModelStub(arm, family)

    def search(self, cell, arm, roster, prior, plan_b, *, meter):
        self.searches += 1
        if cell not in roster:
            raise ValueError("wrong roster")
        if prior is not None:
            prior.checked_model(arm, cell.family)
        if self.fail:
            meter(search=12)
            raise RuntimeError("Synthetic partial charge")
        meter.intent("search", 136)
        meter.outcome("search", 136, 136, 136)
        return packet("search", cell, arm, {"search": 136})

    def nominate(self, cell, arm, search_output):
        if search_output["stage"] != "search":
            raise ValueError("Missing search")
        return packet("terminal", cell, arm, {"slots": 3, "guard": True})

    def verify(self, cell, arm, nomination, plan_b, *, meter):
        if nomination["stage"] != "terminal":
            raise ValueError("Missing nomination")
        for n in (112, 128):
            meter.intent("verification", n)
            meter.outcome("verification", n, n, n)
        return packet("verification", cell, arm, dict(verification=240, certified=True,
                                                     selected=0, passed=(True, False)))

    def truth(self, cell, arm, verification, plan_b, *, anchor, resolve, meter):
        if anchor["anchor"] != cell.task_id or verification["stage"] != "verification":
            raise ValueError("Missing parent or anchor")
        grid = cell.family == GRID
        n = 8000 if grid else 2000
        fees = {}
        for split in (("audit", "verification") if grid else ("audit",)):
            def compute():
                meter.intent("operating", n)
                self.audit_draws += n
                meter.outcome("operating", n, n, n)
                fees["operating"] = n
                return {"tag": "computed"}
            req = dict(split=split, n_eval=n, policy=[.1], task_id=cell.task_id)
            value, hit = resolve(dict(req, key=e._sha(e._json(req))), compute)
            if split == "verification" and (not hit or value["tag"] != "history"):
                raise ValueError("Expected historical audit")
        return packet("truth", cell, arm, {"operating": n, "law": n if grid else 0}, fees)


class Execution(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"
        self.index = self.root.parent / "history/historical.json"
        self.index.parent.mkdir()
        self.index.write_bytes(b"{}")
        self.hsha = e._hash(self.index)
        self.worker = WorkerStub()
        self.rosters = {
            c.META: (c.Cell(GRID, 0, "grid", 1, 1, 3),),
            c.FAC: (c.Cell("FACSIZE-Ext", 0, "fac", 1, 1, 3, "fp"),),
        }
        def validate(group, cells):
            if cells != self.rosters[group]:
                raise ValueError("Wrong synthetic roster")
        for p in (
            patch.object(e, "_runtime", return_value={"stub": 1}),
            patch.object(c, "cells", self.rosters.__getitem__),
            patch.object(c, "check_roster", validate),
            patch.object(c, "STRUCTURE", c.STRUCTURE[:2]),
            patch.object(c, "FALLBACK", c.FALLBACK[:1]),
            patch.object(c, "ARCHIVES", {GRID: "stub"}),
            patch.object(sys.modules[__package__], "worker", self.worker, create=True),
            patch.object(e, "CAMPAIGN", self.root.parent),
            patch.object(e, "_plan_b", return_value=object()),
            patch.object(e, "_open_history", return_value=HistoryStub()),
            patch.object(e, "_check_requests"),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.sha = e.Store.create(self.root, self.index, self.hsha)["run_sha"]
        self.db = e.Store(self.root, self.sha)
        self.owner = patch.object(e, "_scheduled", return_value={"task": "stub", "node": "stub"})
        self.owner.start()
        self.addCleanup(self.owner.stop)

    def through(self, last):
        parent = self.sha
        for stage in e.ORDER:
            jobs = self.db.describe(stage, parent)
            self.assertEqual(jobs["pending"], jobs["indices"])
            self.db.run(stage, parent, jobs["indices"][::-1])
            result = self.db.seal(stage, parent)
            self.assertEqual(self.db.verify(stage, result["seal"]), result)
            parent = result["seal"]
            if stage == last:
                return result

    def truth_parent(self):
        parent = self.through("verification")["seal"]
        self.db.describe("truth", parent)
        return parent

    def test_truth_requires_successful_global_request_check(self):
        parent = self.through("verification")["seal"]
        with patch.object(e, "_check_requests", side_effect=ValueError("quarantined")) as preflight:
            with self.assertRaisesRegex(ValueError, "quarantined"):
                self.db.describe("truth", parent)
            preflight.assert_called_once_with(self.db, parent)
        with self.assertRaisesRegex(ValueError, "truth preflight"):
            self.db.run("truth", parent, [0])
        self.assertEqual(self.worker.audit_draws, 0)
        self.assertFalse(self.db._dir("truth", 0).exists())
        self.db.describe("truth", parent)
        (self.root / "truth/ready.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "truth preflight"):
            self.db.run("truth", parent, [0])

    def test_full_barriers_and_shared_audit_cache(self):
        report = self.through("truth")
        self.assertEqual(self.worker.fits, 1)
        self.assertEqual(self.worker.searches, 3)
        self.assertEqual(report["logical"], dict(search=0, verification=0, operating=18000, law=16000))
        self.assertEqual(report["physical"], dict(search=0, verification=0, operating=10000, law=0))
        self.assertEqual(report["audit_hits"], 3)
        self.assertEqual(self.worker.audit_draws, 10000)
        self.assertEqual(len(list(self.db.verified_truth(report["seal"]))), 3)
        self.assertEqual(self.db.run("truth", report["parent"], [0])["reused"], [0])
        self.assertEqual(self.worker.audit_draws, 10000)
        with self.assertRaises(ValueError):
            self.db.verify("truth", "f"*64)
        cache = next((self.root / "audits").glob("*/audit.pkl"))
        cache.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.db.verify("truth", report["seal"])

    def test_failed_and_interrupted_claims_never_retried(self):
        source = self.through("source_fit")["seal"]
        self.worker.fail = True
        with self.assertRaisesRegex(RuntimeError, "partial"):
            self.db.run("search", source, [0, 1])
        state = self.db.status("search")
        self.assertEqual((state["failed"], state["pending"], state["stopped"]), ([0], [1, 2], True))
        self.assertEqual(state["recorded_physical"]["search"], 12)
        self.assertEqual(state["physical_upper"]["search"], 136)
        with self.assertRaises(ValueError):
            self.db.run("search", source, [0])
        with self.assertRaises(ValueError):
            self.db.seal("search", source)
        self.assertEqual(self.worker.searches, 1)

    def test_grid_failure_retains_known_draws_and_unresolved_upper(self):
        parent = self.truth_parent()
        def interrupted(*args, meter, **kw):
            meter.intent("operating", 8000)
            meter.outcome("operating", 8000, completed=8000, attempted=8000)
            meter.intent("law", 8000)
            meter.outcome("law", 8000, completed=0, attempted=8000)
            raise RuntimeError("Grid block failed")
        with patch.object(self.worker, "truth", interrupted), self.assertRaisesRegex(RuntimeError, "Grid"):
            self.db.run("truth", parent, [0])
        state = self.db.status("truth")
        self.assertEqual(state["recorded_physical"], e._sum([dict(operating=8000)]))
        self.assertEqual(state["journal_unresolved"], e._sum([dict(law=8000)]))
        self.assertEqual(state["unresolved_upper"], e._sum([dict(operating=8000, law=8000)]))
        self.assertEqual(state["physical_upper"], e._sum([dict(operating=16000, law=8000)]))
        self.assertEqual(state["unfinished"][0]["error"], "RuntimeError")
        self.assertGreaterEqual(state["failed_seconds"], 0)
        self.assertEqual(state["unfinished"][0]["seconds"], state["failed_seconds"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            e.Meter.read(self.db._dir("truth", 0)).settled()

    def test_interrupted_after_intent_and_partial_outcome(self):
        # A durable intent and no outcome models abrupt death without killing a process.
        path = self.db._dir("verification", 0)
        path.mkdir()
        attempt = e.Attempt(path, self.root, {})
        attempt.meter.intent("verification", 112)
        attempt.meter.outcome("verification", 112, 112, 112)
        attempt.meter.intent("verification", 128)
        state = self.db.status("verification")
        self.assertEqual(state["claimed"], [0])
        self.assertEqual(state["recorded_physical"]["verification"], 112)
        self.assertEqual(state["journal_unresolved"]["verification"], 128)
        self.assertEqual(state["unresolved_upper"]["verification"], 268)
        self.assertEqual(state["physical_upper"]["verification"], 380)
        self.assertIsNone(state["unfinished"][0]["seconds"])
        with self.assertRaises(ValueError):
            attempt.finish({}, {}, {"verification": 112}, False)
        attempt.meter.outcome("verification", 128, 8, 24)
        state = self.db.status("verification")
        self.assertEqual(state["recorded_physical"]["verification"], 120)
        self.assertEqual(state["journal_unresolved"]["verification"], 16)
        self.assertEqual(state["unresolved_upper"]["verification"], 260)
        self.assertEqual(state["physical_upper"]["verification"], 380)
        with self.assertRaises(ValueError):
            attempt.finish({}, {}, {"verification": 120}, False)

    def test_contiguous_surviving_prefix_cannot_release_remaining_budget(self):
        path = self.db._dir("verification", 0)
        path.mkdir()
        meter = e.Attempt(path, self.root, {}).meter
        meter.intent("verification", 112)
        meter.outcome("verification", 112, 112, 112)
        meter.intent("verification", 128)
        # The second request may have reached the simulator before the suffix vanished.
        (path / "fee-0002.json").unlink()
        for status in ("claimed", "failed"):
            if status == "failed":
                e._new(path / "failed.json", e._json(dict(kind="Interrupted", seconds=1)))
            state = self.db.status("verification")
            self.assertEqual(state[status], [0])
            self.assertEqual(state["known_lower_bound"]["verification"], 112)
            self.assertEqual(state["journal_unresolved"]["verification"], 0)
            self.assertEqual(state["unfinished"][0]["unresolved_upper"]["verification"], 268)
            self.assertEqual(state["physical_upper"]["verification"], 380)

    def test_bad_or_duplicate_outcomes_and_missing_log(self):
        meter = e.Meter()
        meter.intent("search", 2)
        with self.assertRaises(ValueError):
            meter(search=2)
        for wrong in (("law", 2, 2, 2), ("search", 3, 3, 3), ("search", 2, 2, 1),
                      ("search", 2, 1, 3), ("search", 2, False, 1)):
            with self.assertRaises(ValueError):
                meter.outcome(*wrong)
        meter.outcome("search", 2, 2, 2)
        with self.assertRaises(ValueError):
            meter.outcome("search", 2, 2, 2)
        report = self.through("verification")
        (self.db._dir("verification", 0) / "fee-0001.json").unlink()
        with self.assertRaisesRegex(ValueError, "fee log"):
            self.db.verify("verification", report["seal"])

    def test_duplicate_shards_and_lost_process(self):
        for bad in ([], [0, 0], [-1], [2]):
            with self.assertRaises(ValueError):
                self.db.run("source_fit", self.sha, bad)
        self.db.run("source_fit", self.sha, [0])
        self.assertEqual(self.db.run("source_fit", self.sha, [0])["reused"], [0])
        with self.assertRaises(ValueError):
            self.db.seal("source_fit", self.sha)
        self.db._dir("source_fit", 1).mkdir()
        with self.assertRaisesRegex(ValueError, "Existing claim"):
            self.db.run("source_fit", self.sha, [1])
        self.assertEqual(self.worker.fits, 1)

    def test_direct_sparse_recovery_cannot_step_around_a_lost_worker(self):
        directory = self.db._dir("source_fit", 0)
        directory.mkdir()
        e.Attempt(directory, self.root, {})
        with self.assertRaisesRegex(ValueError, "Reconcile"):
            self.db.run("source_fit", self.sha, [1])
        with self.assertRaisesRegex(ValueError, "Unfinished"):
            self.db.describe("source_fit", self.sha)
        with self.assertRaisesRegex(ValueError, "recovery digest"):
            self.db.batch("source_fit", self.sha, [1], 0, 1, 1)
        with self.assertRaisesRegex(ValueError, "recovery-sha"):
            e.main(["run", "--root", str(self.root), "--run-sha", self.sha,
                    "--stage", "source_fit", "--parent", self.sha, "--indices", "1"])
        self.assertFalse(self.db._dir("source_fit", 1).exists())
        # An ordinary concurrent shard keeps its independent scheduler allocation.
        env = dict(SCHEDULEURM_CPU_TOTAL_ITEMS="2", SCHEDULEURM_CPU_SHARD_START="1",
                   SCHEDULEURM_CPU_SHARD_END="2", SCHEDULEURM_CPU_WORKERS="1")
        with patch.dict(e.os.environ, env):
            self.assertEqual(self.db.batch("source_fit", self.sha, None, 1, 2, 1)["completed"], [1])

    def test_sparse_recovery_binds_complete_exits_and_ordered_original_indices(self):
        parent = self.through("source_fit")["seal"]
        self.db.run("search", parent, [1])
        evidence = self.root.parent / "exits.json"
        task = dict(task="stub", signature="fixture", state="done", exit_code=0)
        def authorize(jobs, record):
            evidence.write_bytes(e._json(dict(run=self.sha, parent=parent, stage="search",
                                               indices=jobs, tasks=[record])))
            return self.db.describe("search", parent, exits=evidence, exits_sha=e._hash(evidence))
        for jobs, record in (([2], task), ([2,0,1], task), ([2,0], dict(task, task="missing")),
                             ([2,0], dict(task, exit_code=1)), ([2,0], dict(task, state="running"))):
            with self.subTest(record=record, jobs=jobs), self.assertRaises(ValueError):
                authorize(jobs, record)
        report = authorize([2, 0], task)
        digest = report["recovery_sha"]
        self.assertEqual(report["recovery_indices"], [2, 0])
        with self.assertRaisesRegex(ValueError, "order"):
            self.db.run("search", parent, [0, 2], recovery_sha=digest)
        with self.assertRaisesRegex(ValueError, "sparse"):
            self.db.batch("search", parent, None, 0, 3, 1)
        for start, i in enumerate([2, 0]):
            env = dict(SCHEDULEURM_CPU_TOTAL_ITEMS="2", SCHEDULEURM_CPU_SHARD_START=str(start),
                       SCHEDULEURM_CPU_SHARD_END=str(start+1), SCHEDULEURM_CPU_WORKERS="1")
            with patch.dict(e.os.environ, env):
                result = self.db.batch("search", parent, [2, 0], start, start+1, 1, recovery_sha=digest)
            self.assertEqual(result["completed"], [i])
            claim = json.loads((self.db._dir("search", i) / "claimed.json").read_bytes())
            self.assertEqual(claim["recovery_sha"], digest)
        receipt = self.db.seal("search", parent)
        self.assertEqual(receipt["physical"]["search"], 408)
        self.assertEqual(self.worker.searches, 3)
        (self.root / "search" / f"recovery-{digest}.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.db.verify("search", receipt["seal"])

    def test_recovery_cannot_start_before_checking_the_last_assigned_claim(self):
        parent = self.through("source_fit")["seal"]
        self.db.run("search", parent, [1])
        evidence = self.root.parent / "exits.json"
        task = dict(task="stub", signature="fixture", state="done", exit_code=0)
        evidence.write_bytes(e._json(dict(run=self.sha, parent=parent, stage="search",
                                          indices=[2, 0], tasks=[task])))
        proof = self.db.describe("search", parent, exits=evidence, exits_sha=e._hash(evidence))
        digest = proof["recovery_sha"]
        interrupted = self.db._dir("search", 0)
        interrupted.mkdir()
        e.Attempt(interrupted, self.root, {})
        with self.assertRaisesRegex(ValueError, "stale recovery"):
            self.db.run("search", parent, [2, 0], recovery_sha=digest)
        env = dict(SCHEDULEURM_CPU_TOTAL_ITEMS="2", SCHEDULEURM_CPU_SHARD_START="0",
                   SCHEDULEURM_CPU_SHARD_END="2", SCHEDULEURM_CPU_WORKERS="1")
        with patch.dict(e.os.environ, env), self.assertRaisesRegex(ValueError, "already claimed"):
            self.db.batch("search", parent, [2, 0], 0, 2, 1, recovery_sha=digest)
        self.assertFalse(self.db._dir("search", 2).exists())
        self.assertEqual(self.worker.searches, 1)

    def test_reopening_store_checks_opaque_history_before_paid_work(self):
        with patch.object(e, "_open_history", side_effect=ValueError("history digest mismatch")):
            with self.assertRaisesRegex(ValueError, "history digest"):
                e.Store(self.root, self.sha)
        self.assertEqual(self.worker.searches, 0)

    def test_hashes_and_order(self):
        with self.assertRaises(FileNotFoundError):
            self.db.run("terminal", self.sha, [0])
        report = self.through("search")
        with self.assertRaises(ValueError):
            self.db.run("terminal", self.sha, [0])
        self.assertFalse(self.db._dir("terminal", 0).exists())
        path = self.db._dir("search", 0)
        fee = path / "fee-0000.json"
        original = fee.read_bytes()
        fee.write_bytes(b'{"search": 135}')
        with self.assertRaisesRegex(ValueError, "fee log"):
            self.db.verify("search", report["seal"])
        fee.write_bytes(original)
        (path / "payload.pkl").write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            self.db.run("terminal", report["seal"], [0])
        with self.assertRaises(ValueError):
            self.db.verify("search", report["seal"])

    def test_cross_run_seal_refused_before_claim(self):
        self.through("source_fit")
        file = self.root / "source_fit" / "seal.json"
        rows = json.loads(file.read_bytes())
        for row in rows:
            row["parent"] = "3"*64
        file.write_bytes(e._json(rows))
        with self.assertRaisesRegex(ValueError, "Wrong run parent"):
            self.db.run("search", e._digest(rows), [0])
        self.assertEqual(self.worker.searches, 0)

    def test_cli_and_registration(self):
        with contextlib.redirect_stdout(io.StringIO()) as results:
            e.main(["describe", "--root", str(self.root), "--run-sha", self.sha,
                    "--stage", "source_fit", "--parent", self.sha])
        self.assertEqual(json.loads(results.getvalue())["indices"], [0, 1])
        self.assertEqual(e.Store.create(self.root, self.index, self.hsha)["run_sha"], self.sha)
        with self.assertRaises(ValueError):
            e.Store.create(self.root.parent / "shadow", self.index, self.hsha)
        with self.assertRaises(ValueError):
            e.Store(self.root, "0"*64)
        self.index.write_bytes(b"drift")
        with self.assertRaises(ValueError):
            self.db.seal("source_fit", self.sha)

    def test_history_copy_does_not_authorize_repayment(self):
        clone = self.root.parent / "copy"
        clone.mkdir()
        other = clone / self.index.name
        other.write_bytes(self.index.read_bytes())
        with self.assertRaisesRegex(ValueError, "unique campaign"):
            e.Store.create(clone / "run", other, self.hsha)
        with self.assertRaisesRegex(ValueError, "unique campaign"):
            e.Store.create(self.root, other, self.hsha)
        self.assertFalse((clone / "run").exists())

    def test_missing_paid_output_not_pending(self):
        report = self.through("source_fit")
        source = self.db._dir("source_fit", 0)
        source.rename(self.root / "lost-output")
        with self.assertRaisesRegex(ValueError, "Existing claim"):
            self.db.run("source_fit", report["parent"], [0])
        self.assertEqual(self.db.status("source_fit")["claimed"], [0])
        self.assertEqual(self.worker.fits, 1)

    def test_lost_paid_search_has_no_finite_reported_upper(self):
        self.through("search")
        self.db._dir("search", 0).rename(self.root / "lost-paid")
        state = self.db.status("search")
        self.assertEqual(state["claimed"], [0])
        self.assertEqual(state["unaccounted"], [0])
        self.assertIsNone(state["recorded_physical"])
        self.assertIsNone(state["unresolved_upper"])
        self.assertIsNone(state["physical_upper"])
        self.assertEqual(state["known_lower_bound"]["search"], 272)
        self.assertIsNone(state["unfinished"][0]["recorded_physical"])

    def test_audit_key_collision_rejected_before_compute(self):
        path = self.db._dir("truth", 0)
        path.mkdir()
        attempt = e.Attempt(path, self.root, {})
        with self.assertRaisesRegex(ValueError, "audit key"):
            attempt.resolve(HistoryStub(), {"key": "0"*64, "policy": [.1]},
                            lambda: self.fail("unexpected attempt"))

    def seed_cache(self, owner, *, historical=False, run=None):
        req = dict(split="audit", n_eval=8000, policy=[.1], task_id="grid")
        key = req["key"] = e._sha(e._json(req))
        slot = self.root / "audits" / key
        slot.mkdir()
        claim = dict(run=run or self.sha, owner=owner, request=req)
        e._new(slot / "claimed.json", e._json(claim))
        e.os.link(slot / "claimed.json", slot.with_suffix(".started"))
        sha = e._new(slot / "audit.pkl", e.pickle.dumps({"tag":"stale"}, protocol=5))
        e._new(slot / "complete.json", e._json(dict(claim, sha256=sha, historical=historical,
                                                    event=None if historical else 0)))

    def test_unowned_restored_cache_cannot_seal_as_all_hits(self):
        parent = self.truth_parent()
        self.seed_cache("9999")
        self.db.run("truth", parent, [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "outside requesting roster"):
            self.db.seal("truth", parent)
        self.assertFalse((self.root / "truth/seal.json").exists())

    def test_historical_cache_must_have_a_verified_source(self):
        parent = self.truth_parent()
        self.seed_cache("0000", historical=True)
        self.db.run("truth", parent, [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "historical audit"):
            self.db.seal("truth", parent)

    def test_cache_from_another_run_refused_before_use(self):
        parent = self.truth_parent()
        self.seed_cache("0000", run="f"*64)
        with self.assertRaisesRegex(ValueError, "request collision"):
            self.db.run("truth", parent, [0])
        self.assertEqual(self.worker.audit_draws, 0)

    def test_truth_verifier_requires_exact_cache_and_witness_set(self):
        report = self.through("truth")
        slot = self.root / "audits" / ("a"*64)
        slot.mkdir()
        with self.assertRaisesRegex(ValueError, "Orphan"):
            self.db.verify("truth", report["seal"])
        slot.rmdir()
        slot.with_suffix(".started").touch()
        with self.assertRaisesRegex(ValueError, "Orphan"):
            self.db.verify("truth", report["seal"])

    def test_paid_cache_must_match_its_exact_fee_pair(self):
        parent = self.truth_parent()
        self.db.run("truth", parent, [0, 1, 2])
        item = self.db._dir("truth", 2) / "complete.json"
        meta = json.loads(item.read_bytes())
        ref, = meta["audits"]
        cache = self.root / "audits" / ref["key"] / "complete.json"
        cache.write_bytes(e._json(dict(json.loads(cache.read_bytes()), event=2)))
        ref["sha256"] = e._hash(cache)
        item.write_bytes(e._json(meta))
        with self.assertRaisesRegex(ValueError, "journal request"):
            self.db.seal("truth", parent)

    def test_local_run_refused_before_claim(self):
        self.owner.stop()
        with patch.object(e.socket, "gethostname", return_value="laptop"):
            with self.assertRaises(ValueError):
                self.db.run("source_fit", self.sha, [0])
            with self.assertRaises(ValueError):
                self.db.batch("source_fit", self.sha, None, 0, 2, 2)
        self.assertFalse(self.db._dir("source_fit", 0).exists())


class SchedulerMetadata(unittest.TestCase):
    def test_sparse_partition_and_mismatched_allocation(self):
        fixture = dict(SCHEDULEURM_CPU_TOTAL_ITEMS="6", SCHEDULEURM_CPU_SHARD_START="1",
                       SCHEDULEURM_CPU_SHARD_END="5", SCHEDULEURM_CPU_WORKERS="2")
        indices = [71, 235, 3, 401, 20, 700]
        with patch.dict(e.os.environ, fixture):
            self.assertEqual(e._partition(indices, 1, 5, 2), [[235, 401], [3, 20]])
            for bad in [(0, 5, 2), (1, 4, 2), (1, 5, 3), (1, 5, 0)]:
                with self.assertRaises(ValueError):
                    e._partition(indices, *bad)
            with self.assertRaises(ValueError):
                e._partition(indices[:-1], 1, 5, 2)
        with self.assertRaises(ValueError):
            e._validate_indices([1, 4, 1], 784)

    def test_every_cli_requires_scheduling(self):
        with patch.dict(e.os.environ, {}, clear=True), patch.object(e, "Store") as store:
            for name in ("init", "describe", "status", "run", "seal", "verify"):
                argv = [name, "--root", "placeholder"]
                if name == "init":
                    argv += ["--historical", "index", "--historical-sha", "sha"]
                else:
                    argv += ["--run-sha", "sha", "--stage", "search"]
                if name in ("describe", "run", "seal"):
                    argv += ["--parent", "sha"]
                if name == "verify":
                    argv += ["--seal", "sha"]
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "scheduleurm"):
                    e.main(argv)
            store.assert_not_called()
            store.create.assert_not_called()

    def test_scheduleurm_markers(self):
        env = dict(SCHEDULEURM_TASK_ID="stub", CUDA_VISIBLE_DEVICES="",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        with patch.dict(e.os.environ, env), patch.object(e.socket, "gethostname", return_value="node006.test"):
            self.assertEqual(e._scheduled(), dict(node="node006", task="stub"))
            for change in ({"SCHEDULEURM_TASK_ID": ""}, {"CUDA_VISIBLE_DEVICES": "1"},
                           {"OPENBLAS_NUM_THREADS": "2"}, {"NUMEXPR_NUM_THREADS": "2"}):
                with patch.dict(e.os.environ, change), self.assertRaises(ValueError):
                    e._scheduled()


class FullRoster(unittest.TestCase):
    def test_all_new_identities_and_canonical_seal(self):
        def synthetic(group):
            counts = {"FACSIZE-Ext": 24} if group == c.FAC else {
                family: 14 if family == GRID else 24 for family in c.ARCHIVES}
            return tuple(c.Cell(family, i, f"stub-{i}", r, 10007*i+r, i+99)
                         for family, n in counts.items() for i in range(n) for r in (1, 2))
        with (tempfile.TemporaryDirectory() as tmp, patch.object(c, "cells", synthetic),
              patch.object(e, "CAMPAIGN", Path(tmp)),
              patch.object(c, "check_roster"), patch.object(e, "_runtime", return_value={}),
              patch.object(e, "_open_history", return_value=HistoryStub())):
            root, index = Path(tmp) / "run", Path(tmp) / "history/historical.json"
            index.parent.mkdir()
            index.write_bytes(b"{}")
            sha = e.Store.create(root, index, e._hash(index))["run_sha"]
            db = e.Store(root, sha)
            self.assertEqual(len(db.jobs("source_fit")), 16)
            self.assertEqual(len(db.jobs("search")), 784)
            rows = [e.s.Receipt(arm, cell, "search", sha, e._sha(str(i).encode()), "complete", search=136)
                    for i, (arm, cell) in enumerate(db.pairs)]
            summary = e.s.check_history(sha, [rows])["search"]
            self.assertEqual(summary["search"], 106624)
            self.assertEqual(e._digest([e.asdict(r) for r in reversed(rows)]), summary["seal"])


if __name__ == "__main__":
    unittest.main()
