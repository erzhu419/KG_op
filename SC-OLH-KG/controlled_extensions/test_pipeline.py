"""Cross the actual store, worker, journal, lookup and reporting boundaries on tiny stubs."""
import contextlib
from pathlib import Path
import tempfile
from types import SimpleNamespace as Stub
import unittest
from unittest.mock import patch

from . import analysis, contract as c, execution as e, historical as h, worker as w
from .test_execution import ModelStub
from .test_worker import GRID, FAC, POINTS, ROLES, _verification, _step


class CounterStub:
    def __init__(self):
        self.search_calls = self.verification_calls = self.audit_calls = 0
        self.attempted_calls = {}

    def count(self, split, n):
        self.attempted_calls[split] = self.attempted_calls.get(split, 0) + n
        setattr(self, split+"_calls", self.attempted_calls[split])

    def simulate_replications(self, x, reps, rng, *, split):
        self.count(split, reps)

    def domain_heuristic_anchor(self):
        return [.95, .6]

    def audit_ground_truth(self, x, *, n_eval, seed, split):
        if split != "audit":
            raise AssertionError("Verification-law measurement must be reused")
        self.count(split, n_eval)
        return h._measure(n_eval, split, 2., .02)


def _engine(*args):
    raise AssertionError("The private worker hook must override this symbol")


def _fake_search(cell, arm, *, roster, prior, plan_b):
    steps = []
    inputs = _engine(bool(plan_b), steps)(CounterStub())
    return inputs, steps


def _fake_engine(shared, steps):
    def run(p):
        for i in range(68):
            p.simulate_replications(POINTS[i % 3], 2, None, split="search")
        if shared:
            steps.extend(_step(1) for _ in range(60))
        records = [Stub(n_reps=n, x_norm=x) for x, n in zip(POINTS, (130, 2, 4))]
        return dict(initial_records=records, candidate_pool=POINTS, alpha=.05,
                    nomination_mode="cascade_bellman_3slot")
    return run


def _verify(p, shortlist, **kw):
    for slot, n in enumerate((112, 128)):
        p.simulate_replications(shortlist[slot][1], n, None, split="verification")
    return _verification((True, True), 1)


class Pipeline(unittest.TestCase):
    def test_closed_chain_on_tiny_records(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            index = h.Index()
            index.files["earlier"] = "a"*64
            index.files["decision"] = "b"*64
            index.bind("earlier", [h.ART / "decision"], "synthetic", chain=True)
            for cell in (GRID, FAC):
                index.anchor(cell, 3., .2, CounterStub().domain_heuristic_anchor())
                index.add(cell, POINTS[0], "audit", 1., .04, "earlier")
            index.add(GRID, POINTS[1], "verification", None, .01, "earlier")
            self.assertEqual(index.finalize(), 0)
            doc = root / "history/historical.json"
            doc.parent.mkdir()
            digest = e._new(doc.with_name("audit-index.json"), e._json(vars(index)))
            meta = dict(anchors=2, keys=3, files=2, truth_sha=digest)
            pin = e._new(doc, e._json(meta))
            rosters = {c.META: (GRID,), c.FAC: (FAC,)}
            for obj, name, value in (
                (c, "STRUCTURE", ("Unary36",)), (c, "ARCHIVES", {GRID.family: "mock"}),
                (c, "FALLBACK", (c.FALLBACK[0],)), (c, "cells", rosters.__getitem__),
                (c, "check_roster", lambda group, cells: None), (e, "CAMPAIGN", root),
                (e, "_runtime", lambda: {}), (e, "_plan_b", lambda: True),
                (e, "_scheduled", lambda: {"node":"stub","task":"stub"}),
                (h, "_accept", lambda doc: None), (w, "_problem", lambda *args: CounterStub()),
                (w, "fit_control", lambda arm,family,**kw: ModelStub(arm,family)),
                (w.a, "_guard", lambda: None), (w.a, "search_only", _fake_search),
                (w.a, "_engine", _fake_engine), (w.a.kg, "verify_and_deploy_shortlist", _verify),
                (w.a.kg, "build_feasible_aware_shortlist", lambda **kwargs: zip(ROLES, POINTS))):
                stack.enter_context(patch.object(obj, name, value))
            run = e.Store.create(root/"run", doc, pin)["run_sha"]
            db = e.Store(root/"run", run)
            parent = run
            for stage in e.ORDER:
                if stage == "truth":
                    h.check_requests(db, parent)
                    key = w.audit_request(GRID, POINTS[1], "verification")["key"]
                    with patch.dict(db.historical()._outcomes()["records"][key], quarantined=True):
                        with self.assertRaisesRegex(ValueError, "quarantined"):
                            h.check_requests(db, parent)
                jobs = db.describe(stage, parent)["pending"]
                db.run(stage, parent, jobs)
                parent = db.seal(stage, parent)["seal"]
                if stage != "truth":
                    self.assertIsNone(db.historical()._truth)
            rows, report = analysis._completed(db, parent)
            self.assertEqual(len(rows), 2)
            self.assertEqual(report["physical"], dict(search=272, verification=480, operating=10000, law=0))
            self.assertEqual(report["logical"], dict(search=272, verification=480, operating=20000, law=8000))
            self.assertEqual(report["historical_law_objective_not_retained"], 1)
            self.assertEqual(report["audit_origins"]["historical"], dict(operating=10000, law=8000))
            self.assertEqual(report["audit_origins"]["new"], dict(operating=10000, law=0))
            self.assertEqual(rows[0].law_prob, .01)
            self.assertEqual(rows[1].telemetry, (60, 60, 60, 60, 60))
