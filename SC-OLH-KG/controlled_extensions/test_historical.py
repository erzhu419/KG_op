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
