"""Deterministic wiring only. No search, scoring, simulation or posterior fit."""

import inspect
import hashlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import adapters as a
from . import contract as c


class Wiring(unittest.TestCase):
    def test_meta_before_and_after_historical_seal(self):
        source = c.ROOT / "v2_or/manifests" / f"{c.META}.json"
        original = c.checked(source, c.MANIFEST)
        copy = (c.ROOT / "paper_artifacts" / c.META / "sealed_manifest.json").read_bytes()
        self.assertTrue(copy.endswith(b"}\n"))
        server = copy[:-1]
        self.assertEqual(hashlib.sha256(server).hexdigest(), c.SEALED_MANIFEST)
        with patch.object(c.Path, "read_bytes", return_value=server):
            self.assertEqual(c.manifest_identity(), (json.loads(original), c.SEALED_MANIFEST))
            self.assertEqual(c.manifest(), json.loads(original))
            with patch.object(c, "MANIFEST", "0" * 64), self.assertRaisesRegex(ValueError, "reconstruct"):
                c.manifest()
            with patch.object(c, "SEALED", "0" * 64), self.assertRaisesRegex(ValueError, "seal"):
                c.manifest()
        for altered in (copy, original[:-1], server.replace(b"516", b"517", 1),
                        server.replace(b"sealed_complete\": true", b"sealed_complete\": false"),
                        server.replace(b"12:09:42", b"12:09:43"),
                        server.replace(c.SEALED.encode(), b"0" * 64)):
            with patch.object(c.Path, "read_bytes", return_value=altered), self.assertRaises(ValueError):
                c.manifest()

    def test_seal(self):
        self.assertIn(c.source_digest(), (c.WIRING, c.SEALED))
        for digest in (c.WIRING, "changed"):
            with self.assertRaises(RuntimeError):
                a._bind(c.require_seal, source_digest=lambda: digest)()
        a._bind(c.require_seal, source_digest=lambda: c.SEALED)()
        with self.assertRaises(ValueError):
            c.checked(__file__, "wrong")
        for files in c.EXTERNAL.values():
            for path, digest in files.items():
                c.checked(c.ROOT / path, digest)
        c.checked(c.ROOT / "paper_artifacts/v2_or_rev10_or_complete_v1/facsize_prior_default.pkl", c.FAC_PRIOR)

    def test_roster_and_caps(self):
        cells = c.cells(c.META)
        with self.assertRaises(ValueError):
            c.check_roster(c.META, cells[:-1])
        for f in c.manifest()["families"]:
            self.assertEqual(c.archive_digest(f["name"]), c.ARCHIVES[f["name"]])
            rows = [r for r in cells if r.family == f["name"]]
            n = 14 if f["name"] == "OPSD_EuroGrid" else 24
            self.assertEqual({(r.index, r.rep_seed) for r in rows},
                             {(i, s) for i in range(n) for s in f["target_eval_seeds"]})
            self.assertTrue(all(r.audit_seed == f["audit_seed_base"] + 997 * r.index for r in rows))
        fac = c.cells(c.FAC)
        self.assertEqual({(r.index, r.rep_seed) for r in fac},
                         {(i, s) for i in range(24) for s in (2046112001, 2046112002)})
        self.assertTrue(all(len(r.fingerprint) == 24 and r.audit_seed == 970000 + 997*r.index for r in fac))
        total = len(cells)*len(c.STRUCTURE) + len(fac)*len(c.FALLBACK)
        self.assertNotIn(c.OPTIONAL, c.STRUCTURE)
        self.assertEqual((total, total*136, total*380, total*516), (784, 106624, 297920, 404544))

    def test_dictionary_and_scopes(self):
        z = np.arange(24, dtype=float).reshape(2, 12) / 3 - 2
        frozen = a.spectral._build_raw_dictionary(z)
        np.testing.assert_array_equal(a.unary(z), frozen[:, :36])
        triple = a.triples(z)
        np.testing.assert_array_equal(triple[:, :36], frozen[:, :36])
        clipped = np.clip(z, -4., 4.)
        for k in range(16):
            i, j = divmod(k, 4)
            np.testing.assert_array_equal(triple[:, 36+k], clipped[:, i]*clipped[:, 8+j]*clipped[:, 4+i])
        with self.assertRaises(ValueError):
            a.unary(z[:, :-1])
        for cls, fn in ((a.Base, a.spectral._build_raw_dictionary), (a.UnaryPrior, a.unary),
                        (a.TriplePrior, a.triples)):
            for name in ("fit", "transform_exposures", "transform_pruned_features"):
                method = getattr(cls, name)
                self.assertIs(method.__globals__["_build_raw_dictionary"], fn)
                self.assertIs(method.__code__, getattr(a.Base, name).__code__)

    def test_one_switch_and_matching(self):
        flags = ("enable_orthogonalization", "enable_sparse_pruning", "enable_lowpass")
        for arm, off in zip((*c.STRUCTURE, c.OPTIONAL), (None, *flags, None), strict=True):
            prior = a._template(arm)
            self.assertEqual([k for k in flags if not getattr(prior, k)], [off] if off else [])
            self.assertTrue(prior.enable_debiasing and prior.active_rank == 8 and not prior.is_fitted)
            settings = a._settings(arm)
            for f in c.manifest()["families"]:
                ref = next(x for x in f["arms"] if x["name"] == c.REFERENCES[0])
                for k in settings.keys() & ref.keys():
                    self.assertEqual(settings[k], ref[k])
                self.assertEqual(settings["acquisition_type"], ref["acquisition"])
        for arm in (*c.FALLBACK, *c.STRUCTURE, c.OPTIONAL):
            kw = a._settings(arm)
            inspect.signature(a.kg.run_tls_olh_kg).bind(None, None, seed=1, **kw)
            self.assertEqual((kw["n0_init"], kw["n_online_steps"], kw["batch_reps"], kw["pool_size"]),
                             (8, 60, 2, 160))
            self.assertEqual(kw["nomination_mode"], "cascade_bellman_3slot")
        for warm, arm in zip((True, False), c.FALLBACK):
            kw = a._settings(arm)
            self.assertEqual(kw["acquisition_type"], "gate_power_vkg")
            self.assertEqual(kw["init_mode"], "balanced_warmstart" if warm else "cold_dct")
            self.assertEqual(kw["proposal_mode"], "adaptive_release" if warm else "local_dct_only")
            self.assertTrue(all(v == warm for k, v in kw.items() if k.startswith("use_source_")))
        with self.assertRaises(ValueError):
            a._settings(c.REFERENCES[0])

    def test_exact_threshold_and_lazy_ties(self):
        _, positive = a.select_single([0, 1.01e-14], lambda: self.fail("unneeded fallback"))
        self.assertEqual((positive["fallback"], positive["chosen_query"]), (False, 1))
        for tiny in (0., 0.9e-14, 1e-14):
            _, tiny_diag = a.select_single([tiny, 0], lambda: [0, 1])
            self.assertEqual(tiny_diag, dict(raw_max=tiny, raw_query=0, fallback=True, chosen_query=1))
        self.assertEqual(a.select_single([0, 0], lambda: [0, 0])[1]["chosen_query"], 0)
        for raw, fallback in (([], []), ([np.nan], [1]), ([0], [1, 2]), ([0], [np.inf])):
            with self.assertRaises(ValueError):
                a.select_single(raw, lambda: fallback)

    def test_reject_cross_family_and_same_name_substitution(self):
        self.assertNotIn("problem", inspect.signature(a.search_only).parameters)
        arm = "Unary36"
        source = "Inventory_CrossHorizon"
        # A flag stub suffices here. Do not fit a model.
        model = a._template(arm)
        model.is_fitted = True
        bound = a.BoundPrior(arm, source, c.ARCHIVES[source], model)
        self.assertIs(bound.checked_model(arm, source), model)
        for other, family in ((arm, "Queueing_CrossHorizon"), ("NoPruning", source)):
            with self.assertRaises(ValueError):
                bound.checked_model(other, family)
        with self.assertRaises(ValueError):
            a.BoundPrior(arm, source, "changed", model).checked_model(arm, source)

    def test_private_hooks_and_stop(self):
        self.assertIs(a._fallback.__code__, a.kg.score_eligible_cascade_kg.__code__)
        self.assertEqual(a._fallback.__globals__["_ECKG_OUTER_32"].shape, (0, 4))
        self.assertEqual(a.kg._ECKG_OUTER_32.shape, (16, 4))
        for shared in (False, True):
            hooks = a._engine(shared, []).__globals__
            self.assertIs(hooks["score_eligible_cascade_kg"], a.kg.score_eligible_cascade_kg)
            self.assertEqual(hooks["score_gate_power_vkg"] is a.kg.score_gate_power_vkg, not shared)
            with self.assertRaises(a._TerminalInputs) as stop:
                hooks["build_feasible_aware_shortlist"](candidate_pool=("sentinel",))
            self.assertEqual(stop.exception.args[0]["candidate_pool"], ("sentinel",))
            with self.assertRaises(RuntimeError):
                hooks["verify_and_deploy_shortlist"]()
            self.assertIsNot(hooks["verify_and_deploy_shortlist"], a.kg.verify_and_deploy_shortlist)

    def test_fac_context_with_stubs(self):
        model = a.kg.TemperedHierarchicalHVDModel
        candidates = [[.25], [.75]]
        fake = SimpleNamespace(run_tls_olh_kg=a.kg.run_tls_olh_kg,
                               generate_dynamic_candidate_pool=lambda *args: (candidates, "exp"),
                               score_gate_power_vkg=lambda *args, **kw: [0., 0.])
        def fallback(pred, scorer, cands, exps, **kw):
            self.assertEqual((pred, scorer, cands, exps), ("pred", model, candidates, "exp"))
            self.assertEqual(kw, dict(alpha=.05, batch_reps=2, status_quo_obj=1.))
            return [0., 1.]
        trace = []
        hooks = a._bind(a._engine, kg=fake, _fallback=fallback)(True, trace).__globals__
        hooks["generate_dynamic_candidate_pool"]("problem", model, "prior", "rng")
        scores = hooks["score_gate_power_vkg"]("pred", common_target_screen=False,
                                                alpha=.05, batch_reps=2, status_quo_obj=1.)
        self.assertEqual((scores.argmax(), trace[0]["raw_query"], trace[0]["chosen_query"]), (1, 0, 1))
        self.assertNotEqual(trace[0]["raw_policy_sha"], trace[0]["chosen_policy_sha"])

    def test_duplicate_candidate_at_cutoff_retains_frozen_mask_order(self):
        # The last matching model key is masked. The stub supplies the resulting
        # Stage A vector without scoring or reconstructing a real posterior.
        from .worker import step_changes
        model = a.kg.TemperedHierarchicalHVDModel
        candidates = [[.25], [.75], [.75]]
        fake = SimpleNamespace(run_tls_olh_kg=a.kg.run_tls_olh_kg,
                               generate_dynamic_candidate_pool=lambda *args: (candidates, []),
                               score_gate_power_vkg=lambda *args, **kw: [0., 0., 1e-14])
        trace = []
        score = lambda *args, **kw: [0., 1e-9, 0.]
        hooks = a._bind(a._engine, kg=fake, _fallback=score)(True, trace).__globals__
        hooks["generate_dynamic_candidate_pool"]("stub", model)
        for offset, expected in ((0., (True, False, False)), (1e-10, (True, True, False))):
            candidates[2][0] = .75 + offset
            scores = hooks["score_gate_power_vkg"]("stub", common_target_screen=False)
            self.assertEqual((scores.argmax(), trace[-1]["raw_query"], trace[-1]["chosen_query"]), (1, 2, 1))
            self.assertEqual(step_changes(trace[-1]), expected)
