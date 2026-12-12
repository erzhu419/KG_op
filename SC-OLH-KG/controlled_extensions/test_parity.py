"""Preflight control flow only. Frozen scoring functions are never imported here."""

import json
from types import SimpleNamespace as Stub
import unittest
from unittest.mock import patch

import numpy as np

from . import parity


def _single(pred, **kwargs):
    return np.array([0., 0., .1 if pred.cov_obj[2, 2] else 0.])


def _fallback(pred, view, *args, **kwargs):
    n = len(view.unique_records)
    if not n:
        return _single(pred)
    return np.array([0., 0., 0. if n == 3 else (5.024e-10 if pred.mean_obj[2] < 1. else 8e-13)])


def _cascade(pred, view, *args, return_diagnostics=False, **kwargs):
    if not view.unique_records:
        return (_single(pred), {}) if return_diagnostics else _single(pred)
    raw = np.array([0., 0., .5 if pred.mean_obj[2] < 1. else 0.])
    direct = raw if raw.max() else _fallback(pred, view)
    return (raw, dict(chosen_query=int(direct.argmax()))) if return_diagnostics else direct


def _select(scores, fallback):
    hit = bool(scores.max() <= 1e-14)
    used = fallback() if hit else scores
    return used, dict(fallback=hit, chosen_query=int(used.argmax()),
                      raw_max=float(scores.max()), raw_query=int(scores.argmax()))


def fake_backend():
    kg = Stub(NominalTrajectoryExposure=Stub, JointPosteriorPrediction=Stub,
              SufficientStatsRecord=Stub, TemperedHierarchicalHVDModel=Stub(_policy_key=None),
              score_gate_power_vkg=_single, score_eligible_cascade_kg=_cascade)
    return Stub(kg=kg, _fallback=_fallback, select_single=_select, c=Stub(SEALED="stub"))


class Parity(unittest.TestCase):
    def setUp(self):
        self.backend = fake_backend()
        with_backend = patch.object(parity, "_backend", return_value=self.backend)
        schedule = patch.object(parity, "_scheduled", return_value={"node": "stub"})
        self.load = with_backend.start()
        self.schedule = schedule.start()
        self.addCleanup(with_backend.stop)
        self.addCleanup(schedule.stop)

    def test_guard_precedes_import(self):
        self.schedule.side_effect = RuntimeError("unscheduled")
        with self.assertRaisesRegex(RuntimeError, "unscheduled"):
            parity.run()
        self.load.assert_not_called()

    def test_four_branches_and_positive_subcase(self):
        out = json.loads(json.dumps(parity.run(), allow_nan=False))
        self.assertEqual((out["simulation_calls"], out["fits"]), (0, 0))
        self.assertFalse(out["direct_scores_are_unconditional_fallback"])
        cases = out["cases"]
        self.assertEqual(set(cases), {"zero_innovation_revisit", "all_zero", "positive", "no_eligible"})
        self.assertEqual(cases["all_zero"]["chosen_query"], 0)
        self.assertEqual(cases["zero_innovation_revisit"]["chosen_query"], 2)
        self.assertFalse(cases["positive"]["single"]["fallback"])
        self.assertTrue(cases["positive"]["admission"]["fallback"])

    def test_opaque_evidence_cannot_replace_numeric_proof(self):
        cases = parity.run()["cases"]
        parity.validate_cases(cases)
        for k, v in [("selected", [0., 0., 1.]), ("raw_max", 1.), ("chosen_query", 1),
                     ("stage_a", [float("nan")] * 3), ("cascade_returned", [1., 0., 0.])]:
            altered = json.loads(json.dumps(cases))
            altered["positive"]["admission"][k] = v
            with self.assertRaises(ValueError):
                parity.validate_cases(altered)
        cases["no_eligible"] = {}
        with self.assertRaises(ValueError):
            parity.validate_cases(cases)

    def test_detect_direct_substitution(self):
        self.backend._fallback = _cascade
        with self.assertRaisesRegex(RuntimeError, "positive_admission"):
            parity.run()

    def test_detect_mask_drift(self):
        self.backend._fallback = lambda *a, **kw: _fallback(*a, **kw) + np.array([0., 1e-13, 0.])
        with self.assertRaisesRegex(RuntimeError, "zero_innovation_revisit"):
            parity.run()

    def test_reject_unexercised_positive_case(self):
        self.backend.kg.score_gate_power_vkg = lambda *a, **kw: np.zeros(3)
        with self.assertRaisesRegex(RuntimeError, "positive_single"):
            parity.run()
