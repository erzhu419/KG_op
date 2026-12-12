"""Wiring checks only. Never load a predictor, solver, archive or reference."""
import ast
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import postseal_grid as grid  # noqa: E402


def cuts(count):
    return np.zeros(3), np.array([0.] * count + [1.] * (3 - count)), count


def old(count, t):
    return [t + 0.5, None, [t, 10., 9.99, "restricted_domain", "restricted_conformal", None],
            "GOOD", t, count, True]


class GridTests(unittest.TestCase):
    def test_index_and_pins(self):
        unique = set()
        for i in range(192):
            family, a, blk, item = grid._index(i)
            self.assertEqual((a, item), (i // 48 % 2, 360 + i % 48))
            self.assertEqual(blk, 72 * a + i % 48)
            unique.add((family, a, item))
        self.assertEqual(len(unique), 192)
        for i in (-1, 192, None, True, 2.0):
            with self.assertRaises(ValueError):
                grid.run(i, Path("/unused"))
        with self.assertRaises(ValueError):
            grid.run(0, Path("relative"))
        for i in (0, 47, 48, 95, 96, 143, 144, 191):
            b, _, inputs = grid._packet(i)
            self.assertEqual(b["seed"], (42100000 if i < 96 else 41100000) + i % 48)
            self.assertTrue(inputs[0][0].endswith(f"stage1/item_{360+i%48:04d}.pkl"))
            self.assertTrue(inputs[1][0].endswith(f"stage2/archive_{i//48%2}_bundle.pkl"))
        for pin in ("RECEIPTS_SHA", "MANIFEST_SHA"):
            with patch.object(grid, pin, "0" * 64), self.assertRaisesRegex(ValueError, "SHA-256"):
                grid._packet(0)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            grid._read(Path(__file__), "0" * 64)

    def test_code_and_threshold_pins(self):
        tree = ast.parse((grid.ROOT / "experiments/run_optionc_study2_confirmation.py").read_text())
        files = next(ast.literal_eval(n.value) for n in tree.body
                     if isinstance(n, ast.AnnAssign) and n.target.id == "CANONICAL_CODE_FILES")
        digest = hashlib.sha256()
        for name in files:
            digest.update(name.encode() + b"\0" + (grid.ROOT / name).read_bytes() + b"\0")
        self.assertEqual(digest.hexdigest(), grid.CODE_SHA)
        for (family, a), (gw, go, g) in grid.THRESHOLDS.items():
            bundle = dict(family=family, archive_id=a, spec_witness_eb=SimpleNamespace(threshold_value=gw),
                          spec_optset_eb=SimpleNamespace(threshold_value=go))
            frozen = SimpleNamespace(OPTSET_GAMMA_GRID=[gw, gw + 1e-10, g])
            self.assertEqual(grid._thresholds(frozen, 1e-9, bundle), (gw, go, g))
            bundle["spec_optset_eb"].threshold_value = 0.
            with self.assertRaisesRegex(ValueError, "Calibration"):
                grid._thresholds(frozen, 1e-9, bundle)

    def setUp(self):
        self.f = Mock(np=np, HIGHS_DET_2PCT_GAP=0.019, EPS_R_TARGET=0.009, R_TARGET=0.02)
        self.f.record_mcnf_solver_trace.return_value = SimpleNamespace(
            incumbent_events=["inc"], bound_events=["bound"], wall_sec=5.0)
        self.f.evaluate_arm_trace_atomic.return_value = {
            "primary_receipt": None, "primary_quality_label": "UNCERTIFIED", "y_primary": 30.}
        self.bundle = {"ens_eb": Mock()}
        self.bundle["ens_eb"].predict_p_arc.return_value = np.array([.2, .1, .3])
        self.block = {"arms": {grid.WITNESS: old(2, 7.), grid.OPTSET: old(3, 4.)},
                      "l_ref": 9.98, "u_ref": 10.}
        self.fields = ["decision_time_sec", "incumbent_u", "bound_l", "bound_scope",
                       "cert_type", "pred_gap"]

    def serve(self, count=1, equal=False):
        gamma = (3., 4. if equal else 2., 4.)
        masks = {3.: cuts(2), 2.: cuts(3), 4.: cuts(count)}
        self.f.export_optset_gamma_cuts.side_effect = lambda p, g: masks[g]
        with patch.object(grid.time, "monotonic", side_effect=[12., 12.5]):
            return grid._serve(self.f, "inst", self.bundle, gamma, np.zeros(3), self.block, self.fields)

    def test_reuse_is_by_mask_then_exact_threshold_priority(self):
        result = self.serve(count=2)
        self.assertEqual(result["source_reused"], grid.WITNESS)
        self.assertEqual(result["primary_receipt"]["decision_time_sec"], 7.)
        self.assertEqual(result["wall_sec"], 7.5)
        self.block["arms"][grid.OPTSET] = old(2, 12.)
        result = self.serve(count=2, equal=True)
        self.assertEqual(result["source_reused"], grid.OPTSET)
        self.assertEqual(result["y_primary"], 12.)
        self.f.record_mcnf_solver_trace.assert_not_called()

    def test_distinct_new_mask_deadline_and_scope(self):
        for n in (0, 1):
            result = self.serve(count=n)
            self.assertIsNone(result["source_reused"])
            self.assertEqual((result["overhead_sec"], result["wall_sec"], result["y_primary"]), (.5, 5., 30.))
            self.f.extract_mcnf_predecision_features.assert_called_with("inst", deadline_monotonic=42.)
            kwargs = self.f.record_mcnf_solver_trace.call_args.kwargs
            self.assertEqual((kwargs["time_limit"], kwargs["arm_start_monotonic"], kwargs["dt"]),
                             (30., 12., .25))
            self.assertAlmostEqual(kwargs["mip_rel_gap"], .009 - 1e-6 if n else .019)
            self.f.evaluate_arm_trace_atomic.assert_called_with(
                ["inc"], ["bound"], 10., 9.98, .02, .009 if n else .02,
                is_restricted_cert=bool(n), cert_type_restricted="restricted_conformal", budget_sec=30.)

    def test_count_retention_and_nesting_drift_prevent_solves(self):
        with self.assertRaisesRegex(ValueError, "nested"):
            self.serve(count=3)
        for idx, wrong in ((5, 1), (6, False)):
            self.block["arms"][grid.WITNESS] = old(2, 7.)
            self.block["arms"][grid.WITNESS][idx] = wrong
            with self.assertRaisesRegex(ValueError, "retention"):
                self.serve()
        self.f.record_mcnf_solver_trace.assert_not_called()

    def test_timeout_and_late_receipt(self):
        self.f.extract_mcnf_predecision_features.side_effect = TimeoutError
        result = self.serve()
        self.assertEqual(result["primary_quality_label"], "UNCERTIFIED")
        self.assertEqual(result["y_primary"], 30.)
        self.f.record_mcnf_solver_trace.assert_not_called()
        self.f.extract_mcnf_predecision_features.side_effect = None
        self.block["arms"][grid.WITNESS] = old(2, 30.1)
        with self.assertRaisesRegex(ValueError, "clock"):
            self.serve(count=2)


if __name__ == "__main__":
    unittest.main()
