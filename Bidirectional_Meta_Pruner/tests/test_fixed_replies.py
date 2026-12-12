"""Deterministic contrasts with the frozen calibration panels."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"replication_package"))
from verify_fixed_replies import evidence_path, initial_backup, verify


class FixedReplyTests(unittest.TestCase):
    def test_exclusions(self):
        samples = [(7, 5., "proven_excluded", 202., 102.),
                   (11, 6., "proven_excluded", 109., 110.),
                   (13, 5., "unresolved", 114., 100.),
                   (14, 11., "found", 100., 98.)]
        self.assertEqual(evidence_path(100., 15, samples),
                         [(0, 0, 15)]+[(i, 8, 15) for i in range(1, 5)])
        with self.assertRaisesRegex(ValueError, "Invalid exclusion"):
            evidence_path(100., 15, [(7, 5., "proven_excluded", 102., 101.)])

    def test_retention(self):
        self.assertEqual(initial_backup()["partial"], {"erase": 0, "retain": 53,
                                                      "touched": 11, "retain_touched": 4})

    def test_frozen_panels(self):
        result = verify()
        p = result["panels"]
        m = result["pilot_contrasts"]
        self.assertEqual(m["upper_lower_intersection_union"], [58, 3, 1, 60])
        self.assertAlmostEqual(m["full_log_common_service_s"], .05331495, places=7)
        self.assertAlmostEqual(m["full_log_separate_service_s"], .00085948, places=7)
        self.assertLess(m["independent_probes_s"], m["independent_including_overhead_s"])
        self.assertEqual(p["sioux_falls"]["recorded"]["erase"]["calls"], 16)
        self.assertIsNone(p["sioux_falls"]["inner"]["ordinary"]["calls"])
        self.assertEqual(p["pilot_full"]["inner"]["erase"]["calls"], 17)
        self.assertEqual(p["mcnf_b_0"]["recorded"]["erase"]["hi"], 15)
        self.assertEqual(p["mcnf_b_0"]["recorded"]["retain"]["hi"], 8)


if __name__ == "__main__":
    unittest.main()
