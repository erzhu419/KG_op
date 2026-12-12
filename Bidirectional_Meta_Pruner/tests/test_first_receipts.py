"""Stdlib-only replay tests. Run directly under both ordinary and optimized Python."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replication_package"))
import verify_first_receipts as replay  # noqa: E402


class FirstReceiptTests(unittest.TestCase):
    def test_locked_results(self):
        result = replay.verify()
        self.assertEqual((result["n_blocks"], result["n_runs"]), (288, 2880))
        self.assertEqual(result["quality"], dict(GOOD=2048, BAD=43, UNCERTIFIED=787, AMBIGUOUS=2))
        self.assertEqual(result["cs_stops"]["CS-WarmLocPred"],
                         dict(time_limit=74, deterministic_gap=214, conformal_early_stop=0))
        self.assertEqual(result["cs_stops"]["CS-Cold"]["conformal_early_stop"], 19)
        self.assertEqual(result["one_ulp_inversions"], [["mmcn_p1", 16], ["mmcn_p1", 88]])
        for net, counts, n, delta in [("mmcn_p1", (48, 0, 0), 68, 8.39),
                                      ("mcnf_b", (2, 15, 31), 35, -4.08)]:
            paired = result["networks"][net]["test_id"]["eb_vs"]["Nearest-Context"]
            self.assertEqual(tuple(paired[k] for k in ("wins", "ties", "losses")), counts)
            self.assertEqual(n, paired["both_good_blocks"])
            self.assertAlmostEqual(delta, paired["both_good_mean_s"], places=2)
        mm = result["networks"]["mmcn_p1"]["test_id"]
        self.assertEqual(mm["eb_vs"]["Witness-Coord-EB"]["wins"], 46)
        self.assertEqual(mm["arms"]["CS-WarmLocPred"]["by_archive_stops"][1],
                         dict(time_limit=9, deterministic_gap=39, conformal_early_stop=0))
        self.assertEqual(mm["arms"]["CS-WarmLocPred"]["cert_types"],
                         dict(none=24, deterministic_global=72, conformal_early_stop=0))
        self.assertEqual(result["networks"]["mcnf_b"]["test_ood_demand_shift"]["arms"]
                         ["CS-Cold"]["early_quality"]["BAD"], 11)
        self.assertAlmostEqual(mm["arms"]["LP-Thresh-1e-4"]["wall_s"], 5.08, places=2)
        self.assertAlmostEqual(mm["arms"]["LP-Thresh-1e-4"]["score_s"], 8.27, places=2)

    def test_projection_and_manifest_pins(self):
        for pin in ("PROJECTION_SHA", "MANIFEST_SHA"):
            with self.subTest(pin=pin), patch.object(replay, pin, "0" * 64):
                with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                    replay.verify()

    def test_semantic_checks_independent_of_projection_pin(self):
        source = (replay.DATA / "first_receipts.json").read_bytes()
        for label, mutate in [
            ("truncation", lambda b: b.pop()),
            ("duplication", lambda b: b.__setitem__(1, b[0])),
            ("forged digest", lambda b: b[0].update(sha256=b[1]["sha256"])),
            ("target swap", lambda b: b[0].update(target=b[1]["target"])),
            ("missing arm", lambda b: b[0]["arms"].pop(replay.EB)),
            ("incorrect stop", lambda b: b[0]["arms"]["CS-Cold"].__setitem__(1, "time_limit")),
            ("crossed bounds", lambda b: b[0].update(l_ref=b[0]["u_ref"] + 1e-6)),
            ("expired receipt", lambda b: b[0]["arms"][replay.EB][2].__setitem__(0, 31)),
            ("wrong label", lambda b: b[0]["arms"][replay.EB].__setitem__(3, "BAD")),
            ("wrong score", lambda b: b[0]["arms"][replay.EB].__setitem__(4, 0)),
            ("impossible bound", lambda b: b[0]["arms"][replay.EB][2].__setitem__(
                2, 2*b[0]["arms"][replay.EB][2][1])),
            ("excess fixed count", lambda b: b[0]["arms"][replay.EB].__setitem__(5, 999)),
            ("forged proof", lambda b: b[0]["arms"][replay.EB][2].__setitem__(
                slice(3, 5), ["full_domain", "deterministic_global"])),
            ("missing fixed count", lambda b: b[0]["arms"][replay.EB].__setitem__(5, None)),
        ]:
            with self.subTest(label=label):
                packet = json.loads(source)
                mutate(packet["blocks"])
                with self.assertRaises(ValueError):
                    replay.check_packet(packet, replay.DATA)


if __name__ == "__main__":
    unittest.main()
