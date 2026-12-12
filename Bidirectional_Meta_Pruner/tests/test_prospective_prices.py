"""Small checks on the compact pilot packet. No solver or new sample."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"replication_package"))
import reproduce_all_tables_and_figures as tables


class PilotBounds(unittest.TestCase):
    def setUp(self):
        self.packet = tables.load_json("prospective.json")

    def test_ordered_bounds(self):
        for kind, counts in (("full", (60, 4, 1)), ("partial", (58, 3, 0))):
            result = tables.pilot_rank_certificate(self.packet, kind)
            self.assertEqual(result["gamma"], 3.3)
            self.assertEqual(tuple(result[k] for k in
                                   ("upper_at_most", "lower_at_least", "arbitrary_records_withheld")),
                             counts)

    def test_whole_record_redundancy(self):
        from verify_calibration import resolve_rank
        initial = [r["idx_wit"] for r in self.packet["ref"]]
        _, read = resolve_rank(initial, 58, lambda i: self.packet["paired"][i]["full"]["idx"])
        result = tables.pilot_rank_certificate(self.packet, "whole", read)
        self.assertEqual(result["single_record_losses_tolerated"], 57)

    def test_equality_is_not_exclusion(self):
        p = next(p for p in self.packet["partial"][0]["trace"]
                 if p["probe_status"] == "proven_excluded")
        p["l_best"] = 1.01*self.packet["ref"][p["i"]]["l_ref"]
        with self.assertRaisesRegex(ValueError, "Insufficient exclusion"):
            tables.pilot_rank_certificate(self.packet, "partial")

    def test_missing_decisive_exclusion(self):
        trace = self.packet["partial"][0]["trace"]
        trace.remove(next(p for p in trace if p["grid_idx"] == 8
                          and p["probe_status"] == "proven_excluded"))
        with self.assertRaisesRegex(ValueError, "rank not pinned"):
            tables.pilot_rank_certificate(self.packet, "partial")

    def test_single_changed_restricted_proof(self):
        from verify_prospective import evaluate
        pilot = evaluate(self.packet)
        pilot["arms"]["direct"]["issued"] = {"deterministic_global": 1, "restricted_conformal": 47}
        with self.assertRaisesRegex(ValueError, "scope"):
            tables.pilot_prices(pilot)


if __name__ == "__main__":
    unittest.main()
