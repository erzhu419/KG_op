"""Run `python -m unittest test_archive_contrasts` from the supplement root."""

import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import verify_archive_contrasts as archive


class ArchiveContrasts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = list(archive.load_inputs())
        cls.report = archive.verify()
        cls.effects = cls.report["contrasts"]

    def test_design_and_anchor_scales(self):
        self.assertEqual([len(rows) for _, rows in self.inputs], [720, 656])
        self.assertEqual(self.report["n_tasks"], 86)
        self.assertEqual(self.report["streams_per_arm"], 172)
        self.assertEqual(len(self.report["arms"]), 8)
        self.assertEqual(self.report["arms"]["warm"]["total_call_counts"], {248: 13, 376: 131, 516: 28})
        self.assertEqual(self.report["arms"]["warm"]["certified"], 155)
        for key, value in {"Inventory": .16837938575, "Staffing": .30808001680,
                           "Traffic": .07275506331, "Grid": .01906959271}.items():
            self.assertAlmostEqual(self.report["anchor_sd"][key], value, places=10)

    def test_transfer_and_search_contrasts(self):
        for key, (mean, wlt) in {
            "target_minus_warm": (.0373373892, [45, 40, 1]),
            "target_minus_cold": (-.0232289061, [39, 45, 2]),
            "weak_minus_cold": (.0674064898, [46, 39, 1]),
            "cold_minus_warm": (.0605662953, [56, 28, 2]),
            "marginal_minus_warm": (.1587088801, [49, 34, 3]),
            "single_slot_minus_warm": (.0604599326, [52, 32, 2]),
            "loo_minus_warm": (.0579876415, [38, 45, 3]),
            "ca_ts_minus_warm": (.0122807466, [49, 35, 2]),
            "ca_ts_minus_target": (-.0250566426, [47, 37, 2]),
        }.items():
            pooled = self.effects[key]["pooled_sd"]
            self.assertAlmostEqual(pooled["mean"], mean, places=9)
            self.assertEqual(pooled["wlt"], wlt)
        for a, b in archive.TRANSFER:
            pooled = self.effects[f"{a}_minus_{b}"]["pooled_sd"]
            self.assertEqual(pooled["p_holm_exploratory_4"], 1.0)
            self.assertLess(pooled["ci95"][0], 0)
            self.assertGreater(pooled["ci95"][1], 0)
        staff = self.effects["cold_minus_warm"]["domains"]["Staffing"]["native"]
        self.assertAlmostEqual(staff["mean"], .045275429, places=8)
        self.assertAlmostEqual(staff["p_raw"], .0026, places=4)

    def test_domain_omissions_and_certification_contributions(self):
        m = self.effects["marginal_minus_warm"]
        self.assertAlmostEqual(m["pooled_sd"]["p_holm_main_4"], .0166381456)
        self.assertAlmostEqual(m["pooled_sd"]["ci95"][0], .0515753072)
        self.assertAlmostEqual(m["pooled_sd"]["ci95"][1], .2658424530)
        self.assertAlmostEqual(m["pooled_sd"]["median"], .0173722368)
        self.assertAlmostEqual(m["domains"]["Traffic"]["contribution_sd"], .110587061)
        self.assertAlmostEqual(m["leave_out_sd"]["Traffic"]["mean"], .066749620)
        self.assertAlmostEqual(m["leave_out_sd"]["Grid"]["mean"], .169062215)
        for event, (count, effect) in {
            "both": (148, .050624001), "left_only": (3, -.007957232),
            "right_only": (7, .116042112), "neither": (14, 0.0),
        }.items():
            self.assertEqual(m["certification"][event]["streams"], count)
            self.assertAlmostEqual(m["certification"][event]["contribution_sd"], effect)
        for result in self.effects.values():
            for domain, omitted in result["leave_out_sd"].items():
                self.assertEqual(omitted["n_tasks"], 72 if domain == "Grid" else 62)
            for key in ("domains", "certification"):
                self.assertAlmostEqual(math.fsum(v["contribution_sd"] for v in result[key].values()),
                                       result["pooled_sd"]["mean"])

    def test_small_scale_t_statistic(self):
        for value in (1.0, 1e-14):
            stats = archive.describe([0.0] * 21 + [value] * 3)
            self.assertAlmostEqual(stats["p_raw"], .0829598794)
        self.assertEqual(archive.describe([0.0, 0.0])["p_raw"], 1.0)

    def test_exclusive_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "existing.json"
            path.write_text("protected")
            with self.assertRaises(FileExistsError):
                archive.write_report(path, self.report)
            self.assertEqual(path.read_text(), "protected")

    def test_digest_mismatch(self):
        source = Mock()
        source.read_bytes.return_value = b"corrupted"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            archive.checked_bytes(source, archive.CODE_SHA)

    def test_duplicate_and_missing_run(self):
        spec, rows = self.inputs[0]
        for bad, error in ((rows[:-1], "Missing"), ([rows[0], *rows], "Duplicate")):
            with self.assertRaisesRegex(ValueError, error):
                archive.paired_panel([(spec, bad), self.inputs[1]])

    def test_inconsistent_identity_or_endpoint(self):
        spec, rows = self.inputs[1]
        for field, value in {
            "task_id": "other", "seed": "11", "search_seed": "11", "verif_seed": "11",
            "audit_seed": "11", "rep_seed": "11", "execution_code_sha256": "altered",
            "anchor_mc_obj": "9.9", "status_quo_loss": "nan", "total_target_calls": "1",
            "certified": "False", "certified_deployed_mc_obj": "0",
        }.items():
            changed = [dict(rows[0], **{field: value}), *rows[1:]]
            with self.subTest(field=field), self.assertRaises(ValueError):
                archive.paired_panel([self.inputs[0], (spec, changed)])

    def test_abstention_keeps_anchor(self):
        row = next(r for r in self.inputs[0][1] if r["certified"] == "False")
        with self.assertRaisesRegex(ValueError, "operating cost"):
            archive.check_outcome(dict(row, status_quo_loss="0"))

    def test_degenerate_domain_scale(self):
        def constant_anchor(row):
            if row["family"] != "Traffic_Ingolstadt":
                return row
            loss = "1" if row["certified"] == "False" else row["status_quo_loss"]
            return dict(row, anchor_mc_obj="1", status_quo_loss=loss)

        inputs = [(spec, [constant_anchor(row) for row in rows]) for spec, rows in self.inputs]
        with self.assertRaisesRegex(ValueError, "Traffic anchor scale"):
            archive.paired_panel(inputs)


if __name__ == "__main__":
    unittest.main()
