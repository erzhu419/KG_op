"""Historical charge scopes, using synthetic summaries and no task records."""
from pathlib import Path
import unittest
from unittest.mock import patch

from . import analysis as a, contract as c, execution as e


class HistoricalCost(unittest.TestCase):
    def setUp(self):
        self.meta = dict(
            execution_code_sha256=c.SEALED, per_run_ledger_csv_sha256=c.LEDGER[c.META],
            call_accounting=dict(anchor_audit_calls_used=256000, policy_audit_calls_used=5198000),
            stage_attempt_fees={stage: dict(unfinished_attempts=[]) for stage in
                                ("source_archive", "search_and_verify", "audit_anchors", "audit_and_summarize")})
        self.meta["stage_attempt_fees"]["audit_anchors"]["attempted_calls_recorded"] = {"audit": 144000}
        self.fac = dict(execution_code_sha256=c.SEALED, ledger_csv_sha256=c.LEDGER[c.FAC],
                        fees={"audit_calls": 542000})

    def charges(self, total=542000):
        with patch.object(c, "checked", side_effect=[e._json(self.meta), e._json(self.fac)]) as read:
            result = a._historical_charges(Path("fixture"), 1234, total)
            self.assertEqual([call.args[1] for call in read.call_args_list], [a.META_CHARGES, a.FAC_CHARGES])
        return result

    def test_nested_counter_scopes(self):
        d = self.charges()
        self.assertEqual((d["meta_shared_anchor_audits"], d["meta_all_arm_policy_audits"],
                          d["meta_reference_policy_audit_counter"]), (256000, 5198000, 1234))
        self.assertEqual(d["meta_all_arm_attempts"]["audit_anchors"]["attempted_calls_recorded"]["audit"], 144000)
        self.assertIsNone(d["plan_b_four_reference_audit_allocation"])
        self.assertIsNone(d["plan_b_attempts"])

    def test_wrong_cohort_or_unfinished_attempt(self):
        with self.assertRaises(ValueError):
            self.charges(541999)
        self.meta["stage_attempt_fees"]["search_and_verify"]["unfinished_attempts"] = ["pending"]
        with self.assertRaises(ValueError):
            self.charges()
        self.fac["ledger_csv_sha256"] = "incorrect"
        with self.assertRaisesRegex(ValueError, "Mismatched fee summary"):
            self.charges()


class Admission(unittest.TestCase):
    def test_check_all_requests_before_truth(self):
        from unittest.mock import Mock
        from . import historical as h
        store = Mock()
        store.pairs = (("first", None), ("last", None))
        store._parents.return_value = [{}, {}]
        history = store.historical()
        history._outcomes.return_value = {"records": {
            "original": {"quarantined": True}, "shared": {"quarantined": False},
            "ambiguous": {"quarantined": True}}}
        history.anchor.return_value = {"request_key": "original"}
        keys = dict(anchor="original", primary="original", deployed="shared", law="new")
        with patch.object(e, "_scheduled"), patch.object(h, "pickle"), \
                patch("controlled_extensions.worker.verified_keys") as verify:
            verify.side_effect = [keys, dict(keys, law="ambiguous")]
            with self.assertRaisesRegex(ValueError, "1 quarantined"):
                h.check_requests(store, "v")
            verify.side_effect = [keys, dict(keys, anchor="forged")]
            with self.assertRaisesRegex(ValueError, "Verification anchor"):
                h.check_requests(store, "v")
            verify.side_effect = [keys, keys]
            h.check_requests(store, "v")
            store._parents.assert_called_with("truth", "v")
