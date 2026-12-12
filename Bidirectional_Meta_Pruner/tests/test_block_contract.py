"""No generated seeds are evaluated here. All receipts below are fixed fixtures."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_block_cal import Fake, reference
import block_contract as c
import block_release
import block_shard as runner


class ContractTests(unittest.TestCase):
    def test_reservations(self):
        self.assertEqual(c.RESERVED, 222880)
        for stage, (n, seconds) in c.LIMITS.items():
            self.assertEqual(sum(c.reserve(stage, i, i+n//4, 2)*2
                                 for i in range(0, n, n//4)), n*seconds)
            self.assertEqual(c.roster(stage, n-1), (7, n//8-1))
            args = block_release.arguments(stage, "a"*64, None if stage == "ref" else "b"*64)
            self.assertEqual(args[0], "submit-cpu-batch")
            self.assertIn("--no-auto-requeue", args)
            self.assertIn("node001,node002,node003,node004,node005,node006", args)
            self.assertEqual(args[args.index("--items")+1], str(n))
        for malformed in [(-1, 1, 1), (0, 5, 2), (0, 481, 1), (1, 1, 0)]:
            with self.assertRaises(ValueError):
                c.reserve("ref", *malformed)
        with self.assertRaises(ValueError):
            block_release.arguments("target", "b"*64)
        self.assertLess(c.PRIOR+c.RESERVED/3600, c.TOTAL)

    def test_sign_and_mean(self):
        many = c.contrast([1.]*7+[0.])
        self.assertEqual((many["upper_tail"], many["passes"], many["ties"]), (9/256, True, 1))
        self.assertFalse(c.contrast([1.]*7+[-8.])["passes"])
        self.assertFalse(c.contrast([1.]*6+[0.]*2)["passes"])
        with self.assertRaises(ValueError):
            c.contrast([1.]*7)

    def test_exact_tie_before_division(self):
        rows = [dict(arms=dict(grid=dict(score_s=10.+(i==0)),
                              partial=dict(score_s=10.))) for i in range(48)]
        take = c.paired_difference(rows, "grid", 0., 1.)
        self.assertEqual(take, 0)
        result = c.contrast([1.]*6+[-1., take])
        self.assertEqual((result["wins"], result["ties"], result["passes"]), (6, 1, False))
        json.dumps(result, allow_nan=False)

    def test_seal_and_report(self):
        rows, decisions, targets = [], [], []
        for b in range(8):
            refs = [reference(i, b=b, initial=0) for i in range(60)]
            rows.extend(refs)
            decisions.append(Fake(0).simulate(b, refs))
        sealed = c.seal(rows, decisions)
        self.assertEqual(len(sealed["blocks"]), 8)
        for b, cut in enumerate(sealed["blocks"]):
            for i in range(48):
                order = list(c.block_data.orders(b)[i])
                arm = dict(idx=0, gamma=.4, mask="."*110, n_fixed_binaries=0,
                           primary_receipt=None, primary_quality_label="UNCERTIFIED",
                           wall_sec=1., elapsed_sec=1., overhead_sec=.1, witness_retained=True,
                           status="mock", score_s=30., normal_wall_limit_sec=30.+1e-9)
                t = reference(i, b=b, initial=0)
                t.update(stage="target", seed=45100000+1000*b+i, order=order,
                         indices=cut["indices"], cutoff_sha256=c._digest(cut), wall_sec=5.,
                         arms={name: arm.copy() for name in order}, audit_sec=1.)
                targets.append(t)
        summary = c.summarize(rows, decisions, targets, sealed)
        self.assertFalse(summary["joint_repeatable_saving"])
        self.assertEqual(summary["contrasts"]["whole"]["ties"], 8)
        self.assertEqual(summary["blocks"][6]["arms"]["grid"]["loss_s"], 30+90/48)
        with self.assertRaises(ValueError):
            c.summarize(rows, decisions, targets[:-1], sealed)
        with self.assertRaises(ValueError):
            c.seal(rows, decisions[:-1])
        with self.assertRaises(ValueError):
            c.seal(rows[60:]+rows[:60])
        targets[3]["arms"]["whole"]["score_s"] = 0.
        with self.assertRaises(ValueError):
            c.summarize(rows, decisions, targets, sealed)

    def test_exclusive_and_global_barrier(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "OUT", Path(tmp)):
            runner.claim(Path(tmp), "ref", 0, 1)
            with self.assertRaises(FileExistsError):
                runner.claim(Path(tmp), "ref", 0, 1)
            with self.assertRaises(FileNotFoundError):
                runner.barrier("target", "c"*64)
            bad = json.dumps(dict(stage="cal", blocks=[])).encode()
            (Path(tmp)/"cal.json").write_bytes(bad)
            with self.assertRaises(ValueError):
                runner.barrier("target", "d"*64)
            with self.assertRaises(FileNotFoundError):
                runner.barrier("target", hashlib.sha256(bad).hexdigest())


if __name__ == "__main__":
    unittest.main()
