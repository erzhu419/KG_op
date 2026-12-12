"""Checks beyond the packet hash. No MILP dependencies."""
from pathlib import Path
from unittest.mock import patch
import json
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"replication_package"))
import verify_diagnostics as d
import verify_probe_timing
import verify_rank_ratio
import verify_discovery


class FollowUp(unittest.TestCase):
    def test_legacy_bounds_and_integral(self):
        with self.assertRaises(ValueError):
            verify_probe_timing.check_bounds(100., "proven_excluded", 103., 101.)
        with self.assertRaises(ValueError):
            verify_probe_timing.check_bounds(100., "found", 101., 102.)
        with self.assertRaises(ValueError):
            verify_discovery.floor_audit([30.] * 96, 27.)
        report = verify_discovery.verify()
        self.assertEqual(sum(map(len, report["floors"].values())), 20)

    def test_intact(self):
        report=d.verify()
        self.assertEqual(report['target']['arms']['cold']['quality']['UNCERTIFIED'],24)
        self.assertEqual(report['target']['execution_status'],{d.TIMEOUT:24})
        self.assertEqual(report['target']['ref_status'],{d.TIMEOUT:24})
        self.assertEqual(report['cal']['ref_status'],{d.TIMEOUT:59,'Optimal':1})
        self.assertEqual(report['cal']['exclusion_bounds_checked'],147)
        self.assertGreater(report['cal']['min_exclusion_margin'],1.6)
        self.assertEqual(report['cal']['exclusion_inversions'],37)
        self.assertEqual(report['cal']['max_inversion_ulps'],3)
        self.assertEqual(report['cal']['records_used'],3)
        self.assertEqual(report['cal']['verified'],1)
        self.assertEqual(report['grid']['mmcn_p1']['pooled']['opt_vs_grid']['wins'],48)
        self.assertEqual(report['grid']['mcnf_b']['pooled']['opt_vs_grid']['ties'],28)
        self.assertAlmostEqual(report['compute']['combined_h'],50.94642698235081)
        timing=verify_probe_timing.verify()
        self.assertEqual(timing['probes'],2665)
        self.assertEqual(timing['unchanged_ranks'],18)
        self.assertEqual(timing['changed_rows'],[['mcnf_b',2,59,'equiv',4,7]])
        self.assertEqual(verify_rank_ratio.verify()['cases'],7994)

    def test_exclusion_guard_before_digest(self):
        packet=json.loads((d.DATA/"diagnostics.json").read_bytes())
        r=packet['cal'][0]
        q=r['probes'][0]
        guard=1.01*r['l_ref'] + 1e-5
        for value in (None,guard,guard-1e-6):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,"Invalid exclusion bound"):
                q['l_best']=value
                d.check_packet(packet)
        q['l_best']=q['u_best']+1.
        with self.assertRaisesRegex(ValueError,"Exclusion bounds crossed"):
            d.check_packet(packet)

    def test_actual_timeouts_distinct_from_missing_receipts(self):
        for change in (dict(status="Optimal"),dict(wall_sec=29.),dict(l_final=0.)):
            packet=json.loads((d.DATA/"diagnostics.json").read_bytes())
            # Preserve alias equality to exercise the independent status check.
            for arm in packet['target'][0]['arms'].values():
                arm.update(change)
            with self.subTest(change=change),self.assertRaisesRegex(ValueError,"Target .*timeout"):
                d.check_packet(packet)

    def test_tampered_metadata(self):
        for key in ('PACKET_SHA','TOPOLOGY'):
            with self.subTest(key=key),patch.object(d,key,'0'*64):
                with self.assertRaises(ValueError):
                    d.verify()

    def test_semantics(self):
        raw=(d.DATA/"diagnostics.json").read_bytes()
        for label, change in (
            ("lost charge",lambda p:p['shards'].pop()),
            ("foreign receipt",lambda p:p['shards'][0].update(release_sha256='a'*64)),
            ("failed worker",lambda p:p['shards'][0]['codes'].__setitem__(0,1)),
            ("wrong time",lambda p:p['shards'][0].update(hours=0)),
            ("changed grid",lambda p:p['grid'][0].update(gamma_grid=6.8)),
            ("false reuse",lambda p:p['grid'][0].update(source_reused=d.OPT)),
            ("historical switch",lambda p:p['grid'][155].update(source_reused=d.WIT)),
            ("forged reference status",lambda p:p['target'][0].update(ref_status="Optimal")),
            ("forged target",lambda p:p['target'][0].update(seed=43000000)),
            ("wrong cold source",lambda p:p['target'][0]['arms']['opt'].update(reused_from=None)),
            ("overstated score",lambda p:p['target'][0]['arms']['cold'].update(y_primary=2)),
            ("reordered cal",lambda p:p['cal'].reverse()),
            ("cutoff",lambda p:p['cutoff'].update(k=59)),
            ("omitted result",lambda p:p['target'].pop()),
            ("late positive",lambda p:p['cal'][0]['probes'][0].update(wall_sec=11,overdue=True,probe_status='found')),
        ):
            with self.subTest(label=label):
                packet=json.loads(raw)
                change(packet)
                with self.assertRaises(ValueError):
                    d.check_packet(packet)


if __name__=='__main__':
    unittest.main()
