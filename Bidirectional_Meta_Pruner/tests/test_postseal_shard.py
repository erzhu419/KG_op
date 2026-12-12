"""Deterministic wiring only."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
import postseal_shard as s


class ShardTests(unittest.TestCase):
    def test_reservation(self):
        ceiling = sum((sec+20)*n*1.2 for n,sec in s.LIMITS.values())/3600
        self.assertLess(s.PRIOR+ceiling,60)
        for stage, (n,sec) in s.LIMITS.items():
            for k in [1, n//6, n]:
                self.assertEqual(s.reserve(stage,0,n,k), sec*(n//k)+20)
            for args in [(0,n+1,1),(2,4,3),(0,1,0),(0,10,9)]:
                with self.assertRaises(ValueError):
                    s.reserve(stage,*args)

    def test_duplicate_denied(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            s.claim(path,"cal",0,3)
            with self.assertRaises(FileExistsError):
                s.claim(path,"cal",2,4)
            s.save(path/"a.json",{"data":1})
            with self.assertRaises(FileExistsError):
                s.save(path/"a.json",{"data":2})
            self.assertEqual((path/"a.json").read_text(),'{"data": 1}')


if __name__=="__main__":
    unittest.main()
