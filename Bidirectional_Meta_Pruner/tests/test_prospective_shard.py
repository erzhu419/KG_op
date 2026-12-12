"""No scientific calls or scheduler access."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))

import prospective_shard as w
import prospective_release as r


class Check(unittest.TestCase):
    def test_envelope(self):
        self.assertEqual(w.RESERVED, 31270)
        for stage, (size, seconds) in w.LIMITS.items():
            for count in range(1, size+1):
                if size % count:
                    with self.assertRaises(ValueError):
                        w.reserve(stage, 0, size, count)
                else:
                    self.assertEqual(w.reserve(stage, 0, size, count)*count, size*seconds)

    def test_protect(self):
        with TemporaryDirectory() as root:
            w.claim(Path(root), "paired", 0, 3)
            with self.assertRaises(FileExistsError):
                w.claim(Path(root), "paired", 1, 4)
            with patch.object(w, "OUT", Path(root)):
                for stage in ("paired", "partial", "target"):
                    with self.assertRaises(FileNotFoundError):
                        w.barrier(stage, "1"*64)
                obj = dict(indices={k: 15 for k in ("partial", "full", "direct")})
                w.save(Path(root)/"cal.json", obj)
                pin = w.hashlib.sha256((Path(root)/"cal.json").read_bytes()).hexdigest()
                with self.assertRaises(ValueError):
                    w.barrier("target", "0"*64)
                with patch.object(w, "seal", return_value={}):
                    with self.assertRaises(ValueError):
                        w.barrier("target", pin)

    def test_arguments(self):
        for k in w.LIMITS:
            args = r.arguments(k, "0"*64, None if k=="ref" else "1"*64)
            self.assertEqual(args[0], "submit-cpu-batch")
            self.assertIn("node001,node002,node003,node004,node005,node006", args)
            self.assertIn("--no-auto-requeue", args)
            self.assertNotIn("--use-total-cores", args)
            self.assertIn("OMP_NUM_THREADS=1", args[args.index("--cmd-template")+1])
        with self.assertRaises(ValueError):
            r.arguments("target", "1"*64)


if __name__ == "__main__":
    unittest.main()
