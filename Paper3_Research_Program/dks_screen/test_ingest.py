import io
import tarfile
import tempfile
import unittest
from pathlib import Path
import ingest


class TestInput(unittest.TestCase):
    def setUp(self):
        self.raw = dict(C=b'0 0 0', P=b'0 1 1\n0 0 1\n0 0 0',
                        D=b' '.join(b'1' if i == 5 else b'0' for i in range(27)),
                        W=b'1 1 1', B=b'3')
        self.row = dict(d=25, n=3, i=1, fh=dict(k=3, bits='111', value=4),
                        dp=dict(k=3, bits='011', value=1))

    def test_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'dks.tar.xz'
            with tarfile.open(path, 'w:xz') as archive:
                for a, data in self.raw.items():
                    info = tarfile.TarInfo(f'Densest_k_Subgraph/25/{a}_1_3_25.txt')
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
            key = (25, 3, 1)
            read = ingest.get_members(path, [key])
            self.assertEqual(self.raw, read[key])
            r, _ = ingest.inspect(self.row, read[key])
            self.assertTrue(r['exactly_triangles'] and r['simple_graph'])
            self.assertEqual(r['scores']['fh'], dict(count=3, pair=3, triple=1, total=4))
            with self.assertRaisesRegex(ValueError, "missing"):
                ingest.get_members(path, [(50, 3, 1)])

    def test_errors(self):
        for patch in [dict(B=b'2'), dict(C=b'0 0 1'), dict(P=b'0'), dict(W=b'1 1 2'),
                      dict(D=b'1 '*27), dict(W=b'0 1 1')]:
            with self.assertRaises(ValueError):
                ingest.inspect(self.row, {**self.raw, **patch})
        self.row['fh']['value'] = 5
        with self.assertRaisesRegex(ValueError, r'3\+1 vs 5'):
            ingest.inspect(self.row, self.raw)


if __name__ == "__main__":
    unittest.main()
