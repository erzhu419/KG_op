"""Only synthetic byte streams and small fixtures. Never dispatch any workers."""
from contextlib import redirect_stdout
import os
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zlib

import extract as ex
import rescore as rs


def payload(names=('real',), link=False):
    file = io.BytesIO()
    with tarfile.open(fileobj=file, mode='w') as archive:
        for name in ('../../skip', *names):
            rec = tarfile.TarInfo(name)
            if name == 'real' and link:
                rec.type, rec.linkname = tarfile.SYMTYPE, 'other'
                archive.addfile(rec)
            else:
                rec.size = 4
                archive.addfile(rec, io.BytesIO(b'0123'))
    return gzip.compress(file.getvalue(), mtime=0)


def compress(body):
    encoder = zlib.compressobj(wbits=-15)
    return encoder.compress(body) + encoder.flush()


class TestArchive(unittest.TestCase):
    def setUp(self):
        box = tempfile.TemporaryDirectory()
        self.addCleanup(box.cleanup)
        self.base = Path(box.name)
        self.body = payload()

    def blocks(self, body, encoded=None, crc=None, wrong=False):
        if encoded is None:
            encoded = compress(body)
        if crc is None:
            crc = zlib.crc32(body)
        rows = []
        for i, off in enumerate(range(0, len(encoded), 13)):
            chunk = encoded[off:off+13]
            path = self.base/f'{i}.piece'
            path.write_bytes(chunk)
            rows.append((path.name, len(chunk), sha256(chunk).hexdigest()))
        if wrong:
            rows[-1] = (rows[-1][0], rows[-1][1], '0'*64)
        return ex.inflate(self.base, rows, len(body), crc)

    def test_count_and_replay(self):
        folder = self.base/'selected'
        items = ex.collect(self.blocks(self.body), folder, {'real': 'safe'})
        self.assertEqual(items, {'safe': sha256(b'0123').hexdigest()})
        self.assertEqual([p.name for p in folder.iterdir()], ['safe'])
        with self.assertRaises(FileExistsError):
            ex.collect(self.blocks(self.body), folder, {'real': 'safe'})

    def test_incomplete_or_duplicate(self):
        for j, body in enumerate((payload(('other',)), payload(('real', 'real')),
                                  payload(link=True), self.body[:-6], self.body+b'junk',
                                  gzip.compress(gzip.decompress(self.body)+b'oops'))):
            folder = self.base/str(j)
            with self.assertRaises((ValueError, EOFError, OSError, tarfile.TarError)):
                ex.collect(self.blocks(body), folder, {'real': 'safe'})
            self.assertFalse((folder/'seal.json').exists())

    def test_invalid_end_header(self):
        for pos in (2048, 2560):
            raw = bytearray(gzip.decompress(self.body))
            self.assertFalse(any(raw[pos:]))
            raw[pos] = 65
            # Both enclosing compression layers now have good checksums.
            with self.assertRaises(ValueError):
                ex.collect(self.blocks(gzip.compress(raw)), self.base/str(pos), {'real':'safe'})

    def test_outer_integrity(self):
        encoded = compress(self.body)
        for j, opts in enumerate((dict(wrong=True), dict(crc=0),
                                  dict(encoded=encoded+b'\x00'), dict(encoded=encoded[:-1]))):
            with self.assertRaises(ValueError):
                ex.collect(self.blocks(self.body, **opts), self.base/str(j), {'real':'safe'})

    def test_buffer_bound(self):
        body = b'a'*4096
        with patch.object(ex, 'BLOCK', 32):
            chunks = list(self.blocks(body))
            self.assertEqual(b''.join(chunks), body)
            self.assertLessEqual(max(map(len, chunks)), 32)

    def test_manifest(self):
        self.assertEqual(len(ex.WANTED), 60)
        self.assertEqual(len(ex.KEYS), 12)
        self.assertEqual(ex.WANTED['CKP_Classical_Instances/75/P_2_80_75.txt'], '75_80_2_P')
        self.assertNotIn('CKP_Classical_Instances/75/P_2_40_75.txt', ex.WANTED)
        self.assertEqual(ex.START + ex.STORED + 24, 5355606765)
        lines = []
        for j, off in enumerate(range(0, ex.STORED, ex.STEP)):
            lo = ex.START + off
            size = min(ex.STEP, ex.STORED-off)
            lines.append(f'{j:04d}.part {lo} {lo+size-1} {size} {"1"*64} 1.2')
        lines.append(f'TRANSFER_COMPLETE {ex.STORED}')
        self.assertEqual(len(ex.manifest(lines)), 80)
        for invalid in [lines[1:], lines[:-1], [lines[0]] + lines, lines + [lines[0]],
                        [lines[0].replace('910022', '910021')] + lines[1:],
                        ['0000.part retained 67108864']+lines[1:]]:
            with self.assertRaises(ValueError):
                ex.manifest(invalid)

    def test_full_stage_with_tiny_fixture(self):
        log = self.base/'log'
        target = self.base/'selected'
        log.write_bytes(b'fixture')
        rows = {k:'a'*64 for k in ex.WANTED.values()}
        with patch.object(ex, 'manifest', return_value=[0]*80), \
                patch.object(ex, 'collect', side_effect=lambda _, t: t.mkdir() or rows):
            with redirect_stdout(io.StringIO()) as success:
                ex.stage(log, self.base, target, ex.digest(log))
            self.assertTrue(success.getvalue().endswith("DONE classical extraction\n"))
            with redirect_stdout(io.StringIO()) as failure, self.assertRaises(ValueError):
                ex.stage(log, self.base, target, 'invalid')
            self.assertNotIn('DONE', failure.getvalue())
        seal = target/'seal.json'
        self.assertEqual(rs.read_seal(target, ex.digest(seal)), rows)
        with self.assertRaises(ValueError):
            rs.read_seal(target, 'b'*64)
        record = json.loads(seal.read_bytes())
        del record['files']['75_80_2_P']
        seal.write_text(json.dumps(record))
        with self.assertRaises(ValueError):
            rs.read_seal(target, ex.digest(seal))

    def test_end_to_end_tiny_case(self):
        # One four-item archive with a one-byte chunk boundary in its trailer.
        parts = dict(C=b'1 2 3 4', W=b'10 20 30 40', B=b'60',
                     P=b'0 '*16, D=b'0 '*64)
        key = (25, 4, 1)
        alias = {f'case/{a}': '25_4_1_'+a for a in parts}
        body = io.BytesIO()
        with tarfile.open(fileobj=body, mode='w') as arc:
            for letter, data in parts.items():
                meta = tarfile.TarInfo(f'case/{letter}')
                meta.size = len(data)
                arc.addfile(meta, io.BytesIO(data))
        compressed = gzip.compress(body.getvalue(), mtime=0)
        encoded = compress(compressed)
        rows = []
        for name, data in [('a', encoded[:-1]), ('b', encoded[-1:])]:
            (self.base/name).write_bytes(data)
            rows.append((name, len(data), sha256(data).hexdigest()))
        stream = ex.inflate(self.base, rows, len(compressed), zlib.crc32(compressed))
        hashes = ex.collect(stream, self.base/'selected', alias)
        reports = {f:dict(weight=60, value=6, bits='1110', capacity=60)
                   for f in ('SA', 'CAH', 'FH', 'DP_Heuristic')}
        previous = Path.cwd()
        try:
            os.chdir(self.base)
            Path('results').mkdir()
            args = (key, reports, hashes, 'mock-seal')
            with redirect_stdout(io.StringIO()):
                self.assertTrue(rs.run_case(args))
            result = Path('results/25_4_1')
            receipt = json.loads((result/'receipt.json').read_bytes())
            self.assertEqual(receipt['output_sha256'], ex.digest(result/'canonical.npz'))
            self.assertEqual(receipt['reports']['SA']['total'], 6)
            with self.assertRaises(FileExistsError):
                rs.run_case(args)
            result.rename('prior')
            Path('selected/25_4_1_C').write_bytes(b'1 2 4 3')
            with redirect_stdout(io.StringIO()):
                self.assertFalse(rs.run_case(args))
            self.assertFalse((result/'canonical.npz').exists())
            self.assertIn('input changed', (result/'receipt.json').read_text())
        finally:
            os.chdir(previous)

    def test_terminal_marker(self):
        cases = {key: {} for key in rs.KEYS}
        with patch.object(rs, 'read_seal', return_value={}), \
                patch.object(rs, 'parse_reports', return_value=cases), \
                patch.object(Path, 'mkdir'), \
                patch.object(rs, 'run_case', side_effect=[True, True, False, True]) as worker:
            with redirect_stdout(io.StringIO()) as success:
                rs.run('mock', 0, 2, 1)
            self.assertTrue(success.getvalue().endswith('DONE classical rescore\n'))
            with redirect_stdout(io.StringIO()) as failure, self.assertRaises(ValueError):
                rs.run('mock', 0, 2, 1)
            self.assertNotIn('DONE', failure.getvalue())
            self.assertEqual(worker.call_count, 4)

    def test_invalid_shard(self):
        for args in ((-1, 1, 1), (0, 0, 1), (1, 2, 2), (0, 13, 1)):
            with self.assertRaises(ValueError):
                rs.run('unused', *args)


if __name__ == '__main__':
    unittest.main()
