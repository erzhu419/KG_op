"""Synthetic confirmation fixtures only. No cluster data or sealed inputs."""
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from functools import partial
import gzip
from hashlib import sha256
from io import BytesIO, StringIO
from itertools import accumulate, combinations, islice
import json
from math import comb
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import process_time
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from . import canonical_v2 as canonical
from . import tier1_unseal as tier1
from . import tier2_generator as fresh
from . import verifier_confirm as confirm


COUNTS = {
    80: {25: (790, 20540), 50: (1580, 41080), 75: (2370, 61620), 100: (3160, 82160)},
    100: {25: (1238, 40425), 50: (2475, 80850), 75: (3712, 121275), 100: (4950, 161700)},
}


def digest(blob):
    return sha256(blob).hexdigest()


def instance(n, density):
    """Put the known best triple first and fill lexicographic supports."""
    c = np.array([3, 2] + [1]*(n-2), dtype='<i8')
    p = np.zeros((n, n), dtype='<i8')
    t = np.zeros((n, n, n), dtype='<i8')
    for degree, a, value in ((2, p, 2), (3, t, 6)):
        m = round(Fraction(comb(n, degree)*density, 100))
        indices = np.array(list(islice(combinations(range(n), degree), m)))
        a[tuple(indices.T)] = value
    return dict(C=c, P=p, D=t, W=np.full(n, 10, dtype='<i8'), B=np.asarray(30, dtype='<i8'))


def snapshot(arrays):
    buffer = BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


class CanonicalTests(unittest.TestCase):
    def test_integer_support(self):
        for n, table in COUNTS.items():
            for density, expected in table.items():
                with self.subTest(n=n, density=density):
                    self.assertEqual(tuple(canonical.support_count(n, degree, density)
                                           for degree in (2, 3)), expected)
                    if n == 80:
                        for degree in (2, 3):
                            self.assertEqual(comb(n, degree)*density % 100, 0)
        for args in ((True, 2, 25), (80, 2.0, 25), (80, 3, np.int64(50)), (1, 2, 25),
                     (100, 1, 25), (100, 4, 25), (80, 3, 0), (80, 3, 26)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                canonical.support_count(*args)

    def test_rounded_support_and_exact_boundary(self):
        key = '25_100_101'
        arrays = instance(100, 25)
        blob = snapshot(arrays)
        data = canonical.inputs_v2(blob, digest(blob), key, mode='tier2_rounded')
        for value, expected in zip(data, arrays.values()):
            np.testing.assert_array_equal(value, expected, strict=True)
        with self.assertRaisesRegex(ValueError, 'support'):
            canonical.inputs_v2(blob, digest(blob), key)
        for name, position in [('P', (0, 1)), ('P', (98, 99)), ('D', (0, 1, 2)),
                               ('D', (97, 98, 99))]:
            with self.subTest(name=name, position=position):
                a = arrays[name]
                original = a[position]
                a[position] = int(not original)
                bad = snapshot(arrays)
                with self.assertRaisesRegex(ValueError, 'support'):
                    canonical.inputs_v2(bad, digest(bad), key, mode='tier2_rounded')
                a[position] = original

    def test_both_modes_require_exact_support_at_80(self):
        arrays = instance(80, 25)
        key = '25_80_101'
        blob = snapshot(arrays)
        arrays['P'][0, 1] = 0
        short = snapshot(arrays)
        # 26% would require a fractional number of pairs and triples.
        indivisible = snapshot(instance(80, 26))
        for mode in canonical.MODES:
            with patch.object(canonical.worker, 'inputs', wraps=canonical.worker.inputs) as exact:
                canonical.inputs_v2(blob, digest(blob), key, mode=mode)
                exact.assert_called_once_with(blob, digest(blob), key)
            for bad, invalid_key in [(short, key), (indivisible, '26_80_101')]:
                with self.assertRaisesRegex(ValueError, 'support'):
                    canonical.inputs_v2(bad, digest(bad), invalid_key, mode=mode)

    def test_nonincreasing_entries_at_unchanged_support(self):
        for mode in canonical.MODES:
            for name, invalid in [('P', (1, 1)), ('P', (1, 0)), ('D', (1, 1, 2)),
                                  ('D', (1, 0, 2)), ('D', (0, 1, 1)), ('D', (0, 2, 1))]:
                with self.subTest(mode=mode, invalid=invalid):
                    arrays = instance(10, 100)
                    a = arrays[name]
                    valid = tuple(range(a.ndim))
                    a[invalid], a[valid] = a[valid], 0
                    blob = snapshot(arrays)
                    with self.assertRaisesRegex(ValueError, 'increasing'):
                        canonical.inputs_v2(blob, digest(blob), '100_10_101', mode=mode)

    def test_snapshot_schema_and_domains(self):
        arrays = instance(10, 25)
        blob = snapshot(arrays)
        sha = digest(blob)
        for key, mode, expected in [('25_10_101', 'unknown', sha),
                                    ('25_10_101', 'tier2_rounded', '0'*64),
                                    ('25_11_101', 'tier2_rounded', sha),
                                    ('25_10', 'tier2_rounded', sha)]:
            with self.assertRaises(ValueError):
                canonical.inputs_v2(blob, expected, key, mode=mode)
        for change in (dict(C=arrays['C'].astype('>i8')), dict(P=arrays['P'].astype('<i4')),
                       dict(C=-arrays['C']), dict(D=arrays['D'].reshape(100, 10)),
                       dict(B=np.array([30])), dict(B=np.array(9)), dict(extra=0),
                       dict(W=np.full(10, 9)), dict(W=np.full(10, 51), B=np.array(60))):
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                bad = snapshot(dict(arrays, **change))
                canonical.inputs_v2(bad, digest(bad), '25_10_101', mode='tier2_rounded')


class ReplayTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def solve(self, n, density):
        if '.' in __package__:
            from ..ckp_stage2b import swapcert
        else:
            from ckp_stage2b import swapcert
        arrays = instance(n, density)
        blob = snapshot(arrays)
        path = self.root / 'proof.json.gz'
        result = swapcert.solve_s(
            *arrays.values(), deadline=process_time()+10, warm_bits=[1]*3+[0]*(n-3),
            warm_score=18, proof_path=path, case_key=f'{density}_{n}_101', npz_sha256=digest(blob))
        self.assertTrue(result['certified_closed'])
        self.assertEqual(result['certified_upper'], 18)
        return blob, path

    def test_no_solver_imports(self):
        for module in ('highspy', 'pyscipopt', 'scipy'):
            self.assertNotIn(module, sys.modules)

    def test_exact_delegation_and_80_stream(self):
        blob, path = self.solve(80, 25)
        sha, pin = digest(blob), digest(path.read_bytes())
        frozen = confirm.verifier_v2.verify_proof_v2
        expected = frozen(blob, sha, path, max_enum_total=37, expected_proof_sha256=pin)
        with patch.object(confirm.verifier_v2, 'verify_proof_v2', wraps=frozen) as delegate:
            result = confirm.verify_proof_confirm(blob, sha, path, max_enum_total=37,
                                                  expected_proof_sha256=pin)
            delegate.assert_called_once_with(blob, sha, path, max_enum_total=37,
                                             expected_proof_sha256=pin)
            self.assertEqual(result, expected)
            delegate.reset_mock()
            result = confirm.verify_proof_confirm(BytesIO(blob), sha, path,
                                                  input_mode='tier2_rounded', max_enum_total=37,
                                                  expected_proof_sha256=pin)
            delegate.assert_called_once()
            self.assertEqual(delegate.call_args.kwargs['max_enum_total'], 37)
            self.assertEqual(result, expected)

    def test_s_exact_and_rounded_replay(self):
        for n, density, mode in [(10, 100, 'tier1_exact'), (100, 25, 'tier2_rounded')]:
            with self.subTest(n=n):
                blob, path = self.solve(n, density)
                sha = digest(blob)
                result = confirm.verify_proof_confirm(blob, sha, path, input_mode=mode,
                                                      expected_proof_sha256=digest(path.read_bytes()))
                self.assertTrue(result['valid'] and result['certified_closed'])
                self.assertEqual((result['arm'], result['incumbent_score']), ('S', 18))
                proof = json.loads(gzip.decompress(path.read_bytes()))
                self.assertEqual(confirm.verify_proof_confirm(blob, sha, proof, input_mode=mode),
                                 result)
                with self.assertRaises(confirm.ProofVerificationError):
                    confirm.verify_proof_confirm(blob, sha, dict(proof, incumbent_score=19),
                                                 input_mode=mode)
                with self.assertRaisesRegex(confirm.ProofVerificationError, 'enumeration limit'):
                    confirm.verify_proof_confirm(blob, sha, proof, input_mode=mode, max_enum_total=-1)
                if n == 100:
                    with self.assertRaisesRegex(confirm.ProofVerificationError, 'support'):
                        confirm.verify_proof_confirm(blob, sha, path)

    def test_authentication_strict_json_and_cli(self):
        blob, path = self.solve(10, 25)
        sha = digest(blob)
        proof = json.loads(gzip.decompress(path.read_bytes()))
        for expected, source, pin in [('0'*64, path, None), (None, path, None),
                                      (sha, path, '0'*64), (sha, proof, digest(path.read_bytes())),
                                      (sha, dict(proof, npz_sha256='0'*64), None),
                                      (sha, dict(proof, case_key='bad'), None)]:
            with self.assertRaises(confirm.ProofVerificationError):
                confirm.verify_proof_confirm(blob, expected, source, input_mode='tier2_rounded',
                                             expected_proof_sha256=pin)
        with self.assertRaises(confirm.ProofVerificationError):
            confirm.verify_proof_confirm(blob, sha, proof, input_mode='unknown')
        npz, plain = self.root / 'test.npz', self.root / 'proof.json'
        npz.write_bytes(blob)
        plain.write_text(json.dumps(proof))
        args = ['--input-mode', 'tier2_rounded', str(npz), sha, str(plain)]
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(confirm.main(args), 0)
        self.assertTrue(json.loads(output.getvalue())['valid'])
        for text, message in [('{"a":1,"a":2}', 'duplicate JSON'), ('{"b":NaN}', 'invalid JSON'),
                              ('{', 'invalid input')]:
            plain.write_text(text)
            with redirect_stderr(StringIO()) as error:
                self.assertEqual(confirm.main(args), 1)
            self.assertIn(message, error.getvalue())
        path.write_bytes(b'not a gzip file')
        with self.assertRaisesRegex(confirm.ProofVerificationError, 'invalid input'):
            confirm.verify_proof_confirm(blob, sha, path, input_mode='tier2_rounded')


class GeneratorTests(unittest.TestCase):
    def test_commitment_without_sampling(self):
        with patch.object(np.random, 'PCG64', side_effect=AssertionError('unexpected RNG draw')):
            commitment = fresh.seed_commitment()
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(fresh.main(['commitment']), 0)
        self.assertEqual(json.loads(output.getvalue()), commitment)
        self.assertEqual(commitment['generator_version'], 'ckp-confirm-fresh-v1')
        self.assertEqual(commitment['rng_algo'], 'numpy.random.PCG64')
        keys = [f'{d}_{n}_{i}' for n in (80, 100) for d in (25, 50, 75, 100)
                for i in range(101, 105)]
        self.assertEqual(commitment['keys'], keys)
        self.assertEqual(list(commitment['seeds']), keys)
        self.assertEqual(len({row['seed_int'] for row in commitment['seeds'].values()}), 32)
        for key in keys:
            expected = digest(f'KG_op:Paper3:TrackB:Tier2FreshV1:{key}'.encode('ascii'))
            self.assertEqual(commitment['seeds'][key],
                             dict(seed_sha256=expected, seed_int=str(int(expected[:32], 16))))

    def test_repeatable_draws_and_distributions(self):
        for n, d, mode in [(80, 75, 'tier1_exact'), (100, 25, 'tier2_rounded')]:
            key = f'{d}_{n}_101'
            seed = 12345
            with self.subTest(key=key):
                blob, row = fresh.generate_one(key, seed)
                self.assertEqual(fresh.generate_one(key, str(seed)), (blob, row))
                c, p, t, w, b = canonical.inputs_v2(blob, digest(blob), key, mode=mode)
                self.assertTrue(10 <= w.min() <= w.max() <= 50)
                self.assertTrue(50 <= b <= w.sum()-50)
                self.assertTrue(1 <= c.min() <= c.max() <= 100)
                total = int(w.sum())
                k_max = sum(x <= int(b) for x in accumulate(sorted(map(int, w))))
                m2, m3 = COUNTS[n][d]
                self.assertEqual(row, dict(npz_sha256=digest(blob), n=n, d=d, idx=101,
                                           capacity=int(b), weight_sum=total, k_max=k_max,
                                           capacity_ratio=int(b)/total, pair_nnz=m2, triple_nnz=m3))
                # Replay the stream with independent tuple indexing.
                rng = np.random.Generator(np.random.PCG64(seed))
                np.testing.assert_array_equal(w, rng.integers(10, 51, size=n, dtype='<i8'))
                self.assertEqual(int(b), rng.integers(50, total-49))
                np.testing.assert_array_equal(c, rng.integers(1, 101, size=n, dtype='<i8'))
                for a, degree, mult, count in [(p, 2, 2, m2), (t, 3, 6, m3)]:
                    self.assertEqual(np.count_nonzero(a), count)
                    self.assertTrue(a.max() <= 100*mult and not (a % mult).any())
                    tuples = np.array(list(combinations(range(n), degree)))
                    chosen = rng.choice(len(tuples), size=count, replace=False)
                    expected = mult*rng.integers(1, 101, size=count, dtype='<i8')
                    np.testing.assert_array_equal(a[tuple(tuples[chosen].T)], expected)

    def test_synthetic_cohort_manifest_and_no_overwrite(self):
        # Exercise all 32 output directories with a separate test seed namespace.
        with TemporaryDirectory() as folder, patch.object(fresh, '_PREFIX', 'test-only:'):
            root = Path(folder)
            manifest = fresh.generate_cohort(root)
            path = root / 'tier2_manifest_inputs.json'
            self.assertEqual(json.loads(path.read_bytes()), manifest)
            with redirect_stdout(StringIO()) as output:
                fresh.main(['commitment'])
            self.assertEqual(manifest['commitment_sha256'], digest(output.getvalue().encode()))
            self.assertEqual(manifest['commitment'], json.loads(output.getvalue()))
            self.assertEqual(list(manifest['cases']), list(fresh.KEYS))
            self.assertEqual(len(set(manifest['cases'].values())), 32)
            for key, sha in manifest['cases'].items():
                self.assertEqual(digest((root / key / 'canonical.npz').read_bytes()), sha)
                self.assertEqual(manifest['metadata'][key]['npz_sha256'], sha)
            with self.assertRaises(FileExistsError):
                fresh.generate_cohort(root)
            self.assertEqual(json.loads(path.read_bytes()), manifest)


def add_member(archive, name, body):
    member = tarfile.TarInfo(name)
    member.size = len(body)
    archive.addfile(member, BytesIO(body))


def write_reports(path, reports):
    """One-item heuristic selections and a stronger three-item DP selection."""
    with tarfile.open(path, 'w:xz') as archive:
        for d in tier1.DENSITIES:
            for family in reports.FAMILIES:
                if family == 'DP_Heuristic':
                    stem = 'Alpha_0_Result_80_DP_Cubic.txt'
                    lines = ['(k*,r*)=argmax_f(k,r)=(3,30), for 1<=k<=85400, for 0<=r<=30',
                             'f(k*,r*)=18.0000', 'S(k*,r*)= 1 2 3', 'Capacity b=30',
                             'Selected objects total weight=30',
                             reports.SOLUTION[family] + ': 1 1 1' + ' 0'*77]
                else:
                    stem = 'results_80.txt'
                    lines = ['Best Cost = 3', 'Capacity = 30', 'Selected objects total weight=10',
                             reports.SOLUTION[family] + ': 1' + ' 0'*79]
                record = '\n'.join(lines + ['Time spent=0.1', ''])
                # The first two headers are required, but their bodies must be ignored.
                body = ''.join(f'Instance {i}, n=80 objects\n' + (record if i >= 3 else '')
                               for i in range(1, 11))
                add_member(archive, f'All_Results/Results_{family}_CI/{d}/{stem}', body.encode())


def write_transfer(folder, extract, wanted):
    """A miniature 80-part transfer using the real raw-DEFLATE, gzip and tar readers."""
    arrays = instance(80, 25)
    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz', compresslevel=0) as archive:
        for name, target in wanted.items():
            body = ' '.join(map(str, arrays[target[-1]].flat)).encode()
            add_member(archive, name, body)
        add_member(archive, 'CKP_Classical_Instances/25/C_1_80_25.txt', b'ignore me')
    member = buf.getvalue()
    encoder = zlib.compressobj(0, wbits=-15)
    payload = encoder.compress(member) + encoder.flush()
    extract.SIZE, extract.CRC = len(member), zlib.crc32(member)
    extract.inflate = partial(extract.inflate, size=extract.SIZE, crc=extract.CRC)
    extract.STORED, extract.STEP = len(payload), (len(payload)+79)//80
    pieces = folder.parent / 'pieces'
    pieces.mkdir()
    lines = []
    for j, offset in enumerate(range(0, len(payload), extract.STEP)):
        name = f'{j:04d}.part'
        part = payload[offset:offset+extract.STEP]
        (pieces / name).write_bytes(part)
        lo = extract.START + offset
        lines.append(f'{name} {lo} {lo+len(part)-1} {len(part)} {digest(part)} 0.1')
    lines.append(f'TRANSFER_COMPLETE {len(payload)}')
    log = '\n'.join(lines).encode()
    (folder / 'transfer.log').write_bytes(log)
    return digest(log)


class UnsealTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / 'synthetic'
        self.folder.mkdir()
        self.archive = self.folder / 'All_Results.tar.xz'
        self.modules = tier1.load_staging(Path(__file__).resolve().parents[1] / 'classical')

    def test_roster_and_private_staging(self):
        keys = {(d, 80, i) for d in (25, 50, 75, 100) for i in range(3, 11)}
        self.assertEqual(set(tier1.KEYS), keys)
        self.assertEqual(len(tier1.KEYS), 32)
        expected = {f'CKP_Classical_Instances/{d}/{a}_{i}_80_{d}.txt': f'{d}_80_{i}_{a}'
                    for d, n, i in keys for a in 'CPDWB'}
        self.assertEqual(len(tier1.WANTED), 160)
        self.assertEqual(tier1.WANTED, expected)
        extract, reports, _ = self.modules
        self.assertEqual(extract.WANTED, expected)
        self.assertEqual(reports.IDS, {80: tuple(range(3, 11))})
        self.assertIsNot(sys.modules.get('reports'), reports)
        (self.folder / 'reports.py').write_text('raise RuntimeError("must not execute")')
        with self.assertRaisesRegex(ValueError, 'staging source'):
            tier1.load_staging(self.folder)

    def test_synthetic_report_grid_and_pin(self):
        _, reports, _ = self.modules
        write_reports(self.archive, reports)
        with self.assertRaisesRegex(ValueError, 'pinned'):
            tier1.parse_reports(self.archive, reports)
        reports.ARCHIVE_SHA256 = digest(self.archive.read_bytes())
        grid = tier1.parse_reports(self.archive, reports)
        self.assertEqual(set(grid), set(tier1.KEYS))
        for row in grid.values():
            self.assertEqual({name: data['value'] for name, data in row.items()},
                             dict(FH=3, CAH=3, SA=3, DP_Heuristic=18))

    def test_one_synthetic_case_through_receipt(self):
        extract, reports, score = self.modules
        out = self.folder.parent / 'output'
        wanted = {name: value for name, value in tier1.WANTED.items()
                  if value.startswith('25_80_3_')}
        pin = write_transfer(self.folder, extract, wanted)
        write_reports(self.archive, reports)
        reports.ARCHIVE_SHA256 = digest(self.archive.read_bytes())
        reports.IDS = {80: (3,)}
        with patch.object(tier1, 'load_staging', return_value=self.modules), \
                patch.multiple(tier1, KEYS=((25, 80, 3),), WANTED=wanted, DENSITIES=(25,)):
            with self.assertRaisesRegex(ValueError, 'receipt digest'):
                tier1.unseal(self.folder, out)
            self.assertFalse(out.exists())
            with patch.object(tier1, 'TRANSFER_SHA256', pin):
                receipt = tier1.unseal(self.folder, out)
                with self.assertRaisesRegex(ValueError, 'empty output'):
                    tier1.unseal(self.folder, out)
                failed = out.parent / 'failed'
                with patch.object(score, 'verify', return_value={'ok': False}), \
                        self.assertRaisesRegex(ValueError, 'score'):
                    tier1.unseal(self.folder, failed)
                self.assertFalse((failed / 'tier1_unseal_receipt.json').exists())
        self.assertEqual(receipt, json.loads((out / 'tier1_unseal_receipt.json').read_bytes()))
        self.assertEqual({p.name for p in (out / 'selected').iterdir()},
                         set(wanted.values()) | {'seal.json'})
        seal = digest((out / 'selected' / 'seal.json').read_bytes())
        self.assertEqual(receipt['seal_sha256'], seal)
        self.assertEqual(receipt['heuristic_best'], {'25_80_3': 18})
        self.assertEqual(receipt['metadata']['25_80_3'],
                         dict(k_max=3, weight_sum=800, capacity=30, seal_sha256=seal))
        blob = (out / '25_80_3' / 'canonical.npz').read_bytes()
        self.assertEqual(receipt['cases'], {'25_80_3': digest(blob)})
        canonical.inputs_v2(blob, digest(blob), '25_80_3')


if __name__ == '__main__':
    unittest.main()
