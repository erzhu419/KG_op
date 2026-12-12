"""In-memory wiring checks only. No published tensor or report is read."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
import json
import unittest

import numpy as np
import score


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.key = (25, 4, 1)
        # Asymmetric, includes nonzero repeated indices that must be ignored.
        triples = [0]*64
        for i, j, k, value in [(0,1,2,1), (0,2,1,2), (1,0,2,4), (1,2,0,8),
                               (2,0,1,16), (2,1,0,32), (3,0,1,8), (3,1,1,21)]:
            triples[16*i + 4*j + k] = value
        self.data = dict(C=b'1.0 002.000\n4 8', B=b'60.0000 ', W=b'10 20 30 15',
                         P=b'0 3 13 11 7 0 0 0 0 23 0 0 0 0 0 99',
                         D=' '.join(map(str, triples)).encode())
        self.reports = {family: dict(bits=bits, weight=w, capacity=60, value=v)
                        for family, bits, w, v in [('FH','1110',60,116), ('CAH','1001',25,20),
                                                   ('SA','0000',0,0), ('DP_Heuristic','1101',45,40)]}
        self.blob = None

    def check_case(self):
        def writer(path, mode):
            self.assertEqual((str(path), mode), ('result.npz', 'xb'))
            buf = BytesIO()
            buf.close = lambda: setattr(self, 'blob', buf.getvalue())
            return buf
        with patch.object(Path, 'read_bytes', lambda p: self.data[str(p)]), \
             patch.object(Path, 'open', writer):
            row = score.verify(self.key, {k: Path(k) for k in self.data},
                               self.reports, Path('result.npz'))
        json.dumps(row, allow_nan=False)
        return row

    def test_orientation(self):
        row = self.check_case()
        self.assertTrue(row['ok'])
        self.assertEqual(row['support'], dict(pair_slots=6, triple_slots=4,
                         pairs=4, triples=2, ordered_pairs=5, ordered_triples=7,
                         repeated_pairs=1, repeated_triples=1))
        self.assertEqual(row['max_cardinality'], 3)
        self.assertIsNone(row['lightest15_weight'])
        self.assertEqual(row['output_sha256'], sha256(self.blob).hexdigest())
        with np.load(BytesIO(self.blob), allow_pickle=False) as z:
            self.assertEqual(set(z.files), set('CPDWB'))
            self.assertEqual(z['W'].tolist(), [10,20,30,15])
            self.assertEqual(z['C'].tolist(), [1,2,4,8])
            self.assertEqual(z['B'].item(), 60)
            self.assertEqual((z['P'][0,1], z['P'][1,0], z['P'][3,3]), (10,0,0))
            self.assertEqual((z['D'][0,1,2], z['D'][0,1,3], z['D'][3,1,1]), (63,8,0))

    def test_record_all_errors(self):
        self.reports['FH'].update(weight=10, capacity=50, value=1)
        self.reports['CAH']['value'] = 19
        self.reports['SA']['bits'] = '1111'
        row = self.check_case()
        self.assertFalse(row['ok'])
        self.assertIsNone(self.blob)
        self.assertEqual(row['reports']['FH']['mismatches'], ['weight','capacity','value'])
        self.assertEqual(row['reports']['CAH']['mismatches'], ['value'])
        self.assertIn('feasible', row['reports']['SA']['mismatches'])
        self.assertTrue(row['reports']['DP_Heuristic']['ok'])

    def test_malformed(self):
        for value in (b'-1', b'+1', b'1.3', b'1.0e1', b'inf', b'1_0',
                      b'NaN', b'.0', b'1.', b'0\x00', b'1 2', b'', b'9223372036854775808'):
            self.data['B'] = value
            with self.assertRaises(ValueError):
                self.check_case()
        self.assertIsNone(self.blob)

    def test_overflow(self):
        maximum = 2**63-1
        self.data['C'] = f'{maximum} 2 4 8'.encode()
        total = self.check_case()['reports']['FH']['total']
        self.assertEqual(total, maximum + 115)
        self.data['P'] = self.data['P'].replace(b'0 3 ', f'0 {maximum} '.encode())
        with self.assertRaises(ValueError):
            self.check_case()
        self.assertIsNone(self.blob)

    def test_missing_and_bad_support(self):
        self.reports['SA']['bits'] = '1200'
        with self.assertRaises(ValueError):
            self.check_case()
        del self.reports['SA']
        with self.assertRaises(ValueError):
            self.check_case()
        self.assertIsNone(self.blob)

    def test_weight_range(self):
        self.data['W'] = b'9 20 30 15'
        row = self.check_case()
        self.assertFalse(row['weight_range_ok'])
        self.assertFalse(row['ok'])
        self.assertIsNone(self.blob)


if __name__ == '__main__':
    unittest.main()
