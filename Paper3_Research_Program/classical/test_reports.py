"""Run synthetic checks or supply All_Results.tar.xz as the sole argument."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import reports as rp


class ReportTest(unittest.TestCase):
    def test_dp_fields(self):
        lines = ['(k*,r*)=argmax_f(k,r)=(3,40), for 1<=k<=14, for 0<=r<=44',
                 'f(k*,r*)=9007199254740993.000000', 'S(k*,r*)= 4 1', 'Capacity b=44',
                 'Selected objects total weight=40',
                 'Heuristic Optimal Solution x_heuristic: 1 0 0 1', 'Time spent=0.13']
        def read(ls):
            return rp._record('DP_Heuristic', 4, ls, 'fixture')
        self.assertEqual(read(lines), dict(bits='1001', value=9007199254740993,
                                           weight=40, capacity=44))
        for index, old, new in ((0, '(3,40)', '(0,40)'), (0, ',40)', ',41)'),
                                (1, '.000000', '.000001'), (2, '4 1', '4 1 1'),
                                (2, '4 1', '3 1'), (2, '4 1', '3 0'),
                                (3, '=44', '=39'), (4, '=40', '=60'),
                                (5, '1 0 0 1', '1 0 1'), (5, '0 0', '2 0')):
            broken = lines.copy()
            broken[index] = lines[index].replace(old, new)
            with self.subTest(bad=broken[index]), self.assertRaises(ValueError):
                read(broken)
        for broken in (lines[:-1], lines + [lines[1]]):
            with self.assertRaises(ValueError):
                read(broken)

    def test_index_and_merge(self):
        sample = ('Best Cost = 6\nCapacity = 51\nSelected objects total weight=30\n'
                  'Best Optimal Solution Forrester Heuristic: 1' + ' 0'*39 + '\nTime spent=1.2\n')
        body = ''.join(f'Instance {i}, n=40 objects\n{sample}' for i in range(1, 11)).encode()
        read = lambda b: list(rp._selected(b, 'FH', 40, 'fixture'))
        [(idx, row)] = read(body)
        self.assertEqual(idx, 1)
        self.assertEqual(row['source_sha256'], rp.sha256(body).hexdigest())
        for broken in (body.replace(b'Instance 2,', b'Instance 1,'),
                       body.split(b'Instance 10,')[0], body.replace(b'n=40', b'n=41')):
            with self.assertRaises(ValueError):
                read(broken)
        for name, rec in [('FH', row), ('SA', dict(row, capacity=55)), ('SA', dict(row, value=8))]:
            with self.assertRaises(ValueError):
                rp._merge({'FH': row}, name, rec, 'fixture')

    def test_digest_first(self):
        with patch.object(Path, 'read_bytes', return_value=b'x'*779104):
            with self.assertRaisesRegex(ValueError, 'pinned'):
                rp.parse_reports('fixture')


def check_archive(path):
    data = rp.parse_reports(path)
    assert len(data) == 12
    assert len({r['source_sha256'] for row in data.values() for r in row.values()}) == 32
    for d, b80, b40 in [(25, (887, 2332), 431), (50, (2074, 1275), 107),
                         (75, (1343, 1830), 245), (100, (1532, 1230), 133)]:
        for n, caps in ((80, b80), (40, [b40])):
            for i, cap in enumerate(caps, 1):
                row = data[d, n, i]
                assert set(row) == {'FH', 'SA', 'CAH', 'DP_Heuristic'}
                assert all(v['capacity'] == cap and len(v['bits']) == n for v in row.values())
    assert [data[25, 80, 1][f]['value'] for f in rp.FAMILIES] == [1057184, 1013596, 329247, 1058853]
    assert data[75, 40, 1]['DP_Heuristic']['weight'] == 244
    print('All 48 rows from 32 CI report files checked. Tensor checks remain separate.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required for the archive check')
    if len(sys.argv) == 2 and not sys.argv[1].startswith('-'):
        check_archive(sys.argv.pop())
    unittest.main()
