"""Only in-memory synthetic receipts. No archive, scheduler or tensor IO."""
import json
from math import comb
import unittest
from unittest.mock import patch

import join as j


def dump(data):
    return json.dumps(data, sort_keys=True).encode()


def h(text):
    return j.digest(text.encode())


class Receipts(unittest.TestCase):
    def setUp(self):
        self.files, self.refs = {}, {}
        chunks, pos = [], 910022
        for index in range(80):
            count = min(64 << 20, 5355606741-pos)
            chunks.append(f'{index:04d}.part {pos} {pos+count-1} {count} {h(str(index))} 1.0')
            pos += count
        transfer = ('\n'.join(chunks)+'\nTRANSFER_COMPLETE 5354696719\n').encode()
        self.files['transfer.log'] = transfer
        self.seal = dict(chunks=80, stored=5354696719, size=5353065454, crc32='4305e18e',
                         log_sha256=j.digest(transfer), cpu_seconds=1, wall_seconds=2,
                         files={x+'_'+a: h(x+a) for x in j.NAMES for a in 'CPDWB'})
        self.files['seal.json'] = dump(self.seal)
        seal_hash = j.digest(self.files['seal.json'])
        canonical, logs = [], []
        for key, name in zip(j.KEYS, j.NAMES):
            d, n, i = key
            bits = '111'+'0'*(n-3)
            self.refs[key] = refs = {}
            rows = {}
            for fam in j.FAMILIES:
                refs[fam] = dict(weight=60, capacity=400, value=6, bits=bits, source_sha256=h(name+fam))
                rows[fam] = dict(ok=True, mismatches=[], count=3, weight=60, capacity=400, linear=1,
                                 pair=2, triple=3, ordered_pair=2, ordered_triple=3, total=6,
                                 reported_value=6, reported_weight=60, reported_capacity=400,
                                 source_sha256=h(name+fam), bits_sha256=h(bits))
            support = dict(pair_slots=comb(n, 2), triple_slots=comb(n, 3), pairs=1, triples=1,
                           ordered_pairs=1, ordered_triples=1, repeated_pairs=0, repeated_triples=0)
            rec = dict(d=d, n=n, i=i, ok=True, capacity=400, weight_range_ok=True, weight_min=20,
                       weight_max=20, weight_total=20*n, lightest15_weight=300, max_cardinality=20,
                       support=support, reports=rows, sha256={a:h(name+a) for a in 'CPDWB'},
                       output_sha256=h(name), reports_sha256=j.ARCHIVE, seal_sha256=seal_hash,
                       cpu_seconds=1.25, wall_seconds=1.5)
            blob = self.files[f'records/{name}.json'] = dump(rec)
            canonical.append(f'{h(name)}  results/{name}/canonical.npz\n')
            logs.append(f'CASE {name} True {j.digest(blob)}\n')
        self.files['canonical.sha256'] = ''.join(canonical).encode()
        self.jobs = dict(extract=dict(id='t1', signature=j.PREFIX+'extract/shard_0_node001', state='done',
                         log=f'EXTRACTION_OK {seal_hash}\nDONE classical extraction\n'), score=[])
        for i, a in enumerate((0, 6)):
            b = a+6
            self.jobs['score'].insert(0, dict(id=f't{i+2}', start=a, end=b, state='done',
                signature=j.PREFIX+f'rescore/shard_{i}_node00{i+2}',
                log=''.join(reversed(logs[a:b]))+f'SHARD_OK {a} {b}\nDONE classical rescore\n'))
        self.fst = self.jobs['score'][1]
        self.name = 'records/'+j.NAMES[0]+'.json'

    def verify(self, **checks):
        self.files['jobs.json'] = dump(self.jobs)
        names = {x[8:] for x in self.files if x.startswith('records/')}
        with patch.object(j, 'read', lambda p: self.files[str(p)]), \
             patch.object(j, 'record_names', return_value=names), \
             patch.object(j, 'TRANSFER', self.seal['log_sha256']), \
             patch.object(j.reports, 'parse_reports', return_value=self.refs):
            return j.verify('.', **checks)

    def test_success(self):
        merged = self.verify(jobs_sha256=j.digest(dump(self.jobs)),
                             canonical_sha256=j.digest(self.files['canonical.sha256']))
        self.assertTrue(merged['ok'])
        self.assertEqual((merged['cases'], merged['checks'], merged['scoring_child_cpu']), (12, 48, 15))
        self.assertEqual(len(merged['rows']), 12)
        self.assertEqual(len(merged['canonical_sha256']), 12)
        self.assertEqual(len(merged['receipt_sha256']), 12)

    def test_scheduler(self):
        log, sig = self.fst['log'], self.fst['signature']
        for field, value in [
            ('id', 't1'), ('state', 'running'), ('start', False), ('start', 1), ('end', 7),
            ('signature', sig.replace('rescore', 'extract')), ('signature', sig.replace('002', '007')),
            ('signature', sig.replace('shard_0', 'shard_1')), ('signature', 'other/'+sig),
            ('log', log.split('\n', 1)[1]), ('log', log.splitlines(True)[0]+log),
            ('log', log.replace('True', 'False')), ('log', log.replace(j.NAMES[0], j.NAMES[6])),
            ('log', log.replace('SHARD_OK 0 6', 'SHARD_OK 0 12')), ('log', log+'FAILED\n')]:
            with self.subTest(field=field, value=value), patch.dict(self.fst, {field:value}):
                self.assertRaises(ValueError, self.verify)
        for change in (dict(state='failed'), dict(log='DONE classical extraction\n'), dict(id='t2')):
            with patch.dict(self.jobs['extract'], change):
                self.assertRaises(ValueError, self.verify)
        self.jobs['score'].pop(0)
        self.assertRaises(ValueError, self.verify)

    def test_file_links(self):
        c = self.files['canonical.sha256']
        for path, data in [('transfer.log', b''), ('seal.json', self.files['seal.json']+b' '),
                           (self.name, self.files[self.name]+b' '), ('records/extra.json', b'{}'),
                           ('canonical.sha256', c+c), ('canonical.sha256', c.split(b'\n',1)[1]),
                           ('canonical.sha256', c.replace(h(j.NAMES[0]).encode(), b'f'*64))]:
            with self.subTest(path=path), patch.dict(self.files, {path:data}):
                self.assertRaises(ValueError, self.verify)
        self.assertRaises(ValueError, self.verify, jobs_sha256='0'*64)
        self.assertRaises(ValueError, self.verify, canonical_sha256='0'*64)
        self.files.pop(self.name)
        self.assertRaises(ValueError, self.verify)

    def test_record_even_if_log_hash_edited(self):
        original = self.files[self.name]
        for path, value in [
            ('ok',1), ('i',2), ('seal_sha256',h('bad')), ('reports_sha256',h('bad')),
            ('sha256.C',h('bad')), ('output_sha256',h('bad')), ('weight_total',799),
            ('lightest15_weight',301), ('max_cardinality',19), ('support.triple_slots',2),
            ('support.ordered_pairs',3), ('support.repeated_pairs',41), ('cpu_seconds',float('nan')),
            ('wall_seconds',-1), ('reports.FH.source_sha256',h('bad')), ('reports.SA.bits_sha256',h('bad')),
            ('reports.CAH.weight',55), ('reports.FH.total',7), ('reports.FH.linear',True),
            ('reports.DP_Heuristic.reported_capacity',401), ('reports.FH.ordered_pair',3),
            ('reports.FH.linear',2), ('reports.SA.ok',False), ('reports.FH.mismatches',['a']),
            ('reports.FH',None), ('reports.other',{}), ('duplicate',True), ('same_vector',True)]:
            rec = json.loads(original)
            dst, parts = rec, path.split('.')
            for part in parts[:-1]:
                dst = dst[part]
            if path == 'same_vector':
                rec['reports']['FH'].update(linear=2, ordered_pair=1, pair=1)
            else:
                dst[parts[-1]] = value
            changed = b'{"ok":true,'+original[1:] if path == 'duplicate' else dump(rec)
            log = self.fst['log'].replace(j.digest(original), j.digest(changed))
            with self.subTest(path=path), patch.dict(self.files, {self.name:changed}), \
                 patch.dict(self.fst, log=log):
                self.assertRaises(ValueError, self.verify)


if __name__ == '__main__':
    unittest.main()
