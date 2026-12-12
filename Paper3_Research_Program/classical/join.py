"""Check compact CKP receipts against the R37 roster and pinned reports.

Input jobs.json must be a complete, trusted scheduler export and canonical.sha256
must be collected independently on the server. This checks their consistency.
It cannot authenticate a fabricated export or reconstruct a tensor from hashes.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import reports

TRANSFER = '3fb11df9186ac9cc945f50f0311790e7b146485e256acadaca97c41e58245c33'
ARCHIVE = '16584b2a8eaf5c909223ae18279ac85e35ba1f7b69dca0011361a1429b33b157'
DEFAULT_REPORTS = 'All_Results.tar.xz'
PREFIX = 'P3Classical/5733d5b9_01a2692a/'
KEYS = tuple((d, n, i) for d in (25, 50, 75, 100) for n, i in ((40, 1), (80, 1), (80, 2)))
NAMES = tuple('%d_%d_%d' % key for key in KEYS)
FAMILIES = ('FH', 'CAH', 'SA', 'DP_Heuristic')
HEX = r'[a-f0-9]{64}'
I64 = 2**63 - 1


def check(condition, error):
    if not condition:
        raise ValueError(error)


def digest(blob):
    return sha256(blob).hexdigest()


def read(path):
    check(path.is_file() and not path.is_symlink(), f'missing or linked file {path.name}')
    return path.read_bytes()


def record_names(path):
    check(path.is_dir() and not path.is_symlink(), 'missing or linked records directory')
    return {p.name for p in path.iterdir()}


def pairs(items):
    obj = dict(items)
    check(len(obj) == len(items), 'duplicate JSON field')
    return obj


def reject(token):
    raise ValueError(f'invalid JSON number {token}')


def parse(blob):
    return json.loads(blob.decode('utf-8'), object_pairs_hook=pairs, parse_constant=reject)


def fields(obj, expected, context):
    check(type(obj) is dict and set(obj) == set(expected), f'{context} fields')


def integers(obj, names, context):
    for name in names:
        check(type(obj[name]) is int and obj[name] >= 0, f'{context} invalid {name}')


def timing(obj, context):
    for name in ('cpu_seconds', 'wall_seconds'):
        value = obj[name]
        check(type(value) in (int, float) and 0 <= value < math.inf, f'{context} {name}')


def check_seal(seal, transfer):
    check(digest(transfer) == TRANSFER == seal['log_sha256'], 'transfer log changed')
    lines = transfer.decode('ascii').splitlines()
    check(len(lines) == 81 and lines[-1] == 'TRANSFER_COMPLETE 5354696719', 'transfer end')
    start = 910022
    for index, line in enumerate(lines[:-1]):
        count = min(64 << 20, 5355606741 - start)
        parts = line.split()
        check(len(parts) == 6 and parts[:4] ==
              [f'{index:04d}.part', str(start), str(start+count-1), str(count)]
              and re.fullmatch(HEX, parts[4]), f'chunk {index}')
        start += count
    check(start == 5355606741, 'transfer coverage')
    fields(seal, ('chunks', 'stored', 'size', 'crc32', 'log_sha256', 'files',
                  'cpu_seconds', 'wall_seconds'), 'seal')
    integers(seal, ('chunks', 'stored', 'size'), 'seal')
    timing(seal, 'seal')
    check((seal['chunks'], seal['stored'], seal['size'], seal['crc32']) ==
          (80, 5354696719, 5353065454, '4305e18e'), 'member identity')
    fields(seal['files'], {x+'_'+a for x in NAMES for a in 'CPDWB'}, '60 inputs')
    for name, value in seal['files'].items():
        check(re.fullmatch(HEX, value), f'input hash {name}')


def check_jobs(jobs, seal_hash):
    fields(jobs, ('extract', 'score'), 'jobs')
    ids, signatures, hashes = set(), set(), {}

    def terminal(job, stage, index):
        keys = {'id', 'signature', 'state', 'log'}
        fields(job, keys if stage == 'extract' else keys | {'start', 'end'}, stage)
        task, sig = job['id'], job['signature']
        check(re.fullmatch(r't[1-9][0-9]*', task) and task not in ids, 'task ID')
        base = PREFIX + stage + f'/shard_{index}_'
        check(re.fullmatch(re.escape(base) + 'node00[1-6]', sig) and sig not in signatures,
              f'{task} wrong or repeated signature')
        check(job['state'] == 'done' and type(job['log']) is str, f'{task} not done')
        ids.add(task)
        signatures.add(sig)
        return [line for line in job['log'].splitlines() if line.strip()]

    check(terminal(jobs['extract'], 'extract', 0) ==
          ['EXTRACTION_OK '+seal_hash, 'DONE classical extraction'], 'extraction markers')
    check(type(jobs['score']) is list and 0 < len(jobs['score']) <= len(KEYS), 'score jobs')
    cursor = 0
    for j, job in enumerate(sorted(jobs['score'], key=lambda x: x['start'])):
        lines = terminal(job, 'rescore', j)
        integers(job, ('start', 'end'), job['id'])
        a, b = job['start'], job['end']
        check(cursor == a < b <= len(KEYS), f'shard {j} coverage')
        check(lines[-2:] == [f'SHARD_OK {a} {b}', 'DONE classical rescore'],
              f'shard {j} markers')
        for line in lines[:-2]:
            found = re.fullmatch(r'CASE ([0-9_]+) True ('+HEX+')', line)
            check(found is not None, f'shard {j} invalid CASE')
            case, checksum = found.groups()
            check(case in NAMES[a:b] and case not in hashes, f'{case} duplicate or wrong shard')
            hashes[case] = checksum
        cursor = b
    check(cursor == len(KEYS) and set(hashes) == set(NAMES), 'incomplete CASE coverage')
    return hashes


def canonical_hashes(blob):
    out = {}
    for line in blob.decode('ascii').splitlines():
        found = re.fullmatch('('+HEX+r')  results/([0-9_]+)/canonical\.npz', line)
        check(found is not None, 'invalid canonical digest line')
        value, case = found.groups()
        check(case in NAMES and case not in out, 'unknown or duplicate canonical key')
        out[case] = value
    check(set(out) == set(NAMES), 'incomplete canonical roster')
    return out


def check_report(row, ref, rec, context):
    nums = ('count', 'weight', 'capacity', 'linear', 'total', 'pair', 'triple',
            'ordered_pair', 'ordered_triple', 'reported_capacity', 'reported_weight', 'reported_value')
    fields(row, nums + ('ok', 'mismatches', 'source_sha256', 'bits_sha256'), context)
    integers(row, nums, context)
    check(row['ok'] is True and row['mismatches'] == [], f'{context} check failed')
    check(row['bits_sha256'] == digest(ref['bits'].encode('ascii'))
          and row['source_sha256'] == ref['source_sha256'], f'{context} report identity')
    count, weight = row['count'], row['weight']
    check(count == ref['bits'].count('1') <= rec['max_cardinality']
          and weight == row['reported_weight'] == ref['weight'] <= rec['capacity']
          and row['capacity'] == row['reported_capacity'] == ref['capacity'] == rec['capacity']
          and row['total'] == row['reported_value'] == ref['value'], f'{context} reported values')
    for m, w in ((count, weight), (rec['n']-count, rec['weight_total']-weight)):
        check(m*rec['weight_min'] <= w <= m*rec['weight_max'], f'{context} weight interval')
        if m >= 15:
            check(w >= rec['lightest15_weight'], f'{context} lightest prefix')
    check(row['pair'] == row['ordered_pair'] and row['triple'] == row['ordered_triple']
          and row['total'] == row['linear']+row['pair']+row['triple'], f'{context} subtotals')
    check(row['linear'] <= count*I64 and
          all(row[name] <= I64*min(rec['support'][name+'s'], math.comb(count, k))
              for k, name in ((2, 'pair'), (3, 'triple'))), f'{context} component bounds')


def check_record(rec, key, seal, seal_hash, output, refs):
    name = '%d_%d_%d' % key
    nums = ('d', 'n', 'i', 'capacity', 'weight_min', 'weight_max', 'weight_total',
            'lightest15_weight', 'max_cardinality')
    fields(rec, nums + ('cpu_seconds', 'wall_seconds', 'reports_sha256', 'seal_sha256',
                        'reports', 'support', 'ok', 'sha256', 'output_sha256', 'weight_range_ok'), name)
    integers(rec, nums, name)
    timing(rec, name)
    check(rec['ok'] is True and rec['weight_range_ok'] is True and
          (rec['d'], rec['n'], rec['i']) == key, f'{name} unsuccessful or mislabelled')
    check(rec['seal_sha256'] == seal_hash and rec['reports_sha256'] == ARCHIVE
          and rec['output_sha256'] == output
          and rec['sha256'] == {a: seal['files'][name+'_'+a] for a in 'CPDWB'}, f'{name} linkage')
    n, k, b = rec['n'], rec['max_cardinality'], rec['capacity']
    lo, hi, total = rec['weight_min'], rec['weight_max'], rec['weight_total']
    prefix = rec['lightest15_weight']
    check(10 <= lo <= hi <= 50 and 0 < b <= I64 and lo*15 <= prefix <= lo+14*hi
          and prefix*n <= 15*total and (n-16)*lo+hi <= total-prefix <= (n-15)*hi
          and min(n, b//hi) <= k <= min(n, b//lo)
          and (k == n) == (total <= b) and (k >= 15) == (prefix <= b),
          f'{name} cardinality and weights')
    s = rec['support']
    support = ('pair_slots', 'triple_slots', 'pairs', 'triples', 'ordered_pairs',
               'ordered_triples', 'repeated_pairs', 'repeated_triples')
    fields(s, support, name)
    integers(s, support, name)
    for order, label in ((2, 'pair'), (3, 'triple')):
        slots, ways = math.comb(n, order), math.factorial(order)
        count = s[label+'s']
        check(s[label+'_slots'] == slots and count <= slots
              and count <= s['ordered_'+label+'s'] <= ways*count
              and s['repeated_'+label+'s'] <= n**order-ways*slots, f'{name} {label} support')
    fields(rec['reports'], FAMILIES, name)
    identical = {}
    for family in FAMILIES:
        row = rec['reports'][family]
        check_report(row, refs[family], rec, name+' '+family)
        parts = (row['linear'], row['pair'], row['triple'])
        check(identical.setdefault(row['bits_sha256'], parts) == parts, f'{name} repeated vector')


def verify(folder, report_file=DEFAULT_REPORTS, jobs_sha256=None, canonical_sha256=None):
    folder = Path(folder)
    seal_data = read(folder/'seal.json')
    seal_hash = digest(seal_data)
    seal = parse(seal_data)
    check_seal(seal, read(folder/'transfer.log'))
    job_data = read(folder/'jobs.json')
    canon_data = read(folder/'canonical.sha256')
    if jobs_sha256 is not None:
        check(digest(job_data) == jobs_sha256, 'scheduler export digest')
    if canonical_sha256 is not None:
        check(digest(canon_data) == canonical_sha256, 'output inventory digest')
    jobs = parse(job_data)
    receipt_hashes = check_jobs(jobs, seal_hash)
    outputs = canonical_hashes(canon_data)
    check(reports.ARCHIVE_SHA256 == ARCHIVE, 'unexpected report source')
    refs = reports.parse_reports(report_file)
    check(set(refs) == set(KEYS), 'report roster')
    base = folder/'records'
    check(record_names(base) == {x+'.json' for x in NAMES}, 'receipt files')
    rows = []
    for key, name in zip(KEYS, NAMES):
        data = read(base/(name+'.json'))
        check(digest(data) == receipt_hashes[name], f'{name} receipt digest')
        row = parse(data)
        check_record(row, key, seal, seal_hash, outputs[name], refs[key])
        rows.append(row)
    return dict(ok=True, checks=48, cases=len(rows), diagnostics=8, wiring=4,
                jobs_sha256=digest(job_data), inventory_sha256=digest(canon_data),
                transfer_sha256=TRANSFER, reports_sha256=ARCHIVE, seal_sha256=seal_hash,
                extract_id=jobs['extract']['id'], score_ids=[j['id'] for j in jobs['score']],
                extraction_cpu=seal['cpu_seconds'], extraction_wall=seal['wall_seconds'],
                scoring_child_cpu=math.fsum(x['cpu_seconds'] for x in rows),
                scoring_child_wall_sum=math.fsum(x['wall_seconds'] for x in rows),
                receipt_sha256=receipt_hashes, canonical_sha256=outputs,
                rows=rows, scope='Compact receipt consistency only. Scheduler and resident hash exports are inputs.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder')
    cli.add_argument('--reports', default=DEFAULT_REPORTS)
    cli.add_argument('--jobs-sha256')
    cli.add_argument('--canonical-sha256')
    options = cli.parse_args()
    try:
        result = verify(options.folder, options.reports, options.jobs_sha256, options.canonical_sha256)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as error:
        print(json.dumps(dict(ok=False, reason=str(error))), file=sys.stderr)
        raise SystemExit(1)
