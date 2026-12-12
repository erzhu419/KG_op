"""Second barrier, after the archive receipt has been checked by the caller."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic, process_time

from extract import CRC, KEYS, LETTERS, SIZE, STORED, WANTED, digest, require
from reports import ARCHIVE_SHA256, parse_reports
from score import verify


def read_seal(folder, expected):
    body = (folder / 'seal.json').read_bytes()
    require(sha256(body).hexdigest() == expected, 'selection seal changed')
    record = json.loads(body)
    require((record['chunks'], record['stored'], record['size'], record['crc32']) ==
            (80, STORED, SIZE, f'{CRC:08x}'), 'unverified member')
    require(set(record['files']) == set(WANTED.values()), 'roster omitted or replaced')
    return record['files']


def run_case(args):
    key, reports, files, seal = args
    start, clock = process_time(), monotonic()
    d, n, i = key
    dirname = f'{d}_{n}_{i}'
    target = Path('results') / dirname
    target.mkdir(mode=0o700, exist_ok=False)
    paths = {a: Path('selected') / f'{dirname}_{a}' for a in LETTERS}
    try:
        expected = {a: files[p.name] for a, p in paths.items()}
        require(all(not p.is_symlink() and p.is_file() and p.stat().st_size <= (16 << 20)
                    and digest(p) == expected[a] for a, p in paths.items()), 'input changed')
        row = verify(key, paths, reports, target/'canonical.npz')
        require(row['sha256'] == expected, 'changed during scoring')
        if row['ok']:
            require(row['output_sha256'] == digest(target/'canonical.npz'), 'output changed')
    except (ValueError, OSError, KeyError) as exc:
        row = dict(d=d, n=n, i=i, ok=False, error=str(exc))
    row.update(cpu_seconds=process_time()-start, wall_seconds=monotonic()-clock,
               seal_sha256=seal, reports_sha256=ARCHIVE_SHA256)
    # A crash can leave arrays in place. Only complete, successful receipts count.
    temporary = target/'receipt.tmp'
    with temporary.open('x') as stream:
        json.dump(row, stream, sort_keys=True, allow_nan=False)
    temporary.rename(target/'receipt.json')
    print('CASE', dirname, row['ok'], digest(target/'receipt.json'), flush=True)
    return row['ok']


def run(expected, start, end, workers):
    require(0 <= start < end <= len(KEYS) and 1 <= workers <= end-start, 'invalid shard')
    files = read_seal(Path('selected'), expected)
    rows = parse_reports(Path('All_Results.tar.xz'))
    require(sorted(rows) == list(KEYS), 'reports disagree with roster')
    tasks = [(k, rows[k], files, expected) for k in KEYS[start:end]]
    Path('results').mkdir(mode=0o700, exist_ok=True)
    if workers == 1:
        checks = list(map(run_case, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            checks = list(pool.map(run_case, tasks))
    require(all(checks), 'quarantined case(s), inspect every receipt')
    print('SHARD_OK', start, end, flush=True)
    print('DONE classical rescore', flush=True)


if __name__ == '__main__':
    require(len(sys.argv) == 5, 'expected seal digest, start, end, workers')
    run(sys.argv[1], *map(int, sys.argv[2:]))
