"""Cluster-only extraction and verification of the 32 held-out classical cases."""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import accumulate
import json
import lzma
from pathlib import Path
import sys
import tarfile
from types import ModuleType

if __package__:
    from .canonical_v2 import inputs_v2
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ckp_confirm.canonical_v2 import inputs_v2


DENSITIES = (25, 50, 75, 100)
IDS = tuple(range(3, 11))
KEYS = tuple((d, 80, i) for d in DENSITIES for i in IDS)
LETTERS = 'CPDWB'
WANTED = {f'CKP_Classical_Instances/{d}/{a}_{i}_{n}_{d}.txt': f'{d}_{n}_{i}_{a}'
          for d, n, i in KEYS for a in LETTERS}

# classical/join.py pins the transfer. The three sources at 5733d5b9 supply
# the ZIP boundaries, CRC, report archive digest and all numerical checks.
TRANSFER_SHA256 = '3fb11df9186ac9cc945f50f0311790e7b146485e256acadaca97c41e58245c33'
_SOURCE_SHA256 = {
    'extract': '0de1f1586b55643d689b25f341b2f669cc60b3e69b133e2791eed73801892181',
    'reports': 'aaa08f91eec7e992a9dad6067bac7a0683b8530c4629870d871c44b62f0751eb',
    'score': '86db5d8c7363246cecb5250d49a0e760ba76b3faa813601d4899d1f612bc13a0',
}


def _module(folder, name):
    """Execute exactly the checked source, without importing a cached .pyc."""
    path = folder / f'{name}.py'
    source = path.read_bytes()
    if sha256(source).hexdigest() != _SOURCE_SHA256[name]:
        raise ValueError(f'unexpected staging source {path.name}')
    module = ModuleType(f'_tier1_{name}')
    module.__file__ = str(path)
    exec(compile(source, str(path), 'exec'), vars(module))
    return module


def load_staging(input_staging_dir):
    """Bind extract's absolute sibling import to a private confirmation roster."""
    folder = Path(input_staging_dir)
    reports = _module(folder, 'reports')
    reports.IDS = {80: IDS}
    missing = object()
    previous = sys.modules.get('reports', missing)
    sys.modules['reports'] = reports
    try:
        extract = _module(folder, 'extract')
    finally:
        if previous is missing:
            del sys.modules['reports']
        else:
            sys.modules['reports'] = previous
    extract.require(extract.KEYS == KEYS and extract.WANTED == WANTED, 'extraction roster')
    return extract, reports, _module(folder, 'score')


def parse_reports(path, reports):
    """Adapt the fixed 12-case report grid, retaining its header, record and merge checks."""
    raw = Path(path).read_bytes()
    reports._require(sha256(raw).hexdigest() == reports.ARCHIVE_SHA256,
                     'Expected the pinned All_Results.tar.xz archive')
    results = {key: {} for key in KEYS}
    members = {}
    for d in DENSITIES:
        for family in reports.FAMILIES:
            stem = ('Alpha_0_Result_80_DP_Cubic.txt' if family == 'DP_Heuristic'
                    else 'results_80.txt')
            members[f'All_Results/Results_{family}_CI/{d}/{stem}'] = d, family
    seen = set()
    with tarfile.open(fileobj=BytesIO(lzma.decompress(raw)), mode='r:') as archive:
        for member in archive:
            name = member.name
            if name not in members:
                continue
            reports._require(name not in seen and member.isfile() and member.size > 0,
                             (name, 'member'))
            seen.add(name)
            d, family = members[name]
            with archive.extractfile(member) as stream:
                body = stream.read()
            for i, record in reports._selected(body, family, 80, name):
                key = (d, 80, i)
                reports._merge(results[key], family, record, key)
    reports._require(seen == members.keys() and
                     all(row.keys() == set(reports.FAMILIES) for row in results.values()),
                     'incomplete confirmation report grid')
    return results


def _write_json(path, record):
    data = json.dumps(record, sort_keys=True, allow_nan=False).encode('utf-8')
    with path.open('xb') as stream:
        stream.write(data)
    return sha256(data).hexdigest()


def unseal(input_staging_dir, out_dir, *, pieces_dir=None):
    """Release a receipt only after the full stream and all 128 scores verify."""
    folder, out = Path(input_staging_dir), Path(out_dir)
    pieces = folder.parent / 'pieces' if pieces_dir is None else Path(pieces_dir)
    extract, reports, score = load_staging(folder)
    log = (folder / 'transfer.log').read_bytes()
    extract.require(sha256(log).hexdigest() == TRANSFER_SHA256, 'receipt digest changed')
    rows = extract.manifest(log.decode('utf-8').splitlines())
    extract.require(len(rows) == 80, 'incomplete transfer')

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    extract.require(not any(out.iterdir()), 'expected an empty output directory')
    selected = out / 'selected'
    files = extract.collect(extract.inflate(pieces, rows), selected, wanted=WANTED)
    seal = dict(files=files, chunks=len(rows), stored=extract.STORED, size=extract.SIZE,
                crc32=f'{extract.CRC:08x}', log_sha256=TRANSFER_SHA256)
    seal_sha256 = _write_json(selected / 'seal.json', seal)

    published = parse_reports(folder / 'All_Results.tar.xz', reports)
    cases, metadata, heuristic_best = {}, {}, {}
    for d, n, i in KEYS:
        key = f'{d}_{n}_{i}'
        paths = {a: selected / f'{key}_{a}' for a in LETTERS}
        expected = {a: files[path.name] for a, path in paths.items()}
        extract.require(all(path.is_file() and not path.is_symlink()
                            and path.stat().st_size <= 16 * extract.BLOCK
                            and extract.digest(path) == expected[a] for a, path in paths.items()),
                        f'{key} changed after extraction')
        target = out / key / 'canonical.npz'
        target.parent.mkdir(mode=0o700, exist_ok=False)
        records = published[d, n, i]
        result = score.verify((d, n, i), paths, records, target)
        extract.require(result['ok'] is True and result['sha256'] == expected,
                        f'{key} score or input digest mismatch')
        digest = result['output_sha256']
        _, _, _, weights, capacity = inputs_v2(target.read_bytes(), digest, key, mode='tier1_exact')
        cases[key] = digest
        capacity = int(capacity)
        metadata[key] = dict(k_max=sum(w <= capacity for w in accumulate(sorted(map(int, weights)))),
                             weight_sum=sum(map(int, weights)), capacity=capacity,
                             seal_sha256=seal_sha256)
        # Published values are post-hoc receipt metadata only.
        heuristic_best[key] = max(row['value'] for row in records.values())

    extract.require(extract.digest(selected / 'seal.json') == seal_sha256, 'selection seal changed')
    extract.require(all(extract.digest(out / key / 'canonical.npz') == digest
                        for key, digest in cases.items()), 'canonical output changed')
    receipt = dict(cases=cases, metadata=metadata, heuristic_best=heuristic_best,
                   seal_sha256=seal_sha256, transfer_sha256=TRANSFER_SHA256,
                   reports_sha256=reports.ARCHIVE_SHA256)
    _write_json(out / 'tier1_unseal_receipt.json', receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-staging-dir', type=Path, required=True)
    parser.add_argument('--pieces-dir', type=Path, help='defaults to the sibling pieces directory')
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = unseal(args.input_staging_dir, args.out_dir, pieces_dir=args.pieces_dir)
    print('TIER1_UNSEAL_OK', len(receipt['cases']), receipt['seal_sha256'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
