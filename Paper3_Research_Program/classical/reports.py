"""Extract only 48 published heuristic reports. No tensor or optimum validation."""
from hashlib import sha256
from io import BytesIO
from math import comb
from pathlib import Path
import lzma
import re
import tarfile

ARCHIVE_SHA256 = '16584b2a8eaf5c909223ae18279ac85e35ba1f7b69dca0011361a1429b33b157'
DENSITIES = (25, 50, 75, 100)
FAMILIES = ('FH', 'CAH', 'SA', 'DP_Heuristic')
SOLUTION = {'FH': 'Best Optimal Solution Forrester Heuristic',
            'CAH': 'Best Optimal Solution Caprara Heuristic',
            'SA': 'Best Optimal Solution Simulated Annealing',
            'DP_Heuristic': 'Heuristic Optimal Solution x_heuristic'}
IDS = {80: (1, 2), 40: (1,)}


def _require(valid, context):
    if not valid:
        raise ValueError(context)


def _record(family, n, lines, context):
    """Parse one entry after the header, retaining integers without float conversion."""
    dp = family == 'DP_Heuristic'
    _require(len(lines) == (7 if dp else 5), (context, 'entry length'))

    def read(pattern, line):
        match = re.fullmatch(pattern, line)
        _require(match, (context, 'field', pattern))
        return match.groups()

    cost, capacity, weight, vector, clock = (
        (lines[1], *lines[3:]) if dp else lines)
    value = int(read(r'f\(k\*,r\*\)=([0-9]+)\.0+' if dp else
                     r'Best Cost = ([0-9]+)', cost)[0])
    cap = int(read(r'Capacity b=([0-9]+)' if dp else r'Capacity = ([0-9]+)', capacity)[0])
    total = int(read(r'Selected objects total weight=([0-9]+)', weight)[0])
    bits = ''.join(read(re.escape(SOLUTION[family]) + r': ([01](?: [01])*)', vector)[0].split())
    read(r'Time spent=[0-9]+\.[0-9]+', clock)
    _require(len(bits) == n, (context, 'bit count'))
    count = bits.count('1')
    _require(cap > 0 and 10*count <= total <= min(cap, 50*count),
             (context, 'capacity, aggregate weight or count'))
    if dp:
        k, r, limit, bound = map(int, read(
            r'\(k\*,r\*\)=argmax_f\(k,r\)=\(([0-9]+),([0-9]+)\), '
            r'for 1<=k<=([0-9]+), for 0<=r<=([0-9]+)', lines[0]))
        _require(1 <= k <= limit == n + comb(n, 2) + comb(n, 3)
                 and r == total and bound == cap, (context, 'DP indices'))
        selected = read(r'S\(k\*,r\*\)= ([1-9][0-9]*(?: [1-9][0-9]*)*)', lines[2])[0]
        # Equality as sorted lists rejects duplicates, zero-based IDs and substitutions.
        _require(sorted(map(int, selected.split())) ==
                 [j for j, bit in enumerate(bits, 1) if bit == '1'], (context, 'DP support'))
    return dict(bits=bits, value=value, weight=total, capacity=cap)


def _selected(body, family, n, name):
    groups = body.decode('ascii').split('Instance ')
    _require(len(groups) == 11 and not groups[0].strip(), (name, 'header count'))
    digest = sha256(body).hexdigest()
    for i, group in enumerate(groups[1:], 1):
        lines = [s.strip() for s in group.splitlines() if s.strip()]
        _require(lines and lines[0] == f'{i}, n={n} objects', (name, 'index', i))
        if i in IDS[n]:
            yield i, dict(_record(family, n, lines[1:], (name, i)), source_sha256=digest)


def _merge(row, family, rec, key):
    _require(family not in row, (key, 'duplicate', family))
    for prev in row.values():
        _require(prev['capacity'] == rec['capacity'], (key, 'capacities disagree'))
        if prev['bits'] == rec['bits']:
            _require((prev['weight'], prev['value']) == (rec['weight'], rec['value']),
                     (key, 'identical solutions with conflicting reports'))
    row[family] = rec


def parse_reports(path):
    """Return (density, n, one-based ID) -> family -> record, with per-file digests."""
    raw = Path(path).read_bytes()
    _require(len(raw) == 779104 and sha256(raw).hexdigest() == ARCHIVE_SHA256,
             'Expected the pinned All_Results.tar.xz archive')
    results = {(d, n, i): {} for d in DENSITIES for n in IDS for i in IDS[n]}
    members = {}
    for d in DENSITIES:
        for n in IDS:
            for family in FAMILIES:
                stem = (f'Alpha_0_Result_{n}_DP_Cubic.txt' if family == 'DP_Heuristic'
                        else f'results_{n}.txt')
                members[f'All_Results/Results_{family}_CI/{d}/{stem}'] = d, n, family
    seen = set()
    with tarfile.open(fileobj=BytesIO(lzma.decompress(raw)), mode='r:') as archive:
        for member in archive:
            name = member.name
            if name not in members:
                continue
            _require(name not in seen and member.isfile() and member.size > 0, (name, 'member'))
            seen.add(name)
            d, n, family = members[name]
            with archive.extractfile(member) as stream:
                body = stream.read()
            for i, rec in _selected(body, family, n, name):
                key = (d, n, i)
                _merge(results[key], family, rec, key)
    _require(seen == members.keys(), ('missing reports', sorted(members.keys() - seen)))
    _require(len(results) == 12 and all(set(row) == set(FAMILIES) for row in results.values()),
             'Incomplete 12 by 4 report grid')
    return {key: {family: row[family] for family in FAMILIES} for key, row in results.items()}
