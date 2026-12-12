"""Verify one classical CKP record. Preserve all ordered off-diagonal profit."""
from hashlib import sha256
from io import BytesIO
from itertools import accumulate, combinations, permutations
from math import comb
from pathlib import Path
import re

import numpy as np

_POWERS = dict(C=1, P=2, D=3, W=1, B=0)
_FAMILIES = ('FH', 'CAH', 'SA', 'DP_Heuristic')
_INTEGER = re.compile(rb'[0-9]+(?:\.0+)?')
_MAX = 2**63 - 1


def _checked(x, name):
    if x > _MAX:
        raise ValueError(f'{name} exceeds the int64 archive range')
    return x


def _parse(data, name, n):
    tokens = data.split()
    if len(tokens) != n ** _POWERS[name]:
        raise ValueError(f'{name} token count {len(tokens)}')
    values = []
    for pos, token in enumerate(tokens):
        if not _INTEGER.fullmatch(token):
            raise ValueError(f'{name} malformed value at offset {pos}')
        digits = token.partition(b'.')[0].lstrip(b'0') or b'0'
        if len(digits) > 19:
            raise ValueError(f'{name} exceeds the int64 archive range')
        values.append(_checked(int(digits), name))
    return values


def _combine(n, pairs, triples):
    """Use only increasing indices for each stored pair or triple."""
    p = np.zeros((n, n), dtype='<i8')
    t = np.zeros((n, n, n), dtype='<i8')
    p_count = p_nz = t_count = t_nz = 0
    for i, j in combinations(range(n), 2):
        a, b = pairs[i*n+j], pairs[j*n+i]
        p_count += (a != 0) + (b != 0)
        p_nz += a+b != 0
        p[i, j] = _checked(a+b, 'P merged')
    for idx in combinations(range(n), 3):
        total = 0
        for i, j, k in permutations(idx):
            value = triples[(i*n+j)*n+k]
            t_count += value != 0
            total += value
        t_nz += total != 0
        t[idx] = _checked(total, 'D merged')
    # These are counts of nonzero coefficients, including a separate count for
    # repeated coordinates ignored by equation (1) of the published data guide.
    support = dict(pair_slots=comb(n, 2), triple_slots=comb(n, 3),
                   pairs=p_nz, triples=t_nz,
                   ordered_pairs=p_count, ordered_triples=t_count,
                   repeated_pairs=sum(v != 0 for v in pairs) - p_count,
                   repeated_triples=sum(v != 0 for v in triples) - t_count)
    return p, t, support


def _score(record, n, c, w, b, pairs, triples, p, t):
    bits = record['bits']
    if not isinstance(bits, str) or len(bits) != n or set(bits) - {'0', '1'}:
        raise ValueError('invalid solution bits')
    if any(type(record[field]) is not int or record[field] < 0
           for field in ('weight', 'capacity', 'value')):
        raise ValueError('invalid reported integer')
    selected = [i for i, bit in enumerate(bits) if bit == '1']
    weight = sum(w[i] for i in selected)
    linear = sum(c[i] for i in selected)
    # Direct ordered sums and independent sums over the compact support.
    # All sums use Python integers even when an objective exceeds int64.
    ordered_pair = sum(pairs[n*i+j] for i in selected for j in selected if i != j)
    ordered_triple = sum(triples[i*n*n+j*n+k]
                         for i in selected for j in selected if i != j
                         for k in selected if k != i and k != j)
    pair = sum(int(p[idx]) for idx in combinations(selected, 2))
    triple = sum(int(t[idx]) for idx in combinations(selected, 3))
    total = linear + ordered_pair + ordered_triple
    checks = dict(weight=weight == record['weight'], capacity=b == record['capacity'],
                  feasible=weight <= b, value=total == record['value'],
                  pair_order=pair == ordered_pair, triple_order=triple == ordered_triple)
    failures = [field for field, passed in checks.items() if not passed]
    return dict(ok=not failures, mismatches=failures, count=len(selected),
                weight=weight, capacity=b, linear=linear, total=total, pair=pair,
                triple=triple, ordered_pair=ordered_pair, ordered_triple=ordered_triple,
                reported_capacity=record['capacity'], reported_weight=record['weight'],
                reported_value=record['value'], bits_sha256=sha256(bits.encode()).hexdigest(),
                source_sha256=record.get('source_sha256'))


def verify(key, paths, reports, output):
    """The caller binds paths and keyed report rows to one immutable case.

    Malformed inputs raise ValueError. Numerical disagreements are all reported.
    Successful archives contain C, upper-simplex P and D, W and scalar B.
    """
    d, n, i = key
    if not all(type(x) is int and x > 0 for x in key):
        raise ValueError('invalid key')
    if set(paths) != set(_POWERS) or set(reports) != set(_FAMILIES):
        raise ValueError('expected CPDWB and all four heuristic reports')
    arrays, digests = {}, {}
    for name in _POWERS:
        data = Path(paths[name]).read_bytes()
        digests[name] = sha256(data).hexdigest()
        arrays[name] = _parse(data, name, n)
    c, pairs, triples, w, (b,) = (arrays[name] for name in _POWERS)
    p, t, support = _combine(n, pairs, triples)
    scores = {family: _score(reports[family], n, c, w, b, pairs, triples, p, t)
              for family in _FAMILIES}
    weights = sorted(w)
    in_range = 10 <= weights[0] and weights[-1] <= 50
    valid = b > 0 and in_range and all(row['ok'] for row in scores.values())
    result = dict(d=d, n=n, i=i, ok=valid, capacity=b, weight_range_ok=in_range,
                  weight_min=weights[0], weight_max=weights[-1], weight_total=sum(w),
                  lightest15_weight=sum(weights[:15]) if n >= 15 else None,
                  max_cardinality=sum(v <= b for v in accumulate(weights)),
                  support=support, reports=scores, sha256=digests, output_sha256=None)
    if valid:
        buf = BytesIO()
        np.savez_compressed(buf, C=np.asarray(c, dtype='<i8'), P=p, D=t,
                            W=np.asarray(w, dtype='<i8'), B=np.asarray(b, dtype='<i8'))
        blob = buf.getvalue()
        with Path(output).open('xb') as stream:
            stream.write(blob)
        result['output_sha256'] = sha256(blob).hexdigest()
    return result
