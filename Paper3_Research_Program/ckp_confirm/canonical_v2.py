"""Canonical CKP inputs with versioned support counts for fresh instances."""
from io import BytesIO
from math import comb

import numpy as np

if __package__ and '.' in __package__:
    from ..ckp_stage2 import verifier as v1
    from ..diagnostic import worker
    from ..diagnostic.identity import check, digest
else:
    from ckp_stage2 import verifier as v1
    from diagnostic import worker
    from diagnostic.identity import check, digest


MODES = ('tier1_exact', 'tier2_rounded')


def support_count(n: int, degree: int, density: int) -> int:
    """Round the requested fraction of the upper simplex to nearest, ties to even."""
    if type(n) is not int or type(degree) is not int or type(density) is not int:
        raise ValueError('integer support parameters required')
    if n < 2 or degree not in (2, 3) or density not in (25, 50, 75, 100):
        raise ValueError('unsupported canonical parameters')
    q, r = divmod(comb(n, degree) * density, 100)
    return q + int(r > 50 or (r == 50 and q % 2 == 1))


def inputs_v2(blob, expected_sha, key, *, mode='tier1_exact'):
    """Authenticate one snapshot and return the original C, P, D, W, B arrays."""
    check(mode in MODES, 'invalid input mode')
    d, n, idx = map(int, key.split('_'))
    if mode == 'tier1_exact' or n == 80:
        data = worker.inputs(blob, expected_sha, key)
    else:
        check(digest(blob) == expected_sha, 'canonical hash')
        with np.load(BytesIO(blob), allow_pickle=False) as arrays:
            check(sorted(arrays.files) == ['B', 'C', 'D', 'P', 'W'], 'array roster')
            data = tuple(arrays[name] for name in 'CPDWB')
        _, p, t, w, b = data
        check(all(a.dtype.str == '<i8' for a in data), 'integer array')
        check(w.shape == (n,) and n >= 2, 'case_key size mismatch')
        check(10 <= w.min() <= w.max() <= 50 and b.item() >= w.max(), 'weight range')
        for a, degree in ((p, 2), (t, 3)):
            check(np.count_nonzero(a) == support_count(n, degree, d), 'support')

    # The frozen checker enforces all five shapes, nonnegativity, i < j and
    # i < j < k. Discard its converted weights and capacity to keep the NPZ types.
    v1._inputs(*data)
    return data
