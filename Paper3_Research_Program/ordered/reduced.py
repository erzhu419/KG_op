"""Assemble the reduced Forrester-Waddell LCKP' relaxation in permutation order.

Input contract: n >= 2, C, P, D, W and B integral and nonnegative, W positive.
Use the same permutation for C, W and the Ordered object from order_bounds.
Every input magnitude and each rounded P+U and C+V must be strictly below
2**52. This coefficient limit does not bound the solver's arithmetic error.
The caller supplies the variable bounds and integrality flags, verifies the
ordering and bound provenance, and charges all preparation and candidate LPs.
"""
from fractions import Fraction
from functools import lru_cache
from math import inf, nextafter
from operator import index
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix


_LIMIT = 1 << 52


def _integer(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('boolean coefficient')
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError('expected integral coefficient') from exc


def _integers(data, shape, label):
    a = data if type(data) is np.ndarray else np.asarray(data, dtype=object)
    if a.shape != shape or a.dtype.kind not in 'iuO':
        raise ValueError(f'{label} shape or integer type')
    if a.dtype.kind == 'O':
        a = np.array([_integer(x) for x in a.flat], dtype=object).reshape(shape)
    if int(a.min()) < 0 or int(a.max()) >= _LIMIT:
        raise ValueError(f'{label} outside [0,2**52)')
    return a


def _bound(value):
    if not isinstance(value, Fraction):
        value = _integer(value)
    if not 0 <= value < _LIMIT:
        raise ValueError('out of range exact bound')
    result = float(value)
    if Fraction.from_float(result) < value:
        result = nextafter(result, inf)
    return result


def _bounds(data, shape, label):
    a = np.asarray(data)
    if a.shape != shape:
        raise ValueError(f'{label} shape')
    if a.dtype.kind == 'O':
        a = np.fromiter((_bound(x) for x in a.flat), dtype=np.float64, count=a.size).reshape(shape)
    elif a.dtype.kind in 'iu':
        a = a.astype(np.float64)
    if a.dtype != np.float64 or not np.all((a >= 0) & (a < _LIMIT)):
        raise ValueError(f'{label} must contain exact or upward binary64 bounds below 2**52')
    return a


def _aligned(a, q):
    """Round a+q upward. Return its exactly corresponding gate and sum.

    The larger operand hi satisfies hi <= z <= 2 hi for the rounded sum z.
    Thus z-hi is exact (Sterbenz) and detects downward rounding. For z < 2**52
    the integer a is a multiple of the spacing at z, so z-a is also exactly
    representable. Using z-a avoids inflating a binary profit by mismatched
    gate and sum coefficients. Inputs are nonnegative binary64 arrays.
    """
    hi, lo = np.maximum(a, q), np.minimum(a, q)
    z = hi+lo
    np.nextafter(z, np.inf, out=z, where=(z-hi < lo))
    if np.any(z >= _LIMIT):
        raise ValueError('combined coefficient reaches 2**52')
    return z-a, z


class _Layout(NamedTuple):
    indptr: np.ndarray
    indices: np.ndarray
    template: np.ndarray
    pair: tuple
    triple: tuple
    inner: np.ndarray
    tail: np.ndarray
    outer: np.ndarray
    cross: np.ndarray


@lru_cache(maxsize=2)
def _layout(n):
    """Cache only dimension-dependent slots, never values from a case."""
    i, j = np.triu_indices(n-1, 1)  # v_ij exists only for j < n-1
    m = len(i)
    a, b = np.triu_indices(n, 1)    # includes P[i, n-1] in the outer row
    r, k = np.nonzero(j[:, None] < np.arange(n))
    h = np.arange(n-1)
    lengths = np.r_[n, n-j+1, 2*(n-h)-1]
    ptr = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    if ptr[-1] > np.iinfo(np.int32).max:
        raise ValueError('CSR index limit exceeded')
    cols = np.empty(ptr[-1], np.int32)
    values = np.zeros(ptr[-1], np.float64)
    inner, outer = ptr[1:m+1], ptr[m+1:-1]
    cols[:n] = np.arange(n)
    # v rows: U*x_j - sum D*x_k - v <= 0
    cols[inner] = j
    tail = inner[r]+k-j[r]
    cols[tail] = k
    own_v = inner+n-j
    cols[own_v] = n+np.arange(m)
    values[own_v] = -1
    # s rows: V*x_i - sum (P+U)*x_j + sum v - s <= 0
    cols[outer] = h
    cross = outer[a]+b-a
    cols[cross] = b
    use_v = outer[i]+(n-i)+(j-i-1)
    cols[use_v] = n+np.arange(m)
    values[use_v] = 1
    own_s = ptr[m+2:]-1
    cols[own_s] = n+m+h
    values[own_s] = -1
    return _Layout(ptr.astype(np.int32), cols, values, (a, b), (i[r], j[r], k),
                   inner, tail, outer, cross)


def assemble(C, W, B, ordered):
    """Return (A, rhs, c) for max c@z subject to A@z <= rhs, as binary64.

    Columns: x in [0,1]^n, nonnegative v[i,j] (lexicographic i<j<n-1),
    then nonnegative s[i] (i<n-1). Only x becomes binary for the MIP.
    Rows: capacity, one per v, then one per s. Variable bounds are external.
    All structural rows/columns remain. Explicit numerical zeros are omitted.
    """
    n = len(C)
    if n < 2:
        raise ValueError('need at least two items')
    c0 = _integers(C, (n,), 'C').astype(np.float64)
    w = _integers(W, (n,), 'W')
    if int(w.min()) == 0:
        raise ValueError('positive W required')
    budget = int(_integers(B, (), 'B').item())
    p = _integers(ordered.P, (n, n), 'P')
    d = _integers(ordered.D, (n, n, n), 'D')
    u = _bounds(ordered.U, (n, n), 'U')
    v = _bounds(ordered.V, (n,), 'V')
    layout = _layout(n)
    a, b = layout.pair
    raw_p = p[a, b]
    raw_d = d[layout.triple]
    if (np.count_nonzero(raw_p) != np.count_nonzero(p)
            or np.count_nonzero(raw_d) != np.count_nonzero(d)
            or np.tril(u).any() or u[:, -1].any() or v[-1] != 0):
        raise ValueError('expected strictly increasing P,D and zero-padded U,V')
    inner, combined = _aligned(raw_p.astype(np.float64), u[a, b])
    outer, profit = _aligned(c0, v)
    data = layout.template.copy()
    data[:n] = w
    data[layout.inner] = inner[b < n-1]
    data[layout.tail] = -raw_d.astype(np.float64)
    data[layout.outer] = outer[:-1]
    data[layout.cross] = -combined
    m = len(layout.inner)
    rows, cols = n+m, n+m+n-1
    # eliminate_zeros mutates both indices and row pointers, so use fresh copies.
    A = csr_matrix((data, layout.indices.copy(), layout.indptr.copy()), shape=(rows, cols))
    A.eliminate_zeros()
    rhs = np.zeros(rows, np.float64)
    rhs[0] = budget
    c = np.zeros(cols, np.float64)
    c[:n] = profit
    c[n+m:] = -1
    return A, rhs, c
