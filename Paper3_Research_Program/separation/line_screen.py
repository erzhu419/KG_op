"""Small exact reference implementation. No optimizer and no external inputs."""
from fractions import Fraction
from itertools import combinations
from collections import defaultdict


def integer_bound(k):
    """k nonzero points, including fewer than k by padding."""
    if type(k) is not int or k < 0:
        raise ValueError("expected nonnegative integer capacity")
    K = k + 1
    P = 1 << (K.bit_length()-1)
    return (P*P + 3*(K-P)**2 - 3*K + 2)//6


def checked(n, e):
    e = tuple(sorted(e))
    if len(e)!=3 or len(set(e))!=3 or any(type(i) is not int or not 0<=i<n for i in e):
        raise ValueError(e)
    return e


def labels(n, triples):
    """Return nonzero, pairwise distinct labels or None. Dimension unrestricted."""
    if type(n) is not int or n<=0:
        raise ValueError(n)
    rows = {}

    def reduce_row(v):
        for p in sorted(rows,reverse=True):
            if (v>>p)&1:
                v ^= rows[p]
        return v

    for e in triples:
        row = reduce_row(sum(1<<i for i in checked(n,e)))
        if row:
            rows[row.bit_length()-1] = row
    result = tuple(reduce_row(1<<i) for i in range(n))
    if not all(result) or len(set(result)) != n:
        return None
    return result


def screen(n,k,entries):
    """Test one fixed ground set. Unlisted triples are zero, never 'unknown'.

    All positive coordinates must be supplied, once, as exact fractions or ints.
    A witness is an explicit family. Only a certified upper bound gives NO.
    """
    if type(n) is not int or n<=0 or type(k) is not int or not 0<=k<=n:
        raise ValueError((n,k))
    y = {}
    for triple, val in entries.items():
        e = checked(n,triple)
        if e in y or type(val) not in (int,Fraction) or not 0<=val<=1:
            raise ValueError((e,val))
        y[e]=Fraction(val)
    rhs = integer_bound(k)
    by_pair = defaultdict(Fraction)
    for e,w in y.items():
        for pair in combinations(e,2):
            by_pair[pair]=max(by_pair[pair],w)
    upper = sum(by_pair.values(),Fraction())/3
    if upper<=rhs:
        return dict(status="NO",upper=upper,rhs=rhs)
    chosen = []
    for e in sorted(y,key=lambda key:(-y[key],key)):
        if not y[e]:
            break
        if labels(n,chosen+[e]) is not None:
            chosen.append(e)
    lab = labels(n,chosen)
    lhs = sum((y[e] for e in chosen),Fraction())
    if lab is None or any(lab[i]^lab[j]^lab[l] for i,j,l in chosen):
        raise AssertionError("invalid embedding")
    if lhs>upper:
        raise AssertionError("violated pair packing certificate")
    return dict(status="YES" if lhs>rhs else "UNKNOWN",upper=upper,rhs=rhs,
                lhs=lhs,labels=lab,triples=tuple(chosen))

