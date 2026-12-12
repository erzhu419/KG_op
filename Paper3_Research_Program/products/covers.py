"""Two deterministic ordinary covers for one positive anchor of size 0, 1 or 2.

For anchor product a, let p_i be the product of a and free bit i. With remaining
capacity r >= 0 and maximum count k, valid rows are sum p_i <= k*a and
sum_{i in C} p_i <= (len(C)-1)*a. A cover weighs more than r, so every integer
selection containing the anchor must omit at least one of its items. With
r < 0 the anchor itself is infeasible. Enforce a=0 instead of using count -1.

The second cover is returned exactly when some ordinary cover is not implied
by the single-anchor continuous system 0<=z<=1, w*z<=r, sum z<=k and C1,
where z_i=p_i/a at positive a. This is local implication, not separation at
a given LP point or nonredundancy after other anchors and cuts are added.
"""
from numbers import Integral


def _integer(x):
    # Admit scalar integer arrays, e.g., B from a canonical archive.
    if getattr(x, 'ndim', None) == 0:
        x = x.item()
    if isinstance(x, bool) or not isinstance(x, Integral):
        raise ValueError('expected an integer')
    return int(x)


class PreparedCovers:
    """Sort once by decreasing weight, breaking ties by smaller original index."""

    def __init__(self, W, B):
        self.w = tuple(_integer(w) for w in W)
        self.b = _integer(B)
        if self.b < 0 or any(w <= 0 for w in self.w):
            raise ValueError('expected positive weights and nonnegative capacity')
        self.order = tuple(sorted(range(len(self.w)), key=lambda i: (-self.w[i], i)))

    def rows(self, anchors):
        """Return (residual, count, covers) with sorted zero-based item tuples.

        Accept distinct indices in either order. Count is -1 for an impossible
        anchor and 0 when the empty completion is feasible but no item fits.
        C1 is the heaviest minimum-size cover, even when implied by count.
        No cover is returned if all free items fit. Each query costs O(n)
        before sorting the at most two returned tuples by item index.
        """
        fixed = tuple(_integer(i) for i in anchors)
        w = self.w
        if (len(fixed) > 2 or len(set(fixed)) != len(fixed)
                or any(i < 0 or i >= len(w) for i in fixed)):
            raise ValueError('expected up to two distinct in-range indices')
        r = self.b - sum(w[i] for i in fixed)
        if r < 0:
            return r, -1, ()
        free = [i for i in self.order if i not in fixed]

        # The lightest k items minimize weight at fixed count k.
        used = k = 0
        for i in reversed(free):
            if used + w[i] > r:
                break
            used += w[i]
            k += 1
        if k == len(free):
            return r, k, ()

        # A shortest overweight prefix in heavy-first order is also inclusion
        # minimal, since removing its last item saves the least weight.
        total = 0
        for j, i in enumerate(free):
            total += w[i]
            if total > r:
                break
        first = tuple(sorted(free[:j+1]))

        # A cover containing C1 is implied by C1 and the box. Any other cover
        # can omit C1's last item without losing weight: swap that item, if
        # present, with an omitted member of C1. Thus deleting this last item
        # preserves the least possible size of a cover not containing C1.
        del free[j]
        total = 0
        for j, i in enumerate(free):
            if j >= k:
                break
            total += w[i]
            if total > r:
                second = free[:j+1]
                # With h the heaviest member and t=w(second)-w[h], we have
                # t<=r. Equality forces all members to have equal weight.
                # That row follows from capacity alone. Replace the last
                # member by a lighter one: one exists since k>=len(second),
                # and the omitted C1 member is at least as heavy as the last.
                if total - w[second[0]] == r:
                    second[-1] = next(v for v in free[j+1:] if w[v] < w[i])
                # Now t<r. Set every member except h to 1, h to (r-t)/w[h],
                # others to 0. This obeys capacity, count and C1 but violates
                # the second cover. If the loop fails, count alone handles
                # every cover not containing C1.
                return r, k, (first, tuple(sorted(second)))
        return r, k, (first,)
