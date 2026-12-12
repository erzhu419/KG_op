"""Small exact wiring checks for the tree proof, with symbolic moments.
The group action on directed edges and the proof for all j are in Section 12.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
if not __debug__:
    raise RuntimeError('Checks require assertions')

for j in (1,2,3):
    r=1<<j
    edges=[(q & (q-1),q) for q in range(1,r)]
    deg=Counter(v for e in edges for v in e)
    # Z coefficients, tagged singleton and unordered-pair moments.
    tree={v:1-deg[v] for v in range(r)}
    tree.update({e:1 for e in edges})
    coeff=Counter({v:0 for v in range(r)})
    coeff[0]=1
    for p,q in edges:
        coeff[p]-=1
        coeff[p,q]+=1
    assert coeff==Counter(tree)
    directed=Counter()
    count=0
    for perm in permutations(range(j)):
        label=[sum(((q>>i)&1)<<perm[i] for i in range(j)) for q in range(r)]
        for h in range(r):
            directed.update((label[p]^h,label[q]^h) for p,q in edges)
            count+=1
    assert len(directed)==r*j
    assert {F(v,count) for v in directed.values()}=={F(r-1,r*j)}
    for k in (r+r//2,2*r+r//2):
        assert F(k,r)-k//r==F(1,2)
# Free anchor mass y and missing point mass d, checked on a linear basis.
for y,d in [(F(1),F(0)),(F(0),F(1))]:
    outside=(y/2+d/4)*F(8,3)
    assert outside+2*d==4*y/3+8*d/3
for k in (6,10,14):
    assert F(4,3)/(2*(k-2)-F(8,3))==F(2,3*k-10)
print('Tree coefficients, directed edge weights and refinement passed.')
