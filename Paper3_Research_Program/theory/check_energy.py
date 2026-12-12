"""Low-degree identity fixtures for the proof. No fitting or optimization."""
from itertools import product
from fractions import Fraction as Q
from pathlib import Path
import json,hashlib

for x,y,z in product((0,1), repeat=3):
    p=x*y-Q(x*z+y*z,4)
    missing=x*y*(1-z)
    side=x*z*(1-y)+y*z*(1-x)
    e=x*y*z
    sq=missing+Q(side,16)+Q(e,4)
    assert p*p==sq
    assert sq*(1-x-y+z)**2==missing+Q(side,16)
for k in (6,10,14,18):
    C=(k-1)*(k-2)//2
    if k>8:
        assert Q(2*C,k-3)<Q(112*C,51*k-125)<Q(16*C,7*k-17)
# Check the exact correlation expansion on fixed Boolean fixtures in F_2^4.
for subset in ([0,1,2,3,4,5],[0,1,2,4,8,15],[0,2,3,4,5,7,9,10,13,14]):
    x=[int(i in subset) for i in range(16)]
    k=sum(x)
    r=[sum(x[a]*x[a^v] for a in range(16)) for v in range(16)]
    A=sum(i*(k-j)**2 for i,j in zip(x,r))
    B=sum((1-i)*j*j for i,j in zip(x,r))
    delta=sum(i*(k-j) for i,j in zip(x,r))
    X=Y=Z=0
    for u in range(1,16):
        for v in range(1,16):
            if u==v:continue
            w=u^v
            P=k-r[u]-r[v]+r[w]
            assert 4*P==sum((x[a]-x[a^u]-x[a^v]+x[a^w])**2 for a in range(16))
            X+=x[u]*x[v]*(1-x[w])*P
            Y+=(x[u]*x[w]*(1-x[v])+x[v]*x[w]*(1-x[u]))*P
            Z+=x[u]*x[v]*x[w]*P
    assert (X,Y,Z)==(2*A+B-k*delta,2*(k*delta-B),(k-2)*delta-A)
    assert A+B <= (4*k-8)*delta-4*(k-1)*(k-2)
    assert 14*A+7*B >= (5*k+13)*delta
    assert 2*A+B >= (k+1)*delta
print('OK defect identities, shifts, zero coset and sample signs')
