"""Exact scalar checks at the boundaries of the matrix criterion."""
from fractions import Fraction as F
from math import prod
from check_rank import qbin, check


def verify(k,d,t,expected):
    n=1<<d
    m=k.bit_length()-1
    check(2**m<k<2**(m+1)<=n and m>=2 and t>=2)
    f=[F(1)]
    for j in range(d):
        f.append(f[-1]*F(k-2**j,n-2**j))
        check((1<<j)*f[j]+(n-(1<<j))*f[j+1]==k*f[j])
    if d<2*t:
        check((n-k)*f[d]!=0)
        obstruction='full rank'
    elif t>m+1:
        check(f[m+2]<0)
        obstruction='diagonal'
    else:
        obstruction='none'
        for j in range(1,t+1):
            c=prod((k-2**i)*(n-(k<<i)) for i in range(j))
            c=F(c,prod(n-2**i for i in range(2*j)))
            coeffs=[]
            for ell in range(j+1):
                coeffs.append(f[2*j-ell]-sum(qbin(ell,h)*v for h,v in enumerate(coeffs)))
            check(c==coeffs[j])
            check(qbin(d,j)>qbin(d,j-1))
            if c<0:
                check(j==d-m+1)
                obstruction='kernel'
                break
            check(c>0)
    check(obstruction==expected,k,d,t,obstruction)
    check((obstruction=='none')==(t<=m+1 and d>=max(2*t,m+t)))
    print(k,d,t,obstruction)


if __name__=='__main__':
    from itertools import combinations
    from math import comb
    for n,k in [(8,5),(8,6),(8,7),(16,6),(16,12)]:
        q=n-k
        rho=F(q,n-1)
        good=comb(n,3)-n*(n-1)*(1-rho)*((1+2*rho)*n-2-2*rho)/6
        check(good==F(n*q*(2*q-n),6))
        for selected in [set(range(k)),{0,*range(n-k+1,n)}]:
            tri=sum(all(i^j not in selected for i,j in combinations(t,2))
                    for t in combinations(range(n),3))
            lines=sum((a^b)==c for a,b,c in combinations(sorted(selected-{0}),3))
            check(tri-good==n*(F(comb(k-1,2),3)-lines))
    # Normalization against the known Grassmann incidence coefficient.
    for d,k,j in [(4,2,2),(6,3,2),(7,5,2),(8,5,3),(8,4,4)]:
        n=1<<d
        size=1<<k
        p=F(prod((size-2**i)*(n-(size<<i)) for i in range(j)),
            prod(n-2**i for i in range(2*j)))
        check(p==F((1<<(j*(k-j)))*qbin(d-2*j,k-j),qbin(d,k)))
    for row in [(5,3,2,'full rank'),(6,4,2,'none'),(7,6,3,'none'),
                (12,7,4,'full rank'),(12,8,4,'none'),(12,10,5,'diagonal'),
                (20,5,2,'kernel'),(20,6,2,'none'),(37,7,3,'kernel'),
                (37,8,3,'none'),(63,12,6,'none')]:
        verify(*row)
