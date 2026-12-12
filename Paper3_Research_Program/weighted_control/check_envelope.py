"""Small exact regressions for a specified ordered upper envelope, no solver."""
from fractions import Fraction as F
from itertools import combinations as pairs_of_size
from functools import cmp_to_key

if not __debug__:
    raise RuntimeError("Assertions required")


def term(data,*ids):
    return data.get(tuple(sorted(ids)),0)


def value(w,b,p):
    if b<0:
        return F(0)
    out=F(0)
    for i in sorted(p,key=lambda j:F(p[j],w[j]),reverse=True):
        assert w[i]>0 and p[i]>=0
        take=min(b,w[i])
        out+=F(take,w[i])*p[i]
        b-=take
    return out


def bounds(w,b,C,D,order):
    assert sorted(order)==list(range(len(w))) and all(0<v<=b for v in w)
    U,V={},{}
    for m,i in enumerate(order):
        for l in range(m+1,len(w)):
            j=order[l]
            U[i,j]=value(w,b-w[i]-w[j],{k:term(D,i,j,k) for k in order[l+1:]})
        V[i]=value(w,b-w[i],{j:term(C,i,j)+U[i,j] for j in order[m+1:]})
    return U,V


def order_for(w,C,D,start):
    universe=set(range(len(w)))
    assert start in universe
    G={j:sum(term(C,j,p) for p in universe-{j}) for j in universe}
    I=[]
    J=set(universe)
    r=start
    while J:
        J.remove(r)
        for j in J:
            G[j]+=sum(term(D,r,j,p) for p in J-{j})-term(C,j,r)-sum(term(D,r,j,q) for q in I)
        I.append(r)
        for j in J:
            assert G[j]==sum(term(C,j,p)+sum(term(D,j,p,q) for q in I) for p in J-{j})
        if J:
            def compare(j,k):
                diff=G[j]*w[k]-G[k]*w[j]
                return diff if diff else j-k
            r=min(J,key=cmp_to_key(compare))
    return I


def project(w,b,C,D,o,x,z,y):
    U,V=bounds(w,b,C,D,o)
    assert sum(w[i]*x[i] for i in o)<=b
    Z={}
    for idx,i in enumerate(o):
        assert 0<=x[i]<=1
        assert sum(w[j]*term(z,i,j) for j in o if j!=i)<=(b-w[i])*x[i]
        for j in o:
            if i==j:
                continue
            pair=term(z,i,j)
            assert 0<=pair<=x[i]
            assert all(0<=term(y,i,j,k)<=pair for k in o if k not in (i,j))
            assert sum(w[k]*term(y,i,j,k) for k in o if k not in (i,j))<=(b-w[i]-w[j])*pair
        Z[i]=0
        rhs=0
        for l in range(idx+1,len(o)):
            j=o[l]
            tail=o[l+1:]
            Y=sum(term(D,i,j,k)*term(y,i,j,k) for k in tail)
            assert Y<=U[i,j]*term(z,i,j)<=U[i,j]*x[j]
            assert Y<=sum(term(D,i,j,k)*term(z,j,k) for k in tail)
            assert Y<=sum(term(D,i,j,k)*x[k] for k in tail)
            Z[i]+=term(C,i,j)*term(z,i,j)+Y
            rhs+=term(C,i,j)*x[j]+Y
        assert Z[i]<=V[i]*x[i] and Z[i]<=rhs
    assert sum(Z.values())==sum(term(z,*s)*v for s,v in C.items())+sum(term(y,*s)*v for s,v in D.items())
    return sum(Z.values())


def symmetric(n,q,v):
    return {s:v for s in pairs_of_size(range(n),q)}


def main():
    w=[25]*10
    C,D=symmetric(10,2,10),symmetric(10,3,1)
    x,z=F(3,10),F(3,20)
    assert (0,z,x-2*z,1-3*x+3*z)==(0,z,0,F(11,20))
    assert 9*25*z>50*x and 45*10*z==F(135,2)>66
    o=list(range(10))
    U,V=bounds(w,75,C,D,o)
    assert max(U.values())==1 and max(V.values())==22
    Z=[6]*8+[3,0]
    assert all(Z[i]<=min(V[i]*x,10*(9-i)*x) for i in o)
    assert sum(Z)==51 and 10*3+1==31<51
    assert order_for(w,C,D,9)==[9]+o[:9]
    print("P only witness 135/2. Ordered upper envelope in [51,66]. Full S+P optimum 31.")
    w=[2]*4
    D={(0,1,2):1,(0,1,3):1}
    x=F(3,4)
    for i in range(4):
        o=order_for(w,{},D,i)
        assert project(w,7,{},D,o,[x]*4,symmetric(4,2,x**2),symmetric(4,3,x**3))==F(27,32)>x
    assert bounds(w,7,{},D,list(range(4)))[0][0,1]==F(3,2)
    w=[2,5,4,3,1]
    D={(0,2,4):11,(0,1,3):4,(1,2,3):6,(0,3,4):1}
    C={(0,1):2,(0,2):1,(1,3):4,(2,4):5}
    # Exact mixtures of real packings. Item 1 is always absent.
    sets=[{0,2,4},{0,3,4},{2,3}]
    def prob(ids):
        return F(sum(set(ids)<=s for s in sets),len(sets))
    lower=lambda d:{s:prob(s) for s in pairs_of_size(range(5),d)}
    for i in range(5):
        o=order_for(w,C,D,i)
        assert project(w,7,C,D,o,[prob([j]) for j in range(5)],lower(2),lower(3))==6
    print("Order update, pair filtering, zeros and projection checked. Integer gate exception 27/32 > 3/4.")


if __name__=='__main__':
    main()
