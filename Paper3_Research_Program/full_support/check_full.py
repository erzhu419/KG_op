"""Read only eight already validated report summaries, check rational identities."""
from pathlib import Path
from math import comb
from fractions import Fraction as F
import csv, sys

if not __debug__:
    raise RuntimeError("Assertions required")

def integer(linespace, k):
    K=k+1
    h=1<<(K.bit_length()-1)
    assert k<=linespace
    return F(h*h+3*(K-h)**2-3*K+2,6)

def verify(m,k):
    P=(m+1)//2
    target=integer(m,k)
    assert target.denominator==1
    if k==P-2:
        assert k%2==0 and k*((k-1)//2)==3*target
    elif k==P-1:
        assert comb(k,2)==3*target
    else:
        assert k>=P and integer(m,P-1)==F(comb(P-1,2),3)
        H=lambda s:F(m*(m-1),6)-(P-1)*s+F(s*(s-1),2)
        assert H(k)==target
        assert H(k)-integer(m,P-1)==comb(k-P+1,2)
        # Three distinct values suffice to determine each quadratic identity.
        for s in (0,P-1,P,k):
            assert 2*(H(k)-H(s))==(s-P)*(k-s)+(k-P+1)*(k-s)

def guarantee(n,m,b,t):
    a=max(0,t+m-n)
    return min(m,max(b//50,a+(t-a)//5))

if __name__=="__main__":
    keys=[(d,i) for d in (25,50,75,100) for i in (1,2)]
    gold={63:[30,61,59,48,43,52,47,36],31:[17,31,31,25,26,31,30,24]}
    rows=list(csv.DictReader(Path(sys.argv[1]).read_text().splitlines()))
    assert [(int(r['density']),int(r['id'])) for r in rows]==keys
    assert [int(r['capacity']) for r in rows]==[887,2332,2074,1275,1343,1830,1532,1230]
    assert [int(r['largest_reported_count']) for r in rows]==[44,75,73,62,57,66,61,50]
    for m in (3,7,15,31,63):
        g=[guarantee(80,m,int(r['capacity']),int(r['largest_reported_count'])) for r in rows]
        assert g==gold.get(m,[m]*8)
        P=(m+1)//2
        assert min(g)>=P-2
        for k in range(min(g),m+1):
            verify(m,k)
        print('m',m,'guarantees',g,'distinct caps checked',m+1-min(g))
    assert integer(63,30)==140 and integer(63,31)==155
    print('All complete sizes passed. Lower guarantees are conditional on the report and weight assumptions.')


def extra_checks():
    count=0
    for m in (3,7,15,31,63):
        P=(m+1)//2
        first=None
        for k in range(P,m+1):
            q=m-k
            v=F(3*q-1,4)
            r=m*(P-1)-F(3*k*q,2)-v*v
            if r>=0 and first is None:
                first=k
            for t in (0,1,q,P,k):
                lhs=(m-t)*(P-1-t)-F(3*k,2)*(q-t)
                assert lhs==(t-v)**2+r
                assert 2*(m-t)*(P-1-t)-3*(k-t)*(q-t)==q*(q-1)-t*(t-1)+2*k*(k-P)
                if t<=k<m:
                    assert F((k-t)*(q-t),m-t)==-t+F(k*q,m-t)
                    assert max(P-1-t,0)>=F(3*(k-t)*(q-t),2*(m-t))
        assert first=={3:3,7:5,15:9,31:17,63:34}[m]
        count+=sum(guarantee(80,m,int(z['capacity']),int(z['largest_reported_count']))>=first for z in rows)
    assert count==39
    print('Unsplit sufficient coverage',count,'of 40 before the reciprocal condition')
    P=32
    c=P-1
    m=2*c+1
    D=8*c+1
    for sign,patterns,expected in (
        (1,[((c-1)//2,1,4*c),(0,0,1)],[4*c+1,2*c,2*(c-1),c-1]),
        (0,[(1,c-1,2*c),(0,c,2*c)],[4*c,2*c+1,2,c+1])):
        ans=[0]*4
        for d,s,w in patterns:
            assert d+s<=c and sign+2*d+s<=P
            orbit=[1,F(2*d+s,2*c),F(d,c),F(comb(2*d+s,2)-d,4*comb(c,2))]
            ans=[a+w*b for a,b in zip(ans,orbit)]
        assert ans==expected
    mass=D+2*m+2
    point=4*c+1+2*c
    pair=2*c+2*m*F(c*(c-1),m*(m-1))
    line=2*(c-1)+2*m*F(c*(c-1),m*(m-1))
    obj=F(comb(m,2),3)*line/mass
    assert obj==integer(m,P)*(1+F(1,mass))
    a=P*mass-m*point
    b=m*((P-1)*point-(m-1)*pair)
    assert (a,b)==(3*c+2*m+2*P,3*m*c)
    # In the T^2 identity, anchor i supplies E[x_i T(P-T)].
    cc=m*c+2*m*c*c
    assert cc==m*m*c and a*cc-b*b==4*m*m*c
    for h in range(3):
        a=64//2**h-1
        u=(a+1)//2
        assert F(a,a+1)*F(u,a)==F(1,2)
        assert F(a,a+1)*F(u*(u-1),a*(a-1))==F(1,4)
        assert (u+1)*2**h-1<=35
    assert F(comb(63,2),12)==F(651,4)>integer(63,35)==161
    v=F(83,4)
    assert F(63,2*(63-31))==F(63,64)<1
    assert sum(F(w,64)*(35-t)*(t-v)**2 for w,t in [(63,31),(1,63)])==F(-11753,32)<0
    print('Strict examples:',obj,'>',integer(m,P),'and 651/4 > 161')

if __name__=='__main__':
    extra_checks()
