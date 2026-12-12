"""Small exact algebra and probability fixtures for three_groups.md."""
from fractions import Fraction as F
from itertools import permutations,product
from math import comb

if not __debug__:
    raise RuntimeError('Assertions required')


def stats(row):
    a,b,c=row
    return a+b+c,a*b+b*c+c*a,a*b*c


def fixtures(a,s,n):
    k=3*a+s
    d=2*n-5*a-s
    assert a>=2 and d>0 and n<=k
    r=F(2*a,k+3*d)
    delta=d*r/3
    q=delta+a*r
    I=a*a*(a+s)
    M=3*a*a+2*a*s
    def counts(law):
        ans=[]
        for ds,p in law:
            for v in permutations(ds):
                state=tuple(a+i for i in v)
                assert min(state)>=0 and max(state)<=n and sum(state)==k
                ans.append((state,p/6))
        return ans
    signed=counts([((s,0,0),1+(s*q-r)/2),((s,s,-s),-s*q),((2*s,-s,0),(r+s*q)/2)])
    real=counts([((s,0,0),1-r),((s,s,-s),r)])
    assert sum(p*stats(z)[2] for z,p in signed)==I+delta
    assert sum(p*stats(z)[1] for z,p in signed)==M-r
    u=(k-n)*r/(2*k)
    v=n*r/k-3*(3-s)*u/2
    p=(n-a-s-2*s*r)/(3*n-k)
    pos=[((a+h,(k-a-h)//2,(k-a-h)//2),mass)
         for h,mass in ((3,u),(-s,v),(s,1-u-v))]
    neg=[((a,a,a+s),1-p),((a+s,a,a),p-r/4),((a+s,a-2,a+2),r/4)]
    def orient(law):
        return [(r0,m/2) for (A,B,C),m in law for r0 in ((A,B,C),(A,C,B))]
    def moment(z,fixed,pattern):
        # Product on distinct free positions conditioned on the pinned A bit.
        out=F(1)
        for j,(count,t) in enumerate(zip(z,pattern)):
            slots=n
            if j==0 and fixed is not None:
                count-=fixed
                slots-=1
            assert 0<=count<=slots
            out*=F(comb(count,t),comb(slots,t))
        return out
    for law,bit in ((real,None),(orient(pos),1),(orient(neg),0)):
        assert sum(m for z,m in law)==1 and all(m>=0 and sum(z)==k for z,m in law)
        def weight(z):
            return F(1) if bit is None else F(z[0] if bit else n-z[0],n)
        den=sum(m*weight(z) for z,m in signed)
        assert den==(F(1) if bit is None else (F(k,3*n) if bit else 1-F(k,3*n)))
        for pattern in product(range(3),repeat=3):
            if sum(pattern)>2:
                continue
            target=sum(m*weight(z)*moment(z,bit,pattern) for z,m in signed if m*weight(z))
            got=sum(m*moment(z,bit,pattern) for z,m in law if m)
            assert got*den==target,(a,s,n,bit,pattern,got,target,den)
    return M-r,I+delta


def symbolic():
    from sympy import symbols,expand,cancel
    A,B,C,a,n=symbols('A B C a n')
    T,P,R=stats((A,B,C))
    for s in [-1,1]:
        k=3*a+s
        D=2*n-5*a-s
        d=a*(a+s)
        I=a*d
        M=a*(3*a+2*s)
        g=lambda z:(z**2+(2*a+s-z)**2-1)/4
        f=lambda z:(z-a)*(z-a-s)
        H=3*P-T*T+(n-a)*T+a*(n-4*a-2*s)
        assert expand(2*sum(X*g(T-X) for X in (A,B,C))-6*R-
                      ((a+s)*(M-P)-3*(R-I)-(k-T)*(P+2*d)))==0
        assert expand(D*(M-P)-sum((n-X)*f(X) for X in (A,B,C))-(k-T)*H-3*(R-I))==0
        assert expand(sum(X*(Y-Z)**2 for X,Y,Z in [(A,B,C),(B,C,A),(C,A,B)])-T*P+9*R)==0
        assert expand(B*C*f(A)+A*C*f(B)+A*B*f(C)-(T-3*(2*a+s))*R-d*P)==0
        J=a*(7*a+3*s-27)
        alpha=(a+s)*(81+s-3*a)/(9*a+5*s-27)
        assert cancel((a+s)*(J+2*a*D.subs(n,27))/(J+2*d)-alpha)==0
        diff=cancel((3*k-(2*a-9)*alpha)*(9*a+5*s-27))
        u=a-(9 if s==1 else 10)
        assert expand(diff-(6*u**3+(58*u*u-38*u+6 if s==1 else 68*u*u+152*u+96)))==0
        r=2*a/(k+3*D)
        u=(k-n)*r/(2*k)
        v=n*r/k-3*(3-s)*u/2
        plus=[(3,u),(-s,v),(s,1-u-v)]
        assert cancel(sum(h*m for h,m in plus)-(s*a+1+2*r)/k)==0
        assert cancel(sum(h*(h-s)*m for h,m in plus)-2*n*r/k)==0
        assert cancel(sum((k-a-h)*(k+3*(a+h))*m/4 for h,m in plus)-M+r)==0
    print('Both signs, symbolic upper certificates, positive laws, and threshold polynomials passed.')


if __name__=='__main__':
    symbolic()
    for a,s,n in [(2,1,6),(2,1,7),(2,-1,5),(4,-1,10),(8,1,25),(9,1,27),(9,1,28),(10,-1,28),(10,-1,29)]:
        pair,val=fixtures(a,s,n)
        print('a,s,n',a,s,n,'pair',pair,'product',val,'excess',val-a*a*(a+s))
    pair,val=fixtures(8,1,25)
    assert (pair,val)==(F(2700,13),F(7500,13))
    P,R=F(299,300)*pair,F(299,300)*val
    assert P==207 and R==575 and R+2*(300-P)==761
    assert 9*R==25*P and 3*R>8*P
    assert F(1258,453)<F(25,9) and (F(25,9)-2)*207==161
    assert 576+2*(300-208)==760
    assert fixtures(9,1,28)[1]-810==F(30,29)
    assert fixtures(10,-1,29)[1]-900==F(15,14)
    for z in ((25,17,8),(14,15,21),(16,17,17)):
        T,P,R=stats(z)
        U,S,Q=stats([25-j for j in z])
        assert U==25 and T==50
        assert Q+2*(comb(U,2)-S)==25**3+6*comb(25,2)-(25**2+48)*T+25*P-R+2*(comb(T,2)-P)
    print('Mixed, lifted-cut and complement checks passed.')
