"""Small exact identities and boundary fixtures for the binary lines note.

No LP/SDP solver. Tests the formulas on subspace types, not large moment arrays.
"""
from fractions import Fraction as F
from itertools import combinations
from math import comb, prod


def check(ok, *where):
    if not ok:
        raise AssertionError(where)


def qbin(n,j):
    return prod((2**n-2**i) for i in range(j)) // prod(2**j-2**i for i in range(j))


def rank(S):
    span = {0}
    for x in S:
        span |= {a^x for a in span}
    return len(span).bit_length()-1


def check_case(K):
    m = K.bit_length()-1
    P = 1 << m
    s = K-P
    b = (K & -K).bit_length()-1
    d = 2*m+4
    N = 1 << d
    check(m>=2 and 0<s<P, "domain")
    f = [F(1)]
    for j in range(d):
        f.append(f[-1]*F(K-2**j, N-2**j))

    def p(w,j):
        return f[j]*prod(F(N-(K<<i), N-(1<<(j+i))) for i in range(w-j))

    for w in range(2*m+3):
        check(sum(qbin(w,j)*p(w,j) for j in range(w+1))==1,"total",w)
        for j in range(w+1):
            check(p(w,j)==p(w+1,j)+2**(w-j)*p(w+1,j+1),"restriction",w,j)
            if w<=m+1:
                check(p(w,j)>=0,"signed atom",w,j)
            if w<=b:
                # Singleton or compatible pair in one coset, then distinct cosets.
                a,c,g = K//(1<<j)-1, N//(1<<w)-1, F(2**j,2**w)
                check(0<=a<=c and (a+1)*2**j==K,"quota")
                check(p(w+1,j+1)==p(w,j)*F(a,c)*g,"same")
                check(p(w+2,j+2)==p(w,j)*F(a*(a-1),c*(c-1))*g*g,"different")
    for t in range(1,m+2):
        # Triangular inversion for the highest coefficient on ker R.
        coeffs = []
        for l in range(t+1):
            coeffs.append(f[2*t-l]-sum(qbin(l,j)*v for j,v in enumerate(coeffs)))
        check(coeffs[t]==p(2*t,t)>0,"PSD kernel",t)
        for u in range(t):
            for z in range(u,u+t+1):
                # One row of dimension u against a fixed column, joint span z.
                lhs = (2**(z-u)-1)*f[z] + (2**(d-u)-2**(z-u))*f[z+1]
                check(lhs==(F(K,2**u)-1)*f[z],"extension",t,u,z)
    check(f[m+1]>0>f[m+2], "negative diagonal")
    check(K%2**b==0 and K%2**(b+1)!=0,"hull threshold")
    check((2**(m+1)-1)-K>=0,"SA obstruction")
    if K==2**(m+1)-1:
        r=m+2
        check(2**(r-1)-1==K,"exceptional basis count")
        for j in range(r):
            mass=sum((-1)**i*comb(r-j,i)*f[j+i] for i in range(r-j))
            check(mass>=0,"exceptional signed mass",K,j)
    if K==7:
        check_exception(f,N)
    I=F(P*P+3*s*s-3*K+2,6)
    B=F((K-1)*(K-2),6)
    check(I.denominator==1 and B-I==F(s*(P-s),3) and B==F((N-1)*(N-2),6)*f[2],"gaps")
    if K<=20:
        check(sum((u^v)<K for u in range(K) for v in range(K))==6*I+3*K-2,"initial segment")
    print(f"K={K}  selected={K-1}  I={I}  B={B}  depths={m+1+int(K==2*P-1)},{m+1},{b}  floor-gap={int(B)-I}")
    return I,B


def check_exception(f,N):
    # At K=7 every four-set is independent, a circuit, or contains a line.
    def y(S):
        if len(S)==4 and all(rank(T)==3 for T in combinations(S,3)):
            return F(0)
        return f[rank(S)]
    for Q in ({1,2,4,8},{1,2,4,7},{1,2,3,4}):
        masses=[]
        for count in range(5):
            for S in combinations(Q,count):
                rem=Q-set(S)
                masses.append(sum((-1)**j*y(set(S)|set(T)) for j in range(len(rem)+1)
                                  for T in combinations(rem,j)))
        check(min(masses)>=0 and sum(masses)==1,"K7 atoms",Q)
    for J in ({1,2,3},{1,2,4}):
        size=1<<rank(J)
        check(sum(y(J|({v} if v else set())) for v in range(size))+
              (N-size)*y(J|{size})==7*y(J),"K7 conditional size",J)
    check(y({1,2,4,7})==0<f[3] and y({1,2,3,4})==f[3],"missing circuit")
    print("K=7  48 atom checks plus line and basis extensions pass")


if __name__=="__main__":
    table={6:(2,F(10,3)),7:(4,5),12:(13,F(55,3)),20:(41,57)}
    for k in (5,6,7,10,12,15,20,24,31,48):
        out=check_case(k)
        if k in table:
            check(out==table[k],"printed table",k)
    print("Exact scalar, subspace and exceptional boundary checks passed.")
