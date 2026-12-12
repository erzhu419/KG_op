"""Check displayed identities by exact rational functions and packing endpoints."""
import sympy as sp
g,t = sp.symbols('g t', positive=True)
def eq(left, right):
    assert sp.cancel(left-right) == 0, sp.factor(left-right)
n = t+3
N = n+1
x = (N-2)/g
D = n*x/(g+1)
c = t-g+2
a = (g-2)/(g-1)
d = 1-a
b = (g-1-a)/t
A = (g-2)*a/t
B = (g-2-2*a)/t
C = a*(g-3)*(g-4)/(t*(t-4))
eq(3*A+B+(t-4)*C,(g-2)*b)
eq(b+2*A,a*(3*g-5+1/(g-2))/t)
eq(1-a-b+2*A-B,d*(1-1/t))
eq((c/g)*((n*(g-2*a)-g*(g+1))/4)-((n*a-g-1)/2)**2,
   n*((3*g-4)*n-4*(g**2-1))/(4*g*(g-1)**2))
for p,w,U,V,I,J,Q,X,R in [
        (1,a,b,A,A,A,B,C,g-1),
        (x-1,d,1-b,b-A,a-A,b-A,b-B,b-C,g),
        (D-2*x+1,x-2+a,x-2+b,1-2*b+A,1-a-b+A,1-a-b+A,1-2*b+B,1-2*b+C,g+1)]:
    eq(t*U, R*p-w)
    eq(t*V, (R-1)*w)
    H=t*(I+J+Q)/2
    eq(H+t*(t-4)*X/2,R*(R-1)*p/2-(R-1)*w)
    if R == g-1:
        eq(t*I/2, (g-4)/2 + 1-a/2)
        eq(t*Q/2, (g-4)/2 + 1-a)
    else:
        if R == g:
            eq(g*p/2-d-H,(t-4*g+4)/(2*(g-1)))
            eq(t*I, g*p*a)
            eq(t*J, 1)
            eq(t*Q, 1+a)
        else:
            eq(t*I,t*d-1)
            eq(t*Q,t-g)
            eq(2*H,c*(1+2*d)-2-2*d)
            eq(p,c*(c-1)/(g*(g+1)))
        for size,order in ((6,16),(6,32),(10,32),(10,64),(18,64),(22,128),(34,128)):
            val=lambda v: sp.cancel(v.subs({g:size-2,t:order-4}))
            h,r,R0=val(H),order//4-1,val(R)
            low,high = [sum(m*f(R0-bit) for bit,m in enumerate([val(p-w),val(w)]))
                        for f in [lambda l:max(0,l-r),lambda l:l//2]]
            assert 0 <= low <= h <= high and all(val(m)>0 for m in [p-w,w,I,J,Q])
            if size==6 and order==16 and R==g+1:
                assert (low,h,high)==(sp.Rational(41,6),7,9)
k=sp.Symbol("k")
X=(k-1)/(N-1)
z=X*(k-2)/(N-2)
L=z*(k-3)/(k-2)
eq((N-2)*L/(2*X),(k-3)/2)
eq((N-2)*(z-L)/(2*(1-X)),(k-1)/(2*(N-k)))
eq((N-1)*(N-2)*(z-L), k-1)
print("OK symbolic signed tables, determinant, small packing boundaries, odd defect")
