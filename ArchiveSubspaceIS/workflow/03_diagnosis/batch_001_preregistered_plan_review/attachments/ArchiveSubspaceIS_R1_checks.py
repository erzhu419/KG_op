"""Reproducible checks for ArchiveSubspaceIS Round 1. Requires NumPy and SciPy.
python ArchiveSubspaceIS_R1_checks.py [--case118 path/to/pglib_opf_case118_ieee.m]
Independent synthetic tests only. No automatic downloads or sealed data access.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.sparse.csgraph import shortest_path
from scipy.special import ndtr, ndtri, expit
from scipy.stats import binom, beta, norm

def grid(path):
    data = Path(path).read_bytes()
    assert hashlib.sha256(data).hexdigest() == 'b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78'
    def mat(key):
        raw = data.decode().split('mpc.'+key+' = [')[1].split('];')[0]
        return np.array([list(map(float,row.partition(';')[0].split()))
                         for row in raw.splitlines() if row.strip() and not row.strip().startswith('%')])
    bus,gen,lines = map(mat,['bus','gen','branch'])
    ids = bus[:,2] > 0
    print('buses, demand buses, gen rows, positive Pmax, branches, positive rateA',
          len(bus), ids.sum(), len(gen), (gen[:,8]>0).sum(),len(lines),(lines[:,5]>0).sum())
    assert np.array_equal(bus[:,0], np.arange(1,119))
    a = np.zeros((len(bus),len(bus)))
    i,j = lines[lines[:,10]>0,:2].astype(int).T-1
    a[i,j] = a[j,i] = 1
    d = shortest_path(a,directed=False,unweighted=True)[np.ix_(ids,ids)]
    f = lambda r: np.linalg.eigvalsh(r**d)[0]
    print('graph-distance covariance, minimum eigenvalue at .70, .75, .80 and a zero',
          f(.70), f(.75), f(.80), brentq(f,.70,.75))

def analytic():
    print('d/n, simple population BBP excess, sample excess edge, third margin, gap')
    c = 99/633
    print(c,np.sqrt(c),2*np.sqrt(c)+c,.956-(2*np.sqrt(c)+c),.956-.913)
    for B,n in [(128,16),(256,24),(512,24)]:
        for p in (.01,.02,.0302):
            for h in (2,3,4):
                b = binom.sf(h-1,n,p)
                raw = B/(B-n)*(1+9*b/(1-p))
                # Valid as a uniform two-fold bound on [.003,.02] evaluated at .02.
                cv = B/(B-n)*(1+9*b*(1+2*.02/.98)) if p==.02 else None
                print('B n p h beta raw_bound clipped_CV_uniform_at_02',
                      B,n,p,h,*np.round([b,raw],8),round(cv,8) if cv is not None else '-')
        for m in (B,B-n):
            x = np.arange(m+1)
            ru = np.dot(binom.pmf(x,m,.01),np.minimum(1,x/(m*.01)))
            print('Bernoulli(.01) RU mean, n',m,ru)
    print('empirical abstention one-sided 95% lower, two-sided 95% lower, 40/40 one-sided lower',
          beta.ppf(.05,292,9), beta.ppf(.025,292,9), beta.ppf(.05,40,1))
    for V in (9.63,17.79):
        a = ((232/256)/.80-1)/(V-1)
        print('V, max aligned MC fallback at 80%, needed hit rate for 12 live probes',
              V,a,brentq(lambda u: binom.cdf(2,12,u)-a,0,1))
    p=.01
    for mu in (3.,1.9):
        t=ndtri(p)
        m2=quad(lambda y:norm.pdf(y)/(.1+.9*np.exp(mu*y-mu*mu/2)),-np.inf,t,epsabs=1e-13)[0]
        print('left tail, mu, R(E)/P(E), M2, raw ratio and VRF',
              mu,ndtr(t-mu)/p,m2,(m2-p*p)/(p-p*p),(p-p*p)/(m2-p*p))
    lo,hi=2.39136144206926,2.50671133565896
    p=ndtr(hi)-ndtr(lo)
    mu=(lo+hi)/2
    m2=quad(lambda y:norm.pdf(y)**2/(.1*norm.pdf(y)+.9*norm.pdf(y,mu,1.05)),lo,hi)[0]
    print('interval p, raw static VRF',p,p*(1-p)/(m2-p*p))
    for sd in [1.05,.05]:
        ph=[ndtr((hi-sign*mu)/sd)-ndtr((lo-sign*mu)/sd) for sign in [1,-1]]
        counts=np.convolve(*[binom.pmf(np.arange(13),12,r) for r in ph])
        a_min=counts[0]*(1-p)**24-.05
        print('sd, p+/p-, fallback H<2 and H<3, coupling lower on fallback, upper VRF',
              sd,ph,counts[:2].sum(),counts[:3].sum(),max(a_min,0),
              (232/256)/a_min if a_min>0 else np.inf)

def synthetic(rho,flips,blocks=32,blocksize=16384):
    """Integrate P(Y|E) against independent pilot results to estimate raw VRF.
    Six oriented halfspaces with independent N(0,1) scores. A common dense
    rotation is immaterial. No estimated archive or application results.
    In nominal oriented coordinates X = rho * Y + sqrt(1-rho**2)*V.
    A sign in s is the target orientation relative to the archive.
    """
    rng=np.random.default_rng(20261229 + round(100*rho))
    k=6
    p=.005
    b=ndtri((1-p)**(1/k))
    s=np.ones(k)
    s[:flips]=-1
    sd=1.15
    # First exceedance index under P(.|E).
    prob=(1-ndtr(b))*ndtr(b)**np.arange(k)/p
    prob=prob/prob.sum()
    out={}
    for _ in range(blocks):
        n=blocksize
        first=rng.choice(k,n,p=prob)[:,None]
        u=rng.random((n,k))
        cols=np.arange(k)
        u=np.where(cols<first,u*ndtr(b),np.where(cols==first,ndtr(b)+u*ndtr(-b),u))
        x=ndtri(u)
        y=(rho*x+np.sqrt(1-rho**2)*rng.standard_normal(x.shape))*s
        # Likelihood ratios of the final +/-3 e_j, sd=1.15 components to nominal.
        common=sd**(-k)*np.exp(.5*((1-1/sd**2)*(y*y).sum(1,keepdims=True)-9/sd**2))
        plus=common*np.exp(3*y/sd**2)
        minus=common*np.exp(-3*y/sd**2)
        def score(key,wp,wm,accept):
            tilt=(plus*wp+minus*wm).sum(axis=1)
            w=np.where(accept,1/(.1+.9*tilt),1.)
            out.setdefault(key,[]).append((w.mean(),1-np.mean(accept)))
        score('matched_static',(s>0)/k,(s<0)/k,True)
        score('symmetric_no_pilot',.5/k,.5/k,True)
        uniforms=rng.random((n,2,k,2))
        # Each probe is independent. We integrate out Gaussian pilot coordinates
        # analytically, then use common uniforms for paired Bernoulli outcomes.
        for label,rad,width in [('broad',3.,1.15),('focused',4.,.35)]:
            std=np.sqrt(rho**2*width**2+1-rho**2)
            pr=1-ndtr((b-rho*rad*np.stack([s,-s]))/std)*ndtr(b/std)**(k-1)
            h=(uniforms<pr[None,:,:,None]).sum(axis=-1)
            hp,hm=h[:,0,:],h[:,1,:]
            H=h.sum(axis=(1,2))
            for cutoff in (2,3):
                score(label+'_flat'+str(cutoff),(hp+.5)/(H[:,None]+k),
                      (hm+.5)/(H[:,None]+k),H>=cutoff)
            # Hierarchy: groups with >=1 hit survive, smooth modes only within
            # surviving groups, each group's mass proportional to group hits.
            def groupweights(counts):
                hits=counts.sum(axis=1,keepdims=True)
                return hits/np.maximum(1,H[:,None])*(counts+.5)/(hits+k/2)
            score(label+'_hier3',groupweights(hp),groupweights(hm),H>=3)
            # Keep the archive's equal total pair masses. Move to the sign
            # with more hits, leaving 5% on the other. Ties split 50/50.
            t=.5+.45*np.sign(hp-hm)
            score(label+'_pair3',t/k,(1-t)/k,H>=3)
            # Prior probability 1/2 of one common sign and 1/2 of independent
            # signs. Assumed hit probabilities .60 (live), .05 (dead) are
            # deliberately fixed across the tests and are only working values.
            logodds=(hp-hm)*np.log((.60/.40)/(.05/.95))
            total=logodds.sum(axis=1)
            lp_global=np.logaddexp(0.,total)-np.log(2.)
            lp_local=(np.logaddexp(0.,logodds)-np.log(2.)).sum(axis=1)
            post=expit(lp_global-lp_local)[:,None]
            t=.01+.98*(post*expit(total[:,None])+(1-post)*expit(logodds))
            score(label+'_average3',t/k,(1-t)/k,H>=3)
    a=np.array(out['matched_static'])[:,0]-p
    print('six-mode synthetic, rho',rho,'flipped',flips,'p',p,'b',b,
          'blocks',blocks,'draws/block',blocksize)
    print('name  VRF  retention  retention_SE(delta)  fallback')
    for key,values in out.items():
        w,abst=np.array(values).T
        d=w-p
        frac=1 if key in ('matched_static','symmetric_no_pilot') else 232/256
        vrf=frac*(1-p)/d.mean()
        retention=frac*a.mean()/d.mean()
        se=(frac*a-retention*d).std(ddof=1)/(d.mean()*np.sqrt(blocks))
        print(key,*np.round([vrf,retention,se,abst.mean()],6))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case118')
    args=parser.parse_args()
    if args.case118: grid(args.case118)
    analytic()
    for rho in [1.,.9,.7]:
        for flips in (0,2,6):
            synthetic(rho,flips)
