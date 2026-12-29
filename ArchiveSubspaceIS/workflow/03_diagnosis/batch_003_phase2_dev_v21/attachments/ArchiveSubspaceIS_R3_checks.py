"""Round 3 independent development diagnostics for e4e410bd.
Place this file in ArchiveSubspaceIS/ or pass its path with --root.
Linux with Python, SciPy, NumPy and the pinned case118. No remote access.
Modes: power, certificate, null, supply, pilot, bracket.
Examples:
  python ArchiveSubspaceIS_R3_checks.py power
  python ArchiveSubspaceIS_R3_checks.py supply --root ./ArchiveSubspaceIS
  python ArchiveSubspaceIS_R3_checks.py bracket --workers 3
The bracket and pilot modes can take several minutes. No writes to the repo.
Only suite 2027 is used for dev simulation. KF49 returns are never loaded.
"""
import argparse, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.stats import chi2, t, norm as normal
from scipy.integrate import quad

def power():
    # This is an idealized fixed-margin normal-task illustration, not a design guarantee.
    se = .0318/t.ppf(.975,11)
    sd = se*np.sqrt(12)
    half = se*t.ppf(.95,11)
    print("Adapt implied se, SD, TOST half-width, largest eligible abs gap",se,sd,half,.0273-half)
    for n in [12,24,32,48]:
        crit=t.ppf(.95,n-1)
        gap=.0273*np.sqrt(n)/sd
        def density(s):
            z = gap-crit*np.sqrt(s/(n-1))
            return max(2*normal.cdf(z)-1,0)*chi2.pdf(s,n-1)
        print("Illustrative fixed-margin TOST power at zero",n,quad(density,0,(gap/crit)**2*(n-1))[0])
    for v in [2.763,2.789,2.840,2.757]:
        print("KF reported mode norm, radii at 1.20/1.40/1.45",v,np.minimum(np.array([1.20,1.40,1.45])*v,4.))

    # Idealized three fixed KF49 empirical shift risks, deterministic fallback.
    # Shared normal rows yield two independent binomials, one for the discarded
    # MC prefix and one for the common MC suffix. No uncertainty in the truth.
    from scipy.stats import binom
    for B,n0 in ((128,16),(256,24),(512,24)):
        n=B-n0
        ratio=B/n
        v=0.
        for p0 in [.005,.010,.018]:
            i,j=np.arange(n0+1)[:,None],np.arange(n+1)[None,:]
            mass=binom.pmf(i,n0,p0)*binom.pmf(j,n,p0)
            centered=(j/n-p0)**2-ratio*((i+j)/B-p0)**2
            v+=np.sum(mass*centered**2)/(p0*(1-p0)/B)**2/9
        se=np.sqrt(v/80)
        needed=int(np.ceil(v*((normal.ppf(.95)+normal.ppf(.90))/(1.25-ratio))**2))
        print('Ideal fallback, B, risk ratio, R=80 SE, approximate U95 at mean, R for 90% power',
              B,ratio,se,ratio+normal.ppf(.95)*se,needed)

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("action",choices=["power","certificate","null","supply","pilot","bracket"])
p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
p.add_argument("--workers",type=int,default=2)
opts=p.parse_args()
if opts.action=="power":
    power()
    sys.exit(0)
sys.path.insert(0,str(opts.root.resolve()))
from scripts import run_phase2_dev_study as r
if Path(r.__file__).resolve().parents[1] != opts.root.resolve():
    raise RuntimeError("Unexpected module location")
from types import SimpleNamespace
from archive_subspace_is.subspace import _fit_rays
from archive_subspace_is import gates_and_estimators as g
from time import perf_counter

if opts.action=="certificate":
    c=r.core.certify_all_27_exact_nulls()
    print(c['n_passed'],c['maxima'])
    assert c['n_passed']==27
    sys.exit(0)
D='supply80' if opts.action=='supply' else 'ieee118'
assert D in r.DOMAINS and r.SEED==20261230 and r.SUITE_SEED==2027
args=SimpleNamespace(ieee_case_path=None,smoke=False,domains=[D],use_kf49_fixture=False,kf49_data_dir=None,ieee_replay_block_size=20,num_shards=96)
cfg=r.configuration(args)
start=perf_counter()
s=r.make_suite(args,cfg,D,archive=True)
meta,model=r.fit_archive(s,cfg,D)
U,m,b,Y=[model[k+'_m1'] for k in ('U','modes','weights','tail')]
Y=Y@U
raw,labs,count=_fit_rays(Y,6,np.random.default_rng(0))
norm=lambda x:np.linalg.norm(x,axis=1)
r75=np.array([np.quantile(norm(Y[labs==j]),.75) for j in range(len(m))])
print(D, 'time',perf_counter()-start,'k,J,N',U.shape[1],len(m),len(Y),'counts',count,'norms',norm(raw),norm(m),'r75',r75)
s=r.make_suite(args,cfg,D,archive=True,basis=U)
# Use labels from the original antipodal fit before orientation, shrinkage and clamping.
# Adjust _draw_pilot only in this single-threaded, per-process test.
from multiprocessing import get_context
orig=g._draw_pilot
def with_radii(rad):
    def new(U0,centers,n0,rng,pilot,comp_scale,radius_mult,pilot_width):
        ids=g._probe_arms(b,n0,rng) % len(m)
        assert n0%2==0 and np.allclose(norm(centers),norm(m)[ids])
        c=centers*(rad[ids]/np.maximum(norm(centers),1e-15))[:,None]
        return orig(U0,c,n0,rng,pilot,comp_scale,1.,pilot_width)
    return new
sqrt,adapt=r.CANDIDATES[1:3]
def one(key):
    group,i=key
    task=(s.target_tasks if group=='aligned' else s.shift_tasks)[i]
    gi=r.group_id(group)
    Z=np.random.default_rng(r.stream(D,4,gi,i)).standard_normal((cfg['n_oracle'][D],task.d))
    L=task.evaluate(Z)
    target=np.array([(L>task.gamma).mean()]*2+[g.weighted_ru_cvar(L,np.ones(len(L)))])
    del Z
    B=256
    specs=r.arm_matrix(D,model,B)
    candidates={'old':(sqrt,1.20),'P1':(sqrt,r75),'P2':(sqrt,1.45),'P2adapt':(adapt,1.45)}
    if group=='aligned':
        candidates['oldadapt']=(adapt,1.20)
    data={}
    for name,(arm,rad) in {**{ref:(ref,None) for ref in (r.MC,r.STATIC,r.SYMMETRIC)},**candidates}.items():
        fn,params,kw=specs[arm]
        kw=kw.copy()
        if isinstance(rad,float): kw['radius_mult']=rad
        if isinstance(rad,np.ndarray): g._draw_pilot=with_radii(rad)
        out=[]
        try:
            for j in range(cfg['dev_replays']):
                rng=np.random.default_rng(r.stream(D,5,gi,i,B,j))
                est=fn(task,B,rng,*params,**kw)
                out.append((est.p_raw,est.p_cv,est.cvar_99,est.abstained,est.extra.get('H',0)))
        finally: g._draw_pilot=orig
        data[name]=np.array(out)
    print('finished',group,i,round(perf_counter()-start,2),flush=True)
    return target,data
def report(group,items):
    targets=np.array([y for y,x in items])
    data={k:np.array([x[k] for y,x in items]) for k in items[0][1]}
    mse={k:((v[:,:,:3]-targets[:,None,:])**2).mean(axis=1) for k,v in data.items()}
    print(group,'B=256, 80 replays. Metric order: p_raw, p_cv, CVaR. References: MC, static, sym0.')
    for k,x in mse.items():
        h=np.array([1/(x/mse[j]).mean(axis=0) for j in (r.MC,r.STATIC,r.SYMMETRIC)])
        print(k,'abst,avg hits',data[k][:,:,3:].mean(axis=(0,1)).round(5),'pooled MSE/MC',
              (x.mean(axis=0)/mse[r.MC].mean(axis=0)).round(4),'direct harmonic VRFs',h.round(4).tolist())
def probe(key):
    group,i=key
    t=(s.target_tasks if group=='aligned' else s.shift_tasks)[i]
    gi=r.group_id(group)
    B=256
    X=[]
    arms=g._probe_arms(b,24,None)
    center=np.vstack((m,-m))[arms]
    for j in range(80):
        rng=np.random.default_rng(r.stream(D,5,gi,i,B,j))
        X.append(g._draw_pilot(U,center,24,rng,'focused',1.15,1.20,0.35))
    X=np.array(X)
    count=[]
    for rr in [norm(m)*1.2,np.minimum(4,r75),np.minimum(4.,1.45*norm(m))]:
        Z=X+((rr[arms%len(m)]/norm(center)-1.2)[:,None]*center)@U.T
        H=(t.evaluate(Z.reshape(-1,t.d))>t.gamma).reshape(80,-1)
        count.append(np.array([np.bincount(arms[h],minlength=2*len(m)) for h in H]))
    print('pilot done',group,i,perf_counter()-start)
    return np.array(count)
def compute(i):
    B=512
    task=s.target_tasks[i]
    Z=np.random.default_rng(r.stream(D,4,0,i)).standard_normal((cfg['n_oracle'][D],task.d))
    L=task.evaluate(Z)
    lower,eta=g.weighted_ru_cvar(L,np.ones(len(L)),return_eta=True)
    se=np.maximum(L-eta,0.).std(ddof=1)*100/np.sqrt(len(L))
    ab=np.array([(g.weighted_ru_cvar(x,np.ones(len(x))),g.cvar_upper_bracket(x,np.ones(len(x)))) for x in np.split(L,8)])
    specs=r.arm_matrix(D,model,B)
    arm,rad=adapt,1.20
    fn,params,kw=specs[arm]
    out=[]
    for j in range(cfg['dev_replays']):
        rng=np.random.default_rng(r.stream(D,5,0,i,B,j))
        est=fn(task,B,rng,*params,**kw,radius_mult=rad)
        out.append((est.cvar_99,est.cvar_upper))
    print('done',i,round(perf_counter()-start,1),flush=True)
    return (lower,se),ab,np.array(out)

def common_null():
    n=0
    for i,task in enumerate(s.exact_null_tasks):
        for B in cfg['budgets']:
            n0=r.N0_SCHEDULE[B]
            opt=r.gate_options(sqrt,B)
            total=0
            for j in range(cfg['null_replays']):
                seed=r.stream(D,5,1,i,B,j)
                def trial(rad):
                    rng=np.random.default_rng(seed)
                    arms=g._probe_arms(b,n0,rng)
                    Z=g._draw_pilot(U,np.vstack((m,-m))[arms],n0,rng,'focused',1.15,rad,.35)
                    hit=task.evaluate(Z)>task.gamma
                    v=g.run_as_dis_estimator(task,B,np.random.default_rng(seed),U,m,b,**opt,radius_mult=rad)
                    assert v.extra['H']==sum(hit)
                    return hit,np.array([v.p_raw,v.p_cv,v.cvar_99,v.cvar_upper,v.abstained])
                h0,o0=trial(1.20)
                h1,o1=trial(1.45)
                assert np.array_equal(h0,h1)
                np.testing.assert_allclose(o0,o1,rtol=1e-12,atol=1e-12)
                total+=int(o1[-1])
                n+=1
            print(D,task.task_id,B,"abstain",total,"of",cfg['null_replays'])
    print('Matched old/new pilot hits and estimates',n)

    # Unit test only. Search a separate validation stream for one rare active
    # path per B. Never add these targeted histories to a frequency estimate.
    task=s.exact_null_tasks[-1]
    for B in cfg['budgets']:
        opt=r.gate_options(sqrt,B)
        n0=opt['n0']
        for j in range(100000):
            seed=r.stream(D,1103,2,B,j)
            def hits(rad):
                rng=np.random.default_rng(seed)
                arms=g._probe_arms(b,n0,rng)
                Z=g._draw_pilot(U,np.vstack((m,-m))[arms],n0,rng,'focused',1.15,rad,.35)
                return task.evaluate(Z)>task.gamma
            h0=hits(1.20)
            if h0.sum()>=opt['h_min']:
                assert np.array_equal(h0,hits(1.45))
                x,y=[g.run_as_dis_estimator(task,B,np.random.default_rng(seed),U,m,b,**opt,radius_mult=rad)
                     for rad in (1.20,1.45)]
                assert not x.abstained and not y.abstained
                np.testing.assert_allclose(x.extra['proposal_weights'],y.extra['proposal_weights'],rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose([x.p_raw,x.p_cv,x.cvar_99,x.cvar_upper],
                                           [y.p_raw,y.p_cv,y.cvar_99,y.cvar_upper],rtol=1e-12,atol=1e-12)
                print('Targeted active unit test matched. B, index, H',B,j,h0.sum())
                break
        else:
            raise AssertionError('No active test case in the separate stream')

if opts.action=='supply':
    with get_context('fork').Pool(opts.workers) as pool:
        for group,ts in [('aligned',s.target_tasks),('shift',s.shift_tasks)]:
            items=pool.map(one,[(group,i) for i in range(len(ts))],chunksize=1)
            report(group,items)

if opts.action=='pilot':
    print('Rows: v2.1, P1, P2. Columns: +mode 1, +mode 2, -mode 1, -mode 2. Last vector: abstention.')
    with get_context('fork').Pool(opts.workers) as p:
        for group,ts in [('aligned',s.target_tasks),('shift',s.shift_tasks)]:
            out=np.array(p.map(probe,[(group,i) for i in range(len(ts))],chunksize=1))
            print('pilot',group,out.mean((0,2)),np.mean(out.sum(-1)<4,axis=(0,2)))
            for label in ['G_C_sqrt','G_C_adapt']:
                def prop(hit):
                    j=len(m)
                    cn=np.bincount(g._probe_arms(b,24,None))
                    return g.pilot_arm_weights(hit[:j],hit[j:],cn[:j],cn[j:],b,label) if hit.sum()>=4 else np.zeros(2*j)
                w=np.apply_along_axis(prop,-1,out)
                print(label,'mass TV vs v2.1',np.abs(w-w[:,[0]]).sum(-1).mean((0,2))*.5,'max',np.abs(w-w[:,[0]]).sum(-1).max((0,2))*.5)

if opts.action=='bracket':
    with get_context('fork').Pool(opts.workers) as pool:
        results=pool.map(compute,range(12),chunksize=1)
    oracle,block,est=map(np.array,zip(*results))
    means=est.mean(axis=(0,1))
    se=np.sqrt(np.sum(est.var(axis=1,ddof=1)/80+oracle[:,1,None]**2,axis=0))/12
    assert np.all(est[:,:,0]<=est[:,:,1]+1e-10)
    print('means, reference, se, z',means,oracle[:,0].mean(),se,(means-oracle[:,0].mean())/se)
    se=np.sqrt(np.sum(est.var(axis=1,ddof=1)/80+block.var(axis=1,ddof=1)[:,::-1]/8,axis=0))/12
    print('block means, se, z',block.mean(axis=(0,1)),se,(means-block.mean(axis=(0,1))[::-1])/se)

if opts.action=="null": common_null()
