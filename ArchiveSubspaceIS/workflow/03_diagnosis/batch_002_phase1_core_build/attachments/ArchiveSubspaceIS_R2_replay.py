"""Targeted read-only audit of KG_op at 343f1f58b407a5af2ae3838728d718c8a821e12e.
From ArchiveSubspaceIS/ run python /path/to/ArchiveSubspaceIS_R2_replay.py
Option --aligned adds two 80-replay IEEE development diagnostics.
Option --balance checks the 12 nominal development banks off the line trigger.
Option --root /path/to/ArchiveSubspaceIS specifies a different project path.
Uses only the pinned case118 and the project's Phase 1 Python source code.
No other data or original cluster output required. No files are written.
"""
import argparse
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True
for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[env]='1'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,default=Path.cwd())
parser.add_argument('--aligned',action='store_true')
parser.add_argument('--balance',action='store_true')
args=parser.parse_args()
root=args.root.resolve()
sys.path[:0]=[str(root/'scripts'),str(root/'src')]
import run_phase1_dev_study as r
import numpy as np
from types import SimpleNamespace
from scipy.stats import binom

g=r.gates_and_estimators
cfg=dict(suite_seed=2026,n_archive=12,n_targets=12,n_archive_draws=4096,
         q0=.05,k_max=8,n_mc=400,alpha_rank=.05)
options=SimpleNamespace(ieee_case_path=root/'data'/'pglib_opf_case118_ieee.m')
domain='ieee118'
base=r.make_suite(options,cfg,domain,archive=True)
meta,model=r.fit_archive(base,cfg,domain)
U,modes,b=(model[k+'_m1'] for k in ('U','modes','weights'))
print('M1 rank, modes, pair masses',U.shape[1],len(b),b)
suite=r.make_suite(options,cfg,domain,archive=True,basis=U)

class AuditTask:
    def __init__(self,task):
        self.task=task
    def __getattr__(self,name):
        return getattr(self.task,name)
    def evaluate(self,Z):
        self.Z=Z
        self.L=self.task.evaluate(Z)
        return self.L

def estimate(task,B,gid,i,j):
    seed=r.stream(domain,5,gid,i,B,j)
    control=r.core.crude_mc(task,B,np.random.default_rng(seed))
    audit=AuditTask(task)
    with r.integration_weights() as recorded:
        est=g.run_as_dis_estimator(audit,B,np.random.default_rng(seed),U,modes,b)
    return control,est,audit.Z,audit.L,recorded[0]

def replay_null():
    task=suite.exact_null_tasks[2]
    B=512
    C=task.analytical_truth()['cvar_99_true']
    print('Null',task.task_id,'B',B,'true CVaR',C)
    truth=np.array([task.p_null,task.p_null,C])
    samples=[]
    for j in range(200):
        control,est,Z,L,W=estimate(task,B,1,2,j)
        samples.append([[x.p_raw,x.p_cv,x.cvar_99] for x in [control,est]])
        if not est.abstained:
            ids=np.flatnonzero(L>0)
            ids=ids[np.argsort(-L[ids])]
            w=W[ids]
            print('0-based replay, pilot H, hit weight sum, largest hit weight, eta, fitted CVaR, sqerr',
                  j,est.extra['H'],w.sum(),w.max(initial=0),est.extra['eta_99'],est.cvar_99,
                  (est.cvar_99-C)**2)
            print('descending loss, weight, cumulative weight')
            print(np.c_[L[ids],w,w.cumsum()])
    rng=np.random.default_rng(r.stream(domain,8,B,2))
    counts=rng.multinomial(200,np.full(200,1/200),size=(r.BOOTSTRAPS,1)).reshape(r.BOOTSTRAPS,200)
    for k,key in enumerate(('p_raw','p_cv','cvar_99')):
        squared=(np.array(samples)[:,:,k].T-truth[k])**2
        upper=r.paired_upper_limits(squared[:,None,:],0,counts)[1]
        print(key,'MC and G-C MSE, ratio, paired bootstrap U95',squared.mean(axis=1),
              squared[1].mean()/squared[0].mean(),upper)
    print('P(H>=3), P(H>=4)',binom.sf([2,3],24,.02))

def replay_aligned(index):
    group=3 if index==3 else 0
    current=r.make_suite(options,cfg,domain,cost_sd=.18) if group==3 else suite
    task=current.target_tasks[index]
    nominal=np.random.default_rng(r.stream(domain,4,group,index)).standard_normal((40000,99))
    Lref=task.evaluate(nominal)
    p=np.mean(Lref>0)
    C=g.weighted_ru_cvar(Lref,np.ones(len(Lref)))
    Y=nominal[Lref>0]@U
    J=len(b)
    print('Task, cost_sd, p_bank, C_bank',task.task_id,.18 if group==3 else .08,p,C)
    pairs=[]
    sq=[]
    trace=[]
    for j in range(80):
        control,est,Z,L,W=estimate(task,256,group,index,j)
        info=est.extra
        sq.append([(control.p_cv-p)**2,(est.p_cv-p)**2,(control.cvar_99-C)**2,(est.cvar_99-C)**2])
        big=np.argmax(W*(L>0))
        trace.append((j,info['H'],info['hp'],info['hm'],info['proposal_weights'],
                      float(W[big]*(L[big]>0)),float(L[big]),Z[big]@U@modes.T))
        if est.abstained:
            continue
        a=g.pilot_arm_weights(info['hp'],info['hm'],info['np_'],info['nm'],b,'G_A_hierarchical')
        pairs.append([info['proposal_weights'],a])
    sq=np.array(sq)
    print('p_cv VRF, CVaR VRF, activations',sq[:,0].sum()/sq[:,1].sum(),
          sq[:,2].sum()/sq[:,3].sum(),len(pairs))
    for j in sq[:,1].argsort()[::-1][:3]:
        print('Share of p_cv squared error, trial, H, sign hits, GC weights, largest hit W, loss and mode scores',
              sq[j,1]/sq[:,1].sum(),trace[j])
    if not pairs:
        return
    pc,pa=np.array(pairs).transpose(1,0,2)
    print('Mean G-C and G-A weights',pc.mean(axis=0),pa.mean(axis=0))
    assert np.allclose(pc[:,:J]+pc[:,J:],b)
    zeros=np.array([len(pi)>0 and np.any(hp+hm==0) for _,_,hp,hm,pi,*_ in trace])
    print('Active pilots with any zero-hit pair, fraction of all p_cv SSE',
          zeros.sum(),sq[zeros,1].sum()/sq[:,1].sum())
    print('Min/max H',min(x[1] for x in trace),max(x[1] for x in trace))
    evaluate_densities(Y,Lref,p,pc,pa)
    
def evaluate_densities(Y,Lref,p,pc,pa):
    J=len(b)
    ta=pa[:,:J]+pa[:,J:]
    if not np.all(b>0) or not np.all(ta>0):
        raise ValueError('These comparisons require positive pair masses.')
    sa=pa[:,:J]/ta
    sc=pc[:,:J]/b
    eta=np.sort(Lref)[-int(.01*len(Lref))]
    hinge2=np.maximum(0,Lref[Lref>0]-eta)**2
    root_b=np.sqrt(b)/np.sqrt(b).sum()
    # Re-evaluate densities at the same independent nominal validation hits.
    # These are plug-in raw per-draw VRFs conditional on activation, without CV or pilot tax.
    R=np.exp(-np.sum((Y[:,None,:]-np.vstack([modes,-modes])[None,:,:])**2,axis=2)
             /(2*1.15**2)+np.sum(Y**2,axis=1)[:,None]/2)/1.15**len(b)
    gc_wh=(1/(.1+.9*R@pc.T)).mean(axis=1)
    for key,pi in [('static',np.r_[b,0*b][None,:]),('GC',pc),('GA',pa),
                   ('GC pair totals and GA signs',np.c_[b*sa,b*(1-sa)]),
                   ('GA pair totals and GC signs',np.c_[ta*sc,ta*(1-sc)]),
                   ('50% GC and 50% GA pair totals with GC signs',np.c_[sc,1-sc]*np.tile((ta+b)/2,(1,2))),
                   ('GC signs and square root pair masses',np.c_[sc,1-sc]*np.tile(root_b,2)),
                   ('75% GC and 25% symmetric',.75*pc+.25*np.r_[b,b]/2),
                   ('GC signs and 25% uniform-pair mixing',
                    np.c_[sc,1-sc]*np.tile(.75*b+.25/J,2))]:
        assert np.allclose(pi.sum(axis=1),1)
        wh=1/(.1+.9*R@pi.T)
        # The hinge comparison uses the same bank threshold and is descriptive.
        print(key,'bank raw per-draw VRF and fixed-hinge second moment relative to G-C',
              (1-p)/(wh.mean()-p),wh.mean(axis=1)@hinge2/(gc_wh@hinge2))
def off_trigger_check():
    from archive_subspace_is.benchmarks.ieee_corrective_opf import _peak_overloads
    counts=np.zeros(5,int)
    for i,t in enumerate(suite.target_tasks):
        Z=np.random.default_rng(r.stream(domain,4,0,i)).standard_normal((40000,99))
        delta=Z@t._shock.T
        dif=delta.sum(axis=1)
        totals=t.Pd.sum()+dif
        off=(np.abs(t.flow0+Z@t.flow_slope.T)<=t.grid.rateA).all(axis=1)
        pol=t.policies[0]
        gen=t.pg0+dif[:,None]*(t.grid.Pmax/t.grid.Pmax.sum())
        viol=(gen<pol.lower-1e-8).any(axis=1)|(gen>pol.upper+1e-8).any(axis=1)
        bad=off&((totals<pol.lower.sum())|(totals>pol.upper.sum()))
        ok=off&~bad
        loads=t._load+delta[ok]@t.grid.PTDF[:,t.grid.active].T
        u=_peak_overloads(t._G,pol.ratings,pol.lower,pol.upper,loads,totals[ok])
        counts+=[off.sum(),bad.sum(),(off&viol).sum(),(u>1e-8).sum(),(u>t.sev_thresh).sum()]
    print('Off-trigger observations, aggregate infeasible, nominal AGC outside bounds,',
          'additional residual overloads, additional severe residual overloads',counts)


if __name__=='__main__':
    replay_null()
    if args.balance:
        off_trigger_check()
    if args.aligned:
        for idx in [3,5]:
            replay_aligned(idx)
