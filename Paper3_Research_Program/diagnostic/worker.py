"""One fresh CPU capsule. All costs from process birth through exit are charged."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(HERE))

if __name__=='__main__':
    from guard import child_limits
    DEADLINE = child_limits()
    import os
    os.chdir(os.environ['SLOT_DIRECTORY'])

from io import BytesIO
from time import process_time

from identity import SLOTS, VERSIONS, check, digest, encode, load, read, slot_id


def put(path, value):
    """Expose only complete records inside a freshly and exclusively claimed slot."""
    check(not path.exists() and not path.is_symlink(),"slot record already committed")
    pending = path.with_suffix('.partial')
    with pending.open('xb') as stream:
        stream.write(encode(value))
    check(not path.exists(),'already committed')
    pending.rename(path)


def inputs(blob, sha, key):
    import numpy as np
    check(digest(blob)==sha,'canonical hash')
    d,n,_ = map(int,key.split('_'))
    with np.load(BytesIO(blob),allow_pickle=False) as data:
        check(sorted(data.files)==['B','C','D','P','W'],'array roster')
        args = tuple(data[k] for k in 'CPDWB')
    for a,degree in zip(args,(1,2,3,1,0)):
        check(a.shape==(n,)*degree and a.dtype.str=='<i8' and a.min()>=0,'integer array')
    c,p,t,w,b = args
    check(10<=w.min()<=w.max()<=50 and b.item()>=int(w.max()),'weight range')
    for v,total in ((p,n*(n-1)//2),(t,n*(n-1)*(n-2)//6)):
        check(np.count_nonzero(v)*100==total*d,'support')
    return args


def work(index, expected, input_root, deadline):
    m = load(ROOT, expected)
    slot = slot_id(index)
    key,mode = SLOTS[index]
    folder = ROOT/'attempts'/slot
    check(folder==Path.cwd(),'slot must have an exclusive working directory')
    source = input_root/key/'canonical.npz'
    stamp = dict(manifest=expected, slot=slot, array=m['cases'][key])
    put(folder/'start.json', dict(stamp,cpu=process_time()))
    sys.path[:0] = [str(ROOT/'ordered'),str(ROOT/'products')]
    import numpy
    import scipy
    import highspy
    import pyscipopt
    probe = pyscipopt.Model()
    scip = [probe.getMajorVersion(),probe.getMinorVersion(),probe.getTechVersion()]
    del probe
    deps = dict(scip=scip,numpy=numpy.__version__, scipy=scipy.__version__,
                highs=highspy.Highs().version(), pyscipopt=pyscipopt.__version__,
                python=list(sys.version_info[:3]))
    check(deps==VERSIONS, 'dependency versions')
    data = inputs(source.read_bytes(), stamp['array'],key)
    put(folder/'input.json',dict(stamp,cpu=process_time(),deps=deps))
    events = []

    def checkpoint(event):
        put(folder/f'e{len(events):03d}.json',dict(cpu=process_time(),event=event))
        events.append(read(encode(event)))

    options = dict(deadline=deadline,finish_reserve=1.0,checkpoint=checkpoint)
    if mode=='ordered':
        from ordered_control import evaluate
    else:
        from native import evaluate
        options.update(mode=mode,statistics=folder/'stats.json')
    result = evaluate(*data,**options)
    from audit_results import verify_events
    result = verify_events(mode,len(data[0]),events,read(encode(result)))
    if mode=='native':
        p,t = data[1:3]
        check(result['counts'].get('and2')==numpy.count_nonzero(p) and
              result['counts'].get('and3')==numpy.count_nonzero(t),'native support')
    elif mode=='conditional':
        w,b = data[3:5]
        check(('covers0' in result['counts'])==(int(w.sum())>int(b)),'conditional cover mismatch')
    if mode!='ordered':
        check(result['flower']['statistics_sha256']==digest((folder/'stats.json').read_bytes()),
              'statistics digest')
    # Scores use the canonical tensors and original bit order. Recalculate
    # using dense indexing, independently of the sparse combinations formula.
    for v,score in ((events[0]['bits'],result['warm']), (result['bits'],result['score'])):
        check(rescore(data,v)==score,'score mismatch')
    check(process_time()<deadline,'validation overrun')
    put(folder/'result.json',dict(stamp,cpu=process_time(),outcome=result))
    check(process_time()<deadline,'result commit overrun')


def rescore(data,bits):
    import numpy as np
    c,p,d,w,b = data
    check(len(bits)==len(w) and all(type(z) is int and z in (0,1) for z in bits),'bits')
    ix = np.flatnonzero(bits)
    check(sum(map(int,w[ix]))<=int(b),'overweight')
    # Positive weights and data. Bound dense sums before int64 reduction.
    check(all(int(a.max())*a.size < 2**63 for a in (c,p,d)), 'int64 rescore range')
    return int(c[ix].sum())+int(p[np.ix_(ix,ix)].sum())+int(d[np.ix_(ix,ix,ix)].sum())


if __name__=='__main__':
    try:
        work(int(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),DEADLINE)
    except Exception as exc:
        put(Path('failure.json'), dict(kind=type(exc).__name__,cpu=process_time(),
                                      detail=str(exc)[:240]))
        raise
