"""Read public CP comparison files, no optimization. Keep per-config maxima and archive evidence."""
import csv, hashlib, json, re, sys, tarfile, time
from pathlib import Path
from collections import Counter

if not __debug__:
    raise RuntimeError('Assertions required')
cases = [(200,3),(200,4),(200,5),(200,6),(200,8),(500,3),(500,4),(1000,6),
         (500,6),(500,8),(500,38),(1000,2),(1000,9),(1000,10),(1000,35),(1000,68)]
target = {(f'testset_ubo{n}_converted',f'psp{i}.dzn'): f'UBO{n}-{i}' for n,i in cases}
digests = {'unl.csv':'4392f8a41ca73bef7fdb9fc4f029a257',
           'scheduling.csv':'7a108cf52a2e50ae933fd13c417db549',
           'unl.gourd.csv':'990d2db82b78313913dca7d5d1ac49af',
           'unl-logs.tar.xz':'a8dc2a3e5808be832c8e792cabfff0c1'}

CONTENT = ('afb56086f49d9e89cad261d27a72ba33b1f899efb422564371a30caff9bc2de3',
           '622e013bf9372c86d20737fbb64cf4bd95445d8b7917ad761a61a2348c1d9322',
           'd9f56b98b9401e0b1b58b2224f349322a051c54315a2d21613867c2fe9b26a0f')
CUTS = '6c84e49c1c8005eaf744e516d7d854b3bfe201acb7f809a31d1293e019bfe18f'

def content_digest(rows):
    canonical = json.dumps(rows,sort_keys=True,separators=(',',':')).encode('utf-8')
    return hashlib.sha256(canonical).hexdigest()

def index_rows(data):
    record=json.loads(data)
    assert record['i']==2 and content_digest(record['rows'])==CONTENT[2]
    rows=record['rows']
    return {k:rows[k] for k in sorted(rows,key=int)}

def check(root, name):
    path = root/name
    assert hashlib.md5(path.read_bytes()).hexdigest() == digests[name]
    return path

def extract(root, name):
    groups = {}
    with check(root,name).open() as f:
        it = csv.DictReader(f)
        for r in it:
            if r['problem'].casefold() != 'rcpsp-max':
                continue
            key = target.get((r['collection'].casefold(),r['instance'].casefold()))
            if not key:
                continue
            cfg = (key,r['solver'],r['search_direction'],r['lift'],r['status'],r['exit_code'])
            g = groups.setdefault(cfg,dict(n=0,valid=0,best=None,status=Counter()))
            g['n'] += 1
            g['status'][r['instance_status']] += 1
            if r['bound'] and re.fullmatch(r'-?\d+(\.0+)?',r['bound']):
                v = int(r['bound'].split('.')[0])
                g['valid'] += 1
                if g['best'] is None or v > g['best'][0]:
                    g['best'] = (v,it.line_num,r['time'],r['instance_status'])
            elif r['bound']:
                g.setdefault('ignored',Counter())[r['bound'][:12]] += 1
    return [[*k,v] for k,v in sorted(groups.items())]

def traces(root):
    index = {}
    with check(root,'unl.gourd.csv').open() as f:
        it = csv.DictReader(f)
        for r in it:
            s = json.loads(r['input args'])[-1].casefold().split('/')
            if len(s)<3 or s[-3] != 'rcpsp-max':
                continue
            key = target.get(tuple(s[-2:]))
            if key:
                idx = int(r['run id'])
                assert idx not in index
                index[idx] = dict(case=key,program=r['program'],line=it.line_num,exit=r['exit'])
    assert index and set(x['case'] for x in index.values())==set(target.values())
    with tarfile.open(check(root,'unl-logs.tar.xz'),'r|*') as t:
        for item in t:
            m = re.fullmatch(r'(?:\./)?unl/(\d+)/(\d+)/(std(?:out|err))',item.name)
            if not m or int(m[2]) not in index:
                continue
            idx = int(m[2])
            assert item.isfile() and int(m[1])==idx//1000 and item.size<160_000_000
            rec = index[idx]
            assert m[3] not in rec
            data = t.extractfile(item).read()
            rec[m[3]] = [len(data),hashlib.sha256(data).hexdigest()]
            if m[3]=='stderr':
                with open(f'records/{idx}.err','xb') as output:
                    output.write(data)
            elif idx in (310,336,1188):
                lin = {310:2775,336:3041,1188:60323}[idx]
                rec['probe'] = [lin,data.split(b'\n')[lin-1][:160].decode(errors='replace')]
    assert all('stderr' in r and 'stdout' in r for r in index.values())
    return string_keys(index)

def string_keys(index):
    return {str(k): v for k,v in index.items()}

if __name__=='__main__':
    root = Path(sys.argv[1])
    start,end,workers = map(int,sys.argv[2:])
    assert 0<=start<end<=3 and workers>0
    Path('records').mkdir(exist_ok=True)
    for i in range(start,end):
        before = time.process_time()
        rows = traces(root) if i==2 else extract(root,('unl.csv','scheduling.csv')[i])
        assert content_digest(rows)==CONTENT[i]
        rec = dict(i=i,rows=rows,cpu_s=time.process_time()-before)
        data = json.dumps(rec,separators=(',',':'))
        with open(f'records/{i}.json','x') as f:
            f.write(data+'\n')
        print('P3PUBLIC',i,len(rows),rec['cpu_s'],CONTENT[i],hashlib.sha256((data+'\n').encode()).hexdigest(),flush=True)
