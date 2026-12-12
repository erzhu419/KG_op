"""Check new public lifting rows on original DZN demands. No solve or generation."""
import csv, hashlib, json, re, sys, time
from pathlib import Path
from zipfile import ZipFile
from public_records import index_rows, content_digest, CUTS

if not __debug__:
    raise RuntimeError('Assertions required')

def sha(data):
    return hashlib.sha256(data).hexdigest()

def instance(z, key):
    n,k = map(int,key[3:].split('-'))
    base = f'cumulative-lifting-checker-master/instances/testset_ubo{n}_converted/psp{k}'
    files = [p for p in z.namelist() if p.casefold()==base+'.dzn']
    assert len(files)==1
    data = z.read(files[0])
    entries = [s.strip().split('=',1) for s in data.decode().split(';') if s.strip()]
    raw = {k.strip(): v.strip() for k,v in entries}
    def array(name):
        v = raw[name]
        assert re.fullmatch(r'\[[\s\d|,\-]+\]',v)
        return list(map(int,re.findall(r'-?\d+',v)))
    dur,cap,rr = map(array,['dur','rcap','rr'])
    assert len(dur)==n+2==int(raw['n_tasks']) and min(dur)>=0
    assert len(cap)==5==int(raw['n_res']) and len(rr)==5*(n+2)
    dem = [rr[i::n+2] for i in range(n+2)]
    assert all(0<=a<=b for row in dem for a,b in zip(row,cap))
    return dur,cap,dem,sha(data)

def validate(inputs,terms,rhs):
    dur,cap,dem,digest = inputs
    assert type(rhs) is int and rhs>0 and terms and len({i for w,i in terms})==len(terms)
    assert all(type(i) is type(w) is int and 0<w<=rhs and 0<=i<len(dur) for w,i in terms)
    volume = sum(dur[i]*w for w,i in terms)
    examined = 0
    def visit(start,rem,load):
        nonlocal examined
        for j in range(start,len(terms)):
            w,i = terms[j]
            examined += 1
            if any(x>y for x,y in zip(dem[i],rem)):
                continue
            assert load+w<=rhs, ('resource-feasible violation',j,load+w,rhs)
            visit(j+1,[y-x for x,y in zip(dem[i],rem)],load+w)
    visit(0,cap,0)
    return [(volume+rhs-1)//rhs,len(terms),rhs,volume,examined]

def rows(index,logs,root,z):
    cases = {x['case']:instance(z,x['case']) for x in index.values() if x['program']=='pumpkin-lb'}
    assert len(cases)==16
    target = {('testset_ubo'+k[3:].split('-')[0]+'_converted','psp'+k.split('-')[1]+'.dzn'):k for k in cases}
    for run,info in index.items():
        key = info['case']
        data = (logs/(run+'.err')).read_bytes()
        assert sha(data)==info['stderr'][1]
        if info['program']=='unl':
            assert not data
            continue
        assert info['program']=='pumpkin-lb' and info['exit']=='0'
        lines = data.decode().splitlines()
        emitted = 0
        for i,s in enumerate(lines):
            if 'lifting:run_lifting:259 - ' not in s:
                continue
            lhs,rhs = s.split(' - ',1)[1].split(' ≤ ')
            assert re.fullmatch(r'\d+\*\[\d+\]( \+ \d+\*\[\d+\])*',lhs)
            terms = [[int(a),int(b)] for a,b in re.findall(r'(\d+)\*\[(\d+)\]',lhs)]
            out = validate(cases[key],terms,int(rhs))
            ann = float(lines[i+1].split('Elastic lower bound: ')[1])
            yield [key,'stderr',run,i+1,*out,ann]
            emitted += 1
        assert emitted==sum('Elastic lower bound: ' in s for s in lines)
    path=root/'scheduling-cuts.csv'
    assert hashlib.md5(path.read_bytes()).hexdigest()=='21c1d875bb3e3b525a0af96ff379049a'
    with path.open() as f:
        it=csv.DictReader(f)
        for r in it:
            key=target.get((r['collection'].casefold(),r['instance'].casefold()))
            if key and r['problem'].casefold()=='rcpsp-max':
                if not r['best_lhs'] or r['best_lhs']=='[]':
                    yield [key,'empty','',it.line_num]
                    continue
                out=validate(cases[key],json.loads(r['best_lhs']),int(r['best_rhs']))
                yield [key,'cuts',r['solver']+'-'+r['search_direction'],it.line_num,*out,r['elastic_lower_bound']]
    yield ['hashes',{k:v[3] for k,v in cases.items()}]

if __name__=='__main__':
    before=time.process_time()
    root,logs,archive=map(Path,sys.argv[1:4])
    assert list(map(int,sys.argv[4:]))==[0,1,1]
    assert sha(archive.read_bytes())=='dfca470d6fcb6190beee944a1fc2dee0822755cc587399c270201ae9afe82159'
    idx=(logs/'2.json').read_bytes()
    index=index_rows(idx)
    with ZipFile(archive) as z:
        result=list(rows(index,logs,root,z))
    assert content_digest(result)==CUTS
    elapsed=time.process_time()-before
    data=(json.dumps(dict(cpu_s=elapsed,results=result),separators=(',',':'))+'\n').encode()
    with open('verification.json','xb') as f:
        f.write(data)
    print('P3PUBLIC cuts',len(result)-1,elapsed,CUTS,sha(data),flush=True)
