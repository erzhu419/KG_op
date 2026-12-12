"""Audit the compact published results, without solving or opening raw tensors."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import io
import lzma
import re
import sys
import tarfile

if not __debug__:
    raise RuntimeError('Checks require assertions')
archive = Path(sys.argv[1])
fingerprint = sha256(archive.read_bytes()).hexdigest()
assert fingerprint == '16584b2a8eaf5c909223ae18279ac85e35ba1f7b69dca0011361a1429b33b157'
paper = (20,25,30,40,50,60,70,80)
extra = (90,120,150,200)
families = ('FH','CAH','SA','DP_Heuristic')
densities = (25,50,75,100)
records = {}
hashes = {}
missing = {}
# The first version repeatedly sought backwards in the small results xz.
# Only the locked 779104-byte report bundle, never an instance archive.
with tarfile.open(fileobj=io.BytesIO(lzma.decompress(archive.read_bytes())), mode="r:") as f:
    names = set(f.getnames())
    for family in families:
        for d in densities:
            for n in paper:
                basename = (f'Alpha_0_Result_{n}_DP_Cubic.txt' if family == families[-1]
                            else f'results_{n}.txt')
                name = f'All_Results/Results_{family}_CI/{d}/'+basename
                if name not in names or f.getmember(name).size==0:
                    assert family=='DP_Heuristic' and n in extra, name
                    missing[name]='absent' if name not in names else 'empty'
                    continue
                body = f.extractfile(name).read()
                hashes[name] = sha256(body).hexdigest()
                entries = re.findall(r'Instance\s+(\d+), n=(\d+) objects(.*?)(?=Instance\s+\d+,|\Z)',
                                     body.decode(), re.S)
                assert [int(e[0]) for e in entries]==list(range(1,11)), (name,len(entries))
                for i,size,entry in entries:
                    key=(n,d,int(i))
                    assert int(size)==n
                    fields = []
                    for label in [r'Capacity(?: b)?',r'Selected objects total weight']:
                        value = re.findall(label+r'[ \t]*=[ \t]*(\d+)[ \t]*\r?$',entry,flags=re.M)
                        assert len(value)==1,(name,i,label,value)
                        fields.append(int(value[0]))
                    bit_row=re.findall(r'(?:Best Optimal Solution [^:\n]+:|Heuristic Optimal Solution x_heuristic:) *([01 ]+)',entry)
                    assert len(bit_row)==1, (name,i,entry[:320])
                    bits=bit_row[0].strip().split()
                    assert len(bits)==n and set(bits)<={'0','1'},(name,i,len(bits))
                    fields.append(bits.count('1'))
                    val=re.findall(r'(?:Best Cost = |f\(k\*,r\*\)=)([0-9.]+)',entry) if family in ('DP_Heuristic','FH') else []
                    if family in ('DP_Heuristic','FH'):
                        assert len(val)==1 and float(val[0]).is_integer()
                    fields.append(int(float(val[0])) if val else None)
                    assert family not in records.setdefault(key,{})
                    records[key][family]=fields

# Parser kept as in R24, article grid alone. New calculation below.
from collections import Counter
root=Path(__file__).resolve().parent
prev=root.parent/'batch_024_independent_review'
compact=(prev/'04_classical.csv').read_bytes()
assert sha256(compact).hexdigest()=='0e7081789b1c06741e94c7e4ec0f97fe810b15e848cb567f466ae5de8c310acb'
prior={(int(x['n']),int(x['d']),int(x['i'])):x
       for x in csv.DictReader(io.StringIO(compact.decode())) if x['grid']=='article'}
hash_prev=json.loads((prev/'05_source_hashes.json').read_bytes())['reports']
assert len(hashes)==128 and all(hash_prev[k]==h for k,h in hashes.items())
assert len(prior)==320 and records.keys()==prior.keys()
def guarantee(n,b,m,t,w):
    a=max(0,t+m-n)
    return min(m,max(b//50, a+(b-w+10*(t-a))//50))
def label(n,b,m,t):
    if b>=300:return 'single_item_bound'
    a=max(0,t+m-n)
    if a>=6:return 'six_selected'
    if t+4*a>=30:return 'exchange'
    return 'undecided'
totals=Counter()
expanded=[]
for k,pr in sorted(prior.items()):
    n,d,i=k
    b=int(pr['FH'])
    obs=list(records[k].values())
    assert len(obs)==4 and all(c==b and 10*t<=w<=min(b,50*t) for c,w,t,_ in obs)
    lo,hi=min(x[2] for x in obs),max(x[2] for x in obs)
    assert (lo,hi)==tuple(map(int,(pr['count_min'],pr['count_max'])))
    row=dict(n=n,d=d,i=i,b=b)
    for tag,m in [('minimum6',6),('minimum15',15),('all_n',n)]:
        assert pr[tag]==label(n,b,m,hi)
        old=guarantee(n,b,m,hi,b)
        full=max(guarantee(n,b,m,t,w) for _,w,t,_ in obs)
        assert (old>=6)==(pr[tag]!='undecided') and full>=old
        for q in sorted(set((6,m))):
            cols=[b>=50*q,old>=q,full>=q]
            key=f'{tag}__{q}'
            if m==n and q==n:continue
            for suffix,v in zip(('cap','count','total'),cols):
                totals[key+'__'+suffix]+=v
            if cols[2] and not cols[1]:print('new W',key,*k)
        row[tag+'_count']=old
        row[tag+'_total']=full
    expanded.append(row)
assert totals['minimum15__6__count']==260 and totals['minimum15__15__count']==137
print('keys',len(expanded),'reports',len(expanded)*4)
print('max single-report guarantee on 15 items increased',sum(x['minimum15_total']>x['minimum15_count'] for x in expanded))
print(json.dumps(totals,indent=2,sort_keys=True))
with (root/'03_guarantees.csv').open('w') as stream:
    w=csv.DictWriter(stream,fieldnames=expanded[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(expanded)
