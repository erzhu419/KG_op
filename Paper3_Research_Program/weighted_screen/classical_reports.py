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
            for n in paper+extra:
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
rows=[]
for (n,d,i),r in sorted(records.items()):
    assert set(r)==set(families) or (n in extra and set(r)==set(families[:3]))
    caps = [v[0] for v in r.values()]
    weights = [v[1] for v in r.values()]
    consistent = len(set(caps))==1 and min(caps)>=70 and max(caps)<=50*n
    eligible = ('unknown' if not consistent else
                'excluded' if caps[0]>=6*50 else 'undecided')
    # Exclusions from Section 6 of G-2024-50 apply only to the article grid.
    if n not in paper:
        eligible='out_of_scope'
    def support(m):
        if not consistent or n not in paper:return eligible
        b=caps[0]
        if b>=300:return 'single_item_bound'
        t = max(f[2] for f in r.values())
        a=max(0,t+m-n)
        if a>=6:return 'six_selected'
        if t+4*a>=30:return 'exchange'
        return 'undecided'
    rows.append(dict(n=n,d=d,i=i,grid='article' if n in paper else 'supplement',
                     reports=len(r),**{alg:r[alg][0] if alg in r else None for alg in families},
                     weight_flags=sum(w>b or w<0 for b,w,k,_ in r.values()),
                     count_min=min(k for b,w,k,_ in r.values()),count_max=max(k for b,w,k,_ in r.values()),
                     range_violations=sum(not (10*k<=w<=50*k) for b,w,k,_ in r.values()),
                     count_only15=int(max(f[2] for f in r.values())+15-n>=6),
                     count_only_all=int(max(f[2] for f in r.values())>=6),
                     cap_test=eligible,minimum6=support(6),minimum15=support(15),all_n=support(n)))
assert len(rows)==480 and len(hashes)+len(missing)==192
with Path('04_classical.csv').open('w',newline='') as out:
    writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
Path('05_source_hashes.json').write_text(json.dumps(dict(archive=fingerprint, reports=hashes,missing=missing),indent=2)+'\n')
print('reports',len(hashes),'missing',len(missing))
for n in paper+extra:
    X=[row for row in rows if row['n']==n]
    assert len(X)==40
    print(n,*[sum(row['cap_test']==v for row in X) for v in ['excluded','undecided','unknown','out_of_scope']],
          sum(row['weight_flags'] for row in X))
for lane in ('article','supplement'):
    X=[row for row in rows if row['grid']==lane]
    print(lane,len(X),[sum(row['cap_test']==v for row in X)
                       for v in ['excluded','undecided','unknown','out_of_scope']])
from collections import Counter
for sample in [paper,(80,),extra]:
    panel = [x for x in rows if x['n'] in sample]
    print(sample, 'reports',sum(x['reports'] for x in panel),
          'range contradictions',sum(x['range_violations'] for x in panel))
    for k in ('minimum6','minimum15','all_n'):
        print(k,Counter(x[k] for x in panel))
assert not any(row['range_violations'] or row['weight_flags'] for row in rows if row['grid']=='article')

if len(sys.argv)>2:
    # Crosswalk using numeric rows (n,d,id, DP cubic, FH) transcribed from Tables 7-10.
    panel=json.loads(Path(sys.argv[2]).read_text())
    assert len(panel)==160 and {(n,d,i) for n,d,i,*_ in panel}=={key for key in records if key[0] in extra}
    cross=[]
    for n in extra:
        selected=[x for x in panel if x[0]==n]
        for position,algorithm in [(3,'DP_Heuristic'),(4,'FH')]:
            valid=[v for v in selected if algorithm in records[tuple(v[:3])]]
            diff=[(v[1],v[2]) for v in valid if v[position]!=records[tuple(v[:3])][algorithm][3]]
            cross.append(dict(n=n,algorithm=algorithm,available=len(valid),matches=len(valid)-len(diff),
                              unmatched=diff))
    Path('06_crosswalk.json').write_text(json.dumps(cross,indent=2)+'\n')
    print([(x['n'],x['algorithm'],x['available'],x['matches']) for x in cross])
