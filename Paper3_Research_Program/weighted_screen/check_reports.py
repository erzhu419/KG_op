"""Reconcile the compact records and independently construct the reverse witnesses."""
from pathlib import Path
import csv,json
from collections import Counter
if not __debug__:
    raise RuntimeError('Validation requires assertions')
base=Path(__file__).parent
with (base/'04_classical.csv').open() as infile:
    raw=list(csv.DictReader(infile))
r=[x for x in raw if x['grid']=='article']
supp=[x for x in raw if x['grid']=='supplement']
assert len(r)==320 and len(supp)==160
assert len({(x['n'],x['d'],x['i']) for x in raw})==480
assert sum(int(x['reports']) for x in r)==1280
for group in (r,supp):
    for x in group:
        assert len(set(x[key] for key in ['FH','DP_Heuristic','CAH','SA'] if x[key]))==1
        assert x['weight_flags']=='0'
assert all(int(x['range_violations'])==0 for x in r)
assert all(int(x['range_violations'])==(0 if int(x['n'])==90 else int(x['reports'])) for x in supp)
assert sum(int(x['range_violations']) for x in supp)==390
assert sum(int(x['reports']) for x in supp)==550
assert Counter(json.loads((base/'05_source_hashes.json').read_text())['missing'].values())=={'absent':7,'empty':2}
for key,m0 in [('minimum6',6),('minimum15',15),('all_n',None)]:
    count=upper=both=0
    for x in r:
        n,t,b=map(int,[x['n'],x['count_max'],x['FH']])
        m=m0 or n
        assert 10*t<=b
        a=max(0,m+t-n)
        if a>=6:
            count+=1
        if a>=6 or b>=300:
            upper+=1
        label = ('single_item_bound' if b>=300 else 'six_selected' if a>=6 else
                 'exchange' if t+4*a>=30 else 'undecided')
        assert x[key]==label
        if x[key]!='undecided':
            assert a>=6 or b>=300 or 10*(t-a)>=50*(6-a)
            both+=1
            continue
        # Countermodel at the (n,b,t) level, not the actual underlying weights.
        assert 0<=a<6
        budget=min(40*a,b-10*t)
        inner=[]
        for _ in range(a):
            use=min(40,budget)
            inner.append(10+use)
            budget-=use
        assert budget==0 and t-a<=n-m
        assert sum(inner)+10*(t-a)<=b
        assert sum(sorted(inner+[50]*(m-a))[:6])>b
    print(key,count,upper,both)
    assert (count,upper,both)=={'minimum6':(1,250,250),'minimum15':(128,255,260),'all_n':(317,317,317)}[key]
cross=json.loads((base/'06_crosswalk.json').read_text())
for alg in ('FH','DP_Heuristic'):
    arm=[x for x in cross if x['algorithm']==alg]
    assert all(x['available']-x['matches']==len(x['unmatched']) for x in arm)
    print(alg,sum(x['matches'] for x in arm),sum(x['available'] for x in arm))
