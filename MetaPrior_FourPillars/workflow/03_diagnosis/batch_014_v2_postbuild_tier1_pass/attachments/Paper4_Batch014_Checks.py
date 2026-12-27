"""Paper 4 Batch 014. Offline reviewer arithmetic only, Python 3.10+.

Run: python Paper4_Batch014_Checks.py /path/to/batch_014_v2_postbuild_tier1_pass
Can also pass the repo root at 67449e3ddb1935149ead2b92e6742bdb0af694a8.
Reads three named aggregate reports only. No simulator, raw rows or network.
The OOF and dev subgroup means are transcribed from the rounded Markdown
dossier. Their post-hoc arithmetic is not a replay of a strategy or a test.
"""
from collections import Counter
from datetime import date
from hashlib import sha1
from math import sqrt, isclose
from pathlib import Path
from statistics import mean, median
import json
import sys

folder = Path(sys.argv[1] if len(sys.argv)>1 else '.')
if (folder / 'MetaPrior_FourPillars').is_dir():
    folder /= 'MetaPrior_FourPillars/workflow/03_diagnosis/batch_014_v2_postbuild_tier1_pass'

def read_file(name, pin):
    raw = (folder/name).read_bytes().replace(b'\r\n', b'\n')
    blob = sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    if blob != pin:
        raise ValueError('Input differs from pinned report: '+name)
    return json.loads(raw)

def verify(condition):
    if not condition:
        raise ValueError('Numerical audit check failed')

e = read_file('ems_g0_official_v3.json','95ff54b8d9d605b0e651fbbf19e87460bdef2685')
h = read_file('hedging_g0_f04b5d9b.json','b2ea54bf9d8ea0719dfff091d3bcbee565c1256b')
f = read_file('hedging_futility16.json','0513efd446a49ee520e3e92d6e64084cee76db5a')
verify(not e['passed'] and e['recommend_futility'] and e['fleet']==264)
verify(h['passed'] and all(h['checks'].values()) and len(h['checks'])==7)
verify(f['stop_for_futility'] and f['replays']==16)

print('EMS registered fleet, calibration relative errors',e['fleet'], e['calibration']['relative_errors'])
erows=e['source_headroom']
print('EMS origin weekdays', [date.fromisoformat(r['origin']).strftime('%a') for r in erows])
print('EMS conservative seconds', mean(r['g_minus'] for r in erows))
for scope in ['all','proxy_neighborhood']:
    for statistic in ['spearman','precision_at_quartile']:
        print('EMS mutual aid', scope,statistic, {key:round(mean(
            r['ranking_controls']['results']['mutual_aid'][key][scope]['cvar'][statistic]
            for r in erows),6) for key in ['physical','main_effects','rewired']})

cases=h['cases']
threshold=h['manifest']['trailing_vol_q75']
G=lambda c:c['held_out']['conservative_bp']
verify(len(cases)==24 and isclose(mean(map(G,cases)),h['summary']['mean_conservative_headroom_bp']))
print('Source partial-search candidates', min(c['candidates'] for c in cases),max(c['candidates'] for c in cases))
print('Source conservative gain mean, median, positive count', mean(map(G,cases)),median(map(G,cases)),sum(G(c)>0 for c in cases))
print('Source positive winner IDs and gains',[(c['origin'],c['winner'],round(G(c),3)) for c in cases if G(c)>0])
print('Trailing volatility cutoff',threshold)
for high in [True,False]:
    vals=[G(c) for c in cases if (c['trailing_vol']>=threshold)==high]
    print('High regime?',high,'n',len(vals),'mean bp',mean(vals))
deletions={}
for year in range(1999,2011):
    deletions[year]=round(mean(G(c) for c in cases if int(c['origin'][:4])!=year),6)
print('Source leave-one-year-out means bp',deletions)
print('Source excluding 2009 and 2010',mean(G(c) for c in cases if c['origin'][:4]<'2009'))
print('Basket sizes',list(map(len,h['manifest']['baskets'])))
ranks=[c['menu']['effective_rank'] for c in cases]
print('Source reference-scaled effective rank min median max',min(ranks),median(ranks),max(ranks))
v=h['validation']['held_forward_1999_2000']['by_block_mean']['10']
print('10-session calibration relative errors', v['relative_error'])
sim=v['simulated']['loss_q95_60d']
print('60-day unhedged q95 simulated and observed',sim,sim+v['observed_minus_simulated']['loss_q95_60d'])

counts={}
for key,cell in f['upper_99'].items():
    counts.setdefault(key.split('/')[0],Counter())[
        'undefined' if cell['bound_bp'] is None else 'below' if cell['bound_bp']<cell['margin_bp'] else 'other']+=1
for k,t in counts.items(): print(k,dict(t))
u=sum((v for k,v in counts.items() if not k.startswith('timed_')),Counter())
total=sum(counts.values(),Counter())
verify(u==Counter(below=45,other=29))
verify(total==Counter(below=108,other=36,undefined=16))
print('Untimed, all cells',dict(u),dict(total))
for access in ['delayed','advance_H64','advance_H4']:
    for b in [128,256]:
        key=f'{access}/{b}/cold'
        print(key,f['upper_99'][key])

print('Illustrative null calculations')
print('Expected distinct support counts', [78*(1-(1-4/78)**n) for n in (16,8)])
print('At 16 sites/half, 24 tasks, null SD of mean product, equal weights and iid Gaussian r=8',
      1/(16*sqrt(24)),4.5/(57*sqrt(24)))
print('Squared CV and heuristic projection scale',.1182**2,.1182**2*.52)

print('Post-hoc diagnostics from rounded Markdown inputs, ordinary bp only')
for q in [.25,1/7]:
    b1=q*55.51-(1-q)*2.41
    es=q*55.23-(1-q)*5.57
    print('high weight',q,'B1, ES, delta, B1 high-only, ES high-only, gated delta',
          b1,es,b1-es,q*55.51,q*55.23,q*(55.51-55.23))
    print('128 B1 and high-only cold',q*14.35-(1-q)*1.79,q*40.06)
verify(isclose(.25*55.51-.75*2.41,12.07))
print('B1-B5 at 128 and 256, different z',2.25-4.39,12.07-2.13)
print('Delayed DEV high-only cold, else nominal, B128 and B256',50.94/7,83.90/7)
print('B256 high-only cold, else neighbor',83.90/7+.35*6/7)
print('B256 always H4 cold, reconstructed total',(123.96+6*9.28)/7)
print('PASS. Pinned summary arithmetic only.')
