"""Offline reconciliation of compact evidence. No scientific runs are launched."""
from pathlib import Path
import hashlib
import json
import statistics
import math

if not __debug__:
    raise RuntimeError("Validation requires assertions")
base=Path(__file__).resolve().parent
def read(name):
    return (base/name).read_text()
snapshot=json.loads(read("02_snapshot.json"))
gate=json.loads(read("01_pilot_gate.json"))
assert gate["allowed"] and gate["has_head_tier1_audit"]
assert gate['gate_ledger_sha256']==snapshot['gate_ledger_sha256']
docs=json.JSONDecoder().raw_decode(read("03_submission.log").lstrip())[0]
assert docs["total_items"]==docs["logical_items"]==8
assignment={}
for item in docs["plan"]:
    assert item["node"] in snapshot["nodes"] and item["cwd"]==snapshot["cwd"]
    assert 1<=item["workers"]<=min(item["items"],item["available_cores"])
    assert item["end"]-item["start"]==item["items"]
    assert item['signature']==snapshot['signature'].format(shard_index=item['shard_index'],node=item['node'])
    for i in range(item["start"],item["end"]):
        assert i not in assignment
        assignment[i]=item['node']
assert sorted(assignment)==list(range(8))
keys=[(500,6,1345,1350,2035),(500,8,1328,1208,2212),(500,38,1448,1398,2575),
      (1000,2,2515,2518,5479),(1000,9,2418,2414,4231),(1000,10,2482,2441,3702),
      (1000,35,2568,2563,4737),(1000,68,2536,2550,4688)]
hashes={name:h for h,name in (row.split() for row in read('06_proofs.sha256').splitlines())}
assert len(hashes)==16
rows=read("05_receipts.jsonl").splitlines(keepends=True)
assert len(rows)==8
results={}
for line in rows:
    r=json.loads(line)
    i=r['index']
    assert i in assignment and i not in results
    prefix=f'output/case{i}/'
    assert hashes[prefix+'result.json']==hashlib.sha256(line.encode()).hexdigest()
    assert hashes[prefix+'proof.json']==r['proof_sha256']
    assert r['ok'] and r['rc']==0 and r['verified']
    assert r['host'].split('.')[0]==assignment[i] and r['hashes']==snapshot['hashes']
    n,k,pub,other,ub=keys[i]
    assert (r['case'],r['size'],r['published'],r['other'],r['ub'])==(f'UBO{n}-{k}',n,pub,other,ub)
    assert 0<=r['cpu']<=30 and 0<=r['wall']<=45
    val=r['left']+r['right']
    assert r['left']==r['slices'] and r['matching']<=min(r['left'],r['right'])
    assert r['unit']==val-r['matching'] and r['scale']==1000000
    assert r['raw_bound']==val-r['raw_price']//r['scale']
    assert r['base']==max(pub,other,r['unit'],r['critical_path'],r['slices'],
                           *r['windows'],*r['resource'],*r['lag_clique'])
    assert r['contact']==max(r['raw_bound'],r['unit'])
    assert r['contact_delta']==r['contact']-r['base'] and r['raw_delta']==r['raw_bound']-r['base']
    assert r['increment']==max(0,r['contact_delta']) and r['result']==max(r['contact'],r['base'])<=ub
    assert r['den']>=r['scale'] and r['primal']>=0
    assert r['primal']*r['scale']<=r['den']*min(r['raw_price'],r['matching']*r['scale'])
    assert r['lp_ceiling']==val-r['primal']//r['den']>=r['contact']
    results[i]=r
report=[]
for i in range(8):
    r=results[i]
    report.append([r['case'],r['published'],r['other'],r['slices'],r['unit'],r['base'],
                   r['raw_bound'],r['contact'],r['contact_delta'],r['lp_ceiling'],r['lp']['status']])
print(*report,sep='\n')
ds=[r['contact_delta'] for r in results.values()]
wins=[r for r in results.values() if r['contact_delta']>0]
median=statistics.median(ds)
complete=all(r['lp']['complete'] and r['lp']['all_columns'] and r['lp']['status'] in ('empty','optimal') and not r['lp']['timed_out'] for r in results.values())
total=math.fsum(r['cpu'] for r in results.values())
obj=dict(columns='case table4 table3 slices unit baseline raw contact signed_delta ceiling lp'.split(),
         report=report,all_complete=complete,median=median,positive=len(wins),ties=ds.count(0),
         negative=sum(d<0 for d in ds),sum_signed=sum(ds),sum_unit_gain=sum(r['unit']-r['slices'] for r in results.values()),
         sizes=sorted({r['size'] for r in wins}),cpu=total,wall_sum=math.fsum(r['wall'] for r in results.values()),
         projection_excludes_gain=sum(r['lp_ceiling']<=r['base'] for r in results.values()),
         passed=complete and median>0 and {r['size'] for r in wins}=={500,1000})
print({k:v for k,v in obj.items() if k not in ('report','columns')})
(base/'07_reconciled.json').write_text(json.dumps(obj,indent=2)+'\n')


terminal = json.loads(read('08_terminal.json'))
assert len(terminal)==len(docs["plan"])==4
assert {e['signature'] for e in terminal}=={x['signature'] for x in docs['plan']}
assert all(e['status']=='done' and e['gpu_idx'] is None and e['est_vram_mb']==0 for e in terminal)
for e in terminal:
    assert e['node']==next(p['node'] for p in docs['plan'] if p['signature']==e['signature'])
    assert e['submitted_at']<=e['started_at']<=e['finished_at']
    assert 'submitted '+e['id']+' ' in read('03_submission.log')
assert sum(r['unit']-max(r['other'],r['published']) for r in results.values())==1576
assert all(r['raw_price']==r['scale']*r['matching'] for r in results.values())
assert all(0<=r['matching']*r['den']-r['primal']<r['den']/1000 for r in results.values())
assert sum(r['lp']['columns'] for r in results.values())==sum(r['lp']['total_columns'] for r in results.values())
print('Terminal states, pair price totals and full models reconciled.')
