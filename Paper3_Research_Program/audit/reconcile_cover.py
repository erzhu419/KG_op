"""Verify compact accounting only. Usage: python3 reconcile_cover.py [scheduler_log_directory]."""
import json,hashlib,pathlib,sys,re
if not __debug__:
    raise RuntimeError("Do not disable checks")
base=pathlib.Path(__file__).resolve().parent
text=(base/'03_submission.log').read_text()
plan=json.JSONDecoder().raw_decode(text.lstrip())[0]['plan']
ids=re.findall(r'^submitted (t\d+) .*vram=0MB',text,re.M)
assert len(ids)==len(plan)==4 and len(set(ids))==4
assert '4 done, 0 failed, 0 cancelled' in (base/'04_wait.log').read_text()
prior=(base.parent/'batch_028_complete_contact_external/05_receipts.jsonl').read_bytes()
assert hashlib.sha256(prior).hexdigest()=='bd6472853d9a475cb6b4e2e4e22cb152373a8c26f985a4746297b2109a1f709b'
saved=base/'05_receipts.jsonl'
if len(sys.argv)>1:
    lines=[]
    for j,p in zip(ids,plan):
        assert p['node'] in [f'node00{k}' for k in range(1,7)]
        assert p['items']==p['end']-p['start'] and p['workers']<=p['available_cores']
        x=pathlib.Path(sys.argv[1],j+'.c').read_text().splitlines()
        assert x[-1]=='DONE check_cover {start} {end} verified {items}'.format(**p)
        lines+=x[-1-p['items']:-1]
    saved.write_text('\n'.join(lines)+'\n')
rows=list(map(json.loads,saved.read_text().splitlines()))
assert len(rows)==8
sums=[0]*3
for k,(r,line) in enumerate(zip(rows,prior.splitlines(keepends=True))):
    a=json.loads(line)
    assert r['receipt_sha256']==hashlib.sha256(line).hexdigest()
    assert r['index']==a['index']==k and r['verified']
    assert all(r[j]==a[j] for j in ['proof_sha256','case','matching'])
    assert r['rounded_excess']==r['C']['excess']+r['D']['excess']
    assert (r['C']['partial']+r['D']['partial']==0)==r['equality_by_cover']
    x=a['unit']-a['slices']
    lo,hi=[r[j]-a['matching'] for j in ('whole_lower','whole_upper')]
    assert r['direct_gain']==lo and hi==min(r['rounded_excess'],x,a['left']-r['matching'])
    assert 0<=lo<=hi<=x
    sums=[b+c for b,c in zip(sums,[x,lo,hi])]
    print(a['case'],'gain',x,'unit component',lo,hi,'partial',r['C']['partial'],r['D']['partial'])
assert sums[0]==485
print('sum, lower, upper',sums,'worker cpu',sum(r['cpu_s'] for r in rows))
