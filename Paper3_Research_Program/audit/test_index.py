"""Small contract checks without access to the trajectories."""
from public_records import index_rows, content_digest, CONTENT, string_keys
import json, sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions required")

data=Path(sys.argv[1]).read_bytes()
rows=index_rows(data)
assert len(rows)==32
assert content_digest(string_keys({int(k):v for k,v in rows.items()}))==CONTENT[2]
assert content_digest(rows)==CONTENT[2]
rec=json.loads(data)
rec['cpu_s']=rec['cpu_s']+1.0
rec['rows']=dict(reversed(list(rec['rows'].items())))
for key_sort in (False,True):
    other=index_rows(json.dumps(rec,sort_keys=key_sort,indent=1))
    assert list(other.items())==list(rows.items())
    assert list(other)==sorted(rows,key=int)
for wrong in ('index','key','row'):
    clone=json.loads(data)
    if wrong=='index':
        clone['i']=0
    if wrong=='key':
        clone['rows'].pop('181')
    if wrong=='row':
        clone['rows']['181']['stderr'][1]='0'*64
    try:
        index_rows(json.dumps(clone))
    except AssertionError:
        pass
    else:
        raise AssertionError(wrong)
print('Allowed different CPU, key order, formatting. Rejected mismatched stage, omissions and digest changes.')

if len(sys.argv)==3:
    from public_records import CUTS
    expected=json.loads(Path(sys.argv[2]).read_bytes())['results']
    assert len(expected)==145 and content_digest(expected)==CUTS
    assert all(r[1]=='stderr' for r in expected[:80])
    assert list(rows)==sorted(rows,key=lambda k:rows[k]['line'])
    original=json.loads(data)
    keys=list(rows)
    i,j=keys.index('181'),keys.index('336')
    keys[i],keys[j]=keys[j],keys[i]
    for order in (list(rows), keys, sorted(rows), list(reversed(rows))):
        original['rows']={k:rows[k] for k in order}
        index=index_rows(json.dumps(original))
        replay=[r for k in index for r in expected[:80] if r[2]==k]+expected[80:]
        assert replay==expected and content_digest(replay)==CUTS
    print('Matched all 144 rows and the case hashes under four input permutations.')
