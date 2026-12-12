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
assert index_rows(json.dumps(rec,sort_keys=True,indent=1))==rows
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
