"""Freeze one proof diagnostic only. No proposed candidates or replacement cases."""
from hashlib import sha256
import json
import re

MODES = ('native','ordered','conditional')
KEYS = tuple(f'{d}_80_{i}' for d in (25,50,75,100) for i in (1,2))
SLOTS = tuple((key, mode) for key in KEYS for mode in MODES)
SOURCES = (
    'ordered/bracket.py','ordered/order_bounds.py','ordered/ordered_control.py',
    'ordered/reduced.py','ordered/warm.py',
    'products/covers.py','products/native.py','products/stats.py',
    'diagnostic/protocol.md','diagnostic/guard.py','diagnostic/identity.py',
    'diagnostic/worker.py','diagnostic/driver.py','diagnostic/audit_results.py',
    'diagnostic/reconcile.py','diagnostic/preflight.py',
    'diagnostic/test_wiring.py','diagnostic/test_audit_results.py',
    'diagnostic/test_guard.py','diagnostic/test_ordered_boundary.py',
    'products/test_native.py','products/test_covers.py','products/test_stats.py',
    'ordered/test_order_bounds.py','ordered/test_ordered_control.py',
    'ordered/test_reduced.py','ordered/test_warm.py',
)
SEAL = '7db342e96129558e08632285d78b3416cf25491e7a244ddaff15a01b93da607b'


def check(valid, message):
    if not valid:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def fingerprint(d):
    return type(d) is str and re.fullmatch('[0-9a-f]{64}', d) is not None


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',',':'))+'\n').encode()


def read(blob):
    obj = json.loads(blob)
    check(encode(obj)==blob, 'not a canonical record')
    return obj


def slot_id(i):
    check(type(i) is int and 0<=i<len(SLOTS), 'wrong slot')
    key,mode = SLOTS[i]
    return f'{i:02d}_{key}_{mode}'


def verify(manifest):
    check(set(manifest)=={'commit','code','cases','seal','cpu','slots','format'}, 'schema')
    check(manifest['format']=='classical-proof-v1' and manifest['seal']==SEAL, 'source seal')
    check(re.fullmatch('[0-9a-f]{40}',manifest['commit']), 'source commit')
    check(type(manifest['cpu']) is int and manifest['cpu']==30, 'CPU ceiling')
    check(manifest['slots']==[slot_id(i) for i in range(len(SLOTS))], 'frozen order')
    for name,keys in (('code',SOURCES),('cases',KEYS)):
        d = manifest[name]
        check(set(d)==set(keys) and all(map(fingerprint,d.values())),name+' inventory')
    check(len(set(manifest['cases'].values()))==len(KEYS), 'duplicate case')


def load(root, expected):
    data = (root/'manifest.json').read_bytes()
    check(digest(data)==expected,'wrong manifest')
    m = read(data)
    verify(m)
    for source,h in m['code'].items():
        check(digest((root/source).read_bytes())==h, 'source mismatch '+source)
    return m


def freeze(root, commit, joined):
    """Call only after independent verification of the trusted R38 export."""
    check(digest(joined)==JOIN,'untrusted join')
    j = json.loads(joined)
    check(j['ok'] is True and j['cases']==12 and j['checks']==48 and j['seal_sha256']==SEAL,
          'input barrier')
    rows = {f"{r['d']}_{r['n']}_{r['i']}":r for r in j['rows']}
    check(len(rows)==len(j['rows'])==12,'receipt roster')
    cases = {key:j['canonical_sha256'][key] for key in KEYS}
    for key,h in cases.items():
        r = rows[key]
        check(r['ok'] is True and r['output_sha256']==h and r['seal_sha256']==SEAL,
              'input hash disagreement')
    manifest = dict(commit=commit, code={p:digest((root/p).read_bytes()) for p in SOURCES},
                    cases=cases, seal=SEAL, cpu=30, format='classical-proof-v1',
                    slots=[slot_id(i) for i in range(len(SLOTS))])
    verify(manifest)
    return encode(manifest)


VERSIONS = dict(numpy='2.2.6',scipy='1.15.2',highs='1.15.1',pyscipopt='6.2.1',
                python=[3,10,22],scip=[10,0,3])
JOIN = '4a78ec914ce0ff4e59f86822038893963da43e74b53a23a0f9a260c6bdb5e61d'
