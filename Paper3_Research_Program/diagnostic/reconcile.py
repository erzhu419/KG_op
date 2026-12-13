"""Join independently returned compact receipt hashes to a full frozen roster.

The caller separately verifies terminal scheduler identities, ranges, CPU
allocations, exit codes, log SHA256s and the server inventory. These functions
cannot authenticate scheduling or turn a floating bound into an exact proof.
"""
import math

from audit_results import _flower, _products, _score, _same
from guard import _WALL
from identity import (JOIN, KEYS, SLOTS, VERSIONS, check, digest, encode,
                      fingerprint, read, slot_id, verify)


def timing_cost(t):
    check(set(t)=={'rc','user','system','wall','maxrss_kb','wall_timeout'},'timing fields')
    check(type(t['rc']) is int and type(t['wall_timeout']) is bool
          and type(t['maxrss_kb']) is int and t['maxrss_kb']>=0,'wait4')
    check(all(type(t[k]) is float and math.isfinite(t[k]) and t[k]>=0
              for k in ('user','system','wall')),'clocks')
    return t['user']+t['system']


def _within_wall(t):
    return not t['wall_timeout'] and t['wall']<=_WALL


def slot(blob, manifest, expected, index, trusted):
    name = slot_id(index)
    key,mode = SLOTS[index]
    row = read(blob)
    check(set(row)=={'slot','manifest','array','inventory','timing','result'} and
          row['slot']==name and row['manifest']==expected and row['array']==manifest['cases'][key],
          'unbound receipt')
    check(fingerprint(row['inventory']) and digest(blob)==trusted[name]['receipt'] and
          row['inventory']==trusted[name]['inventory'], 'mismatched server digest')
    t,r = row['timing'],row['result']
    cost = timing_cost(t)
    valid = _within_wall(t) and t['rc']==0 and 0<cost<=30 and 'invalid' not in r
    if not valid:
        check(r['outcome'] is None,'failed attempt retained a score')
        warm = r['warm_sha']
        check(warm is None or fingerprint(warm),'malformed failed warm')
        # Carry partial evidence for agreement only. Never a primal or dual.
        return cost, r
    check(_same(r['dependency'],VERSIONS) and r['failure'] is None and r['last']=='rescored'
          and r['n_lp']==(80 if mode=='ordered' else 0) and fingerprint(r['warm_sha'])
          and 0<r['last_cpu']<=29.5 and r['last_cpu']<=cost+0.01, 'incomplete receipt')
    out = r['outcome']
    check(out['stage']=='rescored' and out['status'] in ('optimal','timelimit') and
          out['mip_finished'] is (out['status']=='optimal'),'result')
    check((out['selection']['n_lp']==80 and out['selection']['integer_upper']>=out['score'])
          if mode=='ordered' else (out['mode']==mode and out['flower']['frequency_enabled'] is True),
          'method')
    _score(out,mode,80)
    if mode != 'ordered':
        _flower(out['flower'],out['status'])
        _products(mode,80,out['counts'])
        if mode=='native':
            density = int(key.split('_')[0])
            check(out['counts']=={'and2':3160*density//100,'and3':82160*density//100},
                  'wrong native support')
    else:
        check(out['selection']['order'][0]==out['selection']['start'] and
              sorted(out['selection']['order'])==list(range(80)), 'bad selected order')
    return cost,r


def classify(incumbent, results):
    """Only complete receipts are eligible, even if partial LP logs exist."""
    check(len(results)==3, 'missing component')
    recorded = [r for r in results if r is not None]
    starts = [r['warm_sha'] for r in recorded if r['warm_sha'] is not None]
    check(all(map(fingerprint,starts)) and len(set(starts))<=1, 'inconsistent warm starts')
    ok = [r for r in recorded if r['outcome'] is not None]
    outputs = [r['outcome'] for r in ok]
    lower = max([incumbent]+[o['score'] for o in outputs])
    ordered = results[1]
    high = ordered['outcome']['selection']['integer_upper'] if ordered and ordered['outcome'] is not None else None
    reported = [o['reported_dual'] for o in outputs if o['reported_dual'] is not None]
    numerical = min(reported) if reported else None
    check(high is None or high>=lower,'inconsistent arithmetic upper')
    check(numerical is None or numerical>=lower-0.25,'inconsistent solver bound')
    closed = high==lower
    if len(ok)<3:
        status = 'incomplete'
    elif any(o.get('flower',{}).get('unavailable')=='before_solving' for o in outputs):
        status = 'early_timeout'
    elif closed:
        status = 'arithmetic'
    elif numerical is not None and numerical<lower+1:
        status = 'numerical_only'
    elif len(reported)==3:
        status = 'remaining_gap'
    else:
        status = 'unresolved_bound'
    return dict(status=status, complete=len(ok), lower=lower, arithmetic_upper=high,
                arithmetic_closed=closed, numerical_upper=numerical)


def summarize(manifest, joined_bytes, blobs, trusted):
    import json
    verify(manifest)
    expected = digest(encode(manifest))
    check(digest(joined_bytes)==JOIN,'wrong prior evidence')
    prior = json.loads(joined_bytes)
    names = manifest['slots']
    check(set(blobs)==set(trusted)==set(names),'incomplete slot inventory')
    rows = [slot(blobs[k],manifest,expected,i,trusted) for i,k in enumerate(names)]
    cases = {}
    for j,key in enumerate(KEYS):
        check(prior['canonical_sha256'][key]==manifest['cases'][key],'input switched')
        row, = [v for v in prior['rows'] if f"{v['d']}_{v['n']}_{v['i']}"==key]
        incumbent = max(v['total'] for v in row['reports'].values())
        cases[key] = classify(incumbent,[r for _,r in rows[3*j:3*j+3]])
    return dict(reserved=720, cpu=sum(c for c,_ in rows),
                overrun=[name for name,(c,_) in zip(names,rows) if c>30],
                wall_overrun=[name for name in names if not _within_wall(read(blobs[name])['timing'])],
                cases=cases)
