"""Derive the published-report checks from the fully joined receipt, without a solver."""
import json
from pathlib import Path
from collections import Counter

if not __debug__:
    raise RuntimeError('Assertions required')
data=json.loads(Path('08_join.json').read_text())
assert data['ok'] and data['cases']==12 and data['checks']==48
print('| Density | n | ID | Capacity | Weight of all | Cheapest 15 | K | Best reported | Best families at K | Other reports at K |')
print('|---:|---:|---:|---:|---:|---:|---:|---:|---|---|')
c=Counter()
for r in data['rows']:
    scores=r['reports']
    s=r['support']
    assert s['ordered_pairs']==2*s['pairs'] and s['ordered_triples']==6*s['triples']
    assert s['repeated_pairs']==s['repeated_triples']==0
    assert all(100*s[k+'s']==r['d']*s[k+'_slots'] for k in ('pair','triple'))
    best=max(v['total'] for v in scores.values())
    k=r['max_cardinality']
    winners=[a for a,v in scores.items() if v['total']==best]
    assert all(scores[a]['count']==k for a in winners)
    def label(a):
        return 'DP' if a=='DP_Heuristic' else a
    others=[label(a) for a,v in scores.items() if v['count']==k and a not in winners]
    print('| '+' | '.join(map(str,[r['d'],r['n'],r['i'],r['capacity'],r['weight_total'],r['lightest15_weight'],k,best,', '.join(map(label,winners)),', '.join(others) or 'none']))+' |')
    if r['n']==80:
        assert len({scores[a]['bits_sha256'] for a in winners})==1
        c['distinct']+=len({row['bits_sha256'] for row in scores.values()})
        c['tight_keys']+=int(scores[winners[0]]['weight']==r['capacity'])
        c['winners']+=len(winners)
        needed = r['weight_total']-r['capacity']
        upper = 80-(needed+r['weight_max']-1)//r['weight_max']
        assert upper>=k
        c['independent_K']+=int(upper==k)
        c['tight']+=sum(scores[a]['weight']==r['capacity'] for a in winners)
        c['all_at_K']+=len(winners)+len(others)
        c['cases']+=1
        c['FH_minus_DP_sign_'+str((scores['FH']['total']>scores['DP_Heuristic']['total'])-(scores['FH']['total']<scores['DP_Heuristic']['total']))]+=1
        assert sum(v['count']==k for v in scores.values())>=2
print()
print('Diagnostic counts',dict(c))
