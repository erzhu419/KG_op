"""Strict structural replay of the three CKP controls' JSON event streams.

Inputs are already decoded JSON values. The reader must reject duplicate keys.
The caller checks the case, budget, raw statistics digest and model-dependent
arithmetic, including support of positive native terms and LP certificate replay.
No solver or data files are used here. A prefix proves no completed evaluation.
"""
from fractions import Fraction
from math import comb, floor, isfinite
import re


# Settings recorded by products.stats.flower_config on the frozen solver build.
_CONFIG = dict(
    pyscipopt='6.2.1', scip=[10, 0, 3],
    flower=dict(priority=100000, freq=1, maxbounddist=1.0, delay=False, expbackoff=4,
                scanand=True, scanproduct=False, maxstandard=0, maxoneflower=10000000,
                maxtwoflower=10000000, minnoverlaps=1, delaystandard=False,
                maxuselessoneflower=1, maxuselesstwoflower=1),
    context={'constraints/and/linearize': False, 'constraints/and/sepafreq': 1,
             'presolving/maxrounds': -1, 'separating/maxruns': -1,
             'separating/maxrounds': -1, 'separating/maxroundsroot': -1,
             'separating/maxcuts': 100, 'separating/maxcutsroot': 2000})
_COUNTERS = ('calls root_calls cutoffs domreds_found constraints_found cuts_found '
             'cuts_added_via_pool cuts_added_direct cuts_applied '
             'cuts_applied_via_pool cuts_applied_direct')
_BASE = 'stage status mip_finished bits score warm reported_mip reported_dual '
_LIMIT = 1 << 52


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _fields(obj, names):
    _check(type(obj) is dict and set(obj) == set(names.split()), 'incorrect fields: '+names)


def _same(obj, expected):
    # JSON true and 1 and 1.0 represent different fields in this protocol.
    if type(obj) is not type(expected):
        return False
    if type(expected) is dict:
        return obj.keys() == expected.keys() and all(_same(obj[k], v) for k, v in expected.items())
    if type(expected) is list:
        return len(obj) == len(expected) and all(map(_same, obj, expected))
    return obj == expected


def _uint(x):
    return type(x) is int and x >= 0


def _real(x):
    return type(x) is float and isfinite(x)


def _score(row, mode, n):
    bits, value = row['bits'], row['score']
    _check(type(bits) is list and len(bits) == n and
           all(type(b) is int and b in (0, 1) for b in bits), 'bad original bits')
    max_terms = sum(comb(sum(bits), r) for r in (1, 2, 3))
    _check(_uint(value) and value <= max_terms*(_LIMIT-1)
           and (mode == 'ordered' or value < _LIMIT), 'invalid exact score')


def _products(mode, n, counts):
    _check(type(counts) is dict and
           all(_uint(v) and v > 0 for v in counts.values()), 'invalid row counts')
    pairs, triples = comb(n, 2), comb(n, 3)
    if mode == 'native':
        _check(set(counts) <= {'and2', 'and3'} and counts.get('and2', 0) <= pairs
               and counts.get('and3', 0) <= triples, 'native support')
        return

    # Only two-item anchors can be impossible. Each impossible pair causes
    # two singleton fixings in the one-item rows. A triple that cannot fit
    # contributes once at each feasible pair anchor, plus one per impossible
    # pair skipped among its three possible anchors.
    bad = counts.get('impossible_anchors', 0)
    fixed = counts.get('singletons2', 0)
    _check(bad <= pairs and (fixed + bad*(n-2)) % 3 == 0, 'infeasible anchor counts')
    live = pairs-bad if n > 2 else 0
    expected = dict(and2=pairs, and3=triples, monotone2=2*pairs, monotone3=3*triples,
                    anchors0=1, anchors1=n, anchors2=pairs, impossible_anchors=bad,
                    count0=1, count1=n, weight1=n, count2=live, weight2=live,
                    singletons1=2*bad, singletons2=fixed)
    # If the total weight is too large, each live anchor has either a
    # singleton fixing or a nontrivial first cover. At most two are submitted.
    overweight = 'covers0' in counts
    for r, anchors in enumerate((1, n, live)):
        free = n-r
        singles = expected.get('singletons'+str(r), 0)
        key = 'covers'+str(r)
        rows = expected[key] = counts.get(key, 0)
        max_covers = min(2, max(0, free-1))
        _check(singles <= free*anchors and rows <= max_covers*anchors, 'cover count')
        if overweight:
            _check(singles+rows >= anchors, 'missing required covers')
        else:
            _check(singles == rows == 0, 'cover despite all items fitting')
    _check(counts == {k:v for k,v in expected.items() if v}, 'incomplete conditional support')


def _flower(row, status):
    _fields(row, 'config status statistics_sha256 frequency_enabled actual_scan_count counts stage unavailable')
    sha = row['statistics_sha256']
    _check(_same(row['config'], _CONFIG) and row['frequency_enabled'] is True
           and row['actual_scan_count'] is None and row['status'] == status
           and type(sha) is str and re.fullmatch('[0-9a-f]{64}', sha), 'flower evidence')
    c = row['counts']
    stage = row['stage']
    _check(_uint(stage), 'invalid stage')
    if c is None:
        _check(status=='timelimit' and 3<=stage<9 and row['unavailable']=='before_solving',
               'invalid missing counters')
        return
    _check(stage in (9,10) and row['unavailable'] is None,'unexpected separator stage')
    _fields(c, _COUNTERS)
    _check(all(map(_uint, c.values())) and (c['calls'] > 0 or not any(c.values())) and
           c['root_calls'] <= c['calls'] and c['cutoffs'] <= c['calls'] and
           c['cuts_applied'] == c['cuts_applied_via_pool'] + c['cuts_applied_direct'],
           'flower counters')


def _rational(s):
    _check(type(s) is str and re.fullmatch(r'(?:0|[1-9][0-9]*)(?:/[1-9][0-9]*)?', s),
           'invalid LP endpoint')
    value = Fraction(s)
    _check(str(value) == s, 'noncanonical LP endpoint')
    return value


def _lp(row, n, first, warm):
    _fields(row, 'stage start order reported x dual lower upper')
    order = row['order']
    _check(row['stage'] == 'lp' and _same(row['start'], first)
           and type(order) is list and len(order) == n and order[0] == first
           and all(map(_uint, order)) and sorted(order) == list(range(n)), 'invalid LP start')
    for key, length in [('x', n), ('dual', n+comb(n-1, 2))]:
        vec = row[key]
        _check(type(vec) is list and len(vec) == length and all(map(_real, vec)),
               'LP vector '+key)
    lo, hi = _rational(row['lower']), _rational(row['upper'])
    tol = Fraction(1, 1_000_000)*max(1, hi)
    _check(hi >= warm and 0 <= hi-lo <= tol and _real(row['reported'])
           and lo-tol <= Fraction.from_float(row['reported']) <= hi+tol, 'LP interval')
    return lo, hi


def _selection(lps, lows, highs):
    n = len(lps)
    best = min(range(n), key=lambda j: lps[j]['reported'])
    cutoff = min(highs)
    _check(lows[best] <= cutoff, 'refuted LP argmin')
    return dict(start=best, order=lps[best]['order'], n_lp=n, reported=lps[best]['reported'],
                rank_certified=all(j == best or highs[best] <= lows[j] for j in range(n)),
                possible_starts=[j for j in range(n) if lows[j] <= cutoff],
                integer_upper=floor(cutoff))


def verify_prefix(mode, n, events):
    """Check a possibly empty or interrupted prefix. Reject extra or reordered events."""
    _check(mode in ('ordered', 'native', 'conditional') and _uint(n) and n >= 2,
           'invalid mode or item count')
    full = n+3 if mode == 'ordered' else 3
    _check(type(events) is list and len(events) <= full, 'event sequence')
    if not events:
        return True
    warm = events[0]
    _fields(warm, 'stage bits score')
    _check(warm['stage'] == 'warm', 'missing warm start')
    _score(warm, mode, n)
    _check(any(warm['bits']), 'empty warm start')
    if mode == 'ordered':
        lps = events[1:n+1]
        lows, highs = [], []
        for first, row in enumerate(lps):
            lo, hi = _lp(row, n, first, warm['score'])
            lows.append(lo)
            highs.append(hi)
        if len(events) >= n+2:
            selected = dict(stage='selected', **_selection(lps, lows, highs))
            _check(_same(events[n+1], selected), 'inconsistent selected order')
    elif len(events) >= 2:
        built = events[1]
        _fields(built, 'stage mode counts config')
        _check(built['stage'] == 'built' and built['mode'] == mode
               and _same(built['config'], _CONFIG), 'wrong product configuration')
        _products(mode, n, built['counts'])
    if len(events) == full:
        _check(_same(events[-1], dict(stage='warm_submitted')), 'missing submitted start')
    return True


def verify_events(mode, n, events, outcome):
    """Verify a complete receipt, including a censored final MIP. Return compact data."""
    verify_prefix(mode, n, events)
    ordered = mode == 'ordered'
    _check(len(events) == (n+3 if ordered else 3), 'incomplete evaluation')
    _fields(outcome, _BASE + ('selection arithmetic_closure' if ordered else 'mode counts flower'))
    status = outcome['status']
    _check(outcome['stage'] == 'rescored' and status in ('optimal', 'timelimit')
           and outcome['mip_finished'] is (status == 'optimal'), 'solver status')
    _score(outcome, mode, n)
    score = outcome['score']
    warm = events[0]
    _check(_same(outcome['warm'], warm['score']) and score >= warm['score'],
           'warm score mismatch or regression')
    if all(b <= a for b, a in zip(outcome['bits'], warm['bits'])):
        _check(score == warm['score'], 'improvement from a subset')
    reported, dual = outcome['reported_mip'], outcome['reported_dual']
    quarter = Fraction(1, 4)
    _check(_real(reported) and abs(Fraction.from_float(reported)-score) < quarter,
           'reported objective')
    if dual is not None:
        _check(_real(dual) and abs(dual) < 1e20 and Fraction.from_float(dual) >= score-quarter,
               'reported dual')
    if status == 'optimal':
        _check(dual is not None and abs(Fraction.from_float(dual)-score) < quarter,
               'unsupported optimal status')
    if ordered:
        selection = outcome['selection']
        _check(_same(selection, {k:v for k,v in events[-2].items() if k != 'stage'}),
               'selected order differs from event')
        upper = selection['integer_upper']
        _check(score <= upper and outcome['arithmetic_closure'] is (score == upper),
               'arithmetic upper bound')
    else:
        _check(outcome['mode'] == mode and _same(outcome['counts'], events[1]['counts']),
               'product roster mismatch')
        _flower(outcome['flower'], status)
    return outcome
