"""Exact paired tests and decisions for one independent CKP confirmation tier.

All probability comparisons use rational numbers. Floats in the report are
display values, except for the observed CPU times and their log ratios.
"""
from fractions import Fraction
from math import comb, isfinite, log
from statistics import median


PROOF_ARMS = ('S', 'C7', 'C11', 'C13')
EXTERNAL_ARITH = ('C5P', 'C6', 'C8P')
ARMS = (*PROOF_ARMS, *EXTERNAL_ARITH, 'C9P')
_RIVALS = ('C7', 'C11')
_ALPHA = Fraction(1, 20)
TIER1_ROSTER = frozenset(f'{d}_80_{i}' for d in (25, 50, 75, 100) for i in range(3, 11))
TIER2_ROSTER = frozenset(
    f'{d}_{n}_{i}' for n in (80, 100) for d in (25, 50, 75, 100) for i in (101, 102, 103, 104))
TIER_ROSTERS = {'tier1_classical': TIER1_ROSTER, 'tier2_fresh': TIER2_ROSTER}


def _ratio(value):
    return [value.numerator, value.denominator]


def exact_mcnemar(b, c):
    """Two-sided binomial test conditional on the discordant pairs."""
    if any(type(count) is not int or count < 0 for count in (b, c)):
        raise ValueError('expected nonnegative integer counts')
    n = b + c
    tail = sum(comb(n, j) for j in range(min(b, c) + 1))
    p = min(Fraction(1), Fraction(2 * tail, 1 << n))
    return dict(b=b, c=c, diff=b-c, p=float(p), p_exact=_ratio(p))


def _signed_rank_dp(items):
    """Exact sign-flip DP over (magnitude, positive_flag, display_diff) tuples."""
    m = len(items)
    ordered = sorted(items, key=lambda item: item[0])
    ranks = []
    plus = start = 0
    while start < m:
        end = start + 1
        while end < m and ordered[end][0] == ordered[start][0]:
            end += 1
        # Twice the midrank is the sum of the one-based endpoint ranks.
        rank = start + 1 + end
        ranks.extend([rank] * (end - start))
        plus += rank * sum(item[1] for item in ordered[start:end])
        start = end

    total = sum(ranks)
    dp = [1] + [0] * total
    reached = 0
    for rank in ranks:
        for s in range(reached, -1, -1):
            dp[s + rank] += dp[s]
        reached += rank
    minus = total - plus
    tail = min(plus, minus)
    extreme = sum(count for s, count in enumerate(dp) if s <= tail or s >= total - tail)
    p = Fraction(extreme, 1 << m)
    return dict(m=m, w_plus=plus / 2, w_minus=minus / 2,
                median_diff=float(median(item[2] for item in ordered)) if m else 0.0,
                favors_s=plus > minus, p=float(p), p_exact=_ratio(p))


def exact_wilcoxon_signed_rank(diffs):
    """Sign-flip test with exact midranks and the median of nonzero differences."""
    nonzero = [d for d in diffs if d != 0]
    if not all(map(isfinite, nonzero)):
        raise ValueError('expected finite log ratios')
    return _signed_rank_dp([(abs(d), d > 0, d) for d in nonzero])


def exact_wilcoxon_time_ratios(time_pairs):
    """Exact reciprocal-safe Wilcoxon test on positive (rival_time, s_time) pairs.

    Uses exact rational ratios max(a/b, b/a) for magnitude ordering and tie
    detection so reciprocal ratios (e.g. 10 and 0.1) tie exactly without
    floating-point log rounding discrepancies.
    """
    items = []
    for other, s in time_pairs:
        if not (isfinite(other) and isfinite(s) and other > 0 and s > 0):
            raise ValueError('expected positive finite times')
        r = Fraction(str(other)) / Fraction(str(s))
        if r == 1:
            continue
        mag = r if r > 1 else Fraction(1) / r
        items.append((mag, r > 1, log(other / s)))
    return _signed_rank_dp(items)


def holm_adjust_exact(p_values):
    """Return adjusted Fractions in original order, accepting decimal floats too."""
    raw = [Fraction(str(p)) if isinstance(p, float) else Fraction(p) for p in p_values]
    if any(p < 0 or p > 1 for p in raw):
        raise ValueError('invalid probability')
    k = len(raw)
    adjusted = [Fraction(0)] * k
    previous = Fraction(0)
    for j, i in enumerate(sorted(range(k), key=raw.__getitem__)):
        previous = min(Fraction(1), max(previous, (k - j) * raw[i]))
        adjusted[i] = previous
    return adjusted


def holm_adjust(p_values):
    return list(map(float, holm_adjust_exact(p_values)))


def _bounded(out):
    lower, upper = out.get('best_score'), out.get('certified_upper')
    return type(lower) is int and type(upper) is int and 0 <= lower <= upper


def _closed(out):
    return out['certified_upper'] == out['best_score']


def layer_combination(cases_table):
    """Combine verified C13 layers with C5P. Missing layers preclude comparison."""
    rows, closed, s_only, layer_only = {}, [], [], []
    for key, case in cases_table.items():
        arms = case.get('arms', case)
        c13, c5, s = (arms.get(a) or {} for a in ('C13', 'C5P', 'S'))
        # Reconciliation supplies this field only after independent replay.
        u13 = c13.get('per_k_bounds')
        info = c5.get('telemetry') or {}
        u5 = info.get('k_upper')
        if (not c13.get('receipt_valid', True) or not c13.get('proof_verified', True)
                or not c5.get('receipt_valid', True)
                or not u13 or not u5 or len(u13) != len(u5)
                or len(u5) - 1 != info.get('k_max', len(u5) - 1)
                or not all(type(u) is int for layer in (u13, u5) for u in layer)
                or not all(type(o.get('best_score')) is int for o in (c13, c5))):
            rows[key] = dict(U_layer_k=None, U_layer=None, L_layer=None, layer_closed=None)
            continue
        bounds = [min(x, y) for x, y in zip(u13, u5)]
        upper, lower = max(bounds), max(c13['best_score'], c5['best_score'])
        rows[key] = dict(U_layer_k=bounds, U_layer=upper, L_layer=lower,
                         layer_closed=upper == lower)
        if upper == lower:
            closed.append(key)
        if s.get('receipt_valid', True) and s.get('proof_verified', True) and _bounded(s):
            if _closed(s) and upper != lower:
                s_only.append(key)
            if not _closed(s) and upper == lower:
                layer_only.append(key)
    return dict(cases=rows, layer_closed_count=len(closed), layer_closed_cases=closed,
                s_exclusive_vs_layer=s_only, layer_exclusive_vs_s=layer_only,
                s_exclusive_vs_layer_count=len(s_only), layer_exclusive_vs_s_count=len(layer_only),
                combined_resource_note='2-arm 240s combined resource; excluded from 120s single-arm speed rankings')


def _quality(cases, verified, expected, expected_roster=None):
    """Separate rescored feasible incumbents from independently verified bounds."""
    roster_exact = (set(cases) == set(expected_roster) if expected_roster is not None
                    else len(cases) == expected)
    gate = dict(expected_cases=len(cases), roster_exact=roster_exact,
                valid_receipts=0, proofs_verified=0,
                warm_agreement=0, overrun_count=0, wall_overrun_count=0,
                external_arith_complete=0, c9p_complete=0)
    usable, lower = {}, {}
    for key, case in cases.items():
        rows = {a: case['arms'].get(a) or {} for a in ARMS}
        valid = {a: row for a, row in rows.items() if row.get('receipt_valid') is True}
        gate['valid_receipts'] += len(valid)
        gate['overrun_count'] += sum(bool(row.get('overrun')) or (row.get('child_cpu') or 0) > 120
                                     for row in rows.values())
        gate['wall_overrun_count'] += sum(bool(row.get('wall_overrun')) for row in rows.values())
        # A later worker failure can still leave an authenticated warm journal.
        starts = {(row.get('warm_sha'), row.get('warm_score')) for row in rows.values()}
        if len(starts) == 1:
            sha, score = starts.pop()
            gate['warm_agreement'] += bool(sha) and type(score) is int and score >= 0

        lower[key] = max((out['best_score'] for out in valid.values()), default=None)
        proofs = set(verified.get(key, ())).intersection(PROOF_ARMS)
        bounds = {a: row for a, row in valid.items()
                  if (a in proofs or a in EXTERNAL_ARITH) and _bounded(row)}
        if any(out['certified_upper'] < lower[key] for out in bounds.values()):
            raise ValueError('certified upper below a feasible incumbent on ' + key)
        gate['proofs_verified'] += len(proofs.intersection(bounds))
        gate['external_arith_complete'] += all(a in bounds for a in EXTERNAL_ARITH)
        if 'C9P' in valid and case.get('c9p_complete') is True:
            gate['c9p_complete'] += 1
            bounds['C9P'] = valid['C9P']
        usable[key] = bounds
    gate['passed'] = (roster_exact and len(cases) == expected
                      and gate['valid_receipts'] == len(ARMS) * expected
                      and gate['proofs_verified'] == len(PROOF_ARMS) * expected
                      and gate['warm_agreement'] == expected
                      and gate['overrun_count'] == gate['wall_overrun_count'] == 0
                      and gate['external_arith_complete'] == gate['c9p_complete'] == expected)
    return gate, usable, lower


def _time_test(usable, rival, metric):
    """Include open arms at the cap. A missing observation cannot form a pair."""
    pairs = []
    for arms in usable.values():
        if 'S' not in arms or rival not in arms:
            continue
        s, other = (arms[a].get(metric) if _closed(arms[a]) else 120.0 for a in ('S', rival))
        if all(t is not None and isfinite(t) and t > 0 for t in (s, other)):
            pairs.append((other, s))
    return dict(rival=rival, metric=metric, pairs=len(pairs), **exact_wilcoxon_time_ratios(pairs))


def _endpoints(usable):
    closures = {a: {k: _closed(arms[a]) for k, arms in usable.items() if a in arms}
                for a in ('S', *_RIVALS)}
    s = closures['S']
    counts = {a: sum(values.values()) for a, values in closures.items()}
    no_loss = all(counts['S'] >= counts[a] for a in _RIVALS)
    external = {k: any(_closed(arms[a]) for a in EXTERNAL_ARITH)
                for k, arms in usable.items() if all(a in arms for a in EXTERNAL_ARITH)}
    numerical = [k for k, arms in usable.items() if arms.get('C9P', {}).get('numerical_closed')]
    s_only = [k for k in s if s[k] and external.get(k) is False]
    e_only = [k for k in s if not s[k] and external.get(k) is True]
    veto = [k for k in s_only if k in numerical]
    test = exact_mcnemar(len(s_only), len(e_only))
    gate_e = dict(s_closed=counts['S'], c7_closed=counts['C7'], c11_closed=counts['C11'],
                  pairs=len(s.keys() & external.keys()),
                  external_closed=sum(external.values()), mcnemar=test,
                  s_only_cases=s_only, external_only_cases=e_only,
                  c9p_numerical_closed=len(numerical), c9p_numerical_closed_cases=numerical,
                  c9p_veto_cases=veto,
                  net_exclusive_after_c9p=len(s_only) - len(veto),
                  combined_resource_note='3-arm 360s combined resource for external arithmetic union',
                  passed=no_loss and test['diff'] >= 6 and Fraction(*test['p_exact']) <= _ALPHA)

    tests = []
    for rival in _RIVALS:
        other = closures[rival]
        paired = s.keys() & other.keys()
        b = sum(s[k] and not other[k] for k in paired)
        c = sum(other[k] and not s[k] for k in paired)
        tests.append(dict(rival=rival, metric='self_closure', pairs=len(paired),
                          favors_s=b > c, **exact_mcnemar(b, c)))
    tests.extend(_time_test(usable, a, 'child_cpu') for a in _RIVALS)
    adjusted = holm_adjust_exact(Fraction(*t['p_exact']) for t in tests)
    for t, p in zip(tests, adjusted):
        t.update(p_holm=float(p), p_holm_exact=_ratio(p))
    advantage = any(t['favors_s'] and p <= _ALPHA for t, p in zip(tests, adjusted))
    exploratory = [_time_test(usable, a, 'internal_cpu') for a in _RIVALS]
    gate_i = dict(passed=no_loss and advantage, tests=tests, exploratory_internal_cpu=exploratory)
    return gate_e, gate_i


def _gaps(usable, lower):
    """Post-hoc arithmetic gaps. C9P has no certified upper bound."""
    result = {}
    for arm in ARMS:
        gaps = {k: Fraction(arms[arm]['certified_upper'] - lower[k], max(1, lower[k]))
                for k, arms in usable.items() if arm in arms and arm != 'C9P'}
        values = gaps.values()
        stats = (dict(mean=sum(values) / len(gaps), median=median(values), max=max(values))
                 if gaps else {})
        result[arm] = dict(mean=None, median=None, max=None,
                           cases={k: float(g) for k, g in gaps.items()},
                           open_cases=[k for k, g in gaps.items() if g > 0],
                           cases_exact={k: _ratio(g) for k, g in gaps.items()},
                           exact={name: _ratio(value) for name, value in stats.items()})
        result[arm].update({name: float(value) for name, value in stats.items()})
    return result


def _structure(case, arms):
    s, c5 = arms.get('S', {}), arms.get('C5P', {})
    info = c5.get('telemetry', {})
    bounds = s.get('per_k_bounds')
    n, k = case.get('n'), info.get('k_max')
    if k is None and bounds:
        k = len(bounds) - 1
    counts = info.get('cell_counts') or []
    cells = counts[k] if k is not None and k < len(counts) else None
    # C5P may discard a whole layer by its bound before enumerating it.
    solved = info.get('k_max_enumerated')
    upper = info.get('k_upper') or []
    if k is not None and k < len(upper) and upper[k] is not None:
        solved = bool(solved) or upper[k] <= c5['best_score']
    active = [i for i, u in enumerate(bounds or ()) if u is not None and u > s['best_score']]
    return dict(k_max=k, k_max_ratio=k/n if k is not None and n else None,
                k_max_exact_count=sum(cells) if cells is not None else None,
                k_max_solved_by_c5p=solved, s_open_layers_count=len(active) if bounds else None,
                s_max_open_k=max(active, default=None),
                verified_rule_counts_s=s.get('verified_rule_counts'),
                exploratory_same_node_s=s.get('exploratory_same_node',
                                              s.get('telemetry', {}).get('same_node_summary')))


def evaluate_confirm_gates(cases, verified, expected_count=32, *, tier=None, expected_roster=None):
    """Evaluate one reconciled roster. verified maps case keys to proof arm names.

    The harness checks receipt integrity and the SCIP configuration before
    supplying the receipt_valid and c9p_complete flags. No post-hoc quantities
    or same-node telemetry enter the registered comparisons.
    """
    if type(expected_count) is not int or expected_count <= 0:
        raise ValueError('expected a positive case count')
    if expected_roster is None and tier is not None:
        if tier not in TIER_ROSTERS:
            raise ValueError('unknown confirmation tier ' + str(tier))
        expected_roster = TIER_ROSTERS[tier]
    q, usable, lower = _quality(cases, verified, expected_count, expected_roster)
    e, i = _endpoints(usable)
    if not q['passed']:
        decision = 'INCOMPLETE'
    elif not e['passed']:
        decision = 'FAIL_EXTERNAL'
    elif i['passed']:
        decision = 'PASS_EXTERNAL_AND_INTERNAL'
    else:
        decision = 'PASS_EXTERNAL_ONLY'
    return dict(Q=q, E=e, I=i, decision=decision, L_star=lower,
                layer_combination=layer_combination(usable), relative_gaps=_gaps(usable, lower),
                structural={k: _structure(cases[k], arms) for k, arms in usable.items()})
