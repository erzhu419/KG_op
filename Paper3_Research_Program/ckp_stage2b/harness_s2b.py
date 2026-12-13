"""Stage-2b CPU slots, independent proof replay and eight-case decision.

run MANIFEST INPUT_ROOT START END WORKERS claims [START, END) once in numeric
case order, then ARMS order. Each slot gets a fresh child and an exclusive
directory in attempts/ beside the manifest. Authenticate the printed receipt
hashes and the independent verifier report externally.

verify-proofs MANIFEST INPUT_ROOT [--arms S,C7,C11,C12,C13] emits slot evidence.
reconcile MANIFEST PRIOR [--proofs REPORT] joins the authenticated records.
PRIOR maps case keys to integer feasible scores. Ratios are exact pairs.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import gzip
from importlib import import_module
import json
import math
import os
from pathlib import Path
import sys
from time import process_time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Isolated (-I) worker execution.
from ckp_stage2 import guard120
from ckp_stage2.harness_s2 import (_bind, _bits, _case, _dual_gap, _inventory,
                                   _timing, manifest_digest)
from diagnostic.identity import KEYS, check, digest, encode, fingerprint, read
from diagnostic.worker import inputs, put

ARMS = ('S', 'C7', 'C11', 'C12', 'C13', 'C2', 'C5P', 'C6', 'C8P', 'C9P')
EXTERNAL_CONTROLS = ('C2', 'C5P', 'C6', 'C8P', 'C9P')
ARITHMETIC_EXTERNAL = ('C2', 'C5P', 'C6', 'C8P')
INTERNAL_VARIANTS = ('C7', 'C11', 'C12', 'C13')
PROOF_ARMS = ('S', *INTERNAL_VARIANTS)
PRIMARY_CANDIDATE = 'S'
R45_C7_CLOSURES = ('25_80_2', '50_80_1', '50_80_2', '75_80_1', '75_80_2', '100_80_1')
R45_C11_CLOSURES = ('25_80_2', '50_80_1', '50_80_2', '75_80_1', '75_80_2')
HARD_25_80_1_CAP = 1_228_269
PROOF_FILE = 'proof.json.gz'
STATS_FILE = 'scip_stats.txt'


def load_arm(arm):
    """Load numerical code only after guard120 installs the child limits."""
    check(arm in ARMS, 'unknown arm')
    module = 'ckp_stage2b.swapcert' if arm == 'S' else 'ckp_stage2b.controls_s2b'
    return getattr(import_module(module), 'solve_' + arm.lower())


def _slots(manifest):
    cases = manifest['cases']
    check(manifest.get('cpu', guard120._CPU) == guard120._CPU, 'wrong CPU ceiling')
    check(cases and all(map(fingerprint, cases.values())), 'case hashes')
    check(len(set(cases.values())) == len(cases), 'duplicate case')
    pairs = [(key, arm) for key in sorted(cases, key=_case) for arm in ARMS]
    slots = {f'{i:02d}_{key}_{arm}': (key, arm) for i, (key, arm) in enumerate(pairs)}
    check(manifest.get('slots', list(slots)) == list(slots), 'slot order')
    return slots


def _validate(out, arm, n, lower):
    check(arm in ARMS and out['arm'] == arm and type(out['telemetry']) is dict,
          'arm or telemetry')
    check(out['proof_file'] == (PROOF_FILE if arm in PROOF_ARMS else None), 'proof filename')
    score, upper, dual = out['best_score'], out['certified_upper'], out['numerical_upper']
    check(type(score) is int and score >= lower, 'incumbent below warm score')
    _bits(out['best_bits'], n)
    check(upper is None or (type(upper) is int and upper >= score), 'certified upper')
    check(arm != 'C9P' or upper is None, 'SCIP cannot supply an arithmetic certificate')
    check(arm not in PROOF_ARMS or upper is not None, 'missing proof bound')
    gap = _dual_gap(dual, score)
    check(out['status'] in ('certified', 'optimal', 'timelimit', 'incomplete'), 'status')
    check(out['certified_closed'] is (upper == score), 'certified closure')
    check(out['status'] != 'certified' or upper == score, 'inconsistent certified status')
    if out['status'] == 'optimal' or out['numerical_closed'] is True:
        check(gap is not None and gap < 1, 'inconsistent optimal dual')
    numerical = out['status'] == 'optimal' or (gap is not None and gap < 1 - 1e-6)
    check(out['numerical_closed'] is numerical, 'numerical closure')
    encode(out)  # Also reject non-finite or unserializable telemetry.


_FLOWER_REPORT_KEYS = frozenset((
    'config', 'status', 'statistics_sha256', 'frequency_enabled',
    'actual_scan_count', 'stage', 'counts', 'unavailable',
))
_FLOWER_CONFIG_KEYS = frozenset(('pyscipopt', 'scip', 'flower', 'context'))
_FLOWER_BOOL_KEYS = frozenset(('delay', 'delaystandard', 'scanand', 'scanproduct'))
_FLOWER_INT_KEYS = frozenset((
    'expbackoff', 'freq', 'maxoneflower', 'maxstandard', 'maxtwoflower',
    'maxuselessoneflower', 'maxuselesstwoflower', 'minnoverlaps', 'priority',
))
_FLOWER_FLOAT_KEYS = frozenset(('maxbounddist',))
_FLOWER_PARAM_KEYS = _FLOWER_BOOL_KEYS | _FLOWER_INT_KEYS | _FLOWER_FLOAT_KEYS


def _flower_complete(out):
    """The receipt carries the original products.stats.flower_report snapshot."""
    if out is None or out['status'] not in ('optimal', 'timelimit'):
        return False
    report = out['telemetry'].get('flower')
    if (type(report) is not dict or report.keys() != _FLOWER_REPORT_KEYS
            or report.get('actual_scan_count') is not None
            or not fingerprint(report.get('statistics_sha256'))):
        return False
    config = report.get('config')
    if (report.get('status') != out['status'] or report.get('frequency_enabled') is not True
            or type(config) is not dict or config.keys() != _FLOWER_CONFIG_KEYS
            or type(config.get('pyscipopt')) is not str
            or not config['pyscipopt'] or type(config.get('scip')) is not list
            or len(config['scip']) != 3
            or not all(type(v) is int and v >= 0 for v in config['scip'])):
        return False
    # Defer the SCIP import until after guard120 installs the worker limits.
    from products.stats import _CONTEXT, _FIELDS
    flower, context = config.get('flower'), config.get('context')
    if (type(flower) is not dict or flower.keys() != _FLOWER_PARAM_KEYS
            or flower.get('freq') != 1 or flower.get('scanand') is not True
            or not all(type(flower.get(k)) is bool for k in _FLOWER_BOOL_KEYS)
            or not all(type(flower.get(k)) is int for k in _FLOWER_INT_KEYS)
            or not all(type(flower.get(k)) is float and math.isfinite(flower[k])
                       for k in _FLOWER_FLOAT_KEYS)
            or type(context) is not dict or context.keys() != set(_CONTEXT)
            or context.get('constraints/and/linearize') is not False
            or not all(type(context.get(k)) is int for k in _CONTEXT
                       if k != 'constraints/and/linearize')):
        return False
    # A timeout before SCIP_STAGE_SOLVING has no separator table. The frozen
    # exporter explicitly labels this case and never synthesizes zero counts.
    stage = report.get('stage')
    if type(stage) is not int:
        return False
    if stage < 9:
        return (out['status'] == 'timelimit' and stage >= 3
                and report.get('unavailable') == 'before_solving' and report.get('counts') is None)
    counts = report.get('counts')
    return (type(counts) is dict and counts.keys() == set(_FIELDS)
            and report.get('unavailable') is None and _counts(counts)
            and (counts['calls'] > 0 or not any(counts.values()))
            and counts['root_calls'] <= counts['calls'] and counts['cutoffs'] <= counts['calls']
            and counts['cuts_applied'] == counts['cuts_applied_via_pool'] + counts['cuts_applied_direct'])


def _artifacts(folder, arm, out):
    if arm in PROOF_ARMS:
        proof = folder / PROOF_FILE
        check(proof.is_file() and not proof.is_symlink() and proof.stat().st_size > 0,
              'missing or empty proof')
    if arm == 'C9P' and out['status'] != 'incomplete':
        from products.stats import stage_counts
        check(_flower_complete(out), 'missing or invalid flower evidence')
        flower = out['telemetry']['flower']
        blob = (folder / STATS_FILE).read_bytes()
        check(digest(blob) == flower['statistics_sha256'], 'SCIP statistics mismatch')
        counts = stage_counts(blob, flower['stage'], out['status'])
        check(counts == flower['counts'], 'flower counters mismatch')


def worker_main(case_key, arm, expected_npz_sha, input_root, out_dir):
    deadline = guard120.child_limits()
    folder = Path(out_dir)
    stamp = dict(case_key=case_key, arm=arm, array=expected_npz_sha)
    put(folder / 'start.json', dict(stamp, cpu=process_time()))
    _, n, _ = _case(case_key)
    blob = (Path(input_root) / case_key / 'canonical.npz').read_bytes()
    c, p, d, w, b = inputs(blob, expected_npz_sha, case_key)
    data = c, p, d, w, int(b)
    # Protect the arrays used for independent rescoring from in-place changes.
    for array in data[:-1]:
        array.setflags(write=False)
    from ordered.warm import exact_score
    from ckp_stage2b.warm_s2b import warm_s2b
    bits, lb = warm_s2b(*data)
    put(folder / 'warm.json', dict(stamp, cpu=process_time(), bits=bits, score=lb))
    solve = load_arm(arm)
    options = dict(deadline=deadline, warm_bits=bits, warm_score=lb,
                   finish_reserve=12.0 if arm == 'C6' else 6.0 if arm in ('C8P', 'C9P') else 2.5)
    if arm in PROOF_ARMS:
        options.update(proof_path=folder / PROOF_FILE, case_key=case_key,
                       npz_sha256=expected_npz_sha)
    elif arm == 'C9P':
        options['stats_path'] = folder / STATS_FILE
    out = solve(*data, **options)
    _validate(out, arm, n, lb)
    check(exact_score(*data, out['best_bits']) == out['best_score'], 'score mismatch')
    _artifacts(folder, arm, out)
    check(process_time() < deadline, 'validation overrun')
    put(folder / 'result.json', dict(stamp, cpu=process_time(), outcome=out))
    check(process_time() < deadline, 'result commit overrun')
    return out


def _observation(folder, key, arm, sha, timing):
    """Use the same journal validation during collection and offline replay."""
    stamp = dict(case_key=key, arm=arm, array=sha)
    result = dict(outcome=None, failure=None, warm_sha=None, warm_score=None, last_cpu=None)

    def event(name, *fields):
        row = read((folder / name).read_bytes())
        check(row.keys() == {*stamp, 'cpu', *fields} and
              all(row[k] == v for k, v in stamp.items()), 'invalid record at ' + name)
        cpu = row['cpu']
        check(type(cpu) is float and math.isfinite(cpu) and (result['last_cpu'] or 0) <= cpu,
              'bad worker clock')
        result['last_cpu'] = cpu
        return row

    try:
        # Keep warm evidence even if a later commit or the process failed.
        if (folder / 'warm.json').exists() or (folder / 'result.json').exists():
            result['warm_sha'] = 'malformed'
            event('start.json')
            warm = event('warm.json', 'bits', 'score')
            _bits(warm['bits'], _case(key)[1])
            check(type(warm['score']) is int and warm['score'] >= 0, 'warm score')
            result.update(warm_sha=digest(encode([warm['bits'], warm['score']])),
                          warm_score=warm['score'])
        check(timing is not None, 'unavailable wait4 receipt')
        cost, _, valid = _timing(timing)
        if (folder / 'failure.json').exists():
            failed = read((folder / 'failure.json').read_bytes())
            raise ValueError(f"{failed['kind']} {failed['detail']}")
        check(valid, 'guard failure or overrun')
        check(result['warm_sha'] and not list(folder.glob('*.partial')), 'incomplete attempt')
        outcome = event('result.json', 'outcome')['outcome']
        check(result['last_cpu'] < guard120._DEADLINE, 'late result')
        check(result['last_cpu'] <= cost + 0.01, 'inconsistent worker clock')
        _validate(outcome, arm, _case(key)[1], result['warm_score'])
        _artifacts(folder, arm, outcome)
        result['outcome'] = outcome
    except Exception as exc:
        result['failure'] = f'{type(exc).__name__} {exc}'[:300]
    return result


def _attempt(slot, key, arm, sha, expected, source, folder):
    folder.mkdir(mode=0o700, exist_ok=False)
    cmd = [sys.executable, '-I', '-B', '-u', str(Path(__file__).resolve()),
           'worker', key, arm, sha, str(source), str(folder)]
    controller_error = None
    try:
        timing = guard120.run_one(cmd, folder, folder / 'worker.log')
    except Exception as exc:
        # Retain the journal, but missing wait4 accounting fails the shard.
        timing, controller_error = None, exc
    result = _observation(folder, key, arm, sha, timing)
    if controller_error is not None:
        result['failure'] = f'{type(controller_error).__name__} {controller_error}'[:300]

    inventory = _inventory(folder)
    put(folder / 'inventory.json', inventory)
    receipt = dict(slot=slot, array=sha, manifest=expected, inventory=digest(encode(inventory)),
                   timing=timing, result=result)
    if arm in PROOF_ARMS:
        # Keep a null hash even when a failed worker never published a proof.
        receipt['proof_sha256'] = inventory.get(PROOF_FILE)
    put(folder / 'receipt.json', receipt)
    if controller_error is not None:
        raise controller_error
    return receipt


def driver_main(manifest_path, input_root, start, end, workers):
    """Collect every reserved slot exactly once, including failed attempts."""
    path = Path(manifest_path).resolve(strict=True)
    source = Path(input_root).resolve(strict=True)
    manifest = json.loads(path.read_bytes())
    expected = manifest_digest(manifest)
    slots = _slots(manifest)
    check(0 <= start < end <= len(slots) and 1 <= workers <= end - start, 'shard')
    names = list(slots)[start:end]
    base = path.parent / 'attempts'
    base.mkdir(mode=0o700, exist_ok=True)
    check(not any((base / name).exists() for name in names), 'attempt already reserved')
    receipts = {}
    first_error = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for name in names:
            key, arm = slots[name]
            job = pool.submit(_attempt, name, key, arm, manifest['cases'][key],
                              expected, source, base / name)
            jobs[job] = name
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                row = receipts[name] = job.result()
                tag = 'OK' if row['result']['outcome'] is not None else 'FAILED'
                print('RECEIPT', name, digest(encode(row)), row['inventory'], tag, flush=True)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
    if first_error is not None:
        raise first_error
    print('DONE stage2b receipts', flush=True)
    return {name: receipts[name] for name in names}


def _read_receipt(folder, key, arm, sha, expected):
    """Replay the journal from the files committed by this specific worker."""
    name = folder.name
    check(not folder.is_symlink(), 'unexpected slot link')
    row = read((folder / 'receipt.json').read_bytes())
    _bind(row, name, sha, expected)
    raw = (folder / 'inventory.json').read_bytes()
    inventory = _inventory(folder)
    check(digest(raw) == row['inventory'] and read(raw) == inventory,
          'changed inventory at ' + name)
    if arm in PROOF_ARMS:
        check(row['proof_sha256'] == inventory.get(PROOF_FILE), 'changed proof at ' + name)
        if row['result']['outcome'] is not None:
            check(fingerprint(row['proof_sha256']), 'missing proof_sha256 at ' + name)
    observed = _observation(folder, key, arm, sha, row['timing'])
    if row['timing'] is None:
        # A launcher error is recorded by the parent, not in the worker journal.
        check(row['result']['failure'] is not None, 'missing controller failure')
        observed['failure'] = row['result']['failure']
    check(encode(row['result']) == encode(observed), 'changed result at ' + name)
    return row, inventory


def _counts(values):
    return type(values) is dict and all(
        type(k) is str and type(v) is int and v >= 0 for k, v in values.items())


def _proof_values_match(report, out):
    """Check both the incumbent and the complete ordered cardinality record."""
    if out is None or type(report) is not dict:
        return False
    bits = report.get('incumbent_bits')
    bounds = report.get('per_k_bounds')
    info = out['telemetry']
    return (report.get('valid') is True and report.get('error') is None
            and type(report.get('nodes_checked')) is int and report['nodes_checked'] > 0
            and type(report.get('certified_upper')) is int
            and report['certified_upper'] == out['certified_upper']
            and type(report.get('incumbent_score')) is int
            and report['incumbent_score'] == out['best_score']
            and report.get('certified_closed') is out['certified_closed']
            and type(bits) is list and bits == out['best_bits']
            and all(type(b) is int and b in (0, 1) for b in bits)
            and type(bounds) is list and 1 <= len(bounds) <= len(bits) + 1
            and bounds[0] is not None
            and all(v is None or (type(v) is int and v <= out['certified_upper']) for v in bounds)
            and info.get('k_max', len(bounds) - 1) == len(bounds) - 1
            and 'per_k_bounds' in info and encode(bounds) == encode(info['per_k_bounds'])
            and _counts(report.get('rule_counts')) and _counts(report.get('slice_mode_counts'))
            and (out['arm'] != 'S' or 'final_rule_counts' in info)
            and ('final_rule_counts' not in info or
                 (_counts(info['final_rule_counts']) and report['rule_counts'] == info['final_rule_counts']))
            and type(report.get('cond_slice_checks')) is int and report['cond_slice_checks'] >= 0)


def _proof_matches(report, row, expected, name, arm, key, sha):
    """Join externally authenticated evidence only to its original attempt."""
    return (_proof_values_match(report, row['result']['outcome'])
            and 'error' in report and arm in PROOF_ARMS
            and report.get('manifest') == expected and report.get('slot') == name
            and report.get('arm') == arm and report.get('case_key') == key
            and report.get('npz_sha256') == sha
            and report.get('receipt_sha256') == digest(encode(row))
            and report.get('inventory_sha256') == row['inventory']
            and fingerprint(row.get('proof_sha256'))
            and report.get('proof_sha256') == row['proof_sha256'])


def _proof_snapshot(path, sha):
    # The three-argument v2 API accepts a dict. Parse the exact bytes we hashed
    # without reopening the path and preserve the verifier's strict JSON rules.
    from ckp_stage2.verifier import _json_object, _invalid_number
    blob = path.read_bytes()
    check(digest(blob) == sha, 'changed proof')
    return json.loads(gzip.decompress(blob).decode('utf-8'), object_pairs_hook=_json_object,
                      parse_constant=_invalid_number)


def verify_proofs(manifest_path, input_root, arms=PROOF_ARMS):
    """Replay all selected proofs independently, retaining per-slot errors."""
    if isinstance(arms, str):
        arms = arms.split(',')
    check(arms and set(arms) <= set(PROOF_ARMS), 'expected proof arms')
    path = Path(manifest_path).resolve(strict=True)
    manifest = json.loads(path.read_bytes())
    expected = manifest_digest(manifest)
    reports = {}
    for name, (key, arm) in _slots(manifest).items():
        if arm not in arms:
            continue
        folder = path.parent / 'attempts' / name
        sha = manifest['cases'][key]
        record = reports[name] = dict(
            manifest=expected, slot=name, arm=arm, case_key=key, npz_sha256=sha,
            receipt_sha256=None, inventory_sha256=None, proof_sha256=None,
            valid=False, certified_upper=None, incumbent_score=None, incumbent_bits=None,
            certified_closed=False, per_k_bounds=None, nodes_checked=0, cond_slice_checks=0,
            rule_counts={}, slice_mode_counts={}, error=None)
        if not folder.exists():
            record['error'] = 'missing attempt directory'
            continue
        try:
            row, inventory = _read_receipt(folder, key, arm, sha, expected)
            record.update(receipt_sha256=digest(encode(row)), inventory_sha256=row['inventory'],
                          proof_sha256=inventory.get(PROOF_FILE))
            out = row['result']['outcome']
            check(out is not None, 'unsuccessful worker')
            source = Path(input_root) / key / 'canonical.npz'
            check(digest(source.read_bytes()) == sha, 'canonical hash')
            payload = _proof_snapshot(folder / PROOF_FILE, record['proof_sha256'])
            schema = 'ckp_stage2_proof_v2' if arm == 'S' else 'ckp_stage2_proof_v1'
            check(payload['schema'] == schema, 'proof schema mismatch')
            verify = import_module('ckp_stage2b.verifier_v2').verify_proof_v2
            proof = verify(source, sha, payload)
            check(proof['schema'] == schema and proof['arm'] == arm and proof['npz_sha256'] == sha and
                  proof['n'] == _case(key)[1] and proof['case_key'] == key,
                  'proof identity mismatch')
            check(_proof_values_match(proof, out), 'proof disagrees with receipt')
            record.update({k: proof[k] for k in (
                'valid', 'certified_upper', 'incumbent_score', 'certified_closed',
                'nodes_checked', 'incumbent_bits', 'per_k_bounds', 'rule_counts',
                'slice_mode_counts', 'cond_slice_checks')})
        except Exception as exc:
            record['error'] = f'{type(exc).__name__} {exc}'[:300]
    return reports


def _ratio(value):
    return [value.numerator, value.denominator]


def _case_table(arms, prior, rejected):
    """Keep self-closures distinct from bounds meeting the shared feasible L."""
    check(type(prior) is int and prior >= 0, 'invalid prior lower bound')
    valid = [out for out in arms.values() if out is not None]
    lower = max([prior] + [out['best_score'] for out in valid])
    numerical, self_closed = {}, {}
    upper = dict.fromkeys(arms)
    for out in valid:
        # The independently rescored incumbent survives a rejected proof.
        arm = out['arm']
        if arm in rejected:
            continue
        u = out['certified_upper']
        check(u is None or u >= lower, 'inconsistent certified upper')
        upper[arm] = u
        self_closed[arm] = out['certified_closed']
        gap = _dual_gap(out['numerical_upper'], lower)
        numerical[arm] = out['numerical_closed'] or (gap is not None and gap < 1 - 1e-6)
        check(out['status'] != 'optimal' or out['best_score'] == lower,
              'optimal status contradicts a feasible score')

    controls = [upper[a] for a in ARITHMETIC_EXTERNAL]
    external = min(controls) if None not in controls else None
    gcr = dict.fromkeys(PROOF_ARMS)
    if external is not None and external > lower:
        for arm in gcr:
            if upper[arm] is not None:
                gcr[arm] = _ratio(Fraction(external - upper[arm], external - lower))
    c9_ok = _flower_complete(arms['C9P'])
    return dict(L=lower, U_ext=external, arms=arms, GCR=gcr, c9p_complete=c9_ok,
                controls_complete=external is not None and c9_ok,
                numerical_control_closed=any(numerical.get(a) for a in EXTERNAL_CONTROLS),
                numerical_closed=numerical, certified_upper=upper, self_closed=self_closed,
                certified_closed={a: u == lower for a, u in upper.items() if u is not None},
                primal_improvement={o['arm']: o['best_score'] - prior for o in valid})


def _gates(cases, verified, candidate_proofs):
    """Tier-2 §§8.2–8.4. Only the fixed eight-case roster can decide GO."""
    roster_ok = set(cases) == set(KEYS)
    # A slot enters the table only after journal and resource validation.
    valid = sum(out is not None for row in cases.values() for out in row['arms'].values())
    missing_proofs = {k: [a for a in PROOF_ARMS if a not in verified[k]]
                      for k in cases if len(verified[k]) != len(PROOF_ARMS)}
    bad_controls = [k for k, row in cases.items() if not row['controls_complete']]
    gate_a = dict(passed=roster_ok and valid == 80 and not missing_proofs and not bad_controls,
                  roster_ok=roster_ok, valid_receipts=valid, unverified=missing_proofs,
                  proofs_verified=sum(map(len, verified.values())),
                  c9p_complete=sum(row['c9p_complete'] for row in cases.values()),
                  incomplete_controls=bad_controls)

    def closures(arm):
        return {k for k, row in cases.items() if row['self_closed'].get(arm)}

    closed = closures(PRIMARY_CANDIDATE)

    def compare(arm):
        rival = closures(arm)
        comparable = {k for k, row in cases.items() if
                      all(row['certified_upper'][a] is not None for a in (arm, PRIMARY_CANDIDATE))}
        return dict(added_cases=sorted((closed - rival) & comparable, key=_case),
                    lost_cases=sorted((rival - closed) & comparable, key=_case),
                    missing=sorted(cases.keys() - comparable, key=_case))

    c7, c11 = compare('C7'), compare('C11')
    adds_c7 = not c7['missing'] and bool(c7['added_cases'])
    lost_r45 = sorted(set(R45_C7_CLOSURES) - closed, key=_case)
    dense = {'100_80_1', '100_80_2'} <= closed
    hard = cases.get('25_80_1')
    u_s = hard['certified_upper'][PRIMARY_CANDIDATE] if hard else None
    cap_ok = u_s is not None and u_s <= HARD_25_80_1_CAP

    # Numerical closure vetoes exclusivity only. GCR uses every open
    # arithmetic external gap, including cases with a numerical veto.
    open_cases, exclusive, veto, tightened = [], [], [], []
    for key, row in cases.items():
        gcr = row['GCR'][PRIMARY_CANDIDATE]
        if row['U_ext'] is None or row['U_ext'] == row['L']:
            continue
        open_cases.append(key)
        if gcr is not None and 2 * gcr[0] >= gcr[1]:
            tightened.append(key)
        if key in closed and row['controls_complete']:
            (veto if row['numerical_control_closed'] else exclusive).append(key)

    gate_b = dict(passed=roster_ok and not bad_controls and len(closed) >= 7
                  and not lost_r45 and dense and cap_ok and adds_c7 and not c7['lost_cases']
                  and len(exclusive) >= 2 and 4 * len(tightened) >= 3 * len(open_cases),
                  closed=len(closed), closed_cases=sorted(closed, key=_case),
                  lost_r45_c7_closures=lost_r45, both_dense_closed=dense,
                  hard_upper=u_s, hard_cap_met=cap_ok, vs_c7=c7,
                  exclusive=len(exclusive), exclusive_cases=exclusive, numerical_veto=veto,
                  external_open=len(open_cases), tightened=len(tightened))

    u_c7 = hard['certified_upper']['C7'] if hard else None
    reduction, reduction_ok = None, False
    if u_s is not None and u_c7 is not None and u_c7 > hard['L']:
        gap_change = Fraction(u_c7 - u_s, u_c7 - hard['L'])
        reduction, reduction_ok = _ratio(gap_change), gap_change >= Fraction(2, 5)

    # Only independently verified S slots contribute either kind of evidence.
    comb_cases, spec_cases = [], []
    totals = dict(count=0, comb_wins=0, spec_wins=0, cond_wins=0, ties=0)
    summary_ok = bool(candidate_proofs)
    for key in sorted(candidate_proofs, key=_case):
        rules = candidate_proofs[key]['rule_counts']
        if rules.get('nonspec_topsum'):
            comb_cases.append(key)
        if rules.get('dual_group_spectral') or rules.get('cond_dual_group'):
            spec_cases.append(key)
        summary = cases[key]['arms'][PRIMARY_CANDIDATE]['telemetry'].get('same_node_summary')
        if (type(summary) is not dict
                or summary.keys() != {'count', 'comb_wins', 'spec_wins', 'cond_wins', 'ties', 'samples'}
                or not all(type(summary[k]) is int and summary[k] >= 0 for k in totals)
                or summary['comb_wins'] + summary['spec_wins'] + summary['cond_wins'] + summary['ties'] != summary['count']
                or type(summary['samples']) is not list
                or len(summary['samples']) > summary['count']
                or (summary['count'] > 0 and not summary['samples'])):
            summary_ok = False
            continue
        sample_counts = dict(comb_wins=0, spec_wins=0, cond_wins=0, ties=0)
        valid_samples = True
        for sample in summary['samples']:
            if type(sample) is not dict:
                valid_samples = False
                break
            observed = {}
            for name, field in (('comb', 'U_comb'), ('spec', 'U_spec'), ('cond', 'U_cond')):
                val = sample.get(field)
                if val is not None:
                    if type(val) is not int:
                        valid_samples = False
                        break
                    observed[name] = val
            if not valid_samples or len(observed) < 2:
                valid_samples = False
                break
            low = min(observed.values())
            winners = [name for name, val in observed.items() if val == low]
            bucket = winners[0] + '_wins' if len(winners) == 1 else 'ties'
            sample_counts[bucket] += 1
        if (not valid_samples
                or any(sample_counts[k] > summary[k] for k in sample_counts)
                or (len(summary['samples']) == summary['count']
                    and any(sample_counts[k] != summary[k] for k in sample_counts))):
            summary_ok = False
            continue
        for k in totals:
            totals[k] += summary[k]
    families = []
    if spec_cases:
        families.append('dual_group_spectral')
    if comb_cases:
        families.append('nonspec_topsum')
    mechanism = (summary_ok and len(families) == 2 and len(set(comb_cases) | set(spec_cases)) >= 2
                 and totals['count'] > 0 and totals['comb_wins'] > 0
                 and totals['spec_wins'] + totals['cond_wins'] > 0)
    gate_c = dict(passed=roster_ok and adds_c7 and reduction_ok and not c11['missing']
                  and not c11['lost_cases'] and bool(c11['added_cases']) and mechanism,
                  vs_c7=c7, vs_c11=c11, hard_gap_reduction=reduction,
                  hard_reduction_met=reduction_ok, certificate_families=families,
                  comb_proof_cases=comb_cases, spec_proof_cases=spec_cases,
                  same_node_totals=totals, same_node_valid=summary_ok)
    if not gate_a['passed']:
        decision = 'INCOMPLETE'
    elif gate_b['passed'] and gate_c['passed']:
        decision = 'GO'
    else:
        decision = 'KILL'
    return dict(A=gate_a, B=gate_b, C=gate_c, decision=decision)


def reconcile_stage2b(manifest, receipts_by_slot, prior_L, proofs=None):
    """Join authenticated receipts. Failed and unverified arms stay on the roster."""
    slots = _slots(manifest)
    check(set(receipts_by_slot) <= slots.keys(), 'unexpected slot')
    proofs = {} if proofs is None else proofs
    candidate_proofs = {}
    check(type(proofs) is dict and set(proofs) <= {name for name, (_, arm) in slots.items()
                                                   if arm in PROOF_ARMS}, 'unexpected proof slot')
    expected = manifest_digest(manifest)
    arms = {key: dict.fromkeys(ARMS) for key in sorted(manifest['cases'], key=_case)}
    starts = {key: set() for key in arms}
    verified = {key: [] for key in arms}
    overrun, wall_overrun, missing, failed = [], [], [], []
    cpu = 0.0
    for name, (key, arm) in slots.items():
        if name not in receipts_by_slot:
            missing.append(name)
            continue
        row = receipts_by_slot[name]
        _bind(row, name, manifest['cases'][key], expected)
        result = row['result']
        if result['warm_sha'] is not None:
            check(fingerprint(result['warm_sha']) and type(result['warm_score']) is int and
                  result['warm_score'] >= 0, 'malformed warm')
            starts[key].add((result['warm_sha'], result['warm_score']))
            check(len(starts[key]) == 1, 'inconsistent warm starts')
        timing = row['timing']
        valid = False
        if timing is not None:
            cost, wall, valid = _timing(timing)
            cpu += cost
            if cost > guard120._CPU:
                overrun.append(name)
            if wall:
                wall_overrun.append(name)
        out = result['outcome']
        if not valid or result['failure'] is not None:
            check(out is None, 'failed attempt retained a score')
            failed.append(name)
            continue
        last = result['last_cpu']
        check(result['warm_sha'] and type(last) is float and 0 <= last < guard120._DEADLINE
              and last <= cost + 0.01, 'invalid worker record')
        _validate(out, arm, _case(key)[1], result['warm_score'])
        arms[key][arm] = out
        if arm in PROOF_ARMS and name in proofs and _proof_matches(
                proofs[name], row, expected, name, arm, key, manifest['cases'][key]):
            verified[key].append(arm)
            if arm == PRIMARY_CANDIDATE:
                candidate_proofs[key] = proofs[name]

    rejected = {key: [arm for arm in PROOF_ARMS if arm not in ok] for key, ok in verified.items()}
    cases = {key: _case_table(row, prior_L[key], rejected[key]) for key, row in arms.items()}
    gate = _gates(cases, verified, candidate_proofs)
    return dict(cases=cases, gate=gate, reserved=guard120._CPU * len(slots), cpu=cpu,
                overrun=overrun, wall_overrun=wall_overrun, missing=missing, failed=failed,
                verified=verified, rejected=rejected, manifest=expected,
                receipts={k: digest(encode(v)) for k, v in receipts_by_slot.items()},
                prior_sha256=digest(encode(prior_L)), proofs_sha256=digest(encode(proofs)))


reconcile = reconcile_stage2b


def _collect(path, prior, proofs=None):
    path = Path(path).resolve(strict=True)
    manifest = json.loads(path.read_bytes())
    expected = manifest_digest(manifest)
    receipts = {}
    for name, (key, arm) in _slots(manifest).items():
        folder = path.parent / 'attempts' / name
        if (folder / 'receipt.json').exists():
            receipts[name], _ = _read_receipt(folder, key, arm, manifest['cases'][key], expected)
    return reconcile_stage2b(manifest, receipts, json.loads(Path(prior).read_bytes()),
                             json.loads(Path(proofs).read_bytes()) if proofs else None)


def _main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    run = commands.add_parser('run')
    run.add_argument('manifest')
    run.add_argument('input_root')
    for arg in ('start', 'end', 'workers'):
        run.add_argument(arg, type=int)
    worker = commands.add_parser('worker')
    for arg in ('case_key', 'arm', 'sha', 'input_root', 'out_dir'):
        worker.add_argument(arg)
    verify = commands.add_parser('verify-proofs')
    verify.add_argument('manifest', type=Path)
    verify.add_argument('input_root', type=Path)
    verify.add_argument('--arms', default=','.join(PROOF_ARMS))
    join = commands.add_parser('reconcile')
    join.add_argument('manifest', type=Path)
    join.add_argument('prior', type=Path)
    join.add_argument('--proofs', type=Path)
    args = parser.parse_args()
    if args.action == 'worker':
        os.chdir(os.environ['SLOT_DIRECTORY'])
        check(Path.cwd() == Path(args.out_dir), 'slot directory mismatch')
        try:
            worker_main(args.case_key, args.arm, args.sha, args.input_root, args.out_dir)
        except Exception as exc:
            put(Path('failure.json'), dict(kind=type(exc).__name__, detail=str(exc)[:240],
                                           cpu=process_time()))
            raise
    elif args.action == 'run':
        driver_main(args.manifest, args.input_root, args.start, args.end, args.workers)
    elif args.action == 'verify-proofs':
        sys.stdout.buffer.write(encode(verify_proofs(args.manifest, args.input_root, args.arms)))
    else:
        sys.stdout.buffer.write(encode(_collect(args.manifest, args.prior, args.proofs)))


if __name__ == '__main__':
    _main()
