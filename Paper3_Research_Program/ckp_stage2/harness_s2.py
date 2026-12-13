"""Isolated Stage-2 runs, independent proof replay and the eight-case gates.

run MANIFEST INPUT_ROOT START END WORKERS claims [START, END) once, in
numeric case order then ARMS order. The manifest maps cases to raw NPZ
SHA256 under "cases". Each slot has an exclusive directory in attempts/
beside the manifest. Authenticate the printed receipt hashes externally.

verify-proofs MANIFEST INPUT_ROOT [--arms C7,C11,C12,C13] emits slot evidence.
reconcile MANIFEST PRIOR [--proofs REPORT] [--v1-closures FILE] consumes
authenticated evidence and a case-to-integer lower bound map. Additional
prior closures may be provided as a JSON list or a case-to-boolean map.
All ratios are exact [numerator, denominator] pairs.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from importlib import import_module
import inspect
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import process_time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Also support isolated (-I) script execution.
from ckp_stage2 import guard120
from diagnostic.identity import KEYS, check, digest, encode, fingerprint, read
from diagnostic.worker import inputs, put

ARMS = ('C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10', 'C11', 'C12', 'C13')
EXTERNAL_CONTROLS = ARMS[:9]
PROOF_ARMS = ('C7', 'C11', 'C12', 'C13')
PRIMARY_CANDIDATE = 'C11'
R44_CLOSURES = ('25_80_2', '50_80_2', '75_80_1', '75_80_2')
PROOF_FILE = 'proof.json.gz'


def load_arm(arm):
    """Import solvers only after the worker has installed CPU limits."""
    check(arm in ARMS, 'unknown arm')
    module = 'h1_v2' if arm in PROOF_ARMS else 'controls_s2'
    return getattr(import_module('ckp_stage2.' + module), 'solve_' + arm.lower())


def _case(key):
    check(re.fullmatch(r'[0-9]+_[0-9]+_[0-9]+', key), 'case key')
    density, n, index = map(int, key.split('_'))
    check(0 <= density <= 100 and n > 0, 'density or size')
    return density, n, index


def _slots(manifest):
    cases = manifest['cases']
    check(manifest.get('cpu', guard120._CPU) == guard120._CPU, 'wrong CPU ceiling')
    check(cases and all(map(fingerprint, cases.values())), 'case hashes')
    check(len(set(cases.values())) == len(cases), 'duplicate case')
    pairs = [(key, arm) for key in sorted(cases, key=_case) for arm in ARMS]
    slots = {f'{i:02d}_{key}_{arm}': (key, arm) for i, (key, arm) in enumerate(pairs)}
    check(manifest.get('slots', list(slots)) == list(slots), 'slot order')
    return slots


def manifest_digest(manifest):
    return digest(encode(manifest))


def _bits(bits, n):
    check(type(bits) is list and len(bits) == n and
          all(type(b) is int and b in (0, 1) for b in bits), 'invalid bits')


def _dual_gap(dual, lower):
    """Validate and subtract exactly, even beyond binary64's integer range."""
    if dual is None:
        return None
    check(type(dual) is float and math.isfinite(dual), 'numerical upper')
    gap = Fraction.from_float(dual) - lower
    check(gap >= Fraction(-1, 4), 'numerical upper')
    return gap


def _validate(out, arm, n, lower):
    check(arm in ARMS and out['arm'] == arm and type(out['telemetry']) is dict,
          'arm or telemetry')
    check(out['proof_file'] == (PROOF_FILE if arm in PROOF_ARMS else None), 'proof filename')
    score, upper, dual = out['best_score'], out['certified_upper'], out['numerical_upper']
    check(type(score) is int and score >= lower, 'incumbent below warm score')
    _bits(out['best_bits'], n)
    check(upper is None or (type(upper) is int and upper >= score), 'certified upper')
    check(arm != 'C9' or upper is None, 'SCIP cannot supply an arithmetic certificate')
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


def _artifacts(folder, arm, out):
    if arm in PROOF_ARMS:
        proof = folder / PROOF_FILE
        check(proof.is_file() and not proof.is_symlink() and proof.stat().st_size > 0,
              'missing or empty proof')
    if arm == 'C9' and 'flower' in out['telemetry']:
        stats = folder / 'scip_stats.txt'
        check(digest(stats.read_bytes()) == out['telemetry']['flower']['statistics_sha256'],
              'SCIP statistics mismatch')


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
    from ordered.warm import warm, exact_score
    bits, lb = warm(*data)
    put(folder / 'warm.json', dict(stamp, cpu=process_time(), bits=list(bits), score=lb))
    solve = load_arm(arm)
    options = dict(deadline=deadline, warm_bits=bits, warm_score=lb, finish_reserve=2.5)
    if arm in PROOF_ARMS:
        options['proof_path'] = folder / PROOF_FILE
        params = inspect.signature(solve).parameters
        keywords = any(p.kind == p.VAR_KEYWORD for p in params.values())
        for name, value in [('case_key', case_key), ('npz_sha256', expected_npz_sha)]:
            if keywords or (name in params and params[name].kind != inspect.Parameter.POSITIONAL_ONLY):
                options[name] = value
    elif arm == 'C9':
        options['stats_path'] = folder / 'scip_stats.txt'
    out = solve(*data, **options)
    _validate(out, arm, n, lb)
    check(exact_score(*data, out['best_bits']) == out['best_score'], 'score mismatch')
    _artifacts(folder, arm, out)
    check(process_time() < deadline, 'validation overrun')
    put(folder / 'result.json', dict(stamp, cpu=process_time(), outcome=out))
    check(process_time() < deadline, 'result commit overrun')
    return out


def _timing(t):
    check(type(t['rc']) is int and type(t['wall_timeout']) is bool and
          type(t['maxrss_kb']) is int and t['maxrss_kb'] >= 0, 'wait4 fields')
    check(all(type(t[k]) is float and math.isfinite(t[k]) and t[k] >= 0
              for k in ('user', 'system', 'wall')), 'guard clocks')
    cost = t['user'] + t['system']
    wall_overrun = t['wall_timeout'] or t['wall'] > guard120._WALL
    return cost, wall_overrun, t['rc'] == 0 and not wall_overrun and 0 < cost <= guard120._CPU


def _inventory(folder):
    inventory = {}
    for path in sorted(folder.iterdir()):
        check(path.is_file() and not path.is_symlink(), 'unexpected slot entry')
        if path.name not in ('inventory.json', 'receipt.json'):
            inventory[path.name] = digest(path.read_bytes())
    return inventory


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
    if arm in PROOF_ARMS and PROOF_FILE in inventory:
        # Also expose the committed proof hash for joins without the files.
        receipt['proof_sha256'] = inventory[PROOF_FILE]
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
    print('DONE stage2 receipts', flush=True)
    return {name: receipts[name] for name in names}


def _bind(receipt, name, sha, expected):
    check(receipt['slot'] == name and receipt['array'] == sha and
          receipt['manifest'] == expected and fingerprint(receipt['inventory']),
          'unbound receipt at ' + name)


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
    if arm in PROOF_ARMS and row['result']['outcome'] is not None:
        check(fingerprint(row.get('proof_sha256')) and row['proof_sha256'] == inventory.get(PROOF_FILE),
              'changed or missing proof_sha256 at ' + name)
    elif 'proof_sha256' in row:
        check(row['proof_sha256'] == inventory.get(PROOF_FILE), 'changed proof at ' + name)
    observed = _observation(folder, key, arm, sha, row['timing'])
    if row['timing'] is None:
        # A launcher error is recorded by the parent, not in the worker journal.
        check(row['result']['failure'] is not None, 'missing controller failure')
        observed['failure'] = row['result']['failure']
    check(encode(row['result']) == encode(observed), 'changed result at ' + name)
    return row, inventory


def _proof_values_match(report, out):
    return (out is not None and type(report) is dict and report.get('valid') is True
            and report.get('error') is None
            and type(report.get('nodes_checked')) is int and report['nodes_checked'] > 0
            and type(report.get('certified_upper')) is int
            and report['certified_upper'] == out['certified_upper']
            and type(report.get('incumbent_score')) is int
            and report['incumbent_score'] == out['best_score']
            and report.get('certified_closed') is out['certified_closed'])


def _proof_matches(report, row, expected, name, arm, key, sha):
    """Accept only authenticated evidence for this exact attempt."""
    return (_proof_values_match(report, row['result']['outcome'])
            and 'error' in report
            and report.get('manifest') == expected and report.get('slot') == name
            and report.get('arm') == arm and report.get('case_key') == key
            and report.get('npz_sha256') == sha
            and report.get('receipt_sha256') == digest(encode(row))
            and report.get('inventory_sha256') == row['inventory']
            and fingerprint(report.get('proof_sha256'))
            and fingerprint(row.get('proof_sha256'))
            and report['proof_sha256'] == row['proof_sha256'])


def verify_proofs(manifest_path, input_root, arms=PROOF_ARMS):
    """Verify every selected attempt independently, retaining per-slot errors."""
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
            valid=False, certified_upper=None, incumbent_score=None,
            certified_closed=False, nodes_checked=0, error=None)
        if not folder.exists():
            record['error'] = 'missing attempt directory'
            continue
        try:
            row, inventory = _read_receipt(folder, key, arm, sha, expected)
            record.update(receipt_sha256=digest(encode(row)), inventory_sha256=row['inventory'],
                          proof_sha256=inventory.get(PROOF_FILE))
            out = row['result']['outcome']
            check(out is not None, 'unsuccessful worker')
            check(fingerprint(record['proof_sha256']), 'missing proof hash')
            source = Path(input_root) / key / 'canonical.npz'
            check(digest(source.read_bytes()) == sha, 'canonical hash')
            verify = import_module('ckp_stage2.verifier').verify_proof
            proof = verify(source, sha, folder / PROOF_FILE,
                           expected_proof_sha256=record['proof_sha256'])
            check(proof['arm'] == arm and proof['npz_sha256'] == sha and
                  proof['n'] == _case(key)[1] and proof['case_key'] == key,
                  'proof identity mismatch')
            check(_proof_values_match(proof, out), 'proof disagrees with receipt')
            record.update({k: proof[k] for k in ('valid', 'certified_upper', 'incumbent_score',
                                                 'certified_closed', 'nodes_checked')})
        except Exception as exc:
            record['error'] = f'{type(exc).__name__} {exc}'[:300]
    return reports


def _ratio(value):
    return [value.numerator, value.denominator]


def _case_table(arms, prior, rejected=()):
    """Compare every certificate against the same best known feasible score."""
    check(type(prior) is int and prior >= 0, 'invalid prior lower bound')
    valid = [out for out in arms.values() if out is not None]
    lower = max([prior] + [out['best_score'] for out in valid])
    numerical = {}
    upper = dict.fromkeys(arms)
    for out in valid:
        # Retain the independently rescored incumbent and the raw receipt,
        # but never use a rejected proof as a bound or a numerical veto.
        if out['arm'] in rejected:
            continue
        u = out['certified_upper']
        check(u is None or u >= lower, 'inconsistent certified upper')
        upper[out['arm']] = u
        gap = _dual_gap(out['numerical_upper'], lower)
        numerical[out['arm']] = out['numerical_closed'] or (gap is not None and gap < 1 - 1e-6)
        check(out['status'] != 'optimal' or out['best_score'] == lower,
              'optimal status contradicts a feasible score')
    # C9 never supplies an arithmetic bound. A missing LP certificate must
    # not make the comparison easier by silently shrinking the control pool.
    controls = [upper[a] for a in EXTERNAL_CONTROLS if a != 'C9']
    strong = min(controls) if None not in controls else None
    gcr = dict.fromkeys(ARMS[9:])
    if strong is not None and strong > lower:
        for arm in gcr:
            if upper[arm] is not None:
                gcr[arm] = _ratio(Fraction(strong - upper[arm], strong - lower))
    c9 = arms['C9']
    controls_complete = (strong is not None and c9 is not None and
                         c9['status'] in ('optimal', 'timelimit') and 'flower' in c9['telemetry'])
    return dict(L=lower, U_strong=strong, arms=arms, GCR=gcr,
                controls_complete=controls_complete,
                complete=controls_complete and all(upper[a] is not None for a in ARMS[9:]),
                numerical_control_closed=any(numerical.get(a) for a in EXTERNAL_CONTROLS),
                numerical_closed=numerical, certified_upper=upper,
                certified_closed={a: u == lower for a, u in upper.items() if u is not None},
                primal_improvement={o['arm']: o['best_score'] - prior for o in valid})


def _contrast(cases, rival):
    """Positive reductions favor C11. Only mutually open cases enter the median."""
    won, lost, missing = [], [], []
    reductions, delta = {}, {}
    for key, row in cases.items():
        lower, upper = row['L'], row['certified_upper']
        old, new = upper[rival], upper[PRIMARY_CANDIDATE]
        if old is None or new is None:
            missing.append(key)
            continue
        delta[key] = old - new
        if old > lower and new > lower:
            reductions[key] = Fraction(old - new, old - lower)
        elif old > lower:
            won.append(key)
        elif new > lower:
            lost.append(key)
    middle = median(reductions.values()) if reductions else None
    return dict(exclusive_cases=won, lost_cases=lost, missing=missing,
                upper_reduction=delta, mutually_open=len(reductions),
                remaining_gap_reduction={k: _ratio(v) for k, v in reductions.items()},
                median_gap_reduction=_ratio(middle) if middle is not None else None)


def _gates(cases, verified, v1_closures):
    # Permit diagnostic shards and synthetic inputs, but only the original
    # eight exposed R44 cases can establish the pre-registered decision.
    roster_ok = set(cases) == set(KEYS)
    closed = {k for k, r in cases.items() if r['certified_closed'].get(PRIMARY_CANDIDATE)}
    required = set(R44_CLOSURES)
    if v1_closures is not None:
        if isinstance(v1_closures, dict):
            check(all(type(x) is bool for x in v1_closures.values()), 'prior closure flags')
            v1_closures = [k for k, closed_before in v1_closures.items() if closed_before]
        check(isinstance(v1_closures, (list, tuple)) and set(v1_closures) <= cases.keys(),
              'prior closure roster')
        required.update(v1_closures)

    missing_proofs = [k for k in cases if PRIMARY_CANDIDATE not in verified[k]]
    bad_controls = [k for k, row in cases.items() if not row['controls_complete']]
    lost_prior = sorted(required - closed, key=_case)
    gate_a = dict(passed=roster_ok and not (missing_proofs or bad_controls or lost_prior),
                  roster_ok=roster_ok,
                  proofs_verified=len(cases) - len(missing_proofs),
                  unverified=missing_proofs, incomplete_controls=bad_controls,
                  lost_prior_closures=lost_prior)

    # As in R44, numerical closure vetoes exclusivity only. The GCR
    # denominator includes every case with an open arithmetic control gap.
    open_cases, exclusive, veto, tightened = [], [], [], []
    for key, row in cases.items():
        strong, lower = row['U_strong'], row['L']
        if strong is None or strong == lower:
            continue
        open_cases.append(key)
        new = row['certified_upper'][PRIMARY_CANDIDATE]
        if new is not None and 2 * (strong - new) >= strong - lower:
            tightened.append(key)
        if key in closed and row['controls_complete']:
            (veto if row['numerical_control_closed'] else exclusive).append(key)

    v1 = _contrast(cases, 'C10')
    comparable = roster_ok and not v1['missing']
    gate_b = dict(passed=comparable and not bad_controls and len(closed) >= 6 and
                  len(exclusive) >= 2 and 4 * len(tightened) >= 3 * len(open_cases)
                  and not v1['lost_cases'],
                  closed=len(closed), exclusive=len(exclusive), exclusive_cases=exclusive,
                  numerical_veto=veto, strong_open=len(open_cases), tightened=len(tightened),
                  lost_v1_closures=v1['lost_cases'])
    saturated = comparable and len(closed) == 8 and not v1['exclusive_cases']
    improved = (v1['mutually_open'] >= 2 and
                Fraction(*v1['median_gap_reduction']) >= Fraction(3, 10))
    gate_c = dict(passed=comparable and (bool(v1['exclusive_cases']) or improved or saturated),
                  saturated=saturated, vs_c10=v1,
                  contrasts={a: _contrast(cases, a) for a in ('C7', 'C12', 'C13', 'C5')})

    complete = roster_ok and all(row['complete'] for row in cases.values())
    if not complete or missing_proofs:
        decision = 'INCOMPLETE'
    elif all(g['passed'] for g in (gate_a, gate_b, gate_c)):
        decision = 'GO'
    else:
        decision = 'KILL'
    return dict(A=gate_a, B=gate_b, C=gate_c, decision=decision)


def reconcile_stage2(manifest, receipts_by_slot, prior_L, proofs=None, v1_closures=None):
    """Join authenticated receipts. No failed or unverified run leaves the roster."""
    slots = _slots(manifest)
    check(set(receipts_by_slot) <= slots.keys(), 'unexpected slot')
    proofs = {} if proofs is None else proofs
    if isinstance(v1_closures, (set, frozenset)):
        v1_closures = sorted(v1_closures, key=_case)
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

    rejected = {key: [arm for arm in PROOF_ARMS if arm not in ok] for key, ok in verified.items()}
    cases = {key: _case_table(row, prior_L[key], rejected[key]) for key, row in arms.items()}
    gate = _gates(cases, verified, v1_closures)
    return dict(cases=cases, gate=gate, reserved=guard120._CPU * len(slots), cpu=cpu,
                overrun=overrun, wall_overrun=wall_overrun, missing=missing, failed=failed,
                verified=verified, rejected=rejected, manifest=expected,
                receipts={k: digest(encode(v)) for k, v in receipts_by_slot.items()},
                prior_sha256=digest(encode(prior_L)), proofs_sha256=digest(encode(proofs)),
                v1_closures_sha256=digest(encode(v1_closures)) if v1_closures is not None else None)


def _collect(path, prior, proofs=None, v1_closures=None):
    path = Path(path).resolve(strict=True)
    manifest = json.loads(path.read_bytes())
    expected = manifest_digest(manifest)
    receipts = {}
    for name, (key, arm) in _slots(manifest).items():
        folder = path.parent / 'attempts' / name
        if (folder / 'receipt.json').exists():
            receipts[name], _ = _read_receipt(folder, key, arm, manifest['cases'][key], expected)
    return reconcile_stage2(manifest, receipts, json.loads(Path(prior).read_bytes()),
                            json.loads(Path(proofs).read_bytes()) if proofs else None,
                            json.loads(Path(v1_closures).read_bytes()) if v1_closures else None)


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
    join.add_argument('--v1-closures', type=Path)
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
        sys.stdout.buffer.write(encode(_collect(args.manifest, args.prior,
                                                args.proofs, args.v1_closures)))


if __name__ == '__main__':
    _main()
