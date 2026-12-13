"""One fresh, guarded process per Phase-1 arm.

The JSON manifest has a "cases" map from d_n_i to canonical NPZ SHA256.
Slots run in numeric case order, then ARMS order, indexed from zero.
Use `harness.py run MANIFEST INPUT_ROOT START END WORKERS` for [START, END).
Each exclusive attempt directory lives beside the manifest under attempts/.
`harness.py reconcile MANIFEST PRIOR` reads those receipts and a JSON map
of independently verified case lower bounds. The caller authenticates the
manifest, prior evidence and returned receipt hashes as in R43.

The eight-case gate uses exact ratios [numerator, denominator]. The optional
manifest["ablation"] map (CLI: --ablation FILE) is separate evidence supplied
at reconciliation, excluded from the frozen run identity. Each boolean
records whether removing that candidate's mechanism clearly degraded
performance. Authenticate it independently. A quantitative pass without
this evidence remains pending.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from importlib import import_module
import json
import math
import os
from pathlib import Path
import re
import sys
from time import process_time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Also support isolated (-I) script execution.
from diagnostic import guard
from diagnostic.identity import check, digest, encode, fingerprint, read
from diagnostic.worker import inputs, put

ARMS = ('B1', 'B2', 'B3', 'B4', 'H1', 'H2')
CONTROLS, CANDIDATES = ARMS[:4], ARMS[4:]


def load_arm(arm):
    """Keep NumPy and solver imports inside the charged worker."""
    check(arm in ARMS, 'unknown arm')
    package = __package__ or 'ckp_phase1'
    if arm in CONTROLS:
        return getattr(import_module(package + '.controls'), 'solve_' + arm.lower())
    module = {'H1': 'h1_swap_cert', 'H2': 'h2_dual_proj'}[arm]
    return import_module(package + '.' + module).solve_arm


def _case(key):
    check(re.fullmatch(r'[0-9]+_[0-9]+_[0-9]+', key), 'case key')
    density, n, index = map(int, key.split('_'))
    check(0 <= density <= 100 and n > 0, 'density or size')
    return density, n, index


def _slots(manifest):
    cases = manifest['cases']
    check(cases and all(map(fingerprint, cases.values())), 'case hashes')
    check(len(set(cases.values())) == len(cases), 'duplicate case')
    pairs = [(key, arm) for key in sorted(cases, key=_case) for arm in ARMS]
    slots = {f'{i:02d}_{key}_{arm}': (key, arm) for i, (key, arm) in enumerate(pairs)}
    check(manifest.get('slots', list(slots)) == list(slots), 'slot order')
    return slots


def manifest_digest(manifest):
    """Bind every run field, allowing later independent ablation evidence."""
    return digest(encode({k: v for k, v in manifest.items() if k != 'ablation'}))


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
    check(out['arm'] == arm and type(out['telemetry']) is dict, 'arm or telemetry')
    score, upper, dual = out['best_score'], out['certified_upper'], out['numerical_upper']
    check(type(score) is int and score >= lower, 'incumbent below warm score')
    _bits(out['best_bits'], n)
    check(upper is None or (type(upper) is int and upper >= score), 'certified upper')
    gap = _dual_gap(dual, score)
    check(out['status'] in ('certified', 'optimal', 'timelimit', 'incomplete'), 'status')
    check(out['certified_closed'] is (upper == score), 'certified closure')
    if out['status'] == 'optimal' or out['numerical_closed'] is True:
        check(gap is not None and gap < 1, 'inconsistent optimal dual')
    numerical = out['status'] == 'optimal' or (gap is not None and gap < 1 - 1e-6)
    # The certificate-only candidates may report their exact closure here.
    check(out['numerical_closed'] is numerical or
          (arm in CANDIDATES and out['numerical_closed'] is (upper == score)),
          'numerical closure')
    encode(out)  # Also reject non-finite or unserializable telemetry.


def worker_main(case_key, arm, expected_npz_sha, input_root, out_dir):
    deadline = guard.child_limits()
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
    out = load_arm(arm)(*data, deadline=deadline, warm_bits=bits, warm_score=lb,
                        finish_reserve=1.5)
    _validate(out, arm, n, lb)
    check(exact_score(*data, out['best_bits']) == out['best_score'], 'score mismatch')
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
    wall_overrun = t['wall_timeout'] or t['wall'] > guard._WALL
    return cost, wall_overrun, t['rc'] == 0 and not wall_overrun and 0 < cost <= guard._CPU


def _inventory(folder):
    return {p.name: digest(p.read_bytes()) for p in sorted(folder.iterdir())
            if p.name not in ('inventory.json', 'receipt.json')}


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
        check(result['last_cpu'] < guard._DEADLINE, 'late result')
        check(result['last_cpu'] <= cost + 0.01, 'inconsistent worker clock')
        _validate(outcome, arm, _case(key)[1], result['warm_score'])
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
        timing = guard.run_one(cmd, folder, folder / 'worker.log')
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
    print('DONE phase1 receipts', flush=True)
    return {name: receipts[name] for name in names}


def _case_table(arms, prior):
    check(type(prior) is int and prior >= 0, 'invalid prior lower bound')
    valid = [out for out in arms.values() if out is not None]
    lower = max([prior] + [out['best_score'] for out in valid])
    numerical = {}
    for out in valid:
        u, d = out['certified_upper'], out['numerical_upper']
        check(u is None or u >= lower, 'inconsistent certified upper')
        gap = _dual_gap(d, lower)
        numerical[out['arm']] = out['numerical_closed'] or (gap is not None and gap < 1 - 1e-6)
        check(out['status'] != 'optimal' or out['best_score'] == lower,
              'optimal status contradicts a feasible score')
    upper = {a: out and out['certified_upper'] for a, out in arms.items()}
    controls = [upper[a] for a in CONTROLS]
    baseline = min(controls) if None not in controls else None
    gcr = dict.fromkeys(CANDIDATES)
    if baseline is not None and baseline > lower:
        for h in CANDIDATES:
            if upper[h] is not None:
                ratio = Fraction(baseline - upper[h], baseline - lower)
                gcr[h] = [ratio.numerator, ratio.denominator]
    return dict(L=lower, U_B=baseline, arms=arms, GCR=gcr, complete=None not in upper.values(),
                numerical_control_closed=any(numerical.get(a) for a in CONTROLS),
                numerical_closed=numerical, certified_upper=upper,
                certified_closed={a: u == lower for a, u in upper.items() if u is not None},
                upper_reduction={h: baseline - upper[h] for h in CANDIDATES
                                 if baseline is not None and upper[h] is not None},
                primal_improvement={o['arm']: o['best_score'] - prior for o in valid})


def _gate(cases, candidate, ablation):
    check(ablation is None or type(ablation) is bool, 'ablation evidence')
    certs = tightened = closed = near = regressions = veto = 0
    for row in cases.values():
        b, lower, h = row['U_B'], row['L'], row['certified_upper'][candidate]
        if h is None:
            continue
        certs += 1
        if b is None:
            continue
        if b == lower:
            regressions += h > lower
            continue
        tightened += 2 * (b - h) >= b - lower
        # Numerical control closure vetoes a claim of new closure, but
        # never supplies an arithmetic upper or changes the GCR.
        if row['numerical_control_closed']:
            veto += 1
            continue
        closed += h == lower
        near += h < b and 200 * (h - lower) <= lower
    if len(cases) != 8 or any(row['U_B'] is None for row in cases.values()):
        decision = 'INCOMPLETE'
    elif certs != 8 or tightened < 6 or max(closed, near) < 2 or regressions or ablation is False:
        decision = 'KILL'
    else:
        decision = 'GO' if ablation else 'PENDING_ABLATION'
    return dict(decision=decision, certificates=certs, tightened=tightened,
                compliant=sum(row['arms'][candidate] is not None for row in cases.values()),
                new_closed=closed, near_closed=near, regressions=regressions,
                numerical_veto=veto, ablation=ablation)


def reconcile_phase1(manifest, receipts_by_slot, prior_L):
    """Join authenticated receipts. Missing and failed slots stay in the denominator."""
    slots = _slots(manifest)
    check(set(receipts_by_slot) <= slots.keys(), 'unexpected slot')
    expected = manifest_digest(manifest)
    arms = {key: dict.fromkeys(ARMS) for key in manifest['cases']}
    starts = {key: set() for key in arms}
    overrun, wall_overrun, missing, failed = [], [], [], []
    cpu = 0.0
    for name, (key, arm) in slots.items():
        if name not in receipts_by_slot:
            missing.append(name)
            continue
        row = receipts_by_slot[name]
        check(row['slot'] == name and row['array'] == manifest['cases'][key] and
              row['manifest'] == expected and fingerprint(row['inventory']), 'unbound receipt')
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
            if cost > guard._CPU:
                overrun.append(name)
            if wall:
                wall_overrun.append(name)
        out = result['outcome']
        if not valid or result['failure'] is not None:
            check(out is None, 'failed attempt retained a score')
            failed.append(name)
            continue
        last = result['last_cpu']
        check(result['warm_sha'] and type(last) is float and 0 <= last < guard._DEADLINE
              and last <= cost + 0.01, 'invalid worker record')
        _validate(out, arm, _case(key)[1], result['warm_score'])
        arms[key][arm] = out

    cases = {key: _case_table(row, prior_L[key]) for key, row in arms.items()}
    gate = {h: _gate(cases, h, manifest.get('ablation', {}).get(h)) for h in CANDIDATES}
    decisions = {g['decision'] for g in gate.values()}
    gate['decision'] = next(s for s in ('GO', 'PENDING_ABLATION', 'INCOMPLETE', 'KILL')
                            if s in decisions)
    gate['controls_closed'] = sum(row['U_B'] == row['L'] for row in cases.values())
    gate['early_stop'] = len(cases) == 8 and gate['controls_closed'] >= 7
    return dict(cases=cases, gate=gate, reserved=guard._CPU * len(slots), cpu=cpu,
                overrun=overrun, wall_overrun=wall_overrun, missing=missing, failed=failed)


def _collect(path, prior, ablation=None):
    manifest = json.loads(path.read_bytes())
    if ablation:
        manifest['ablation'] = json.loads(ablation.read_bytes())
    receipts = {}
    for name, (key, arm) in _slots(manifest).items():
        folder = path.parent / 'attempts' / name
        if not (folder / 'receipt.json').exists():
            continue
        row = read((folder / 'receipt.json').read_bytes())
        inventory = (folder / 'inventory.json').read_bytes()
        check(digest(inventory) == row['inventory'] and read(inventory) == _inventory(folder),
              'changed inventory at ' + name)
        if row['timing'] is not None:
            observed = _observation(folder, key, arm, manifest['cases'][key], row['timing'])
            check(encode(row['result']) == encode(observed), 'changed result at ' + name)
        receipts[name] = row
    return reconcile_phase1(manifest, receipts, json.loads(prior.read_bytes()))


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
    join = commands.add_parser('reconcile')
    join.add_argument('manifest', type=Path)
    join.add_argument('prior', type=Path)
    join.add_argument('--ablation', type=Path)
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
    else:
        sys.stdout.buffer.write(encode(_collect(args.manifest, args.prior, args.ablation)))


if __name__ == '__main__':
    _main()
