"""Guarded, single-attempt confirmation slots for the two Track B tiers.

The manifest maps case keys to NPZ digests under "cases" and specifies
"tier", "input_mode" and "cpu" (120). Run [START, END) in (n, density, index)
order, then ARMS order. Retain attempts/ beside the manifest. Archive the
receipt and inventory digests printed by run. Authenticate the independent
verify-proofs output externally.
Reconcile replays the journals and joins that report, without solving again.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from time import process_time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Isolated (-I) worker.
from ckp_confirm.confirm_stats import ARMS, EXTERNAL_ARITH, PROOF_ARMS, evaluate_confirm_gates
from ckp_stage2 import guard120
from ckp_stage2.harness_s2 import _bind, _case, _dual_gap, _inventory, _timing, manifest_digest
from ckp_stage2b import harness_s2b as journal
from diagnostic.identity import check, digest, encode, fingerprint
from diagnostic.worker import put

PROOF_FILE = journal.PROOF_FILE
STATS_FILE = journal.STATS_FILE
_INPUT_MODES = {'tier1_classical': 'tier1_exact', 'tier2_fresh': 'tier2_rounded'}
FROZEN_SCIP_CONFIG = {
    'pyscipopt': '6.2.1',
    'scip': [10, 0, 3],
    'flower': {
        'delay': False, 'delaystandard': False, 'expbackoff': 4, 'freq': 1,
        'maxbounddist': 1.0, 'maxoneflower': 10000000, 'maxstandard': 0,
        'maxtwoflower': 10000000, 'maxuselessoneflower': 1,
        'maxuselesstwoflower': 1, 'minnoverlaps': 1, 'priority': 100000,
        'scanand': True, 'scanproduct': False,
    },
    'context': {
        'constraints/and/linearize': False, 'constraints/and/sepafreq': 1,
        'presolving/maxrounds': -1, 'separating/maxcuts': 100,
        'separating/maxcutsroot': 2000, 'separating/maxrounds': -1,
        'separating/maxroundsroot': -1, 'separating/maxruns': -1,
    },
}


def _flower_complete_confirm(out):
    """Pin versions, every parameter and stage in addition to the frozen schema."""
    if type(out) is not dict or type(out.get('telemetry')) is not dict:
        return False
    report = out['telemetry'].get('flower')
    # The journal checks exact key sets and types (including bool vs int),
    # early timeout semantics, the statistics hash and all 11 counter invariants.
    return (type(report) is dict and out.get('status') in ('optimal', 'timelimit')
            and report.get('config') == FROZEN_SCIP_CONFIG
            and type(report.get('stage')) is int and 3 <= report['stage'] <= 10
            and journal._flower_complete(out))


def _solve_c13(*data, deadline, finish_reserve=2.5, **options):
    """Mirror controls_s2b.solve_c13 without loading either external solver."""
    from ckp_stage2.h1_v2 import solve_c13
    started = process_time()
    out = solve_c13(*data, deadline=deadline, finish_reserve=finish_reserve, **options)
    info = out['telemetry']
    cutoff = deadline - finish_reserve - 0.5
    elapsed = info.get('stage_times', {}).get('total', 0)
    if out['certified_closed']:
        reason = 'certified'
    elif process_time() >= cutoff or started + elapsed >= cutoff:
        reason = 'cpu_cutoff'
    elif max(info.get('route_b_subsets', 0), info.get('subsets_enumerated', 0)) >= 1_500_000:
        reason = 'enum_cap'
    else:
        reason = 'no_eligible_cell'
    if reason in ('enum_cap', 'no_eligible_cell'):
        out['status'] = 'incomplete'
    info['termination_reason'] = reason
    return out


def load_arm(arm):
    """Delay all numerical imports until after child_limits()."""
    check(arm in ARMS, 'unknown arm')
    if arm == 'S':
        from ckp_stage2b.swapcert import solve_s
        return solve_s
    if arm == 'C13':
        return _solve_c13
    module = 'ckp_stage2.h1_v2' if arm in PROOF_ARMS else 'ckp_stage2b.controls_s2b'
    return getattr(import_module(module), 'solve_' + arm.lower())


def _order(key):
    density, n, index = _case(key)
    return n, density, index


def _slots(manifest):
    check(type(manifest) is dict, 'expected manifest object')
    cases = manifest.get('cases')
    check(type(cases) is dict and cases and all(type(k) is str and fingerprint(v)
                                               for k, v in cases.items()), 'case hashes')
    check(len(set(cases.values())) == len(cases), 'duplicate case')
    check(type(manifest.get('cpu')) is int and manifest['cpu'] == guard120._CPU, 'CPU ceiling')
    check(type(manifest.get('tier')) is str and manifest['tier'] in _INPUT_MODES and
          manifest.get('input_mode') == _INPUT_MODES[manifest['tier']], 'tier or input mode')
    pairs = ((key, arm) for key in sorted(cases, key=_order) for arm in ARMS)
    slots = {f'{i:03d}_{key}_{arm}': (key, arm) for i, (key, arm) in enumerate(pairs)}
    check(manifest.get('slots', list(slots)) == list(slots), 'slot order')
    return slots


def worker_main(case_key, arm, expected_npz_sha, input_root, out_dir, input_mode):
    deadline = guard120.child_limits()
    folder = Path(out_dir)
    stamp = dict(case_key=case_key, arm=arm, array=expected_npz_sha)
    put(folder / 'start.json', dict(stamp, cpu=process_time()))
    _, n, _ = _case(case_key)
    check(arm in ARMS and input_mode in _INPUT_MODES.values(), 'arm or input mode')
    from ckp_confirm.canonical_v2 import inputs_v2
    blob = (Path(input_root) / case_key / 'canonical.npz').read_bytes()
    c, p, d, w, b = inputs_v2(blob, expected_npz_sha, case_key, mode=input_mode)
    data = c, p, d, w, int(b)
    for array in data[:-1]:
        array.setflags(write=False)
    from ckp_stage2b.warm_s2b import warm_s2b
    from ordered.warm import exact_score
    bits, lower = warm_s2b(*data)
    put(folder / 'warm.json', dict(stamp, cpu=process_time(), bits=bits, score=lower))
    reserve = 12.0 if arm == 'C6' else 6.0 if arm in ('C8P', 'C9P') else 2.5
    options = dict(deadline=deadline, warm_bits=bits, warm_score=lower, finish_reserve=reserve)
    if arm in PROOF_ARMS:
        options.update(proof_path=folder / PROOF_FILE, case_key=case_key,
                       npz_sha256=expected_npz_sha)
    elif arm == 'C9P':
        options['stats_path'] = folder / STATS_FILE
    out = load_arm(arm)(*data, **options)
    journal._validate(out, arm, n, lower)
    check(exact_score(*data, out['best_bits']) == out['best_score'], 'score mismatch')
    if arm == 'C9P' and out['status'] != 'incomplete':
        check(_flower_complete_confirm(out), 'SCIP configuration or stage mismatch')
    journal._artifacts(folder, arm, out)
    check(process_time() < deadline, 'validation overrun')
    put(folder / 'result.json', dict(stamp, cpu=process_time(), outcome=out))
    check(process_time() < deadline, 'result commit overrun')
    return out


def _attempt(slot, key, arm, sha, expected, source, folder, input_mode):
    folder.mkdir(mode=0o700, exist_ok=False)
    flags = ['-O'] if sys.flags.optimize else []
    cmd = [sys.executable, '-I', '-B', *flags, '-u', str(Path(__file__).resolve()),
           'worker', key, arm, sha, str(source), str(folder), input_mode]
    controller_error = None
    try:
        timing = guard120.run_one(cmd, folder, folder / 'worker.log')
    except Exception as exc:
        timing, controller_error = None, exc
    # Reuse the frozen on-disk format, including partial evidence on failures.
    result = journal._observation(folder, key, arm, sha, timing)
    if controller_error is not None:
        result['failure'] = f'{type(controller_error).__name__} {controller_error}'[:300]
    inventory = _inventory(folder)
    put(folder / 'inventory.json', inventory)
    receipt = dict(slot=slot, array=sha, manifest=expected, inventory=digest(encode(inventory)),
                   timing=timing, result=result)
    if arm in PROOF_ARMS:
        receipt['proof_sha256'] = inventory.get(PROOF_FILE)
    put(folder / 'receipt.json', receipt)
    if controller_error is not None:
        raise controller_error
    return receipt


def _read_json(path):
    from ckp_stage2.verifier import _invalid_number, _json_object
    return json.loads(Path(path).read_bytes(), object_pairs_hook=_json_object,
                      parse_constant=_invalid_number)


def driver_main(manifest_path, input_root, start, end, workers):
    """Claim each requested slot once. Never reschedule failed workers."""
    path = Path(manifest_path).resolve(strict=True)
    source = Path(input_root).resolve(strict=True)
    manifest = _read_json(path)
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
                              expected, source, base / name, manifest['input_mode'])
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
    return {name: receipts[name] for name in names}


def _proof_matches(report, row, expected, name, arm, key, sha):
    """Require all eight bindings, exact receipt values and replay counters."""
    if arm not in PROOF_ARMS or not journal._proof_matches(
            report, row, expected, name, arm, key, sha):
        return False
    # The journal also checks S's final_rule_counts against the replay. Its
    # search-wide slice counter, however, need not equal the final tree's.
    from ckp_stage2b.verifier_v2 import _MODES, _RULES
    rules, modes = report['rule_counts'], report['slice_mode_counts']
    return (rules.keys() <= _RULES[arm] and sum(rules.values()) == report['nodes_checked']
            and modes.keys() <= set(_MODES[arm])
            and sum(modes.values()) <= rules.get('dual_group_spectral', 0)
            and (report['cond_slice_checks'] == 0 or modes.get('cond_dual_group', 0) > 0))


def verify_proofs(manifest_path, input_root, arms=PROOF_ARMS):
    """Replay authenticated proof bytes independently and retain per-slot failures."""
    if isinstance(arms, str):
        arms = arms.split(',')
    check(arms and set(arms) <= set(PROOF_ARMS), 'expected proof arms')
    path = Path(manifest_path).resolve(strict=True)
    manifest = _read_json(path)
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
            row, inventory = journal._read_receipt(folder, key, arm, sha, expected)
            record.update(receipt_sha256=digest(encode(row)), inventory_sha256=row['inventory'],
                          proof_sha256=inventory.get(PROOF_FILE))
            check(row['result']['outcome'] is not None, 'unsuccessful worker')
            from ckp_confirm.verifier_confirm import verify_proof_confirm
            blob = (Path(input_root) / key / 'canonical.npz').read_bytes()
            proof = verify_proof_confirm(blob, sha, folder / PROOF_FILE,
                                         input_mode=manifest['input_mode'],
                                         expected_proof_sha256=record['proof_sha256'])
            schema = 'ckp_stage2_proof_v2' if arm == 'S' else 'ckp_stage2_proof_v1'
            check(proof['schema'] == schema and proof['arm'] == arm and proof['case_key'] == key
                  and proof['npz_sha256'] == sha and proof['n'] == _case(key)[1],
                  'proof identity mismatch')
            record.update({k: proof[k] for k in (
                'valid', 'certified_upper', 'incumbent_score', 'certified_closed',
                'nodes_checked', 'incumbent_bits', 'per_k_bounds', 'rule_counts',
                'slice_mode_counts', 'cond_slice_checks')})
            check(_proof_matches(record, row, expected, name, arm, key, sha),
                  'proof disagrees with receipt')
        except Exception as exc:
            record.update(valid=False, error=f'{type(exc).__name__} {exc}'[:300])
    return reports


def _arm_row(arm, receipt, n, proof):
    """Expose timing, status and independent evidence even for a partial roster."""
    timing = receipt['timing'] if receipt else None
    result = receipt['result'] if receipt else {}
    cost, wall_overrun, valid = _timing(timing) if timing is not None else (None, False, False)
    out = result.get('outcome')
    last = result.get('last_cpu')
    warm, score = result.get('warm_sha'), result.get('warm_score')
    valid = (valid and result.get('failure') is None and out is not None
             and type(last) is float and 0 <= last < guard120._DEADLINE and last <= cost + 0.01
             and fingerprint(warm) and type(score) is int and score >= 0)
    if valid:
        journal._validate(out, arm, n, score)
    else:
        out = {}
        proof = None
    info = out.get('telemetry', {})
    row = dict(arm=arm, receipt_valid=valid, failure=result.get('failure'),
               status=out.get('status'), certified_closed=out.get('certified_closed'),
               numerical_closed=out.get('numerical_closed'), best_score=out.get('best_score'),
               certified_upper=out.get('certified_upper'), numerical_upper=out.get('numerical_upper'),
               child_cpu=cost, internal_cpu=info.get('stage_times', {}).get('total'),
               maxrss_kb=timing['maxrss_kb'] if timing else None, warm_score=score, warm_sha=warm,
               overrun=cost is not None and cost > guard120._CPU, wall_overrun=wall_overrun,
               telemetry=info)
    if arm in PROOF_ARMS:
        row.update(proof_verified=proof is not None,
                   per_k_bounds=proof['per_k_bounds'] if proof else None)
    if arm == 'S':
        row.update(branch_nodes=info.get('branch_nodes'),
                   verified_rule_counts=proof['rule_counts'] if proof else None,
                   cond_slice_checks=proof['cond_slice_checks'] if proof else None,
                   exploratory_same_node=info.get('same_node_summary'))
    elif arm == 'C13':
        row['termination_reason'] = info.get('termination_reason')
    elif arm == 'C6':
        row['interruption'] = info.get('interruption')
    elif arm == 'C8P':
        row.update({k: info.get(k) for k in (
            'lp1_status', 'rlt2_status', 'cert_8a', 'cert_8b', 'rlt2_solver')})
        upper = row['certified_upper']
        sources = (('8A', row['cert_8a']), ('8B', row['cert_8b']))
        row['bound_source'] = '+'.join(label for label, value in sources
                                       if value is not None and value == upper) or None
    elif arm == 'C9P':
        flower = info.get('flower') or {}
        counts = flower.get('counts') or {}
        row.update(stage=flower.get('stage'), flower_calls=counts.get('calls'),
                   flower_cuts_applied=counts.get('cuts_applied'),
                   flower_unavailable=flower.get('unavailable'))
    return row


def _c9p_complete(arms):
    """Reject numerical evidence contradicted by a rescored feasible solution."""
    scip = arms['C9P']
    if not scip['receipt_valid'] or not _flower_complete_confirm(scip):
        return False
    # Keep the frozen dual tolerance. Only SCIP's own closure can veto S.
    lower = max(row['best_score'] for row in arms.values() if row['receipt_valid'])
    try:
        _dual_gap(scip['numerical_upper'], lower)
    except ValueError:
        return False
    return not scip['numerical_closed'] or scip['best_score'] == lower


def reconcile_confirm(manifest, receipts_by_slot, proofs=None):
    """Join authenticated records. Missing, failed and rejected slots stay visible."""
    slots = _slots(manifest)
    check(set(receipts_by_slot) <= slots.keys(), 'unexpected slot')
    proofs = {} if proofs is None else proofs
    check(type(proofs) is dict and set(proofs) <= {name for name, (_, arm) in slots.items()
                                                   if arm in PROOF_ARMS}, 'unexpected proof slot')
    expected = manifest_digest(manifest)
    cases = {key: dict(n=_case(key)[1], arms={}) for key in sorted(manifest['cases'], key=_order)}
    verified = {key: [] for key in cases}
    overrun, wall_overrun, missing, failed = [], [], [], []
    cpu = 0.0
    for name, (key, arm) in slots.items():
        receipt = receipts_by_slot.get(name)
        proof = None
        if receipt is None:
            missing.append(name)
        else:
            sha = manifest['cases'][key]
            _bind(receipt, name, sha, expected)
            if name in proofs and _proof_matches(proofs[name], receipt, expected, name, arm, key, sha):
                proof = proofs[name]
        case = cases[key]
        row = case['arms'][arm] = _arm_row(arm, receipt, case['n'], proof)
        cpu += row['child_cpu'] or 0.0
        if row['overrun']:
            overrun.append(name)
        if row['wall_overrun']:
            wall_overrun.append(name)
        if receipt is not None and not row['receipt_valid']:
            failed.append(name)
        if row.get('proof_verified'):
            verified[key].append(arm)

    for case in cases.values():
        case['c9p_complete'] = _c9p_complete(case['arms'])
    rejected = {key: [arm for arm in PROOF_ARMS if arm not in ok] for key, ok in verified.items()}
    gate = evaluate_confirm_gates(cases, verified, tier=manifest['tier'])
    return dict(tier=manifest['tier'], input_mode=manifest['input_mode'], manifest=expected,
                cases=cases, gate=gate, verified=verified, rejected=rejected,
                reserved=guard120._CPU * len(slots), cpu=cpu, overrun=overrun,
                wall_overrun=wall_overrun, missing=missing, failed=failed,
                receipts={k: digest(encode(v)) for k, v in receipts_by_slot.items()},
                inventories={k: v['inventory'] for k, v in receipts_by_slot.items()},
                proofs_sha256=digest(encode(proofs)))


reconcile = reconcile_confirm


def _collect(path, proofs=None):
    """Recompute every inventory, journal outcome, proof hash and SCIP statistics."""
    path = Path(path).resolve(strict=True)
    manifest = _read_json(path)
    expected = manifest_digest(manifest)
    receipts = {}
    for name, (key, arm) in _slots(manifest).items():
        folder = path.parent / 'attempts' / name
        if (folder / 'receipt.json').exists():
            receipts[name], _ = journal._read_receipt(folder, key, arm, manifest['cases'][key],
                                                       expected)
    return reconcile_confirm(manifest, receipts, _read_json(proofs) if proofs else None)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    run = commands.add_parser('run')
    run.add_argument('manifest')
    run.add_argument('input_root')
    for arg in ('start', 'end', 'workers'):
        run.add_argument(arg, type=int)
    worker = commands.add_parser('worker')
    for arg in ('case_key', 'arm', 'sha', 'input_root', 'out_dir', 'input_mode'):
        worker.add_argument(arg)
    verify = commands.add_parser('verify-proofs')
    verify.add_argument('manifest', type=Path)
    verify.add_argument('input_root', type=Path)
    verify.add_argument('--arms', default=','.join(PROOF_ARMS))
    join = commands.add_parser('reconcile')
    join.add_argument('manifest', type=Path)
    join.add_argument('--proofs', type=Path)
    args = parser.parse_args(argv)
    if args.action == 'worker':
        os.chdir(os.environ['SLOT_DIRECTORY'])
        check(Path.cwd() == Path(args.out_dir), 'slot directory mismatch')
        try:
            worker_main(args.case_key, args.arm, args.sha, args.input_root, args.out_dir,
                        args.input_mode)
        except Exception as exc:
            put(Path('failure.json'), dict(kind=type(exc).__name__, detail=str(exc)[:240],
                                           cpu=process_time()))
            raise
    elif args.action == 'run':
        driver_main(args.manifest, args.input_root, args.start, args.end, args.workers)
    elif args.action == 'verify-proofs':
        sys.stdout.buffer.write(encode(verify_proofs(args.manifest, args.input_root, args.arms)))
    else:
        sys.stdout.buffer.write(encode(_collect(args.manifest, args.proofs)))


if __name__ == '__main__':
    main()
