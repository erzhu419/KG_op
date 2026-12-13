"""Non-invasive 5-way mechanism ablation for H1 under identical guarded 30s CPU rules."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from heapq import heappush
import json
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diagnostic import guard
from diagnostic.identity import check, digest, encode, read
from diagnostic.worker import inputs, put
from ordered.warm import warm, exact_score
from ckp_phase1 import h1_swap_cert as h1

ABLATIONS = (
    'no_swaps',
    'no_branch',
    'no_spectral_shift',
    'no_slice_bound',
    'no_forced_reduce',
)


class _AblatedSearch(h1._Search):
    def __init__(self, mode, data, warm_bits, warm_score, stop):
        check(mode in ABLATIONS, 'unknown ablation mode')
        super().__init__(data, warm_bits, warm_score, stop)
        self.ablation_mode = mode

    def partition(self, anchor):
        if self.ablation_mode not in ('no_spectral_shift', 'no_slice_bound'):
            return super().partition(anchor)
        upper = 0
        stats = self.stats
        drops, adds = anchor.costs
        k_cur = len(anchor.selected)
        for r in range(min(len(drops), len(adds)) + 1):
            h1._check(self.stop)
            extra = anchor.slack - sum(drops[:r]) - sum(adds[:r])
            if extra < 0:
                continue
            stats['cells_total'] += 1
            if r == 0:
                value, items = anchor.value, anchor.selected
            elif r == 1:
                value, items = anchor.exchange()
            else:
                count = h1._count(anchor.costs, r, extra)
                if count <= h1._ENUM_LIMIT and stats['subsets_enumerated'] + count <= h1._ENUM_TOTAL:
                    value, items = anchor.enumerate(r, extra)
                    stats['subsets_enumerated'] += count
                elif self.ablation_mode == 'no_spectral_shift':
                    # Remove barycentric shift, diagonal spectral bound, and slice bound.
                    value, items = self.bounds[k_cur], None
                else:
                    # no_slice_bound: keep Theorem 1 (barycentric + diagonal spectral), drop Theorem 2.
                    value, items = anchor.bound(r, extra), None
            if items is not None:
                stats['cells_enumerated'] += 1
                self.offer(value, items)
            if value <= self.best:
                stats['cells_pruned'] += 1
            upper = max(upper, value)
        return upper

    def swaps(self):
        if self.ablation_mode != 'no_swaps':
            return super().swaps()
        for k in sorted(range(self.k_max + 1), key=self.bounds.__getitem__, reverse=True):
            if self.bounds[k] <= self.best:
                break
            h1._check(self.stop)
            heappush(self.heap, (-self.bounds[k], k, (), tuple(self.problem.order),
                                 self.pivots[k]))

    def child(self, parent, k, fixed, free):
        if self.ablation_mode != 'no_forced_reduce':
            return super().child(parent, k, fixed, free)
        h1._check(self.stop)
        w = self.w
        q = k - len(fixed)
        if q < 0 or q > len(free):
            return
        cap = self.b - sum(w[i] for i in fixed)
        slack = cap - sum(w[i] for i in free[:q])
        if slack < 0:
            return
        p = self.problem
        chosen = fixed + free[:q]
        self.offer(p.expand(chosen)[0], chosen)
        if q == 0 or q == len(free) or parent <= self.best:
            return
        offset, g, h = p.expand(fixed)
        c = g[list(free)]
        pairs = h[np.ix_(free, free)]
        top = 0
        if q >= 3:
            d = p.d[np.ix_(free, free, free)]
            d.partition(len(free) - q + 2, axis=2)
            top = d[:, :, -(q - 2):].sum(axis=2)
        value, impact = h1._baseline(c, pairs, top, [w[i] for i in free], cap, q)
        upper = min(parent, offset + value)
        if upper > self.best:
            pivot = free[max(range(len(free)), key=impact.__getitem__)]
            return -upper, k, fixed, free, pivot

    def branch(self):
        if self.ablation_mode == 'no_branch':
            return
        return super().branch()


def solve_ablation(mode, C, P, D, W, B, *, deadline, warm_bits, warm_score, finish_reserve=1.5):
    start = process_time()
    search = _AblatedSearch(mode, (C, P, D, W, B), warm_bits, warm_score,
                            deadline - finish_reserve - 0.015)
    result = search.run()
    search.times['total'] = process_time() - start
    result['arm'] = f'H1_{mode}'
    result['telemetry']['ablation_mode'] = mode
    return result


def worker_main(case_key, mode, expected_sha, input_root, out_dir):
    deadline = guard.child_limits()
    folder = Path(out_dir)
    stamp = dict(case_key=case_key, mode=mode, array=expected_sha)
    put(folder / 'start.json', dict(stamp, cpu=process_time()))
    blob = (Path(input_root) / case_key / 'canonical.npz').read_bytes()
    data = inputs(blob, expected_sha, case_key)
    bits, lb = warm(*data)
    bits_list = list(map(int, bits))
    put(folder / 'warm.json', dict(stamp, cpu=process_time(), score=int(lb), bits=bits_list))
    out = solve_ablation(mode, *data, deadline=deadline, warm_bits=bits_list,
                         warm_score=int(lb), finish_reserve=1.5)
    score = exact_score(*data, out['best_bits'])
    check(score == out['best_score'] >= lb, 'ablation rescore mismatch')
    check(type(out['certified_upper']) is int and out['certified_upper'] >= score, 'bad certified upper')
    check(process_time() < deadline, 'validation overrun')
    put(folder / 'result.json', dict(stamp, cpu=process_time(), outcome=out))
    check(process_time() < deadline, 'result commit overrun')


def driver_main(manifest_path, input_root, start, end, workers):
    mpath = Path(manifest_path).resolve(strict=True)
    manifest = json.loads(mpath.read_bytes())
    slots = manifest['slots']
    check(0 <= start < end <= len(slots) and 1 <= workers <= end - start, 'bad shard')
    attempts = mpath.parent / 'attempts'
    attempts.mkdir(mode=0o700, exist_ok=True)

    def one(idx):
        name = slots[idx]
        key, mode = manifest['slot_map'][name]
        folder = attempts / name
        folder.mkdir(mode=0o700, exist_ok=False)
        cmd = [sys.executable, '-I', '-B', '-u', str(Path(__file__).resolve()),
               'worker', key, mode, manifest['cases'][key], str(input_root), str(folder)]
        timing = guard.run_one(cmd, folder, folder / 'worker.log')
        cost = timing['user'] + timing['system']
        res_file = folder / 'result.json'
        outcome = None
        if (timing['rc'] == 0 and not timing['wall_timeout'] and timing['wall'] <= guard._WALL
                and 0 < cost <= guard._CPU and res_file.exists()):
            row = read(res_file.read_bytes())
            if row['cpu'] < guard._DEADLINE:
                outcome = row['outcome']
        receipt = encode(dict(slot=name, key=key, mode=mode, timing=timing, outcome=outcome))
        with (folder / 'receipt.json').open('xb') as f:
            f.write(receipt)
        return name, digest(receipt), outcome['status'] if outcome else 'failed'

    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(one, i) for i in range(start, end)]
        for fut in as_completed(futs):
            try:
                name, sha, tag = fut.result()
                print('RECEIPT', name, sha, tag, flush=True)
            except Exception as exc:
                errors.append(type(exc).__name__)
    check(not errors, f'ablation shard errors: {len(errors)}')
    print('DONE ablation receipts', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'worker':
        os.chdir(os.environ['SLOT_DIRECTORY'])
        try:
            worker_main(*sys.argv[2:7])
        except Exception as exc:
            put(Path('failure.json'), dict(kind=type(exc).__name__, detail=str(exc)[:240], cpu=process_time()))
            raise
    elif sys.argv[1] == 'run':
        driver_main(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
