"""Read the private, verification-only projection on the scheduler. Emit aggregates only."""
import csv
import hashlib
import io
import json
import os
import socket
import sys
from collections import Counter, defaultdict
from pathlib import Path

META = ('Unary36', 'NoWhitening', 'NoPruning', 'NoLowpass')
REF = ('ColdInit-MetaPrior-SURE-ECKG', 'ColdInit-SourceBasisWeak-ECKG', 'ColdPsi-TargetGP-ECKG')
FAC = ('SingleSlotKG', 'SingleSharedFallback', 'CascadeKG')
SUFFIX = ('Trace', 'ColdTarget')
SIZES = {'Inventory_CrossHorizon': 24, 'Traffic_Ingolstadt': 24,
         'Queueing_CrossHorizon': 24, 'OPSD_EuroGrid': 14, 'FACSIZE-Ext': 24}
DIGEST = '9f419a204c0d1baf13f9c83e24ef02da530f763e464761ee32c633779b4f35eb'


def check(test, reason):
    if not test:
        raise ValueError(reason)


def verified(path, digest):
    data = path.read_bytes()
    check(path.resolve(strict=True) == path and hashlib.sha256(data).hexdigest() == digest, 'Digest mismatch')
    return data


def ref_counts(data, summary):
    groups = defaultdict(dict)
    labels = {}
    sums = defaultdict(Counter)
    tasks = defaultdict(set)
    for row in csv.DictReader(io.StringIO(data.decode())):
        domain, arm = row['domain'], row['arm']
        task, stream = int(row['task']), int(row['stream'])
        key = (domain, task, stream)
        check(domain in SIZES and stream in (1, 2) and task in range(1, 111), 'Pair identity')
        check(labels.setdefault(key, row['pair_sha']) == row['pair_sha'] and arm not in groups[key], 'Duplicate')
        cert = row['certified'] == 'True'
        fee = int(row['verification'])
        check(row['certified'] == str(cert) and row['abstained'] == str(not cert)
              and cert == bool(row['slot']) and int(row['online']) == 136+fee
              and int(row['search']) == 136 and fee in (112, 240, 380), 'Counter mismatch')
        groups[key][arm] = int(cert)
        sums[arm].update(streams=1, certified=int(cert), verification=fee, online=136+fee)
        tasks[domain].add(task)
    check({d: len(v) for d,v in tasks.items()} == SIZES and len(set.union(*tasks.values())) == 110
          and len(set(labels.values())) == len(labels) == 220, 'Incomplete roster')
    for (domain, task, stream), cells in groups.items():
        expected = ({a+'-'+s for a in FAC for s in SUFFIX} if domain == 'FACSIZE-Ext' else set(META+REF))
        check(cells.keys() == expected, 'Missing arm')
    check(sums.keys() == summary['arms'].keys() and all(summary['arms'][a][k] == v
          for a,row in sums.items() for k,v in row.items()), 'Summary mismatch')
    return groups


def compare(groups, left, right):
    table = Counter()
    tasks = defaultdict(list)
    for (domain, task, stream), arms in groups.items():
        if left in arms:
            a,b = arms[left],arms[right]
            table[2*a+b] += 1
            tasks[(domain,task)].append(a-b)
    n = 24 if left.endswith(SUFFIX) else 86
    check(len(tasks) == n and all(len(v) == 2 for v in tasks.values()), 'Missing task pair')
    diffs = Counter(sum(v) for v in tasks.values())
    check(table[2]-table[1] == sum(k*v for k,v in diffs.items()), 'Mismatched deltas')
    return dict(left=left, right=right, both=table[3], left_only=table[2], right_only=table[1],
                neither=table[0], task_net=[diffs[i] for i in range(-2,3)])


def main():
    node = socket.gethostname().split('.')[0]
    check(node in ('node001','node002','node003','node004','node005','node006')
          and os.environ.get('SCHEDULEURM_TASK_ID') and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
          and all(os.environ.get(x+'_NUM_THREADS') == '1' for x in ('MKL','OMP','OPENBLAS','NUMEXPR'))
          and [int(os.environ['SCHEDULEURM_CPU_'+x]) for x in
               ('SHARD_START','SHARD_END','TOTAL_ITEMS','WORKERS','SHARD_INDEX','NUM_SHARDS')]
          == [0,1,1,1,0,1], 'Requires one CPU scheduler item')
    release, run, seal = sys.argv[1:]
    root = Path.cwd()/'paper_artifacts/v2_or_controlled_ab_v1/pretruth_report_v1'
    done = json.loads(verified(root/'done.json', DIGEST))
    check(done['observations'] == 1492 and done['status'] == 'descriptive_only'
          and (done['release'], done['run_sha'], done['verification_seal']) == (release, run, seal),
          'Wrong campaign')
    summary = json.loads(verified(root/'summary.json', done['files']['summary.json']))
    groups = ref_counts(verified(root/'pairs.csv', done['files']['pairs.csv']), summary)
    pairs = [(arm,REF[0]) for arm in META]
    for suffix in SUFFIX:
        a,b,c = [arm+'-'+suffix for arm in FAC]
        pairs.extend([(a,b),(b,c)])
    result = dict(task=os.environ['SCHEDULEURM_TASK_ID'], node=node, release=release, run=run,
                  seal=seal, pairs=[compare(groups, *pair) for pair in pairs])
    print('EVIDENCE_JSON', json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
