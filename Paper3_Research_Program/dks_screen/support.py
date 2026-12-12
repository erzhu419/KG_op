"""Test complete positive supports, using only graph identities and fixed-depth colorings."""
import hashlib
import json
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

MANIFEST = '3f416a96f570d25b81365faff01f1ca09cbca49200e723b095bf892c3e5b0905'


def check(condition, label):
    if not condition:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def graph(raw, n, k):
    p, d = raw['P'], raw['D']
    check(int(raw['B']) == k and (raw['W'] == 1).all() and not raw['C'].any(), 'weights')
    check(p.shape == (n,n) and d.shape == (n,n,n), 'shape')
    check(np.array_equal(p, p.T) and not np.diag(p).any() and np.isin(p,[0,1]).all(), 'edges')
    check(np.array_equal(d, p[:,:,None]*p[:,None,:]*p[None,:,:]), 'triangle orientations')
    return {i:set(map(int, np.flatnonzero(p[i]))) for i in range(n)}


def coloring(adj, vertices):
    colors = {}
    todo = set(vertices)
    available = {i: set() for i in todo}
    while todo:
        v = max(todo, key=lambda i:(len(available[i]),len(adj[i]&todo),-i))
        todo.remove(v)
        c = next(j for j in range(len(vertices)) if j not in available[v])
        colors[v] = c
        for w in adj[v] & todo:
            available[w].add(c)
    return colors


def certificate(adj, vertices, need, depth=0):
    """Each clique is counted under its first member in a fixed ordering."""
    colors = coloring(adj, vertices)
    if len(set(colors.values())) < need or depth == 2:
        return {'colors':sorted(colors.items())}
    order = sorted(vertices, key=lambda i:(len(adj[i] & vertices),i))
    return {'order':order, 'parts':[certificate(adj, adj[i]&set(order[j+1:]), need-1, depth+1)
                                   for j,i in enumerate(order)]}


def verify(adj, vertices, proof):
    if 'colors' in proof:
        colors = dict(proof['colors'])
        check(set(colors)==vertices and len(colors)==len(proof['colors']), 'partition')
        check(all(colors[i]!=colors[j] for i in vertices for j in adj[i]&vertices), 'edge')
        return len(set(colors.values())), 1
    order, parts = proof['order'], proof['parts']
    check(len(parts)==len(order)==len(vertices) and set(order)==vertices, 'order')
    rest = vertices.copy()
    bound = leaves = 0
    for v,part in zip(order,parts):
        rest.remove(v)
        sub, count = verify(adj, {u for u in rest if v in adj[u]}, part)
        bound = max(bound, 1+sub)
        leaves += count
    return bound, leaves


def run(args):
    root, idx, row = args
    start = time.process_time()
    out = Path('output')
    (out/f'{idx}.started').touch(exist_ok=False)
    data = root/row['file']
    check(digest(data.read_bytes()) == row['archive_hash'], 'snapshot')
    n,k = row['n'], row['k']
    with np.load(data,allow_pickle=False) as raw:
        adj = graph(raw,n,k)
    need = (1 << (k+1).bit_length()) - 1
    vertices = set(range(n))
    proof = certificate(adj,vertices,need)
    payload = json.dumps(proof, separators=(',',':')).encode()
    (out/f'{idx}.proof').write_bytes(payload)
    bound, leaves = verify(adj,vertices,json.loads((out/f'{idx}.proof').read_bytes()))
    result = dict(idx=idx,d=row['d'],n=n,i=row['i'],k=k,need=need,clique_upper=bound,
                  exclusion=bool(need>n or bound<need),orientation_verified=True,
                  root_colors=len(set(coloring(adj,vertices).values())),leaves=leaves,
                  proof_sha256=digest(payload),cpu_s=time.process_time()-start)
    with (out/f'{idx}.json').open('x') as f:
        f.write(json.dumps(result)+'\n')
    return result['exclusion']


def main():
    root = Path(sys.argv[1])
    first,last,workers = map(int,sys.argv[2:])
    check(0<=first<last<=8 and 1<=workers<=last-first,'shard')
    data = (root/'manifest.json').read_bytes()
    check(digest(data)==MANIFEST,'manifest')
    rows = json.loads(data)['rows'][:8]
    check([(r['n'],r['d'],r['i']) for r in rows] ==
          [(80,d,i) for d in (25,50,75,90) for i in (1,2)], 'ids')
    items = [(root,i,rows[i]) for i in range(first,last)]
    if workers==1:
        results=list(map(run,items))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results=list(pool.map(run,items))
    print('DONE positive supports',first,last,'ruled out',sum(results),flush=True)


if __name__ == '__main__':
    main()
