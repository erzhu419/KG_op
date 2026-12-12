# Selected implementation for static review

Paths below are relative to the submitted review branch. Source is included verbatim. Missing input data, deployment files and logs were intentionally excluded. Do not execute these excerpts.

## Paper3_Research_Program/dks_screen/audit_tree.py

SHA-256 39020c556af4e24e13bb750f6be4d5087ada376622aaaf4447ffa31a5e03bbdc

```python
"""Read-only R22 replay: audit stored colors on R19 P, never generate colors or load D.

Usage: audit_tree.py MANIFEST_DIR PROOF_DIR R22_JSONL START END WORKERS
The R22 orientation flag is historical evidence, not a result of this check.
"""
from ast import literal_eval
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import socket
import sys
import time
from zipfile import ZipFile


MANIFEST = "3f416a96f570d25b81365faff01f1ca09cbca49200e723b095bf892c3e5b0905"
BOUNDS = "e8173c9f1e17a43a4e766fb557e040e2b8eac1474a2c374d7f3603360a5c8dea"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f"digest mismatch: {path.name}")
    return data


def adjacency(blob, n):
    # R19 hashes the NPZ container and the original text, not the NPY payload.
    with ZipFile(BytesIO(blob)) as archive:
        require(archive.namelist().count("P.npy") == 1, "missing or duplicate P")
        data = archive.read("P.npy")
    require(data[:6] == b"\x93NUMPY" and data[6:8] in (b"\x01\0", b"\x02\0"), "NPY format")
    pos = 10 if data[6] == 1 else 12
    end = pos + int.from_bytes(data[8:pos], "little")
    header = literal_eval(data[pos:end].decode("ascii"))
    require(header == dict(descr="|i1", fortran_order=False, shape=(n, n)), "P layout")
    p = data[end:]
    require(len(p) == n*n and set(p) <= {0, 1}, "P entries")
    require(all(p[i*n+i] == 0 and p[i*n:(i+1)*n] == p[i::n] for i in range(n)), "P symmetry")
    return [sum(bit << j for j, bit in enumerate(p[i*n:(i+1)*n])) for i in range(n)]


def inspect(adj, mask, node, depth=0):
    """Return the clique upper bound and leaf count using vertex bit masks."""
    require(type(node) is dict, "node type")
    if node.keys() == {"colors"}:
        entries = node["colors"]
        require(type(entries) is list and len(entries) == mask.bit_count(), "leaf size")
        classes = {}
        for v, color in entries:
            require(type(v) is int and 0 <= v < len(adj) and mask & (1 << v), "leaf vertex")
            require(type(color) is int and 0 <= color < len(entries), "color")
            same = classes.get(color, 0)
            require(not (same & adj[v]), "monochromatic edge")
            classes[color] = same | (1 << v)
            mask ^= 1 << v
        require(not mask, "leaf coverage")
        return len(classes), 1

    require(depth < 2 and mask and node.keys() == {"order", "parts"}, "split")
    order, parts = node["order"], node["parts"]
    vertices = [i for i in range(len(adj)) if mask >> i & 1]
    vertices.sort(key=lambda i: (mask & adj[i]).bit_count())  # stable ties by ID
    require(order == vertices and all(type(v) is int for v in order), "partition order")
    require(type(parts) is list and len(parts) == len(order), "missing branch")
    bound = leaves = 0
    for v, child in zip(order, parts):
        mask ^= 1 << v
        upper, count = inspect(adj, mask & adj[v], child, depth + 1)
        bound = max(bound, upper + 1)
        leaves += count
    return bound, leaves


def audit(args):
    root, proofs, idx, row, line = args
    start = time.process_time()
    old = json.loads(line)
    key = {field: row[field] for field in ("n", "d", "i", "k")}
    require(old["idx"] == idx and all(old[f] == v for f, v in key.items()), "receipt identity")
    require(old["orientation_verified"] is True and old["exclusion"] is True, "R22 status")
    adj = adjacency(pinned(root / row["file"], row["archive_hash"]), key["n"])
    require(sum(v.bit_count() for v in adj) == row["pairs"], "edge count")
    proof = json.loads(pinned(proofs / f"{idx}.proof", old["proof_sha256"]))
    upper, leaves = inspect(adj, (1 << len(adj)) - 1, proof)
    need = 3
    while need <= key["k"]:
        need = 2 * need + 1
    require(need == old["need"] and upper == old["clique_upper"] < need, "clique threshold")
    require(leaves == old["leaves"], "leaf count")
    # Internal nodes store no root coloring, so only a root leaf can verify it.
    root_leaf = "colors" in proof
    require(not root_leaf or upper == old["root_colors"], "root leaf")
    return dict(idx=idx, **key, need=need, clique_upper=upper, leaves=leaves,
                verified=True, exclusion=True, root_colors_checked=root_leaf,
                archive_hash=row["archive_hash"], proof_sha256=old["proof_sha256"],
                receipt_sha256=sha256(line).hexdigest(), cpu_s=time.process_time()-start)


def main():
    require(socket.gethostname().split(".")[0] in {f"node00{i}" for i in range(1, 7)}, "node")
    root, proofs, bounds = map(Path, sys.argv[1:4])
    start, end, workers = map(int, sys.argv[4:])
    require(0 <= start < end <= 8 and 1 <= workers <= end-start, "shard")
    manifest = json.loads(pinned(root / "manifest.json", MANIFEST))
    rows = manifest["rows"][:8]
    lines = pinned(bounds, BOUNDS).splitlines(keepends=True)
    require(manifest["valid"] and len(lines) == 8, "roster")
    require([(r["n"], r["d"], r["i"]) for r in rows] ==
            [(80, d, i) for d in (25, 50, 75, 90) for i in (1, 2)], "R19 keys")
    items = [(root, proofs, i, rows[i], lines[i]) for i in range(start, end)]
    if workers == 1:
        results = list(map(audit, items))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(audit, items))
    for result in results:
        print(json.dumps(result, separators=(",", ":"), allow_nan=False), flush=True)
    print("DONE audit_tree", start, end, "verified", len(results), flush=True)


if __name__ == "__main__":
    main()
```

## Paper3_Research_Program/dks_screen/ingest.py

SHA-256 79c2b720df7b5f622c9eb5a901a2a682bb2505e67a8e3186fd97a09afb2cc43c

```python
"""One pass over the verified DKS source, followed by exact independent rescoring."""
import hashlib
import json
import lzma
from pathlib import Path
import sys
import tarfile
import time

import numpy as np

INPUT = "754f77c476df2a5f8b46c49ba831ed9bed169fd8dda7808eeb6e326dc1618267"
MAP = "b43e083c56b25407ea7b9eb02cc82021484111a4ef962655695f41063f066e64"
POWERS = dict(C=1, P=2, D=3, W=1, B=0)


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_array(data, n, letter):
    tokens = data.split()
    check(len(tokens) == n ** POWERS[letter], f"{letter} count {len(tokens)}")
    if letter == "B":
        check(tokens[0].isdigit() and 0 < int(tokens[0]) <= n, "capacity")
        return int(tokens[0])
    check(set(tokens) <= {b'0', b'1'}, f"{letter} non-bit")
    return np.asarray(tokens, dtype=np.int8).reshape((n,) * POWERS[letter])


def get_members(archive, ids):
    wanted = {f"Densest_k_Subgraph/{d}/{a}_{i}_{n}_{d}.txt": ((d, n, i), a)
              for d, n, i in ids for a in POWERS}
    raw = {key: {} for key in ids}
    with lzma.open(archive, 'rb') as stream, tarfile.open(
            fileobj=stream, mode='r|', bufsize=1 << 20) as tf:
        for member in tf:
            if member.name not in wanted:
                continue
            key, a = wanted[member.name]
            check(member.isreg() and member.size <= 4_000_000 and a not in raw[key],
                  f"unsafe or duplicate {member.name}")
            raw[key][a] = tf.extractfile(member).read()
    missing = [path for path, (key, a) in wanted.items() if a not in raw[key]]
    check(not missing, f"missing {missing}")
    return raw


def inspect(row, parts):
    d, n, i = [row[key] for key in ('d', 'n', 'i')]
    c, p, t, w, k = [read_array(parts[a], n, a) for a in POWERS]
    check(not c.any() and np.all(w == 1), "unit weights and zero linear costs")
    check(not p.diagonal().any() and all(not t.diagonal(axis1=a, axis2=b).any()
          for a, b in ((0, 1), (1, 2), (0, 2))), "nonzero repeat")
    scores = {}
    for alg in (['fh', 'dp', 'exact'] if n == 40 else ['fh', 'dp']):
        rec = row[alg]
        bits = rec['bits']
        check(rec['k'] == k and len(bits) == n and set(bits) <= {'0', '1'}, alg + " bits/k")
        idx = [j for j, bit in enumerate(bits) if bit == '1']
        check(len(idx) <= k, alg + " infeasible")
        two = int(p[np.ix_(idx, idx)].sum())
        three = int(t[np.ix_(idx, idx, idx)].sum())
        check(two + three == rec['value'], f"{alg} {two}+{three} vs {rec['value']}")
        scores[alg] = dict(count=len(idx), pair=two, triple=three, total=two+three)
    if n == 40:
        check(row['exact']['value'] == row['exact']['upper'] >=
              max(row[a]['value'] for a in ('fh', 'dp')), "sentinel bound")
    undirected = np.maximum(p, p.T)
    triangles = int((undirected.astype(np.int64) @ undirected * undirected).sum()) // 6
    edges_ok = not (p * p.T).any()
    # A triangle in the support is not necessarily a unit-weight cubic monomial.
    u, v, z = t.nonzero()
    keys = np.sort(np.stack([u, v, z]), axis=0)
    distinct = len(np.unique((keys[0] * n + keys[1]) * n + keys[2]))
    is_clique = bool((undirected[u, v] * undirected[u, z] * undirected[v, z]).all())
    summary = dict(d=d, n=n, i=i, k=k, pairs=int(p.sum()), triples=len(u),
                   simple_graph=edges_ok, support_triangles=triangles, distinct=distinct,
                   exactly_triangles=bool(is_clique and distinct == triangles == len(u)),
                   scores=scores, sha256={a: digest(parts[a]) for a in POWERS})
    return summary, dict(C=c, P=p, D=t, W=w, B=k)


def main():
    start = time.process_time()
    check(sys.argv[1:] == ["0", "1", "1"], "expected a single serial pass")
    roster = Path('author_map.json').read_bytes()
    archive = Path('dks.tar.xz')
    check(digest(roster) == MAP and digest(archive.read_bytes()) == INPUT, 'hash')
    rows = json.loads(roster)
    ids = [(r['d'], r['n'], r['i']) for r in rows]
    check(len(set(ids)) == len(rows) == 12, 'roster')
    out = Path("output")
    (out / 'started').touch(exist_ok=False)
    raw = get_members(archive, ids)
    results = []
    for key, row in zip(ids, rows):
        try:
            result, arrays = inspect(row, raw[key])
            path = out / ('case_%d_%d_%d.npz' % key)
            np.savez_compressed(path, **arrays)
            result.update(file=path.name, archive_hash=digest(path.read_bytes()))
            results.append(result)
        except (ValueError, KeyError, TypeError) as exc:
            results.append(dict(d=key[0], n=key[1], i=key[2], error=str(exc)))
    valid = all('error' not in r for r in results)
    receipt = dict(input=INPUT, roster=MAP, rows=results, valid=valid,
                   ingest_cpu_s=time.process_time()-start)
    tmp = out / 'manifest.tmp'
    tmp.write_text(json.dumps(receipt, indent=2) + '\n')
    tmp.rename(out / 'manifest.json')
    check(valid, "see manifest for mismatches")
    print("DONE DKS input validation 12/12", flush=True)


if __name__ == '__main__':
    main()
```

## Paper3_Research_Program/dks_screen/support.py

SHA-256 c340c7c4fb4f855fc943dcaa3d403d7619b1c0a0c88c1067c931a46d781ac9f7

```python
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
```

## Paper3_Research_Program/dks_screen/test_ingest.py

SHA-256 f885db39188d319753ae46417b8da92cd514d280a9d1f1df8d7aaa760bec1d77

```python
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
import ingest


class TestInput(unittest.TestCase):
    def setUp(self):
        self.raw = dict(C=b'0 0 0', P=b'0 1 1\n0 0 1\n0 0 0',
                        D=b' '.join(b'1' if i == 5 else b'0' for i in range(27)),
                        W=b'1 1 1', B=b'3')
        self.row = dict(d=25, n=3, i=1, fh=dict(k=3, bits='111', value=4),
                        dp=dict(k=3, bits='011', value=1))

    def test_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'dks.tar.xz'
            with tarfile.open(path, 'w:xz') as archive:
                for a, data in self.raw.items():
                    info = tarfile.TarInfo(f'Densest_k_Subgraph/25/{a}_1_3_25.txt')
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
            key = (25, 3, 1)
            read = ingest.get_members(path, [key])
            self.assertEqual(self.raw, read[key])
            r, _ = ingest.inspect(self.row, read[key])
            self.assertTrue(r['exactly_triangles'] and r['simple_graph'])
            self.assertEqual(r['scores']['fh'], dict(count=3, pair=3, triple=1, total=4))
            with self.assertRaisesRegex(ValueError, "missing"):
                ingest.get_members(path, [(50, 3, 1)])

    def test_errors(self):
        for patch in [dict(B=b'2'), dict(C=b'0 0 1'), dict(P=b'0'), dict(W=b'1 1 2'),
                      dict(D=b'1 '*27), dict(W=b'0 1 1')]:
            with self.assertRaises(ValueError):
                ingest.inspect(self.row, {**self.raw, **patch})
        self.row['fh']['value'] = 5
        with self.assertRaisesRegex(ValueError, r'3\+1 vs 5'):
            ingest.inspect(self.row, self.raw)


if __name__ == "__main__":
    unittest.main()
```

## Paper3_Research_Program/dks_screen/test_support.py

SHA-256 00b27f9809d78ef8509200ba45f516e81cd6653541c942fd8d8c4eae24a6b1c1

```python
import json
import unittest
import numpy as np
from support import certificate, verify, graph


class SupportTest(unittest.TestCase):
    def test_triangle(self):
        p = np.ones((3,3), dtype=np.int8) - np.eye(3,dtype=np.int8)
        d = p[:,:,None]*p[:,None,:]*p[None,:,:]
        data = dict(W=np.ones(3), C=np.zeros(3), B=2, P=p, D=d)
        a = graph(data,3,2)
        self.assertEqual(a[0],{1,2})
        d[0,1,2] = 0
        with self.assertRaisesRegex(ValueError,'orientations'):
            graph(data,3,2)

    def test_color(self):
        for edges,expected in [([(0,1),(1,2),(2,3),(3,4),(4,0)],2),
                               ([(0,1),(1,2),(2,0),(3,4)],3)]:
            a = {i:set() for i in range(5)}
            for i,j in edges:
                a[i].add(j)
                a[j].add(i)
            doc = json.loads(json.dumps(certificate(a,set(a),3)))
            self.assertEqual(verify(a,set(a),doc)[0],expected)
            with self.assertRaisesRegex(ValueError,'edge'):
                verify(a,set(a),{'colors':[(i,1) for i in a]})
            doc['parts'].pop()
            with self.assertRaisesRegex(ValueError,'order'):
                verify(a,set(a),doc)


if __name__=='__main__':
    unittest.main()
```

## Paper3_Research_Program/lag_bounds/certificate.py

SHA-256 721ccb7f695cbac9159a70cbce66e933551d802250eb91d597d914da765f9329

```python
"""Bound-only RCPSP/max diagnostic. The cluster executor calls one() once per case."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import NegativeCycleError, floyd_warshall

ARCHIVE = 'dfca470d6fcb6190beee944a1fc2dee0822755cc587399c270201ae9afe82159'
# Suite, original ID, Table 4 search-free lower bound, published feasible objective.
PANEL = [(200, 3, 531, 906), (200, 4, 583, 838), (200, 5, 533, 767),
         (200, 6, 558, 765), (200, 8, 559, 911), (500, 3, 1260, 1808),
         (500, 4, 1259, 2774), (1000, 6, 2315, 3508)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parse(dzn, cons, size):
    entries = [s.strip().split('=', 1) for s in dzn.decode().split(';') if s.strip()]
    require(len(entries) == 7, 'DZN schema')
    raw = {k.strip(): v.strip() for k, v in entries}
    n = size + 2
    require(int(raw['n_tasks']) == n and int(raw['n_res']) == 5, 'dimensions')

    def array(k, shape):
        v = raw[k]
        require(re.fullmatch(r'\[[\s\d|,\-]+\]', v), 'invalid integer array')
        return np.array([int(x) for x in re.findall(r'-?\d+', v)], dtype=np.int64).reshape(shape)

    dur = array('dur', (n,))
    cap = array('rcap', (5,))
    dem = array('rr', (5, n)).T
    lags = array('dcons', (int(raw['n_dc']), 3))
    require(np.all((lags[:, (0, 2)] >= 1) & (lags[:, (0, 2)] <= n)), '1-based lags')
    require(np.all(dur >= 0) and np.all((dem >= 0) & (dem <= cap)), 'durations/demands')
    lines = cons.decode().strip().splitlines()
    rhs = int(lines[0])
    require(1 <= rhs <= 3, 'row rhs')
    weights = np.zeros(n, dtype=np.int64)
    for line in lines[1:]:
        w, i = map(int, line.split())
        require(0 <= i < n and 0 < w <= rhs and weights[i] == 0, '0-based row')
        weights[i] = w
    require(weights.any(), 'empty row')
    return dur, cap, dem, lags, weights, rhs


def verify_row(dem, cap, weights, rhs):
    """Fail on the first resource-feasible overweight subset of any size."""
    ids = sorted(np.flatnonzero(weights), key=lambda i: -weights[i])
    cap = tuple(map(int, cap))
    costs = [tuple(map(int, dem[i])) for i in ids]
    visited = 0

    def visit(first, rem, value):
        nonlocal visited
        for j in range(first, len(ids)):
            cost = costs[j]
            visited += 1
            if any(x > r for x, r in zip(cost, rem)):
                continue
            total = value + weights[ids[j]]
            require(total <= rhs, 'invalid occupancy inequality')
            visit(j + 1, tuple(r - x for r, x in zip(rem, cost)), total)

    visit(0, cap, 0)
    return visited


def close_lags(n, lags):
    # Negate longest path lengths. Sparse storage must retain explicit zero edges.
    arcs = {}
    for i, lag, j in lags:
        edge = (i - 1, j - 1)
        arcs[edge] = min(-lag, arcs.get(edge, -lag))
    graph = csr_matrix((list(arcs.values()), tuple(zip(*arcs))), shape=(n, n))
    try:
        dist = -floyd_warshall(graph, directed=True)
    except NegativeCycleError as error:
        raise ValueError("inconsistent network") from error
    require(np.all(dist.diagonal() == 0), 'inconsistent network')
    return np.where(np.isfinite(dist), dist, -10**12).astype(np.int64)


def matrices(dur, cap, dem, lower):
    resource = np.zeros((len(dur), len(dur)), dtype=bool)
    for col, c in zip(dem.T, cap):
        resource |= col[:, None] + col > c
    h = np.minimum(dur[:, None], dur)
    h = np.minimum(h, dur[:, None] - lower)
    h = np.minimum(h, dur - lower.T)
    h = np.maximum(0, h)
    h[resource] = 0
    return resource, h


def extend(clique, order, dur, resource, lower):
    """Insert the longest contiguous subinterval clear of every retained piece."""
    chosen = list(clique)
    left = [0] * len(chosen)
    right = [int(dur[i]) for i in chosen]
    used = set(chosen)
    for i in order:
        if i in used:
            continue
        clear = np.ones(int(dur[i]), dtype=bool)
        for j, a, b in zip(chosen, left, right):
            if not resource[i, j]:
                # For offset t, [s_i+t,s_i+t+1) precedes j if t+1<=Lij+a.
                lo = max(0, int(lower[i, j]) + a)
                hi = min(len(clear), b - int(lower[j, i]))
                if lo < hi:
                    clear[lo:hi] = False
                    if not clear.any():
                        break
        if clear.any():
            ends = np.flatnonzero(np.diff(np.r_[False, clear, False])).reshape(-1, 2)
            a, b = max(ends.tolist(), key=lambda ab: ab[1] - ab[0])
            chosen.append(i)
            left.append(a)
            right.append(b)
            used.add(i)
    return list(zip(chosen, left, right))


def certify(slices, dur, resource, lower):
    require(len({i for i, _, _ in slices}) == len(slices), 'duplicate task')
    for pos, (i, a, b) in enumerate(slices):
        require(0 <= i < len(dur) and 0 <= a < b <= dur[i], 'slice')
        for j, c, e in slices[:pos]:
            require(resource[i, j] or b <= lower[i, j] + c or
                    e <= lower[j, i] + a, 'unproved overlap')
    return sum(b - a for _, a, b in slices)


def window(group, heads, tails, dur):
    # Restrict this clique to all tasks with head >= r and tail >= q.
    ids = np.array(sorted(group, key=lambda i: -tails[i]), dtype=int)
    value = 0
    for r in np.unique(heads[ids]):
        subset = ids[heads[ids] >= r]
        value = max(value, int(r + (tails[subset] + dur[subset].cumsum()).max()))
    return value


def screen(dur, cap, dem, lags, weights):
    lower = close_lags(len(dur), lags)
    resource, h = matrices(dur, cap, dem, lower)
    ids = [int(i) for i in np.flatnonzero(dur)]
    scores = [weights, dur, resource @ dur, (h == 0) @ dur]
    orders = [sorted(ids, key=lambda i: (-score[i], -dur[i], i)) for score in scores]
    heads = lower.max(axis=0)
    tails = (lower + dur).max(axis=1) - dur
    results = {}
    windows = []
    best = []
    best_val = 0
    for name, ok in [('resource', resource), ('lag_clique', h == 0)]:
        values = []
        for order in orders:
            group = []
            for i in order:
                if ok[i, group].all():
                    group.append(i)
            values.append(int(dur[group].sum()))
            windows.append(window(group, heads, tails, dur))
            slices = extend(group, order, dur, resource, lower)
            val = certify(slices, dur, resource, lower)
            if val > best_val:
                best, best_val = slices, val
        results[name] = values
    results.update(windows=windows, critical_path=int((lower + dur).max()), slices=best_val, proof=best)
    return results


def one(index, archive):
    size, ident, published, ub = PANEL[index]
    require(digest(Path(archive).read_bytes()) == ARCHIVE, 'wrong checker release')
    prefix = f'cumulative-lifting-checker-master/instances/testset_ubo{size}_converted/psp{ident}'
    with ZipFile(archive) as z:
        names = {nm.casefold(): nm for nm in z.namelist()}
        dzn, cons = [z.read(names[prefix + suffix]) for suffix in ('.dzn', '.cons')]
    dur, cap, dem, lags, weights, rhs = parse(dzn, cons, size)
    checks = verify_row(dem, cap, weights, rhs)
    value = int((dur @ weights + rhs - 1) // rhs)
    require(value == published, 'Table 4 mismatch')
    stats = screen(dur, cap, dem, lags, weights)
    require(max(stats['critical_path'], stats['slices'], max(stats['windows']), value) <= ub, 'published UB exceeded')
    return dict(index=index, case=f'UBO{size}-{ident}', dzn=digest(dzn), cons=digest(cons),
                checked=checks, rhs=rhs, published=value, ub=ub, **stats)
```

## Paper3_Research_Program/lag_bounds/test_certificate.py

SHA-256 09e85c740f4690e0e11abf7f248470642b183a0fc567d45901d250c164e74816

```python
"""Deterministic wiring checks, with no real scheduling instances."""
import unittest
from itertools import combinations

import numpy as np

from certificate import (certify, close_lags, matrices, parse, screen, verify_row, window)


class Wiring(unittest.TestCase):
    def test_short_violation(self):
        # Row RHS 3, resource capacity 2. The pair fits the resource but violates the row.
        a, b = np.ones((4, 1), dtype=int), np.array([2])
        with self.assertRaisesRegex(ValueError, 'invalid occupancy'):
            verify_row(a, b, np.array([2, 2, 1, 1]), 3)
        self.assertGreater(verify_row(a, b, np.array([2, 1, 1, 1]), 3), 0)

    def test_zero_lag_and_strongest_duplicate(self):
        L = close_lags(4, np.array([[1, 0, 2], [2, -1, 3], [2, 2, 3], [3, -1, 4]]))
        self.assertEqual(L[0, 3], 1)
        self.assertLess(L[3, 0], -1000)
        with self.assertRaises(ValueError):
            close_lags(2, np.array([[1, 1, 2], [2, 0, 1]]))

    def test_pairs(self):
        d = np.array([3, 4, 1])
        dem = np.array([[1], [1], [2]])
        cap = np.array([2])
        L = close_lags(3, np.array([[1, 2, 2]]))
        r, h = matrices(d, cap, dem, L)
        self.assertEqual(h[0, 1], 1)
        self.assertEqual(h[2, 1], 0)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            certify([(0, 0, 3), (1, 0, 4)], d, r, L)
        self.assertEqual(certify([(0, 0, 2), (1, 0, 4)], d, r, L), 6)

    def test_strict_witness(self):
        pairs = [(i, j) for i, j in combinations(range(6), 2) if i // 2 != j // 2]
        a = np.array([[int(i in e) for e in pairs] for i in range(6)])
        s = screen(np.full(6, 2), np.ones(12, dtype=int), a,
                   np.array([[i, 1, i + 1] for i in (1, 3, 5)]), np.ones(6, dtype=int))
        self.assertEqual((max(s['resource']), max(s['lag_clique']), s['critical_path'],
                          s['slices']), (6, 6, 3, 9))

    def test_window(self):
        d = np.array([4, 4, 4])
        self.assertEqual(window([1, 2], np.array([0, 3, 3]), np.zeros(3, int), d), 11)
        self.assertEqual(window([0, 1, 2], np.array([0, 4, 4]), np.array([1, 3, 5]), d), 15)

    def test_parser(self):
        data = (b'n_res=5;rcap=[1,1,1,1,1];n_tasks=3;dur=[0,1,0];rr=[|'
                + b'0,1,0|' * 5 + b']; dcons=[|1,0,2|2,1,3|];n_dc=2;')
        d, cap, a, L, w, rhs = parse(data, b'1\n1 1\n', 1)
        self.assertEqual((d @ w, rhs, L.shape), (1, 1, (2, 3)))
        with self.assertRaises(ValueError):
            parse(data, b'1\n1 1\n1 1\n', 1)


if __name__ == '__main__':
    unittest.main()
```

## Paper3_Research_Program/weighted_screen/audit_totals.py

SHA-256 945b2dc18b174ca985bdf8d0188b265dcc00507060f63b174382022802d55f7d

```python
"""Audit the compact published results, without solving or opening raw tensors."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import io
import lzma
import re
import sys
import tarfile

if not __debug__:
    raise RuntimeError('Checks require assertions')
archive = Path(sys.argv[1])
fingerprint = sha256(archive.read_bytes()).hexdigest()
assert fingerprint == '16584b2a8eaf5c909223ae18279ac85e35ba1f7b69dca0011361a1429b33b157'
paper = (20,25,30,40,50,60,70,80)
extra = (90,120,150,200)
families = ('FH','CAH','SA','DP_Heuristic')
densities = (25,50,75,100)
records = {}
hashes = {}
missing = {}
# The first version repeatedly sought backwards in the small results xz.
# Only the locked 779104-byte report bundle, never an instance archive.
with tarfile.open(fileobj=io.BytesIO(lzma.decompress(archive.read_bytes())), mode="r:") as f:
    names = set(f.getnames())
    for family in families:
        for d in densities:
            for n in paper:
                basename = (f'Alpha_0_Result_{n}_DP_Cubic.txt' if family == families[-1]
                            else f'results_{n}.txt')
                name = f'All_Results/Results_{family}_CI/{d}/'+basename
                if name not in names or f.getmember(name).size==0:
                    assert family=='DP_Heuristic' and n in extra, name
                    missing[name]='absent' if name not in names else 'empty'
                    continue
                body = f.extractfile(name).read()
                hashes[name] = sha256(body).hexdigest()
                entries = re.findall(r'Instance\s+(\d+), n=(\d+) objects(.*?)(?=Instance\s+\d+,|\Z)',
                                     body.decode(), re.S)
                assert [int(e[0]) for e in entries]==list(range(1,11)), (name,len(entries))
                for i,size,entry in entries:
                    key=(n,d,int(i))
                    assert int(size)==n
                    fields = []
                    for label in [r'Capacity(?: b)?',r'Selected objects total weight']:
                        value = re.findall(label+r'[ \t]*=[ \t]*(\d+)[ \t]*\r?$',entry,flags=re.M)
                        assert len(value)==1,(name,i,label,value)
                        fields.append(int(value[0]))
                    bit_row=re.findall(r'(?:Best Optimal Solution [^:\n]+:|Heuristic Optimal Solution x_heuristic:) *([01 ]+)',entry)
                    assert len(bit_row)==1, (name,i,entry[:320])
                    bits=bit_row[0].strip().split()
                    assert len(bits)==n and set(bits)<={'0','1'},(name,i,len(bits))
                    fields.append(bits.count('1'))
                    val=re.findall(r'(?:Best Cost = |f\(k\*,r\*\)=)([0-9.]+)',entry) if family in ('DP_Heuristic','FH') else []
                    if family in ('DP_Heuristic','FH'):
                        assert len(val)==1 and float(val[0]).is_integer()
                    fields.append(int(float(val[0])) if val else None)
                    assert family not in records.setdefault(key,{})
                    records[key][family]=fields

# Parser kept as in R24, article grid alone. New calculation below.
from collections import Counter
root=Path(__file__).resolve().parent
prev=root.parent/'batch_024_independent_review'
compact=(prev/'04_classical.csv').read_bytes()
assert sha256(compact).hexdigest()=='0e7081789b1c06741e94c7e4ec0f97fe810b15e848cb567f466ae5de8c310acb'
prior={(int(x['n']),int(x['d']),int(x['i'])):x
       for x in csv.DictReader(io.StringIO(compact.decode())) if x['grid']=='article'}
hash_prev=json.loads((prev/'05_source_hashes.json').read_bytes())['reports']
assert len(hashes)==128 and all(hash_prev[k]==h for k,h in hashes.items())
assert len(prior)==320 and records.keys()==prior.keys()
def guarantee(n,b,m,t,w):
    a=max(0,t+m-n)
    return min(m,max(b//50, a+(b-w+10*(t-a))//50))
def label(n,b,m,t):
    if b>=300:return 'single_item_bound'
    a=max(0,t+m-n)
    if a>=6:return 'six_selected'
    if t+4*a>=30:return 'exchange'
    return 'undecided'
totals=Counter()
expanded=[]
for k,pr in sorted(prior.items()):
    n,d,i=k
    b=int(pr['FH'])
    obs=list(records[k].values())
    assert len(obs)==4 and all(c==b and 10*t<=w<=min(b,50*t) for c,w,t,_ in obs)
    lo,hi=min(x[2] for x in obs),max(x[2] for x in obs)
    assert (lo,hi)==tuple(map(int,(pr['count_min'],pr['count_max'])))
    row=dict(n=n,d=d,i=i,b=b)
    for tag,m in [('minimum6',6),('minimum15',15),('all_n',n)]:
        assert pr[tag]==label(n,b,m,hi)
        old=guarantee(n,b,m,hi,b)
        full=max(guarantee(n,b,m,t,w) for _,w,t,_ in obs)
        assert (old>=6)==(pr[tag]!='undecided') and full>=old
        for q in sorted(set((6,m))):
            cols=[b>=50*q,old>=q,full>=q]
            key=f'{tag}__{q}'
            if m==n and q==n:continue
            for suffix,v in zip(('cap','count','total'),cols):
                totals[key+'__'+suffix]+=v
            if cols[2] and not cols[1]:print('new W',key,*k)
        row[tag+'_count']=old
        row[tag+'_total']=full
    expanded.append(row)
assert totals['minimum15__6__count']==260 and totals['minimum15__15__count']==137
print('keys',len(expanded),'reports',len(expanded)*4)
print('max single-report guarantee on 15 items increased',sum(x['minimum15_total']>x['minimum15_count'] for x in expanded))
print(json.dumps(totals,indent=2,sort_keys=True))
with (root/'03_guarantees.csv').open('w') as stream:
    w=csv.DictWriter(stream,fieldnames=expanded[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(expanded)
```

## Paper3_Research_Program/weighted_screen/check_reports.py

SHA-256 31e364252eab2c32d0299bbebc18236344bb54f04fc5540a362ee615a1ace866

```python
"""Reconcile the compact records and independently construct the reverse witnesses."""
from pathlib import Path
import csv,json
from collections import Counter
if not __debug__:
    raise RuntimeError('Validation requires assertions')
base=Path(__file__).parent
with (base/'04_classical.csv').open() as infile:
    raw=list(csv.DictReader(infile))
r=[x for x in raw if x['grid']=='article']
supp=[x for x in raw if x['grid']=='supplement']
assert len(r)==320 and len(supp)==160
assert len({(x['n'],x['d'],x['i']) for x in raw})==480
assert sum(int(x['reports']) for x in r)==1280
for group in (r,supp):
    for x in group:
        assert len(set(x[key] for key in ['FH','DP_Heuristic','CAH','SA'] if x[key]))==1
        assert x['weight_flags']=='0'
assert all(int(x['range_violations'])==0 for x in r)
assert all(int(x['range_violations'])==(0 if int(x['n'])==90 else int(x['reports'])) for x in supp)
assert sum(int(x['range_violations']) for x in supp)==390
assert sum(int(x['reports']) for x in supp)==550
assert Counter(json.loads((base/'05_source_hashes.json').read_text())['missing'].values())=={'absent':7,'empty':2}
for key,m0 in [('minimum6',6),('minimum15',15),('all_n',None)]:
    count=upper=both=0
    for x in r:
        n,t,b=map(int,[x['n'],x['count_max'],x['FH']])
        m=m0 or n
        assert 10*t<=b
        a=max(0,m+t-n)
        if a>=6:
            count+=1
        if a>=6 or b>=300:
            upper+=1
        label = ('single_item_bound' if b>=300 else 'six_selected' if a>=6 else
                 'exchange' if t+4*a>=30 else 'undecided')
        assert x[key]==label
        if x[key]!='undecided':
            assert a>=6 or b>=300 or 10*(t-a)>=50*(6-a)
            both+=1
            continue
        # Countermodel at the (n,b,t) level, not the actual underlying weights.
        assert 0<=a<6
        budget=min(40*a,b-10*t)
        inner=[]
        for _ in range(a):
            use=min(40,budget)
            inner.append(10+use)
            budget-=use
        assert budget==0 and t-a<=n-m
        assert sum(inner)+10*(t-a)<=b
        assert sum(sorted(inner+[50]*(m-a))[:6])>b
    print(key,count,upper,both)
    assert (count,upper,both)=={'minimum6':(1,250,250),'minimum15':(128,255,260),'all_n':(317,317,317)}[key]
cross=json.loads((base/'06_crosswalk.json').read_text())
for alg in ('FH','DP_Heuristic'):
    arm=[x for x in cross if x['algorithm']==alg]
    assert all(x['available']-x['matches']==len(x['unmatched']) for x in arm)
    print(alg,sum(x['matches'] for x in arm),sum(x['available'] for x in arm))
```

## Paper3_Research_Program/weighted_screen/classical_reports.py

SHA-256 add6d8cb3a2ad09536ae995a3aacbec092823a1af81d61e3f5ccc7fffc554bad

```python
"""Audit the compact published results, without solving or opening raw tensors."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import io
import lzma
import re
import sys
import tarfile

if not __debug__:
    raise RuntimeError('Checks require assertions')
archive = Path(sys.argv[1])
fingerprint = sha256(archive.read_bytes()).hexdigest()
assert fingerprint == '16584b2a8eaf5c909223ae18279ac85e35ba1f7b69dca0011361a1429b33b157'
paper = (20,25,30,40,50,60,70,80)
extra = (90,120,150,200)
families = ('FH','CAH','SA','DP_Heuristic')
densities = (25,50,75,100)
records = {}
hashes = {}
missing = {}
# The first version repeatedly sought backwards in the small results xz.
# Only the locked 779104-byte report bundle, never an instance archive.
with tarfile.open(fileobj=io.BytesIO(lzma.decompress(archive.read_bytes())), mode="r:") as f:
    names = set(f.getnames())
    for family in families:
        for d in densities:
            for n in paper+extra:
                basename = (f'Alpha_0_Result_{n}_DP_Cubic.txt' if family == families[-1]
                            else f'results_{n}.txt')
                name = f'All_Results/Results_{family}_CI/{d}/'+basename
                if name not in names or f.getmember(name).size==0:
                    assert family=='DP_Heuristic' and n in extra, name
                    missing[name]='absent' if name not in names else 'empty'
                    continue
                body = f.extractfile(name).read()
                hashes[name] = sha256(body).hexdigest()
                entries = re.findall(r'Instance\s+(\d+), n=(\d+) objects(.*?)(?=Instance\s+\d+,|\Z)',
                                     body.decode(), re.S)
                assert [int(e[0]) for e in entries]==list(range(1,11)), (name,len(entries))
                for i,size,entry in entries:
                    key=(n,d,int(i))
                    assert int(size)==n
                    fields = []
                    for label in [r'Capacity(?: b)?',r'Selected objects total weight']:
                        value = re.findall(label+r'[ \t]*=[ \t]*(\d+)[ \t]*\r?$',entry,flags=re.M)
                        assert len(value)==1,(name,i,label,value)
                        fields.append(int(value[0]))
                    bit_row=re.findall(r'(?:Best Optimal Solution [^:\n]+:|Heuristic Optimal Solution x_heuristic:) *([01 ]+)',entry)
                    assert len(bit_row)==1, (name,i,entry[:320])
                    bits=bit_row[0].strip().split()
                    assert len(bits)==n and set(bits)<={'0','1'},(name,i,len(bits))
                    fields.append(bits.count('1'))
                    val=re.findall(r'(?:Best Cost = |f\(k\*,r\*\)=)([0-9.]+)',entry) if family in ('DP_Heuristic','FH') else []
                    if family in ('DP_Heuristic','FH'):
                        assert len(val)==1 and float(val[0]).is_integer()
                    fields.append(int(float(val[0])) if val else None)
                    assert family not in records.setdefault(key,{})
                    records[key][family]=fields
rows=[]
for (n,d,i),r in sorted(records.items()):
    assert set(r)==set(families) or (n in extra and set(r)==set(families[:3]))
    caps = [v[0] for v in r.values()]
    weights = [v[1] for v in r.values()]
    consistent = len(set(caps))==1 and min(caps)>=70 and max(caps)<=50*n
    eligible = ('unknown' if not consistent else
                'excluded' if caps[0]>=6*50 else 'undecided')
    # Exclusions from Section 6 of G-2024-50 apply only to the article grid.
    if n not in paper:
        eligible='out_of_scope'
    def support(m):
        if not consistent or n not in paper:return eligible
        b=caps[0]
        if b>=300:return 'single_item_bound'
        t = max(f[2] for f in r.values())
        a=max(0,t+m-n)
        if a>=6:return 'six_selected'
        if t+4*a>=30:return 'exchange'
        return 'undecided'
    rows.append(dict(n=n,d=d,i=i,grid='article' if n in paper else 'supplement',
                     reports=len(r),**{alg:r[alg][0] if alg in r else None for alg in families},
                     weight_flags=sum(w>b or w<0 for b,w,k,_ in r.values()),
                     count_min=min(k for b,w,k,_ in r.values()),count_max=max(k for b,w,k,_ in r.values()),
                     range_violations=sum(not (10*k<=w<=50*k) for b,w,k,_ in r.values()),
                     count_only15=int(max(f[2] for f in r.values())+15-n>=6),
                     count_only_all=int(max(f[2] for f in r.values())>=6),
                     cap_test=eligible,minimum6=support(6),minimum15=support(15),all_n=support(n)))
assert len(rows)==480 and len(hashes)+len(missing)==192
with Path('04_classical.csv').open('w',newline='') as out:
    writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
Path('05_source_hashes.json').write_text(json.dumps(dict(archive=fingerprint, reports=hashes,missing=missing),indent=2)+'\n')
print('reports',len(hashes),'missing',len(missing))
for n in paper+extra:
    X=[row for row in rows if row['n']==n]
    assert len(X)==40
    print(n,*[sum(row['cap_test']==v for row in X) for v in ['excluded','undecided','unknown','out_of_scope']],
          sum(row['weight_flags'] for row in X))
for lane in ('article','supplement'):
    X=[row for row in rows if row['grid']==lane]
    print(lane,len(X),[sum(row['cap_test']==v for row in X)
                       for v in ['excluded','undecided','unknown','out_of_scope']])
from collections import Counter
for sample in [paper,(80,),extra]:
    panel = [x for x in rows if x['n'] in sample]
    print(sample, 'reports',sum(x['reports'] for x in panel),
          'range contradictions',sum(x['range_violations'] for x in panel))
    for k in ('minimum6','minimum15','all_n'):
        print(k,Counter(x[k] for x in panel))
assert not any(row['range_violations'] or row['weight_flags'] for row in rows if row['grid']=='article')

if len(sys.argv)>2:
    # Crosswalk using numeric rows (n,d,id, DP cubic, FH) transcribed from Tables 7-10.
    panel=json.loads(Path(sys.argv[2]).read_text())
    assert len(panel)==160 and {(n,d,i) for n,d,i,*_ in panel}=={key for key in records if key[0] in extra}
    cross=[]
    for n in extra:
        selected=[x for x in panel if x[0]==n]
        for position,algorithm in [(3,'DP_Heuristic'),(4,'FH')]:
            valid=[v for v in selected if algorithm in records[tuple(v[:3])]]
            diff=[(v[1],v[2]) for v in valid if v[position]!=records[tuple(v[:3])][algorithm][3]]
            cross.append(dict(n=n,algorithm=algorithm,available=len(valid),matches=len(valid)-len(diff),
                              unmatched=diff))
    Path('06_crosswalk.json').write_text(json.dumps(cross,indent=2)+'\n')
    print([(x['n'],x['algorithm'],x['available'],x['matches']) for x in cross])
```
