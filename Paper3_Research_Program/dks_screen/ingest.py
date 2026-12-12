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
