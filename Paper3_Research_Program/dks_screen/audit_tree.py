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
