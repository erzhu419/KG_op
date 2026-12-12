"""R27 scheduler shard. An output directory permanently claims one case."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import sys
import time


FILES = ("certificate.py", "contact.py", "contact_lp.py", "contact_worker.py", "checker.zip")
CPU_LIMIT = 30
WALL_LIMIT = 45


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as out:
        json.dump(data, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")
    tmp.rename(path)


def child(i):
    require(0 <= i < 8, "invalid case")
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_LIMIT, CPU_LIMIT))
    claim = Path(f"output/case{i}")
    (claim / "started").touch(exist_ok=False)
    from certificate import ARCHIVE

    require(sha("checker.zip") == ARCHIVE, "wrong checker release")
    from contact import one

    result = one(i, "checker.zip")
    require(result["index"] == i and result["verified"] is True, "unverified case")
    proof = result.pop("proof")
    require(proof is not None, "missing proof")
    path = claim / "proof.json"
    write_json(path, proof)
    result["proof_sha256"] = sha(path)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result.update(cpu=usage.ru_utime + usage.ru_stime, maxrss_kib=usage.ru_maxrss)
    print("CONTACT_RECEIPT " + json.dumps(result, allow_nan=False), flush=True)


def execute(i, hashes):
    claim = Path(f"output/case{i}")
    claim.mkdir()  # Atomic across all shards. Never reuse even a failed claim.
    rec = dict(index=i, host=socket.gethostname(), hashes=hashes, ok=False, rc=None)
    start = time.monotonic()
    try:
        run = subprocess.run(
            [sys.executable, "-B", __file__, "case", str(i)],
            capture_output=True,
            text=True,
            timeout=WALL_LIMIT,
        )
        rec.update(rc=run.returncode, wall=time.monotonic() - start, stderr=run.stderr[-1000:])
        require(run.returncode == 0, "child failed")
        require(rec["wall"] <= WALL_LIMIT, "wall limit")
        receipts = [
            line.removeprefix("CONTACT_RECEIPT ")
            for line in run.stdout.splitlines()
            if line.startswith("CONTACT_RECEIPT ")
        ]
        require(len(receipts) == 1, "expected one child receipt")
        result = json.loads(receipts[0])
        require(result.pop("index") == i and result["verified"] is True, "bad child receipt")
        require(not rec.keys() & result.keys(), "reserved receipt field")
        proof = (claim / "proof.json").read_bytes()
        require(hashlib.sha256(proof).hexdigest() == result["proof_sha256"], "proof digest")
        require(json.loads(proof) is not None, "invalid proof")
        rec.update(result, ok=True)
    except Exception as exc:
        rec.setdefault("wall", time.monotonic() - start)
        rec["error"] = repr(exc)[:1000]
        if (claim / "proof.json").is_file():
            rec["proof_sha256"] = sha(claim / "proof.json")
    path = claim / "result.json"
    write_json(path, rec)
    result_hash = sha(path)
    with (claim / "SHA256SUMS").open("x") as out:
        out.write(f"{result_hash}  result.json\n")
        if "proof_sha256" in rec:
            out.write(f"{rec['proof_sha256']}  proof.json\n")
    print("case", i, "ok", rec["ok"], "result_sha256", result_hash, flush=True)
    return rec["ok"]


def main():
    require(socket.gethostname().split(".")[0] in {f"node00{i}" for i in range(1, 7)}, "wrong node")
    require(
        all(
            os.environ.get(name + "_NUM_THREADS") == "1"
            for name in ("OMP", "OPENBLAS", "MKL", "NUMEXPR")
        ),
        "require one thread",
    )
    require(Path.cwd() == Path(__file__).resolve().parent, "run in the staged snapshot")
    if len(sys.argv) == 3 and sys.argv[1] == "case":
        child(int(sys.argv[2]))
        return
    start, end, workers = map(int, sys.argv[1:])
    require(0 <= start < end <= 8 and 1 <= workers <= end - start, "invalid shard")
    hashes = {name: sha(name) for name in FILES}
    Path("output").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(lambda i: execute(i, hashes), range(start, end)))
    require(len(outcomes) == end - start and all(outcomes), "shard verification failed")
    require(all(sha(name) == hashes[name] for name in FILES), "snapshot changed")
    print("DONE contact", start, end, "verified", len(outcomes), flush=True)


if __name__ == "__main__":
    main()
