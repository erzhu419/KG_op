"""Check a clean, anonymous replication directory with immutable recorded data.

Run with python -BO check_release.py /path/to/replication_package.
No model fitting, solver invocation, original file changes or external dependencies.
"""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch


def require(x, why):
    if not x:
        raise ValueError(why)


def main():
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root))
    import verify_blocks as v
    require(Path(v.__file__).resolve().parent == root, "Wrong verification module")
    blob = (root/"data/blocks.json.gz").read_bytes()
    data = json.loads(gzip.decompress(blob))
    result = v.verify_file(include_diagnostics=True)
    require(not result["joint_repeatable_saving"], "Wrong verdict")
    require(result["diagnostics"]["comparisons"]["grid"]["bad_both"] == 1, "BAD pairing")
    outcomes = {}

    def reject(label, operation):
        try:
            operation()
        except ValueError as e:
            outcomes[label] = str(e)
        else:
            raise RuntimeError("Accepted mutation " + label)

    with patch.object(Path, "read_bytes", return_value=blob[:-1]+bytes([blob[-1]^1])):
        reject("compressed byte", v.verify_file)
    reject("duplicate field", lambda: v.unique_keys([("i", 1), ("i", 2)]))
    require(len(data["targets"]) == 384, "targets")
    row = data["targets"][85]
    require(row["seed"] == 45101037, "target assignment")
    bad = row["arms"]["partial"]
    for name, change in [
        ("false success", dict(primary_quality_label="GOOD")),
        ("missing penalty", dict(score_s=bad["primary_receipt"]["decision_time_sec"])),
        ("receipt reuse", dict(reused_from="whole")),
        ("mask retention", dict(witness_retained=True)),
        ("proof upgrade", dict(primary_receipt=dict(bad["primary_receipt"], bound_scope="full_domain"))),
        ("relaxed gap", dict(primary_receipt=dict(bad["primary_receipt"], bound_l=1.))),
    ]:
        reject(name, lambda: v.service(row, dict(bad, **change), bad["idx"]))
    row = data["targets"][4*48+45]
    arm = row["arms"]["partial"]
    require(arm["status"] == v.RESTORED and arm["wall_sec"] > 30 and
            arm["primary_quality_label"] == "GOOD" and arm["score_s"] < 30, "restored example")
    v.service(row, arm, arm["idx"])
    late = dict(arm["primary_receipt"], decision_time_sec=30.000001)
    reject("late first proof", lambda: v.service(row, dict(arm, primary_receipt=late), arm["idx"]))
    refs, cal = data["refs"][:60], data["cal"][0]
    reject("reference order", lambda: v.calibration(0, refs[::-1], cal))
    reject("modified order", lambda: v.calibration(0, refs, dict(cal, order=cal["order"][::-1])))
    p = cal["arms"]["partial"]
    for name, change in [("short trace", dict(trace=p["trace"][:-1])),
                         ("extra query", dict(trace=p["trace"]+p["trace"][:1])),
                         ("zero fee", dict(wall_sec=0.))]:
        reject(name, lambda: v.replay(refs, "partial", dict(p, **change)))
    reject("incomplete target panel", lambda: v.verify(dict(data, targets=data["targets"][:-1])))
    arms = data["shards"]
    for name, change in [("one shard absent", arms[:-1]), ("duplicate shard", arms+[arms[0]]),
                         ("unpaid wall", [dict(arms[0], wall=.01)]+arms[1:]),
                         ("nonzero exit", [dict(arms[0], codes=[124]+arms[0]["codes"][1:])]+arms[1:])]:
        reject(name, lambda: v.accounting(dict(data, shards=change)))
    require(v.verify_file(include_diagnostics=True) == result, "Changed source")
    print(json.dumps(dict(packet_sha256=sha256(blob).hexdigest(), rejected=outcomes,
                          unmodified_recheck=True, count=len(outcomes)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
