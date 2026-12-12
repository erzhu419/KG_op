"""Post-review regression guard on validated R28 compact records. No solving."""
import copy
import json
from pathlib import Path
from statistics import median
import sys

KEYS = ((500, 6), (500, 8), (500, 38), (1000, 2), (1000, 9),
        (1000, 10), (1000, 35), (1000, 68))


def eligible(r):
    """Checks additional to the original proof digest and correctness checks."""
    try:
        lp = r["lp"]
        return (
            r["ok"] is True and r["verified"] is True and r["rc"] == 0
            and 0 <= r["cpu"] <= 30 and 0 <= r["wall"] <= 45
            and lp["status"] == "optimal" and lp["solver_status"] == 0
            and lp["complete"] is True and lp["all_columns"] is True
            and lp["timed_out"] is False and lp["omitted_right"] == 0
            and 0 < lp["total_columns"] == lp["columns"] <= 80000
            and 0 < lp["nnz"] <= 1600000
            and type(r["raw_price"]) is int and r["raw_price"] >= 0
            and r["scale"] == 1000000
            and r["raw_bound"] == r["left"]+r["right"]-r["raw_price"]//r["scale"]
            and r["raw_delta"] == r["raw_bound"]-r["base"]
            and r["contact"] == max(r["raw_bound"], r["unit"])
            and r["contact_delta"] == r["contact"]-r["base"]
        )
    except (KeyError, TypeError):
        return False


def signed_gate(pairs):
    gains = [d for n,d in pairs]
    return len(gains)==8 and median(gains)>0 and {n for n,d in pairs if d>0} == {500,1000}


def promote(rows):
    if len(rows)!=8 or not all(eligible(r) for r in rows):
        return False
    if any((r.get("index"),r.get("size"),r.get("case"))!=(i,n,f"UBO{n}-{j}")
           for i,(r,(n,j)) in enumerate(zip(rows,KEYS))):
        return False
    return signed_gate([(r["size"],r["contact_delta"]) for r in rows])


def check(rows):
    if not __debug__:
        raise RuntimeError("Tests require assertions")
    assert len(rows)==8 and all(map(eligible,rows))
    assert not promote(rows) and all(r["contact_delta"]==r["raw_delta"]==0 for r in rows)
    pairs=[(n,d) for (n,_),d in zip(KEYS,[-1,1,-1,1,-1,1,-1,1])]
    assert not signed_gate(pairs) and signed_gate([(n,max(0,d)) for n,d in pairs])
    assert not signed_gate([(500,1)]*8)
    assert not promote(rows[:-1])
    # Deliberately hypothetical wins. No replacement of the immutable input.
    fake=copy.deepcopy(rows)
    for r in fake:
        r.update(raw_price=r["raw_price"]-r["scale"], raw_bound=r["base"]+1,
                 raw_delta=1,contact=r["base"]+1,contact_delta=1)
    assert promote(fake)  # tests the decision interface in isolation
    bad=copy.deepcopy(fake)
    for r,(n,delta) in zip(bad,pairs):
        r["base"]=r["contact"]-delta
        r["raw_delta"]=r["contact_delta"]=delta
        r["increment"]=max(0,delta)
    assert all(map(eligible,bad)) and not promote(bad)
    for key,val in [("ok",False), ("rc",1), ("cpu",31), ("wall",46)]:
        bad=copy.deepcopy(fake)
        bad[1][key]=val
        assert not promote(bad)
    for key,val in [("complete",False), ("timed_out",True), ("solver_status",1),
                    ("status","no_prices"), ("status","restricted"), ("status","time_limit"),
                    ("all_columns",False), ("omitted_right",1), ("columns",0), ("nnz",1600001)]:
        bad=copy.deepcopy(fake)
        bad[1]["lp"][key]=val
        assert not promote(bad)
    for field in ("raw_price","raw_delta","contact_delta","verified"):
        bad=copy.deepcopy(fake)
        del bad[0][field]
        assert not promote(bad)
    assert not promote(fake[1:]+fake[:1])
    assert not promote(fake[:7]+[fake[0]])
    print("Regression checks PASS. Actual promotion False.")
    print("columns",sum(r["lp"]["columns"] for r in rows))
    print("nnz",*[r["lp"]["nnz"] for r in rows])


if __name__=="__main__":
    check(sorted(map(json.loads,Path(sys.argv[1]).read_text().splitlines()),key=lambda r:r["index"]))
