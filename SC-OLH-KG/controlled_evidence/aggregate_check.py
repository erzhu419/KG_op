"""Check the frozen verification summaries and audit scope with Python 3.10+.

Run python aggregate_check.py next to summary.json and paired.json. No writes.
The checks establish aggregate consistency and release identity. They cannot
reconstruct individual decisions or establish operating costs or safety.
"""
import hashlib
import json
from pathlib import Path

SUMMARY = "1b4ea69337c65a12a975832b3782973e727a45234bd4cda29f3960b2e9b59fb3"
PAIRS = "e1de8d8ac445aae33a646d89e99312bd66f1fbe59f3a4e164a679621d19f0857"
DOMAINS = {"Inventory_CrossHorizon": 24, "Queueing_CrossHorizon": 24,
           "Traffic_Ingolstadt": 24, "OPSD_EuroGrid": 14}
FAC = "FACSIZE-Ext"
NEW = ("Unary36", "NoWhitening", "NoPruning", "NoLowpass")
REFERENCE = ("ColdInit-MetaPrior-SURE-ECKG", "ColdInit-SourceBasisWeak-ECKG",
             "ColdPsi-TargetGP-ECKG")
BRANCH = {k: tuple(m + "-" + tag for m in ("SingleSlotKG", "SingleSharedFallback", "CascadeKG"))
          for k, tag in (("warm", "Trace"), ("cold", "ColdTarget"))}
F_NEW = tuple(x[1] for x in BRANCH.values())
F_OLD = tuple(a for x in BRANCH.values() for a in (x[0], x[2]))
STEPS = ("small_score", "fallback", "changed_query", "changed_policy", "changed_model_key")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(obj, trailing=b""):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw + trailing).hexdigest()


def count(x):
    return type(x) is int and x >= 0


def check_row(r, n, arm):
    c, a = r["certified"], r["abstained"]
    slots = [r["selected_slot"][k] for k in ("0", "1", "2")]
    hist = [r["verification_histogram"][k] for k in ("112", "240", "380")]
    require(all(map(count, [c, a, *slots, *hist])) and c+a == r["streams"] == sum(hist) == n
            and sum(slots) == c and r["certification_rate"] == c/n
            and r["abstention_rate"] == a/n, arm + " certification")
    require(slots[2] <= hist[2] and slots[1] <= hist[1] and sum(slots[:2]) <= sum(hist[:2]),
            arm + " slot and stopping budget")
    fee = 112*hist[0] + 240*hist[1] + 380*hist[2]
    require(r["search"] == 136*n and r["verification"] == fee
            and r["online"] == 136*n + fee <= 516*n, arm + " online calls")
    if arm in F_NEW + F_OLD:
        steps = r["steps"]
        small, triggered, *changes = (steps[k] for k in STEPS)
        require(count(small) and count(triggered) and small <= steps["total"] == 60*n
                and triggered == (0 if arm.startswith("SingleSlotKG-") else small), arm + " fallback")
        if arm in F_NEW:
            require(all(map(count, changes)) and triggered >= changes[0] >= changes[1] >= changes[2],
                    arm + " change counts")
        else:
            require(changes == [None]*3, arm + " unrecorded historical changes")


def combine(rows):
    """Sum margins. Unknown historical counts stay unknown."""
    result = {}
    for key in ("streams", "certified", "abstained", "search", "verification", "online"):
        result[key] = sum(r[key] for r in rows)
    result["certification_rate"] = result["certified"]/result["streams"]
    result["abstention_rate"] = result["abstained"]/result["streams"]
    for key in ("selected_slot", "verification_histogram", "steps"):
        if all(key in r for r in rows):
            result[key] = {}
            for field in rows[0][key]:
                values = [r[key][field] for r in rows]
                result[key][field] = None if None in values else sum(values)
    return result


def check_pairs(pairs, arms, domains):
    expected = [(a, REFERENCE[0]) for a in NEW]
    for s0, s1, cascade in BRANCH.values():
        expected += [(s0, s1), (s1, cascade)]
    require([(p["left"], p["right"]) for p in pairs] == expected, "comparison roster")
    for p, (l, r) in zip(pairs, expected):
        both, x, y, neither = (p[k] for k in ("both", "left_only", "right_only", "neither"))
        h = p["task_net"]  # Two-stream left minus right certified counts, from -2 to +2.
        require(len(h) == 5 and all(map(count, [both, x, y, neither, *h])), l + " integer counts")
        n = arms[l]["streams"]
        require(both+x+y+neither == n == arms[r]["streams"] and both+x == arms[l]["certified"]
                and both+y == arms[r]["certified"], l + " contingency margins")
        groups = [d for d in domains.values() if l in d]
        lo = sum(max(0, d[l]["certified"]+d[r]["certified"]-d[l]["streams"]) for d in groups)
        hi = sum(min(d[l]["certified"], d[r]["certified"]) for d in groups)
        require(lo <= both <= hi, l + " domain margins")
        # A task with net zero can contain two opposing discordant streams.
        opposing = x-h[3]-2*h[4]
        require(2*sum(h) == n and 0 <= opposing == y-h[1]-2*h[0] <= h[2],
                l + " task difference frequencies")


def verify(summary, pairs):
    """Raise on mismatch. Inputs are the decoded JSON object and array."""
    s = summary
    require(s["status"] == "descriptive_only" and s["primary_comparisons"] == "unresolved",
            "scope of evidence")
    d, arms = s["domains"], s["arms"]
    require(set(d) == set(DOMAINS) | {FAC} and set(arms) == set(NEW+REFERENCE+F_NEW+F_OLD),
            "domain and arm roster")
    for family, tasks in {**DOMAINS, FAC: 24}.items():
        require(set(d[family]) == set(F_NEW+F_OLD if family == FAC else NEW+REFERENCE), family)
        for arm, row in d[family].items():
            check_row(row, 2*tasks, arm)
    for arm, row in arms.items():
        require(row == combine([v[arm] for v in d.values() if arm in v]), arm + " pooled")
    steps = {k: {a: arms[a]["steps"] for a in branch} for k, branch in BRANCH.items()}
    require(steps == s["facsize_steps"], "fallback panels")
    for key, main, fac, n in (("new", NEW, F_NEW, 784), ("historical", REFERENCE, F_OLD, 708)):
        groups = [combine([arms[a] for a in names]) for names in (main, fac)]
        require(groups == [s["groups"][name][key] for name in ("structure", "facsize")]
                and combine(groups) == s["totals"][key] and s["totals"][key]["streams"] == n,
                key + " subtotals")
    new = s["totals"]["new"]
    require(new["search"] == 106624 and new["verification"] <= 297920
            and new["online"] <= 404544 and s["new_source_calls"] == 0 and s["new_fits"] == 7,
            "new budget")
    parent = s["run_sha"]
    for stage in ("source_fit", "search", "terminal", "verification"):
        record = s["stages"][stage]
        fit = stage == "source_fit"
        paid = {k: new[k] if k == stage else 0 for k in ("search", "verification", "operating", "law")}
        require(record["parent"] == parent and record["records"] == (16 if fit else 784)
                and record["reused_models"] == (9 if fit else 0) and record["paid"] == paid, stage)
        parent = record["seal"]
    require(parent == s["verification_seal"], "final verification seal")
    check_pairs(pairs, arms, d)
    require(digest(s, b"\n") == SUMMARY and digest(pairs) == PAIRS, "frozen aggregate hashes")


def check_scope(raw):
    """Check counts in the released support inventory, without private policies."""
    require(hashlib.sha256(raw).hexdigest() == "f1540a7a4d79966561bfcb96330c380da6b281d884a4a8c596886a11dbb2f588", "scope SHA-256")
    p = json.loads(raw, object_pairs_hook=unique)
    r = p["support"]
    require(p["historical_keys"] == 5752 and p["quarantined"] == 4607
            and p["requested_nonanchor"] == 1133 and p["historical_hits"] == 40
            and p["blocked"] == len(r) == 8 and p["affected"] == len({x["conflict_group"] for x in r}) == 7,
            "scope and matches")
    require(all(x["sources"] == 1 and not x["projection_contains_vector"]
                and not x["has_parent_hash"] for x in r), "missing witness")
    require(sum(x["audit_contains_vector"] for x in r) == 3
            and sum(x["split"] == "audit" for x in r) == 7
            and sum(x["split"] == "verification" for x in r) == 1
            and {x["split"] for x in r if x["domain"] == "OPSD_EuroGrid"} == {"audit", "verification"},
            "audit types")
    require(p["historical_files"] == 15 and p["metadata_files_checked"] == 86
            and p["historical_digest_hits"] == p["new_audit_draws"] == p["cost_tests_performed"] == 0,
            "limits of evidence")


def unique(fields):
    obj = dict(fields)
    require(len(obj) == len(fields), "duplicate JSON key")
    return obj


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    raw = (here/"summary.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SUMMARY, "summary file SHA-256")
    summary = json.loads(raw, object_pairs_hook=unique)
    pairs = json.loads((here/"paired.json").read_bytes(), object_pairs_hook=unique)
    verify(summary, pairs)
    check_scope((here/"provenance.json").read_bytes())
    print("PASS  784 new and 708 historical streams, 8 certification tables, "
          f"{summary['totals']['new']['online']} new online calls. Operating outcomes unresolved.")
