VERDICT: PASS (P0=0)

| ID | Status | Independent verification |
|---|---|---|
| P0-2 | **PASS** | Live `git_dirty=False`. All 117 dirty/unknown rejection probes passed, including `[32]`, `[63]`, `31–63`, `32–63`, every reserved block and mixed experiments. All 41 clean-producer controls passed. |
| P2-6 | **PASS** | `[d]`, `[d,e]`, `[a,e]`, `[a,d,e]` reported **1, 2, 2, 2** distinct blocks respectively. Additional overlapping `[a,d]` control correctly reported **1**. |

**Diff scope PASS** — `40a08c5c..f31d9b45` contains exactly three files.

```text
M  MetaPrior_FourPillars/src/metaprior_var/phase05_summary.py
M  MetaPrior_FourPillars/tests/test_phase05_study.py
A  MetaPrior_FourPillars/workflow/03_diagnosis/batch_004_phase05_repair_and_build/02d_codex_final_pass.md
```

Zero changes outside `MetaPrior_FourPillars/`. Zero audit edits. Entry and exit Git status identical, including three pre-existing workflow changes. No reserved confirmation observations generated.

<details>
<summary>Exact verification commands run</summary>

```bash
git --no-optional-locks rev-parse --show-toplevel --show-prefix HEAD
git --no-optional-locks diff --name-only 40a08c5c HEAD
git --no-optional-locks diff 40a08c5c HEAD -- src/metaprior_var/phase05_summary.py tests/test_phase05_study.py
git --no-optional-locks diff --no-relative --no-renames --name-status 40a08c5c HEAD
git --no-optional-locks diff --name-only 40a08c5c HEAD -- ':/' ':(exclude,top)MetaPrior_FourPillars/**'
git --no-optional-locks status --porcelain -- src scripts tests
git --no-optional-locks status --porcelain
```

```bash
PYTHONPATH=src GIT_OPTIONAL_LOCKS=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B - <<'PY'
from hashlib import sha256
from metaprior_var import phase05 as s, phase05_summary as t, shards
p = shards.code_provenance()
print(p["git_commit"], p["git_dirty"], flush=True)
assert p["git_dirty"] is False and shards.is_clean_producer(p)
A,B,C,D = s.EXPERIMENTS
a,d,e = [s.pack(x,i,True,s.run_block(x,i,True),p) for x,i in [(A,0),(D,0),(D,1)]]
for group,n in [([d],1),([d,e],2),([a,e],2),([a,d,e],2),([a,d],1)]:
    text = t.report(t.summarize(group))
    assert f"from {n} development block{'s' if n>1 else ''}." in text
    print([(x["experiment"],x["block"]) for x in group],n,flush=True)
rows = {x:s.run_block(x,0,False) for x in (C,D)}
def fixture(x,i,q):
    def tag(h): return sha256(f"{i}:{h}".encode()).hexdigest()
    r = [dict(v,**{k:tag(v[k]) for k in ("target_hash","archive_hash") if k in v}) for v in rows[x]]
    return s.pack(x,i,False,r,q)
cases = [[(x,i) for i in ids] for x in (C,D) for ids in ([32],[63],range(31,64),range(32,64))]
cases += [[(D,i)] for i in range(33,63)] + [[(C,31),(D,47)],[(D,31)],[(D,64)]]
for q in (dict(p,git_dirty=True),dict(p,git_commit="unknown"),dict(p,git_commit="unknown",git_dirty=None),p):
    rejected = 0
    for case in cases:
        expect = q != p and any(32 <= i <= 63 for x,i in case)
        try:
            t.summarize(fixture(x,i,q) for x,i in case)
        except ValueError as exc:
            assert expect and str(exc) == "confirmation blocks 32–63 require a clean, committed producer", (case,exc)
            rejected += 1
        else:
            assert not expect, (case,q)
    print(q["git_commit"],q["git_dirty"],rejected,len(cases)-rejected,flush=True)
PY
```

Exit code `0`. Non-smoke probes used development block 0 rows with synthetic block identities.

</details>