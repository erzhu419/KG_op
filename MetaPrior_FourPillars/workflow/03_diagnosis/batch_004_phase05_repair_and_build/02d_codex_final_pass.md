VERDICT: FAIL (P0=1, P1=0, P2=1)

**Cluster confirmation remains on HOLD.** Three closures pass completely. Two residual defects were independently reproduced at commit `40a08c5c`.

| ID | Status | Independent verification |
|---|---|---|
| P0-2 | **FAIL** | Live `git_dirty=False`. The runner rejects dirty and unknown producers across all 32 reserved blocks. However, `phase05_summary.py:260–264` rejects them only when the C block IDs exactly equal `32–63`. Dirty and unknown inputs covering `[32]`, `[63]` or `31–63` are accepted. Their materiality gates remain ineligible. |
| P1-5 | **PASS** | `theory.py:183` uses log-mass evaluation at `b >= 4.0`. The exact `b=8` reproducer returns `(0,1)` at all four requested scales. |
| P1-6 | **PASS** | All 298 CLI checks passed before directory creation. Both crossing intervals, full start 64 and every reserved smoke start were rejected. The legacy runner protects overlapping intervals by default, with an explicit `--allow-reserved-blocks` override. |
| P2-5 | **PASS** | Both adverse-boundary panels pass. Computed UCBs were `0.025000000000000022` and `0.024999999999999994`. A genuine excess of `1e-10` correctly fails. |
| P2-6 | **FAIL** | The original two-block D-only reproducer passes, and the conditional JSON description is correct. However, `phase05_summary.py:413–417` counts per-experiment block cardinalities. A valid summary containing A block 0 and D block 1 incorrectly reports **1 development block** despite containing two distinct block IDs. |

### Regression and repository checks

| Check | Result |
|---|---|
| HEAD | `40a08c5c578a3faa5ad98d9e641b454fe58a8b65` |
| Executable producer | `git_dirty=False` |
| Source SHA-256 | `ef9a4aeab1cad53efa0e9bc9ff3e9c62709661c972d808cb30863365aab6bc8e` |
| Requested test suites plus targeted regression tests | **43 passed** |
| Frozen V2 replay | **143/143 cells**, summary and report hashes matched |
| Changes outside `MetaPrior_FourPillars/` | **0** |
| Git status at entry and exit | Identical, three pre-existing workflow changes |
| Audit filesystem edits | **0** |
| Reserved confirmation observations generated | **0** |

The two filesystem-dependent tests ran with in-memory storage and in-process CLI execution. Their original numerical computations, assertions and frozen hash comparisons were preserved. Physical publication and locking were excluded from this read-only verification.

### Exact verification commands

<details>
<summary>Git inspection and execution environment</summary>

```bash
git --no-optional-locks rev-parse HEAD
git --no-optional-locks diff 21967f96 HEAD
git --no-optional-locks diff --check 21967f96 HEAD
git --no-optional-locks status --porcelain -- src scripts
git --no-optional-locks status --porcelain=v1 --untracked-files=all
git --no-optional-locks diff --name-only 21967f96 HEAD -- ':/' ':(exclude,top)MetaPrior_FourPillars/**'
git --no-optional-locks status --porcelain=v1 --untracked-files=all -- ':/' ':(exclude,top)MetaPrior_FourPillars/**'

export PYTHONPATH=src:scripts:tests PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

</details>

<details>
<summary>P0-2, P1-6 and P2-6 — producer, CLI and reporting probes</summary>

The confirmation metadata probes use development block 0 rows with synthetic block identities. They never generate reserved observations.

```bash
python3 -B - <<'PY'
import contextlib as ctx, io, sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import run_phase05_study as v3, run_phase0_pilot as v2
from metaprior_var import phase05 as s, phase05_summary as t, shards
p = shards.code_provenance()
print(p,flush=True)
assert p["git_dirty"] is False and shards.is_clean_producer(p)
dirty = dict(p,git_dirty=True)
unknown = dict(p,git_commit="unknown",git_dirty=None)
class Stop(Exception): pass
def cli(mod,args,err=None,q=p):
    log = io.StringIO()
    with patch.object(sys,"argv",["audit",*args.split()]), patch.object(Path,"mkdir",side_effect=Stop), patch.object(v3,"code_provenance",return_value=q), ctx.redirect_stderr(log):
        try: mod.main()
        except Stop: assert err is None
        except SystemExit as e: assert e.code==2 and err and err in log.getvalue().split("error:")[-1]
        else: raise AssertionError(args)
cli(v3,"--allow-dev-blocks --block-start 31 --block-count 2","restricted")
cli(v3,"--block-start 63 --block-count 2","confirmation runs")
cli(v3,"--block-start 64","confirmation runs")
cli(v3,"--smoke --block-start 31 --block-count 2","count 1")
cli(v3,"--allow-dev-blocks --block-start 0 --block-count 32")
cli(v3,"--block-start 32 --block-count 32")
cli(v2,"--block-start 31 --block-count 2","reserved")
cli(v2,"--block-start 0 --block-count 65","reserved")
cli(v2,"--block-start 64")
cli(v2,"--allow-reserved-blocks --block-start 32")
for i in range(32,64):
    a = f"--block-start {i}"
    for f in (" --smoke"," --smoke --allow-dev-blocks"): cli(v3,a+f,"reserved")
    for f in (""," --smoke --experiment partial_transfer"): cli(v2,a+f,"reserved")
    for q in (dirty,unknown,dict(p,git_dirty=None),dict(p,git_commit="unknown")):
        cli(v3,a,"clean, committed producer",q)
    cli(v3,a)
print("298 CLI checks passed",flush=True)
A,B,C,D = s.EXPERIMENTS
def smoke(e,i): return s.pack(e,i,True,s.run_block(e,i,True),p)
a,b,c,d,e = [smoke(x,0) for x in (A,B,C,D)]+[smoke(D,1)]
for group in ([d],[d,e],[a,e],[a,d,e],[b],[c]):
    z = t.summarize(group)
    lines = t.report(z).splitlines()
    print({k:v["block_ids"] for k,v in z["experiments"].items()},lines[6],lines[-1],flush=True)
rows = s.run_block(C,0,False)
def fixture(i,q):
    def tag(h): return sha256(f"{i}:{h}".encode()).hexdigest()
    r = [dict(x,archive_hash=tag(x["archive_hash"]),target_hash=tag(x["target_hash"])) for x in rows]
    return s.pack(C,i,False,rows if i==32 else r,q)
for q in (dirty,unknown,p):
    for ids in ([32],[63],range(32,64),range(31,64)):
        try:
            g = t.summarize(fixture(i,q) for i in ids)["materiality"]
            print(q["git_dirty"],ids,"accepted",g["eligible"],g["passed"],flush=True)
        except ValueError as exc:
            assert "clean, committed producer" in str(exc)
            print(q["git_dirty"],ids,"rejected",flush=True)
PY
```

</details>

<details>
<summary>P1-5 and P2-5 — independent numerical probes</summary>

```bash
python3 -B - <<'PY'
import numpy as np
from unittest.mock import patch
from metaprior_var import theory as f, phase05_summary as t
X = np.array([[1,1,-1],[1,-1,-1],[1,1,1],[1,-1,1],[1,1,1],[1,-1,-1]])
S2 = np.array([1e-9,5e-9,1.,1e-9,.4,1e-9])
for b in (4.,8.):
    with patch.object(f,"logsumexp",wraps=f.logsumexp) as log:
        out = [f.decode_pair_invariant([(X,x*S2,4)],b,0.) for x in (1.,.1,1e-5,1e5)]
        print(b,out,log.call_count)
        assert out == [(0,1)]*4 and log.call_count == 12
for a,b in ((.500,.525),(.125,.150),(.500,.5250000001)):
    row = {m:{t.ENDPOINT:b} for m in t.CHALLENGERS}
    row[t.COLD] = {t.ENDPOINT:a}
    checks = t._cold_checks([[dict(regret=row)]]*32)
    print(a,b,checks[t.PRIMARY]["ucb95"],checks[t.PRIMARY]["passed"])
    assert all(v["passed"] is (b <= .525) for v in checks.values())
PY
```

</details>

<details>
<summary>Read-only pytest — 43 passed in 67.60 seconds</summary>

```bash
python3 -B - <<'PY'
import contextlib, fnmatch, pytest, runpy, subprocess, sys
from pathlib import Path
from metaprior_var import shards
class RAM:
    @pytest.fixture
    def tmp_path(self):
        return Path("/virtual")
    @pytest.fixture(autouse=True)
    def io(self,request,monkeypatch):
        if request.node.name not in ("test_all_143_phase0_cells_and_reports_match_86ac8af7","test_reconcile_phase0_solver_block_zero"): return
        files,m = {},monkeypatch.setattr
        def run(cmd,check):
            assert check and cmd[0]==sys.executable
            m(sys,"argv",cmd[1:])
            runpy.run_path(cmd[1],run_name="__main__")
        def get(path):
            if path not in files: raise FileNotFoundError(path)
            return files[path]
        if hasattr(request.module,"TemporaryDirectory"):
            m(request.module,"TemporaryDirectory",lambda **kw: contextlib.nullcontext("/virtual"))
        m(subprocess,"run",run)
        m(shards,"claim",lambda p: contextlib.nullcontext())
        m(shards,"atomic_write",lambda p,s: files.update({p:(s+"\n").encode()}))
        m(Path,"mkdir",lambda *a,**kw: None)
        m(Path,"exists",lambda p: p in files)
        m(Path,"rglob",lambda p,pat: (f for f in files if fnmatch.fnmatch(f.name,pat)))
        m(Path,"write_text",lambda p,s,**kw: files.update({p:s.encode()}))
        m(Path,"read_bytes",get)
        m(Path,"read_text",lambda p,**kw: get(p).decode())
args = "-q -s -p no:cacheprovider -p no:tmpdir tests/test_phase0_frozen.py tests/test_phase05.py".split()
extra = "decode_pair_invariant_b8_scale_tie_invariance adverse_boundary_is_symmetric_under_floating_point_rounding materiality_rejects_floating_point_equality full_contamination_veto_survives_favorable_group_means only_four_state_primary_can_decide_materiality"
sys.exit(pytest.main(args+["tests/test_phase05_study.py::test_"+x for x in extra.split()],plugins=[RAM()]))
PY
```

</details>

### Required remaining closures

- **P0-2** — Reject dirty or unknown producers whenever a non-smoke confirmation input intersects blocks 32–63, including incomplete and extended ranges.
- **P2-6** — Calculate the overall smoke block count from the union of actual `block_ids`, or explicitly describe counts per experiment.

**Final disposition — `needs_targeted_fix`.** No V2 numerical drift detected. No files edited.