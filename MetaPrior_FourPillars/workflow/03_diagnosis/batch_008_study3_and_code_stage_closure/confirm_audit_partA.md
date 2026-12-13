# Independent Read-Only Confirmation Audit — Round 8 Part A (Verify Clearance of ALL 8 P0 + 3 P1 + 1 P2 from `02a_codex_audit_proofs.md`)

You are a hostile, independent `read-only` confirmation auditor checking commit `92410a71f594647be72bc62bdd25d703ef2e1ec1` of Paper 4 (`MetaPrior_FourPillars`) against `workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/02a_codex_audit_proofs.md`.

## Mandatory Checks
1. Verify EVERY prior finding in `02a_codex_audit_proofs.md` (`P0-01` through `P0-08`, `P1-01` through `P1-03`, `P2-01`) is genuinely resolved — test every single reproducer independently in Python (`b=355, B_t=2, L=2`; `b=1e-9, B_t=10**18`; `b=1e-20`; `b=1e-16, B_t=2, L=2`; `b=5e-324`; `b=1e-8, B_s=2*10**18, r_s=2, M=1, H=10**18`; `M=151, H=1`; `budgets=(10**155,), depths=(2,)`; impossible moment sequence `(1,0,1,0,3,0,0,0,0)`; invalid `H=complex(inf,0)` and 0-d numpy `inf`; `a_0(L)` definition in `docs/theory_proofs_v1.md`).
2. Check that ZERO regressions were introduced in `docs/theory_proofs_v1.md` or `src/metaprior_mmlib/theory_ext.py` and run `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src PYTEST_ADDOPTS=--capture=sys pytest -p no:cacheprovider -q tests/test_theory_proofs.py`.
3. Verify BOTH frozen digests remain 100% verbatim:
   - `metaprior_var.shards.source_digest() == "320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972"`
   - `metaprior_mmlib.dev_gate.producer_digest() == "92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce"`

End with an explicit verdict line:
- `VERDICT: PASS (P0=0)` if zero P0 defects remain, OR
- `VERDICT: FAIL (P0=<count>)` listing exact remaining defects.
