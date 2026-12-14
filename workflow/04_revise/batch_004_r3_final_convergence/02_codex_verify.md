## Round 3 — Final sign-off

**P0 = 0 / P1 = 1 / P2 = 1**, counted by outstanding Round 2 defect ID.

| Verification | Result | Independent evidence |
|---|---|---|
| P1-2 · Clean replication | PASS | Exit 0. All 17 tables and 4 figures reproduced. |
| P1-2 · Requested mutations | PASS | 14/14 principal mutations rejected, plus deletion, nullification, \(10^{-13}\) and ±1 ULP mutations. |
| P1-2 · Exact loss records | PASS | 5,725 records, all 11,450 endpoints independently verified for exact outward binary64 rounding. |
| P1-2 · Counterexamples | PASS | Both binary-error inequalities confirmed. Independent path enumeration gives \( -12/175 \). The verifier calculates totals from explicitly encoded path counts. |
| P1-2 · Verification scope | **FAIL** | Four additional mutations passed with refreshed checksums. Coverage remains overstated. |
| P2-3 · Precision attribution | PASS | Recomputed −0.4811012984 and +0.0104112107. Section 5 correctly identifies EC.8B’s rounding. |
| P2-9 · Clean compilation | **FAIL** | Zero formal LaTeX/font warnings, overfull boxes or undefined references. **17 persistent underfull hboxes** remain. |
| P2-9 · BibTeX | PASS | 47/47 cited, zero warnings. |
| P2-9 · Manifest and anonymity | PASS | Exactly seven sealed files. Both excluded file hashes absent from the manifest. No author, host or project-commit leaks detected. |
| Algorithm EC.2 and EC.3.3 | PASS | Warm LP, bound-only updates, deterministic priority, decision clock and both full-trace discovery conditions match frozen code. |
| Theorem 1(ii)–(iii) | PASS | Observed upper rank, uniform cost floor and EC.1 transition hypotheses confirmed. |
| Midpoint-tree formula | PASS | **680/680** eligible triples matched independently. |
| EC symbols | PASS | All three revised symbols resolve without collisions. |
| PDF layout | PASS | Main **29/29**, EC **21/24**. All 30,292 word boxes within page boundaries. Zero duplicated notes. EC.10 precedes EC.5. |

### Remaining defects

**P1-2 — Verifier coverage.** Additional mutations accepted with exit 0:

- `verify_replication.py:107` accepts `"nan"` and `"inf"` as exact rational endpoints.
- A one-ULP change to a bracket lacking `loss_exact` passes.
- Lines 372–379 accept compensating timestamp changes that alter the published seven-rescue minimum from +0.0929 to +0.0928.
- Lines 231–234 verify the corrected KL bound without checking the actual-versus-naive violation.

Consequently, `ec5_provenance.tex:39`, `main.tex:83` and `README.md:7,26` still overstate verification coverage.

The genuine rescue calculations are correct.

| Rescued | Subsets | Minimum | Maximum |
|---:|---:|---:|---:|
| 7 | 120 | +0.0928520734 | +0.0929866117 |
| 8 | 45 | −0.0007303266 | −0.0006314947 |
| 10 | 1 | −0.1878732210 | −0.1878732210 |

**P2-9 — Strict zero-warning requirement.** The [fresh compilation log](/tmp/codex_r3_manuscript.hiqnteTW/main.log) contains 17 underfull-box diagnostics, including ten at badness 10000. These originate in `sec1_intro_lit.tex:49`, `sec3_theory.tex:57,78,90` and `ec1_proofs.tex:19`.

The untouched Stage 1 seal retains a separate internal provenance digest. The requested seven-file manifest itself is clean.

Repository remained strictly read-only. All tests ran under `/tmp`. No scientific cohort was rerun.

**VERDICT: FAIL**