# Round 3 — Track B Final Verification

**VERDICT: FAIL — six correctable P1 findings remain.** No fatal scientific defect was identified. Proposition 4 survives independent verification.

The audit was strictly read-only. No files were modified.

## 1. Mathematical and numerical verification

The 85-digit interval verifier completed successfully with exit code `0`. Independent calculations confirmed the following.

| Certificate | Verified value | Status |
|---|---:|---|
| Menu purchase tolerance | 0.57307669 | PASS |
| Cube purchase tolerance | −0.14034749 | PASS |
| Maximum depth sensitivity | 3.13716 × 10⁻¹² | PASS |
| Four-bin Paley upper bound | 0.054588383435 | PASS |
| Redraw lower bound | 0.359443064823 | PASS |
| Inherited-support DP lower bound | 0.043850907625 | PASS |
| Optimal archive lower bound | 0.075410123345 | PASS |
| Guaranteed separation | **0.020821739910** | PASS |
| Conditional Jensen KL bounds | 0.036795931266 / 0.036310247696 | PASS |
| Fano slack | +0.000840910447 | PASS |
| Unrestricted material advantage | >0.025761 | PASS |
| Depth-16, 12-task error bound | 0.002402352925 | PASS |
| Single-row archive risk | 0.493222633165 | PASS |
| Eight-group menu upper bound | 0.473544509659 | PASS |
| Pooled direct upper bound | 0.016368762867 | PASS |
| Single-group LR risk | 0.056513131035 | PASS |

## 2. Remaining findings

| ID | Location | Finding |
|---|---|---|
| P1-01 | `main.tex:64`, §§1–2, Figure 1 | Bounded fixed-signal optimal depth requires a fixed depth to remain feasible. For prime \(p\), budget \(B=p^2\) admits only interior depth \(p\). EC.1 correctly states the qualification. |
| P1-02 | EC.2:267 | The eight-group proof describes \(8F\) as the sign-averaged conditional bound. The sign-specific bounds are \(7F\) and \(F\), averaging to \(4F\). The final numerical bound is correct. |
| P1-03 | §7.2:48, EC.5:371 | The upload disclosure appears twice. Both statements are supported by custody records, but the requested single-disclosure condition remains unmet. |
| P1-04 | EC:246,365 | `verify_prop4_certificates.py` appears twice in the compiled EC, violating acceptance gate 9. |
| P1-05 | EC.1–EC.4 | All 11 main mathematical statements have corresponding proofs, but the verbatim restatements required by acceptance gate 10 are absent. |
| P1-06 | PDF pp. 17, 20, 24, 28–29 | Main tables remain embedded despite the specific placement instruction in the [Operations Research submission guidelines](https://pubsonline.informs.org/page/opre/submission-guidelines). |

## 3. Empirical, citation and compilation gates

| Check | Result |
|---|---|
| Study 2 SGS, duration equations, calibration budgets, 64 + 832 sites, planning alternative | PASS |
| Study 2 development evidence | PASS — 0/17, confirmation exclusion preserved |
| Study 1 six requested recovery counts | PASS |
| Tables 3 and 5, non-pooling, Proposition 3(a) | PASS |
| Uniform \(r=8\) shift | PASS — \(aV=0.475,\ +0.025t\) |
| Seven data-driven tables | PASS — byte-identical in-memory reproduction |
| Study 3 numerical ledgers | PASS — 29 risks, 163,053,568 calls, 48/77/115 |
| [INFORMS Policy 13.8](https://www.informs.org/content/download/425687/4763331/file/Section-13-%20Publications.pdf#page=38) acknowledgment | PASS |
| Data and Code Availability | Statement present; accompanying anonymous package unverified |
| Abstract | PASS — 190 whitespace-delimited words, zero TeX/math commands |
| Double-blind identity leaks | 0 |
| Protected Git diff | Empty, exit 0 |
| PDF pagination | PASS — 30 main + 3 references + 22 EC |
| Undefined references / citations / duplicate labels | 0 / 0 / 0 |
| BibTeX warnings / overfull hboxes >5 pt | 0 / 0 |
| Bibliography reconciliation | PASS — 38/38, 83 citation occurrences |
| Final PDF snapshot | PASS — SHA-256 identical |

## 4. Acceptance contract

**14/14 cannot be certified.** Gates 9 and 10 remain unsatisfied. Gate 11 cannot receive an unconditional PASS while the mathematical scope and proof discrepancies remain. The current Round 3 Track A clearance is unavailable, and the existing `latexmk` database predates the final sources. Compilation checks therefore rely on the matching final PDF and logs.

No new simulations or frozen-science changes are necessary to resolve the identified findings.

```text
P0_COUNT: 0
P1_COUNT: 6
VERDICT: FAIL
```