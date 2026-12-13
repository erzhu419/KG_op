# Independent Hostile Read-Only Audit — Round 8 Part A (OR Proof Amendments, Theorem 3, Appendix A & `theory_ext.py`)

You are a hostile, zero-trust referee & forensic auditor (`read-only` sandbox) auditing Round 8 Part A of Paper 4 (`MetaPrior_FourPillars`) against `workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/attachments/Paper4_R7_Ruling.md`.

## Files to Audit
1. `docs/theory_proofs_v1.md` (especially all edits since commit `a550d081`, Sections 2–8 and Appendix A)
2. `src/metaprior_mmlib/theory_ext.py`
3. `tests/test_theory_proofs.py`

## Mandatory Checks (Verify Independently — Do NOT Trust Claims)
1. **Frozen-Digest & Scope Isolation**: Verify `git diff a550d081 -- src/metaprior_var/` is empty, both `metaprior_var.shards.source_digest() == "320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972"` and `metaprior_mmlib.dev_gate.producer_digest() == "92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce"` match verbatim.
2. **Line-by-Line Mathematical Verification**:
   - **Sections 2–4**: Check every wording repair mandated by `Paper4_R7_Ruling.md` §§2, 4 (restricted invariant experiment qualification, weak-signal-first limit order, main-text balanced-column note, Theorem 1C *"averaged over random designs"* in theorem statement, Lemma 4 true-column-only scope + exact rational table `8,8,16` & `4,8,8`, Laplace `B=128` fractions `1613742975/2379481984` vs `1642412625/2419153808`). Recompute those exact fractions independently!
   - **Section 5 (Prop 1 UI Proof & Non-Gaussian & Decisions)**: Check EVERY step of the finite-sample expected-bias uniform-integrability proof ($\overline{\log Q} \le c_m^0 \le ta + \log\bar Q$, penalized sandwich, $J_m^{-1} \le t + 1/S$, AM–GM for $\ell > 1/a$, $W(x) \ge \min(x/e, 1)$, domination of BOTH terms of $\Delta_m$!). Check the $\kappa=3$ non-Gaussian second-order counterexample ($W = S U$, moments `1, 3, 81/7` and $ER^3$ formula!). Check $\alpha=0$ infimum note and two-world moment-only minimax regret `0.09702283`.
   - **Section 6 (Theorem 2 & Proposition 2)**: Check $P_{\mathrm{err}} \ge (1 - \sqrt{1-c^2})/2$, full-dictionary projection $b^2(q_{\mathrm{pair}} - \|v_S\|^2/\|v\|^2)$, explicit no-sharing-of-online-histories restriction, and $D_K(C) \le R_{\mathrm{race}}(C)$ asymmetry.
   - **Section 7 (Theorem 3)**: Check EVERY inequality, constant, edge case, and proof step: exact transfer risk (29), $T=112$, $K_T A_0^n$, $P_g \le P_e < 1.60\times 10^{-19}$, $H=1$ genie LB (30) vs $64 F_{95,95}(e^{-0.8})$, menu coupling LB (31) at $H=256$ & $H=156$, unrestricted cube Hoeffding + Fano LB (32) at $H=256$ & $H=220$ (verify Hoeffding $I \le b^2/4$ and Fano step!), iid cube MAP UB (33) at $H=26$, inheritance thresholds (`0.726`, `0.924`), delayed 4-use net `>= 0.21938`, $M=12$ witness (`< 0.000756`, `<= 0.066574`), and matched $L=2$ zero-value equivalence (including the cube-probe coupling in §7.7!).
   - **Section 8 (Prior-Art Matrix)**: Check all required precedents & URLs from `Paper4_R7_Ruling.md` §14, plus the profiling-vs-invariance remark!
   - **Appendix A (Conditional-Design Corollary)**: Hostilely check EVERY step of the proof of $\lim_{n\to\infty} \frac{-\log P_e(X)}{Mnr} = \frac{r-1}{4r}\log\cosh b$ a.s.! Especially check: in the lower bound, are the tilted mismatch law $\mathrm{Gamma}(a, a\cosh b)$, the log-ratio formula $\pm 2a(Y\sinh b - b)$, its mean $\pm 2a(\tanh b - b)$, its variance $4a\tanh^2 b$, and the sign-matching / $E_Q|L| = o(n)$ argument 100% rigorous? In the upper bound, check the fixed-sign product affinity $A_{n,X}(z)$, the limit $f(z)$, uniform convergence on $[-2b-1, 2b+1]$, and the conditional scale integral!
3. **Code & Edge-Case Audit (`theory_ext.py` & `test_theory_proofs.py`)**: Run `pytest -p no:cacheprovider -q tests/test_theory_proofs.py` and test edge inputs on all new functions (`exact_rational_sample_variance_moments`, `exact_rational_lemma4_table`, `two_world_minimax_regret`, `theorem3_acquisition_bounds`) for silent errors, floating-point cancellation, invalid-argument handling, or tautological tests.

## Required Output Format
Classify every real defect strictly as `P0` (mathematical error, broken proof step, numerical discrepancy, missing mandated amendment, frozen-digest violation, or real code bug), `P1` (minor clarity/edge-case gap), or `P2` (cosmetic). End with an explicit verdict line:
- `VERDICT: PASS (P0=0)` if zero P0 defects remain, OR
- `VERDICT: FAIL (P0=<count>)` listing exact file/line fixes needed.
