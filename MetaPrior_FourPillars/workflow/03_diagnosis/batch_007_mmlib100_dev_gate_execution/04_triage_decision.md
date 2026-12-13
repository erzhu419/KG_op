# Round 7 Triage Decision — MMLIB100 Permanently Closed; Authorize Final Bounded Study 3 & Proof Amendments

- **Date**: 2026-12-13
- **Round / Batch**: Round 7 (`batch_007_mmlib100_dev_gate_execution`)
- **Evaluated Commit**: `4ce12e63` (`150/150` dev templates, `30/30` classes, `8/8` DAG components, `joint_gate_eligible=True`, `git_dirty=False`, `290/290` tests PASS, `Codex read-only PASS P0=0`, `0/390` confirmation templates evaluated or uploaded)
- **Handoff Commit**: `95095bb5`
- **External Analyst**: ChatGPT Web `6.3 Astra Pro (max)` (`985.8s`, zero downgrade; `attachments/Paper4_R7_Ruling.md` & `.pdf`)
- **Verdict**: **`CONDITIONAL_GO_FINAL_STUDY3_CLOSE_MMLIB100`** (`code_stage_complete` held strictly until Round-8 proof amendments + frozen Study 3 + read-only replay + release manifest complete)

---

## 1. Independent Verification of Every New Round-7 Ruling Calculation (Zero Blind Trust)

All 20 numerical/analytical assertions in `Paper4_R7_Ruling.md` were independently verified in Python (`scratch/p4_verify_astra_r7_math.py`):

| Ruling Claim (`Paper4_R7_Ruling.md`) | Independent Check | Status |
|---|---|---|
| Theorem 3 ($K=D=L=128, b=0.4, M=48, B_s=256, r_s=8, B_t=32$): $T=112$, $K_T A_0^n$, $P_g \le P_e$, $R_A/\Delta$ | $K_T A_0^n = 0.366903165$, $P_e \le 1.5932 \times 10^{-19}$, $R_A/\Delta \le 0.066248523$ (`<= 0.066249`) | **EXACT MATCH** |
| $H=1$ genie archive LB vs direct 96/action UB | Genie LB `0.021078492` (`> 0.021078`) vs Direct UB `0.003960498` (`0.00396050`) | **EXACT MATCH** |
| Menu-only direct LBs ($H=256, C=80$ and $H=156, C=110$) | `0.18359375` and `0.06640625` ($2 \le H^\star(m_\le) \le 156$) | **EXACT MATCH** |
| Unrestricted cube Fano LBs ($C=80$, $C=87$) & MAP UB ($H=26, C=504$) | Fano `0.09881256` & `0.06995866`; MAP UB `0.01515989` (`<= 0.015160`; $27 \le H^\star_{\mathrm{cube}} \le 220$) | **EXACT MATCH** |
| Inheritance thresholds at $H=256$ ($a_0$, $\rho_{\mathrm{menu}}$, $\rho_{\mathrm{cube}}$) | $a_0 = 0.4932226332$; $\rho_{\mathrm{menu}} \ge 0.725170$ (`0.726`), $\rho_{\mathrm{cube}} \ge 0.923733$ (`0.924`) | **EXACT MATCH** |
| Delayed-access illustration ($pA=\Delta$, 4 uses) & $M=12$ reference | Net $\ge 0.219381\Delta$; $M=12$ $R_A/\Delta \le 0.066574$ (`< 0.067005`) | **EXACT MATCH** |
| Simultaneous Hoeffding half-width (29 risks, $N=16,384, \alpha=0.05$) | `0.01467438` (`< 0.014675`) | **EXACT MATCH** |
| Exact rational moment convolution for Lemma 4 (Gaussian $\kappa=3$ & Laplace $\kappa=6$) | Gaussian `8, 8, 16`; Laplace `4, 8, 8` (at $B=128$: `0.678191` vs `0.678920` — exact to 6 digits!) | **EXACT MATCH** |
| Toy null sign-disagreement $1 - 2^{1-12}$ & two-world moment-only minimax regret | `0.99951171875`; minimax regret `0.09702283` (`>= 0.0970`) | **EXACT MATCH** |

---

## 2. Locked Editorial & Errata Decisions (Adopted Immediately)

1. **Track A Existing Central Proofs (`Theorems 1, 1B, 1C, Lemma 4, Proposition 1, Theorem 2, Proposition 2`)**: Qualified PASS with zero fatal errors. Round 8 adds:
   - **New Theorem 3** (Constructive Two-Sided Acquisition Boundary + matched $L=2$ zero-value counterexample + unrestricted cube bracket $27 \le H^\star_{\mathrm{cube}} \le 220$).
   - **Appendix Conditional-Design Corollary** ($\lim_{n\to\infty} -\frac{\log P_e(X)}{Mnr} = \frac{r-1}{4r}\log\cosh b$ a.s.) + explicit *"averaged over random designs"* qualifier on Theorem 1C.
   - **Proposition 1 expected-bias uniform-integrability proof**, atomless/6th-moment non-Gaussian conditions, $\alpha=0$ qualification, and two-world minimax moment-only regret $\ge 0.0970$.
   - **Theorem 2 / Proposition 2 tightenings** ($P_{\mathrm{err}} \ge (1-\sqrt{1-c^2})/2$, full-dictionary residual, explicit no-sharing-of-online-histories, $D_K(C) \le R_{\mathrm{race}}(C)$).
   - **Expanded Prior-Art Matrix** adding `Lee & Nelder`, `Ning, Hui & Welsh`, `Goos, Tack & Vandebroek`, `Sun, Apley & Staum (2011 OR)`, `Li, Liu & Ying (2016 AoS)`, `Hong & Jiang`, `Liu et al.`, `Keslin et al. (2023 OR)`, and an **Acquisition Economics row** (`Offline BAI`, `Yang et al.`, `Active anomaly detection`, `ENBS`).
2. **Track B (`MMLIB100`) Permanently Closed & Sealed**:
   - Keep `joint_gate_passed = False` and `confirmation_release_ready = False` permanently; 78 confirmation classes / 390 templates / 25 DAG components remain sealed forever. Zero refits, zero new splits, zero alternate primaries.
   - **Four Round-7 Handoff Errata Formally Corrected**:
     - `Erratum 1`: Delete "extreme native sign reversal prevalence" — under $m=12$ independent pure-noise contrasts $1-2^{1-12}=0.9995117$, matching observed `0.999498–0.999533`; report strictly as descriptive sign disagreement.
     - `Erratum 2`: Replace "97% wasted off-menu" with exact call ratios: `85.71%` (`4,608/5,376`) off-menu during fitting and `66.67%` (`4,608/6,912`) including finalist calls; note $r_t \in \{2,4,8\}$ puts `128, 256, 512` calls on-menu (depth and exposure move together).
     - `Erratum 3`: Report strictly *no observed crossing against the tested direct race on the dev grid* (never claim empirical proof of population $m_\le=0$); note delayed-menu reuses sunk draws and nominal menu is reconstructible from pool.
     - `Erratum 4`: State small raw-vs-skew gap (`-0.002657` ordinary / `-0.002623` conservative) is *compatible with* (not causal identification of) location cancellation. Also adopt precise custody phrasing ("no confirmation outcome evaluation and no held-out cluster upload, per custody record"), keep exact-graph vs WL distinct, and reconcile theory file counts (`683` lines / `30` functions / `71` collected cases vs stale `679 / 54`).
3. **Round 8 Authorized Scope (Final Code-Stage Round → `code_stage_complete = true`)**:
   - Complete ALL 6 P0 items in `Paper4_R7_Ruling.md` §15: proof amendments + frozen Study 3 preregistration & single execution (`16,384` outer draws across the 29 stochastic risks + deterministic rational Lemma 4 table, keeping `src/metaprior_var/` and `src/metaprior_mmlib/` 100% untouched in sibling package `src/metaprior_study3/`) + independent `Codex read-only` pre-run & post-run replay audit + complete `docs/code_stage_release_manifest.md`. Unconditional closure upon verified execution regardless of interior primary sign!
