# Round 5 Triage Decision — Phase-0.5 Confirmation Closure & Strategic Fork

- **Date**: 2026-12-13
- **Round / Batch**: Round 5 (`batch_005_phase05_confirmation_results`)
- **Producer Commit**: `0665d06e` (`git_dirty=false`, `184/184` tests PASS, independent `Codex read-only` `PASS P0=0`, `source_digest: 320e4ad9...c972`)
- **Handoff Commit**: `b43b78f1`
- **External Analyst**: ChatGPT Web `6.3 Astra Pro` (`max`, 18.3-min run, zero downgrade; independently regenerated all 3,392 observations from pinned GitHub code)
- **Verdict**: **`PIVOT_TO_DESIGN_STRATEGIC_FORK`** (Phase-0.5 `P0-09` FAIL formally accepted; 16-mask & 9-mask lattices permanently retired; Phase-1 confirmation HELD; pausing for PI decision on Strategic Fork)

---

## 1. Independent Verification of Every Ruling Claim (Zero Blind Trust)

Before accepting `6.3 Astra Pro`'s ruling (`attachments/Paper4_Phase05_Decision.md`), we independently verified every new mathematical derivation and empirical baseline on our own runtime (`scratch/p4_verify_astra_r5_math.py` + `scratch/p4_verify_astra_r5_part2.py`):

| Claim from `Paper4_Phase05_Decision.md` | Independent Check Result | Status |
|---|---|---|
| **Theorem 1C** fixed-signal exponent $g_b(r) = \frac{1}{r}\log\frac{2}{1+\cosh(b)^{-(r-1)/2}}$ continuous optima | $b=0.25 \Rightarrow r^\star = 16.1667$ ($g=0.006830$); $b=0.40 \Rightarrow r^\star = 10.2566$ ($g=0.016010$) | **EXACT MATCH** |
| **Theorem 1C** proof bounds: unitary Cauchy-Schwarz $\rho(z)\le A_0$; conditional total integral $\ge 2e^{-1/8}/\sqrt{T}$; lower-bound 2nd moment $\mathbb{E}_Q[(\log(p/q))^2] \le 8(A_0^{-1}-1)$ | Max $\rho(z)-A_0 = 0.000$; min integral ratio $= 1.6545 \ge 1$; universal bound proved via $u^2 \le 2(\cosh u - 1)$ (max Gamma grid ratio $= 0.99844 \le 1$) | **100% VERIFIED** |
| **Prop 1 Non-Gaussian Kurtosis**: $c_1^{\mathrm{raw}} = \frac{1}{2}-aV$, $c_1^{\mathrm{corr}} = -\frac{(r-1)(\kappa-3)}{2r}$ | SymPy exact match; 200k-draw Lambert-W MC at $r=4,t=0.02$: Gaussian `-0.0004` vs `0`, Laplace ($\kappa=6$) `-0.0179` vs `-0.0225`, Uniform ($\kappa=1.8$) `+0.0101` vs `+0.0090` | **100% VERIFIED** |
| **Non-Gaussian Moment-Score Bridge**: $A_n=1-\frac{2}{n}+\frac{2}{n^2}$, $D_n=1-\frac{2}{n}+\frac{3}{n^2}+\gamma(\frac{2}{n^2}-\frac{3}{n^3})$, $r^\star_{\mathrm{moment}}\sim\sqrt{\frac{4B}{3(\kappa-1)}}$ | SymPy exact match (`diff_Dn = 0`); MC at $n=5,\text{Exp}(\gamma=6)$: `1.0606` vs `1.0560`; SymPy optimal $c = \frac{2\sqrt{3}}{3\sqrt{\kappa-1}}$ | **100% VERIFIED** |
| **Day-1 Tail Reversal & Location Cancellation** | $T_A$: mean `100`, sd `1`, $\mathrm{CVaR}_{0.95}=101$; $T_B$: mean `99.9`, sd `1`, $\mathrm{CVaR}_{0.95}=104.2589$; $\hat q' e^{(\hat g+c)/2} = \hat q e^{\hat g/2}$ identically | **100% VERIFIED** |
| **Equal-Cost Direct Target-Only Baseline on `exp05b` (`blocks 32–63`)** | Independent replay on exact `phase05._streams(block, 2)` menus: Two-stage direct **`0.1034`** (Astra: `0.1017`) vs `GlobalWarmCold_Skew` **`0.8321`** (`r_s=8`) / **`0.7826`** (`r_s=4`); Reuse horizons $H=1,8,32,64,\infty$: `0.1041, 0.4542, 0.6914, 0.7621, 0.7981` (matching Astra's `0.1038, 0.4486, 0.6782, 0.7722, 0.8055`) | **REPRODUCED** |

---

## 2. Final Phase-0.5 Adjudication Decisions (Locked)

1. **Formal Acceptance of `P0-09` FAIL & Permanent Retirement of Blockwise Lattices**:
   - On fresh confirmation blocks `32–63`, `DiagQ_4State_Skew` (`0.8110` on C, `0.9393` on B) lost to `GlobalWarmCold_Skew` (`0.7620` C, $\Delta = +0.04905\ [0.01320, 0.08490]$; `0.8922` B), `GlobalCalibrated_Skew` (`0.7775` C, $\Delta = +0.03354\ [0.00374, 0.06334]$), `DiagRE_Gamma_Skew` (`0.7868` C / `0.8872` B), and `UnconditionalPool_Skew` (`0.7392` C / `0.8406` B).
   - **Action**: Permanently retire all 16-mask and 9-mask blockwise borrowing lattices from the main method. No further lattice repair rounds are authorized. Preserve the negative finding transparently.
   - **Statistical precision note**: Registered Holm $p=1$ comes from one-sided superiority tests against margin `-0.025`, not reverse-direction inferiority tests; retirement is grounded in the positive pointwise intervals and failed materiality gate. Similarly, adverse figures `.1090, .0473, .1169` are UCB95s (point means `+.0037, -.0710, +.0148`).
2. **Freeze `GlobalWarmCold_Skew` as the Single Transfer Estimator**:
   - Two experts: cold $\mathcal{M}_0: GP(0, K_0)$ vs warm $\mathcal{M}_1: GP(\Phi\mu, \Phi(C+U)\Phi^\top + 0.05 K_0)$, equal prior $\pi_0=\pi_1=1/2$, intercept variance $4$, leading skew correction applied after Laplace evidence weights.
   - **Safety disclosure**: On exploratory replay of the 9 adverse checks, `GlobalWarmCold_Skew` passes only `3/9` (`+0.1274` at 100% coherent reversal, `+0.1196` at 100% wrong support). Withdraw any general negative-transfer protection claim. Retain `UnconditionalPool_Skew`, `GlobalCalibrated_Skew`, `DiagRE_Gamma_Skew`, and raw-vs-skew controls as mandatory secondary comparators.
3. **Elevate the Two-Regime Allocation & Archive-Economics Framing**:
   - **Working Title**: ***When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty***
   - The equal-cost direct target-only finding (`0.1017` vs `0.8321`, and even sunk `H=\infty`: `0.8055` vs `0.8321` unresolved) proves that a paid-archive operational superiority claim is **currently unsupported** when candidate menus are known before simulation and calls are freely reallocable.
   - Meanwhile, the **Two-Regime Allocation Theory** is genuinely deep and OR-ready:
     - Weak-signal unknown-scale law: $r^\star_{\mathrm{inv}} \sim \sqrt{2B/3}$ vs known-scale $r^\star_{\mathrm{known}} \sim \sqrt{2B}$ (with `exp05a` invariant vs correctly integrated $N(0,1)$-intercept MAP agreeing on **637/640** cases!).
     - Competing fixed-signal law (**Theorem 1C**): $-\frac{\log P_e}{MB} \to g_b(r) = \frac{1}{r}\log\frac{2}{1+\cosh(b)^{-(r-1)/2}}$ with **bounded** optimum $r^\star_{\mathrm{fixed}}$ (`16.17` at $b=0.25$, `10.26` at $b=0.40$) — proving the weak-signal and fixed-signal limits **do not commute**!
     - Operational evidence on `exp05b` (`GlobalWarmCold_Skew` averaged over all 8 settings per block): $(R_4 + R_8 - R_{16} - R_{32})/2 = -0.19127\ [-0.28431, -0.09823]$ proves excessively deep archives harm deployed decisions, while refuting universal optimality of $\sqrt{2B/3}$ (`r_s=4` beats `8` overall; `r_s=2` wins at `B=128, b=0.40, 14x4`).
   - **Proposition 1** stays strictly scoped (fixed-shape Gamma noncanonical log link, double-order cancellation + cubic remainder, explicit Breslow & Lin 1995 / Katsevich 2023 attribution, explicit non-Gaussian kurtosis bias restoration $-\frac{r-1}{2r}(\kappa-3)t$, and explicit location-cancellation warning under method-specific residual CVaR calibration).

---

## 3. Strategic Fork — Pause for PI Approval Before Round 6

Because Phase 0.5 produced both (a) a decisive falsification of the blockwise lattice and (b) a fundamental economic challenge to paid-archive transfer (`0.1017` direct target-only vs `0.8321`), we pause here per `research-relay-workflow` §2E to get explicit PI sign-off on the next workstream:

- **Option 1 (Recommended — Dual-Track: Complete Two-Regime Proofs + Build `MMLIB100` Dev-Only Direct-Race Gate)**:
  - Track A (Theory): Complete publication-grade, independently audited proofs of **Theorems 1, 1B, 1C** (Two-Regime Allocation), **Theorem 2**, **Proposition 1 + non-Gaussian kurtosis theorem**, and the **non-Gaussian moment-score lemma** ($r^\star_{\mathrm{moment}} \sim \sqrt{4B/[3(\kappa-1)]}$), plus exact break-even archive-reuse / unseen-menu economic theory.
  - Track B (Empirical Gate on `MMLIB100`, **24 Dev Classes ONLY**; 84 confirmation classes strictly untouched): Pin official MMLIB100 hashes, implement the deterministic feasible-assignment generator (`2,048` feasible modes, `64`-action nominal menu) + nonpreemptive event-driven stochastic project-crashing simulator + **equal-cost & wall-time direct CVaR race** (`64×32 + 8×256`), and test whether `GlobalWarmCold_Skew` + invariant allocation beats the direct CVaR race (at full cost, amortized reuse horizon $H$, or delayed-menu regime where the decision menu arrives *after* simulation).
  - **Clean exit rule**: If transfer survives the dev direct-race gate with adequate power ($\sigma_{\mathrm{class}} \lesssim 0.023$), unlock the 84 held-out confirmation classes; if direct racing dominates on dev as well, cleanly close the paid-archive superiority claim and finalize Paper 4 as an **OR Information-Design & Simulation-Allocation Theory Paper** with honest operational boundary conditions.

- **Option 2 (Pure OR Theory & Simulation-Design Paper — Skip `MMLIB100` Operational Study)**:
  - Do not build the heavy MMLIB100 MILP/scheduling codebase.
  - Dedicate 100% of effort to bulletproof *Operations Research* proofs of the **Two-Regime Allocation Theory (Theorems 1 / 1B / 1C + Non-Gaussian Moment-Score Bridge + Theorem 2 + Proposition 1 with Kurtosis & Location-Cancellation Analysis)** paired with crisp, fast-running cluster experiments mapping the **exact economic phase diagram** of *when a simulation archive is vs. is not worth acquiring* (varying reuse horizon $H$, online-vs-offline menu access / unseen future menus, archive replication depth $r_s$, signal regime $b$, kurtosis $\kappa$, and regime-shift probability $\rho$).
