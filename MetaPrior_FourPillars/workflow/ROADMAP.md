# Paper 4: *When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty* — Research ROADMAP

> **Target Venue**: ***Operations Research*** (approved by PI on 2026-12-13; finalized around Two-Regime Allocation + Constructive Two-Sided Acquisition Economics after Round-7 adjudication).  
> **Workspace**: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars`  
> **Git Isolation**: Dedicated branch `paper4/four-meta-priors` (**0% overlap / ZERO imports** from Papers 1–3).  
> **Frozen Producer Digests**:
> - Phase-0.5 (`src/metaprior_var/*`): `320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972` (frozen at `0665d06e`, byte-identical)
> - Phase-1 MMLIB100 (`src/metaprior_mmlib/*`): `92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce` (frozen at `4ce12e63`, confirmation permanently sealed)
> - Study 3 (`src/metaprior_study3/*`): clean sibling package so BOTH prior producer digests remain byte-identical!

---

## 1. Final Paper Spine (Targeted for *Operations Research*)

**Working Title**: ***When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty*** (with subtitle delimiting the sign/scale-uncertain heteroscedastic model).

**Central Contributions (Verified & Independently Audited)**:
1. **Theorems 1 & 1B (Weak-Signal Known vs. Scale-Invariant Allocation)**: $r^\star_{\mathrm{known}} \sim \sqrt{2B}$ vs $r^\star_{\mathrm{inv}} \sim \sqrt{2B/3}$ under iid uniform Walsh designs (with balanced orthogonal fixed-column counterexample in main text).
2. **Theorem 1C + Conditional-Design Corollary (Non-Commuting Fixed-Signal Regime)**: Averaged over random designs, $-\frac{\log P_e}{MB} \to g_b(r) = \frac{1}{r}\log\frac{2}{1+\cosh(b)^{-(r-1)/2}}$ with sharp $(D-1)/D$ overlap factor and bounded depth (`16.17` at $b=0.25$, `10.26` at $b=0.40$), proving non-commutativity of $b \downarrow 0$ and $B \to \infty$ on pair affinity — contrasted with the a.s. conditional-design exponent $\frac{r-1}{4r}\log\cosh b$ (which increases with fixed depth $r$, isolating the role of rare poor designs).
3. **Theorem 3 + Proposition 2 (Constructive Two-Sided Acquisition Crossover — Economic Centerpiece)**: Combining Theorem 1C, Theorem 2, direct-search coupling, and Hoeffding–Fano bounds proves BOTH a strict economic crossover ($H=1$: direct $\le 0.003961$ beats any archive rule $\ge 0.021078$; $H=256$: fixed archive rule $\le 0.066249$ beats EVERY menu-only direct rule $\ge 0.183594$ AND EVERY unrestricted cube-probing direct rule $\ge 0.098813$, with crossing brackets $2 \le H^\star_{\mathrm{menu}} \le 156$ and $27 \le H^\star_{\mathrm{cube}} \le 220$) AND a matched $L=2$ zero-value falsifier (same $K, B_t, M, B_s, b$, exact zero archive value at every horizon $H$ and inheritance $\rho$).
4. **Lemma 4 + Exact Rational Kurtosis Check**: Centered U-statistic non-Gaussian bridge $r^\star_{\mathrm{moment}} \sim \sqrt{4B/[3(\kappa-1)]}$ verified by exact rational moment convolution (`Gaussian: 8, 8, 16`; `Laplace: 4, 8, 8`).
5. **Proposition 1 + Non-Gaussian Kurtosis & Decision Boundaries**: Persistent limiting joint-mode bias (with finite-sample uniform-integrability expected-bias proof), double-order skew cancellation to $+\frac{a+1}{6}t^3$, kurtosis bias restoration $-\frac{r-1}{2r}(\kappa-3)t$, pathwise location cancellation under residual CVaR calibration, and two-world oracle-moment minimax regret $\ge 0.0970$.
6. **Three Cohesive Empirical Studies**:
   - **Study 1 (Phase 0.5, `blocks 32–63`, CLOSED)**: Confirms scale-invariant MAP (`499/640` vs `498/640`, `637/640` agreement) & over-deep archive harm (`-0.1913`), permanently retires 16/9-mask lattices (`P0-09 FAIL`) and spectral transfer, and exposes the advance-menu direct-selection cliff (`0.1017` vs `0.8321`).
   - **Study 2 (`MMLIB100` Dev-Only Gate, `150/150` templates / `30` classes / `8` DAG components, PERMANENTLY CLOSED — 78 Confirmation Classes Sealed)**: Operational negative boundary case (`0/17` passed, `confirmation_release_ready = False`): `DirectAdaptiveRace` (`+0.07764`), `TimedRace` (`+0.07514`, `750,909` C99 calls in `14.879s`, `0` vs `235` fallbacks), `DirectSAA` (`+0.07255`), `DirectESRegression` (`+0.05505`), `NominalSchedule` (`+0.03680`), and sunk $H=\infty$ (`+0.06972..+0.07941` ordinary) all beat `GlobalWarmCold_Skew`.
   - **Study 3 (Round 8, FINAL BOUNDED CODE-STAGE STUDY)**: Pre-registered two-sided acquisition interior & delayed-menu experiment ($K=128, b=0.4, B_t=32, B_s=256, r_s=8, M=48$ [+ $M=12$], $L \in \{2,8,32,128\}$, $\rho \in \{0,.5,.75,.9,1\}$, $H \in \{1,4,16,64,256,\infty\}$, primary $L=128, H=64, \rho=0.9$, `16,384` outer draws across 29 stochastic risks, simultaneous Hoeffding `< 0.014675`, materiality `0.02`) + exact rational Lemma 4 table.

---

## 2. Completed Rounds & Active Final Code-Stage Round

- **Rounds 1–5**: Idea seed → Phase-0 build → Phase-0 32-block run → Phase-0.5 repair (`0665d06e`) → Phase-0.5 confirmation (`blocks 32–63`, `P0-09 FAIL`, lattices retired).
- **Round 6 (`batch_006_mmlib100_dev_and_theory_proofs`) — DONE (`PASS P0=0`)**: Track A OR proofs + Track B MMLIB100 dev-only suite (`manifest v2` resolving 26 raw DAG collisions before outcomes).
- **Round 7 (`batch_007_mmlib100_dev_gate_execution`) — DONE (`CONDITIONAL_GO_FINAL_STUDY3_CLOSE_MMLIB100`)**: Clean `150/150` `full_45cell` MMLIB100 dev gate (`ELIGIBLE=True`, `PASSED=False`, 78 confirmation classes permanently sealed); Astra R7 ruling verified 100%.
- **Active Final Round 8 (`batch_008_study3_and_code_stage_closure`)**:
  1. Apply ALL Round-7 proof amendments (`Theorem 3`, conditional-design corollary, Prop 1 UI fix, Theorem 2/Prop 2 tightenings, expanded prior-art matrix) & errata.
  2. Pre-register & implement `src/metaprior_study3/` (`docs/study3_preregistration.md`, exact rational Lemma 4 checker, 29-risk Study 3 runner & summarizer, hand-enumerable unit tests).
  3. Independent `Codex read-only` pre-run audit (`PASS P0=0`) → single clean execution on `node001–node006` → independent `Codex read-only` post-run replay audit + `docs/code_stage_release_manifest.md` → **`code_stage_complete = true`**!
