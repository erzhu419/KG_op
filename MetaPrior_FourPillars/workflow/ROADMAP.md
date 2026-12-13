# Paper 4: *When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty* — Research ROADMAP

> **Target Venue**: ***Operations Research*** (approved by PI on 2026-12-13; finalized around Two-Regime Allocation + Constructive Two-Sided Acquisition Economics after Round-7 adjudication).  
> **Workspace**: `/home/erzhu419/.local/state/kg-op/paper4-four-meta-priors/MetaPrior_FourPillars`  
> **Git Isolation**: Dedicated branch `paper4/four-meta-priors` (**0% overlap / ZERO imports** from Papers 1–3).  
> **Frozen Producer Digests**:
> - Phase-0.5 (`src/metaprior_var/*`): `320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972` (frozen at `0665d06e`, byte-identical)
> - Phase-1 MMLIB100 (`src/metaprior_mmlib/*`): `92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce` (frozen at `4ce12e63`, confirmation permanently sealed)
> - Study 3 (`src/metaprior_study3/*`): `cb8a5f347d029f9fcccbd32c605216d5c54c4be08d83cb01835a4ae8cedeadbb` (frozen at `fceb0cc1`, zero imports from prior packages; BOTH prior producer digests remain byte-identical)
> - **Code-Stage Release ID**: `paper4-code-release-v1-20261214` (see `docs/code_stage_release_manifest.md`)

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
   - **Study 3 (Round 8, FINAL BOUNDED CODE-STAGE STUDY — OFFICIAL SINGLE RUN EXECUTED & REPLAY-VERIFIED PASS)**: Pre-registered two-sided acquisition interior & delayed-menu experiment (`16,384` paired outer draws across 29 stochastic risks, `32/32` shards, `0` failed draws, `163,053,568` calls on `node001, node002, node003, node005`, simultaneous Hoeffding `0.01467438`, materiality `0.02` in 80-digit `Decimal`). **Primary interior discovery (`M=48, L=128, H=64, C=224, rho=0.9`)**: holding `(M, L, H, C, rho)` identical, switching ONLY observation geometry flips fixed transfer (`0.108946`) from strong **`material_gain`** against best menu-only control (`adaptive_likelihood = 0.406006`, outward CI `[0.391331, 0.420681]`, upward-rounded $\rho^\star = 0.2043$) to strong **`material_loss`** against best unrestricted hypercube control (`cube_greedy_sign_balance = 0.038574`, outward CI `[0.023899, 0.053249]`, upward-rounded $\rho^\star = 1.0649$). Full 240-row advance grid (`48` gains, `77` losses, `115` unresolved), delayed-access payback (`[3, 3]` named / `[3, 4]` analytical at `M=48, L=128, rho=0.9`), decoder verification (`0/256` errors at `M=48` and `M=12`, code verification only), and exact rational Lemma 4 (`Gaussian: 8, 8, 16`; `Laplace: 4, 8, 8`) all verified byte-for-byte.

---

## 2. Completed Rounds & Active Final Code-Stage Round

- **Rounds 1–5**: Idea seed → Phase-0 build → Phase-0 32-block run → Phase-0.5 repair (`0665d06e`) → Phase-0.5 confirmation (`blocks 32–63`, `P0-09 FAIL`, lattices retired).
- **Round 6 (`batch_006_mmlib100_dev_and_theory_proofs`) — DONE (`PASS P0=0`)**: Track A OR proofs + Track B MMLIB100 dev-only suite (`manifest v2` resolving 26 raw DAG collisions before outcomes).
- **Round 7 (`batch_007_mmlib100_dev_gate_execution`) — DONE (`CONDITIONAL_GO_FINAL_STUDY3_CLOSE_MMLIB100`)**: Clean `150/150` `full_45cell` MMLIB100 dev gate (`ELIGIBLE=True`, `PASSED=False`, 78 confirmation classes permanently sealed); Astra R7 ruling verified 100%.
- **Final Round 8 (`batch_008_study3_and_code_stage_closure`) — EXECUTED & REPLAY-VERIFIED (`02e`, `02f`, `02h` PASS `P0=0`)**:
  1. Applied ALL Round-7 proof amendments (`docs/theory_proofs_v1.md`, `973` lines, `fceb0cc1`: Theorems 1/1B/1C repairs, exact rational Lemma 4, Prop 1 UI & $\kappa=3$ counterexample & two-world minimax `0.09702283`, Theorem 2/Prop 2 tightenings, **new Theorem 3**, expanded 15-row/15-URL prior-art matrix, **Appendix A** conditional-design corollary) & verified `489/489` tests PASS.
  2. Pre-registered & froze `src/metaprior_study3/` (`docs/study3_preregistration.md`, `study3_freeze_manifest.json`, `02e_codex_pass_study3.md` `PASS P0=0`), executed the single official cluster run on `node001, node002, node003, node005` (`t231885–t231890`), and completed independent post-run read-only replay + release-manifest verification (`02f`, `02h` `PASS P0=0`, `docs/code_stage_release_manifest.md`).
  3. Submitted final closure release `paper4-code-release-v1-20261214` to `ChatGPT Web 6.3 Astra Pro (max)` for formal **`code_stage_complete = true`** sign-off prior to transitioning to `paper-writing-relay`!
