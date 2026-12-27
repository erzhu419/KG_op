You are serving as an adversarial, constructive *Operations Research* (Simulation Area) Area Editor and Principal Solution Architect. Please respond strictly in **English**.

### Context & Provenance
- **Repository**: `https://github.com/erzhu419/KG_op`
- **Frozen Paper 4 v1 Fallback (100% untouched)**: branch `paper4/four-meta-priors`, annotated tag `paper4-v1-or-ready-20261214` (`62310b4ba4e88292cceeeedd88841d703304b42c`), already signed off as `Ready to submit` to *Operations Research* (`Paper4_R3_Review.md`, attached). Its sealed `MMLIB100` confirmation split (390 templates) remains permanently untouched.
- **Active Paper 4 v2 Upgrade Branch**: `paper4/v2-sivar-race` (commit `1c5f30a795467ad1d3021a5b4f9095af210c16bc`, pushed to GitHub).
- **Attached Self-Contained Dossier (3 files)**:
  1. `PAPER4_V2_SIVAR_RACE_UPGRADE_PLAN.md` — Complete Paper 4 v2 architecture (`SIVAR-Race` + Recursive Meta-Prior Synthesis R1 vs. R2 + Track 1 NYC EMS Spatial-Temporal Surge CVaR + Track 2 Kenneth French 49-Industry / EIA Energy Multi-Period Path-Dependent Dynamic Hedging CVaR + full 3-tier baseline matrix + Phase-0 falsification gates + 7 adjudication questions).
  2. `ORIGIN_GENESIS.md` — First-principles July 2026 conception and forensic post-mortem.
  3. `Paper4_R3_Review.md` — Frozen v1 Round-3 *Operations Research* sign-off baseline.

### Your Mission (Pre-Build Stress-Test — Before Any Track 1 / Track 2 Code Is Written)
The PI wants to evaluate whether Paper 4 can be upgraded into a flagship *Operations Research* paper whose **main conclusion is a clear, statistically significant, economically sound POSITIVE-RESULT METHOD on real high-dimensional operational benchmarks** (running BOTH Track 1 EMS and Track 2 Multi-Period Dynamic Hedging in parallel under strict Phase-0 gates), AND explicitly asked whether **Recursive Meta-Prior Synthesis** (inspired by our dialectical Hegel Machine repo `https://github.com/erzhu419/Assumption-Agent`, `de4a7f672`) should be integrated directly into Paper 4 v2 rather than deferred.

Please rigorously stress-test every piece of `PAPER4_V2_SIVAR_RACE_UPGRADE_PLAN.md` and answer all **7 Adjudication Questions** in Section 7:
1. **Editorial & Paper Architecture**: Keep v1's Theorems 1–5 + Study 1 + Study 3 + preserved `MMLIB100` (Study 2B) and elevate `SIVAR-Race` + new operational positive-result study(ies) into the main conclusion within OR's 30-page limit? Give a concrete structural recommendation.
2. **New Theoretical Guarantee**: What is the sharpest publishable finite-budget theorem linking Theorem 1C offline support error $P_e$, Stage-1 on-menu sign/scale calibration error, and Stage-2 CRN-CVaR elimination error?
3. **Track 1 (NYC EMS Dispatch CVaR) Audit**: Expose hidden failure modes (strawman menus, nominal-proxy dominance, weak cross-zone variance interaction, or clever feature-seeded direct racing) and specify exact simulator physics, zone count $Z$, menu size $K$, and compact feature basis $\Psi(x)$.
4. **Track 2 (Kenneth French 49-Industry + EIA Multi-Period Dynamic Hedging CVaR) Audit**: Verify that multi-period rebalancing bands + margin-call liquidation penalties genuinely block convex LP/QP shortcuts, and audit chronological splits (1990–2010 / 2011–2017 / 2018–2025) and block-bootstrap anti-leakage hygiene.
5. **Toughest Fair Competitor Audit**: Identify the single hardest legitimate online direct baseline (e.g., nominal-seeded Direct Adaptive Race, or Cross-Fitted ES/Quantile Regression on $\Psi(x)$ + CRN Race) that could beat `SIVAR-Race` and mandate how to include it fairly in Phase-0.
6. **Exact Phase-0 Pre-Registration Contract**: Specify concrete recommended values for $(K, M, B_s, r_s\text{-grid}, B_t, \alpha_1, m, m_{\mathrm{safe}}, H\text{-grid})$ and exact pass/fail decision rules for Gates G1–G3.
7. **Recursive Meta-Prior Synthesis Adjudication (R1 vs. R2 vs. Defer)**: Should Paper 4 v2 include **Variant R1** (pure deterministic typed OR grammar, $T_{\max} \le 3$, Archive-Build vs. Archive-Gate split with economic abstention) right now, include **Variant R2** (Hegel-Machine LLM proposer), or defer LLM recursion to Paper 5? Specify exact selective-inference / sample-splitting guards against offline overfitting and the exact ablation vs. `Static-Basis SIVAR-Race`.

Please provide a clear **GO / REVISE_PLAN / STOP** recommendation with prioritized P0 design fixes to lock before we start coding Track 1 and Track 2.
