# GP-FTA Round 9 Pre-Submission Polish Receipt (`GPT_revise_v8`, 2026-11-21)

This note records the point-by-point resolution of all six targeted pre-submission refinements in `GPT_revise_v8.md` (with zero changes to the sealed `SC-OLH-KG/v2_or` scientific codebase `fe8df9098424...` and zero rerunning of completed simulation cohorts).

## 1. Unbiasedness Attached Strictly to Paired MSE Differences (`Gate SE vs. \widehat{C}_U` vs. `Unbiased Paired \Delta\mathrm{MSE}`) & `Audit Pos.-Part Slot-0 Impr.`
- **Section 6.2, Section 7.3, Table 8B, and Table EC.4**: Explicitly write out both identities:
  - Single-model squared error against the hypergeometric U-statistic $\widehat{C}_U(V)$: $\mathbb{E}[(a-\widehat{C}_U)^2] = (a-C_{112,1}(p))^2 + \operatorname{Var}(\widehat{C}_U)$, labeled **`Gate SE vs. \widehat{C}_U`** (containing common audit-reference variance $\operatorname{Var}(\widehat{C}_U)$).
  - Paired risk difference: $\mathbb{E}[(a-\widehat{C}_U)^2 - (b-\widehat{C}_U)^2] = (a-C_{112,1}(p))^2 - (b-C_{112,1}(p))^2$, labeled **`Unbiased Paired \Delta\mathrm{MSE}`** (where $\operatorname{Var}(\widehat{C}_U)$ cancels identically, mechanized in `unbiased_target_preserves_mse_diff`).
- **Selection metric**: Renamed `Unb. S0 Gain` everywhere to **`Audit Pos.-Part Slot-0 Impr.`** ($\max\{\hat{J}_{\mathrm{SQ}}-\hat{J}_{\mathrm{sel}},0\}\widehat{C}_U$), noting explicitly that it is an auxiliary non-negative selection metric rather than an unbiased saving estimator due to positive-part truncation and shared-audit dependence.

## 2. Separated Mechanism Attributions & Structural Inductive Hypotheses
- **Abstract, Section 1.1 (zero inline math), Section 6.2, Section 7.3, Section 8, and Cover Letter**: Separated the two distinct unseen-task findings cleanly:
  1. *Source-learned mode-specific variances* improve post-probe constraint shape prediction under strict zero-mean ($\mu_{0,\mathrm{act}}\equiv 0$), trace-matched controls (`Table 8A`, Holm $p < 0.001$).
  2. *The full online prior model (`Online-FullSURE`)* reduces paired gate-power squared-error risk relative to target-only Gaussian processes (`ColdPsi-GP`) under both unbiased paired $\Delta\mathrm{MSE}$ ($+5.58\times 10^{-3}$, 5-comparator Holm $p = 0.042$) and 400-draw plug-in RMSE (Holm $p = 0.039$, `Table 8B`).
- **Section 3.2**: Re-labeled the four offline source assumptions as *four structural inductive hypotheses*, clarifying that weighted empirical orthogonality is a coordinate-construction property on source support while cross-task coefficient independence and smooth discrepancy are modeling hypotheses safeguarded online by `SURE` shrinkage.

## 3. Experimental Design & Approximation Disclosures
- **`Table 8A` vs. `Table 8B` / `Table EC.4` (`Section 6.2`, `Section 7.3`, `Table 8` caption, `Table EC.2`)**: Clarified that both studies evaluate the same 72 unseen task instances (`1,000,000` seed offset) under separately specified protocols: `Table 8A` uses a 128-policy target-only reference pool at 4 replications/probe, whereas `Table 8B` and `Table EC.4` use a 160-policy source-basis pool at 2 replications/probe (explaining why pure-kernel `Iso - Full` constraint NRMSE at $M_{\mathrm{src}}=6$ is $+0.095$ in `Table 8A` vs. $+0.141$ in `Table EC.4B`).
- **Calibration Holm family (`Section 6.2`, `Table 8B`)**: Listed the 5-comparator primary calibration Holm family explicitly (`ColdPsi-GP`, `Online-SameBasisWeak`, `EB-LinearDict-on-Psi`, `PooledSourceResGP-on-Psi`, and `RGPE-BootstrapRank-on-Psi`, marked with `${}^\star$`).
- **`RGPE-BootstrapRank-on-Psi` (`Section 6.2`, `Section 7.3`, `EC.3`, `Table EC.2`)**: Removed `genuine`/`faithful` wording and documented the independent-marginal 64-bootstrap ranking-weighted GP ensemble adaptation (including exact tie credit `0.5`, source weight pruning `< 0.02`, and fallback rules).
- **`TermOnly-UnthreshMaxU` & Serial Streaming Timing (`Section 4.2`, `Section 6.2`, `Section 7.2`, `Table 6`, `Table EC.2`)**: Changed the Section 4.2 subheading from `parameter-free alternative` to `unthresholded triple nomination`, specified the top-14 evaluated candidate scope (`2,775–4,368` ordered triples), and documented the coupled serial draw-by-draw `FixedLoop-k1` (executed first) vs. `Streaming-Curtailed-k1` timing setup.

## 4. Non-Significant CI Interpretations & Causal Wording
- **`TermOnly-AllowUnvisited` (`Section 7.2`, `Section 8`)**: Stated that no statistically significant pooled difference is detected (`-0.0346` SD, 95% CI `[-0.0811, +0.0119]`, $p=0.142$), noted that the CI remains compatible with modest benefit from relaxing eligibility, and concluded that evaluated-only eligibility rests on operational change-control governance rather than a demonstrated statistical loss advantage.
- **`TermOnly-UnthreshMaxU` & `RestrictedMaxU` (`Section 7.2`, `Section 8`)**: Replaced "meaningful difference" with "statistically significant pooled loss difference".
- **`LatentNEI` in traffic (`Section 7.1`)**: Replaced causal `because` with `consistent with` finite-sample gate power penalizing boundary policies weighted by 5% marginal feasibility draws.

## 5. Main-Body Table Readability (`7.97 pt` Native Font Size, Zero Overfulls, Strict 30 Body Pages)
- Split `Table 8` into focused `Panel A` (pure-kernel shape) + focused 6-column, 9-row `Panel B` (core full-model calibration with 95% CIs and decisive $\psi$ contrasts), moving the complete 16-variant calibration breakdown, 4 component ablations, `Fixed50`, `ForecastNoise-15%`, `Audit Pos.-Part Slot-0 Impr.`, and exact-$\omega_M$ archive-scaling table to `Table EC.4` (`\label{tab:ec_calib_ext}`).
- Both `Table 6` and `Table 8` now fit natively within `\textwidth` (`468 pt`) without `\resizebox`, rendering at **`7.97 pt`** (`\scriptsize`, $\ge 7.8\text{pt}$, up from `6.11 pt` and `5.34 pt`) with **0 Overfull `\hbox`es**, **195-word Abstract ($\le 200$)**, and **strictly 30 body pages** (`1..30`, `34` pages with References; `17`-page Electronic Companion).

## 6. Electronic Companion `EC.1.3` Proofreading
- Fixed `Parts 2–3` -> `Part 2` in the Proof of Theorem 1.
- Removed the undefined $0/0$-prone $\xi_k^2/\xi_k^2$ step in the Proof of Theorem 2 (`Part 1`), verified strict `$> 0$` on the positive-part projection, fixed `\eqref{sure_closed_form}` -> `\eqref{eq:sure_uniform_path}`, and invoked the theorem hypothesis $\widehat{R}_{\mathcal{I}}(\hat{\lambda}) \le \widehat{R}_{\mathcal{I}}(1)$ directly in `Part 2`.
