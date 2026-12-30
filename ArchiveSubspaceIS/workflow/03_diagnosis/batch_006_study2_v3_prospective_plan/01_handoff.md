# Round 6 Prospective Study 2 Blueprint (`v3`: Archive-LOAO Geometry-Adaptive & Objective-Decoupled Subspace IS)

- **Repository**: `https://github.com/erzhu419/KG_op`, branch `paper8/archive-subspace-is`
- **Frozen Study 1 Release (`confirm_v1.1b`, PERMANENTLY CLOSED, 0 BYTES DIFF)**: commit `14ac04dc8908cfb9348d144880ae72bc534d6a69` (`v2.2` `source_code_sha = 1b7fd67c...`, `confirm_code_sha = ba6e4ccf...`, completed live receipt `5487ed5c...`, `confirmation_summary.json` `44c864fe...`, `MetaPrior_FourPillars/` tree `4c433236...`).
- **Scope & Strict Integrity Contract**: Study 1 (`IEEE-300` + `KF49 2018–2025`, dual scorecards `confirm_v1.1b` `C1/C5 PASS, C2–C4 FAIL` and `confirm_v1.0` `C1 PASS, C2–C5 FAIL`) is **permanently frozen and never re-run, re-tuned, or replaced**. Every line of Study 2 (`v3`) will live strictly in **new additive files** (`src/archive_subspace_is/study2_v3.py`, `src/archive_subspace_is/benchmarks/study2_domains.py`, `scripts/run_study2_prospective.py`, `tests/test_study2_v3.py`, `workflow/02_plan/protocol_manifest_study2_v3.json`), will be vetted here BEFORE implementation or downloading unseen data, and will be evaluated strictly prospectively on **brand-new, never-touched external domains** (ZERO reuse of `IEEE-300`, `KF49 2018–2025`, or forbidden `KF49 2011–2017`).

---

## 1. Completed Read-Only Study 1 Archive Geometry Table (Verified on Cluster Banks)

Following Round 5 sign-off, we executed your exact standalone read-only script `ArchiveSubspaceIS_R5_geometry.py` (`python -B -`) against the untouched cluster `confirm_v11b_live` banks. All pinned SHA-256 digests (`prepared.json = c045b801...`, `code_sha = ba6e4ccf...`, both `ieee300.npz` and `kf49_2018_2025.npz`) verified cleanly (`batch_005/07_exploratory_archive_geometry_table.md`):

| Domain | $d$ | $k$ | $m$ | Effective count | Effective / $d$ | $m/d$ | $C_m$ | $C_{\max}$ | Score share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ieee300` | 191 | 3 | 3 | **6.11** | **0.0320** | 0.0157 | **0.5081** | 0.6749 | **0.8299** |
| `ieee300` | 191 | 3 | 8 | **6.11** | **0.0320** | 0.0419 | **0.8287** | 0.8478 | **0.9412** |
| `kf49_2018_2025` | 49 | 3 | 3 | **22.12** | **0.4513** | 0.0612 | **0.1709** | 0.2293 | **0.4946** |
| `kf49_2018_2025` | 49 | 3 | 7 | **22.12** | **0.4513** | 0.1429 | **0.4616** | 0.4745 | **0.7312** |

*(Interpreted strictly as latent standardized Gaussian coordinates, NOT causal physical bus claims.)*

This stark contrast — combined with Study 1's three honest structural boundaries (probability degradation under non-rare `IEEE-300`, representation reversal between `3.20%` concentrated vs `45.13%` delocalized archives, and tie-saturated `IEEE-300` R&S + binary benchmark-membership predictor confounding) — directly motivates **one final, prospectively pre-registered Study 2 (`v3`: `B1 + B2 + B3`)** to turn the manuscript's *Study 1 diagnostic discoveries* into an actionable, prospectively validated *Operations Research* methodology!

---

## 2. Unified Mathematical Design (`v3`: `B1 + B2`) Derived Directly from the Round 5 Exposition Lemma

Everything in `v3` flows from **one exact change-of-measure identity** paired with the Round 5 Exposition Lemma: for any defensive proposal $q(y) = \alpha \phi(y) + (1-\alpha)\tilde q(y)$ (fixed independently of evaluation task $t$), $W_q(y) = \phi(y)/q(y) \in (0, 1/\alpha]$ is strictly positive and bounded, so for any square-integrable integrand $g$:
$$
\mathbb{E}_{Q}\!\left[(W_q(Y)\, g(Z))^2\right]
= \int \left(\frac{p(z)}{q(z)}\right)^2 g(z)^2 q(z)\,dz
= \mathbb{E}_{P}\!\left[W_q(Y)\, g(Z)^2\right].
$$
Because the offline archive already stores $M = 12$ tasks with $N = 4{,}096$ nominal draws $(Z_{t,i}, L_{t,i})$ each, **every candidate representation and defensive mixing weight $\alpha$ can be scored out-of-sample across archive tasks via Leave-One-Archive-Task-Out (LOAO) with ZERO target simulations and ZERO ad-hoc geometry thresholds!**

### 2.1 Archive LOAO Evaluation Operator (Zero Target Calls, Zero Leakage)
Given the $M = 12$ offline archive tasks `(Z_t, L_t, ids_t)`:
1. For each fold $t \in \{1, \dots, M\}$, fit on the remaining $M - 1$ archive tasks (`archive[-t]`) using the **unchanged frozen `v2.2` subroutines**:
   - **Candidate `R` (Rotated Wishart)**: `M1_sample_weighted_delta` + `select_rank_wishart` $\to U_{\mathrm{rot}}^{(-t)}$ (rank $k$), `fit_archive_modes(..., max_modes=6)`.
   - **Candidate `A` (Archive-Selected Coordinate Axes)**: `_tune_axis_rank(..., k_max=8)` + `fit_axis_aligned_subspace` $\to U_{\mathrm{axis}}^{(-t)}$ (rank $m$), `fit_archive_modes(..., max_modes=6)`.
2. For held-out archive task $t$, split its $N/2 = 2{,}048$ independent antithetic-pair groups into two disjoint halves $(H_1, H_2)$. To prevent within-fold quantile optimism, estimate $\hat\eta_{t,0.99}^{(1)}$ on $H_1$ and evaluate on $H_2$ (then swap $H_1 \leftrightarrow H_2$ and average).
3. For candidate $C \in \{R, A\}$ and defensive weight $\alpha \in \{0.10, 0.25, 0.50, 0.75, 1.00\}$, form the sign-symmetric defensive mixture $q_{C,\alpha}^{\mathrm{sym}}(y)$ with frozen `G_C_sqrt` pair masses ($b_j^{\mathrm{sqrt}} \propto \sqrt{b_j}$, split $50/50$ across $\pm \mu_j$, `comp_scale = 1.15`), compute bounded weights $W_i = W_{q_{C,\alpha}^{\mathrm{sym}}}(U_C^\top Z_{t,i}) \le 1/\alpha$, and estimate the finite-budget MSE ratios vs budget-$B$ crude MC:
   - **CVaR hinge ratio** ($g = (L - \hat\eta)_+$):
     $$
     \widehat{R}_{\mathrm{cvar},t}(C, \alpha; B) = \frac{B}{B - n_0}\frac{\widehat{\mathbb{E}}_P[W g^2] - \hat\mu_g^2}{\widehat{\mathrm{Var}}_P(g)}.
     $$
   - **Raw probability ratio** ($g = \mathbf{1}\{L > 0\}$, matching the Round 5 Break-Even Formula identically):
     $$
     \widehat{R}_{p,\mathrm{raw},t}(C, \alpha; B) = \frac{B}{B - n_0}\frac{\hat m_t(C, \alpha) - \hat p_t}{1 - \hat p_t},
     \qquad \hat m_t = \frac{\widehat{\mathbb{E}}_P[W \mathbf{1}_E]}{\hat p_t}.
     $$
   - **Cross-fitted CV probability ratio** (exact population variance of $W\mathbf{1}_E - \beta_t (W - 1)$ with $\beta_t = \mathrm{clip}(\widehat{\mathrm{Cov}}_Q(W\mathbf{1}_E, W)/\widehat{\mathrm{Var}}_Q(W),\, 0,\, \min(1, \hat p_t))$ evaluated via $\mathbb{E}_Q[W^2 \mathbf{1}_E] = \mathbb{E}_P[W \mathbf{1}_E]$ and $\mathbb{E}_Q[W^2] = \mathbb{E}_P[W]$ on the opposite half-split):
     $$
     \widehat{R}_{p,\mathrm{cv},t}(C, \alpha; B) = \frac{B}{B - n_0}\frac{\widehat{\mathbb{E}}_P[W(\mathbf{1}_E - \beta_t)^2] - (\hat p_t - \beta_t)^2}{\hat p_t(1 - \hat p_t)}.
     $$
   Skip degenerate folds with $\widehat{\mathrm{Var}}_P(g) = 0$; aggregate across valid folds by equal-task mean $\overline{R}_g(C, \alpha; B)$ (reciprocal of equal-task harmonic VRF).

### 2.2 Component `B2`: Archive-LOAO Geometry-Adaptive Basis Selection (`v3_auto`)
- Using ONLY the offline archive LOAO CVaR ratios at baseline $\alpha_0 = 0.10$ and reference budget $B = 256$:
  - Select `A` (`axis_aligned_tuned_rank`) iff $\overline{R}_{\mathrm{cvar}}(A, 0.10; 256) \le 0.90 \cdot \overline{R}_{\mathrm{cvar}}(R, 0.10; 256)$ **AND** `A` beats `R` on strictly more than half of valid archive folds (10% parsimony hysteresis defaulting statistical ties to `R`; if `< 3` valid folds, default to `R`).
  - Refit the chosen representation (`R` or `A`) on all $M = 12$ archive tasks, then run the unchanged frozen `focused_G_C_sqrt` (`radius_mult = 1.45`, `h_min = (3, 4, 4)`).
- **Zero cherry-picked leverage threshold** (we report $\mathrm{eff}(U)/d$ and $C_m$ purely as descriptive diagnostics alongside LOAO).
- **Exact-null invariance**: Because basis selection is strictly offline from the archive, the frozen basis $U^\star$ is independent of target draws, so Theorem 1 and Theorem 5 exact-null guarantees hold verbatim for whichever basis is selected!

### 2.3 Component `B1`: Objective-Decoupled Probability Gate, Adaptive Unbiased CV Bound & Safe Defensive Mixing $\alpha^\star$
1. **B1.1 — Adaptive Unbiased Cross-Fitted CV Slope Bound**:
   - In frozen `v2.2`, clipping $\hat\beta \in [0, 0.01]$ forced $\operatorname{MSE}(\hat p_{\mathrm{cv}}) \ge 0.9801 \operatorname{MSE}(\hat p_{\mathrm{raw}})$ on non-rare regimes.
   - In `v3`, each half-fold computes $\hat\beta_{\mathrm{fold}} = \mathrm{clip}(\hat\beta_{\mathrm{OLS}},\, 0,\, \min(1, \hat p_{\mathrm{other}}))$, where $\hat p_{\mathrm{other}} = \max(0, \min(1, \overline{W\mathbf{1}_E}_{\mathrm{other}}))$ is computed strictly on the disjoint half-sample.
   - **Properties**: (i) Strictly unbiased ($\mathbb{E}_Q[\hat p_{\mathrm{cv}} \mid \Pi] = p$); (ii) at rare/exact-null $p = 0.005$, $\hat p_{\mathrm{other}} \approx 0.005$ keeps $\hat\beta$ strictly tighter than `0.01` (preserving Theorem 1 & Theorem 5 exact-null safety); (iii) at common $p = 0.30$, $\hat\beta$ can reach the true optimum $\beta^\star \approx 0.15\text{--}0.30$.
2. **B1.2 — `v3_decoupled` (Task-Specific Objective-Decoupled Gate)**:
   - For **severity (`CVaR_99`)**: run `v3_auto` at $\alpha = 0.10$.
   - For **frequency (`p`)**: check archive LOAO break-even $\overline{R}_{p,\mathrm{cv}}(U^\star, 0.10; B) < 1.0$. If violated, abstain **before spending any pilot calls** and spend all $B$ calls on pure nominal MC (`VRF = 1.00×`, zero collapse!). If satisfied (rare regime), run `v3_auto` at $\alpha = 0.10$ (`2×–4×` gain on `p`).
3. **B1.3 — `v3_joint` (Simultaneous Shared-Budget Safe Defensive Weight $\alpha^\star$)**:
   - When BOTH `(p, CVaR_99)` must be estimated from **one single shared $B$-call run**, choose the smallest $\alpha^\star \in \{0.10, 0.25, 0.50, 0.75, 1.00\}$ satisfying $\overline{R}_{p,\mathrm{cv}}(U^\star, \alpha^\star; B) \le 1.15$ (falling back to `1.00` if none qualify).
   - On rare regimes ($p \approx 0.01\text{--}0.03$), $\alpha^\star = 0.10$ automatically (zero loss of rare-event VRF). On common-loss regimes ($p \approx 0.30$), $\alpha^\star$ automatically rises (e.g. `0.50` or `0.75`), protecting `p` against `0.37×` collapse while retaining strong `CVaR_99` VRF on the exact same $B$ samples — and strictly tightening Theorem 1 & Theorem 5 exact-null certificates since $\alpha^\star \ge 0.10$ is fixed offline!

---

## 3. Component `B3`: Three Brand-New Unseen Prospective Study 2 Testbeds (HPC `node001–node006`)

Zero reuse of `IEEE-300`, `KF49 2018–2025`, or forbidden `KF49 2011–2017`:

1. **Domain 2A — Official `PGLib-OPF v23.07` `pglib_opf_case200_activ.m`** (`https://raw.githubusercontent.com/power-grid-lib/pglib-opf/v23.07/pglib_opf_case200_activ.m`, synthetic 200-bus Illinois ACTIVSg200 grid — **NOT YET DOWNLOADED OR INSPECTED**):
   - Uses identical authentic corrective DC-OPF physics (exact MATPOWER `makeBdc` phase-shift `f_shift` + unit-box scaled `1e-8` HiGHS solver from frozen Study 1, imported read-only).
   - **Deterministic Archive-Only Volatility Calibration** (bisection on archive load `rel_sigma` using ONLY the 12 archive tasks, zero target peeking!) creates TWO distinct operating regimes on the same unseen grid:
     - **`2A-Rare`**: Archive positive-loss rate calibrated into `[0.015, 0.035]` (genuinely rare-event regime), with **6 well-separated reserve-allocation policies** (distinct regional reserve caps vs shedding penalty; separation verified on archive tasks only so top-2 `CVaR_99` gap $> 2 \times \mathrm{tol}$, eliminating tie saturation!), plus N-2 line-outage shift and exact-null controls (`p = 0.005, 0.01, 0.02`).
     - **`2A-Common`**: Archive positive-loss rate calibrated into `[0.25, 0.35]` (prospective unseen test of `B1` objective-split decoupling & safe $\alpha^\star$!).
   - **Genuine Blind Test of `B2`**: We have NOT inspected `case200_activ` — whether `case200_activ` turns out sparse-coordinate or oblique-rotated, `B2` Archive LOAO must identify it blindly from the archive alone!

2. **Domain 2B — `Supply-120-NL` (Unseen Black-Box Coupled Multi-Echelon Network Recourse LP, `d = 120`, NO White-Box OMC)**:
   - Completely distinct larger network (`d = 120`: 2 coasts × 6 regions × 10 correlated supplier/hub/port/market variables; oblique multi-region coastal + regional + commodity-corridor factor covariance) with **piecewise-convex emergency expediting recourse** (base capacity loss + quadratic/piecewise-convex emergency air-freight surcharge when unmet regional flow exceeds reserve threshold).
   - **No analytical white-box `OMC` trigger union exists** (pure black-box OR simulation!). Includes `zerosim_proxy_best_is` and all black-box comparators (`crude_mc`, `v2.2_rot`, `axis_aligned_tuned_rank`, `axis_aligned_matched_rank`, `archive_projected_ce_is`, `as_dis_sym0_nopilot`, `rot_static_dis_nopilot`, `cold_projected_ce_is`, `cold_full_ce_is`, `deo_murthy_ssis_published`).
   - Evaluates scalar (`B = 128, 256, 512`), `48`-task black-box R&S (`6` well-separated stocking/expediting policies at `B = 256`), empirical coast-reversal shift, and exact-null controls.

3. **Study 2C — Continuous Subspace-Rotation Angle Phase-Transition Benchmark ($\theta \in \{0^\circ, 15^\circ, 30^\circ, 45^\circ, 60^\circ, 75^\circ, 90^\circ\}$)**:
   - Built on unseen `Supply-120-NL`: rotates the target factor loading subspace continuously away from the frozen archive basis $U^\star \in \mathbb{R}^{120 \times k}$ by exact principal angle $\theta$ via an orthogonal Givens/CS rotation $Q(\theta) \in O(120)$ (preserving exact $Z \sim \mathcal{N}(0, I_{120})$ and exact marginal target loss distribution at every angle $\theta$!).
   - Evaluates at `B = 128, 256, 512` across 8 unseen tasks per angle (`7 angles × 8 tasks = 56 tasks × 3 budgets = 168 cells`), directly resolving Study 1's predictor confounding objection by testing **within-regime discrimination (`AUC` & calibration on intermediate angles $15^\circ\text{--}75^\circ$)** where a benchmark-membership rule cannot distinguish beneficial vs harmful transfer!

---

## 4. Proposed Pre-Registered Study 2 Gates (`S2-1` to `S2-5`)

- **`S2-1` (Integrity)**: Holm-adjusted bias consistency across all `(domain, regime, budget)` groups, `0` RU violations, weight identity `< 1e-12`, and strict unbiasedness of `[0, \min(1, \hat p_{\mathrm{other}})]` cross-fitted `p_cv` across all $\alpha^\star$.
- **`S2-2` (`B2` Geometry Adaptation)**: On BOTH unseen domains (`2A-Rare`, `2A-Common`, `2B`), `v3_auto` achieves $\ge 0.90 \times \max(\mathrm{VRF}_{\mathrm{v2.2\_rot}}, \mathrm{VRF}_{\mathrm{axis\_tuned}})$ on `CVaR_99` (`B=256`), beats crude MC with `LCL95 > 1.5` on every regime, and ranks `#1` on two-domain equal-weight harmonic `CVaR_99` VRF against fixed `v2.2_rot`, fixed `axis_aligned_tuned_rank`, `archive_ce`, `as_dis_sym0`, `cold_ce`, and `deo_murthy`.
- **`S2-3` (`B1` Objective Decoupling & Safe $\alpha^\star$)**:
  - On `2A-Common` ($p \approx 0.30$): `v3_decoupled` achieves `p` VRF $\ge 0.95$ (vs `v2.2` collapse $< 0.50$), AND `v3_joint` achieves `p_cv` VRF $\ge 0.80$ while retaining `CVaR_99` VRF $\ge 3.0\times$ MC on the **same shared $B=256$ calls**.
  - On `2A-Rare` and `2B` ($p \approx 0.015\text{--}0.035$): `v3_joint` selects $\alpha^\star = 0.10$ and beats MC on BOTH `p_cv` (`LCL95 > 1.2`) and `CVaR_99` (`LCL95 > 2.5`).
- **`S2-4` (Black-Box R&S Decision Dominance)**: On `2A-Rare` and `2B` (`B=256`, non-tie-saturated policies), `v3_auto` reduces mean R&S regret significantly vs crude MC (`CI95 < 0` on both domains) and beats ALL black-box comparators on two-domain normalized regret.
- **`S2-5` (Safety & Continuous-Angle Within-Regime Discrimination)**: `100%` exact-null pass (`cert < 1.25`, `strat <= 1.25`), `100%` shift protection at $\theta = 90^\circ$ (`MSE ratio <= 1.25` while ungated arms blow up), AND frozen transfer gate/predictor achieves **within-regime `AUC >= 0.80` on intermediate angles $\theta \in \{15^\circ, 30^\circ, 45^\circ, 60^\circ, 75^\circ\}$**.

---

## 5. Five Specific Questions for Round 6 Pre-Build Review

Please stress-test this Study 2 blueprint BEFORE we write any code or download `case200_activ`:
1. **Archive LOAO (`B2`) Estimator Choice**: Between symmetric defensive mixture `q_sym` vs half-split sign-focused `q_signed` on held-out archive folds, which is mathematically cleaner and less biased when comparing candidate `R` (rank $k \approx 2\text{--}5$) against candidate `A` (rank $m \approx 6\text{--}8$)? Are there any finite-sample variance traps in $\widehat{\mathbb{E}}_P[W g^2]$ when $m = 8$ that we should guard against (e.g., ESS floor or trimmed/jackknife LOAO)?
2. **Adaptive CV Bound (`B1.1`) & Safe $\alpha^\star$ (`B1.3`)**: Does $\hat\beta_{\mathrm{fold}} = \mathrm{clip}(\hat\beta_{\mathrm{OLS}}, 0, \min(1, \hat p_{\mathrm{other}}))$ have any hidden subtle failure mode for Theorem 1/5 exact-null variance (e.g., at $p = 0.005$ when `other` fold gets 1 extreme-weight hit so $\hat p_{\mathrm{other}} \approx 0.15$ — should we use $\min(1, \hat p_{\mathrm{other}})$ or a shrinkage / `p_other_unweighted` cap)? And is our $\overline{R}_{p,\mathrm{cv}}(\alpha) \le 1.15$ criterion on `{0.10, 0.25, 0.50, 0.75, 1.00}` tight enough?
3. **Archive-Only Calibration & Non-Saturated Policies on `2A`**: Any leakage risk or edge cases in calibrating `rel_sigma` and verifying reserve policy separation strictly on the 12 archive tasks of `case200_activ` before touching targets?
4. **Domain `2B` (`Supply-120-NL`) & Continuous-Angle Sweep (`2C`)**: Any subtle mathematical bug in applying exact orthogonal principal-angle rotation $Q(\theta)$ to `Supply-120-NL`'s shock factors while preserving $Z \sim \mathcal{N}(0, I_{120})$, and are there any missing black-box comparators or stronger `S2-1..S2-5` gate specifications?
5. **Overall Pre-Build Verdict**: Should we proceed directly to Codex `gpt-6.3-astra @ ultra` implementation + independent `read-only` audit + qualifying rehearsal + single-shot prospective Study 2 HPC execution on `node001–node006`, and what exact manuscript integration (Study 1 frozen discovery + Study 2 prospective validation) makes this an airtight *Operations Research* submission?
