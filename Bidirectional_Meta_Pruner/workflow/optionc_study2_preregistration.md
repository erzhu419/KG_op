# Option C Pre-Registration Protocol v2: Optimality-Set Conformal Localization, Fixed-Trajectory Stopping Floor, and Study 2 Confirmation

> **Target Venue**: *Operations Research* (Tier-S Regular Paper, $\le 30$ pages excluding references + Electronic Companion)  
> **Status**: Immutable Pre-Confirmation Specification for Dual-Model Sign-Off (**Codex Local `read-only`** + **ChatGPT Web `6 Pro` Max `KG_op-bmp-review-gpt`**)  
> **Supersedes**: v1 (`8b4e8b00`), closing ALL 3 P0 defects (`P0-1`, `P0-2`, `P0-3`) and ALL 6 P1 closure groups (`P1-1`–`P1-6`) raised in `reviews/20261201_optionc_prereg_gpt6pro_review.md` and Codex local audit.  
> **Sealed Baseline**: All Study 1 CFLP Phase 1B (`11,520` runs) & Round-9 (`48` instances) results from `main_round2.pdf` (`64e17c7b`) are preserved permanently untouched (zero reruns).  
> **Hard Compute Cap**: **`60.0` paid allocated core-hours** (`eff_workers * wall_sec / 3600`, including idle allocation, teardown, retries, and diagnostics) enforced via an explicit worst-case nominal-cap balanced-cohort reservation gate (`check-budget-gate`).

---

## 1. Summary of Pre-Launch Closures (P0-1..P0-3, P1-1..P1-6)

| Audit ID | Defect / Gap in `8b4e8b00` | Closure Implemented & Verified in v2 |
|---|---|---|
| **P0-1** | CS non-strict `g_hat <= kappa + 1e-12` fails on discrete score plateaus (`100%` error counterexample). | Strict crossing `kappa > 0.0 and math.isfinite(g_hat) and g_hat < kappa` (zero tolerance padding); `kappa == 0.0` disables statistical stopping while keeping deterministic global-gap stopping. Unit-tested on exact plateau counterexample (`tests/test_optionc_study2_modules.py`). |
| **P0-2** | CS calibration replayed unmonitored traces with mismatched preprocessing clocks vs. live monitored deployment. | One shared `StreamingCSController` inside `run_clarke_stellato_online(..., enable_statistical_stop=False/True)` runs IDENTICAL preprocessing, clocks, causal prior-state grid replay, and live LSTM callback inference in BOTH calibration and deployment (early-exiting calibration only AFTER conservative discovery is logged, leaving the prefix $\le T_i^{\mathrm{cons}}$ bit-for-bit identical; HiGHS `time_limit` prefix invariance verified). |
| **P0-3** | Backdated certification timestamps, warm-start backdating, and substitution of post-stop `u_final`. | Immutable `@dataclass(frozen=True) CertificateReceipt` recorded strictly AFTER inference completes and $\le B$; empty pre-availability ticks replayed before exposing `initial_incumbent_u`; later progress never overwrites receipts; `any_false_cert_bad` permanently tracked. Verified on GPT-6 Pro's 4s/6s/7s mock counterexample. |
| **P1-1** | Unmetered model build / diagnostic LP; `max(0.01, rem)`; HiGHS `mip_rel_gap=0.02` uses `(U-L)/U` instead of `(U-L)/L`. | Single absolute deadline `arm_t0 + 30.0s` passed to all LP/MIP services; zero post-deadline work (`budget_exhausted_before_solve`); exact conversion `lb_rel_gap_to_highs_gap(0.02) = 0.02/1.02 - 1e-6`; offline LP lift diagnostic moved strictly post-arm. |
| **P1-2** | Ambiguous primary $Y$ vs $Y_{\mathrm{pen}}$; no `L_ref`/`U_ref` reference-uncertainty split; OOD docstrings mismatched code; overclaimed $B_0$ OOD validity. | Frozen `GOOD / BAD / AMBIGUOUS` classification (`0 < L_ref <= z* <= U_ref`), single primary endpoint `Y_primary = tau if (tau <= 30 and GOOD) else 30`, secondary `Y_opt` and `Y_raw`, exact error bracket `[N_BAD, N_BAD + N_AMBIG]`; executable compound OOD docstrings aligned; $B_0$ framed strictly as pathwise baseline-incumbent protection (not distribution-free OOD statistical validity). |
| **P1-3** | Missing matched EB coordinate control; weak LP heuristic; CS warm-start fairness; LR contribution unisolated. | Ran bounded dev-only 14-arm & OptSet probes (`optionc_mmcn_dev_selection_probe_summary.json`, `optionc_mcnf_dev_selection_probe_summary.json`, `probe_optset_*`). Froze 10 matched confirmation arms isolating **Optimality-Set Conformal Localization (`OptSet-Coord-EB`)** vs. exact matched Single-Witness (`Witness-Coord-EB`), pure equivariant (`OptSet-Coord-Equiv`), risk-calibrated zero-archive LP (`OptSet-LPThresh`), uncalibrated `LP-Thresh-1e-4`, and same-predictor warm-started CS (`CS-WarmLocPred`). |
| **P1-4** | Unfrozen margins, incomplete IUTs, two separate Holm families, "paired Welch–Satterthwaite" misnomer, pooling 4 archives as 192 independent trials. | Frozen exact percentage-margin estimands (`D_t = 0.75 Y_b - Y_a`), complete IUT component lists, ONE study-wide 4-hypothesis Holm family (`H_III_1`, `H_III_2`, `H_III_3`, `H_cross`, FWER `= 0.05`), paired $t$-test (`df = 47`) + `10,000`-resample target-level bootstrap sensitivity, per-archive (`n = 48`) Clopper–Pearson intervals + target-cluster pooled safety. |
| **P1-5** | Nominal online cap (`43.2 h`) + offline could exceed `60.0 h`; ambiguous seed ranges. | `N_ARCHIVES = 3` (explicit exact seed JSON manifests, `432` unique seeds/family, zero dev overlap) + executable `check-budget-gate`: Full 3-archive cohort (`36.0 h` worst-case nominal Stage-3 cap) runs iff `C_offline <= 24.0 h`; pre-committed Balanced Tier-B 2-archive cohort (`24.0 h` worst-case nominal Stage-3 cap, ALL `72` targets & ALL `10` arms intact) runs iff `24.0 < C_offline <= 36.0 h`; hard abort if `C_offline > 36.0 h`. |
| **P1-6** | Unpadded Chernoff diagnostic; unqualified equivariance/nonemptiness; "partition" & "shattering Theorem 4" overclaims. | Unified padded threshold $\tau_{\mathrm{eff}} = \tau + \varepsilon_{\mathrm{fp}}$ across row export, implied fixing, and selected-$\lambda$ Chernoff upper bound; equivariance explicitly qualified conditional on supplied LP solution; nonemptiness qualified via complete outsourcing recourse; replaced "Three-Regime Partition" and "shattering Theorem 4" with **"Three Operational Profiles & Preregistered Crossover Hypotheses"** and **"trajectory modification versus fixed-trajectory stopping"**. |

---

## 2. Formal Theoretical Results (Revised & Qualified for Section 3 & EC.1)

### 2.1 Theorem 2(b) — Optimality-Set Conformal Localization (`OptSet-Loc`) via Conservative Restricted-Subproblem Upper Bounds
*(Directly resolves single-witness geometric conservatism under multiple near-optimal solutions / routing symmetry!)*

Let $\{R_m(C)\}_{m=0}^{M-1}$ be any frozen nested family of binary domains ($R_0(C) \subseteq R_1(C) \subseteq \dots \subseteq R_{M-1}(C) = \{0,1\}^{d_b}$) constructed from $\mathcal{H}_{\mathrm{trn}}$ and pre-decision context $C$ (e.g., nested log-odds confidence fixing $R_{\gamma_m}(C) = \{y \in \{0,1\}^{d_b} : y_e = \hat{y}_e(C)\text{ for } w_e(C) \ge \gamma_m - \varepsilon_{\mathrm{fp}}\}$ with $\gamma_{M-1} = \infty$, or nested zero-archive LP thresholding $R_{\theta_m}^{\mathrm{LP}}(C)$ with $\theta_{M-1} = -1$). Define the **set-valued near-optimality nonconformity index**:
$$m^\star(C) \;\coloneqq\; \min\!\left\{m \in \{0,\dots,M-1\} \;:\; \mathcal{K}(C; r_{\mathrm{cut}}) \cap R_m(C) \neq \emptyset\right\}, \qquad \mathcal{K}(C; r_{\mathrm{cut}}) \coloneqq \{y : f(y; C) \le (1 + r_{\mathrm{cut}})\, z^\star(C)\}.$$
On each exchangeable calibration task $C_i$ with valid offline full-domain dual lower bound $0 < L_{\mathrm{ref},i} \le z^\star(C_i)$ (and optional verified $r_{\mathrm{cut}}$-witness $y_{\mathrm{ref},i}$):
1. Let $m_i^{\mathrm{wit}} = \min\{m : y_{\mathrm{ref},i} \in R_m(C_i)\}$ if $y_{\mathrm{ref},i}$ is verified $f(y_{\mathrm{ref},i}) \le (1+r_{\mathrm{cut}}) L_{\mathrm{ref},i}$, else $M-1$.
2. Run a deterministic finite-time restricted feasibility probe (binary search over $m < m_i^{\mathrm{wit}}$ with frozen cap $B_{\mathrm{cal}}$) returning the smallest tested $m_i^{\mathrm{opt}} \le m_i^{\mathrm{wit}}$ such that either $m_i^{\mathrm{opt}} = m_i^{\mathrm{wit}}$ or the restricted MILP on $R_{m_i^{\mathrm{opt}}}(C_i)$ explicitly exhibits a feasible integer solution $y \in R_{m_i^{\mathrm{opt}}}(C_i)$ with $f(y; C_i) \le (1 + r_{\mathrm{cut}}) L_{\mathrm{ref},i}$.
3. Set $\bar{m}_i = m_i^{\mathrm{opt}}$ and $\hat{m} = \bar{m}_{(k)}$ with $k = \lceil (n_{\mathrm{cal}} + 1)(1 - \delta_{\mathrm{cut}}) \rceil$.

**Guarantee**: Without assuming unique optimal solutions, parametric distributions, or finite-time solver monotonicity in $m$:
- Every $\bar{m}_i < M-1$ explicitly witnesses a feasible $y \in R_{\bar{m}_i}(C_i)$ satisfying $f(y; C_i) \le (1 + r_{\mathrm{cut}}) L_{\mathrm{ref},i} \le (1 + r_{\mathrm{cut}}) z^\star(C_i)$, so $\bar{m}_i \ge m^\star(C_i)$ deterministically (and trivially at $M-1$).
- Because $\bar{m}_i$ is a deterministic function of $(C_i, \mathcal{H}_{\mathrm{trn}})$, $(\bar{m}_1,\dots,\bar{m}_{n_{\mathrm{cal}}}, \bar{m}_{\mathrm{new}})$ are exchangeable conditional on $\mathcal{H}_{\mathrm{trn}}$, yielding exact finite-sample distribution-free validity:
  $$\Pr\!\Bigl(\mathcal{K}(C_{\mathrm{new}}; r_{\mathrm{cut}}) \cap R_{\hat{m}}(C_{\mathrm{new}}) \neq \emptyset \;\Big|\; \mathcal{H}_{\mathrm{trn}}\Bigr) \;\ge\; \frac{k}{n_{\mathrm{cal}} + 1} \;\ge\; 1 - \delta_{\mathrm{cut}}.$$
- Composing with restricted relative tolerance $\varepsilon_R = \frac{r_{\mathrm{target}} - r_{\mathrm{cut}}}{1 + r_{\mathrm{target}}} = \frac{1}{102}$ preserves the exact $r_{\mathrm{target}} = 2\%$ marginal quality guarantee whenever a restricted certificate is issued.

### 2.2 Theorem 2(c) — Single-Row Log-Odds Localization and a Deterministic Chernoff Cardinality Upper Bound
Let $\hat{p}(C) \in [\eta, 1-\eta]^{d_b}$ (frozen clipping $\eta = 10^{-3}$ used identically across scoring, calibration, and export), $\hat{y}_j = \mathbf{1}\{\hat{p}_j \ge 1/2\}$, and $w_j = |\log\frac{\hat{p}_j}{1-\hat{p}_j}|$ (with $w_j = 0$ at $\hat{p}_j = 1/2$). The product-Bernoulli log-likelihood ratio score $S_{\mathrm{LR}}(C,y) = \sum_j w_j |y_j - \hat{y}_j|$ admits:
1. One exact linear inequality on $[0,1]^{d_b}$ with unified padded threshold $\tau_{\mathrm{eff}} = \tau + \varepsilon_{\mathrm{fp}}$ ($\tau = \infty \Rightarrow \{0,1\}^{d_b}$). Its binary sublevel set is always nonempty (containing $\hat{y}$); feasible intersection with the MILP constraint set is supplied in our families by complete outsourcing recourse.
2. Exact implied coordinate fixing $w_j > \tau_{\mathrm{eff}} \implies y_j = \hat{y}_j$ (at $\tau_{\mathrm{eff}} = 0$, cardinality is exactly $2^{\#\{j : w_j = 0\}}$).
3. Deterministic distribution-free Chernoff upper bound: for every $\lambda \ge 0$, $|R_{\mathrm{LR}}(C; \tau_{\mathrm{eff}})| \le e^{\lambda \tau_{\mathrm{eff}}} \prod_j (1 + e^{-\lambda w_j})$ (numerical search over $\lambda \in [0, 100]$ yields a conservative selected-$\lambda$ upper bound, not an exact count). *(Dev probes show that on sparse consolidation networks, sparse coordinate fixing `OptSet-Coord` outperforms dense single-row `LR-Loc`; we preserve Theorem 2(c) as a clean geometric/analytic tool and report `LR-Loc` honestly as a dev diagnostic.)*

### 2.3 Theorem 4 — Capped Primal-Discovery Floor for Fixed-Trajectory Stopping & Tie-Safe Conservative Clarke–Stellato Adaptation
1. **Fixed-Trajectory Capped Discovery Floor**: For any fixed solver, initialization policy, training history $\mathcal{H}_{\mathrm{trn}}$, and randomization law generating incumbent trajectory $U(t)$ with $0 < z^\star < \infty$ and $T^\star = \inf\{t : (U(t)-z^\star)/z^\star \le \epsilon\}$, any measurable stopping rule $\hat{\tau} \in [0, \infty]$ satisfying the finite-budget error contract $\Pr\{\hat{\tau} < \infty,\; g(\hat{\tau}) > \epsilon \mid \mathcal{H}_{\mathrm{trn}}\} \le \alpha$ obeys:
   $$\Pr\{\hat{\tau} > t \mid \mathcal{H}_{\mathrm{trn}}\} \ge \bigl[\Pr\{T^\star > t \mid \mathcal{H}_{\mathrm{trn}}\} - \alpha\bigr]_+, \qquad \mathbb{E}[\min(\hat{\tau}, B) \mid \mathcal{H}_{\mathrm{trn}}] \ge \int_0^B \bigl[\Pr\{T^\star > t \mid \mathcal{H}_{\mathrm{trn}}\} - \alpha\bigr]_+\, dt.$$
   **Scope qualification**: Pre-search localization modifies the solver's search trajectory (it does not violate Theorem 4; its own certificate time remains bounded by its own discovery time). Rather, Theorem 4 isolates the operational distinction between *trajectory-preserving stopping* and *trajectory-modifying domain restriction*.
2. **Tie-Safe Conservative-Reference Clarke–Stellato Adaptation**: With valid $0 < L_{\mathrm{ref},i} \le z_i^\star$ and one shared frozen causal monitoring pipeline across calibration and deployment, setting $T_i^{\mathrm{cons}} = \inf\{t_s : (U_i(t_s) - L_{\mathrm{ref},i})/L_{\mathrm{ref},i} \le \epsilon \text{ or } g_{\mathrm{alg},i}(t_s) \le \epsilon\} \ge T_i^\star$ yields $Z_i^{\mathrm{cons}} = \min_{s \le T_i^{\mathrm{cons}}} \hat{g}_i(t_s) \le Z_i^\star$ (with $Z_i^{\mathrm{cons}} = 0$ on timeout), hence $\kappa_{\mathrm{cons}} = Z_{(c+1-n)}^{\mathrm{cons}} \le \kappa_\star$. Using **strict crossing** $\kappa_{\mathrm{cons}} > 0 \text{ and } \hat{g}(t) < \kappa_{\mathrm{cons}}$ (disabling statistical stopping at $\kappa_{\mathrm{cons}} = 0$) closes the plateau tie-violation counterexample and yields exact finite-sample marginal validity $\Pr\{\hat{\tau} < \infty,\; g(\hat{\tau}) > \epsilon \mid \mathcal{H}_{\mathrm{trn}}\} \le \alpha$ (permitting abstention; not promising $\kappa > 0$ or conditional-on-issuance risk $\le \alpha$).

---

## 3. Complete Repaired Development Evidence (Disjoint Dev Seeds; Zero Confirmation Overlap)

All dev selection probes reused existing Stage-1 dev archives (`MMCN_P1`: `30900000..30900499`; `MCNF_B`: `30700000..30700499`) under the **100% repaired P0-1/P0-2/P0-3/P1-1/P1-2 pipeline** (`experiments/optionc_mmcn_dev_selection_probe_summary.json`, `experiments/optionc_mcnf_dev_selection_probe_summary.json`, `experiments/probe_optset_mmcn_summary.json`, `experiments/probe_optset_mcnf_summary.json`).

### 3.1 Key Findings from Bounded Dev Selection Probes ($n_{\mathrm{ID}} = 24, n_{\mathrm{OOD}} = 12 + 12, B = 30\,$s)
1. **Repaired Clarke & Stellato (`CS-*`) vs. Deterministic Baselines**:
   - Once P0-1/P0-2/P0-3 and the HiGHS gap denominator (`0.02/1.02 - 1e-6`) were fixed:
     - On **`MMCN_P1` ID**: `Cold-Start` = `19.40 s` (`17/24 GOOD`), `Nearest-Context` = `17.38 s` (`20/24 GOOD`), `CS-Cold` = `19.62 s` (`17/24`), `CS-WarmNN` = `17.70 s` (`19/24`, `kappa=0`), `CS-WarmLPRound` = `17.71 s` (`17/24`, `kappa=0.0105`), and `CS-WarmLocPred` (using the **exact same EB predictor**) = `20.16 s` (`15/24`, `kappa=0.0065`). None of the four CS variants beat `Nearest-Context`, and all had `T_disc` `5.58–9.52 s`.
     - On **`MCNF_B` ID**: `Cold-Start` = `24.49 s` (`16/24 GOOD`), `Nearest-Context` = `22.15 s` (`16/24 GOOD`), `CS-Cold` = `24.70 s` (`16/24`), `CS-WarmNN` = `22.51 s` (`15/24`, `kappa=0`), `CS-WarmLPRound` = `23.01 s` (`14/24`), and **`CS-WarmLocPred` was strongest among CS arms** at **`22.20 s`** with **`20/24 GOOD` (`83.3%`, highest certified delivery among all risk-controlled arms on `MCNF_B`, `kappa=0.0080`, `0` zero scores!)**.
   - **Selection**: Freeze **`CS-WarmLocPred`** alongside **`CS-Cold`** for Confirmation—it won `MCNF_B` among CS arms AND directly tests on `MMCN_P1` whether localization wins through domain restriction rather than better primal warm starts!
2. **Zero-Archive LP Heuristics (`LP-Thresh-*` & `LP-ReducedCost`)**:
   - On **`MMCN_P1` ID**: `LP-Thresh-1e-4` achieved `Y_primary = 6.10–6.25 s` (`23/24 GOOD`, `1/24 BAD`), outperforming `LP-Thresh-0.01` (`6.82 s`, `2 BAD`), `LP-Thresh-0.05` (`10.79 s`, `6 BAD`), `LP-Thresh-0.10` (`14.77 s`, `10 BAD`), and exact `LP-ReducedCost` (`18.37 s`, `0 BAD`, only `4.4` fixed).
   - On **`MCNF_B` ID**: `LP-Thresh-1e-4` (`14.79 s`) had `2/24` (`8.3%`) BAD (`LP-0.05`: `4/24` = `16.7%` BAD; `LP-0.10`: `9/24` = `37.5%` BAD; `LP-ReducedCost`: `23.45 s`, `0.0` fixed).
   - **Crucial Calibrated Control (`OptSet-LPThresh`)**: When `LP-Thresh` is calibrated at the **exact same $\delta_{\mathrm{cut}} = 0.05, r_{\mathrm{cut}} = 1\%$ contract** via Theorem 2(b), **`11/60` (`18.3%`) `MMCN_P1` cal tasks and `20/60` (`33.3%`) `MCNF_B` cal tasks FAIL `1%` optimality**, forcing `theta_lp = -1.0` (full-domain abstention: `19.50 s` on `MMCN_P1`, `24.62 s` on `MCNF_B`) because `y_lp == 0` cannot rank safe vs. risky zero-LP arcs!
   - **Selection**: Freeze **BOTH** uncalibrated **`LP-Thresh-1e-4`** AND risk-calibrated **`OptSet-LPThresh`** for Confirmation!
3. **Optimality-Set Conformal Localization (`OptSet-Coord-EB` & `OptSet-Coord-Equiv`) vs. Single-Witness (`Witness-Coord`)**:
   - On **`MMCN_P1` ID**:
     - Single-witness `Coord-Loc-EB` suffered single-seed variance (`13.77 s`, `47.1` fixed with `seed=202`); 3-seed ensemble `Witness-Coord-Equiv-Ens` reached `8.14 s` (`66.1` fixed, `24/24 GOOD`).
     - **`OptSet-Coord-EB`** (3-seed EB ensemble + Theorem 2(b), `gamma_eb = 3.8`, `0/60` fallbacks!) achieved **`Y_primary = 5.77 s` (`24/24 GOOD`, `0 BAD`, `100.0% D10`, `T_disc = 1.71 s`, `gap10 = 0.08%`, `77.3` fixed)** — **beating EVERY full-domain baseline (`3.0×–3.5×`), calibrated `OptSet-LPThresh` (`3.38×`), AND even uncalibrated `LP-Thresh-1e-4` (`5.77 s` vs `6.25 s` ID; `3.57 s` vs `6.69 s` OOD-cost; `0/48` BAD vs `2/48` BAD across all ID + OOD targets!)**.
     - **Zero-arc-ID pure equivariant `OptSet-Coord-Equiv`** achieved **`Y_primary = 8.21 s` ID (`24/24 GOOD`, `0 BAD`)** and **`4.33 s` OOD-cost (`12/12 GOOD`, `0 BAD`)**, beating every full-domain baseline & `OptSet-LPThresh` by **`2.1×–2.5×`**.
   - On **`MCNF_B` ID** (Profile II boundary control): `OptSet-Coord-EB` and `OptSet-Coord-Equiv` cleanly self-abstained (`24.70–24.80 s`, `0 BAD`), losing to `Nearest-Context` (`22.15 s`) and `CS-WarmLocPred` (`22.20 s`, `20/24 GOOD`)—demonstrating an honest structural crossover rather than universal claims!

---

## 4. Frozen Confirmation Specification (`run_optionc_study2_confirmation.py` v2)

### 4.1 Explicit Disjoint Confirmation Cohorts (Zero Dev Overlap)
For **each** family (`MMCN_P1` Profile III and `MCNF_B` Profile II), explicit seed lists are frozen in `workflow/optionc_study2_confirmation_seeds_{mmcn_p1,mcnf_b}.json` (asserted disjoint from `30000000..39999999`):
- **Outer Archives**: `3` independent outer archives × `120` source instances (`60 trn + 60 cal`) = `360` unique source seeds/family:
  - `MCNF_B`: Archive $a \in \{0,1,2\}$: `trn` = `41000000 + 1000*a + [0..59]`, `cal` = `41000000 + 1000*a + 200 + [0..59]`.
  - `MMCN_P1`: Archive $a \in \{0,1,2\}$: `trn` = `42000000 + 1000*a + [0..59]`, `cal` = `42000000 + 1000*a + 200 + [0..59]`.
- **Fresh Targets**: `48` ID + `12` OOD-A + `12` OOD-B = `72` unique target seeds/family (`432` unique seeds/family total; `216` target-archive blocks/family):
  - `MCNF_B`: `test_id` = `41100000..41100047`, `demand_shift` = `41100100..41100111`, `cost_shift` = `41100200..41100211`.
  - `MMCN_P1`: `test_id` = `42100000..42100047`, `corridor_surge` = `42100100..42100111`, `cost_shift` = `42100200..42100211`.
- **Executable Compound OOD Definitions**:
  - `MCNF_B` `demand_shift`: east-side origins $\times 1.50$, west-side $\times 0.65$, lognormal scale $0.36$; capacities anchored to ID baseline; outsourcing penalty recomputed. `cost_shift`: east-midpoint arcs $\times 1.55$, west $\times 0.65$; outsourcing penalty recomputed.
  - `MMCN_P1` `corridor_surge`: low-demand tier $\times 2.40$, high-demand tier $\times 0.70$, lognormal scale $0.28$; capacities anchored to ID baseline; outsourcing penalty recomputed. `cost_shift`: direct express fixed charges $\times 0.60$; outsourcing penalty recomputed.

### 4.2 Ten Controlled Arms (Randomized Order, Unified `30.0 s` Deadline, Single-Threaded HiGHS 1.16.0)
1. `Cold-Start` — Deterministic full-domain (`mip_rel_gap = 0.02/1.02 - 1e-6`).
2. `Nearest-Context` — 3-NN retrieval (`trn` only) + metered LP completion + deterministic full-domain.
3. `LP-Thresh-1e-4` — Strongest dev zero-archive uncalibrated LP heuristic ($y_e^{\mathrm{LP}} \le 10^{-4} \Rightarrow y_e = 0$); evaluated as an *uncalibrated claim*.
4. `OptSet-LPThresh` — Matched risk-calibrated zero-archive LP control (Theorem 2(b), $\delta_{\mathrm{cut}} = 0.05, r_{\mathrm{cut}} = 0.01$).
5. `CS-Cold` — Tie-safe, conservative-reference, matched-monitored Clarke & Stellato on cold HiGHS ($\alpha = 0.05, \epsilon = 0.02$).
6. `CS-WarmLocPred` — Tie-safe, conservative-reference, matched-monitored Clarke & Stellato warm-started with the **exact same frozen 3-seed EB ensemble** + metered LP completion ($\alpha = 0.05, \epsilon = 0.02$). *(Note: `trn` warm traces are used solely for LSTM training; `cal` and `test` execute the identical frozen `(ens_eb, cs_warm_base)` monitored procedure.)*
7. `Witness-Coord-EB` — Matched single-witness conformal control using the **exact same 3-seed EB ensemble** ($\delta_{\mathrm{cut}} = 0.05, r_{\mathrm{cut}} = 0.01$).
8. `OptSet-Coord-Equiv` — Zero-arc-ID pure equivariant (conditional on supplied LP solution) 3-seed MLP ensemble + Theorem 2(b) `min(OptSet, Witness)` ($\delta_{\mathrm{cut}} = 0.05, r_{\mathrm{cut}} = 0.01$).
9. `OptSet-Coord-EB` — Primary method: 3-seed EB + equivariant MLP ensemble + Theorem 2(b) `min(OptSet, Witness)` ($\delta_{\mathrm{cut}} = 0.05, r_{\mathrm{cut}} = 0.01$).
10. `OptSet-Coord-EB+B0` — Theorem 3 pathwise $B_0 = 5.0\,$s full-domain baseline protection + `OptSet-Coord-EB` + causal forward-only OOD trigger `L_R(t) > U_full(B0)`.

### 4.3 Frozen Endpoints, Global 4-Hypothesis Holm Family (FWER `= 0.05`), and Safety Reporting
- **Reference Quality Classification** (for first audited `CertificateReceipt` $u_\tau$ against $0 < L_{\mathrm{ref}} \le z^\star \le U_{\mathrm{ref}}$):
  - `GOOD`: $u_\tau / L_{\mathrm{ref}} - 1 \le 0.02$; `BAD`: $\max(0, u_\tau / U_{\mathrm{ref}} - 1) > 0.02$; `AMBIGUOUS`: otherwise.
  - **Primary Endpoint**: $Y_{\mathrm{primary}} = \tau$ if ($\tau \le 30$ and `GOOD`), else $30.0$. (Secondary `Y_opt` penalizing definite `BAD` only, and raw `Y_raw = min(tau, 30)` reported alongside.)
- **Statistical Unit**: Independent ID target ($n = 48$ per family), averaging each metric across the realized outer archives ($\overline{Y}_{t,a} = \frac{1}{A}\sum_{r=1}^A Y_{t,r,a}$). One-sided paired $t$-test (`df = 47`) on exact percentage-margin difference $D_{t,a:b} = (1-m)\overline{Y}_{t,b} - \overline{Y}_{t,a}$ plus prespecified `10,000`-resample target-level bootstrap sensitivity (`boot_seed = 20261201`).
- **ONE Study-Wide Holm Family (Whole-Study FWER `= 0.05` across all 4 IUT $p$-values)**:
  1. **`H_III_1`** (`MMCN_P1`, $\ge 25\%$ margin $m=0.25$): `OptSet-Coord-EB` strictly beats ALL THREE of `Cold-Start`, `Nearest-Context`, and `OptSet-LPThresh` on ID `Y_primary` (`p = max(p_cold, p_nn, p_optset_lp)`).
  2. **`H_III_2`** (`MMCN_P1`, $\ge 25\%$ margin on `Y_primary` + strict reference-robust discovery separation): `OptSet-Coord-EB` achieves $\ge 25\%$ reduction in `Y_primary` vs. BOTH `CS-Cold` AND `CS-WarmLocPred`, AND strict conservative-localized vs. optimistic-full-domain discovery separation $T_{\mathrm{disc, loc}}^{L_{\mathrm{ref}}} < T_{\mathrm{disc, full}}^{U_{\mathrm{ref}}}$ vs. BOTH `CS-Cold` AND `CS-WarmLocPred` (`p = max` of all 4 components).
  3. **`H_III_3`** (`MMCN_P1`, Zero-Arc-ID Equivariance, $\ge 25\%$ margin): `OptSet-Coord-Equiv` achieves $\ge 25\%$ reduction in `Y_primary` vs. ALL FOUR of `Cold-Start`, `Nearest-Context`, `OptSet-LPThresh`, and `CS-WarmLocPred`.
  4. **`H_cross`** (Profile III vs. Profile II Operational Crossover Interaction): Welch two-sample one-sided $t$-test (`48` `MMCN_P1` targets vs. `48` `MCNF_B` targets, plus 10,000-resample bootstrap) confirming that the paired `Y_primary` saving of `OptSet-Coord-EB` over BOTH `CS-WarmLocPred` AND `Nearest-Context` is strictly larger on `MMCN_P1` (Profile III) than on `MCNF_B` (Profile II) (`p = max(p_vs_csw, p_vs_nn)`).
- **Prespecified Secondary / Diagnostic Audits** (reported transparently without inflating the 4-hypothesis primary family):
  - `OptSet-Coord-EB` vs. `Witness-Coord-EB` (isolating Theorem 2(b) gain over single-witness);
  - `OptSet-Coord-EB` vs. uncalibrated `LP-Thresh-1e-4` (quality-penalized `Y_primary`, `gap10`, and `[N_BAD, N_BAD + N_AMBIG]`);
  - `OptSet-Coord-EB` vs. empirical Theorem 4 risk-adjusted capped discovery floor $\int_0^{30}[\hat{\Pr}(T_{\mathrm{full}}^{U_{\mathrm{ref}}} > t) - 0.05]_+\,dt$;
  - Per-archive (`n = 48`) two-sided 95% Clopper–Pearson intervals AND target-cluster pooled `[N_BAD, N_BAD + N_AMBIG]` safety rates (never treating reused targets across archives as independent Bernoulli trials);
  - Full-archive ($N_{\mathrm{BE}}^{\mathrm{full}}$) and sunk-archive ($N_{\mathrm{BE}}^{\mathrm{inc}}$) break-even accounting + OOD audit (including `OptSet-Coord-EB+B0`).

### 4.4 Paid `<= 60.0` Core-Hour Worst-Case Reservation Policy (`check-budget-gate`)
Paid accounting basis: `core_hours_paid = sum(eff_workers * wall_sec / 3600)` across ALL receipts (including idle allocation, retries, diagnostics, and aborted work; `item_wall_sum` also logged).
- **Offline stages (`MMCN_P1` + `MCNF_B`)**:
  - Stage 1 (`2 x 432 = 864` cold refs, `150 s` cap): expected `~12.5 h` paid.
  - Stage 2A + 2B (`6` archives MLPs + LSTMs): expected `~0.3 h` paid.
  - Stage 1B (`2 x 180 = 360` `trn`-only `WarmLocPred` traces, `90 s` cap): expected `~4.5 h` paid.
  - Stage 2C (`2 x 180 = 360` `cal` items: `CS-Cold` & `CS-WarmLocPred` monitored `120 s` cap stop-at-discovery + `OptSet` 3-family binary search `10 s` cap): expected `~4.8 h` paid.
  - **Expected Total Offline Paid**: **`~22.1 h`** (well below `24.0 h`).
- **Pre-Committed Stage-3 Balanced-Cohort Reservation Gate** (executed BEFORE dispatching ANY confirmation targets):
  - **Full 3-Archive Cohort (`216` blocks/family × `10` arms × `2` families = `4,320` runs, worst-case nominal cap = `36.0 h`, realistic paid `~24.5 h`)**: authorized **ONLY IF** `C_offline <= 24.0 h` (guaranteeing `C_offline + 36.0 <= 60.0` even if EVERY online run hits `30.0 s`!).
  - **Balanced Tier-B 2-Archive Cohort (`144` blocks/family × `10` arms × `2` families = `2,880` runs, worst-case nominal cap = `24.0 h`, ALL `72` targets & ALL `10` arms intact)**: authorized **ONLY IF** `24.0 < C_offline <= 36.0 h` (guaranteeing `C_offline + 24.0 <= 60.0`!).
  - **Hard Abort**: if `C_offline > 36.0 h`, abort before Stage 3 (never selectively drop targets or arms).
