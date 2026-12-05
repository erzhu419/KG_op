# Paper 3 (`Latent_Stalactite_BO`) — Frozen Stage P Pilot Execution Contract (Phase 0v2, Option B(i))

> **Governance**: Implements the amended Stage P freeze contract (`Paper3_StageP_Review_Freeze_Contract.json`, signed off by ChatGPT Web `6 Pro` Max after Stage D v4 `STAGE_D_PASS_FREEZE_STAGE_P` @ `78aa15ff`).  
> **Binding**: The SHA-256 digests of this specification file, all Stage P code modules, and the canonical 80-shard `jobs.jsonl` payload are frozen with `run_id` into `approved_stage_p_manifest.json` under a read-only (`chmod a-w`) remote run directory, verified on `node001` against local expected digests before submission, re-verified by every worker before executing any shard, and enforced during single-shot completion-only remote aggregation.

---

## 1. Frozen Cohort Matrix (`80` Shards = `20` Fresh Paired Seeds × `4` Cells × `7` Arms = `560` Arm Runs)

- **Fresh Confirmation-Pilot Seeds**: `20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39` (strictly disjoint from discovery seeds `0–2` and Phase 0 v1 seeds `0–9`; single analysis on complete 80/80 cohort; no optional seed extension).
- **Cells, Budgets, Tariffs & Utility Scale Constants**:
  - `RotatedRing50D / R1_Aligned`: `r = 100`, `B = 46`, `(f_ref = 6.0, f_good = 0.0)`, `expensive_con_indices = [0, 1, 2, 3]`, `terminal_ni_margin = 0.45`.
  - `RotatedRing50D / R3_Garbage`: `r = 100`, `B = 46`, `(f_ref = 6.0, f_good = 0.0)`, `expensive_con_indices = [0, 1, 2, 3]`, `terminal_ni_margin = 0.45`.
  - `StochNet60D_MF / R1_LowRep4`: `r = 50`, `B = 52`, `(f_ref = 120.0, f_good = 0.0)`, `expensive_con_indices = [0, 1, 2]`, `has_cheap_g3 = True`, `terminal_ni_margin = 5.0`.
  - `StochNet60D_MF / R3_MismatchedDist`: `r = 50`, `B = 52`, `(f_ref = 120.0, f_good = 0.0)`, `expensive_con_indices = [0, 1, 2]`, `has_cheap_g3 = True`, `terminal_ni_margin = 5.0`.

## 2. Exact 7 Paired Arms & Shared Parity Contracts

1. `SAAS-MAP-SCBO`: strong external pure-HF control (`low_calls = 0`, `high_calls = B`).
2. `PreqBank-NullFamily0`: matched source-free bank control (`E0_IsoAmbient`, `E0_RegAmbientSAAS`, priors `[0.5, 0.5]`, `low_calls = 0`, `high_calls = B`).
3. `Layer0-Gated-CK-SAASobj`: coordinate transfer comparator (`low_calls = 600`, `high_calls = 40`, preserves Layer-0 LOO-stacking & Sobol anchor screening under shared SAAS objective and cheap `g3`).
4. `PreqBank-Fixed100`: calibrated 5-expert Student-$t_5$ prequential bank (`[0.40, 0.40, 0.20/3, 0.20/3, 0.20/3]`) at fixed `low_calls = 100`, `high_calls = floor(B - 100/r)`.
5. `PreqBank-Fixed600`: calibrated 5-expert bank at fixed `low_calls = 600`, `high_calls = 40`.
6. `PreqBank-AmbientOnly600`: matched 4-expert bank-composition ablation (`E0_Iso`, `E0_SAAS`, `E1_Ridge`, `E2_KRR`, priors `[0.40, 0.40, 0.10, 0.10]`) at `low_calls = 600`, `high_calls = 40`.
7. **`PreqBank-Adaptive100to600` (Sole Primary Candidate)**: starts at `low_calls = 100`, applies the single HF15 checkpoint `S_15 >= 1.0` (`StudT5[8:15]`, Ridge/KRR vs best(Iso, SAAS), summed positive differences strictly over `expensive_con_indices`), commits `+500` nested low calls after HF15 and before HF16 with **NO weight/score/null-tracker/TR/incumbent/RNG reset** (`high_calls = 40` if committed else `floor(B - 100/r)`).

- **Shared Objective Factory**: `SAASMatern52GP(tau_grid=(1e-3, 1e-2, 1e-1, 1.0), ls_bounds=(0.05, 50.0), noise_bounds=(1e-5, 0.5), max_iter=65)` on `f_hi` only across ALL 7 arms.
- **Shared PSD Sampler Adapter**: Exact zero-jitter `sample_exact_psd` across ALL experts and arms, rejecting nonfinite inputs and materially indefinite matrices (`min_eig < -1e-6 * max(1, max_eig)`).
- **Shared Cheap Exact `g3` (StochNet)**: All 7 arms receive identical zero-cost algebraic `eval_cheap_stochnet_g3` on candidates; `c3` is strictly sliced out before fitting any low-fi learner, subspace, or HF15 statistic; true feasibility still requires all 4 constraints `G_hi[:, 0:4] <= 0`.
- **Query-Index-Keyed Low-Fi Oracle Adapter**: Per-row RNG `make_rng(seed * 1000003 + 17 + q_idx)` guarantees `eval(0, 100) + eval(100, 600) == eval(0, 600)` bit-for-bit with zero pre-evaluation before payment.
- **Corridor Gradients**: Globally disabled (`False`); `n_init = 10`, `n_cand = 600`; identical proposal/TR recipe across `PreqBank-NullFamily0` and all `PreqBank-*` arms.

## 3. Primary Endpoint, Bootstrap Inference & Conjunctive Promotion Gates

- **Primary Endpoint**: Cost-integrated feasible utility $A = \frac{1}{B} \int_0^B U(c)\,dc$ on the right-continuous observed-incumbent step curve (carrying preceding utility across purchase gaps and evaluation intervals; `U = 0` prior to first feasible observation).
- **Paired Bootstrap**: `100,000` paired resamples of the `20` seed rows per cell using `np.random.Generator(np.random.PCG64(20261205))` with shared resample indices across all arms and contrasts, central 95% quantiles `(0.025, 0.975)` via `method="linear"`.
- **Conjunctive 5-Gate Promotion Rule (Sole Primary Candidate: `PreqBank-Adaptive100to600`)**:
  1. **Operational Gain (`StochNet R1`)**: Mean $\Delta A \ge 0.02$ AND paired 95% LCB $> 0$ against EACH of `SAAS-MAP-SCBO`, `PreqBank-NullFamily0`, and `Layer0-Gated-CK-SAASobj`.
  2. **`R3` Non-Inferiority**: Paired 95% LCB of $\Delta A > -0.03$ against BOTH `SAAS-MAP-SCBO` and `PreqBank-NullFamily0` in BOTH `RotatedRing R3` and `StochNet R3`.
  3. **Value of Buying More (`StochNet R1`)**: `Adaptive - Fixed100` LCB $> 0$ AND `Adaptive - Fixed600` LCB $> -0.02$.
  4. **Rejected-Source Expenditure (each `R3` cell)**: `Adaptive - Fixed100` LCB $> -0.02$ AND mean low calls $\le 150$.
  5. **Terminal Penalized-Objective Safeguard (`StochNet R1` and both `R3` cells)**: Paired `baseline_pen_score - adaptive_pen_score` 95% LCB $> -0.45$ (`RotatedRing`) / $> -5.0$ (`StochNet`) against BOTH `SAAS-MAP-SCBO` and `PreqBank-NullFamily0`, using the archived terminal penalized objective (`best_feas_f` if feasible, else `f_ref + min_sum_pos_violation`).
- **Additional Reported Summaries**: Terminal feasibility rate & discordance, cost-to-first-feasibility censored at `B`, mean low calls & low cost (`mean_low_cost`), low-fi fit wall time (`wall_sec_lowfi_fit_mean`), and prefix wall time per HF step (`prefix_wall_sec_by_hf_step_mean`, `prefix_wall_sec_hf15_mean`).
- **Secondary Diagnostic**: `PreqBank-Fixed600` vs `PreqBank-AmbientOnly600` (bank-composition ablation; cannot rescue a failed primary candidate).
- **Hard Kill / Invalid Rules**: Any missing/malformed/duplicate-key/nonfinite/forged/cross-arm-mismatched shard, disabled live digest check, or non-frozen bootstrap count yields `INVALID_COHORT`; failing or inconclusive on any conjunctive gate yields `STAGE_P_KILL_OR_INCONCLUSIVE` (no Phase 1 promotion). Single-shot analysis strictly at 80/80 completion with non-overwriting shard/summary output.
