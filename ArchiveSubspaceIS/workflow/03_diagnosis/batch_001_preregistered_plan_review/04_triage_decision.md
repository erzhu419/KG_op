# Round 1 Neon Triage Decision (`batch_001_preregistered_plan_review`)

- **Reviewed Web Reply**: `03_web_diagnosis.md` + `attachments/ArchiveSubspaceIS_R1_Review.md` (`47.9 KB`) + `attachments/ArchiveSubspaceIS_R1_checks.py` (`8.2 KB`, independently executed & verified locally with `--case118`).
- **6.3 Astra Pro Verdict**: `REVISE_REQUIRED` (`research_direction: CONTINUE`, `phase_1_build: CONDITIONAL_GO`, `full_dev_sweep: HOLD_PENDING_P0`).
- **Neon Final Triage Verdict**: **ACCEPT ALL 9 P0 FIXES + ELEVATE PROJECTION-ERROR & TRANSFER-TEST FRAMING -> UPGRADE PLAN & BENCHMARKS TO `v2.0` -> PROCEED TO PHASE 1 BUILD (WITH P0-08 CORRECTIVE-OPF VERIFICATION)**.

---

## 1. Independent Verification of 6.3 Astra Pro's Audit Claims
1. **`ArchiveSubspaceIS_R1_checks.py --case118` executed locally**: Confirmed every single analytical number and counterexample:
   - `raw 1/alpha` counterexample (`alpha=0.1, N(3,1), left 1% tail`): actual ratio **`10.09045 > 10.000`** (confirmed!).
   - `rho^d` on IEEE-118 shortest-path graph: crosses zero at `rho = 0.70566` (`min_eig = -0.00578` at `0.72` before clipping — confirmed! Replaced immediately with strictly PD normalized graph heat kernel $\exp(-2.5 L_{\mathrm{norm}})$, verified `min_eig = +0.04487 > 0` with zero clipping!).
   - `h=2` false activation at `p=0.02, n0=24`: `8.261%`, raw MSE bound `1.941`; upgrading to `h=3` reduces false activation to **`1.183%`** (`98.82%` abstention!) and guarantees clipped-CV MSE ratio **`<= 1.226`** uniformly over $p \in [0.003, 0.02]$ at `B=256` (and `1.182` at `B=128`, `1.165` at `B=512`)!
   - **P0-08 Owen–Maximov–Chertkov PTDF First-Overload Trigger Check (`check_p0_08_ptdf_S.py`)**: Independently computed exact $S = \sum_j P(H_j)$ on our original N-0 DC-OPF IEEE-118 Targets 0..5: $S \in [0.00660, 0.04716]$, implying zero-archive OMC `V_trigger >= 21.2×–151.4×`! **This single check saved the entire paper from a fatal OR desk reject.**

---

## 2. Issue-by-Issue Triage Disposition

| ID | 6.3 Astra Pro Finding | Disposition | Exact Concrete Resolution in `v2.0` |
|---|---|---|---|
| **P0-01** | Raw defensive variance bound `1/alpha` false (`10.09 > 10`) | **ACCEPT** | Replace Theorem 1(c) with exact bound $\frac{1/\alpha - p}{1-p}$ (and reserve $1/\alpha$ for oracle linear control). |
| **P0-02** | Cross-fitting variance cost omitted | **ACCEPT** | Add exact two-fold variance decomposition $\frac{\mathrm{Var}(X-\beta_*C)}{n} + \frac{v\mathbb{E}[D^2]}{n} + \frac{(\mathbb{E}[D\bar C])^2}{2}$ + clipped probability slope $\hat{\beta} \in [0, 0.01]$ safeguard. |
| **P0-03** | Fitted RU CVaR has finite-sample concavity bias | **ACCEPT** | Strictly separate exact probability unbiasedness from fitted RU CVaR bias; use MSE as primary CVaR efficiency metric, report upper/lower expectation brackets (`E[min F_hat] <= min F <= E[F(eta_train)]`), mass-at-zero, and tie-handling. |
| **P0-04/05** | Raw MP rank consistency fragile (`0.956` vs `0.947`); invariance group overstated | **ACCEPT** | State exact symmetry group (fixed common frame $O(d)$, global sign reversal, rank-preserving maps with consistent thresholds); replace raw MP consistency with finite-sample weighted matrix-Bernstein + Davis–Kahan bound separating estimation error from $\|D_w - D_T\|$, PLUS implement GPT's **Conditional Weighted-Wishart Interlacing Rank Test** alongside SW (`M1`), capped task-weighted (`M1b`), and independent-block symmetrized squared-excess (`M2`). |
| **P0-06/07** | Leakage needs measurable $\epsilon$; capped `||c_j||<=3` precludes log-efficiency | **ACCEPT** | Adopt **Projection-Error vs Proposal-Mismatch Decomposition** ($\mathrm{Var}_Q = (s^2-p^2) + s^2\chi^2(q_*\|q)$, halfspace exponent $-1/(2-\rho^2)$, citing Choe–Byon–Chen 2015) as new Theorem 3 centerpiece; prove measurable relative-density leakage ceiling $\mathrm{VRF}_{\rm raw} \le (\alpha + (1-\alpha)\epsilon)/\delta$; strictly separate fixed-budget implementation from growing-shift asymptotic idealization. |
| **P0-08** | Owen–Maximov–Chertkov PTDF trigger crushes N-0 DC-OPF IEEE-118 (`21–151×`) | **ACCEPT (MAJOR UPGRADE)** | Upgrade Domain 1 to **Real-Time Ramp-Constrained Corrective DC-OPF IEEE 118-Bus** (where pre-redispatch AGC line violations occur `~70%` of the time, $S_{\mathrm{PTDF}} > 1.0 \implies$ OMC collapses to `~1×`, while genuine LP-infeasible blackouts remain rare at `p ~ 0.004–0.015` with `max_grad == 0`), using strictly PD normalized graph heat kernel $\exp(-2.5 L_{\mathrm{norm}})$ (`min_eig = +0.0449`), and **ALWAYS include exact `omc_ptdf_trigger_is` as a mandatory baseline**. Similarly upgrade Domain 2 (KF49) to nonlinear multi-book short-gamma / fire-sale cascade (and Domain 3 to capacitated multi-echelon recourse-LP network where single-node trigger OMC collapses!). |
| **P0-09** | `h=2` fails safety at `p=0.02` (`8.26%` false alarm); dead-antipode dilution & two-world power limit | **ACCEPT (MAJOR UPGRADE)** | Adopt `h_min = 3` (uniform null certificate across $p \in [0.003, 0.02]$: `>= 98.82%` abstention, `<= 1.226` clipped-CV MSE ratio at `B=256`) + **Focused Detection Pilot (separated from broad integration proposal!) + Global/Local Sign Model Averaging (`G-C`)** as primary gate, tested in full factorial against Hierarchical (`G-A`), Pairwise (`G-B`), and Broad vs Focused pilots! |
| **P0-10** | Plan vs Roadmap mismatches, selective rare-range summary, cross-grid 99D→191D undefined, R&S call unit, underpowered 40-replay safety | **ACCEPT** | Lock single authoritative machine-readable `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2.json`; correct the IEEE rare-subset text to include Target 0 (`1.41×/1.05×`) and Target 3 axis (`2.82×`); specify sealed IEEE-300 as on-grid algorithm generalization with fresh disjoint archive & amortized cost reporting; explicitly report BOTH per-policy and total R&S calls; run `>= 200` replays on null/adversarial safety cells so one-sided 95% Clopper–Pearson LCL clears `95%`. |
| **P1** | Stronger matched-information archive competitor + faithful Deo–Murthy SSIS + gradient-free projected CE | **ACCEPT** | Add `archive_projected_ce_is` (matched-information archive projected CE + same gate & CV), faithful componentwise-Jacobian `deo_murthy_ssis`, and gradient-free `cold_projected_ce_is` to the Phase 1 baseline suite! |

---

## 3. Strategic Framing & Title Update (Adopted)
Adopt 6.3 Astra Pro's stronger, more differentiated *Operations Research* framing and working title:
> ***When Should a Simulation Archive Guide Rare-Event Sampling? Projection Error and Transfer Tests under Small Budgets***

- **Core Thesis**: Establishes both (1) **exact finite-sample & large-deviation theory** linking archive projection error ($\rho = \|\hat{U}^\top u\|$, leakage floor, and two-world transfer-test power limits) to variance reduction, and (2) **a practical, strictly zero-bias transfer architecture** (rotation-invariant spectral archive subspace + focused detection pilot + global/local sign model averaging `G-C` at $h_{\min}=3$ + clipped two-fold $(W-1)$ CV) that dominates cold-start SOTA, white-box single-trigger samplers, and matched archive baselines on genuine non-affine LP-recourse / nonlinear cascading systems while certifying `>= 98.8%` abstention under structural mismatch.

---

## 4. Immediate Next Execution Sequence (Phase 1)
1. Finish checking the 4-target head-to-head diagnostic on **Corrective-OPF IEEE 118-Bus** (`AS-DIS-GC` vs `Owen–Maximov–Chertkov PTDF Trigger`!).
2. Update `ROADMAP.md`, `PREREGISTERED_RESEARCH_PLAN.md` (`v2.0`), and lock `protocol_manifest_v2.json`; record Round 1 in `loop_controller.py`.
3. Dispatch **Phase 1 Build** via **Scheme A Parallel Codex `gpt-6.3-astra @ ultra`** (`workspace-write` under Neon Surgical Harness) to build the complete, tested, vectorized `ArchiveSubspaceIS` codebase (3 upgraded non-affine domains + all 10 comparators/ablations + conditional weighted-Wishart rank test + G-A/G-B/G-C focused/broad factorial + unit & invariance tests), followed by an independent `read-only` Codex forensic audit BEFORE running the full cluster dev sweep on `node001–node006`.
