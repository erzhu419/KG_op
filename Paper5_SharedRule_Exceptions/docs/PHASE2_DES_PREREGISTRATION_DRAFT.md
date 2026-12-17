# Paper 5 | Phase 2 Preregistration Draft: Multi-Echelon Perishable Inventory DES Study (Study 2)

**Status:** Pre-Confirmation Draft v1.0 for Tier-2 Review (`confirmation` networks remain strictly **HOLD** — `0` confirmation networks simulated)  
**Target venue:** *Operations Research* (Simulation Area) · **Compute:** CPU-only (`node001–node006`, `scheduleurm`, 1 thread/worker) · **Live LLM spend:** `$0`  
**Base reference:** Phase 0 DES engine (`2c127815`, `8,439,819` events, `0` conservation error, CRN $\rho=0.9903$) + `GPT63_PHASE0_SIGNOFF_20261217.md` Sections 11–12.

---

## 1. Scientific Role of Study 2

Study 2 tests whether the structural-sharing vs. exception-finding trade-offs established analytically and in Study 1 translate into measurable economic value on an independently specified, non-Gaussian, heavy-tailed multi-echelon perishable inventory discrete-event simulator (DES) with **unknown heterogeneous gaps**, **unbounded Poisson demand**, and **paired CRN simulation blocks only** (no synthetic group-presence oracle and no joint multi-context oracle — Theorems 3A and 3B are deliberately NOT forced into Study 2).

Crucially, Study 2 explicitly preserves **three distinct operational regimes** observed in the Phase 0 development pilot, including a deliberate **negative control**:
1. **`raise_safety_buffer` (32 networks):** Strong shared rule (`Always` or penalty-ratio rule) with rare spoilage exceptions (e.g., `dev_12` in dev). Tests whether exception inspection rescues true exceptions without destroying shared-rule savings.
2. **`disruption_expediting` (32 networks — deliberate negative control):** Simple economic fee rule ($\bar p > f$) matched 32/32 dev point estimates. Tests whether our shared-rule procedure avoids fabricating false exceptions or wasting budget when a simple economic rule already suffices.
3. **`priority_allocation` (16 asymmetric-penalty confirmation networks; full 32-network economic portfolio):** Symmetric-penalty networks have exact mechanical zero difference (assigned incumbent action, retained in 32-network portfolio totals); asymmetric networks exhibit genuine shelf-life / load regime splits (`L >= 6` vs `L < 6` on dev).
4. **`fast_control` (separate computational boundary):** Fast (`0.331 ms`/block) network testing whether procedures recognize when simulation cost exceeds decision value.

---

## 2. Mandatory Pre-Confirmation Engineering Fix (Lemma 3 Centered-Cost Accumulation)

Tier-1 auditing of Lemma 3 (`docs/theory_proofs_v1.md`) identified that while the real-arithmetic centered cost $C'_a = C_a - B(\omega)$ (where $B(\omega) = \sum_{t,i} p_i D_{it}(\omega)$ over measured periods) cancels unbounded Poisson demand exactly, subtracting uncentered floating totals `C_a - B` at the end of a trajectory can suffer catastrophic floating-point cancellation on extreme-demand paths (`+32768` vs exact `-40`).

**Mandatory Phase 2 Prerequisite:** Before running any dev tuning or confirmation DES experiment, modify `perishable_inventory_des.py` to accumulate the centered cost $C'_a$ **directly per period** using fulfilled sales $F_{it} \le D_{it}$:
$$c'_{a,t} = \text{holding}_{a,t} + \text{spoilage}_{a,t} + \text{transport}_{a,t} + \text{expedite}_{a,t} - \sum_{i} p_i F_{a,it} - \text{terminal\_credit}_a \mathbf{1}_{\{t=T\}},$$
so that unbounded $D_{it}$ never enters the floating-point sum for $C'_a$ (and $C_{\mathrm{keep}} - C_{\mathrm{change}} = C'_{\mathrm{keep}} - C'_{\mathrm{change}}$ identically!). Verify via deterministic conservation tests AND Tier-1's extreme-demand cancellation fixture.

We also compute the certified analytical Lemma 3 envelope $[-p_{\max} S_j,\, (0.35 L_j + 2.65 + 0.25 + 7) S_j]$ per network $j$ (measuring its practical width vs. empirical standard deviation on the 32 dev networks!) and implement the exact 1% materiality contrast
$$Z_{j,t}(s_j) = -s_j (C'_{\mathrm{keep},jt} - C'_{\mathrm{change},jt}) - 0.01 C'_{\mathrm{keep},jt} - 0.01 \mathbb{E}[B_j]$$
using the exact known Poisson mean $\mathbb{E}[B_j] = H_{\text{meas}} \sum_i p_i \lambda_{ji}$, avoiding any noisy ratio denominator!

---

## 3. Frozen Public Rule Libraries & Nested Reporting Sets ($\mathcal{S}_{\text{original}} \subset \mathcal{S}_{\text{dev}}$)

Following `GPT63_PHASE0_SIGNOFF_20261217.md` Section 11, we freeze four economically interpretable rules per intervention with **two nested reporting sets** distinguishing pre-pilot conjectures from dev-informed hypotheses:

| Intervention | Eligibility | $\mathcal{S}_{\text{original}}$ (Pre-pilot) | $\mathcal{S}_{\text{dev}}$ (Full 4-rule frozen library) |
|---|---|---|---|
| **B: Safety buffer** | All 32 networks | `B0` Never · `B1` Always · `B3` $\bar p \ge 2(h+s) \land L \ge 6$ | Add `B2` $\bar p \ge 2(h+s)$ |
| **E: Expediting** | All 32 networks | `E0` Never · `E1` Always · `E3` $\bar p > f \land q \ge 0.05$ | Add `E2` $\bar p > f$ |
| **P: Priority alloc.** | 16 asymmetric-penalty networks (symmetric ties -> incumbent) | `P0` Never · `P1` Always · `P2` $\lambda/C > 1$ | Add `P3` $L \ge 6$ |

**Locked Disclosures & Non-Pruning Rule:**
- Before touching any confirmation outcome, publish the exact projected rule vectors, duplicate map, pairwise Hamming distance matrix, and eligibility masks on the frozen 32-network confirmation catalog (two balanced 16-network tranches). Do NOT retrospectively prune rules if $d_{\min}$ is small.
- **Support Identifiability Caveat:** Because the frozen catalog uses $L \in \{4,5,8,12\}$ and $\bar p \in \{1.5, 4.5, 12, 30\}$, rules $L \ge 6, 7, 8$ (and $\bar p > 7, \ge 6$) coincide on this support; same-support confirmation establishes pattern transfer, NOT exact threshold identification or causal cutoffs.
- **No Fake Replication Counting:** Report the 3 interventions as 3 separate decision problems on 32 shared networks (plus tranche-1 / tranche-2 sensitivity), NEVER as 96 independent networks.

---

## 4. Three Strictly Separated Evidence Streams & Economic Objective

| Stream | Role | Seed Namespace |
|---|---|---|
| **Development (`dev`)** | Rule finalization, empirical variance/envelope measurement, comparator hyperparameter tuning (`32` dev networks ONLY) | `P5-S2-dev-v1` |
| **Optimization (`opt`)** | Paid CRN paired blocks visible to competing algorithms on the `32` confirmation networks | `P5-S2-opt-<commit>-v1` (locked until freeze) |
| **Evaluation (`eval`)** | Fresh independent CRN paired blocks (`N_eval = 512` paired blocks per confirmation network, invisible to all solvers) to score frozen recommended actions directly by actual operating cost | `P5-S2-eval-<commit>-v1` (locked until freeze) |

**Economic Objective (Decision-Making Cost + Paid Simulation Cost):**
For a portfolio of $M$ networks over an operational deployment horizon of $H_{\text{deploy}}$ periods (reporting sensitivity across $H_{\text{deploy}} \in \{365, 3650, 36500\}$ decision-periods, i.e., small / medium / large operational scale, with per-block simulation cost calibrated from measured CPU time and explicitly varied across clean cost-per-block ratios $c_{\text{sim}}$):
$$\text{Total Economic Cost}(\pi) = c_{\text{sim}} \cdot N_{\text{blocks}}(\pi) + \frac{H_{\text{deploy}}}{H_{\text{meas}}} \sum_{j=1}^M \widehat{C}_{\text{eval}}(a_j(\pi)),$$
comparing **actual evaluated operating costs directly** (never estimating regret relative to an oracle selected on `eval`!). All methods receive identical CRN paired-block batching rights across **$b \in \{1, 4, 16\}$** (charging every block in a batch, reporting batch overshoot separately).

---

## 5. Competing Methods (Valid Under Unknown Heterogeneous DES Gaps — Zero Exact-Gap Cheat)

We **explicitly withdraw** `TwoStageGapTilt`'s exact-gap exponential rule from Study 2 (since DES contrasts have unknown heterogeneous gaps $\Delta_j$ and non-binary heavy tails). Every solver uses ONLY valid bounded / empirical-variance / sequential-betting methods on centered CRN contrasts $D_{jt} = C'_{\mathrm{keep},jt} - C'_{\mathrm{change},jt}$:

1. **Zero-Sampling & Dev-Transfer Baselines**:
   - `IncumbentOnly` (`Never`), `AlwaysChange` (`Always`).
   - `BestDevRule` ($\mathcal{S}_{\text{original}}$ and $\mathcal{S}_{\text{dev}}$): picks the single rule in $\mathcal{S}$ minimizing mean dev operating cost on the 32 dev networks, deployed at `0` `opt` blocks on confirmation! *(Crucial strong baseline — especially on `expediting` negative control and `buffer`!)*
2. **Direct Local Sequential Screening (No Structural Sharing)**:
   - `DirectLocal-Betting`: per-network sequential CRN paired testing using valid predictable-plugin bounded betting e-processes (on centered-cost Lemma 3 envelope $[-W_j, W_j]$) with explicit economic stopping/materiality gate.
   - `DirectLocal-EB` (Empirical Bernstein / studentized sequential racing with dev-tuned budget/alpha): strong practical local comparator using observed contrast variance rather than worst-case analytical envelope $W_j$!
3. **Shared-Rule + Local Exception Inspection (Our Proposed DES Framework — evaluated on both $\mathcal{S}_{\text{original}}$ and $\mathcal{S}_{\text{dev}}$)**:
   - `SharedRule-FitOnly`: allocates a bounded `opt` fitting budget across confirmation networks to select $\hat s \in \mathcal{S}$ via paired CRN contrasts (no local inspection).
   - `SharedRule-Inspect-Certified`: fits $\hat s \in \mathcal{S}$, then inspects individual networks for material exceptions using **valid Lemma-3 bounded predictable-plugin betting e-processes** (formal lifetime FWER / false-patch control $\alpha_F = 0.05$, exact 1% materiality contrast $Z_{j,t}$, zero silent truncation, with economic horizon gate declining inspection when envelope cost exceeds exposure).
   - `SharedRule-Inspect-EB` (Practical Empirical-Bernstein / Variance-Adaptive Variant): identical two-stage shared-rule architecture replacing the potentially conservative Lemma-3 worst-case envelope $W_j$ with empirical-Bernstein / variance-adaptive predictable betting (dev-calibrated on the 32 dev networks; transparently labeled as practical variance-adaptive vs. strictly analytical-envelope certified!).
4. **Strong Pooled & Contextual Comparators**:
   - `PooledPlusLocalOverride-DES`: dev-tuned fraction of fit budget + raw cumulative studentized local override (analog of Study 1's strongest heuristic comparator!).
   - `ContextualRS-DES`: normal-conjugate / empirical-Bayes contextual ranking-and-selection comparator sharing the same public rule library $\mathcal{S}$ (dev-tuned prior flip rate and variance scale on the 32 dev networks).

---

## 6. Metrics, Diagnostics & Honest Decision Questions for Tier-2 Review

For every `(intervention, library_set, batch_size b in {1,4,16}, horizon_scale H_deploy)` cell, report:
- Independently evaluated total operating cost (`eval` stream, 512 fresh paired blocks/network, paired bootstrap CI across evaluation blocks),
- Paid `opt` paired blocks, physical trajectories ($2\times$ blocks), batch overshoot,
- Full timing decomposition: simulation CPU/wall time, evidence-update time, ledger/scheduling overhead, end-to-end runtime,
- Exception-level transparency: which confirmation networks were flagged as exceptions, estimated vs. independently evaluated savings per network, false-patch rate relative to `eval` confidence intervals, and **practical tightness of Lemma 3's analytical envelope $W_j$ vs. empirical contrast SD** (explicitly quantifying whether the analytical Lemma 3 envelope is tight enough for practical stopping or whether it triggers the economic decline gate!).

### Three Targeted Questions for `6.3 Astra Pro` (Tier-2 Sign-Off)
- **Q1 (Phase 1 / Study 1 Sign-Off):** Given the 125,952-root production results (`1712dd6c`), Tier-1 audit (`P0 = 0`, 0 numerical discrepancies), supplementary checksum binding, Proposition 3B (Amendment v1.1), and all honest negative calibrations (`M=16,32`, Panel B `walsh` fitting blowup, Panel D 32-flip reversal, Panel F scalar Tilt beating group localizers, full-vector empirical tail check failure), do you grant **Tier-2 `PASS` on Phase 1 / Study 1**?
- **Q2 (Phase 2 DES Protocol & Lemma 3 Envelope Practicality):** Look carefully at Section 5 (`SharedRule-Inspect-Certified` using Lemma 3's analytical envelope $W_j$ vs. `SharedRule-Inspect-EB` using variance-adaptive betting / empirical Bernstein). On our 32 dev networks, we expect the worst-case analytical envelope $W_j = (p_{\max} + 0.35 L + 9.9) S_j$ to be 20–100× larger than the empirical paired CRN contrast SD! Should we: (a) run BOTH `Certified` (analytical Lemma 3 envelope — honest even if it declines!) and `Empirical-Bernstein / Variance-Adaptive` (clearly separated as empirical/asymptotic vs. exact bounded-envelope), AND/OR (b) tighten Lemma 3's envelope using **exact finite-path coupled upper bounds** (e.g., bounding per-period fulfilled-sales difference $|F_{\mathrm{keep},t} - F_{\mathrm{change},t}|$ and inventory difference tighter than total cumulative inflow $S_j$)?
- **Q3 (Phase 2 Execution Scope & Evaluation Replication Budget):** Is `N_eval = 512` fresh paired blocks per confirmation network (with 20+ independent optimization seeds per confirmation network portfolio so solver stochasticity is properly averaged, total `~10–30 CPU-hours` on `node001–node006`) well-sized for *Operations Research*, and do you have any blocker or refinement before we lock Phase 2 code + run dev calibration + unlock confirmation networks?
