# Round 1 Handoff — Pre-Registered Research Plan Stress-Test (`ArchiveSubspaceIS`)

- **Repository**: `https://github.com/erzhu419/KG_op`
- **Branch**: `paper8/archive-subspace-is`
- **Attached Documents**:
  1. `ArchiveSubspaceIS/workflow/02_plan/PREREGISTERED_RESEARCH_PLAN.md` (complete pre-registered plan, mathematical formulation, 4 OR theorems, verified preliminary diagnostics on real PGLib-OPF IEEE 118-bus and unpermuted Kenneth French 49-industry, 8-baseline matrix, and 5 pre-registered falsification gates)
  2. `ArchiveSubspaceIS/workflow/ROADMAP.md` (north-star provenance anchors, external dataset URLs/SHA-256 checksums, concrete prior-work contrasts, milestones)
  3. `ArchiveSubspaceIS/workflow/ORIGIN_GENESIS.md` (evolution arc from July 2026 conception through Nov–Dec 2026 policy-screening falsifications to Dec 29 zero-bias subspace IS inversion)

## Context & Key Preliminary Evidence Already Verified Before This Review
1. **Hard Contrast Establishing Why This Paradigm Succeeds**:
   - Policy-space archive screening (`B1` 48D semiconductor fab, `B2` 60D omnichannel fulfillment, `21.48M` DES replications) was decisively falsified: even with **`98.33%` exact bottleneck recall** on `B2`, hard-freezing non-selected controls lost **`-14.20%`** to full-dim BO and degraded **`+16.29%–26.95%`** under shift due to irreducible truncation bias.
   - Subspace importance sampling (`AS-DIS`) is **mathematically exact zero-bias** for ANY subspace $\hat{U}$ because complement dimensions cancel identically in $W(Z) = \phi_k(\hat{U}^\top Z) / q_{\hat{U}}(\hat{U}^\top Z)$.
2. **Verified Unconstructed & Non-Axis-Aligned Pre-Registration Diagnostics**:
   - **Official `PGLib-OPF` IEEE 118-Bus** (`118` buses, `99` demand buses, `186/186` official `rateA`, graph-distance spatial correlation, zero planted support, `max_abs_local_gradient == 0`): sample-weighted pooled $\bar{\Delta}_{\mathrm{SW}}$ recovered exact `auto k_hat = 3` dense eigenvectors (`L1/L2 = [6.97, 7.07, 7.83]`) and delivered **`4.34×`, `9.63×`, `17.79×` VRF** on unseen rare-event dispatch regimes (`p <= 0.01`) before control variates, while axis-aligned screening failed (`0.54×–0.93×`, pooled `0.92×`).
   - **Standard Unpermuted Kenneth French 49-Industry Long-Short Spreads** (`1999–2010` dev split, partial per-spread sign flip `[+1,-1,+1]`): Marchenko–Pastur recovered exact `k_hat = 3` (`90.9%` subspace energy vs `41.1%` axis-aligned), delivering **`5.04×–6.13×` VRF** (vs `1.09×` axis-aligned) BEFORE control variates, while our Binomial ModeGate (`h_min=2, n0=24`) achieved **`97.3%` abstention** (`MSE/MC = 0.936`) on strictly orthogonal adversarial sector rotation (vs `2.674` without gate).

## Specific Review Mandate for ChatGPT Web `6.3 Astra Pro` (Max)
Please respond in **English** with a ruthless *Operations Research* referee & methodologist stress-test covering:
1. **Theorems 1–4 Rigor & Edge Cases**: Check exact proof obligations and hidden traps in (a) cross-fitted $(W-1)$ CV & weighted Rockafellar–Uryasev $\mathrm{CVaR}_{0.99}$ concavity bias, (b) BBP phase transition / finite-sample eigengap when pooling heterogeneous archive tasks ($\bar{\Delta}_{\mathrm{SW}}$ vs $\bar{M}$ vs weighted/deflated covariance), (c) our **Defensive Leakage Floor** ($\mathrm{VRF} \le \alpha/(p_{\mathrm{leak}}/p)$), and (d) minimax negative-transfer safety under $B \in \{128, 256, 512\}$.
2. **Solving the ModeGate Dead-Antipode Dilution Trade-Off**: On IEEE-118, `rot_static` hit `9.63×–17.79×` while naive `rot_modegate` dropped to `6.99×–9.62×` because doubling `6` modes to `12` (`+modes ∪ -modes`) with flat `tau=0.50` gave ~35% weight to dead opposite-sign modes. Please evaluate our proposed **2-level hierarchical sign-group + mode gate** vs **≥2 alternative zero-bias Stage-1/Stage-2 gate designs** that preserve BOTH `>= 95%` adversarial abstention AND near-static VRF under partial or global sign flips!
3. **OR Referee Kill-Argument Check on Benchmarks & Baselines**: Check whether `PGLib-OPF IEEE 118-Bus` (dev) + `IEEE 300-Bus` (sealed confirmation) + `Unpermuted KF49` (`1999–2010` dev / `2018–2025` sealed) + `Rotated Supply-80`, compared against all 8 baselines (including `deo_murthy_ssis`, `cold_subspace_ce_is`, and a **white-box linear Stage-0 PTDF proxy baseline** on IEEE-118!), leaves ANY referee attack vector open.
4. **Structured Convergence Block**: End with explicit `P0`/`P1`/`P2` plan items, `new_direction_proposed`, `disagreement_status`, `goal_achieved: no`, and `verdict`.
