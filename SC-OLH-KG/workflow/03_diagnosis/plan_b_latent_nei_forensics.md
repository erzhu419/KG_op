# Plan B Forensic Grounding: `Latent NEI` (`GP-FTA-LatentNEI-3Slot`)

## 1. Archive & Code Provenance (Read-Only Audit)

- The cluster execution snapshot of `SC-OLH-KG/v2_or` has sealed SHA `fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b`. The historical local revision `dd002f49` had digest `278f6f6669ae44feccf35a6a12a815e1bd976f8c5cf80b614b500de4237e09e3` after the four-line `opsd_storage.py` verification-split metering patch.
- **Role of `v2_or_eckg_sure_confirm_v1` and `v2_or_metaprior_opsd_confirm_v1`**:
  - Neither `v2_or_eckg_sure_confirm_v1/sealed_manifest.json` (72 DES tasks: Inventory, Staffing/`Queueing_CrossHorizon`, Traffic; 5 arms) nor `v2_or_metaprior_opsd_confirm_v1/sealed_manifest.json` (14 `OPSD_EuroGrid` markets + cold-init DES decompositions; 8 arms on Grid) runs `Latent NEI` directly.
  - Those two sealed prospective campaigns define the exact 86-task panel (`172` paired streams, `cell_seed = rep_seed + 10_007 * t_idx`, `audit_seed = audit_seed_base + 997 * t_idx`), reuse the frozen `v2_or_u3_confirm_v1/source_bundles/<family>/prior_default.pkl` priors, and supply the sealed per-run ledgers for **`Cascade KG` (`GP-FTA-ECKG`)**, **`CA-TS` (`PublicPsi-TargetGP-TS`)**, `Single-slot KG` (`GP-FTA-SingleSlotKG`), and `Marginal KG` (`GP-FTA-FeasibleKG`).
- **Exact implementation & ledger of `Latent NEI`**:
  - Implemented as arm **`GP-FTA-LatentNEI-3Slot`** in `scripts/run_rev7_closedloop_study.py` (`score_latent_nei`, lines 309–366; closed-loop wrapper `run_gpfta_variant`, lines 541–809).
  - Per-run audited outputs (`172` streams across all `86` tasks) are archived in `SC-OLH-KG/paper_artifacts/v2_or_rev7_or_panel_v1/per_run_ledger.csv`, with per-domain and 72-task DES contrasts in `SC-OLH-KG/paper_artifacts/v2_or_rev7_or_panel_v1/rev7_closedloop_readout.json`.
  - All-86-task pooled Anchor-SD contrasts (`pooled_all_86_rev7_block_anchor_sd["GP-FTA-LatentNEI-3Slot"]`) are computed in `scripts/run_rev10_or_complete_study.py` (lines 2215–2234) and archived in `SC-OLH-KG/paper_artifacts/v2_or_rev10_or_complete_v1/rev10_complete_readout.json` (lines 1054–1065; tabulated in `SC-OLH-KG/manuscript_v2_or/tables/table_frontier_and_oracle.tex`, Panel A).

---

## 2. Exact Configuration Comparison: `Latent NEI` vs. `Cascade KG` vs. `CA-TS`

**Core Forensic Fact**: `Latent NEI` (`GP-FTA-LatentNEI-3Slot`) is **not** a cold-start or raw-coordinate external BO baseline. It is an **internal acquisition-rule substitution inside the full warm-start GP-FTA stack**, holding every representation, prior, initialization, adaptive source-template proposal, and terminal 3-slot certification component identical to `Cascade KG` (`GP-FTA-ECKG`):

| Component | `Latent NEI` (`GP-FTA-LatentNEI-3Slot`) | `Cascade KG` (`GP-FTA-ECKG`) | `CA-TS` (`PublicPsi-TargetGP-TS`) |
| :--- | :--- | :--- | :--- |
| **Input representation** | Public 12-D summary $\psi(x) \in \mathbb{R}^{12}$ + active rank-8 source basis $\tilde{\phi}(\psi)$ + pruned residual $r_\perp(\psi)$ + non-negative HVD features $u_{\mathrm{HVD}}$ (`use_source_basis=True`; **no raw-$x$ GP**) | **Identical** ($\psi(x) \in \mathbb{R}^{12}$ + $\tilde{\phi}(\psi)$ + $r_\perp(\psi)$ + $u_{\mathrm{HVD}}$) | Public $\psi(x) \in \mathbb{R}^{12}$ standardized online on target (`[1, psi_std[:8]]`, `r_perp=1e-4`, target-only HVD; **no source basis**) |
| **Initialization ($N_0=8, r=2$)** | **Warm 50/50** `build_balanced_warmstart_points` (`16` calls on `rng_init = default_rng(seed)`). The warm half uses the status-quo anchor, two archive-derived points, and one generated DCT point. The cold half uses four DCT/box points. **Bit-for-bit identical $\mathcal{F}_0$ to `Cascade KG`.** | **Identical** (`init_mode="balanced_warmstart"`) | **Cold** `build_cold_dct_initial_points` (`init_mode="cold_dct"`: anchor + smooth DCT + box draws; zero archive access) |
| **Surrogate prior & variance head** | **Warm Fisher-SURE** `TemperedHierarchicalHVDModel(prior, mode="tempered_sure_release", use_source_coef_prior=True, use_source_hvd_prior=True, n0_freeze=8)` from frozen `prior_default.pkl`; within-rep SSQ NNLS (`ucb_scale=0.35`) | **Identical** (`tempered_sure_release` on `prior_default.pkl`) | **Archive-free target-only** `TemperedHierarchicalHVDModel(None, mode="target_only", use_source_*=False)` |
| **Proposal pool ($M=160$)** | `generate_dynamic_candidate_pool(..., pool_size=160, enable_source_templates=not model.is_source_released_)` (suppresses source templates when $\max(\eta_f, \eta_g) \ge 0.65$) | **Identical** (`proposal_mode="adaptive_release"`) | `generate_dynamic_candidate_pool(..., pool_size=160, enable_source_templates=False)` (`proposal_mode="local_dct_only"`) |
| **Online acquisition ($N=60, r=2$)** | `score_latent_nei` (`n_mc=32` antithetic joint Cholesky draws over $\mathcal{D}_n \cup \mathcal{C}_n$): maximizes $\frac{1}{32}\sum_{m=1}^{32}(b^{(m)} - f^{(m)}(x))_+ \mathbb{I}[g^{(m)}(x) \le \Phi^{-1}(0.05)\hat\sigma_{g,\mathrm{UCB}}(x)]$ where $b^{(m)}$ is best draw-feasible evaluated $f^{(m)}$ (or `sq_ref`); falls back to $\arg\max \hat{a}_0(x)$ **only if $\max_x \mathrm{NEI}(x) \le 10^{-12}$** | `score_eligible_cascade_kg`: two-stage 16-contender $\mathcal{D}_n \cup \{q\}$ lookahead (`VOI_refine + VOI_admit`) over 16 antithetic outer Sobol fantasies (`2 * 2^3`, `_ECKG_OUTER_32` in `verification_kg.py:76-94`) $\times$ 128 inner correlated 3-slot binomial pass-power draws | `score_gate_power_ts`: 1 joint Cholesky draw $(f_{\mathrm{draw}}, g_{\mathrm{draw}})$ weighted by exact Slot-0 pass power $C_{112,1}(\Phi(g_{\mathrm{draw}}/\sigma_g))$ with `c_power >= 0.50` eligibility filter |
| **Terminal nomination & verifier** | **Identical 3-slot Bellman shortlist** (`build_feasible_aware_shortlist`, `nomination_mode="cascade_bellman_3slot"`, visited $\mathcal{D}_N$ only) + **identical `(112, 128, 140)` exact binomial cascade** (`delta=(0.025, 0.015, 0.010)`, $k^\star=(1,1,1)$, active Slot-1 dual-pass empirical-mean guard, `verif_seed = seed + 200_007`) | **Identical** | **Identical** |

---

## 3. Exact Per-Domain & Pooled Ledger Readout (`172` Streams / `86` Tasks)

### A. Per-Domain Performance, Certification, Safety & Runtime

| Domain (Tasks / Runs; Anchor / Ref-400) | Method | $\mathcal{L}_{\mathrm{SQ}}$ (Mean $\pm$ SE) | Ref-400 Gain | Cert. Runs (%) | Selected Slot `0 / 1 / 2 / Abst.` | Mean Op. Viol. | Audit $>5\%$ (`Verif >5%`) | Mean Calls (Verif.) | Online Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Inventory** (`24` / `48`; `1.8981` / `1.7900`) | `Cascade KG` | `1.8065 ± 0.0350` | `84.76%` | `47/48` (`97.9%`) | `22 / 20 / 5 / 1` | `0.57%` | `0` (`0`) | `390.8` (`254.8`) | `34.03` |
| | `Latent NEI` | `1.8166 ± 0.0354` | `75.40%` | `48/48` (`100.0%`) | `28 / 9 / 11 / 0` | `0.47%` | `0` (`0`) | `386.8` (`250.8`) | `10.18` |
| | `CA-TS` | `1.8236 ± 0.0357` | `68.93%` | `48/48` (`100.0%`) | `26 / 16 / 6 / 0` | `0.46%` | `0` (`0`) | `390.8` (`254.8`) | `8.70` |
| **Staffing** (`24` / `48`; `3.3225` / `2.6186`) | `Cascade KG` | `2.5649 ± 0.0464` | `107.62%` | `48/48` (`100.0%`) | `33 / 13 / 2 / 0` | `0.11%` | `0` (`0`) | `365.8` (`229.8`) | `34.10` |
| | `Latent NEI` | **`2.5501 ± 0.0437`** | **`109.73%`** | `48/48` (`100.0%`) | `39 / 9 / 0 / 0` | `0.03%` | `0` (`0`) | `370.7` (`234.7`) | `10.23` |
| | `CA-TS` | `2.6293 ± 0.0477` | `98.48%` | `48/48` (`100.0%`) | `34 / 12 / 2 / 0` | `0.23%` | `0` (`0`) | `373.8` (`237.8`) | `7.95` |
| **Grid (`OPSD`)** (`14` / `28`; `0.0638` / `0.0524`) | `Cascade KG` | `0.0575 ± 0.0061` | `55.34%` | `25/28` (`89.3%`) | `15 / 6 / 4 / 3` | `1.07%` | `4` (`0`) | `392.7` (`256.7`) | `32.77` |
| | `Latent NEI` | **`0.0565 ± 0.0065`** | **`64.01%`** | `26/28` (`92.9%`) | `17 / 8 / 1 / 2` | `1.16%` | `3` (`0`) | `377.3` (`241.3`) | `11.50` |
| | `CA-TS` | `0.0574 ± 0.0064` | `55.94%` | `25/28` (`89.3%`) | `16 / 6 / 3 / 3` | `0.81%` | `2` (`0`) | `392.3` (`256.3`) | `9.44` |
| **Traffic** (`24` / `48`; `1.1972` / `1.0056`) | `Cascade KG` | `1.0790 ± 0.0184` | `61.68%` | `35/48` (`72.9%`) | `22 / 13 / 0 / 13` | `22.63%` | `0` (`0`) | `408.6` (`272.6`) | `52.18` |
| | `Latent NEI` | `1.1061 ± 0.0225` | `47.55%` | `30/48` (`62.5%`) | `18 / 12 / 0 / 18` | `31.34%` | `0` (`0`) | `417.8` (`281.8`) | `30.75` |
| | `CA-TS` | **`1.0598 ± 0.0197`** | **`71.73%`** | **`41/48` (`85.4%`)** | `16 / 21 / 4 / 7` | **`12.91%`** | `0` (`0`) | `405.4` (`269.4`) | `28.55` |
| **Pooled All 86** (`86` / `172`) | `Cascade KG` | — | — | `155/172` (`90.1%`) | `92 / 52 / 11 / 17` | `6.68%` | `4` (`0`) | `389.1` (`253.1`) | `38.91` |
| | `Latent NEI` | — | — | `152/172` (`88.4%`) | `102 / 38 / 12 / 20` | `9.08%` | `3` (`0`) | `389.4` (`253.4`) | `16.15` |
| | `CA-TS` | — | — | `162/172` (`94.2%`) | `92 / 55 / 15 / 10` | `3.93%` | `2` (`0`) | `390.4` (`254.4`) | `14.15` |

Counts use the selected slot index. A conservative nominee can occupy Slot 1. The sealed ledgers record `selected_slot` for `Cascade KG` and `CA-TS`. The compact Rev7 ledger preserves `Latent NEI`'s selected role and verification calls, which together identify the selected slot. A certified conservative nominee with 240 verification draws was selected in Slot 1, and one with 380 verification draws was selected in Slot 2.

### B. Task-Paired Contrasts (`Latent NEI - Cascade KG` and `Latent NEI - CA-TS`)

> **W/L/T Orientation Convention**: In `rev7_closedloop_readout.json`, `rev10_complete_readout.json`, and `table_frontier_and_oracle.tex`, `_paired_stats(arm - ref)` defines `wins` as tasks where `arm - ref > 1e-12` (**`ref` has strictly lower loss**) and `losses` as tasks where `arm - ref < -1e-12` (**`arm` has strictly lower loss**). Thus for `Latent NEI - Cascade KG`, the archived `W/L/T = 41/42/3` means **`Cascade KG` won 41 tasks, `Latent NEI` won 42 tasks, and 3 tasks tied** (i.e., `42/41/3` in favor of `Latent NEI` by raw task-win count, while `Cascade KG` achieved lower mean standardized deployed cost by `+0.0988` SD).

| Scope ($n$ tasks) | Contrast (`Arm - Ref`, positive favors `Ref`) | Mean Diff $\pm$ SE | 95% CI | Raw Two-Sided $p$ | Holm $p$ (4-arm block) | Wilcoxon $p$ | Archived `W/L/T` (`Ref` win / `Arm` win / Tie) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Inventory ($n=24$)** | `Latent NEI - Cascade KG` (native) | `+0.0101 ± 0.0064` | `[-0.0032, +0.0235]` | `0.1301` | `0.2603` | `0.2768` | `12 / 12 / 0` |
| | `Latent NEI - CA-TS` (native) | `-0.0070 ± 0.0079` | `[-0.0234, +0.0094]` | `0.3867` | — | `0.5088` | `12 / 12 / 0` |
| **Staffing ($n=24$)** | `Latent NEI - Cascade KG` (native) | `-0.0149 ± 0.0080` | `[-0.0314, +0.0017]` | `0.0759` | `0.0759` | `0.1074` | `10 / 14 / 0` |
| | `Latent NEI - CA-TS` (native) | `-0.0792 ± 0.0134` | `[-0.1069, -0.0515]` | `4.91e-6` | — | `1.19e-7` | `0 / 24 / 0` |
| **Grid ($n=14$)** | `Latent NEI - Cascade KG` (native) | `-0.0010 ± 0.0010` | `[-0.0031, +0.0011]` | `0.3289` | `0.9866` | `0.4143` | `5 / 8 / 1` |
| | `Latent NEI - CA-TS` (native) | `-0.0009 ± 0.0008` | `[-0.0026, +0.0008]` | `0.2762` | — | `0.2439` | `4 / 9 / 1` |
| **Traffic ($n=24$)** | `Latent NEI - Cascade KG` (native) | `+0.0271 ± 0.0122` | `[+0.0019, +0.0523]` | `0.0364` | `0.0728` | `0.0359` | `14 / 8 / 2` |
| | `Latent NEI - CA-TS` (native) | `+0.0463 ± 0.0170` | `[+0.0111, +0.0815]` | `0.0122` | — | `0.0141` | `14 / 8 / 2` |
| **Pooled 72 DES** | `Latent NEI - Cascade KG` (Anchor SD) | `+0.1280 ± 0.0609` | `[+0.0066, +0.2493]` | `0.0391` | `0.0391` | `0.2624` | `36 / 34 / 2` |
| | `Latent NEI - Cascade KG` (ECKG SD) | `+0.0979 ± 0.0508` | `[-0.0034, +0.1991]` | `0.0580` | `0.0580` | `0.3016` | `36 / 34 / 2` |
| **Pooled All 86** | `Latent NEI - Cascade KG` (Anchor SD) | `+0.0988 ± 0.0520` | `[-0.0047, +0.2022]` | `0.0610` | `0.0610` | `0.4873` | `41 / 42 / 3` |
| | `Latent NEI - CA-TS` (Anchor SD) | `+0.0865 ± 0.0771` | `[-0.0669, +0.2399]` | `0.2655` | — | `0.1957` | `30 / 53 / 3` |

*(Note: On the 24-task external `TandemQueueNv` panel in `table_frontier_and_oracle.tex` Panel B, `Latent NEI` similarly certified `37/48` runs at mean cost `3.2743 ± 0.0832` vs. `3.1932 ± 0.0757` for `Cascade KG`, `+0.0811 [-0.0926, +0.2549]`, `15/8/1`, Holm `p = 0.806`.)*

---

## 4. Archived Evidence on the Domain Split (§7.1 Grounding)

1. **Staffing and Grid**
   - `Latent NEI` shares `Cascade KG`'s warm initial design, source prior, model, proposal configuration, and terminal verifier. In Staffing, `Latent NEI` had lower loss than cold `CA-TS` on all 24 tasks (paired mean `-0.0792`, $p = 4.91\times 10^{-6}$). The archived ratios of mean `Cascade KG` to `Latent NEI` online wall time are **2.85× on Grid** and **3.33× in Staffing**.
   - The archived anchor audit observed zero violations on all 24 Staffing tasks and 14 Grid markets. Across streams, the minimum of the initial candidate pool's maximum modeled Slot-0 pass power was `0.292` on Grid and `0.612` in Staffing. `Cascade KG` caps Stage-B lookahead at 16 contenders and accounts for revisits and Slot-2 pass power. `Latent NEI` uses 32 antithetic joint posterior draws across all 160 candidates and scores objective improvement below the sampled feasible incumbent. In Staffing, Slot-0 deployments were `33/48` for `Cascade KG` and `39/48` for `Latent NEI`, and the task-paired mean loss difference was `-0.0149` ($p = 0.0759$).
   - On Grid, `Latent NEI` certified `26/28` streams and `Cascade KG` certified `25/28`. The all-stream contrast across 14 tasks was `-0.0010` ($p = 0.3289$). Among the 25 streams where both methods certified, the raw stream mean difference was `-0.0007001`. Averaging within each of the 13 represented tasks gave a paired mean of `-0.0005189` (exploratory paired $p = 0.6441$).

2. **Traffic**
   - The archived violation rate of every Traffic status-quo plan exceeded 5% (mean `63.50%`, min `8.45%`, max `97.50%`). On abstention, the operating violation rate is evaluated at the status quo. Mean operating violation across all streams was `31.34%` for `Latent NEI`, `22.63%` for `Cascade KG`, and `12.91%` for `CA-TS`.
   - `score_latent_nei` (`run_rev7_closedloop_study.py`, lines 344–345) counts a draw as feasible when $g^{(m)}(x) \le \Phi^{-1}(0.05)\hat\sigma_{g,\mathrm{UCB}}(x)$. This nominal $p \le 0.05$ threshold mismatches the finite-sample Slot-0 pass power. At $p = 0.05$, $F_{112,1}(p) = 2.21\%$, and 50% pass power occurs at about $p = 0.01494$. The acquisition uses its gate-power fallback when $\max_{x \in \mathcal{C}_n}\mathrm{NEI}(x) \le 10^{-12}$.
   - `Latent NEI` and nominal-threshold `Marginal KG` each certified `30/48` streams. Their mean status-quo losses were `1.1061` and `1.1078`, and their mean operating violation rates were `31.34%` and `31.66%`. `Cascade KG` certified seven streams where `Latent NEI` abstained, and `Latent NEI` certified two streams where `Cascade KG` abstained. The paired mean loss difference was `+0.0271` for `Latent NEI` minus `Cascade KG` (`[+0.0019, +0.0523]`, raw $p = 0.0364$) and `+0.0463` for `Latent NEI` minus `CA-TS` ($p = 0.0122$). `CA-TS` uses cold initialization and direct Slot-0 pass-power weighting. It certified `41/48` streams.
