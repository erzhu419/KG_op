# Option C Study 2 Confirmation v2.1.1 — Sealed Results Packet & *Operations Research* Integration Review

- **Repository / Branch / Sealed Commit**: `https://github.com/erzhu419/KG_op` | branch `paper2/bidirectional-meta-pruner` | commit **`8213988ae8c20d755f796c93e7ac08709f004e63`** (execution commit `3cd31bd80f07a1144f07a797428b16f0d4edc148`)
- **Sealed Study 1 Baseline**: Permanently untouched (`11,520` CFLP Phase 1B runs + `48` Round-9 instances from `main_round2.pdf`).
- **Sealed Study 2 Mirror**: All `2,131` NFS files (ledger, 229 receipts, 288 Stage-3 blocks, Stage 1/1B/2/2C artifacts, gate & summaries) mirrored locally and verified byte-for-byte via `study2_confirmation_v2p1_SHA256SUMS.txt` (`sha256sum -c` 100% pass).

---

## 1. Execution Provenance, Transparent Disclosures & Codex Local Audit (`p0=0, p1=0`)

1. **Pre-Target Operational Addendum v2.1.1 (Strictly Before Any Target Solved; `targets_untouched_before_lock = true`)**:
   - After completing `180/180` `MMCN_P1` and `156/180` `MCNF_B` pre-gate calibration items (`0` targets touched, `0` failed admissions), cumulative paid allocation reached `28.0955 h` by `stage2d-finalize` (actually `0.0045 h` *under* the original `28.10 h` threshold!). Prior to the last 24 MCNF items, with explicit user approval, we tightened ONLY non-scientific operational padding constants in `run_optionc_study2_confirmation.py` (`+5 s -> +2 s`, startup `0.15/0.50 h -> 0.02/0.05 h`, Tier-B full-timeout reserve `31.90 h -> 30.38 h`, pre-gate ceiling `28.10 h -> 29.62 h`). **`HARD_CAP_PAID_CORE_HOURS = 60.0 h`**, all `7` scientific `src/` modules, all frozen seeds/arms/hypotheses/time limits (`150 s / 30 s`), and `100%` 3-archive pre-gate completeness remained strictly unchanged.
2. **Pre-Target Cohort Lock (`gate_id = e90aff5dfe5545c38f2aa09713b711d0`)**:
   - Authorized **`AUTHORIZED_BALANCED_TIER_B_2_ARCHIVES`** (`2` independent archives × `72` fresh targets × `10` arms × `2` families = **`2,880` controlled runs**; canonical target indices `360..431` preserved without renumbering).
3. **Single Evicted Stage-3 Shard Reconciliation (Fail-Closed Ledger Proof in Action)**:
   - Shard `mcnf_b stage3-eval [32:40]` (`t227717`) was evicted by cluster RAM-headroom protection on `node002` after 7/8 blocks (`~0.55 h` elapsed). The exclusive-locked ledger blocked silent auto-retry (`RuntimeError: overlaps existing active admission`). We explicitly reconciled it via `reconcile-admission` retaining its full conservative reservation **`0.6739 h`**, then ran a clean `w=4` retry (`s3_mcnf_b_032_040_r2`) settling `ok` so all `288/288` blocks originate from `ok` settled admissions with the locked `gate_id`.
4. **Final Compute Accounting**:
   - **Total Paid Allocated**: **`44.9260 h`** (`<= 60.0 h` hard cap, **`15.07 h` below cap**; `hard_cap_satisfied: true`; `item_wall_sum = 35.3248 h`; all `229` ledger admissions settled, `active = {}`, `0` missing receipts).
5. **Codex Local `read-only` Verification (`reviews/20261201_study2_confirmation_codex_audit.md`)**:
   - **`p0_count = 0`, `p1_count = 0`** confirmed defects across all `2,131` files, `229` admissions, `288` raw blocks, and `527` JSONs (zero NaN/Inf).
   - Independent from-scratch recomputation from raw `block_*.json` matched reported endpoints/aggregates/floors/Clopper–Pearson CIs to **`0.0`**, `t`-stats to **`3.55e-15`**, and `p`-values to **`8.33e-16`**.
   - Codex flagged two audit-scope boundaries (stored block summaries rather than full raw callback streams, and break-even not emitted directly by runner — now separately audited per archive in `experiments/optionc_study2_breakeven_audit.json`) plus clear manuscript guardrails (target-cluster `n=48` unit, approximate `t` vs distribution-free conformal bounds, `0/96` BAD ≠ zero risk).

---

## 2. Primary Confirmatory Results: Global 4-Hypothesis Holm Family (`FWER = 0.05`, `n = 48` ID Targets/Family)

**ALL FOUR (`4/4`) prespecified primary hypotheses reject** under BOTH the primary one-sided paired/Welch $t$-tests AND the 10,000-resample target-level bootstrap sensitivity analysis:

| Hypothesis | Contrast (Exact Prespecified Margin & IUT Components) | Raw IUT `max p` ($t$) | Holm-Adj $p$ ($t$) | Bootstrap Holm $p$ | Verdict |
|---|---|---:|---:|---:|---|
| **`H_III_1`** | `MMCN_P1` ($m=25\%$): `OptSet-Coord-EB` (`7.74 s`) vs `Cold-Start` (`20.96 s`, `-63.1%`), `Nearest-Context` (`19.12 s`, `-59.5%`), `OptSet-LPThresh` (`20.97 s`, `-63.1%`) | `5.58e-12` | **`1.12e-11`** | `0.0004` | **REJECT** |
| **`H_III_2`** | `MMCN_P1` ($m=25\%$ on `Y_primary` + lower capped discovery expectation): `OptSet-Coord-EB` (`7.74 s`, $T_{\mathrm{disc}}^{L}=2.71\,$s) vs `CS-Cold` (`21.23 s`, $T_{\mathrm{disc}}^{U}=8.91\,$s, `-69.6%`) AND `CS-WarmLocPred` (`19.00 s`, $T_{\mathrm{disc}}^{U}=8.30\,$s, `-67.4%`) | `1.39e-07` | **`1.39e-07`** | `0.0004` | **REJECT** |
| **`H_III_3`** | `MMCN_P1` Zero-Arc-ID Equivariance ($m=25\%$): `OptSet-Coord-Equiv` (`6.90 s`) vs `Cold` (`-67.1%`), `NN` (`-63.9%`), `OptSet-LPThresh` (`-67.1%`), `CS-WarmLocPred` (`-63.7%`) | `1.65e-12` | **`4.95e-12`** | `0.0004` | **REJECT** |
| **`H_cross`** | **Profile III (`MMCN_P1`) vs Profile II (`MCNF_B`) Interaction** (`48` vs `48` targets): within-target saving of `OptSet-Coord-EB` over `CS-WarmLocPred` (`+11.25 s` vs `-2.56 s`, $\Delta = 13.82\,$s, $t=12.95$) AND `Nearest-Context` (`+11.37 s` vs `-3.40 s`, $\Delta = 14.77\,$s, $t=12.73$) | `6.68e-21` | **`2.67e-20`** | `0.0004` | **REJECT (True Sign Reversal!)** |

### Prespecified Secondary / Mechanistic Contrasts (`n = 48` ID Targets)
1. **Theorem 2(b) Set-Level Oracle vs. Matched Single-Witness (`MMCN_P1`, sharing identical frozen 3-seed `ens_eb`)**:
   - **`OptSet-Coord-EB` (`7.74 s`, `68.9` arcs fixed, `0/96` BAD)** vs **`Witness-Coord-EB` (`12.59 s`, `46.8` arcs fixed, `0/96` BAD)**: saves **`4.85 s` (`-38.5%`)**, $t = 7.92$, **$p = 1.65 \times 10^{-10}$**, 95% bootstrap CI `[3.71 s, 6.06 s]`!
   - Stage-2D calibration confirms `OptSet` strictly tightened thresholds on ALL 3 archives (`gamma_witness = 5.32 / 6.20 / 4.42` $\to$ `gamma_optset_eb = 3.30 / 5.80 / 3.80`), with probes strictly beating single witnesses on `30–33/60` calibration tasks/archive!
2. **`OptSet-Coord-EB` (`7.74 s`, `0/96` BAD) vs Uncalibrated `LP-Thresh-1e-4` (`8.27 s`, `12/96 = 12.5%` BAD)**:
   - Speed difference not significant (`+0.53 s`, $p = 0.346$), while `LP-Thresh-1e-4` **violates the 5% risk contract on BOTH archives** (`6/48` BAD each, 95% CP CI `[0.047, 0.252]`), and calibrated `OptSet-LPThresh` (with symmetric verified-witness fallback) falls back to full domain (`theta = -1.0`, `20.97 s`, `0` unresolved calibration timeouts — 100% proven-excluded!).
3. **Profile II (`MCNF_B`, Loose LP `12.08%`, High Binary Uncertainty OOF acc `76.6–80.5%`) — Honest Sign Reversal**:
   - `CS-WarmLocPred` (`23.91 s`, `64.6%` GOOD, `0/96` BAD) beats `OptSet-Coord-EB` (`26.48 s`, `38.5%` GOOD, `0/96` BAD) by **`+2.56 s`** ($t = 4.22, p = 5.57 \times 10^{-5}$).
   - `Nearest-Context` (`23.08 s`, `61.5%` GOOD, `0/96` BAD) beats `OptSet-Coord-EB` by **`+3.40 s`** ($t = 5.72, p = 3.56 \times 10^{-7}$).
   - Mechanism: conformal calibration honestly refuses aggressive fixing (`2.4/60` arcs fixed, `0/96` BAD), so restricted solving pays the stricter tolerance $\varepsilon_R = 1/102 \approx 0.98\%$ without enough binary reduction to offset it!

---

## 3. Complete 10-Arm ID & OOD Performance + Safety Summary (All 6 Splits, 288 Blocks)

### Study 2B: `MMCN_P1` (Profile III, Consolidation Backbone)
| Arm | ID `Y_prim` (s) | ID `Good30` | ID `Bad` (`a0 / a1`) | ID `T_dU` / `Thm4F` | ID `Fix` | OOD-A `corridor_surge` (`Y_prim`, `Good`, `Bad`) | OOD-B `cost_shift` (`Y_prim`, `Good`, `Bad`) |
|---|---:|---:|---|---:|---:|---|---|
| `Cold-Start` | `20.96` | `66.7%` | `0 / 0` | `8.58 / 7.11` | `-` | `18.56 s`, `70.8%`, `0/24` | `6.01 s`, `100.0%`, `0/24` |
| `Nearest-Context` | `19.12` | `71.9%` | `0 / 0` | `7.56 / 6.06` | `-` | `18.60 s`, `70.8%`, `0/24` | `5.73 s`, `100.0%`, `0/24` |
| `LP-Thresh-1e-4` | `8.27` | `87.5%` | **`6 / 6` (`12.5%`)** | `5.31 / 3.81` | `73.9` | `4.78 s`, `100.0%`, `0/24` | `3.94 s`, `100.0%`, `0/24` |
| `OptSet-LPThresh` | `20.97` | `66.7%` | `0 / 0` | `8.58 / 7.11` | `0.0` | `18.60 s`, `70.8%`, `0/24` | `6.00 s`, `100.0%`, `0/24` |
| `CS-Cold` | `21.23` | `66.7%` | `0 / 0` | `8.91 / 7.44` | `-` | `18.85 s`, `70.8%`, `0/24` | `6.21 s`, `100.0%`, `0/24` |
| `CS-WarmLocPred` | `19.00` | `75.0%` | `0 / 0` | `8.30 / 6.80` | `-` | `17.77 s`, `79.2%`, `0/24` | `6.08 s`, `100.0%`, `0/24` |
| `Witness-Coord-EB` | `12.59` | `92.7%` | `0 / 0` | `4.23 / 3.21` | `46.8` | `16.72 s`, `79.2%`, `0/24` | `5.42 s`, `100.0%`, `0/24` |
| **`OptSet-Coord-Equiv`** | **`6.90`** | `97.9%` | `2 / 0` (`2.1%`) | `2.87 / 1.92` | `73.8` | **`9.60 s`, `100.0%`, `0/24`** | `5.65 s`, `95.8%`, `1/24` |
| **`OptSet-Coord-EB`** | **`7.74`** | **`99.0%`** | **`0 / 0` (`0.0%`)** | **`2.70 / 2.10`** | `68.9` | `10.57 s`, `87.5%`, `2/24` | `5.86 s`, `95.8%`, `1/24` |
| **`OptSet-Coord-EB+B0`** | `12.59` | **`99.0%`** | **`0 / 0` (`0.0%`)** | `7.52 / 6.67` | `-` | `15.53 s`, `87.5%`, **`0/24`** (`8%` OOD trig) | `7.29 s`, **`100.0%`, `0/24`** |

- **Theorem 3 Dual Mechanism Observed on Exact Shifted Failures**: `OptSet-Coord-EB+B0` achieved **`0/288` BAD across ALL 6 splits of BOTH families**: on `MMCN_P1` `corridor_surge` blocks `55, 56` (`OptSet-Coord-EB` BAD), `B0` fired its causal OOD trigger (`ood_triggered = true`, no false certificate); on `cost_shift` block `64` (`OptSet-Coord-EB` BAD), `B0`'s 5 s full-domain phase certified `GOOD` deterministically at `4.020 s` before localization ran!

### Study 2A: `MCNF_B` (Profile II, Loose LP `12.08%`, High Binary Uncertainty)
| Arm | ID `Y_prim` (s) | ID `Good30` | ID `Bad / Amb` | ID `T_dU` / `Thm4F` | ID `Fix` | OOD-A `demand_shift` (`Y_prim`, `Good`, `Bad`) | OOD-B `cost_shift` (`Y_prim`, `Good`, `Bad`) |
|---|---:|---:|---|---:|---:|---|---|
| `Cold-Start` | `23.35` | `56.2%` | `0 / 0` | `11.45 / 9.95` | `-` | `17.37 s`, `75.0%`, `0/24` | `22.38 s`, `66.7%`, `0/24` |
| **`Nearest-Context`** | **`23.08`** | `61.5%` | `0 / 0` | `8.44 / 6.94` | `-` | `17.38 s`, `75.0%`, `0/24` | `20.43 s`, `75.0%`, `0/24` |
| `LP-Thresh-1e-4` | `17.37` | `79.2%` | **`4 / 2`** | `6.94 / 5.44` | `11.4` | `12.47 s`, `100.0%`, `0/24` | `19.70 s`, `66.7%`, **`8/24 (33.3%)`** |
| `OptSet-LPThresh` | `23.34` | `56.2%` | `0 / 0` | `11.45 / 9.95` | `0.0` | `17.37 s`, `75.0%`, `0/24` | `22.43 s`, `66.7%`, `0/24` |
| `CS-Cold` | `23.36` | `55.2%` | `1 / 0` | `11.86 / 10.36` | `-` | `22.36 s`, `41.7%`, **`11/24 (45.8%)`** | `23.39 s`, `62.5%`, `1/24` |
| **`CS-WarmLocPred`** | `23.91` | **`64.6%`** | `0 / 0` | `10.32 / 8.82` | `-` | **`16.02 s`, `83.3%`, `0/24`** | `22.12 s`, `70.8%`, `0/24` |
| `Witness-Coord-EB` | `26.71` | `41.7%` | `0 / 0` | `9.72 / 8.22` | `2.5` | `19.52 s`, `70.8%`, `0/24` | `23.77 s`, `66.7%`, `0/24` |
| `OptSet-Coord-Equiv` | `26.64` | `34.4%` | `0 / 0` | `10.72 / 9.22` | `2.7` | `19.03 s`, `75.0%`, `0/24` | `22.57 s`, `62.5%`, `0/24` |
| `OptSet-Coord-EB` | `26.48` | `38.5%` | `0 / 0` | `10.86 / 9.36` | `2.4` | `18.45 s`, `75.0%`, `0/24` | `23.76 s`, `62.5%`, `0/24` |
| `OptSet-Coord-EB+B0` | `28.72` | `25.0%` | `0 / 0` | `11.47 / 9.97` | `-` | `23.58 s`, `70.8%`, `0/24` | `26.71 s`, `41.7%`, `0/24` |

---

## 4. Exact Per-Archive Break-Even Accounting on `MMCN_P1` (`experiments/optionc_study2_breakeven_audit.json`)

- **Archive 0 (`Y_prim = 5.30 s` vs `11.50 s` Witness / `18.43 s` NN / `20.93 s` Cold)**:
  - `OptSet-Coord-EB`: `C_inc = 284.6 s` (conservative 100% dual-`s2a`: `412.0 s`), `C_full = 4,771.7 s` (`120` refs = `4,487.1 s`).
  - **`N_BE^inc = 18.2` targets vs Cold (`21.7` vs NN)** (`26.4 / 31.4` conservative); **`N_BE^full = 305.5` vs Cold (`363.6` vs NN)**; OptSet probe payback directly over `Witness-Coord-EB`: **`25.4` targets**!
- **Archive 1 (`Y_prim = 10.18 s` vs `13.68 s` Witness / `19.80 s` NN / `20.99 s` Cold)**:
  - `OptSet-Coord-EB`: `C_inc = 320.9 s` (`448.2 s` conservative), `C_full = 5,216.9 s`.
  - **`N_BE^inc = 29.7` targets vs Cold (`33.4` vs NN)** (`41.5 / 46.6` conservative); **`N_BE^full = 482.6` vs Cold (`542.2` vs NN)**; OptSet probe payback directly over `Witness-Coord-EB`: **`55.3` targets**!
- Compare `Witness-Coord-EB` (`N_BE^full = 489.6–701.1` vs Cold / `666.2–852.1` vs NN) and `CS-WarmLocPred` (`N_BE^inc = 1,073–1,985`, `N_BE^full = 2,900–5,539` vs Cold). On `MCNF_B`, negative savings yield `N_BE = ∞` (honestly reported!).

---

## 5. Questions for ChatGPT `6 Pro` Max (Pre-Paper-Integration Sign-Off)

1. **Statistical / Methodological Audit (`p0_count`, `p1_count`)**: Do you spot ANY remaining P0 or P1 vulnerability in the sealed Study 2 Confirmation v2.1.1 results, the v2.1.1 operational-buffer addendum, the `t227717` eviction reconciliation, the `4/4` Holm rejections, or the break-even accounting?
2. **Kill-Argument Closure Check**: Combined with sealed Study 1 (CFLP Profile I, `11,520` runs) and Theorems 2(b), 2(c), 3, 4, does this Three-Profile empirical + theoretical arc cleanly neutralize ALL Round-2 *Operations Research* referee Kill-Arguments (trivial CFLP LP tightness, single-witness degeneracy, Clarke–Stellato comparison, LP-threshold baseline, arc-ID memorization, honest boundary regime)?
3. **Manuscript Architecture ($\le 30$ Pages Main Text Excl. Refs + EC)**: What exact section/table/figure placement and disclosure phrasing do you recommend when integrating Study 2 + Theorems 2(b)/4 into `paper/sections/01–09` to hit Tier-S *Operations Research* acceptance quality (while explicitly observing Codex's framing guardrails)?
