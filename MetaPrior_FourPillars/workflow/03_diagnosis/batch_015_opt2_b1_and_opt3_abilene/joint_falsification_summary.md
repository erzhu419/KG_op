# Batch 015 — Joint Exploratory Falsification Summary: Option 2 (Hedging `B1`) & Option 3 (`SNDlib Abilene`)

- **Branch**: `paper4/v2-exploratory-b1-and-abilene` (branched from stopped registered v2 `ed986c408ca9e6a12ed58557eab22510f9f94c27`).
- **Frozen v1 Custody**: Tag `paper4-v1-or-ready-20261214` at `62310b4ba4e88292cceeeedd88841d703304b42c` on `paper4/four-meta-priors` — **0 bytes diff** across `src/metaprior_var`, `src/metaprior_mmlib`, `src/metaprior_study3`, and `paper/`.
- **Sealed Splits (100% Untouched)**: `MMLIB100` (390 templates), `2023/2024` NYC EMS (96 confirmation origins), `2018–2025` Hedging (32 confirmation origins), `>= 2004-06-15` SNDlib Abilene reserve.
- **Combined Decision**: **RETIRE BOTH Option 2 (`B1`) AND Option 3 (`SNDlib Abilene`) immediately.** Proceed with **Option 1**: submit untouched frozen v1 (`paper4-v1-or-ready-20261214`, `62310b4b`) to *Operations Research*.

---

## 1. Option 2 — Hedging Strictly Source-Only `B1` 40-Replay Falsification Screen

- **Ledger**: `b1_source_screen_summary.json` (`SHA-256: f79700981d70d37d924e02606b2d65cbc53b08c7f481387f62cd4ef7d22f5464`, `run_id: 16c7b20b4ada8491...`).
- **Execution**: 40 paired whole-calendar replays on `1999–2010` source data (`8/12/16/20 -> next 4` expanding blocks = 16 forward origins `2003–2010`, 23 matched arms at `z=0`, dual 4,096-path truth panels = 76,054,528 truth calls, `100.0%` pre-duel nominee coverage) run on `node001–node005` (`t242512, t242514–t242517, t242521`). `14/14` unit tests pass.
- **Hurdle Verdict**: **ALL THREE FAILED** (`cleared_delayed_6p25 = false`, `cleared_H64_5p00 = false`, `cleared_H4_5p00 = false`).

### Key Arm Performance (vs. `nominal`, in bp)

| Arm | Online Calls | Archive Calls | `g_minus` (all) | `g_ord` (all) | `g_minus` (high_vol, 7/16) | `g_minus` (normal_vol, 9/16) |
|---|---:|---:|---:|---:|---:|---:|
| **`filtered_moment_proxy` (0-sim)** | **0** | **0** | **`+19.64`** | **`+21.13`** | `+34.87` | **`+7.79`** |
| `advance_H4_cold` | 1,792 | 0 | `+33.69` | `+34.36` | `+77.20` | `-0.15` |
| `vg_delayed_cold` | 112 | 0 | `+17.35` | `+17.88` | `+39.67` | `0.00` |
| `vg_b1_resid_cvar` | 112 | 5,120 | `+17.33` | `+17.93` | `+39.62` | `0.00` |
| `vg_delayed_es25` | 112 | 0 | `+15.95` | `+16.49` | `+36.45` | `0.00` |
| `vg_b1_full_cold_resid` | 112 | 0 | `+15.72` | `+16.35` | `+35.94` | `0.00` |
| **`b1_resid_cvar` (primary)** | **256** | **5,120** | **`+15.69`** | **`+16.51`** | `+39.62` | `-2.92` |
| `delayed_es25` | 256 | 0 | `+14.37` | `+15.06` | `+36.45` | `-2.79` |
| `delayed_cold` | 256 | 0 | `+14.10` | `+14.79` | `+39.67` | `-5.79` |
| `b1_proxy_only_sup` (0-archive) | 256 | 0 | `+13.62` | `+14.37` | `+36.45` | `-4.13` |
| `b1_full_cold_resid` (0-archive) | 256 | 0 | `+13.18` | `+13.92` | `+35.94` | `-4.53` |
| `b1_lowrank_public` | 256 | 0 | `-2.32` | `-1.57` | `+2.55` | `-6.11` |
| `b1_random_sup` (matched `z=0`) | 256 | 0 | `-4.35` | `-3.67` | `-1.05` | `-6.92` |
| `hist_winner_transfer` | 256 | 5,120 | `-6.73` | `-6.02` | `-9.85` | `-4.29` |

### Key Paired Contrasts (`primary - control`, conservative `g_minus`, 40 paired replays)

| Contrast | Mean (bp) | 97.5% Student LCL (bp) | Hurdle | Outcome |
|---|---:|---:|---:|---|
| `b1_resid_cvar - filtered_moment_proxy` | **`-6.09`** | `-10.11` | `> 0` | **FAIL (0-sim proxy wins)** |
| `b1_resid_cvar - delayed_es25` | `+0.43` | `-5.77` | `> +6.25` | **FAIL** |
| `b1_resid_cvar - delayed_cold` | `+0.71` | `-4.24` | `> +6.25` | **FAIL** |
| `b1_resid_cvar - vg_delayed_cold` | **`-2.32`** | `-7.14` | `> +6.25` | **FAIL** |
| `b1_resid_cvar - vg_delayed_es25` | **`-0.95`** | `-7.15` | `> +6.25` | **FAIL** |
| `b1_resid_cvar - advance_H64_cold` | `+0.38` | `-6.02` | `> +5.00` | **FAIL** |
| `b1_resid_cvar - advance_H4_cold` | **`-18.94`** | `-24.01` | `> +5.00` | **FAIL** |
| `b1_resid_cvar - b1_proxy_only_sup` | `+1.22` | `-3.30` | `> 0` (attrib) | **Null (LCL < 0)** |
| `b1_resid_cvar - b1_full_cold_resid` | `+1.62` | `-3.20` | `> 0` (attrib) | **Null (LCL < 0)** |
| `vg_b1_resid_cvar - vg_delayed_cold` | **`-0.68`** | `-5.27` | symmetric `vg` | **FAIL** |
| `vg_b1_resid_cvar - vg_delayed_es25` | `+0.69` | `-5.36` | symmetric `vg` | **Null (LCL < 0)** |
| `vg_b1_resid_cvar - vg_b1_full_cold_resid` | `+0.87` | `-3.94` | symmetric `vg` | **Null (LCL < 0)** |

**Diagnostic Takeaway**: While `b1_resid_cvar` clearly outperforms misspecified sparse/transfer controls (`b1_random_sup +19.11 bp`, `b1_lowrank_public +17.06 bp`, `hist_winner_transfer +21.50 bp`) and produces positive pre-duel nominee quality (`+1.22 bp` ungated / `+38.56 bp` under `vg`), (i) the **0-simulation** `filtered_moment_proxy` beats every `B_t=256` simulator arm (`+19.64 bp` vs `+15.69/+17.33 bp`), (ii) paid-archive support learning provides no statistically significant edge over zero-archive `b1_proxy_only_sup` (`+1.22 bp`, LCL `-3.30 bp`, whose support is deterministic `Jaccard=1.0` on `{concentration, market_beta, share_01, share_04/07}`) or `b1_full_cold_resid` (`+1.62 bp`, LCL `-3.20 bp`), and (iii) under matched causal volatility gating, `vg_delayed_cold` (`+17.35 bp`) matches/beats `vg_b1_resid_cvar` (`+17.33 bp`). **Retire `B1` cleanly.**

---

## 2. Option 3 — `SNDlib Abilene` Pre-Build Zero-Simulator Cut/LP & Unsplittable Ceiling Audit

- **Ledger**: `abilene_ceiling_report.json` (`SHA-256: a62cc6a71710f0bd1166264960bb722707b9063ca1f258e4cc929c9ba915187b`).
- **Data Custody & Exactness**: Official 2004 `SNDlib Abilene` (`abilene.txt` topology only, `DEMANDS` ignored; 48,096 XML 5-min matrices; all 4 documented outage gaps verified and never bridged; strictly `< 2004-06-15` source = 23,040 matrices / 7,680 15-min epochs / 7,296 eligible epochs with 24h lookback / 113 disjoint 16-hour blocks; `>= 2004-06-15` sealed). `19/19` unit tests pass; source-aggregated MCF LP matches full 132-OD LP to `5.6e-17`.
- **Verdict**: **RETIRE ABILENE BEFORE BUILDING A SIMULATOR.**

### Why the `42.7%` Splittable LP Gap Is a Mirage (Double Knockout)

1. **Unsplittable Routing (Single Path per OD) — Hard Mathematical Ceiling `2.67%` (Directed) / `7.55%` (Undirected)**:
   - Top-5% tail epochs (`365` epochs) are dominated by single-OD elephant flows (`CHINng -> LOSAng` up to `6,443.5 MBit/s`).
   - Because any unsplittable policy must route every OD intact onto a single link of capacity at most `9,920 MBit/s`, the exact clairvoyant unsplittable lower bound
     $$L_{\mathrm{unsplit}}(e) = \max\!\left\{L_{\mathrm{LP\text{-}const}}(e),\; \frac{\max_{k,s,t} D_{e,k,s,t}}{9920}\right\}$$
     yields `CVaR_0.95(L_unsplit) = 0.5267024041` (independently verified to `0.000e+00` absolute error).
   - Best causal zero-simulation unsplittable proxy (`causal_trailing_cvar_greedy_chg16`) achieves `0.541141` (directed) / `0.569770` (undirected).
   - **Omniscient unsplittable oracle headroom**: **`2.67%`** (directed, 95% block-bootstrap UCL **`3.53%`**) and **`7.55%`** (undirected, 95% UCL **`9.05%`**) — far below the `15%` gate.
   - **Actual held-forward feasible policy (`56 -> 57` 16h blocks)**: **`-0.22%`** (directed) and **`-0.89%`** (undirected) -> **FAIL**.

2. **Splittable Routing (ECMP / Multi-Path) — Static Zero-Data Topology Split Already Cuts Headroom to `9.00%` / `11.63%`**:
   - Even a completely **static, zero-data, zero-simulation** 50/50 split across 2 edge-disjoint `9920`-only paths (`110/132` ODs have $\ge 2$ edge-disjoint `9920` paths; independent verification) immediately drops `CVaR_0.95` to `0.340642` (directed) / `0.401387` (undirected).
   - Against the omniscient clairvoyant LP lower bound (`0.310001` directed / `0.354703` undirected), the remaining omniscient LP headroom is only **`9.00%` (directed)** and **`11.63%` (undirected)** — already well below `15%` before using a single causal past traffic matrix or LP solver!

| Model | Best Unsplittable Causal Proxy `CVaR_0.95` | `L_unsplit` Oracle Bound | **Unsplittable Ceiling (95% UCL)** | Held-Forward Feasible Gain | Static 0-Data 2-Path Split `CVaR_0.95` | `L_LP_const` Oracle Bound | **Splittable Ceiling vs Static 2-Path** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Directed (primary)** | `0.54114` | `0.52670` | **`2.67%` (`3.53%`)** | `-0.22%` (FAIL) | `0.34064` | `0.31000` | **`9.00%`** (< 15%) |
| **Undirected (sens.)** | `0.56977` | `0.52677` | **`7.55%` (`9.05%`)** | `-0.89%` (FAIL) | `0.40139` | `0.35470` | **`11.63%`** (< 15%) |

---

## 3. Final Strategic Disposition

- All three real-data v2 upgrade candidates (NYC EMS, Kenneth French Hedging v2 + `B1`, and `SNDlib Abilene`) have been cleanly and quantitatively falsified on source data alone without touching any sealed confirmation split.
- **Recommended Action (Option 1)**: Proceed immediately to *Operations Research* submission with the untouched, audited frozen v1 manuscript and artifact bundle at tag **`paper4-v1-or-ready-20261214`** (`62310b4ba4e88292cceeeedd88841d703304b42c` on branch `paper4/four-meta-priors`).
