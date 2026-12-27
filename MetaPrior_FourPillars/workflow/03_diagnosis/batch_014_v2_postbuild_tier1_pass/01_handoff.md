# Paper 4 v2 (`SIVAR-Race`) — Dual-Track Milestone Execution & Diagnostic Handoff (Tier-W Review)

- **Repository**: `https://github.com/erzhu419/KG_op`
- **Active Branch**: `paper4/v2-sivar-race` (frozen v1 fallback tag `paper4-v1-or-ready-20261214` at `62310b4ba4e88292cceeeedd88841d703304b42c` has **0 diff** across all v1 source and manuscript files)
- **Audited Code / Implementation Provenance**:
  - Original full build audited across 3 independent `read-only` Codex `gpt-6.3-astra @ ultra` rounds -> **`VERDICT: PASS (P0=0, P1=0)`** on commit `f04b5d9b` (docs commit `012a0cee`, `132/132` tests passed).
  - Subsequent bit-for-bit equivalent performance optimization of `src/metaprior_ems/{shift.c,simulator.py,data_custodian.py}` verified by `139/139` tests + `72,000` randomized C99 parity shifts + `1,260` adversarial independent Codex audit shifts (`P0=0`) + real NYC cluster benchmark (**`83.2×`** faster `load_staged`: `39.92s -> 0.48s`; **`3.70×`** faster `mutual_aid=True`: `266.7 -> 985.5 shifts/s`; **`95.7×`** faster `mutual_aid=False`: `8.2 -> 788.1 shifts/s`, `EXACT_EQ(loss/fp/drain)=True/True/True`).
- **Strict Custody Status**:
  - Track 1 EMS `2023` dev and `2024` confirmation: **100% UNTOUCHED / SEALED** (blocked at G0).
  - Track 2 Hedging `2018-2025` confirmation (32 origins): **100% UNTOUCHED / SEALED** (development stopped cleanly at `futility16`, `dev80` NOT launched).
  - Frozen v1 `MMLIB100` (390 confirmation templates): **100% UNTOUCHED / SEALED**.

---

## 1. Executive Summary of Dual-Track Empirical Results

We executed the exact P0.1–P0.6 pre-build contract from your `Paper4_V2_Prebuild_Ruling.md` on real public data across **both** tracks on our Linux CPU cluster (`node001–node006`). Neither track passed under the initial v2 specification, and the failure modes are **sharply different, cleanly diagnosed, and scientifically illuminating**:

1. **Track 1 (NYC EMS, 2021–2022 FDNY CAD + Pre-2021Q3 LION 21c, 169,015 vehicular arcs)** — **BLOCKED AT G0 (`passed = False`, `recommend_futility = True`)**:
   - All engineering/integrity checks passed (`calls_conserved=True`, `crn_max_abs_diff=0.0`, `weighted_identical=True`, `common_warmup=True`, `prefix_invariant=True`, `distinct_behavior=True`).
   - Demand calibrated tightly (`arrivals` error `3.26%`: `586.6` vs `606.4`; `peak_cooccurrence`: `21.25` vs `21.43`).
   - **Fatal Dual Trap**:
     - At the contracted fleet sizing formula $U = \lceil \bar W / (480 \times 0.75) \rceil = 264$, Q4 2021 held-forward response times exploded (`median = 638.5s` vs `400.0s`, `+59.6%`; `p90 = 2258.7s` vs `681.0s`, `+231.7%`; `p95 = 3204.6s` vs `795.0s`, `+303.1%`) because $\bar W$ omits return/relocation legs and 75% assumed busy fraction pushes NYC daytime utilization to near-saturation. Yet even in that congested regime, 4 spaced 2022 source origins showed only **`+4.02 s`** mean conservative headroom (`+5.72, -1.01, -1.16, +12.51 s`, well below the `15 s` margin -> `recommend_futility = True`), and physical corridor interactions added **zero** Spearman ranking gain over `main_effects` or `rewired` graphs (`CVaR` Spearman `0.69–0.81` vs `0.67–0.78` vs `0.68–0.79`).
     - **Source-only (`2021–2022`) fleet sweep confirms calibration kills headroom**: raising $U$ toward realistic NYC staffing brings Q4 quantiles inside all four G0 tolerances (`<=15%/15%/20%/25%`), **while source headroom over the zero-call `CoverageProxy` incumbent collapses to `~0–1.6 s`** (vs `15 s` margin):

| Fleet $U$ | Q4 `median` (err) | Q4 `p90` (err) | Q4 `p95` (err) | Cal Passes? | 2022 Source Headroom (4 origins, 512-row truth) |
|---:|---:|---:|---:|:---:|---|
| `264` (contract) | `634.6s` (`58.6%`) | `2213.1s` (`225.0%`) | `3146.9s` (`295.8%`) | NO | mean `+9.86s` (`[-3.5, +9.6, -15.4, +48.8]`, official 4096-row `g_minus = +4.02s`) |
| `320` | `438.1s` (`9.5%`) | `985.5s` (`44.7%`) | `1272.9s` (`60.1%`) | NO | mean `+7.24s` (`[+18.6, +5.2, +2.6, +2.6]`) |
| `360` | `406.0s` (`1.5%`) | `842.8s` (`23.8%`) | `1067.8s` (`34.3%`) | NO | mean `+0.72s` (`[-3.0, +2.3, -3.0, +6.5]`) |
| `400` | `394.2s` (`1.4%`) | `793.5s` (`16.5%`) | `996.6s` (`25.4%`) | border | mean `-0.11s` (`[0.0, -1.1, +1.3, -0.6]`) |
| `440` | `389.8s` (`2.6%`) | `777.5s` (`14.2%`) | `973.2s` (`22.4%`) | **YES** | mean **`+1.61s`** (`[+3.3, +1.4, +0.7, +1.0]`) |
| `480` | `387.9s` (`3.0%`) | `770.2s` (`13.1%`) | `963.8s` (`21.2%`) | **YES** | mean **`+0.09s`** (`[+0.5, -0.8, +0.2, +0.4]`) |

     *(Observed Q4 2021 FDNY CAD: `arrivals=606.4`, `median=400.0s`, `p90=681.0s`, `p95=795.0s`.)* Thus calibrated NYC EMS has essentially **zero** headroom above the analytical zero-call coverage proxy.

2. **Track 2 (Kenneth French 49-Industry Dynamic Hedging, 1990–2017 real public data)** — **PASSED G0 (7/7 checks!), STOPPED AT `futility16` (`stop_for_futility = true`)**:
   - **G0 (`t242284`, immutable `f04b5d9b`) PASSED ALL 7 CHECKS**: Hull-White (1998) RiskMetrics ($\lambda=0.94$) constant-horizon causal FHS passed 1998 refinement (`12.00%` vol / `5.53%` MAD) AND untouched 1999–2000 held-forward (`2.14%` vol / `6.00%` MAD across block means `5/10/20`); `max_conservation_error = 6.0e-15`; **conservative headroom `+24.12 bp`** (4× margin); `mean_proxy_overlap = 0.0298`; non-convex winner-change rates `no_bands = 91.7%`, `no_margin = 83.3%`, `no_fees = 33.3%`.
   - **The Track 2 benchmark is genuinely rich**: on real 2011–2017 dev (`futility16`, 16/16 replays complete), strong direct search beats `nominal` decisively — especially in high-volatility regimes (`hi_vol`, 4/28 origins) — while white-box `hist_enum` overfits and loses `-57.03 bp`:
     - `advance_H4/256/cold` (1,792 calls): **`+25.66 bp`** overall (`+123.96 bp` `hi_vol`, `+9.28 bp` `norm_vol`)
     - `advance_H4/256/es-25` (1,792 calls): **`+20.47 bp`** (`+106.59` / `+6.12`)
     - `advance_H4/256/opt_design` (1,792 calls): **`+17.09 bp`** (`+91.01` / `+4.77`)
     - `delayed/256/opt_design` (256 calls): **`+4.87 bp`** (`+52.21` / `-3.02`)
     - `delayed/256/cold` (256 calls): **`+4.77 bp`** (`+83.90` / `-8.42`)
     - `cold_var_only` (256 calls, identical `mu_design` to `SIVAR-Race` but all 78 variance features): **`+4.91 bp`** (`+81.00` / `-7.77`)
   - **Original `SIVAR-Race` failed `futility16`**:
     - `primary/128`: **`-12.03 bp`** vs `nominal` (`hi_vol = +26.31`, `norm_vol = -18.42`)
     - `primary/256`: **`-2.29 bp`** vs `nominal` (`hi_vol = +39.94`, `norm_vol = -9.33`)
     - `G2` contrasts (`primary/256` minus ablation, conservative `g_minus`): vs `random = -0.39 bp`, vs `cold = -7.59 bp`, vs `cold_var_only = -7.72 bp`, vs `duel96 = -4.34 bp`, vs `no_protection = +41.48 bp`, vs `one_shot = +45.43 bp`.
     - Pre-duel nominee quality (`within(nom) - within(nominee)`): `primary/256 = -50.70 bp` vs `random = -46.84 bp` vs `cold_var_only = -1.68 bp` vs `delayed/256/cold = +3.73 bp` vs `delayed/256/opt_design = +4.90 bp`.

---

## 2. Four Exact Root Causes Diagnosed on Track 2 (Verified Strictly on Source-Only `1999–2010` Data)

1. **Root Cause 1 — Uncentered Non-CRN `split_half_projection` Has SNR ≈ 0.014 on Track 2**:
   - Across 16 dev replays (`64` slots across `78` features), `primary` picked **`45` unique features** (max count `3/16`), identical to uniform noise (`G2/random = -0.39 bp`).
   - Source-only (`1999–2010`) truth check: true feature–variance and feature–CVaR structure IS strong (`share_01` $r^2=0.520$, `market_beta` $r^2=0.507$, `share_07` $r^2=0.502$, `concentration` $r^2=0.474$), **but** the across-policy CV of true variance is only `std(V)/mean(V) = 0.118`, while `buy_archive` uses independent non-CRN 8-path draws per site (`~100%` sampling CV of $s^2$) AND uncentered `z = sum(phi * v)/sum(v) = bar_phi + O(0.12)` lets the constant baseline variance $V_0 \bar\phi$ drown the 12% signal!
   - Source-only stability across 8 replays (`32` slots, same 6,144 calls):
     - Current non-CRN uncentered: `27` unique features (noise)
     - Within-half CRN (Half A shares 8 keys, Half B shares 8 disjoint keys) uncentered: `28` unique (still swamped by $V_0 \bar\phi$)
     - Within-half CRN centered variance `(v - mean)/mean`: `16` unique (`expected_turnover` 5/8, `share_01` 5/8)
     - Within-half CRN centered CVaR residual `(CVaR - proxy)`: **`7` unique** (`market_beta` **8/8**, `concentration` **8/8**, `share_01` **7/8**).

2. **Root Cause 2 — 4-Path Common-Market-Factor Distortion of Online `mu` Regression**:
   - Regressing raw 4-path mean `y.mean(1)` on `[proxy, expected_turnover, market_beta]` fits the realized 4-path market shock $\bar R_4$ (SD $\sim 400$ bp, 20× larger than true cross-policy mean differences). On bull-market 4-path draws, Stage 1 nominates high-beta unhedged `space_filling` policies (`-50.70 bp` worse true CVaR than `nominal`). Note: `var <= 0` clamping occurred `0.0%` of the time on source; the damage was purely raw `mu` regression.

3. **Root Cause 3 — Strictly Source-Only (`1999–2010`) 3-Fold OOF Proof of Fixable Gain vs. Hard Economic Horizon Limit**:
   - On 3-fold chronological OOF across all 24 source origins (`1999–2010`, 6 `hi_vol` / 18 `norm_vol`, zero dev/conf touch):
     - `current_SIVAR`: `-12.30 bp` (`B=128`), `-8.32 bp` (`B=256`) — faithfully reproduces the exact dev failure mode!
     - `delayed_cold (p=78)`: `-1.94 bp` (`B=128`), `+2.58 bp` (`B=256`)
     - `delayed_es-25`: `-2.48 bp` (`B=128`), `+9.63 bp` (`B=256`)
     - `delayed_opt_design`: `-13.22 bp` (`B=128`), `-12.38 bp` (`B=256`)
     - **`B1_resid_cvar`** (within-half CRN centered CVaR-residual archive + `proxy + ridge(S, cvar_4 - proxy)`): **`+2.25 bp`** (`B=128`, `norm_vol = -1.79 bp`) and **`+12.07 bp`** (`B=256`, `hi_vol = +55.51`, `norm_vol = -2.41`), beating `delayed_cold` (`+9.5 bp` at `B=256`), `delayed_es-25` (`+2.4 bp`), `delayed_opt_design` (`+24.5 bp`), and `B5_resid_cvar(RANDOM)` (`+2.13 bp` -> **`+9.9 bp` true support transfer gain!!**).
   - **HOWEVER — Hard Economic Horizon Reality at `H_0 = 4`**: At $H_0 = 4$, advance direct search gets `1,664` (`B=128`, 13×) and `1,792` (`B=256`, 7×) calls per quarter and already achieves **`+25.66 bp`** on dev (essentially saturating G0's `+24.12 bp` headroom!). No 256-call method can beat `+25.66 bp` by `+5 bp` (`+30.7 bp`) when menu headroom is `~25–30 bp`! Thus on Track 2 Finance, archive transfer can plausibly beat direct at **delayed / long-horizon ($H \ge 64$)**, NOT at **$H_0 = 4$**.

4. **Root Cause 4 — Clock Canary Setup Bug (`99.1%–100.0%` Timeout on `timed_primary`)**:
   - `source_canary` timed zero-overhead `IncumbentNeighborDuel` (`~1.5 ms` online + `34 ms` `build_menu` -> `cap = 35.64 / 39.36 ms` on warm `node001`), whereas sharded `setup_seconds` alone averaged `34.61 ms` (`p95 = 45.06 ms`) and `SIVARRace` needs `6.09 / 10.75 ms` online -> 99.1%–100% timeouts on `timed_primary` and 100% timeouts on `timed_delayed/256/*`.

---

## 3. Specific Questions for Your Editorial & Methodological Adjudication

We are pausing before touching any code or launching any further real-data runs. Please give a crisp, honest, constructive ruling (in **English**) addressing:

1. **Track 1 NYC EMS Disposition**: Given that `U=264` fails Q4 calibration by `+303%` with only `+4.0 s` headroom AND calibrated `U=360..480` drives headroom to `~0 s` (`-0.11 s` at `U=400`), do you agree Track 1 NYC EMS under this staffing/dispatch model is **genuinely refuted at G0** (zero headroom over the analytical proxy) and should be **closed/retired** rather than artificially handicapped?
2. **Track 2 Hedging Disposition & Potential v2.1 Upgrade**: Our 3-fold source-only OOF shows `B1_resid_cvar` (CRN-halves centered CVaR-residual archive + proxy-anchored residual CVaR Stage-1) flips `-12.3 / -8.3 bp` to **`+2.25 / +12.07 bp`** and beats `delayed_cold`, `delayed_es-25`, `delayed_opt_design`, and `RANDOM` support (`+9.9 bp` at `B=256`), while `H_0 = 4` advance direct (`1,792` calls -> `+25.66 bp`) is mathematically unbeatable at $B_t=256$.
   - **Question 2A**: Is a **v2.1 Track 2 upgrade** (adopting within-half CRN centered residual-CVaR decoding, proxy-anchored residual Stage-1, fixing the `source_canary` online clock cap, AND/OR transferring a stronger low-rank/ridge residual prior instead of only 4 hard coordinates!) worth pursuing — and under what honest economic contract (e.g., delayed-access / multi-portfolio `H >= 64` vs honest `H = 4` crossover boundary)? Note that since `futility16` has already looked at 2011–2017 dev once, would a v2.1 algorithm design tested cleanly on source -> re-evaluated on dev -> sealed single run on untouched `2018–2025` confirmation (32 origins) remain 100% statistically valid for *Operations Research*?
   - **Question 2B**: Or can we identify a **clean, high-headroom real-data-calibrated Track 1 replacement** (e.g., non-convex multi-echelon lost-sales inventory / capacitated network recourse where zero-call proxies genuinely miss `> 15%` tail risk AND `H_0 = 64` is operationally natural)?
3. **Stop-Loss Comparison vs. Frozen v1 Fallback (`paper4-v1-or-ready-20261214`, `62310b4b`)**:
   - Please propose **≥ 2 concrete next-step paths** (e.g., **Path 1**: v2.1 algorithmic upgrade on Track 2 + optional clean Track 1 replacement; **Path 2**: honest stop-loss returning to frozen v1 `62310b4b` — which already passed R3 `Ready to submit` — optionally citing our operational G0/futility boundary as further validation of Theorem 3's economic acquisition crossover!) and state clearly which path has the **highest probability of *Operations Research* acceptance** without data dredging or scope bloat.
