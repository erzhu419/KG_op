# Track 2 (Kenneth French 49-Industry Dynamic Hedging) — `futility16` Forensic Diagnosis

- **Code Commit**: `f04b5d9bc3b6a7bfd28b2b3962d18d90d392203b` (docs HEAD `012a0cee`)
- **Cluster Artifacts**: `/home/zhengliang01/scheduleurm_work/Paper4_V2_SIVAR_Cluster/runs/hedging_f04b5d9b/` (`g0.json` PASS all 7 checks; `futility16.json` complete across 16/16 replays; confirmation split `2018-2025` untouched and sealed)
- **Pre-Registered Futility Verdict**: **`stop_for_futility = true`** (development cleanly halted at `n=16` per protocol; `dev80` NOT launched).

---

## 1. Headline Dev `futility16` Findings (28 Origins, 2011–2017, 16 Replays)

### A. Benchmark Richness Is Confirmed (Not a Flat/Dead Problem)
- Source-only G0 passed all 7 checks (`vol_err = 2.14%`, `mad_err = 6.00%` on untouched 1999–2000 held-forward; conservative headroom `+24.12 bp`; `proxy_overlap = 0.0298`; non-convex winner-change rates `83.3%–91.7%`).
- On real 2011–2017 dev data, **strong direct search achieves massive genuine CVaR improvements over `nominal`**, especially under high-volatility regimes (`hi_vol`, 4 origins) while remaining positive on `norm_vol` (24 origins) at `H=4`:
  - `advance_H4/256/cold` (1,792 calls): **`+25.66 bp`** overall (`+123.96 bp` on `hi_vol`, `+9.28 bp` on `norm_vol`)
  - `advance_H4/256/es-25` (1,792 calls): **`+20.47 bp`** overall (`+106.59 bp` on `hi_vol`, `+6.12 bp` on `norm_vol`)
  - `advance_H4/256/opt_design` (1,792 calls): **`+17.09 bp`** overall (`+91.01 bp` on `hi_vol`, `+4.77 bp` on `norm_vol`)
  - `delayed/256/opt_design` (256 calls): **`+4.87 bp`** overall (`+52.21 bp` on `hi_vol`, `-3.02 bp` on `norm_vol`)
  - `delayed/256/cold` (256 calls): **`+4.77 bp`** overall (`+83.90 bp` on `hi_vol`, `-8.42 bp` on `norm_vol`)
  - `cold_var_only` (256 calls, identical `mu_design` to `SIVAR-Race` but all 78 variance features): **`+4.91 bp`** overall (`+81.00 bp` on `hi_vol`, `-7.77 bp` on `norm_vol`)
  - White-box `timed_advance_H4/256/hist_enum` loses **`-57.03 bp`** vs `nominal` (severe historical overfitting).

### B. Where `SIVAR-Race` Failed (`primary/128` and `primary/256`)
- **Ordinary gain over `nominal`** (`within(nom) - within(arm)`):
  - `primary/128` (128 calls): **`-12.03 bp`** overall (`sd = 12.43`; `hi_vol = +26.31 bp`, `norm_vol = -18.42 bp`, `pick_nom = 65.8%`)
  - `primary/256` (256 calls): **`-2.29 bp`** overall (`sd = 14.13`; `hi_vol = +39.94 bp`, `norm_vol = -9.33 bp`, `pick_nom = 67.6%`)
- **Key G2 Mechanism Contrasts (`primary/256` minus ablation, crossed conservative `g_minus`)**:
  - `primary/256 - random`: **`-0.39 bp`** (`sd = 10.39`) -> zero transfer gain over random 4-feature support.
  - `primary/256 - cold`: **`-7.59 bp`** (`sd = 14.57`) -> loses to cold full-feature screen duel.
  - `primary/256 - cold_var_only`: **`-7.72 bp`** (`sd = 12.27`) -> loses to cold full-variance screen duel with identical `mu_design`.
  - `primary/256 - duel96`: **`-4.34 bp`** (`sd = 9.15`) -> allocating 96 duel rows (instead of 32+64) raises `primary/256` from `-2.29 bp` to `+1.75 bp` (`+57.91 bp` on `hi_vol`).
  - `primary/256 - no_protection`: **`+41.48 bp`** (`sd = 8.70`) and `primary/256 - one_shot`: **`+45.43 bp`** (`sd = 18.54`) -> the protected CRN duel is carrying massive protective value, because the pre-duel nominee is `-50.70 bp` worse than `nominal`!
- **Pre-duel nominee quality** (`within(nom) - within(nominee)`):
  - `primary/256`: **`-50.70 bp`** vs `random`: **`-46.84 bp`** vs `cold_var_only`: **`-1.68 bp`** vs `delayed/256/cold`: **`+3.73 bp`** vs `delayed/256/opt_design`: **`+4.90 bp`**.

---

## 2. Four Mechanistic Root Causes (Verified on Source-Only `2001-2010` Data + Replay Logs)

### Root Cause 1 — Uncentered Non-CRN `split_half_projection` Has Near-Zero SNR on Track 2
- Across 16 dev replays (`16 x 4 = 64` slots across `78` features), `primary` selected **`45` unique features** (max count `3/16`), statistically indistinguishable from uniform random noise (`random`: `-0.39 bp`).
- **Source-only (`2001-2010`) forensic proof**:
  - True across-policy variance structure IS strong (`share_01` $r^2=0.520$, `market_beta` $r^2=0.507$, `share_07` $r^2=0.502$, `share_04` $r^2=0.477$, `concentration` $r^2=0.474$, `expected_turnover` $r^2=0.448$).
  - However, across policies the true coefficient of variation of variance is only `std(V)/mean(V) = 0.1182` (`11.8%`), while `buy_archive` uses independent non-CRN 8-path draws per site (`~80-100%` sampling CV of $s^2$) AND `split_half_projection` does NOT center $v$ (`z = sum(phi * v)/sum(v) = bar_phi + O(0.12)`). Thus the constant baseline variance $V_0 \bar{\phi}_{m,a,j}$ swamps the `11.8%` signal!
  - Source-only stability across 8 replays (`32` slots):
    - Current non-CRN uncentered: `27` unique features (pure noise)
    - CRN-halves uncentered (same 6,144 calls, Half A shares 8 keys, Half B shares 8 disjoint keys): `28` unique features (still swamped by uncentered $V_0 \bar{\phi}$)
    - CRN-halves centered variance `(v - mean)/mean`: `16` unique features (`expected_turnover` 5/8, `share_01` 5/8, `market_beta` 3/8)
    - CRN-halves centered CVaR residual `(CVaR - proxy)`: **`7` unique features** (`market_beta` **8/8**, `concentration` **8/8**, `share_01` **7/8**).

### Root Cause 2 — 4-Path Common-Factor Distortion of Online `mu` Regression
- In `SIVARRace.select()`, Stage 1 buys only `rows = 4` CRN paths across `n = 8` (`B=128`) or `16` (`B=256`) sites and regresses raw 4-path sample mean `y.mean(1)` on `[proxy, expected_turnover, market_beta]`.
- On a financial book, the 4-path average market shock $\bar{R}_4$ has SD $\sim 400$ bp (20× larger than true cross-policy mean differences!). On bull-market 4-path draws ($\bar{R}_4 > 0$), `mu` regression pushes the nominee toward extreme unhedged high-`market_beta` `space_filling` policies whose true 95%-CVaR is `~100-150 bp` worse than `nominal`!
- Source-only verification (`B=256`, `rows=4`, `var <= 0` clamping occurred `0.0%` of the time): ALL raw `mu + 2*sqrt(var)` single-shot nominees scored `-65` to `-116 bp` vs `nominal`, proving the distortion is driven by the 4-path common factor in `mu` (not negative-variance clamping!).
- Why `cold_var_only` beat `primary/256` after the 32-row challenger race (`-1.68 bp` vs `-50.70 bp` nominee, `+4.91 bp` vs `-2.29 bp` final): with `p=78 >> n=16`, dual ridge on all 78 features + `greedy_design` across all 78 dimensions produced a much more diverse pair `(others[0], others[1])` for the 32-row challenger race, whereas `k=4` produced two nearly collinear bad extreme corners!

### Root Cause 3 — Unpenalized 48/64-Row 95%-CVaR Duel Type-I Error on `norm_vol`
- Every fixed-budget `B=128` and `B=256` method (`primary`, `cold`, `cold_var_only`, `es-25`, `opt_design`) lost `-3 bp` to `-18 bp` on `norm_vol` (`pick_nom = 51%–68%`) while winning `+26 bp` to `+84 bp` on `hi_vol`.
- With `duel_rows = 48` (2.4 tail paths) or `64` (3.2 tail paths), an unpenalized `argmin(cvar(inc), cvar(chal))` has high false-promotion probability on `norm_vol` where true headroom is modest, allowing bad `-100 bp` nominees to slip past the duel. Increasing duel rows (`duel96` -> `+4.04 bp` gain; `advance_H4/256/cold` with ~448 duel rows -> `+9.28 bp` on `norm_vol` and `+123.96 bp` on `hi_vol`) immediately eliminates false promotions!

### Root Cause 4 — Clock Canary Hardware/Setup Misalignment (`99.1%–100.0%` Timeout on `timed_primary`)
- `clock_caps` calibrated on single-origin warm `node001` during G0 were `35.64 ms` (`B=128`) and `39.36 ms` (`B=256`).
- During sharded `futility16` across `node001–node005`, `setup_seconds` (`build_menu` alone) had median **`34.61 ms`** (`p95 = 45.06 ms`), leaving `~1 ms` (`B=128`) and `~4.7 ms` (`B=256`) for `timed_primary` (whose untimed runtime is `6.09 ms` at `B=128` and `10.75 ms` at `B=256`), causing **99.1% (`128`) and 100.0% (`256`)** timeouts on `timed_primary` (and 100% timeouts on `timed_delayed/256/*`).

---

## 3. Strictly Source-Only (`1999-2010`) Counterfactual Attribution (Zero Dev/Confirmation Touch)

To separate fixable algorithmic flaws from structural economics without peeking at `2011-2017` dev or `2018-2025` confirmation, we ran a 3-fold disjoint chronological out-of-fold check across all 24 source origins (`1999-2010`, 6 `hi_vol` / 18 `norm_vol`, 2 replays, 1,024-path truth):

| Method (3-Fold Source-Only OOF, 24 origins) | `B=128` All (hi / norm) | `B=256` All (hi / norm) |
|---|---:|---:|
| `current_SIVAR` (non-CRN uncentered, raw `mu`) | `-12.30` (`+1.80` / `-16.99`) | `-8.32` (`-2.90` / `-10.13`) |
| `SIVAR_random` | `-16.07` (`-28.14` / `-12.05`) | `+3.35` (`+53.68` / `-13.43`) |
| `delayed_cold` (`p=78`) | `-1.94` (`+40.06` / `-15.94`) | `+2.58` (`+51.38` / `-13.69`) |
| `delayed_es-25` | `-2.48` (`+8.95` / `-6.29`) | `+9.63` (`+55.23` / `-5.57`) |
| `delayed_opt_design` | `-13.22` (`-12.79` / `-13.36`) | `-12.38` (`+22.76` / `-24.09`) |
| **`B1_resid_cvar`** (within-half CRN centered CVaR-res archive + `proxy + ridge(S, cvar - proxy)`, `z=0`) | **`+2.25`** (`+14.35` / `-1.79`) | **`+12.07`** (`+55.51` / `-2.41`) |
| `B5_resid_cvar (RANDOM sup, z=0.5)` | `+4.39` (`+30.43` / `-4.30`) | `+2.13` (`+39.55` / `-10.34`) |

### Key Strategic Insight for `6.3 Astra Pro` Milestone Review
1. **Fixable algorithmic gains are real (`+14.5 bp` at `B=128`, `+20.4 bp` at `B=256`)**: Replacing non-CRN uncentered variance projection + raw 4-path `mu` regression with **within-half CRN centered CVaR-residual projection + `proxy`-anchored residual CVaR regression (`B1_resid_cvar`)** reproduces the exact dev failure mode on source (`-12.30/-8.32 bp`) and flips it to **`+2.25 / +12.07 bp`**, beating `delayed_cold`, `delayed_es-25`, `delayed_opt_design`, and `RANDOM` support (`+2.13 bp`) at `B=256`.
2. **Economic horizon reality on Track 2 Finance (`H0 = 4`)**: At `H0 = 4`, advance direct search receives `1,664` (`B=128`, 13×) and `1,792` (`B=256`, 7×) calls per quarter and already captures **`+25.66 bp`** on dev (essentially saturating G0's `+24.12 bp` conservative headroom!). Thus Track 2 Finance at `H0=4` is structurally unlikely to pass the `advance_H4` flagship gate (+5 bp above `+25.7 bp`) — making **Track 1 NYC EMS (`H0=64`, ~790 patients per shift!)** the natural flagship positive-result lead, while Track 2 Finance naturally tests **delayed-access / long-horizon (`H >= 64`) vs short-horizon (`H = 4`) economic crossover**!
