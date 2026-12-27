# Paper 4 v2 (`SIVAR-Race`) — Post-Pilot Plan-Fidelity & Integrity Dossier (Batch 014)

- **Repository**: `https://github.com/erzhu419/KG_op` | **Branch**: `paper4/v2-sivar-race`
- **Frozen v1 Fallback**: `paper4-v1-or-ready-20261214` (`62310b4ba4e88292cceeeedd88841d703304b42c`) — **0 bytes diff** across `src/metaprior_var`, `src/metaprior_mmlib`, `src/metaprior_study3`, and `paper/`.
- **Codex Read-Only Audits**:
  - Build verification (`f04b5d9b`): `workflow/03_diagnosis/batch_013_v2_final_p0_closure/p0_zero_verify_report.md` -> **`VERDICT: PASS (P0=0, P1=0)`** (`132/132` tests pass).
  - EMS bit-for-bit performance optimization (`shift.c`, `simulator.py`, `data_custodian.py`, `test_ems_g0.py`): `workflow/03_diagnosis/batch_014_v2_postbuild_tier1_pass/audit_ems_perf_report.md` -> **`P0 = 0`** (`1,260/1,260` adversarial shifts `tobytes()` identical; `139/139` tests pass; real NYC cluster parity `EXACT_EQ=True/True/True`, speedup `3.70x` `mutual_aid=True`, `95.7x` `mutual_aid=False`, `83.2x` `load_staged`; 4 local-cache/1ms-poll P1s triaged as non-blocking P2).

---

## 1. Plan-vs-Execution Status (Zero Bad Drift; Pre-Registered Stops Honored)

| Component | Status | Empirical Result & Custody Accounting |
|---|---|---|
| Track 1 NYC EMS G0 (`2021–2022` real FDNY CAD + LION 21c) | **EXACT** | `t242276` completed (`ems_g0_official_v3.json`). All engineering checks PASS (`crn_max_abs_diff=0.0`). **Scientific G0 FAIL (`passed=False`, `recommend_futility=True`)**: `U=264` Q4 `p95` error `+303.1%`, mean headroom `+4.02 s`; source-only calibrated `U=440/480` passes Q4 (`2.6%/14.2%/22.4%`) but headroom collapses to `+1.61 s` / `+0.09 s`. `2023` dev & `2024` confirmation strictly untouched/sealed. |
| Track 2 Hedging G0 (`1990–2010` real Kenneth French 49-Ind + FF5) | **MODIFIED_OR_COMPROMISED** *(Good Drift — source-only calibration)* | Hull-White (1998) RiskMetrics ($\lambda=0.94$) constant-horizon FHS passed ALL 7 G0 checks on cluster (`t242284`, immutable `f04b5d9b`): 1998 `12.0%/5.5%`, untouched 1999–2000 held-forward `2.14%/6.00%`, conservative headroom `+24.12 bp`, `proxy_overlap = 0.0298`, non-convex winner changes `83.3%–91.7%`. |
| Track 2 Hedging Dev `futility16` (`2011–2017`, 28 origins, 16 replays) | **EXACT** | `t242285` + `t242289–t242293` completed (`hedging_futility16.json`, 16/16 replays, 0 failures). **Pre-registered futility stop triggered (`stop_for_futility=true`)**: `dev80` NOT launched; `2018–2025` confirmation (32 origins) strictly untouched/sealed. |
| R1 Secondary Study | **DROPPED_OR_DEFERRED** *(per P0.6 precommitment)* | Not executed because static-basis `SIVAR-Race` did not clear G1–G3 ("No R1 rescue of a failed static arm"). |

---

## 2. Complete Track 2 `futility16` Baseline Matrix (Same Frozen `f04b5d9b`, 28 Dev Origins, 16 Replays)

Ordinary gain over `nominal` (`within(nominal) - within(arm)`, positive = beats `nominal`; all values in bp):

| Arm | `B=128` All (`hi_vol` / `norm_vol`) | `B=256` All (`hi_vol` / `norm_vol`) | Calls (`128` / `256`) |
|---|---:|---:|---:|
| **`primary` (`SIVAR-Race`, non-CRN uncentered)** | **`-12.03`** (`+26.31` / `-18.42`) | **`-2.29`** (`+39.94` / `-9.33`) | `128` / `256` |
| `delayed/cold` (`p=78`) | `-0.55` (`+50.94` / `-9.13`) | **`+4.77`** (`+83.90` / `-8.42`) | `128` / `256` |
| `cold_var_only` (`p=78`, primary `mu_design`) | — | **`+4.91`** (`+81.00` / `-7.77`) | — / `256` |
| `delayed/opt_design` | `-7.49` (`+10.68` / `-10.52`) | **`+4.87`** (`+52.21` / `-3.02`) | `128` / `256` |
| `delayed/es-25` | `-7.82` (`+16.10` / `-11.80`) | `-4.61` (`+34.97` / `-11.21`) | `128` / `256` |
| `delayed/mean_scale-25` | `-16.57` (`-0.17` / `-19.31`) | `-2.45` (`+31.61` / `-8.12`) | `128` / `256` |
| `delayed/neighbor` | `+0.71` (`+3.43` / `+0.26`) | `+0.82` (`+3.68` / `+0.35`) | `128` / `256` |
| `delayed/proxy` | `-2.63` (`-3.38` / `-2.50`) | `-8.46` (`-9.55` / `-8.27`) | `128` / `256` |
| `delayed/gp` | `-19.59` (`-14.90` / `-20.37`) | `-22.56` (`-4.98` / `-25.49`) | `128` / `256` |
| `delayed/saa` | `-19.99` (`+10.16` / `-25.01`) | `-21.44` (`+20.09` / `-28.36`) | `128` / `256` |
| `advance_H4/cold` | **`+25.39`** (`+127.28` / `+8.40`) | **`+25.66`** (`+123.96` / `+9.28`) | `1,664` / `1,792` |
| `advance_H4/es-25` | **`+20.03`** (`+111.58` / `+4.77`) | **`+20.47`** (`+106.59` / `+6.12`) | `1,664` / `1,792` |
| `advance_H4/opt_design` | `+15.05` (`+84.44` / `+3.49`) | `+17.09` (`+91.01` / `+4.77`) | `1,664` / `1,792` |
| `advance_H4/persistent` | `+15.65` (`+67.02` / `+7.08`) | `+17.25` (`+79.03` / `+6.96`) | `1,664` / `1,792` |
| `timed_advance_H4/hist_enum` (white-box) | `-56.53` (vs timed) | `-57.03` (vs timed) | `43,008` / `43,008` |
| G2 `random` / `mean` / `signed` / `multitask` | — | `-2.46` / `-0.05` / `-5.97` / `-3.42` | — / `256` |
| G2 `duel96` / `one_shot` / `no_protection` | — | `+1.75` / `-48.72` / `-44.64` | — / `256` |

- **Honest Headline Verdict**: Under the initial v2 build (`f04b5d9b`), `SIVAR-Race` **LOST** to `cold`, `cold_var_only`, `opt_design`, `nominal`, and all `advance_H4` direct competitors (with `timed_primary` timing out `99.1%–100%` due to the `IncumbentNeighborDuel` canary setup bug). Zero cheating, zero suppression, zero confirmation touch. Submitting this complete ledger to **ChatGPT Web `6.3 Astra Pro` (max)** for root-cause adjudication and go/pivot/stop-loss decision.
