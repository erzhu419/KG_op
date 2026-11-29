# Round-9 Triage Decision: Path 2A Step 2A-0 Dev Gate Hard Stop (`0/4` Grids Passed) -> Clean Pivot to `Path 2B`

- **Round**: 9 (`batch_010_round9_path2a_dev_gate`)
- **Authority**: User approved Option A (`Path 2A`) with GPT-6 Pro Round-8 Review §§6.2, 6.5 strict `<= 6.0 core-hours`, max-4-grid hard stop rule.
- **Artifact**: `experiments/path2a_dev_gate_summary.json` (manifest SHA-256 `71e62b152882ecbe6905952788cae56ad539907f5f87e11e57918a57822d0986`)
- **Execution Integrity**: `48 / 48` fresh disjoint instances (`seeds 20400000..20403011`, `0` overlap with all prior cohorts, `48/48` pairwise non-dominated) across 4 shards on `node001–node004` (`vram=0`, single-threaded HiGHS, `0` failures).
- **Actual Compute Cost**: **`2.81565489 / 6.0 core-hours`** (`eff_workers*wall`; item-sum `2.37340963 core-hours`), finished in ~`4.5` minutes wall-clock (`1` wave).
- **Gate Verdict**: **`DEV_GATE_FAIL_HARD_STOP_PIVOT_TO_PATH2B`** (`0 / 4` pre-declared grids passed; **ZERO** 5th/6th grid hunting!).

---

## 1. Per-Grid Verified Results (Zero `YA`/`NN` Peeking — Purely Native Primal-Dual Separation & Offline Witness Audit)

| Grid ID | `(I, J, S, R)` | `(gamma, lambda_F, xi)` | Pure LP Gap (mean / max) | Root Bound Gap (mean / max) | Pairs Open `[0, 1, 2]` (mean) | `T_K_2pct` Cold (mean) | `T_global_2pct` Cold (mean) | Global 2% Proved $\le 30$s (Cold / Warm) | Primal $\le 5$s (Cold / Warm) | 1% Offline Witness ($\le 60$s / $\le 180$s) | `mip_nodes` 180s (mean) | Gate Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `G1_scale36_prim_xi0p01` | `(36, 72, 32, 6)` | `(1.35, 2.5, 0.01)` | `0.21%` / `0.36%` | `0.17%` / `0.34%` | `[1.67, 5.83, 10.50]` | `20.50s` | `22.18s` | `12/12` / `7/12` | `2/12` / `1/12` | `12/12` / `12/12` | `503` | **FAIL** |
| `G2_scale36_sub_g2p2_lF2p5` | `(36, 72, 32, 6)` | `(2.20, 2.5, 0.01)` | `0.81%` / `1.30%` | `0.75%` / `1.18%` | `[3.17, 13.00, 1.83]` | `16.55s` | `16.55s` | `12/12` / `12/12` | `0/12` / `0/12` | `11/12` / `12/12` | `999` | **FAIL** |
| `G3_scale24_sub_g2p2_lF5p0` | `(24, 48, 32, 6)` | `(2.20, 5.0, 0.01)` | `0.96%` / `1.23%` | `0.92%` / `1.20%` | `[2.75, 7.92, 1.33]` | `4.96s` | `4.96s` | `12/12` / `12/12` | `9/12` / `2/12` | `12/12` / `12/12` | `2,942` | **FAIL** |
| `G4_scale36_sub_g2p2_lF5p0` | `(36, 72, 32, 6)` | `(2.20, 5.0, 0.01)` | `0.60%` / `0.87%` | `0.54%` / `0.81%` | `[5.17, 10.25, 2.58]` | `15.57s` | `15.57s` | `11/12` / `12/12` | `0/12` / `0/12` | `12/12` / `12/12` | `1,131` | **FAIL** |

---

## 2. Structural Root Cause Discovered (High-Value Scientific Insight for `Path 2B`)

1. **Tight Native LP Relaxation Across the Entire 2-Stage CFLP Family (`max pure_lp_gap = 1.30% << 2.00%`)**:
   - Even after moving cleanly into the exact substitutable-pair regime (`gamma = 2.20`, `open_frac = 43%–46%`, `13.0 / 18` pairs on `G2` and `10.25 / 18` pairs on `G4` strictly in $y_a + y_b = 1$, `25–27 / 36` binaries fractional in the LP, `lambda_F = 5.0`, `xi = 0.01`), the pure continuous LP relaxation bound $z_{\mathrm{LP}}$ remains within **`0.21%–1.30%`** of $z^\star$ on **all 48 / 48 instances**.
   - Consequently, at the `2%` certification tolerance, **`T_K_2pct_cold` and `T_global_2pct_cold` are identical to 4 decimal places on `G2`, `G3`, and `G4`** (`16.5516s`, `4.9552s`, `15.5664s`), and **`47/48` cold runs** (`43/48` warm runs, with `G1` warm only missing 5/12 because the 4s heuristic subtracted from the 30s clock while `root_bound_gap = 0.17%`) prove **deterministic global 2% optimality** immediately once a `< 2%` incumbent arrives after the root LP.
2. **Where True B&B Branching Hardness Actually Lives (`< 1.0%` Band)**:
   - On `G2/G3/G4`, HiGHS explores **`999–2,942` B&B nodes** over `180s` and still ends at `rel_gap_at_180s = 0.19%–0.35%` (not yet optimal to `1e-4`), proving that B&B dual-proof hardness in this 2-stage CFLP family lives strictly inside the **`0.01%–1.0%`** band — NOT at `2%` (where any tight-LP full-domain warm-start like `NearestContext-LPComp` automatically certifies globally at the root!).
3. **Hard Stop Honored**:
   - Per GPT-6 Pro Round-8 Review §§6.2, 6.5 and `experiments/path2a_dev_gate_manifest.json`, **NO** 5th or 6th grid is searched and **NO** new `100+ core-hour` Path 2A confirmation is launched.
   - **Code Stage Completes Cleanly -> Pivot to `Path 2B`** (rigorous computational/methodological & negative-mechanism paper combining: verified `11,520`-run Phase 1B confirmation + `48`-instance tight-LP-relaxation structural diagnosis + set-level aggregate geometry `YA >> Y` + service-separated certification & offline break-even contracts + epoch-scheduling confound + honest Track B/C applicability boundaries).
   - Pausing for user sign-off on `Path 2B` venue choice and immediate transition to `paper-writing-relay`.
