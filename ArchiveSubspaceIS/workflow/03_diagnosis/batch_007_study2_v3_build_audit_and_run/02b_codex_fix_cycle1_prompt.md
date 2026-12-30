# Neon Surgical Harness Contract — Study 2 (`v3`) Fix Cycle 1 (Resolve ALL 2 P0 + 9 P1 + HPC Threading/Sharding)

Please respond strictly in **English**.

## 1. Mission & Strict Whitelist
Resolve **EVERY SINGLE ONE** of the 2 P0 findings, 9 P1 findings, and 3 HPC scalability items reported in the independent read-only forensic audit:
- `ArchiveSubspaceIS/workflow/03_diagnosis/batch_007_study2_v3_build_audit_and_run/02_codex_audit.md`

### STRICT FILE WHITELIST (ZERO DRIFT)
You MAY edit ONLY files inside `ArchiveSubspaceIS/study2/`:
- `ArchiveSubspaceIS/study2/manifests/protocol_manifest_study2_v3.json` (ONLY to clarify P1-04 exact wording `"all_6_policies_evaluated_on_every_rs_and_policy_calibration_scenario"`, `calibration_draws_per_day`, and `acquisition_receipt` requirement — keep all seeds, gates, budgets, and frozen hashes unchanged!)
- `ArchiveSubspaceIS/study2/src/study2_is/__init__.py`
- `ArchiveSubspaceIS/study2/src/study2_is/adaptive_cv.py`
- `ArchiveSubspaceIS/study2/src/study2_is/loao_v3.py`
- `ArchiveSubspaceIS/study2/src/study2_is/domains.py`
- `ArchiveSubspaceIS/study2/src/study2_is/angle_sweep.py`
- `ArchiveSubspaceIS/study2/src/study2_is/scoring_v3.py`
- `ArchiveSubspaceIS/study2/scripts/run_study2_prospective.py`
- `ArchiveSubspaceIS/study2/tests/test_study2_v3.py`

**STRICTLY FORBIDDEN (0 BYTES DIFF)**: `ArchiveSubspaceIS/src/`, `ArchiveSubspaceIS/scripts/`, `ArchiveSubspaceIS/tests/`, `MetaPrior_FourPillars/`, and all Study 1 manifests/receipts. DO NOT download `pglib_opf_case200_activ.m` or run large sweeps.

---

## 2. Exact Surgical Fixes Required (ALL 14 Items)

### P0-01 + P1-05 — Resolved Policy Winner Diversity in Calibration & Regional OPF Penalty Redistribution (`domains.py`, `run_study2_prospective.py`, `test_study2_v3.py`)
1. Implement genuine **zone-specific overload shedding penalty weights** across the 3 topological zones in the 6 OPF policies (so regional contracts redistribute BOTH generator ramp/reserve margins AND zonal shedding penalties/carrying costs meaningfully across zones, and different daily load profiles genuinely favor distinct optimal policies!).
2. Strengthen the 6 `Supply-120-NL` stocking/expediting policies so different demand/bottleneck task profiles genuinely favor distinct optimal policies with statistically resolved gaps (`gap > radius`).
3. Increase calibration precision (`calibration_draws_per_day = 2048` on OPF or `4096` on Supply — fast with vectorized/LP checks) and enforce inside calibration qualification:
   - `resolved_winners = {d["winner"] for d in cal_days if d["resolved"]}`
   - `valid = (low <= rate <= high) and (len(resolved_winners) >= 2)` (NOT just `len(set(winners)) >= 2`!).
4. Verify locally on the registered rehearsal seed `20309901` (`case57` 2A-Rare, `case57` 2A-Common, and `Supply-120-NL` 2B) that calibration produces `valid == True` with **`len(resolved_winners) >= 2`** (at least 2 distinct *statistically resolved* winning policies!).
5. Add a deterministic regression test rejecting apparent winner diversity driven entirely by unresolved comparisons (`resolved == False`).

### P0-02 — Binding Reference-Bank Uncertainty in `S2-4` (`scoring_v3.py`, `test_study2_v3.py`)
1. Incorporate finite shared reference-bank uncertainty directly into the **binding** `S2-4` paired regret contrast CI (`v3_auto - crude_mc`) AND normalized comparator contrasts using a variance-valid clustered bootstrap that jointly resamples independent task clusters AND shared reference-bank blocks (`refs[b]` for bootstrap draw `b`, using the same resampled bank across all arms and policies within draw `b`).
2. Keep the fixed-bank (`refs[0]`) CI strictly as a separately labeled secondary diagnostic (`fixed_bank_diagnostic_ci95`).
3. Update the existing `S2-4` regression test so the fixture with fixed-bank `[-1, -1]` and shared-bank `[-1, +2]` **FAILS** `S2-4` (`passed == False`)!

### P1-01 — Eliminate Bootstrap Double-Counting of Replay Variance (`scoring_v3.py`, `test_study2_v3.py`)
1. Fix `_performance()` bootstrap: resample **intact paired task clusters** (carrying all matched replays inside each sampled task intact without independently re-bootstrapping replays on top of task multiplicity!) jointly with shared reference-bank block resampling.
2. Add an analytical variance-coverage unit test (e.g., identical Bernoulli(0.5) per-replay squared errors with $T=12, R=80$ and known reference) verifying the bootstrap variance matches analytical variance $0.25 / (TR)$ within reasonable Monte Carlo tolerance (NO `2.81×` inflation!).

### P1-02 — Complete `S2-1` Integrity Coverage (`scoring_v3.py`, `run_study2_prospective.py`, `test_study2_v3.py`)
1. Enumerate the COMPLETE integrity family in `_integrity()`: ALL deployed scalar arms/weighting branches (`crude_mc`, `antithetic_mc`, `v22_focused_G_C_sqrt_R`, `axis_aligned_tuned_rank_A`, `axis_aligned_matched_rank`, `fixed_50_50_ra_mixture`, `v3_auto`, `v3_decoupled`, `v3_joint`, `archive_projected_ce_is`, `coord_projected_ce_is`, `as_dis_sym0_nopilot`, `rot_static_dis_nopilot`, `cold_projected_ce_is`, `cold_full_ce_is`, `deo_murthy_ssis_published`, `zerosim_proxy_best_is`) across all regimes & budgets, PLUS all empirical-shift and `90°` endpoint probability outputs used for binding `S2-5` safety inference!
2. Require exact coverage (zero missing required cells) before Holm adjustment and `S2-1` qualification; verify in unit tests that missing a required arm/shift panel fails `S2-1`.

### P1-03 — Propagate Shared Reference-Bank Uncertainty into Angle-Sweep Labels (`angle_sweep.py`, `scoring_v3.py`, `test_study2_v3.py`)
1. Pass full resampled reference-bank `cvar` blocks (not just `ref["cvar"][0]`) into `angle_sweep` discrimination scoring.
2. In each task-clustered bootstrap replicate `b`, pair the resampled task clusters with shared reference-bank draw `b`, recompute the later-replay (`1..R-1`) CVaR MSE vs MC labels under that draw, and compute pooled intermediate-angle AUC and equal-angle within-angle concordance (preserving replay-0 features, all 32 base-task clusters, and one-class `"inconclusive"` handling).
3. Add a unit test verifying that reference-bank label sensitivity propagates cleanly into the within-angle concordance LCL95!

### P1-04 — Align Manifest Wording for Six-Policy Evaluation (`protocol_manifest_study2_v3.json`)
- Update `domains_and_regimes.2A_case200_activ` field to `"all_policies_evaluated_every_rs_and_policy_calibration_scenario": true` (explicitly matching the exact scalar vs R&S/calibration scope) and verify `evaluate_policies()` ALWAYS evaluates all 6 policies on every scenario row.

### P1-06 — Enforce MATPOWER `ANGMIN`/`ANGMAX` Branch Angle-Difference Limits (`domains.py`, `test_study2_v3.py`)
1. In `load_study2_pglib_case`, parse branch columns `ANGMIN` (col 11) and `ANGMAX` (col 12) when present (validate 13-column MATPOWER branch tables; fail closed if angle limits are invalid or malformed).
2. For any branch $e = (i, j)$ with active reactance $x_e > 0$ and finite angle limits $(-360 < \text{angmin}_e < \text{angmax}_e < 360)$, convert to radians $[\theta_{\min,e}, \theta_{\max,e}]$ and compute the exact DC flow equivalents $f_{\min,e}^{\text{ang}} = \frac{\text{baseMVA}}{x_e \cdot \text{tap}_e}(\theta_{\min,e} - \text{shift}_e)$ and $f_{\max,e}^{\text{ang}} = \frac{\text{baseMVA}}{x_e \cdot \text{tap}_e}(\theta_{\max,e} - \text{shift}_e)$ (carefully checking sign convention against MATPOWER `makeBdc`: $f_e = \frac{\text{baseMVA}}{x_e \cdot \text{tap}_e}(\theta_i - \theta_j - \text{shift}_e)$!).
3. Enforce BOTH thermal ratings `[-rateA, +rateA]` AND angle-difference limits `[f_min_ang, f_max_ang]` consistently in day-ahead dispatch LP, corrective redispatch LP, AND fast zero-loss feasibility witnesses!
4. Add the exact deterministic 2-bus counterexample from the audit (`100 MVA`, `x = 0.5`, `rateA = 200 MW`, `ANGMIN = -10°`, `ANGMAX = +10°`, `70 MW` transfer -> `20.0535°` violates `±10°`!) as a unit test in `test_study2_v3.py`, proving the fixed adapter detects the binding angle limit and produces strictly positive corrective/blackout loss!

### P1-07 — Non-Circular Live Asset Acquisition Receipt (`run_study2_prospective.py`, `protocol_manifest_study2_v3.json`, `test_study2_v3.py`)
1. Add `--acquisition-receipt <path>` (mandatory for `--mode live`!).
2. Validate the acquisition receipt JSON contains `source_url` matching `protocol_manifest_study2_v3.json`, `pglib_version == "v23.07"`, `asset_sha256` (64-hex), `byte_size > 0`, and `acquired_at`, and assert the supplied `--case-path` file matches `asset_sha256` and `byte_size` BEFORE scientific parsing or reservation finalization.
3. Add a unit test proving `--mode live` fails closed without a valid matching acquisition receipt or on SHA mismatch.

### P1-08 — Strict Forbidden-Asset Import Boundary (`__init__.py`, `adaptive_cv.py`, `test_study2_v3.py`)
1. Remove ANY import of `archive_subspace_is.safety_certificates` (or `archive_subspace_is` top-level `__init__` if it pulls in `kf49_nonlinear` or `confirmation_domains`!). Import ONLY pure submodule kernels directly via `importlib` or direct submodule paths (`archive_subspace_is.subspace`, `archive_subspace_is.gates_and_estimators`, `archive_subspace_is.baselines` — verify none of those three import `kf49_nonlinear` or `confirmation_domains`!).
2. Implement the pure radial-law exact-null certificate calculation cleanly inside `study2_is/adaptive_cv.py` without touching `safety_certificates.py`.
3. Add a strict subprocess import-boundary test in `test_study2_v3.py` verifying that importing `study2_is` and `run_study2_prospective` leaves `'archive_subspace_is.benchmarks.kf49_nonlinear'`, `'archive_subspace_is.benchmarks.confirmation_domains'`, and `'archive_subspace_is.safety_certificates'` completely absent from `sys.modules`!

### P1-09 + HPC Scalability Fixes (`domains.py`, `run_study2_prospective.py`, `test_study2_v3.py`)
1. **Pin HiGHS `threads=1`** inside EVERY `scipy.optimize.linprog(..., options={..., "threads": 1})` call in `domains.py`! Verify in a unit test or check that native thread count stays pinned and does not spawn 16 threads!
2. **Cache deterministic topology-only N-2 outage pair selection** per loaded case (`@lru_cache` or attribute on `OPFCase`) so $O(m^2 \log m)$ branch-pair sorting runs ONCE per case instead of per shifted task!
3. **Incremental per-task completion & failure ledgers inside shards**: During `shard` execution, write atomic per-item completion records under `shards/shard_XXXX.items/` (or incremental flushed JSONL) BEFORE finalizing `shard_XXXX.json`; if any item fails, preserve all completed item records and record the exact failing `(item_key, task_id, replay, arm, policy, scenario, exception)` in the failure receipt while keeping the single-shot reservation prohibition intact!
4. **OPF replay-block sharding (`--opf-replay-block-size`, default `16`, supports arbitrary `--num-shards`)**: Allow heavy OPF tasks (`scalar`, `rs`, `shift`) to be split cleanly across replay blocks so 48–128 parallel HPC shards stay perfectly load-balanced with zero stragglers, while preserving bit-for-bit shard-count invariance (`1` shard vs `4` shards produce byte-identical reduced JSON)!

---

## 3. Verification Before Finishing
Run:
1. `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest ArchiveSubspaceIS/study2/tests/test_study2_v3.py -q`
2. `PYTHONDONTWRITEBYTECODE=1 python3 -m pytest ArchiveSubspaceIS/tests/ -q`
3. Verify `git diff --exit-code 14ac04dc8908cfb9348d144880ae72bc534d6a69 -- ArchiveSubspaceIS/src ArchiveSubspaceIS/scripts ArchiveSubspaceIS/tests` is empty (`0 bytes`).
4. Report exact status of all 14 items, rehearsal calibration check on `case57` & `Supply-120-NL` (`resolved_winners >= 2`!), and all passing test counts.
