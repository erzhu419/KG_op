# Neon Surgical Harness Prompt — Track 2: Two-Domain Sealed Confirmation Protocol & Dry-Run Harness

Please respond strictly in **English**.

You are implementing **Track 2 (two-domain sealed confirmation protocol & dev dry-run harness)** inside the isolated worktree `/home/erzhu419/.local/state/kg-op/paper8-wt-confirm-prep` (branch `work/p8-confirm-prep`).

## 1. Authoritative Specification (Read First)
Read these files completely before editing any code:
1. `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1.json`
2. `ArchiveSubspaceIS/workflow/03_diagnosis/batch_003_phase2_dev_v21/attachments/ArchiveSubspaceIS_R3_delta.md` (Section 3, Release Checklist item 3)
3. `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/ieee_corrective_opf.py` (READ-ONLY — do NOT modify)
4. `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/kf49_nonlinear.py` (READ-ONLY — do NOT modify)
5. `ArchiveSubspaceIS/scripts/run_phase2_dev_study.py` (READ-ONLY — do NOT modify)

## 2. Strict File Whitelist & Sealed-Custody Hard Bans
You may ONLY create these 3 new files (ZERO overlap with parallel Track 1!):
- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py` (NEW file)
- `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py` (NEW file)
- `ArchiveSubspaceIS/tests/test_confirmation_protocol.py` (NEW file)

**NON-NEGOTIABLE SEALED-CUSTODY BANS**:
- **NEVER open, read, parse, hash, or simulate on `pglib_opf_case300_ieee.m` during coding, dry-runs, or tests!**
- **NEVER read or access any Kenneth French daily return row with date `>= 2011-01-01` during coding, dry-runs, or tests!**
- **UNCONDITIONALLY FORBID `2011-01-01` through `2017-12-31`** in ALL modes (even when `--execute-sealed` is supplied with a valid unlock receipt, any date in `2011–2017` MUST raise `PermissionError` before parsing!).
- **DO NOT** touch `MetaPrior_FourPillars/`, `subspace.py`, `gates_and_estimators.py`, `baselines.py`, `ieee_corrective_opf.py`, `kf49_nonlinear.py`, `supply_recourse.py`, or any existing script/test.
- **Python 3.10.14+ compatibility REQUIRED** (chunked `hashlib.sha256()`, explicit `YYYYMMDD` date parsing, no Python 3.11+ stdlib).

## 3. Exact Technical Requirements

### A. Two-Domain Confirmation Domain Module (`src/archive_subspace_is/benchmarks/confirmation_domains.py`)
1. **Programmatic Unlock Verification (`verify_confirmation_unlock(v22_summary_path, frozen_predictor_path)`)**:
   - Reads `v22_summary_path` JSON and `frozen_predictor_path` JSON and strictly verifies:
     - `protocol_version == "2.2"` (inside `config` or top-level)
     - `v2_2_promotion_scorecard["all_passed"] is True`
     - `v2_2_promotion_scorecard["primary_arm"] == "focused_G_C_sqrt"`
     - `frozen_predictor` contains finite `feature_names`, `means`, `stds`, `coef`, `intercept`, `threshold`
   - Raises `PermissionError` with a clear diagnostic message if ANY precondition fails or files are missing.
2. **General PGLib OPF Loader & Topology-Agnostic Benchmark (`load_pglib_confirmation_case`, `GeneralOPFTask`, `make_opf_confirmation_suite`)**:
   - Constants:
     - `CASE300_PATH = Path(__file__).resolve().parents[3] / "data" / "pglib_opf_case300_ieee.m"`
     - `CASE300_SHA256 = "7ecf056d5942135765200ad7ae8791c28f0d35fb1dc888ba2c32dfc950f3c2f5"`
     - Reuse `CASE57_SHA256`, `CASE118_SHA256`, `_table`, `_grid`, `_day_ahead`, `_peak_overloads`, `Grid`, `Reinforcement`, `IEEE118Task` internals from `ieee_corrective_opf.py` cleanly!
   - `load_pglib_confirmation_case(path, *, dry_run_dev=True, unlock_receipt=None)`:
     - When `dry_run_dev=True`: IMMEDIATELY reject any path containing `"case300"` (case-insensitive) BEFORE opening the file; authenticate SHA-256 against `{CASE57_SHA256, CASE118_SHA256}` only!
     - When `dry_run_dev=False`: require a verified `unlock_receipt` dict (from `verify_confirmation_unlock`) BEFORE opening the file! Authenticate SHA-256 `== CASE300_SHA256`, parse MATPOWER tables, filter active generators (`gen[:, 7] > 0 & gen[:, 8] > 0`) and in-service branches (`branch[:, 10] > 0`), assert `(len(bus), (bus[:, 2] > 0).sum(), len(branch)) == (300, 191, 411)`, and build `Grid` via `_grid(...)` (strict heat-kernel `min_eig > 0.01`, positive `rateA`, zero phase shifts — NOTE: check if `case300` or MATPOWER files can have nonzero phase shifts or zero `rateA`? Remember `protocol_manifest_confirm_v1.json` notes `411/411 rateA > 0`; handle nonzero phase shifts cleanly ONLY if present via standard DC-OPF shift injection OR assert zero phase shifts cleanly with clear error message — wait: reuse `_grid` directly, and if `branch[:, 9]` has nonzero phase shifts on a future grid, note it clearly in error!).
   - `topology_agnostic_maintenance(grid)`:
     - Selects two vertex-disjoint branches with both endpoints having `degree >= 3` and maximum combined `rateA` within the highest voltage class (`bus[:, 9]`) that admits at least one such disjoint pair; falls back to all branches with both endpoints `degree >= 3` if the single top voltage class has none. Returns the post-outage `Grid`.
   - `GeneralOPFTask`:
     - Same exact API as `IEEE118Task` (`domain`, `d`, `gamma=0.0`, `is_exact_null=False`, `evaluate(Z)`, `evaluate_policies(Z)`, `omc_halfspaces()`, `zerosim_proxy_subspace(k)`, `omc_trigger_covers_aggregate_bounds=True`, `omc_trigger_covers_severe_blackouts=True`, `omc_defensive_alpha=0.10`), EXCEPT:
       - `self.d = len(grid.active)` (dynamic, e.g. `42` on `case57`, `99` on `case118`, `191` on `case300`!)
       - `self.domain = domain_name` (e.g. `"ieee57_dryrun"` or `"ieee300"`)
       - **Topology-agnostic 6-policy reinforcements**: rank active generators by sensitivity score `np.max(np.abs(self._G), axis=0)` (with deterministic index tie-break) and select top fractions `(0.0, 0.15, 0.25, 0.40, 0.60, 0.80)` of generators (at least 1 generator when fraction > 0) paired with `(0, 1, 1, 2, 3, 5)` top-utilized/high-volatility corridors (and near-tie last 2 policies differing by tiny premium/ramp margin). Works identically across `case57`, `case118`, and `case300` with zero hardcoded bus numbers!
       - Also support exact-null orthogonalized `GeneralOPFNullTask` (matching `IEEE118NullTask` in `ieee_corrective_opf.py` with dynamic `d = len(grid.active)` and exact orthogonality to `archive_basis`!).
   - `make_opf_confirmation_suite(grid, *, seed, domain_name, n_archive=12, n_targets=12, n_shift=12, near_tie=False, archive_basis=None)`:
     - Constructs archive tasks, aligned target tasks, empirical maintenance-shift tasks (via `topology_agnostic_maintenance`), and 3 exact-null tasks (`p in (0.005, 0.010, 0.020)`). Uses day-ahead feasibility check (retrying random demand/cost profile deterministically if an operating day is day-ahead infeasible, capped cleanly).
3. **Sealed KF49 2018–2025 Loader (`load_kf49_confirmation`, `make_kf49_confirmation_suite`)**:
   - `load_kf49_confirmation(data_dir=None, *, dry_run_dev=True, unlock_receipt=None, use_fixture=False)`:
     - When `dry_run_dev=True`: strictly uses window `1999-01-01..2010-12-31` via `kf49_nonlinear.load_kf49(...)`.
     - When `dry_run_dev=False`: requires verified `unlock_receipt` BEFORE opening the ZIP! Streams `49_Industry_Portfolios_Daily.csv` checking SHA-256 `== KF49_SHA256`, STRICTLY reads ONLY rows `20180101 <= day <= 20251231` (explicitly rejecting & never storing any row in `20110101..20171231`), verifies `len(rows) > 49`, computes sample covariance, unpermuted Cholesky `L_std`, `V_true`, `V_adv`, `pca` identically to `kf49_nonlinear.load_kf49`, and returns a `KF49Data` instance!
     - Also expose a date-range validator `_validate_confirmation_dates(start, end, dry_run_dev)` that raises `PermissionError` if any date falls inside `2011-01-01..2017-12-31`!
   - `make_kf49_confirmation_suite(data, *, seed, n_archive=12, n_scalar_targets=12, n_rs_targets=48, archive_basis=None)`:
     - Produces archive tasks (12), scalar aligned targets (12), separate balanced 48-task aligned R&S targets (6 per each of 8 odd 4-book sign patterns!), 2 near-tie diagnostic tasks, 3 empirical shift tasks, and 3 exact-null tasks!

### B. Two-Domain Confirmation Runner (`scripts/run_sealed_confirmation.py`)
- CLI:
  - `--stage {prepare,shard,reduce}` (`--shard-index`, `--num-shards`, `--output-dir`)
  - `--dry-run-dev` (DEFAULT `True`!) vs `--execute-sealed` (requires `--v22-summary <json>` AND `--frozen-predictor <json>`, verifies unlock receipt BEFORE touching any sealed file!)
  - `--smoke` (fast end-to-end smoke mode for CI & dev dry-run verification)
  - `--dry-run-opf-case` (defaults to `ArchiveSubspaceIS/data/pglib_opf_case57_ieee.m` when `--dry-run-dev`)
  - `--use-kf49-fixture` (allowed ONLY in `--dry-run-dev`! MUST raise `PermissionError` if combined with `--execute-sealed`!)
- Runs the **EXACT frozen primary** `focused_G_C_sqrt` (`radius_mult=1.45`, cap `4.0`, `pilot_width=0.35`, `n0=(16,24,24)`, `h=(3,4,4)`, fixed `alpha=0.10`, `clip_cv=True`) + full two-domain comparator list from `protocol_manifest_confirm_v1.json` (use `inspect.signature` on `baselines.axis_aligned_archive_dis` / `archive_projected_ce_is` to pass `sign_rule="G_C_sqrt"` & `radius_mult=1.45` cleanly both before and after Track 1 merges!).
- Evaluates the explicit **two-domain confirmatory endpoints `C1–C5`** from `protocol_manifest_confirm_v1.json`:
  - `C1`: 6 domain×budget cells (`|z|<=2.58`, replay-level $L \le U + 10^{-10}\max(1,|L|,|U|)$, 8-block independent oracle reference `z_L <= 2.0, z_U >= -2.0`).
  - `C2`: `B=256` paired `LCL95 > 1.0` vs `crude_mc` & `archive_projected_ce_is` on both domains, `>= 2.0x` vs `omc_structural_trigger_is` on OPF (`p_cv` & `cvar_99`), and two-domain equal-weight paired `LCL95 > 1.0` vs `as_dis_sym0_nopilot`.
  - `C3`: `B=256` harmonic VRF `>= 2.0x` vs matched `axis_aligned_matched_rank` on `p_raw`, `p_cv`, `cvar_99` on both domains.
  - `C4`: `B=256` OPF paired 95% regret CI upper `< 0` vs `crude_mc` & `omc_structural_trigger_is`; KF49 balanced 48-task paired relative 15% TOST (`U95(D-0.15M)<0` & `U95(-D-0.15M)<0`) vs `omc_structural_trigger_is`, plus `omc_kf49_pair_intersection` reported prominently.
  - `C5`: 18 exact-null cells (orthogonality, CP-LCL95 `>= 0.95`, recertified/stratified `< 1.25`, common-noise `1.20` vs `1.45` pilot invariance), 6 domain×budget empirical-shift cells (unified rule with 20,000 paired bootstraps), AND **zero-shot evaluation of `frozen_transfer_predictor_v22.json`** (comparing against `H >= h_min` with ZERO refitting!).
- Note: Supply-80 is strictly excluded from confirmation.

## 4. Verification & Required Tests (`tests/test_confirmation_protocol.py`)
Write thorough tests verifying:
1. Calling `load_pglib_confirmation_case(CASE300_PATH, dry_run_dev=True)` or `dry_run_dev=False` without a valid unlock receipt raises `PermissionError` BEFORE opening `case300`.
2. Calling `load_kf49_confirmation(dry_run_dev=False)` without valid unlock raises `PermissionError`, AND any date inside `2011-01-01..2017-12-31` ALWAYS raises `PermissionError` even with a synthetic valid unlock receipt.
3. Combining `--execute-sealed` with `--use-kf49-fixture` raises `PermissionError`.
4. `GeneralOPFTask` on `case57` (`pglib_opf_case57_ieee.m`) builds cleanly, passes day-ahead dispatch, corrective LP, `topology_agnostic_maintenance`, `omc_halfspaces`, and exact-null orthogonality.
5. `scripts/run_sealed_confirmation.py --dry-run-dev --smoke --use-kf49-fixture` executes all 3 stages (`prepare -> shard -> reduce`) end-to-end into a temp dir with a mock frozen predictor JSON and writes a valid `C1–C5` confirmation summary JSON (strictly zero access to `case300` or `KF49 >= 2011`).

Run `pytest -q` across the full test suite before committing in your worktree (`work/p8-confirm-prep`) and summarize all files created and test results concisely in English.
