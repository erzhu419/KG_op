Please respond strictly in **English**.

# Neon Surgical Harness Contract — `confirm_v1.1a` Pre-Simulation MATPOWER DC Phase-Shift Parser Fix

## Context (Zero Scientific Data Exposed)
The first live `--execute-sealed --stage prepare` attempt on `confirm_v1.1` crashed immediately inside `confirmation_domains._active_power_tables` (before ANY archive/oracle/replay simulation and before ANY KF49 2018–2025 access; `finished == {}`) with:
`ValueError: Nonzero phase shifts require DC shift injections, unsupported by _grid`
because PGLib-OPF v23.07 `pglib_opf_case300_ieee.m` contains 1 phase-shifting transformer (`branch[:, 9] = -11.4 deg`, `baseMVA = 100.0`).
The exact `failed_terminal` reservation receipt has been preserved verbatim in Git at:
`ArchiveSubspaceIS/workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal/03_failed_terminal_prepare_receipt_confirm_v1_1.json` (SHA-256 `4acdf0008c3da942a7d2c8700430571cf0f97111556af9748213f45dbe3323d8`),
and the pre-simulation parser addendum manifest has been registered at:
`ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1_1a.json` (SHA-256 `3e2ea4f4df091b845c079743ae408ce68160aff4c9469a240eeb86e89c5ee9f6`).

## Strict File Whitelist & Zero-Touch Invariants
- **YOU MAY EDIT ONLY THESE 3 FILES**:
  1. `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py`
  2. `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py`
  3. `ArchiveSubspaceIS/tests/test_confirmation_protocol.py`
- **STRICTLY FORBIDDEN TO TOUCH**:
  - ANY file hashed by `run_phase2_v22_study.source_provenance()` (including `ieee_corrective_opf.py`!) — `v2.2` `source_code_sha` MUST remain `1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360` bit-for-bit!
  - `protocol_manifest_confirm_v1.json`, `protocol_manifest_confirm_v1_1.json`, `protocol_manifest_confirm_v1_1a.json`, `protocol_manifest_v2_2.json`, `03_failed_terminal_prepare_receipt_confirm_v1_1.json`, `MetaPrior_FourPillars/`, or any sealed data asset (`case300`, KF49 `>= 2011`).

---

## Exact Required Changes

### 1. Exact MATPOWER `makeBdc` DC Phase-Shift Physics (`confirmation_domains.py` + `run_sealed_confirmation.py`)
1. Parse `mpc.baseMVA` via a clean helper `_base_mva(source: str) -> float` (regex `mpc\.baseMVA\s*=\s*([0-9.eE+-]+)\s*;`, require finite positive float; verify finite `branch[:, 9]` phase-shift degrees in `_active_power_tables` instead of rejecting nonzero `branch[:, 9]`).
2. Add `@dataclass(frozen=True) class ShiftedGrid(Grid)` (subclassing `Grid` from `ieee_corrective_opf.py`, adding `f_shift: np.ndarray` and `base_mva: float = 100.0`) and a clean builder `_confirmation_grid(bus, gen, branch, gencost, digest, base_mva=100.0) -> ShiftedGrid`:
   - Require finite positive `base_mva`, positive `branch[:, 5]` (`rateA`), finite nonzero `branch[:, 3]` (`x`), finite `branch[:, 9]` (`shift` in degrees).
   - Compute `tap = np.where(branch[:, 8] == 0, 1.0, branch[:, 8])`, `b = 1.0 / (branch[:, 3] * tap)`, `Bf = incidence * b[:, None]`, `Bred = (incidence.T @ Bf)[np.ix_(nonref, nonref)]`, `PTDF[:, nonref] = np.linalg.solve(Bred, Bf[:, nonref].T).T`.
   - Exact MATPOWER `makeBdc` phase-shift circulating flow vector in MW:
     - `pf_shift = base_mva * b * np.deg2rad(branch[:, 9])`
     - `f_shift = PTDF @ (incidence.T @ pf_shift) - pf_shift`
     - Note: When `np.all(branch[:, 9] == 0)`, `f_shift` is exact `np.zeros(len(branch))`, bit-for-bit identical to `_grid(...)`!
   - Compute identical unweighted graph Laplacian heat kernel `Corr_heat`, `L_heat`, and strict `min_eig > 0.01` check.
3. Add `_day_ahead_shifted(grid, Pd, cost)` in `confirmation_domains.py`:
   - Uses `f_shift = getattr(grid, "f_shift", np.zeros(len(grid.branch)))`, `G = grid.PTDF @ grid.Cg`, `load = grid.PTDF @ Pd - f_shift`, `cap = 0.92 * grid.rateA`, identical HiGHS LP (`options={"threads": 1}`).
4. Update `GeneralOPFTask.__init__` in `confirmation_domains.py`:
   - Do NOT call `super().__init__` directly with unshifted `_day_ahead` when `grid` may have nonzero `f_shift`! Instead initialize the exact same attributes cleanly using `_day_ahead_shifted`:
     - `f_shift = getattr(grid, "f_shift", np.zeros(len(grid.branch)))`
     - `self.pg0 = _day_ahead_shifted(grid, Pd, cost)`
     - `self._G = grid.PTDF @ grid.Cg`
     - `self._load = grid.PTDF @ Pd - f_shift`
     - `self.flow0 = self._G @ self.pg0 - self._load`
     - `self._shock = rel_sigma * Pd[grid.active, None] * grid.L_heat`
     - `self._agc_flow = self._G @ grid.Pmax / grid.Pmax.sum()`
     - `self.flow_slope = (self._agc_flow[:, None] - grid.PTDF[:, grid.active]) @ self._shock`
     - `self.policies = self._reinforcements(near_tie)`
   - Double-check that because `self._load` absorbs `-f_shift` and `self.flow0 = G @ pg0 - self._load`:
     - `_evaluate(Z, policies)` (`load = self._load + delta @ PTDF[:, active].T`),
     - `omc_halfspaces()` (`ratings +/- self.flow0` and `margin - side * self.flow0`),
     - `_reinforcements` (`utilization = abs(self.flow0) / rateA`), and
     - `_margin_sensitivities()` (`flow_slope / (rateA - abs(self.flow0))`)
     are ALL 100% mathematically exact for nonzero phase shifts AND bit-for-bit identical to `IEEE118Task` when `f_shift == 0`!
   - Also check `load_pglib_confirmation_case`: when `dry_run_dev=True`, return `_confirmation_grid(g.bus, g.gen, g.branch, g.gencost, g.source_sha256, base_mva=100.0)` (or wrap `load_pglib_case(path)` with `f_shift=0, base_mva=100.0` so `ShiftedGrid` is used uniformly in both dev rehearsal and sealed live!); when `dry_run_dev=False`, parse `base_mva = _base_mva(source)` and return `_confirmation_grid(bus, gen, branch, cost, digest, base_mva=base_mva)`!
   - Update `topology_agnostic_maintenance(grid)` to call `_confirmation_grid(grid.bus, grid.gen, np.delete(grid.branch, outage, axis=0), grid.gencost, grid.source_sha256, base_mva=getattr(grid, "base_mva", 100.0))`!
5. Update `prepare_domain` and `restore` in `run_sealed_confirmation.py`:
   - In `prepare_domain` (`domain == OPF`): save `base_mva=float(getattr(data, "base_mva", 100.0))` in `meta` (and `f_shift_max_abs_mw=float(np.max(np.abs(getattr(data, "f_shift", np.zeros(len(data.branch))))))` for transparent provenance!).
   - In `restore` (`domain == OPF`): reconstruct `data = domains._confirmation_grid(bank["bus"], bank["gen"], bank["branch"], bank["cost"], meta["asset_sha256"], base_mva=float(meta.get("base_mva", 100.0)))`!

### 2. Pin `protocol_manifest_confirm_v1_1a.json` & Preserved `failed_terminal` Receipt (`confirmation_domains.py` + `run_sealed_confirmation.py`)
1. Point `CONFIRM_MANIFEST = PLAN / "protocol_manifest_confirm_v1_1a.json"` with exact `CONFIRM_MANIFEST_SHA256 = "3e2ea4f4df091b845c079743ae408ce68160aff4c9469a240eeb86e89c5ee9f6"`.
2. Pin AND verify BOTH preserved prior manifests untouched:
   - `CONFIRM_V1_0_MANIFEST = PLAN / "protocol_manifest_confirm_v1.json"` (`3173c7f2b582980a9d47524a4a7f14f4537ad743cb3d0e9402c1ea1d7f603098`)
   - `CONFIRM_V1_1_MANIFEST = PLAN / "protocol_manifest_confirm_v1_1.json"` (`21838f9ef7257299807c5097f93df7d032ad1dee6dd76bc9a75bd6c6f8df7b72`)
3. Pin AND verify the preserved pre-simulation failed receipt:
   - `PRIOR_FAILED_RECEIPT = PROJECT / "workflow/03_diagnosis/batch_005_confirm_v11_amendment_and_rehearsal/03_failed_terminal_prepare_receipt_confirm_v1_1.json"`
   - `PRIOR_FAILED_RECEIPT_SHA256 = "4acdf0008c3da942a7d2c8700430571cf0f97111556af9748213f45dbe3323d8"`
   - Verify its JSON has `state == "failed_terminal"`, `finished == {}`, and `failure["stage"] == "prepare"`, proving ZERO confirmation results were produced prior to this parser fix!
4. Point `RESERVATION_REGISTRY = PLAN / ".sealed_confirmation_v1_1a_reservation.json"`, matching `manifest["unlock_preconditions"]["canonical_reservation_registry"]`.
5. Update protocol version checks cleanly from `"confirm_v1.1"` to `"confirm_v1.1a"` across `confirmation_manifest()`, `rehearsal_eligible()`, `_rehearsal_cards()`, `configuration()`, and `_scorecards()` (note: keep the top-level scorecard dict key name `confirm_v1_1_scorecard` with `protocol_version="confirm_v1.1a"` OR keep `confirm_v1_1_scorecard` schema clean and consistent across `rehearsal_eligible`, `run_sealed_confirmation.py`, and tests — keeping key name `confirm_v1_1_scorecard` with `protocol_version: "confirm_v1.1a"` avoids breaking downstream key lookups while transparently labeling the addendum version!).

### 3. Comprehensive MATPOWER Phase-Shift & `confirm_v1.1a` Unit Tests (`tests/test_confirmation_protocol.py`)
1. Add exact mathematical unit tests for `_confirmation_grid` and `GeneralOPFTask` with nonzero phase shifts:
   - **Radial tree test**: verify a phase-shifting transformer on a tree produces exact `f_shift == 0` (`max|f_shift| < 1e-12`).
   - **3-bus / 4-bus cycle test with nonzero phase shift (e.g. `-11.4 deg`, `baseMVA=100.0`)**:
     - Verify `f_shift` matches direct angle solve $B_{\text{bus}}\theta = p_{\text{inj}} + C_{\text{inc}}^\top(b\odot\phi\cdot\text{baseMVA}),\ f = \text{baseMVA}\cdot b\odot(\theta_f - \theta_t - \phi)$ to `< 1e-11` across random balanced `(pg, Pd)` injections!
     - Verify Kirchhoff current law conservation `incidence.T @ f_shift == 0` to `< 1e-12`!
     - Verify `GeneralOPFTask` day-ahead dispatch `flow0`, real-time `_evaluate` overload `t`, and **`omc_halfspaces()` 100% coverage of all severe blackouts** on a synthetic phase-shifted cycle grid (zero false negatives across 2,000 random draws)!
     - Verify `topology_agnostic_maintenance` recomputes exact post-outage `f_shift` on a synthetic phase-shifted grid with `degree >= 3`!
   - **Zero-shift bit-for-bit identity test**: verify `_confirmation_grid` on `case57` matches `load_pglib_case(CASE57)` bit-for-bit (`f_shift == 0`, identical `PTDF`, `Corr_heat`, `flow0`, `evaluate`, `omc_halfspaces`).
2. Update existing tests in `test_confirmation_protocol.py` for `confirm_v1.1a` (including verifying tampered `03_failed_terminal_prepare_receipt_confirm_v1_1.json` or non-empty `finished` in prior receipt raises `PermissionError`, AND verifying `verify_confirmation_unlock` passes on the real on-disk `phase2_v22_summary.json`!).

## Verification Before Finishing
1. Run `python3 -m pytest -q ArchiveSubspaceIS/tests/` (ALL tests must pass!).
2. Verify `run_phase2_v22_study.source_provenance()["source_code_sha"] == "1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360"`.
3. Verify `verify_confirmation_unlock` passes against real `ArchiveSubspaceIS/results/phase2_dev_v22/{phase2_v22_summary.json,frozen_transfer_predictor_v22.json}` (`require_live_release=False`).
4. Verify `git diff --name-only` touches ONLY the 3 whitelisted files (plus the pre-existing uncommitted files).
