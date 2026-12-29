# Round 3 Triage & Convergence Decision (`batch_003_phase2_dev_v21`)

- **Date**: 2026-12-29
- **Round 3 Executed SHA**: `e4e410bdacdde3bc27279b340cf004e4ef458a64` (Dossier SHA: `579fc59da0a485388aca8d5e2b29df913b66772b`)
- **Review Sources**:
  - Tier 1 (`read-only` Codex `gpt-6.3-astra @ ultra` re-audit): `02_codex_reaudit.md` (`P0_COUNT: 0`)
  - Tier 2 (ChatGPT Web `6.3 Astra Pro` max, reused canonical tab `ArchiveSubspaceIS-code-gpt`): `03_web_diagnosis.md`, `attachments/ArchiveSubspaceIS_R3_delta.md`, `attachments/ArchiveSubspaceIS_R3_checks.py` (no downgrade, all attachments verified)
- **Verdict**: `REVISE_THEN_RUN_FRESH_DEV` (`GO for v2.2 fresh dev`, `HOLD sealed confirmation until frozen v2.2 all-pass`, `v2.1` preserved transparently as `FAIL_PRESERVED`).

---

## 1. Independent Neon Verification of Round 3 Claims & Prospective Sizing (Historical `suite_seed=2027` Only)

1. **Reproduced `ArchiveSubspaceIS_R3_checks.py`**:
   - `certificate`: **27/27 PASS** (`p_raw_upper = 1.181581`, `p_cv_upper = 1.182356`, `cvar_99_upper = 1.229715 < 1.25`).
   - `power`: Reproduced exact fixed-margin TOST power (`T=12: 17.4%`, `T=24: 65.7%`, `T=32: 83.0%`, `T=48: 96.2%`) and ideal KF49 shift fallback replay sizing (`B=128: R=204` for 90% power on `U_95 <= 1.25`).
2. **Prospective Verification on Historical `suite_seed=2027` (Zero Access to `suite_seed=2028` or Sealed Splits)**:
   - **`KF49` aligned scalar (`focused_G_C_sqrt` + `radius_mult=1.45` vs `axis_aligned_matched_rank` with identical `sqrt + 1.45` vs `as_dis_sym0`)**:
     - `B=128`: `sqrt_145` abst `1.5%`, `p_cv 3.06×`, `CVaR 5.27×` (`5.66×` vs `axis_145` which abstained `100%`; `1.12×` vs `sym0`).
     - `B=256`: `sqrt_145` abst `0.0%`, `p_cv 2.61×`, `CVaR 5.95×` (`2.88× / 6.30×` vs `axis_145`; `1.09×` vs `sym0`).
     - `B=512`: `sqrt_145` abst `0.2%`, `p_cv 3.39×`, `CVaR 5.10×` (`3.41× / 5.09×` vs `axis_145`; `1.17×` vs `sym0`).
   - **`G4` `KF49` balanced 48-task R&S relative TOST (`focused_G_C_sqrt` + `1.45` vs `omc_structural_trigger_is`, 6 tasks × 8 odd sign patterns, 80 replays)**:
     - 48-task means: `sqrt_145 = 0.14067`, `OMC = 0.13681`, `MC = 0.19289` (`D = +0.00387`, `SD(D) = 0.02444`, `0.15*M = 0.02893`).
     - Exact paired relative contrasts `U_95(D - 0.15 M) = -0.01706 < 0`, `U_95(-D - 0.15 M) = -0.02379 < 0` (**PASS**).
     - Bootstrap prospective power at `T=48`: **`100.0%`** at observed `D` and **`100.0%`** at `D=0` (`T=32`: `100.0%`; `T=24`: `99.9% / 99.7%`). Locked **`T_rs_kf49 = 48`** (separate from 12-task scalar panel).
   - **`G5` empirical-shift unified conjunction (`B=128`, hardest budget)**:
     - `KF49` (3 tasks): `R=80` fails (`U95(xG) = 1.255 > 1.25`, `U975(G-Y)[cvar] = +0.075`); `R=240` and `R=320` PASS all 3 metrics (`R=320`: `U95(xG) = [1.165, 1.165, 1.146] <= 1.25`, `U975(G-S) = [-2.606, -2.621, -0.126] < 0`, `U975(G-Y) = [-1.792, -1.793, -0.024] < 0`).
     - `Supply-80` (15 tasks): `R=320` passes all 3 metrics cleanly (`U95(xG) = [1.181, 1.181, 1.139] <= 1.25`, `U975(G-S) = [-3.192, -3.183, -0.067] < 0`, `U975(G-Y) = [-2.639, -2.637, -0.054] < 0`).
     - Locked **`shift_replays = {"ieee118": 80, "kf49": 320, "supply80": 320}`** with `20,000` paired whole-replay-vector bootstraps.

---

## 2. Accepted Actions for Round 4 (`v2.2` Frozen Dev + Two-Domain Confirmation Dry-Run)

| Priority | Item | Decision | Implementation Target |
| :---: | :--- | :--- | :--- |
| **P0-1** | Freeze single primary **`focused_G_C_sqrt`** with pilot-only **`radius_mult = 1.45`** (capped at `4.0`), `pilot_width = 0.35`, `n0 = (16,24,24)`, `h = (3,4,4)`, fixed `alpha = 0.10`. Prune `adapt_alpha`. Remove 4-way challenger auto-promotion. | **ACCEPT** | `gates_and_estimators.py`, `protocol_manifest_v2_2.json`, `scripts/run_phase2_v22_study.py` |
| **P0-2** | Implement revised **`G1`** (replay-level $L \le U + 10^{-10}\max(1,|L|,|U|)$, separate SEs, 8-block independent reference primary + full-bank sensitivity, `z_L <= 2.0, z_U >= -2.0`), **`G4`** (48-task balanced KF49 R&S panel + paired relative TOST $U_{0.95}(D - 0.15M) < 0$ & $U_{0.95}(-D - 0.15M) < 0$), and **`G5`** (unified empirical-shift conjunction + 20,000 paired bootstraps + `shift_replays = {ieee118:80, kf49:320, supply80:320}` + common-noise exact-null pilot-invariance audit). | **ACCEPT** | `scripts/run_phase2_v22_study.py`, `tests/test_v22_protocol.py` |
| **P0-3** | Give matched-axis and tuned-axis baselines identical `G_C_sqrt` + `1.45` pilot geometry, cap, width, schedule, defensive mass, and CV code; add radius-matched CE sensitivity (`archive_projected_ce_is_r145`) alongside registered CE. | **ACCEPT** | `baselines.py`, `scripts/run_phase2_v22_study.py` |
| **P0-4** | Freeze separate two-domain confirmation protocol (`protocol_manifest_confirm_v1.json`) and dry-run `scripts/run_sealed_confirmation.py --dry-run-dev` on `case57` / `case118` + `KF49 1999–2010` fixtures (zero access to `case300` or `>=2011`; unconditionally forbid `2011–2017`). | **ACCEPT** | `protocol_manifest_confirm_v1.json`, `benchmarks/confirmation_domains.py`, `scripts/run_sealed_confirmation.py` |
| **P0-5** | Execute one genuinely fresh `v2.2` dev sweep (`suite_seed=2028`, `stream_seed=20261231`) after independent `read-only` Codex `P0=0` audit. Preserve `run_phase2_dev_study.py` (`v2.1`) untouched. | **ACCEPT** | Cluster (`node001–node006`, 96 shards + atomic reduce) |
| **P1-1** | Freeze dev transfer-benefit predictor normalization, coefficients, and threshold (`frozen_transfer_predictor_v22.json`); compare directly against simple `H >= h_min` classifier and report sensitivity excluding exact-null controls. | **ACCEPT** | `scripts/run_phase2_v22_study.py` |
| **P1-2** | Add controlled partial-overlap sensitivity sweep (reporting empirical activation change vs Gaussian TV bound $2\Phi(D/2)-1$) and retain `omc_kf49_pair_intersection` prominently. | **ACCEPT** | `scripts/run_phase2_v22_study.py` |
| **P2** | Retain P1 cluster Q75 pilot radii (`focused_G_C_sqrt_p1_q75`, using pre-shrinkage ray labels) and `focused_G_C_adapt` as clearly labeled explanatory ablations. | **ACCEPT** | `subspace.py`, `gates_and_estimators.py`, `scripts/run_phase2_v22_study.py` |

---

## 3. Sealed-Confirmation Unlock Policy (Strict)
Per Round 3 conditional authorization: if and only if (1) all P0/P1 items above pass `read-only` Codex `P0=0` audit + unit/failure-path tests + `--dry-run-dev` confirmation dry-run, AND (2) the single frozen primary `focused_G_C_sqrt` (`radius_mult=1.45`) passes **100% of `G1–G5`** on the fresh `suite_seed=2028` `v2.2` cluster sweep with zero manual overrides, we are authorized to execute the single-shot sealed confirmation (`PGLib IEEE-300` & `KF49 2018–2025`) without an extra methodology round. Any single gate failure keeps sealed confirmation locked.
