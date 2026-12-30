# Round 5 Neon Triage & Code-Stage Closure Decision (`batch_005_confirm_v11_amendment_and_rehearsal`)

- **Date**: 2026-12-30
- **Executed Frozen Confirmation Release**: `14ac04dc8908cfb9348d144880ae72bc534d6a69` (`confirm_v1.1b`, `confirm_code_sha = ba6e4ccf...`, `v2.2` frozen `source_code_sha = 1b7fd67c...` untouched, frozen Paper 4 v1 tree `4c433236...` untouched)
- **Completed Live Reservation Receipt**: `06_completed_live_reservation_receipt_confirm_v1_1b.json` (SHA-256 `5487ed5c...`, 242/242 distinct stages completed, 0 pending, `incidents: []`, `confirmation_summary.json` SHA-256 `44c864fe...`)
- **ChatGPT Web `6.3 Astra Pro` (max) Sign-Off**: `03_web_diagnosis.md` & `attachments/ArchiveSubspaceIS_R5_handoff.md` -> **`APPROVE_CODE_STAGE_COMPLETE`**, **`paper_writing_relay: APPROVED`**, **`sealed_confirmation: PERMANENTLY_CLOSED`**, **`post_hoc_confirmation_reruns: 0`**, **`optional_archive_diagnostic: APPROVED_READ_ONLY`**.

---

## 1. Independent Verification of Every Round 5 Web Claim & Correction

All numerical and methodological findings from `6.3 Astra Pro` (max) were independently verified by Neon against local `ArchiveSubspaceIS/results/confirm_v11b_live/confirmation_summary.json` and `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py`:

| Round 5 Item | Neon Verification Against Local Ledger/Code | Triage Decision |
|---|---|---|
| **Closure & Dual Scorecards** (`confirm_v1.1b`: `C1, C5 PASS; C2–C4 FAIL`; `confirm_v1.0`: `C1 PASS; C2–C5 FAIL`) | Exact match (`all_passed = False` on both scorecards). Zero post-hoc confirmation reruns, zero tuning, zero challenger promotion. | **ACCEPT** — Permanently close sealed confirmation & Code Loop (`code_stage_complete = true`). |
| **Exposition Lemma + Raw Probability Break-Even Criterion** ($(B-n_0)\operatorname{MSE}(\hat\mu_g) = (J_g^2 - \mu_g^2) + J_g^2 \mathbb{E}_\Pi \chi^2(q_g^\star \| q_\Pi)$; $m < 1 - \frac{n_0}{B}(1-p) = 0.9382$ at median $\hat p = 0.3406, B=256, n_0=24$) | Verified algebraically; observed $\hat m = 1.47\text{--}2.03 > 1 > 0.9382$ directly explains raw probability deterioration, paired with Round 4 clipped-CV bound $\operatorname{MSE}(\hat p_{\rm cv}) \ge 0.9801 \operatorname{MSE}(\hat p_{\rm raw})$. | **ACCEPT** — Adopt as central unifying theoretical exposition in the *Operations Research* manuscript. |
| **Correction 1 (`share_small` exact definition)** | Verified in `run_sealed_confirmation.py#L868-L911`: $\sum W_{\Pi i} \mathbf{1}\{0<L_i\le\hat\eta\} / \sum W_{\Pi i} \mathbf{1}\{L_i>0\}$ is the weighted share of the estimated raw indicator second moment from moderate losses (`98.0%–99.7%`), NOT a hit-count or CVaR fraction. | **ACCEPT (MANDATORY FIX)** — Use exact wording throughout manuscript & tables. |
| **Correction 2 (Pooled harmonic CVaR qualification & `B=512` reporting)** | Verified in `confirmation_summary.json`: across 16 common arms at `B=256`, `focused_G_C_sqrt` = `6.9037` (`IEEE 7.222, KF49 6.612`, min `6.612`), narrowly ahead of `focused_G_C_adapt` = `6.8621` (`IEEE 7.305, KF49 6.470`, min `6.470`); `sym0` equal-domain LCL95 = `0.961` precludes statistically established overall superiority. Verified `B=512` IEEE-300 (`focused_G_C_sqrt 2.3485`, `sym0 3.1778`, `archive_ce 5.1615`, `axis_aligned_tuned_rank 19.6223`, worst task `ieee300-target-4` ratio `1.6854` -> VRF `0.5933` / `0.5866` on replays 1–80). | **ACCEPT (MANDATORY FIX)** — Present `6.90×` as descriptive point estimate, give archive-selected `axis_aligned_tuned_rank` equal prominence, and report `B=512` transparently. |
| **Correction 3 (Zero-shot predictor confounding check)** | Verified exact confusion matrix across 135 cells: `TP=107, TN=25, FP=1, FN=2` (`132/135 = 97.78%`; `128`: `36/9/0/0`; `256`: `36/9/0/0`; `512`: `35/7/1/2`, FP=`ieee300-target-4` `0.5866`, FNs=`ieee300-null-0.010` `1.0027` and `kf49_null_0.010` `1.0136`). A retrospective benchmark-membership rule matches `132/135`. | **ACCEPT (MANDATORY FIX)** — Explicitly report confounding check; claim prospective agreement with CVaR gain labels, NOT incremental within-regime discrimination. |
| **Archive Retention Asymmetry** (`ieee300`: `2,460 = 12*205` cap saturated vs `kf49_2018_2025`: `621 / 49,152 = 1.26%`) | Verified directly in `prepared_archives` metadata (`n_tail = 2460` vs `621`, `archive_calls = 49152` each). | **ACCEPT** — Include as zero-cost empirical mechanism observation (clearly not causal proof). |
| **Custody & Solver Fallback Disclosures** (`3` live launches, `2` pre-reduction terminal failures, `1` completed reduction; HiGHS 5-step fallback `4 x 1e-8 + final 1e-6`) | Verified in `confirmation_domains.py#L757-L841`: `tol = 1e-8` on first 4 scaled attempts, `1e-6` on final dual-simplex attempt; per-call fallback invocation count is not logged (disclose usage as unknown). | **ACCEPT (MANDATORY FIX)** — Include exact custody & solver-fallback disclosures verbatim in methods/appendix. |
| **Optional Read-Only Archive Geometry Table** (`ArchiveSubspaceIS_R5_geometry.py`) | Executed strictly read-only via `scheduler.run_on` against untouched cluster `confirm_v11b_live` banks; all SHA-256 digests (`prepared.json = c045b801...`, `code_sha = ba6e4ccf...`, both `.npz`) verified. Results saved in `07_exploratory_archive_geometry_table.md`: `ieee300` effective count **`6.11 / 191 (3.20%)`**, `C_3 = 0.5081`, `C_8 = 0.8287` (`score share = 0.9412`); `kf49_2018_2025` effective count **`22.12 / 49 (45.13%)`**, `C_3 = 0.1709`, `C_7 = 0.4616` (`score share = 0.7312`). | **ACCEPT** — Include as single exploratory appendix table covering both domains with latent-Gaussian-coordinate caveats. |

---

## 2. Final Manuscript Positioning & Claim Hierarchy (Handed Off to `paper-writing-relay`)

- **Approved Title**: *When Should a Simulation Archive Guide Rare-Event Sampling? Projection, Tail Severity, and the Cost of Transfer under Small Budgets*
- **Target Venue**: *Operations Research* (`tier_s`, English LaTeX, anonymous submission)
- **Three Organizing Scientific Questions**:
  1. *When does archive guidance help?* (`CVaR_99` MSE gains of `7.22×` on `IEEE-300` and `6.61×` on `KF49 2018–2025` at `B=256`, vs probability deterioration on non-rare `IEEE-300` explained by the unified projection/mismatch lemma and $m < 1 - \frac{n_0}{B}(1-p)$ break-even rule + clipped-CV bound).
  2. *When does subspace rotation help over coordinate selection?* (`KF49` `6.98×` rotated advantage over matched axes on delocalized `22.12/49` archive geometry vs `IEEE-300` `0.94×` matched-axis ratio and `22.20×` tuned-axis performance on concentrated `6.11/191` archive geometry).
  3. *When does tail-risk estimation efficiency translate into decision efficiency?* (`KF49` 48-task R&S regret reduced `-73.5%` vs MC (`0.1102 vs 0.4156`), yet `+40.0%` above white-box structural `OMC` (`0.0787`) and pair-intersection `OMC` (`0.0463`); `IEEE-300` near-tie tolerance saturation).
- **Hard Boundaries for Paper Loop**:
  - Zero new confirmation simulations, zero post-hoc tuning, zero replacement of primary arm.
  - Report both `confirm_v1.1b` and `confirm_v1.0` scorecards honestly (`all_passed = False` on both).
  - Keep `MetaPrior_FourPillars/` (`4c433236...`) and frozen `v2.2` code (`1b7fd67c...`) at `0 bytes diff`.

---

## 3. Code-Stage Closure Verdict

- `code_stage_complete`: **`true`**
- `sealed_confirmation`: **`PERMANENTLY_CLOSED`**
- `next_phase`: Hand off to **`paper-writing-relay`** upon user confirmation of manuscript framing & author metadata.
