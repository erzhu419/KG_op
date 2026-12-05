# Paper 3 (`Latent_Stalactite_BO`) — Round 6 Pre-Launch Clearance Handoff (`Stage P` 80-Shard Pilot)

- **Repository**: `https://github.com/erzhu419/KG_op`
- **Isolated Branch**: `paper3/latent-stalactite-bo` (zero edits to Paper 1 `SC-OLH-KG/`, Paper 2 `Bidirectional_Meta_Pruner/`, or archived Phase 0 v1 files)
- **Prior Sign-Off**: `STAGE_D_PASS_FREEZE_STAGE_P` @ commit `78aa15ffa1dee65cc02549da841453ab926dafff` (`Paper3_StageP_Review_Freeze_Contract.json`)
- **Requested Verdict**: Pre-launch clearance (`GO` / `HOLD` / `NEEDS_FIX`) to execute the frozen **80-shard Stage P pilot** (`run_id = stage_p_pilot_v1`) on `node001–node006`.

---

## 1. Exact Frozen Digests (`run_id = stage_p_pilot_v1`)
- **`code_sha256`** (17 executable modules, covering all direct & transitive project imports):
  `27717ff0f95afd0fecf635fdec9fd7781ca61154b8ae6f5e5b1e42b364b04caa`
- **`spec_sha256`** (`docs/02_stage_p_contract.md`):
  `6eb7e842ae82d24d1693374517097caab2b395f5e4164e94f6c90d7682b62057`
- **`jobs_sha256`** (canonical 80-shard `jobs.jsonl`, seeds `20..39` × 4 frozen cells):
  `38660e5f0fb6da976822f51321ba37b0e3a50c9a1c8ab5b158da1a2b3f7f6f10`
- **Archived Phase 0 v1 Byte-Identity**: **10 / 10** files (`gp_core.py`, `l15_stalactite.py`, `arms.py`, `run_phase0_kill_gate.py`, `dispatch_phase0_cluster.py`, and all 5 `src/benchmarks/*.py`) verified byte-identical to `78aa15ff`.

---

## 2. Implementation Summary vs Amended Stage P Freeze Contract
Implemented strictly additively across:
- `src/models/prequential_bank.py` (public `sample_exact_psd`, overflow-safe extreme-scale eigendecomposition & prior normalization, `_fast_logsumexp`, `math.lgamma`)
- `src/optimizers/stage_p_arms.py` (all 7 frozen arms, shared `make_stage_p_objective_gp()`, shared `sample_gp_joint()`, exact zero-call `eval_cheap_stochnet_g3()`, query-index-keyed `IndexedLowFiAdapter` with `exp_cons`-first slicing, literal pre-response HF9/10 & sequential BO forecast timing + `model_version` receipts, archived `f_ref + min_viol` terminal penalty, uninterrupted no-reset HF15 `S15 >= 1.0` commit)
- `experiments/run_stage_p_pilot.py` (80-shard worker + shared full manifest validator + fail-closed raw-receipt aggregator + exact paired `PCG64(20261205)` `100,000`-resample bootstrap + all 5 conjunctive promotion gates)
- `experiments/dispatch_stage_p_cluster.py` (atomic exclusive claim, `.staging_*` -> `chmod -R a-w` -> `mv -n` -> `chmod a-w <run_dir>`, remote digest & read-only check against local expected digests, live free-physical-core `submit-cpu-batch`, single-shot atomic-lock 80/80 completion collection with fail-closed SHA-256 verification)
- `docs/02_stage_p_contract.md` and `tests/test_stage_p_contracts.py`

### Mapping to All 12 Build Acceptance Checks
1. **Check #1 (80 unique shards, 7 exact arms, immutable manifest)**: Shared `validate_stage_p_manifest` enforced in both worker `run-range` and `aggregate_stage_p`; 17-module `code_sha256`, `spec_sha256`, `jobs_sha256`, `run_id`, `n_cand=600`, `budget_B`, `cost_ratio`, `f_ref`, `f_good`, `has_cheap_g3`, and sealed `chmod a-w <run_dir>` verified against local expected digests before submission.
2. **Check #2 (Raw-receipt reconstruction & forgery rejection)**: Reconstructs `A`, terminal utility/feasibility/best feasible/penalized score (`f_ref + min_viol`), cost-to-first-feasibility, and canonical tariffs (`cost_added == n_low / r` exact, passed canonically into utility integral) strictly from raw `f_hi`, `G_hi`, `purchase_events`. Rejects missing/extra/duplicate/malformed/duplicate-key/non-dict/nonfinite inputs, forged caches, cross-arm `X_init`/`f_init`/`G_init` mismatches, and `1e308` summary overflows -> `INVALID_COHORT`.
3. **Check #3 (Pre-observation densities, versions, timing, fresh `S15` & Theorem B)**: HF9 & HF10 evaluated literally one-by-one AFTER fitting on `[:8]` / `[:9]` and saving forecasts + monotonic timestamps (`pred_ts_monotonic <= obs_ts_monotonic`, causal across steps, `n_train_hf == t`, `model_version == prefix_{pv}__hf_{t}`). Recomputes `S15` strictly from freshly recomputed `lp_re` (rejecting any sub-tolerance `1e-9` boundary flip) and reconciles full Theorem B & HF15 metadata.
4. **Check #4 (Excluded low-fi `c3` perturbation & `c3=NaN` noninterference)**: `IndexedLowFiAdapter` calls `_eval_lowfi_impl` and slices `exp_cons` BEFORE finiteness validation or storage; tested on `PreqBank-Adaptive100to600` through HF15+commit with both huge finite `c3 = 1e6+777` and `c3 = NaN` -> bit-identical `lowfi_g_exp_sha`, `X_hi`, `f_hi`, `G_hi`, `preq_step_receipts`, `S15`, and `committed`.
5. **Check #5 (Exact algebraic `g3` with zero simulator calls)**: `eval_cheap_stochnet_g3` matches full oracle `G[:, 3]` to `1e-14` with `eval_highfi_raw`, `eval_lowfi_raw`, `_eval_lowfi_impl`, and `_simulate_batch` monkeypatched to raise.
6. **Check #6 (All-7-arm shared SAAS objective & TR parity)**: Live execution of ALL 7 arms on shared feasible 10-point history verified bit-for-bit identical `tau_hat`, `lengthscales`, `anchor`, `tr.length`, `ls_ref`, `X_cand`, `obj_mu`, `obj_cov`, and `f_draw` at `t=10`, plus explicit `_SCBOTrustRegion` state transition arithmetic.
7. **Check #7 (`Adaptive == Fixed100` pre-commit & stopped, zero-reset commit)**: Bit-exact (`np.array_equal`) equality enforced across `X_hi`, `f_hi`, `G_hi`, feasibility masks, and `preq_step_receipts` (`mu`, `var_obs`, `lp_t5`, `weights_before`, `weights_after`) through HF15 (and full run + `A` + terminal penalty when stopped), plus cross-arm `prefix600` digest parity when committed. Post-commit step `t=15` switches `prefix_version` to `600` while retaining exact `weights_before == weights_after[t=14]` and uninterrupted per-constraint Theorem B (`<= log(1/0.80)`).
8. **Check #8 (Unified zero-jitter PSD sampler)**: Shared `sample_gp_joint` -> `sample_exact_psd` rejects `diag(1, -1)`, NaN/Inf/negative `neg_eig_tol`, nonfinite mean/cov, and extreme finite indefinite `np.full((4,4),8e307)-np.eye(4)*7e307`; clips only declared tiny numerical-roundoff negatives.
9. **Check #9 (Weight tracker numerical rejection)**: Rejects NaN/Inf scores, negative/NaN priors, and underflowing implicit prior splits (`null_prior=5e-324` with 2 nulls); handles finite extreme `[1e308, 1e308]` via log-space normalization -> `[0.5, 0.5]`.
10. **Check #10 (Utility edge cases & exact gate boundaries)**: Tests purchase gaps carrying incumbent, ties, worse feasible points, `[0,1]` clipping, exact-budget jump (`c == B`), infeasible archived penalty `f_ref + min_viol`, exact gate boundaries (`G2` at `-0.03`, `G3` at `0.0`, `G4` at `150` vs `175`, `G5` at `-0.45`), and release controls refusing promotion if `verify_live_digests=False` or `n_bootstrap != 100_000`.
11. **Check #11 (Seeds 20–39 untouched; single-shot completion-only collection)**: Zero real benchmark calls on seeds `20–39`; atomic `mkdir <collect_dir>/.collect_claimed` enforces single-shot collection strictly at `80/80` shards under concurrent races, locks `shards/` + `collect/` read-only, and requires exact remote `sha256sum` match before local publication. Reports `mean_low_cost`, `wall_sec_lowfi_fit_mean`, `prefix_wall_sec_hf15_mean`, and `prefix_wall_sec_by_hf_step_mean`.
12. **Check #12 (Actual noisy low-response chunking invariance)**: Verified bit-for-bit `eval(0,100) + eval(100,600) == eval(0,600)` on ALL 4 cells (`RotatedRing50D` R1/R3 & `StochNet60D_MF` R1/R3).

---

## 3. Forensic Audit Trail, Escalation & Verification Evidence
- **Codex Audit 1 (`02_codex_audit.md`, `gpt-6.2-sol @ ultra`, read-only)**: 4 P0 / 4 P1 -> Neon patched.
- **Codex Audit 2 (`02b_codex_recheck.md`, `gpt-6.2-sol @ ultra`, read-only)**: 3 P0 / 5 P1 -> Escalated per workflow rule (2 consecutive P0 rounds) to **Stage-2 `Codex gpt-6.2-astra @ ultra` (`workspace-write`)** (`02c_neon_astra_harness_prompt.md` -> `02d_astra_fix_report.md`).
- **Codex Audit 3 (`02e_codex_final_clearance.md`, `gpt-6.2-sol @ ultra`, independent read-only)**: Confirmed **8/8 prior findings closed** and **10/10 archived files byte-identical to `78aa15ff`**. Raised 4 new synthetic-forgery edge cases: Neon accepted and fixed 3 (`np.array_equal` on paired `preq_step_receipts`, arm `n_cand`/scalar & `prefix600` digest checks, `1e308` summary overflow guard) and documented triage (`04_triage_decision.md`) downgrading raw-receipt post-HF15 `g3` oracle replay inside the aggregator to P2 (out of scope of Check #2; Check #5 + immutable sealed shards cover live integrity).
- **Local Verification (post-final-hardenings)**:
  - `OMP/OPENBLAS/MKL/NUMEXPR=1 pytest -v -W error tests/test_stage_p_contracts.py tests/test_stage_d_and_prequential.py`: **`32 passed in 303.85s`** (`0` warnings, `0` failures).
  - `python3 -m experiments.dispatch_stage_p_cluster submit --run-id stage_p_pilot_v1 --dry-run`: **`total_items=80, free_physical=380/576, global_waves=1`** across `node001–node006` (no `--use-total-cores` flag exposed).
  - Archived Phase 0 v1 suite (`tests/test_phase0_wiring_and_contracts.py`) previously passed `14/14` under `-W error`, and all 10 archived files remain byte-identical to `78aa15ff`.

---

## 4. Specific Ask for ChatGPT `6 Pro` Max
Please inspect the pushed commit on `https://github.com/erzhu419/KG_op` (branch `paper3/latent-stalactite-bo`) against `Paper3_StageP_Review_Freeze_Contract.json` and `docs/02_stage_p_contract.md`:
1. Confirm whether there are any remaining **real scientific, statistical, accounting, or execution blockers** before launching the frozen 80-shard Stage P pilot (`stage_p_pilot_v1`, seeds `20–39`, 1 wave on `node001–node006`).
2. Issue an explicit pre-launch verdict: **`GO_LAUNCH_STAGE_P`** (if cleared to run `stage_p_pilot_v1` as frozen) or **`HOLD_STAGE_P`** (listing only concrete, high-signal blockers with exact `file:line` references).
