# Neon Harness Surgical Fix Contract — Paper 3 Stage P (Stage-2 Escalation: Codex `gpt-6.2-astra @ ultra`)

## 1. Escalation Context & Post-Mortem
Two consecutive Tier-1 Codex `read-only` audits in Round 6 (`02_codex_audit.md` -> Neon fix -> `02b_codex_recheck.md`) left **3 P0s and 5 P1s** open. Per `research-relay-workflow` §2B Stage-1 escalation (`> 2` P0 audit rounds), Neon is escalating to **`Codex gpt-6.2-astra @ ultra` (`workspace-write`)** under this strictly scoped surgical contract.

Read BOTH:
- `workflow/03_diagnosis/batch_005_phase0v2_stage_d_discovery/attachments/Paper3_StageP_Review_Freeze_Contract.json`
- `workflow/03_diagnosis/batch_006_phase0v2_stage_p_build_and_clearance/02b_codex_recheck.md`

## 2. Strict File Whitelist & Hard Bans
- **ONLY allowed to edit**:
  1. `src/models/prequential_bank.py`
  2. `src/optimizers/stage_p_arms.py` (only if strictly needed; keep all algorithm/math semantics unchanged!)
  3. `experiments/run_stage_p_pilot.py`
  4. `experiments/dispatch_stage_p_cluster.py`
  5. `docs/02_stage_p_contract.md` (only if needed to keep spec aligned)
  6. `tests/test_stage_p_contracts.py`
- **STRICTLY FORBIDDEN (ZERO TOUCH)**:
  - Archived Phase 0 v1 files (`src/models/gp_core.py`, `src/models/l15_stalactite.py`, `src/optimizers/arms.py`, `experiments/run_phase0_kill_gate.py`, `experiments/dispatch_phase0_cluster.py`, ALL `src/benchmarks/*.py`) — MUST remain byte-identical to commit `78aa15ff`!
  - Paper 1 (`../SC-OLH-KG/`), Paper 2 (`../Bidirectional_Meta_Pruner/`), `workflow/ROADMAP.md`
  - NEVER change the frozen Stage P scientific contract (7 arms, seeds 20..39, budgets, tariffs, Student-t5 burn_in=8, HF15 S15 >= 1.0, no-reset commit, 100,000 PCG64(20261205) bootstrap, 5 conjunctive promotion gates, archived `f_ref + min_viol` terminal penalty).
  - NEVER launch live cluster jobs and NEVER run real benchmarks on confirmation seeds 20..39.

## 3. Exact 3 P0s + 5 P1s to Eliminate Completely (Neon Approved Fix Spec)

### P0-1 — Production dispatcher `verify_py` SyntaxError (`experiments/dispatch_stage_p_cluster.py:123–160`)
- **Defect**: Generated single-line Python string contains `; for p in (...): ...`, which is a Python `SyntaxError` on non-dry-run submission right after locking `run_dir` read-only.
- **Required Fix**:
  - Format `verify_py` cleanly as valid multiline Python (or use `assert all(not os.access(p, os.W_OK) for p in (...))` — even better, clean multiline Python with `\n` separators and `compile(verify_py, "<verify_py>", "exec")` verified in unit tests!).
  - Add a mocked non-dry-run test in `tests/test_stage_p_contracts.py` that runs `stage_and_submit_stage_p(..., dry_run=False)` with mocked `sched` & `subprocess.run` and actually executes/compiles the generated `verify_py` against a real temporary read-only staged directory!

### P0-2 — Pairing tolerances admit opposite feasibility outcomes (`experiments/run_stage_p_pilot.py:700–726`)
- **Defect**: `np.allclose(..., atol=1e-12)` between Adaptive and Fixed100 allowed `c3` to flip from `+4e-13` (infeasible) to `-4e-13` (feasible), manufacturing `A = 0.6875` vs `0.0` and turning `KILL` into `STAGE_P_PASS_PROMOTE_PHASE1`!
- **Required Fix**:
  - In `_verify_shard_cross_arm_invariants`:
    - Enforce **EXACT** bit-for-bit equality (`np.array_equal`) for deterministic paired `X_hi[:n_init]`, `f_hi[:n_init]`, `G_hi[:n_init]` across all 7 arms (Python 3 `json.dumps`/`json.loads` is exact IEEE-754 shortest round-trip!), AND exact per-entry feasibility boolean parity `np.array_equal(G_a <= 0.0, G_b <= 0.0)`!
    - Enforce **EXACT** `np.array_equal` for Adaptive vs Fixed100 `X_hi[:15]`, `f_hi[:15]`, `G_hi[:15]` (and full `X_hi`, `f_hi`, `G_hi` on stopped runs!), plus exact feasibility parity (`np.array_equal(ad_G <= 0.0, fx_G <= 0.0)`), AND exact `np.array_equal` for `X_hi[:n_init]` vs frozen `_sobol_sample(exp_dim, n_init, seed * 23 + 2)` (or check whether `_sobol_sample` round-trips bit-exact through `json.dumps`/`json.loads` — it does in Python 3!).
    - Also verify on stopped runs that Adaptive `recon_u["A"] == Fixed100 recon_u["A"]` and `terminal_penalized_score` match exactly!
  - Add regression test reproducing the `+4e-13 -> -4e-13` cheap `c3` flip on stopped Adaptive and confirming `INVALID_COHORT`!

### P0-3 — Forged purchase price `1.999999999` manufactures Gate 3 superiority (`experiments/run_stage_p_pilot.py:365–378, 1066–1073`)
- **Defect**: `math.isclose(ca_f, expected_ca, abs_tol=1e-12)` left default `rel_tol=1e-9` enabled! So `1.999999999` vs `2.0` passed and was fed directly into `compute_cost_integrated_utility`, manufacturing LCB `+1.76e-11 > 0` on a tie!
- **Required Fix**:
  - Check `ca_f` strictly with `rel_tol=0.0, abs_tol=1e-15` (actually exact equality `ca_f == float(nl_i) / float(r)` since both are float64 `100/50=2.0`, `500/50=10.0`, `600/50=12.0`, `100/100=1.0`, `500/100=5.0`, `600/100=6.0`, all exact binary integers!), AND
  - Construct canonical `canonical_purchase_events` with `cost_added = float(nl_i) / float(r)` (NEVER trusting submitted `ev["cost_added"]`!) and pass `canonical_purchase_events` into `compute_cost_integrated_utility`!
  - Audit ALL OTHER `math.isclose(...)` calls in `run_stage_p_pilot.py` so none silently inherit `rel_tol=1e-9` where exact/tight checks are required!
  - Add regression test reproducing the `2.0 -> 1.999999999` attack and confirming `INVALID_COHORT`!

### P1-1 — Malformed schema can escape `INVALID_COHORT` with `TypeError` (`experiments/run_stage_p_pilot.py:453–455, 801, 815–819, 912–918`)
- **Defect**: `seeds[0]=[]`, `cells[0].domain=[]`, `preq_expert_names=None` raised uncaught `TypeError`.
- **Required Fix**:
  - Check element types BEFORE calling `set(...)` or `tuple(...)` (`all(_is_strict_int(s) for s in manifest_seeds)` BEFORE `set(manifest_seeds)`; `isinstance(dom, str) and isinstance(reg, str)` BEFORE tuple-in-set; `isinstance(raw.get("preq_expert_names"), list)` BEFORE `tuple(...)`, same for `preq_null_indices`).
  - Wrap the entire manifest/shard inspection path in `aggregate_stage_p` cleanly so ANY unexpected malformed input type returns `INVALID_COHORT` rather than raising `TypeError`/`KeyError`/`AttributeError`.
  - Add regression tests for `seeds[0]=[]`, `cells[0].domain=[]`, and `preq_expert_names=None` confirming `INVALID_COHORT`!

### P1-2 — Incomplete & contradictory receipts pass (`experiments/run_stage_p_pilot.py:383–399, 470–510, 566–604, 694–714`)
- **Defect**: Accepted forged cached `terminal_best_feas`, forged HF15 `threshold`/`checkpoint_hf_call`/`per_con_dll`, forged Theorem B `per_con_bound_null_mix` / metadata, missing source digests (`lowfi_x_sha`, `lowfi_g_exp_sha`, `lowfi_x_sha_prefix100`, `lowfi_g_exp_sha_prefix100`), and HF11 forecast timestamp `pred_ts_monotonic` earlier than HF10 training response `obs_ts_monotonic`.
- **Required Fix**:
  - Reconcile `cached_u["terminal_best_feas"]` strictly against `recon_u["terminal_best_feas"]` (`None` iff infeasible; finite float matching within `1e-9` iff feasible).
  - Reconcile ALL fields of `cached_hf15`: `checkpoint_hf_call == HF15_CHECKPOINT`, `math.isclose(threshold, HF15_COMMIT_THRESHOLD, rel_tol=0.0, abs_tol=1e-15)`, `per_con_dll` matches freshly recomputed `recon_per_con_dll` (`atol=1e-10, rtol=1e-10`), `S15`, `committed`, `post_commit_reset is False`.
  - Reconcile ALL fields of `cached_tb`: `expert_names == list(exp_experts)`, `priors` matches `exp_priors`, `null_indices == list(exp_null_idx)`, `null_prior_mass` matches `trackers[0].null_prior_mass`, `per_con_bound_null_mix` matches `bound_nm`, `per_con_regret_vs_null_mix` matches `regrets`, `sum_regret_vs_null_mix` matches `sum(regrets)` (ensure `sum_regret_vs_null_mix`, `sum_bound_null_mix`, `final_weights`, `final_non_null_mass` are checked strictly and populated in synthetic helper too!), `all_hold == recon_thm_b_ok`, `final_weights`, `final_non_null_mass`.
  - Enforce required non-empty hex/string source digests (`lowfi_x_sha`, `lowfi_g_exp_sha` required non-empty str on source arms & `None` on source-free arms `SAAS-MAP-SCBO` / `PreqBank-NullFamily0`; `lowfi_x_sha_prefix100`, `lowfi_g_exp_sha_prefix100` required non-empty str on `PreqBank-Fixed100` & `PreqBank-Adaptive100to600` and `None` on others).
  - Enforce strict cross-step causal timestamps: initialize `prev_obs_ts = wall_by_hf[PREQ_BURN_IN - 1]` (burn-in completion timestamp!) and require `pred_ts_f >= prev_obs_ts - 1e-9` AND `obs_ts_f >= pred_ts_f` for EVERY step `t = 8..n_hi-1`! (Verify `stage_p_arms.py` naturally satisfies `t_burn_done <= pred_ts_init <= obs_ts_init <= pred_ts_next <= obs_ts_next` — it does because `time.perf_counter()` is monotonic!).
  - Add regression tests for every one of these forged/contradictory receipt attacks confirming `INVALID_COHORT`!

### P1-3 — Numerical guards still fail open (`src/models/prequential_bank.py:583–591, 1210–1225`)
- **Defect**:
  1. `sample_exact_psd` returned infinite draws for finite indefinite `np.full((4, 4), 8e307) - np.eye(4) * 7e307` (`cov + cov.T` overflows `1.8e308` or `eigh`/`scale` overflows!).
  2. `PrequentialExpertWeights(["E0a", "E0b", "E1"], null_prior=5e-324, null_indices=(0, 1))` divided `5e-324 / 2 -> 0.0`, producing `NaN` `null_log_weights`!
- **Required Fix**:
  1. In `sample_exact_psd`:
     - Symmetrize WITHOUT intermediate overflow: `cov_sym = 0.5 * cov_arr + 0.5 * cov_arr.T`.
     - If `cho_factor` succeeds, verify `np.all(np.isfinite(L))` and `np.all(np.isfinite(out))` (if not, raise `ValueError`).
     - In `eigh` branch: if `eigh` fails or returns non-finite `vals`/`vecs`, OR to avoid overflow in `eigh` on huge-scale matrices (`max_abs > 1e150`), scale `cov_scaled = cov_sym / max_abs` BEFORE `eigh`, check `min_eig_scaled < -tol * max(1.0 / max_abs, max_eig_scaled)` (actually `scale = max(1.0, max_eig)`, so in scaled units `scale_u = max(1.0 / max_abs, max_eig_scaled)` and `min_eig_scaled < -tol * scale_u` is mathematically identical without ANY overflow!!), AND if `max_eig * ...` overflows or final draws `not np.all(np.isfinite(out))` -> raise `ValueError("Covariance matrix is materially indefinite or overflows finite sampling")`!
     - Test specifically `sample_exact_psd(np.zeros(4), np.full((4, 4), 8e307) - np.eye(4) * 7e307, rng)` raises `ValueError`!
  2. In `PrequentialExpertWeights.__init__`:
     - Validate `np.all(np.isfinite(priors)) and np.all(priors > 0.0)` AFTER BOTH explicit `prior_weights` AND implicit `null_prior` split paths, AND validate `np.all(np.isfinite(self.log_weights)) and np.all(np.isfinite(self.null_log_weights)) and math.isfinite(self.null_prior_mass) and self.null_prior_mass > 0.0` (raising `ValueError` on any underflow!).
     - Test specifically `PrequentialExpertWeights(["E0a", "E0b", "E1"], null_prior=5e-324, null_indices=(0, 1))` raises `ValueError`!

### P1-4 — Collection is neither single-shot under race nor fail-closed on missing SHA (`experiments/dispatch_stage_p_cluster.py:240–291`, `experiments/run_stage_p_pilot.py:1217–1228`)
- **Defect**:
  1. Two concurrent `collect_stage_p` calls can both pass `if [ -e rem_summary ]` and run `aggregate` twice.
  2. If remote `sha256sum` line is absent (`rem_sha is None`), `collect_stage_p` still published pulled bytes!
- **Required Fix**:
  1. Atomically claim a permanent lock dir `mkdir <collect_dir>/.collect_claimed` on `node001` inside `pre_check` (atomic POSIX `mkdir` ensures at most ONE invocation ever runs `aggregate`, even under concurrent race; keep `.collect_claimed` permanently — only remove it if `pre_check` fails on `INCOMPLETE_COHORT` BEFORE running `aggregate`, or check `n_sh -eq 80` FIRST and then `mkdir <collect_dir>/.collect_claimed` atomically right before running `aggregate`!). Even cleaner: do the 80-shard check AND `mkdir <collect_dir>/.collect_claimed` AND `aggregate` inside ONE atomic remote shell command so a concurrent caller immediately hits `mkdir: File exists` BEFORE invoking `aggregate`!
  2. In `collect_stage_p`: ALWAYS require `rem_sha is not None` (`if rem_sha is None: raise RuntimeError("Remote aggregation did not emit required SHA-256 digest; refusing unverified transfer")`)!
  3. Add mocked concurrency/race & missing-SHA unit tests in `tests/test_stage_p_contracts.py`!

### P1-5 — Worker provenance & complete `STAGE_P_CODE_FILES` (`experiments/run_stage_p_pilot.py:86–98, 189–199, 1179–1209`, `experiments/dispatch_stage_p_cluster.py:23–34`)
- **Defect**:
  1. Worker `run-range` only checked `code_sha256`/`spec_sha256`/`jobs_sha256`, allowing invalid `manifest_schema_version=999`, empty `cells`, or tampered `run_id`.
  2. `STAGE_P_CODE_FILES` omitted imported executable files (`src/__init__.py`, `src/models/__init__.py`, `src/optimizers/__init__.py`, `src/benchmarks/rover_56d_mf.py`, `experiments/dispatch_phase0_cluster.py`).
- **Required Fix**:
  1. Add ALL imported executable modules (`src/__init__.py`, `src/benchmarks/__init__.py`, `src/benchmarks/base.py`, `src/benchmarks/nonpoly_50d.py`, `src/benchmarks/rover_56d_mf.py`, `src/benchmarks/stochnet_60d_mf.py`, `src/models/__init__.py`, `src/models/gp_core.py`, `src/models/l15_stalactite.py`, `src/models/prequential_bank.py`, `src/optimizers/__init__.py`, `src/optimizers/arms.py`, `src/optimizers/stage_p_arms.py`, `experiments/run_stage_p_pilot.py`, `experiments/dispatch_stage_p_cluster.py`, `experiments/dispatch_phase0_cluster.py`) to `STAGE_P_CODE_FILES`.
  2. Extract a shared `validate_stage_p_manifest(manifest, repo_root=P3_ROOT) -> List[str]` function validating ALL manifest contract fields (`manifest_schema_version`, `run_id`, `seeds`, `arms`, exact 4 unique `cells`, `expected_total_shards`, `n_init`, `n_cand`, `preq_burn_in`, `preq_df`, `hf15_checkpoint`, `hf15_commit_threshold`, `bootstrap_n_resamples`, `bootstrap_seed`, `code_sha256`, `spec_sha256`, `jobs_sha256`, and live digests).
  3. Call `validate_stage_p_manifest` in BOTH `aggregate_stage_p` AND `main()` `run-range` BEFORE executing any shard (fail closed on any violation)!
  4. Add a unit test verifying worker `run-range` rejects a manifest with `manifest_schema_version=999`, empty `cells`, or invalid `run_id` even when code/spec/jobs SHAs match!

## 4. Mandatory Verification Before Returning
Before finishing, you MUST run and pass ALL of the following:
1. `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=. python3 -m pytest -v -W error tests/test_stage_p_contracts.py tests/test_stage_d_and_prequential.py`
2. `PYTHONPATH=. python3 -m experiments.dispatch_stage_p_cluster submit --run-id stage_p_pilot_v1 --dry-run`
3. Verify byte-identity of ALL 9 archived Phase 0 v1 files against commit `78aa15ff` (`src/models/gp_core.py`, `src/models/l15_stalactite.py`, `src/optimizers/arms.py`, `experiments/run_phase0_kill_gate.py`, and all 5 `src/benchmarks/*.py`), plus `experiments/dispatch_phase0_cluster.py`.

Return a concise summary of exact edits made, test results, and proof that all 3 P0s + 5 P1s are closed with zero archived-file drift.
