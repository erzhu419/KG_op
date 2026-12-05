# Neon Surgical Fix Contract — Round 2 Hardening (`C2-P0-1..4`, `C2-P1-1..4`)

You are executing a strictly scoped **surgical hardening fix** (`workspace-write`) authorized by Neon Coordinator after Round 1 Tier-1 Audit (`02_codex_audit.md`).

## Strict Allowed File Whitelist (DO NOT EDIT ANY OTHER FILE!)
1. `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/src/models/causal_blanket_gp.py`
2. `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/experiments/run_c2_qual_probe.py`
3. `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/experiments/dispatch_c2_cluster.py`
4. `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/docs/01_literature_and_theory_brief.md`
5. `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket/tests/test_c2_wiring_and_contracts.py`

**HARD BANS**:
- Do NOT edit `workflow/ROADMAP.md`, `src/benchmarks/network_benchmarks.py`, `src/optimizers/fnbo_arms.py`, or ANY frozen directory (`SC-OLH-KG/`, `Bidirectional_Meta_Pruner/`, `Latent_Stalactite_BO/`).
- Do NOT weaken or delete any existing test or change the scientific benchmark/algorithm/pass-bar definition.
- NEVER run multi-seed sweeps or live remote cluster submits (`--dry-run` only!).

## Exact Approved Defects to Close (ALL 8)

### P0 Fixes
- **C2-P0-1 (`run_c2_qual_probe.py`)**:
  - In `aggregate_c2_qual_probe(..., allow_custom_cohort: bool = False)`:
    - Always reject duplicate seeds (`len(set(seeds)) != len(seeds)`), invalid/duplicate cells, wrong arms, or mismatched canonical `jobs_sha256` (independently recompute `compute_jobs_sha256(build_c2_jobs_payload(seeds))` and verify `manifest["jobs_sha256"]` equals it!).
    - When `allow_custom_cohort=False` (the default AND the ONLY mode used by CLI `aggregate`): strictly require the exact frozen qualification contract (`cells == C2_CELLS`, `seeds == list(C2_QUAL_SEEDS)` = `0..9`, `arms == list(C2_ARMS)`, `budget_B == DEFAULT_BUDGET_B` (50), `n_init == DEFAULT_N_INIT` (15), `t_warm == DEFAULT_T_WARM` (10), `n_cand == DEFAULT_N_CAND` (384), `expected_total_shards == 60`). Any mismatch returns `INVALID_COHORT`.
    - When `allow_custom_cohort=True` (for fast unit-test mini-cohorts ONLY): allow valid smaller budgets/seeds, STILL validate all receipts/integrity, and return `verdict = "TEST_COHORT_NON_QUALIFYING"` (NEVER a production qualification verdict!).
- **C2-P0-2 (`run_c2_qual_probe.py`)**:
  - In `_verify_arm_receipt`:
    - Strictly verify that `X_obs`, `f_obs`, `g_exp_obs`, `g_cheap_obs`, and `Y_obs` contain ONLY real finite numbers (reject JSON `null`, `bool`, `str`, `NaN`, `Inf` explicitly before/after array conversion — write a strict helper `_strict_float_array(raw, expected_shape, name)`!).
    - Re-run `benchmark.evaluate_batch(X_obs)` inside `_verify_arm_receipt` to verify ALL four outputs (`Y_obs`, `f_obs`, `g_exp_obs`, `g_cheap_obs`) match the deterministic simulator to **`< 1e-12`**, AND verify `X_obs` stays in `[0, 1]` and `np.all(g_cheap_obs <= 1e-12)`.
    - Tighten `Phi(X_obs, Y_obs)` verification tolerance from `1e-10` to **`1e-12`**.
- **C2-P0-3 (`causal_blanket_gp.py`, `run_c2_qual_probe.py`)**:
  - In `student_t_log_predictive_density`: strictly validate that `y_true`, `mu`, `var_obs` are finite AND `np.all(var_obs > 0.0)` (raise `ValueError` on `var_obs <= 0` or non-finite inputs instead of silently flooring negative variances!).
  - In `_verify_arm_receipt` (for `Safe-CB-FNSCBO` prequential receipts):
    - Enforce exact `(M, 3)` finite float arrays for `mu`, `var_obs`, `lp_t5`, `weights_before`, `weights_after` using `_strict_float_array`, strictly require `np.all(var_obs > 0.0)`, exact `step_idx == expected_step`, exact `n_train == step_idx` (strictly integer, not bool), exact Student-$t_5$ `lp_t5` & weight replay match (`< 1e-10`), AND verify the cached `theorem_b_slack` array (strict `(M, 3)` finite float array) matches the recomputed `slacks` to `< 1e-10`!
    - Also verify that `theorem_b_hold_all_nodes` matches `bool(np.min(recomputed_slacks) >= -1e-10)`.
- **C2-P0-4 (`dispatch_c2_cluster.py`, `run_c2_qual_probe.py`)**:
  - In `compute_code_sha256(repo_root)`: hash **ALL** `.py` files discovered recursively under `repo_root` (excluding `__pycache__`, `.pytest_cache`, `results/`, and `tests/`? Actually include ALL `.py` files under `repo_root` outside `__pycache__`/`.pytest_cache`/`results/`, sorted by relative POSIX path, AND still assert all required core files in `C2_CODE_FILES` are present!) so NO untracked `sitecustomize.py`, `usercustomize.py`, or stray `.py` file anywhere inside the staged snapshot can execute unverified!
  - In `dispatch_c2_cluster.py`:
    - Update `_verify_committed_branch_digests` to compute the exact same all-`.py` hash from `git ls-tree -r --name-only <git_sha> Paper3_Research_Program/candidate2_causal_blanket` (excluding `tests/` ONLY if `compute_code_sha256` excludes it — simplest & cleanest is to include ALL `.py` files under `candidate2_causal_blanket/` in BOTH `compute_code_sha256` and `_verify_committed_branch_digests`!).
    - In `stage_and_submit_c2` (when `not dry_run`): export the staged snapshot **directly from the committed git tree** (`git archive --format=tar <git_sha> Paper3_Research_Program/candidate2_causal_blanket`) into a clean temporary directory and rsync THAT extracted git-archive tree to `stage_snap_dir` (NEVER rsync the mutable working tree!). Also pass `-I` (`python -I`? Wait: `-I` ignores `PYTHONPATH`! Instead keep `PYTHONPATH=<snap_dir>` AND because we export cleanly from `git archive` + verify `compute_code_sha256` covers EVERY `.py` file under `<snap_dir>` on `node001`, zero untracked files can exist in `<snap_dir>`!).

### P1 Fixes
- **C2-P1-1 (`dispatch_c2_cluster.py`, `run_c2_qual_probe.py`)**:
  - In `run_c2_qual_probe.py` CLI `aggregate`: exit with non-zero status (`sys.exit(2)`) if `agg["verdict"] == "INVALID_COHORT"` (and do NOT write a misleading summary or write only after checking, OR write and exit 2 BEFORE `collect_c2` freezes — best: fail-closed, raise/exit 2 BEFORE writing `rem_summary` when `verdict == "INVALID_COHORT"`, printing the exact violations to stderr!).
  - In `dispatch_c2_cluster.py` `collect_c2`:
    - Fix bash command chaining under `set -euo pipefail`: use `cd <snap_dir>;` (semicolon, NOT `&&` before `if`!) so a failed `cd` immediately aborts the shell instead of continuing to `find`.
    - Make `collect_c2` safely retryable:
      - If `rem_summary` already exists on `node001` (e.g., previous download failed after successful remote aggregation), verify its `sha256sum` and proceed cleanly to download + verify SHA-256 into `local_out_json` (refusing only if `local_out_json` already exists!).
      - If `rem_summary` does NOT exist yet, claim `claim_dir` with an explicit bash `trap 'rmdir ... 2>/dev/null || true' EXIT` cleanup on failure before sealing, run `aggregate`, seal `shards_dir` + `rem_summary` + `collect_dir` read-only (`chmod -R a-w`), remove the failure trap, and emit `sha256sum`.
- **C2-P1-2 (`run_c2_qual_probe.py`, `dispatch_c2_cluster.py`)**:
  - In `_write_json_exclusive`: remove the unsafe check-then-`os.replace` fallback! Use strictly atomic exclusive creation (write temp + fsync + `os.link(tmp, out_p)` — and if `EXDEV`/`EPERM` on a filesystem without hardlinks, fall back ONLY to atomic `os.open(out_p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)` writing directly & fsyncing, NEVER `os.replace`!).
  - Remove `--use-total-cores` from `dispatch_c2_cluster.py` CLI and `stage_and_submit_c2` (enforcing live free physical cores only per `AGENTS.md`).
- **C2-P1-3 (`causal_blanket_gp.py`, `run_c2_qual_probe.py`, `docs/01_literature_and_theory_brief.md`)**:
  - Tighten Theorem B slack threshold from `-1e-9` to **`-1e-10`** in both `PerNodeSafeBlanketBank.summary()` and `_verify_arm_receipt`.
  - Fix `240/240 runs` -> `60/60 Safe-CB-FNSCBO runs` in `docs/01_literature_and_theory_brief.md` line 145.
- **C2-P1-4 (`docs/01_literature_and_theory_brief.md`)**:
  - Tighten Theorem 2(2) hybrid-advantage bound to exact $\min_{k \in \{0,1,2\}} \sum_{v=1}^M (L_{v,k,T} - L_{v,k_v^\star,T}) - \sum_{v=1}^M \log(1/\pi_{v,k_v^\star,0})$ (explicitly avoiding the overstated $\sum_{v \notin S_{\mathrm{bad}}} \Delta L_{v,T}$ when homogeneous $k=0$ vs $k=2$ trades off clean vs spillover nodes!).
  - Tighten Theorem 2(3)(a) clean-node insulation wording: state accurately that for clean node $v \notin S_{\mathrm{bad}}$, its local expert $E_{v,0}$ density $p_{v,0,s}$ and exact pathwise regret bound $\sum_{s \in \mathcal{S}} -\log q_{v,s}(y_{s,v}) \le \sum_{s \in \mathcal{S}} -\log p_{v,0,s}(y_{s,v}) + \log(1/\pi_{v,0,0})$ are completely invariant to perturbations on $S_{\mathrm{bad}}$ (even if an expanded-only parent lies in $S_{\mathrm{bad}}$ and shifts $p_{v,1,s}$), and when $\mathrm{pa}_1(v) \cap S_{\mathrm{bad}} = \emptyset$ all three expert densities and normalized weights $w_{v,s}$ are completely invariant.

## Required Tests & Final Report
- Add targeted regression tests in `tests/test_c2_wiring_and_contracts.py` covering EVERY ONE of `C2-P0-1..4` and `C2-P1-1..3` (rejecting custom cohort without `allow_custom_cohort`, returning `TEST_COHORT_NON_QUALIFYING` with `allow_custom_cohort=True`, rejecting duplicate seeds, rejecting falsified `g_cheap`/simulator `Y_obs`, rejecting JSON `null`->`NaN` bypass, rejecting negative `var_obs` in `student_t_log_predictive_density` & receipts, rejecting wrong `n_train` or tampered `theorem_b_slack`, rejecting untracked `.py` file changing `compute_code_sha256`, verifying `collect_c2` uses `cd ...;` and retryable download, verifying `--use-total-cores` is removed).
- Run and report exact outputs of:
  1. `cd /home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket && PYTHONPATH=. pytest -v -W error`
  2. `cd /home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate2_causal_blanket && PYTHONPATH=. python3 -m experiments.dispatch_c2_cluster submit --run-id c2_qual_v1 --dry-run`
- Return a concise diff summary proving all 8 defects are closed with zero out-of-scope edits.
