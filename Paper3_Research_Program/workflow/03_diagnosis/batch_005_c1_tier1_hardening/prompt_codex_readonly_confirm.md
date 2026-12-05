# Round 5 Read-Only Tier-1 Confirmation Audit (`batch_005_c1_tier1_hardening`)

Please perform an independent, strictly `read-only` scientific code & mathematical verification of Candidate 1 (`ECPF-SCBO`) at pushed branch `paper3/ecpf-progressive-bo` commit `39e6cfffeacfe10677561fd2c2aa9b787b5a1d5a` (matching local `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate1_progressive_fidelity/` and `workflow/ROADMAP.md`).

Do NOT modify any file, do NOT contact remote SSH hosts, and do NOT launch multi-seed cluster sweeps.

## Verification Scope
Check whether ALL 4 P0 and ALL 7 P1 items from `workflow/03_diagnosis/batch_004_c1_ecpf_qual_probe_build/02_codex_audit.md` are fully resolved with zero regressions across the 6 modified files + `workflow/ROADMAP.md`:

1. **`C1-P0-1`**: Verify clip-safe `crn_diff_bounds` in both `MultiEchelonInventory30D` and `StochasticServiceNetwork28D` (including held-out Inventory A scenario 9679 and ServiceNet exact quotient bound `d_util`), confirming pathwise containment `lo <= F(x, w) - F(x_inc, w) <= hi` for clipped payoffs.
2. **`C1-P0-2`**: Verify `ECPF-SCBO` certified promotion never uses historical incumbent means and never promotes a challenger with zero pairs or nonpositive current same-stream paired mean (including after an earlier betting crossing); verify `docs/01_literature_and_theory_brief.md` aligns verbatim.
3. **`C1-P0-3`**: Verify `_verify_arm_receipt` and `_reconstruct_and_verify_shard` bind `alpha_feas`/`alpha_prune` to manifest, enforce exact `C_tot` budget consumption, and deterministically replay candidate moments, incumbent pairings, Cert A/B/C stopping, promotions, `verify_records`, and `incumbent_events` timing from `X_obs` across all 5 arms.
4. **`C1-P0-4`**: Verify Qualification Gates 1–4 in `run_c1_qual_probe.py` strictly enforce `workflow/ROADMAP.md` (strict AUC 95% LCB > 0 on Gates 1 & 2, trajectory false-certification rate <= alpha AND genuine uncertified safety violation on Gate 3, all 4 cells individually AND both pooled domains on Gate 4).
5. **`C1-P1-1`**: Verify unified analytical certification acquisition margin (`delta_1(alpha_feas)`) across all 3 certified arms, shared `_shared_batch_size(n_obs)` schedule across all 5 arms, and transparent doc alignment.
6. **`C1-P1-2`**: Verify `docs/01_literature_and_theory_brief.md` and `workflow/ROADMAP.md` accurately state variance floor `1e-10`, standardized observation variance cap `25.0`, and deterministic `256`-point training window.
7. **`C1-P1-3`**: Verify `f_infeas_floor = L_F - 1.0 = -66.0 < -65.0` in both domains and truthful documentation of contract-capped payoffs in docs and `ROADMAP.md`.
8. **`C1-P1-4`**: Verify strict numeric/boolean validation of cached `checkpoints` inside receipt verification so `"nan"` / lists / malformed fields cleanly return `INVALID_COHORT` and CLI exit `2`.
9. **`C1-P1-5`**: Verify `collect_c1` runs aggregation through `scheduler.py submit` across `node001..node006` (`vram=0`, single-threaded BLAS) with crash-retryable unique temp file + POSIX `ln`, and `aggregate_c1_qual_probe` avoids 80M Sobol recomputation while keeping all 16 held-out reference evaluations.
10. **`C1-P1-6`**: Verify `_write_json_exclusive` has no non-atomic fallback, remote publication uses atomic exclusive `ln`, and remote staging enforces `realpath -m` canonical disjointness + nanosecond `stat` checks against all 4 frozen roots.
11. **`C1-P1-7`**: Verify domain-pooled bootstrap uses balanced paired seed-block resampling across Regime A and Regime B.

Run `PYTHONPATH=. pytest -q -W error` (or targeted read-only verification checks) and confirm commit parity between working tree and `paper3/ecpf-progressive-bo` (`39e6cfffeacfe10677561fd2c2aa9b787b5a1d5a`).

## Output Format
Provide a crisp structured report with sections:
- `## P0 — Blocking` (or `None.`)
- `## P1 — Material hardening` (or `None.`)
- `## Verification Checklist (11/11)` (1 line per `C1-P0-1..4`, `C1-P1-1..7` with exact file/line evidence)
- Final line: `TIER1_VERDICT: PASS` or `TIER1_VERDICT: NEEDS_FIX`.
