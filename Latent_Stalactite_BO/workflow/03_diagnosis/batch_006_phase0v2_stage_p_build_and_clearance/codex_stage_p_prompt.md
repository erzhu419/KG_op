Read-only pre-launch integrity & contract audit of Paper 3 Phase 0v2 Stage P (80-shard pilot) in `/home/erzhu419/mine_code/KG_op/Latent_Stalactite_BO`.

Audit EVERY requirement of `workflow/03_diagnosis/batch_005_phase0v2_stage_d_discovery/attachments/Paper3_StageP_Review_Freeze_Contract.json` (all 12 `build_acceptance_checks`) across:
  - `docs/02_stage_p_contract.md`
  - `src/models/prequential_bank.py`
  - `src/optimizers/stage_p_arms.py`
  - `experiments/run_stage_p_pilot.py`
  - `experiments/dispatch_stage_p_cluster.py`
  - `tests/test_stage_p_contracts.py`

Verify strictly:
1. Exact 7-arm roster, shared SAAS objective factory (`make_stage_p_objective_gp`, `tau_grid=(1e-3,1e-2,1e-1,1.0)`, `ls_bounds=(0.05,50.0)`, `noise_bounds=(1e-5,0.5)`, `max_iter=65`) on `f_hi` only across ALL 7 arms, and exact shared proposal/TR parity across `PreqBank-NullFamily0` & all `PreqBank-*` arms (while preserving `Layer0-Gated-CK-SAASobj`'s comparator mechanism).
2. Unified zero-jitter PSD sampler adapter (`sample_exact_psd` / `sample_gp_joint`) across ALL experts and arms, strictly rejecting nonfinite inputs and materially indefinite matrices (`diag(1, -1)`), and strict NaN/Inf rejection in `PrequentialExpertWeights`.
3. Shared cheap exact `eval_cheap_stochnet_g3` matching `StochNet60DMFBenchmark` with zero oracle/simulator calls, and strict `c3` exclusion/noninterference from all low-fi learners, subspaces, and `S15`.
4. Query-index-keyed per-row RNG adapter (`IndexedLowFiAdapter`) guaranteeing exact noisy response chunking invariance (`100+500 == 600` bit-for-bit across all 4 cells) and unavailability of unpaid responses.
5. Chronology, `Adaptive == Fixed100` pre-HF15 & on stopped runs, NO reset upon HF15 commit (exact uninterrupted Theorem B <= log(1/0.80) per constraint), and pre-observation score saving.
6. Right-continuous observed-incumbent cost-integrated utility `A` (carrying preceding utility across purchase gaps), exact constants `(6, 0)` Ring and `(120, 0)` StochNet, exact `PCG64(20261205)` `100,000`-resample shared-index paired percentile bootstrap, and all 5 conjunctive promotion gates (strict `>` on LCBs, no Fixed600 rescue of failed Adaptive).
7. Authoritative fail-closed raw-receipt aggregator (`aggregate_stage_p`) rejecting missing/extra/duplicate/nonfinite/forged/mismatched-digest shards as `INVALID_COHORT`, plus atomic immutable cluster staging (`dispatch_stage_p_cluster.py`) and zero edits to archived Phase 0 v1 or Paper 1/2 files.

Return a concise verdict (`PASS` or `NEEDS_FIX`) with exact `file:line` citations for every P0/P1 finding.
